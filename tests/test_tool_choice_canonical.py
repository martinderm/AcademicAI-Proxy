"""
Spec T1b — one canonical tool_choice normalizer, with documented precedence.

Why this file exists
--------------------
Six review rounds found the *same* defect class at a different key: first a
``function.name`` next to a simple choice, then ``allowed_tools`` beside a
conflicting ``type``. The cause is structural, not a series of slips:
``normalize_tool_choice`` branched sequentially and every branch read only the
keys it knew, so whatever an earlier branch had consumed no later branch could
still check.

This suite therefore patches nothing. It defines the *restructured* contract and
thereby fails until the restructure exists:

    canonical_tool_choice(raw, *, parallel_tool_calls=None)

returns exactly one canonical state with the attributes

    mode, single_name, allowed_names, parallel_ok, requires_call

or raises a ``400`` naming the conflict. It is the only place that reads the raw
client keys ``type`` / ``allowed_tools`` / ``function`` / ``name`` / ``mode``.
``academicai/app.py`` and ``academicai/responses.py`` consume only that state.

Documented precedence (spec T1b §3), first match wins:

  1. an ``allowed_tools`` key is present -> the type must be absent or
     ``allowed_tools``; anything else is a 400 naming the conflict
  2. otherwise ``type == "allowed_tools"`` -> flat form: ``mode``/``tools`` at
     the top level of the same object
  3. otherwise ``type`` in ``auto`` / ``none`` / ``required`` (case-insensitive)
     -> simple choice
  4. otherwise ``type`` absent or ``function`` -> named choice, name required
  5. otherwise a hosted tool type -> 400 naming it as hosted; anything else ->
     400 ``unknown tool_choice type``

Within one level the reported conflict follows the field order type -> name ->
subset, and ``parallel_tool_calls`` is validated first because it is independent
of the choice itself. Every case in the totality cross product therefore has one
declared outcome, not "whatever comes out".

The module is imported lazily through :func:`canonical` so every test fails on
its own with an ``AttributeError`` while the canonical function does not exist
(the intended Red), instead of collapsing the whole file into a collection
error. The suite needs no HTTP client: it exercises the normalizer directly.
"""

import ast
import copy
from pathlib import Path
from typing import Any, NamedTuple

import pytest

import academicai.tool_choice_enforcement as tool_choice_enforcement
from academicai.errors import AcademicAIError

# ---------------------------------------------------------------------------
# The contract seam
# ---------------------------------------------------------------------------

CANONICAL_NAME = "canonical_tool_choice"
REQUIRED_STATE_ATTRIBUTES = (
    "mode",
    "single_name",
    "allowed_names",
    "parallel_ok",
    "requires_call",
)
# Spellings of the *former* decision object that duplicate a canonical field.
# `name` duplicates `single_name`, `allows_parallel` duplicates `parallel_ok`:
# keeping either would let one decision be read two ways, which is the defect
# class under test. Additional plumbing (e.g. a resolved permitted-name set) is
# tolerated -- it is not a second spelling of one of the five fields.
ALIASED_STATE_ATTRIBUTES = ("name", "allows_parallel")

SIMPLE_MODES = ("auto", "none", "required")
ALLOWED_SUB_MODES = ("auto", "required")
HOSTED_TOOL_TYPES = frozenset(tool_choice_enforcement._HOSTED_TOOL_TYPES)
ERROR_CODES = frozenset(
    {tool_choice_enforcement.UNSUPPORTED_TOOL_CHOICE, tool_choice_enforcement.TOOL_CHOICE_VIOLATION}
)

_ABSENT = object()


def canonical(raw: Any, *, parallel_tool_calls: Any = None) -> Any:
    """Resolve the canonical normalizer; fail with ``AttributeError`` while it is absent."""
    normalizer = getattr(tool_choice_enforcement, CANONICAL_NAME, None)
    if normalizer is None:
        raise AttributeError(
            f"academicai.tool_choice_enforcement must expose the single canonical normalizer "
            f"{CANONICAL_NAME}(raw, *, parallel_tool_calls=None); a per-key sequential "
            f"normalizer is what this suite exists to replace"
        )
    return normalizer(raw, parallel_tool_calls=parallel_tool_calls)


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------


def assert_canonical_state(
    state: Any,
    *,
    mode: str,
    single_name: str | None = None,
    allowed_names: tuple[str, ...] = (),
    parallel_ok: bool = True,
    requires_call: bool = False,
    context: str = "",
) -> None:
    """Assert the canonical state shape and the expected field values."""
    where = f"{context}: " if context else ""

    missing = [attribute for attribute in REQUIRED_STATE_ATTRIBUTES if not hasattr(state, attribute)]
    assert not missing, (
        f"{where}a canonical tool-choice state must expose exactly "
        f"{list(REQUIRED_STATE_ATTRIBUTES)}; missing {missing} (got {state!r})"
    )
    leaked = [attribute for attribute in ALIASED_STATE_ATTRIBUTES if hasattr(state, attribute)]
    assert not leaked, (
        f"{where}the canonical state still exposes {leaked}; each duplicates one of the five "
        f"canonical fields, so the same decision could be read two ways"
    )

    assert isinstance(state.mode, str), f"{where}mode must be a string, got {state.mode!r}"
    assert state.mode == mode, (
        f"{where}expected mode {mode!r}, got {state.mode!r} (single_name={state.single_name!r}, "
        f"allowed_names={state.allowed_names!r})"
    )
    assert state.single_name == single_name, (
        f"{where}expected single_name {single_name!r}, got {state.single_name!r}"
    )
    assert tuple(state.allowed_names) == tuple(allowed_names), (
        f"{where}expected allowed_names {tuple(allowed_names)!r}, got {tuple(state.allowed_names)!r}"
    )
    assert isinstance(state.requires_call, bool), (
        f"{where}requires_call must be a boolean, got {state.requires_call!r}"
    )
    assert state.requires_call is requires_call, (
        f"{where}expected requires_call={requires_call!r}, got {state.requires_call!r}"
    )
    assert isinstance(state.parallel_ok, bool), (
        f"{where}parallel_ok must be a boolean, got {state.parallel_ok!r}"
    )
    assert state.parallel_ok is parallel_ok, (
        f"{where}expected parallel_ok={parallel_ok!r}, got {state.parallel_ok!r}"
    )


def canonical_fields(state: Any) -> tuple[Any, ...]:
    """The five canonical field values, for comparing two spellings of one choice."""
    return tuple(getattr(state, attribute, _ABSENT) for attribute in REQUIRED_STATE_ATTRIBUTES)


def expect_400(call, *, needs: tuple[str, ...] = (), where: str = "") -> str:
    """Assert a 400 whose message names the conflict with every token in ``needs``."""
    prefix = f"{where}: " if where else ""
    try:
        result = call()
    except AcademicAIError as exc:
        assert exc.status_code == 400, (
            f"{prefix}expected a 400 for an uninterpretable tool choice, got "
            f"{exc.status_code} ({type(exc).__name__}: {exc})"
        )
        assert exc.error_code in ERROR_CODES, (
            f"{prefix}400 carries error_code {exc.error_code!r}; expected one of {sorted(ERROR_CODES)}"
        )
        message = str(getattr(exc, "message", exc))
        for token in needs:
            assert token.lower() in message.lower(), (
                f"{prefix}the 400 must name the conflict with {token!r}; message was {message!r}"
            )
        return message
    raise AssertionError(
        f"{prefix}expected a 400 naming the conflict {needs!r}, but the normalizer returned "
        f"the state {result!r} instead of rejecting the combination"
    )


# ---------------------------------------------------------------------------
# Tool declarations used by the axes
# ---------------------------------------------------------------------------


def function_tool(name: str) -> dict[str, Any]:
    """A nested function tool definition (chat-completions spelling)."""
    return {"type": "function", "function": {"name": name}}


FN_ALPHA = function_tool("alpha")
FN_BETA = function_tool("beta")


def declared_name(container: Any) -> str | None:
    """Read the tool name a *client declaration* carries (test-side, independent)."""
    if not isinstance(container, dict):
        return None
    nested = container.get("function")
    name = nested.get("name") if isinstance(nested, dict) else container.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return None


# ---------------------------------------------------------------------------
# A) Canonical state shape
# ---------------------------------------------------------------------------


def test_a_canonical_state_exposes_the_five_contract_fields():
    """The state shape is the contract: every canonical field present, no aliased twin."""
    state = canonical({"type": "required"})

    assert_canonical_state(state, mode="required", requires_call=True)
    assert set(REQUIRED_STATE_ATTRIBUTES) <= set(dir(state))
    aliased = {
        attribute
        for attribute in dir(state)
        if not attribute.startswith("_")
        and not callable(getattr(state, attribute, None))
        and attribute in ALIASED_STATE_ATTRIBUTES
    }
    assert not aliased, (
        f"the canonical state carries the aliased field(s) {sorted(aliased)} next to the "
        f"canonical field it duplicates"
    )


@pytest.mark.parametrize(
    "raw,mode,single_name,allowed_names,requires_call",
    [
        ("auto", "auto", None, (), False),
        ("none", "none", None, (), False),
        ("required", "required", None, (), True),
        ("alpha", "named", "alpha", (), True),
        (
            {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [FN_ALPHA, FN_BETA]}},
            "allowed",
            None,
            ("alpha", "beta"),
            True,
        ),
    ],
    ids=["auto", "none", "required", "named", "allowed"],
)
def test_a_state_shape_holds_for_every_mode(raw, mode, single_name, allowed_names, requires_call):
    """Every valid outcome has the same five-field shape and the same value types."""
    state = canonical(raw)

    assert_canonical_state(
        state,
        mode=mode,
        single_name=single_name,
        allowed_names=allowed_names,
        requires_call=requires_call,
    )


# ---------------------------------------------------------------------------
# B) Documented precedence — one test per level
# ---------------------------------------------------------------------------


def test_b_level1_allowed_tools_key_rejects_every_foreign_type():
    """
    Level 1: the ``allowed_tools`` key wins over a foreign ``type``.

    ``{"type": "none", "allowed_tools": ...}`` must be a conflict, not a subset:
    a silently honoured subset would offer tools the client switched off.
    """
    spec = {"mode": "auto", "tools": [FN_ALPHA]}

    for conflicting_type in ("none", "required", "auto", "function"):
        expect_400(
            lambda conflicting_type=conflicting_type: canonical(
                {
                    "type": conflicting_type,
                    "allowed_tools": spec,
                    **({"function": {"name": "alpha"}} if conflicting_type == "function" else {}),
                }
            ),
            needs=("allowed_tools", conflicting_type),
            where=f"type={conflicting_type!r} beside allowed_tools",
        )


def test_b_level1_accepted_when_type_is_absent_or_allowed_tools():
    """Level 1 accepts a present key only with ``type`` absent or ``allowed_tools``."""
    nested = canonical({"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}})
    assert_canonical_state(nested, mode="allowed", allowed_names=("alpha",))

    both = canonical(
        {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [FN_ALPHA, FN_BETA]}}
    )
    assert_canonical_state(both, mode="allowed", allowed_names=("alpha", "beta"), requires_call=True)


def test_b_level1_beats_the_hosted_rejection():
    """``{"type": "web_search", "allowed_tools": ...}`` names the conflict, not the hosted type."""
    expect_400(
        lambda: canonical({"type": "web_search", "allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}}),
        needs=("allowed_tools", "web_search"),
        where="allowed_tools beside a hosted type",
    )


def test_b_level2_flat_form_is_valid_when_type_is_allowed_tools():
    """Level 2: ``{"type": "allowed_tools", "mode": ..., "tools": [...]}`` is the flat form."""
    flat = canonical({"type": "allowed_tools", "mode": "required", "tools": [FN_ALPHA, FN_BETA]})

    assert_canonical_state(flat, mode="allowed", allowed_names=("alpha", "beta"), requires_call=True)


def test_b_level2_flat_form_without_mode_defaults_to_auto():
    """The flat form needs no ``mode``; the default stays ``auto`` (no implicit call duty)."""
    flat = canonical({"type": "allowed_tools", "tools": [FN_ALPHA]})

    assert_canonical_state(flat, mode="allowed", allowed_names=("alpha",), requires_call=False)


@pytest.mark.parametrize(
    "raw,mode,requires_call",
    [
        ({"type": "auto"}, "auto", False),
        ({"type": "none"}, "none", False),
        ({"type": "required"}, "required", True),
        ({"type": "AUTO"}, "auto", False),
        ({"type": " None "}, "none", False),
        ({"type": "ReQuIrEd"}, "required", True),
    ],
    ids=["auto", "none", "required", "AUTO", "None-spaced", "ReQuIrEd"],
)
def test_b_level3_simple_types_are_case_insensitive(raw, mode, requires_call):
    """Level 3: simple types, case-insensitive, no tool name and no subset involved."""
    assert_canonical_state(canonical(raw), mode=mode, requires_call=requires_call)


def test_b_level3_beats_the_named_branch():
    """``{"type": "auto"}`` is the simple choice, never a tool named ``auto``."""
    state = canonical({"type": "none"})

    assert_canonical_state(state, mode="none", single_name=None)


def test_b_level4_named_choice_requires_a_name():
    """Level 4: absent ``type`` or ``function`` names exactly one tool."""
    nested = canonical({"type": "function", "function": {"name": "alpha"}})
    assert_canonical_state(nested, mode="named", single_name="alpha", requires_call=True)

    typeless = canonical({"function": {"name": "alpha"}})
    assert_canonical_state(typeless, mode="named", single_name="alpha", requires_call=True)

    flat = canonical({"type": "function", "name": "alpha"})
    assert_canonical_state(flat, mode="named", single_name="alpha", requires_call=True)


def test_b_level4_without_a_name_is_rejected():
    """``{"type": "function"}`` may not fall through to ``auto``."""
    expect_400(lambda: canonical({"type": "function"}), needs=("name",), where="nameless function type")
    expect_400(lambda: canonical({"type": "function", "function": {"name": "   "}}), needs=("name",))
    expect_400(lambda: canonical({"type": "function", "function": {}}), needs=("name",))
    expect_400(lambda: canonical({}), needs=("name",), where="empty object")


def test_b_level5_hosted_type_is_rejected_as_hosted():
    """Level 5: hosted provider tools are not emulated and are named as hosted."""
    for hosted_type in sorted(HOSTED_TOOL_TYPES):
        expect_400(
            lambda hosted_type=hosted_type: canonical({"type": hosted_type}),
            needs=("hosted", hosted_type),
            where=f"hosted type {hosted_type!r}",
        )


def test_b_level5_unknown_type_is_named_unknown():
    """Level 5: a genuinely unknown type is named unknown, never confused with hosted."""
    message = expect_400(
        lambda: canonical({"type": "sometimes"}),
        needs=("unknown", "sometimes"),
        where="unknown type",
    )
    assert "hosted" not in message.lower(), (
        f"an unknown type was reported as a hosted tool: {message!r}"
    )


def test_b_level5_non_string_type_is_rejected():
    """A non-string ``type`` is not "no type"; it is an uninterpretable request."""
    expect_400(lambda: canonical({"type": 42}), needs=("type",), where="non-string type")


def test_b_precedence_level1_wins_over_a_simple_type():
    """Pins the order itself: level 1 beats level 3, it is not a mere subset reading."""
    spec = {"mode": "required", "tools": [FN_ALPHA]}

    for simple in ("auto", "none", "required"):
        expect_400(
            lambda simple=simple: canonical({"type": simple, "allowed_tools": spec}),
            needs=("allowed_tools", simple),
            where=f"level 1 vs level 3 with type {simple!r}",
        )


def test_b_precedence_level1_wins_over_level4():
    """A subset beside ``function.name`` is a conflict: the subset is not a name filter."""
    expect_400(
        lambda: canonical(
            {
                "type": "function",
                "function": {"name": "alpha"},
                "allowed_tools": {"mode": "auto", "tools": [FN_BETA]},
            }
        ),
        needs=("allowed_tools",),
        where="allowed_tools beside function.name",
    )


def test_b_precedence_level1_wins_over_level5():
    """A hosted type beside ``allowed_tools`` names the conflict, not the hosted type."""
    expect_400(
        lambda: canonical({"type": "file_search", "allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}}),
        needs=("allowed_tools", "file_search"),
    )


# ---------------------------------------------------------------------------
# C) Totality — the cross product declares one outcome per case
# ---------------------------------------------------------------------------

TYPE_AXIS: list[tuple[str, dict[str, Any]]] = [
    ("type-absent", {}),
    ("type-auto", {"type": "auto"}),
    ("type-AUTO", {"type": "AUTO"}),
    ("type-none", {"type": "none"}),
    ("type-None-mixedcase", {"type": "None"}),
    ("type-required", {"type": "required"}),
    ("type-REQUIRED", {"type": "REQUIRED"}),
    ("type-function", {"type": "function"}),
    ("type-allowed_tools", {"type": "allowed_tools"}),
    ("type-web_search", {"type": "web_search"}),
    ("type-sometimes", {"type": "sometimes"}),
    ("type-42", {"type": 42}),
]

ALLOWED_AXIS: list[tuple[str, dict[str, Any]]] = [
    ("allowed-absent", {}),
    ("allowed-empty-tools", {"allowed_tools": {"mode": "auto", "tools": []}}),
    ("allowed-one-tool", {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}}),
    (
        "allowed-several-tools",
        {"allowed_tools": {"mode": "required", "tools": [FN_ALPHA, FN_BETA]}},
    ),
    (
        "allowed-overlapping-names",
        {
            "allowed_tools": {
                "mode": "auto",
                "tools": [FN_ALPHA, FN_ALPHA, {"type": "function"}, FN_BETA, {"type": "function", "function": {}}],
            }
        },
    ),
    ("allowed-invalid-mode", {"allowed_tools": {"mode": "sometimes", "tools": [FN_ALPHA]}}),
]

NAME_AXIS: list[tuple[str, dict[str, Any]]] = [
    ("name-absent", {}),
    ("name-empty", {"function": {"name": ""}}),
    ("name-set", {"function": {"name": "alpha"}}),
    ("name-set-flat", {"name": "alpha"}),
    ("name-set-whitespace", {"function": {"name": "  "}}),
]

PARALLEL_AXIS: list[tuple[str, Any]] = [
    ("parallel-absent", _ABSENT),
    ("parallel-true", True),
    ("parallel-false", False),
    ("parallel-non-bool", "x"),
]


class Expected(NamedTuple):
    """The declared outcome of one cross-product case."""

    kind: str  # "state" | "error"
    mode: str = ""
    single_name: str | None = None
    allowed_names: tuple[str, ...] = ()
    requires_call: bool = False
    parallel_ok: bool = True
    needs: tuple[str, ...] = ()


def state(mode: str, *, single_name=None, allowed_names=(), requires_call=False, parallel_ok=True) -> Expected:
    return Expected(
        kind="state",
        mode=mode,
        single_name=single_name,
        allowed_names=tuple(allowed_names),
        requires_call=requires_call,
        parallel_ok=parallel_ok,
    )


def error(*needs: str) -> Expected:
    return Expected(kind="error", needs=tuple(needs))


def shown_type(value: Any) -> str:
    """How the declared type is named in a conflict message."""
    return value.strip().lower() if isinstance(value, str) else str(value)


def allowed_state(spec: Any, parallel_ok: bool) -> Expected:
    """Evaluate an ``allowed_tools`` subset spec (nested or flat) independently."""
    if not isinstance(spec, dict):
        return error("allowed_tools")

    mode = spec.get("mode", "auto")
    normalized_mode = mode.strip().lower() if isinstance(mode, str) else None
    if normalized_mode not in ALLOWED_SUB_MODES:
        return error("mode", shown_type(mode))

    tools = spec.get("tools")
    if not isinstance(tools, list) or not tools:
        return error("tools")

    names: list[str] = []
    for tool in tools:
        name = declared_name(tool)
        if name and name not in names:
            names.append(name)
    if not names:
        return error("name")

    return state(
        "allowed",
        allowed_names=tuple(names),
        requires_call=normalized_mode == "required",
        parallel_ok=parallel_ok,
    )


def oracle(raw: dict[str, Any], *, parallel: Any) -> Expected:
    """
    Independent restatement of the documented precedence for one raw object.

    Order: parallel_tool_calls first (it is independent of the choice), then
    levels 1..5, and within a level the type conflict before the name conflict
    before the subset conflict. Returns the declared outcome, never a guess.
    """
    if parallel is not _ABSENT and not isinstance(parallel, bool):
        return error("parallel_tool_calls")
    parallel_ok = parallel is not False

    raw_type = raw.get("type", _ABSENT)
    normalized = raw_type.strip().lower() if isinstance(raw_type, str) else None
    name = declared_name(raw)
    has_allowed_key = "allowed_tools" in raw

    # Level 1: the allowed_tools key requires an absent or allowed_tools type.
    if has_allowed_key:
        if raw_type is not _ABSENT and normalized != "allowed_tools":
            return error("allowed_tools", shown_type(raw_type))
        if name:
            return error("allowed_tools", "name")
        return allowed_state(raw["allowed_tools"], parallel_ok)

    # Level 2: type == allowed_tools, flat shape at the top level.
    if normalized == "allowed_tools":
        if name:
            return error("allowed_tools", "name")
        return allowed_state({"mode": raw.get("mode", "auto"), "tools": raw.get("tools")}, parallel_ok)

    # Level 3: simple choice, case-insensitive.
    if normalized in SIMPLE_MODES:
        if name:
            return error(shown_type(raw_type), "name")
        return state(normalized, requires_call=normalized == "required", parallel_ok=parallel_ok)

    # Level 4: absent type or function -> named choice, name required.
    if raw_type is _ABSENT or normalized == "function":
        if not name:
            return error("name")
        return state("named", single_name=name, requires_call=True, parallel_ok=parallel_ok)

    # Level 5: hosted, unknown, or an uninterpretable non-string type.
    if not isinstance(raw_type, str):
        return error("type")
    if normalized in HOSTED_TOOL_TYPES:
        return error("hosted", normalized)
    return error("unknown", normalized)


TOTALITY_CASES = [
    pytest.param(
        {**type_patch, **allowed_patch, **name_patch},
        parallel,
        id=f"{type_id}--{allowed_id}--{name_id}--{parallel_id}",
    )
    for type_id, type_patch in TYPE_AXIS
    for allowed_id, allowed_patch in ALLOWED_AXIS
    for name_id, name_patch in NAME_AXIS
    for parallel_id, parallel in PARALLEL_AXIS
]


def check_case(raw: dict[str, Any], parallel: Any, expected: Expected) -> None:
    """Assert one declared outcome, and that the normalizer never rewrites its input."""
    snapshot = copy.deepcopy(raw)
    where = f"raw={raw!r} parallel_tool_calls={parallel!r}"

    def call():
        return canonical(raw, parallel_tool_calls=None if parallel is _ABSENT else parallel)

    if expected.kind == "error":
        expect_400(call, needs=expected.needs, where=where)
    else:
        assert_canonical_state(
            call(),
            mode=expected.mode,
            single_name=expected.single_name,
            allowed_names=expected.allowed_names,
            requires_call=expected.requires_call,
            parallel_ok=expected.parallel_ok,
            context=where,
        )

    assert raw == snapshot, f"{where}: the normalizer mutated the client's declaration"


def test_c_cross_product_covers_the_full_axes():
    """Guard: the cross product really is the full product of the declared axes."""
    assert len(TOTALITY_CASES) == (
        len(TYPE_AXIS) * len(ALLOWED_AXIS) * len(NAME_AXIS) * len(PARALLEL_AXIS)
    )
    assert len({case.id for case in TOTALITY_CASES}) == len(TOTALITY_CASES)


@pytest.mark.parametrize("raw,parallel", TOTALITY_CASES)
def test_c_every_combination_lands_in_its_declared_outcome(raw, parallel):
    """
    Totality: valid canonical state or a 400 naming the reason — never a silent reading.

    The expectation is declared by :func:`oracle` from the axes, so a branch that
    reads only its own keys cannot satisfy the cases where another axis already
    decided the outcome.
    """
    check_case(raw, parallel, oracle(raw, parallel=parallel))


# ---------------------------------------------------------------------------
# D) Baseline compatibility — explicitly
# ---------------------------------------------------------------------------


def test_d_object_auto_behaves_like_the_string_auto():
    """``{"type": "auto"}`` and ``"auto"`` are one contract, not two spellings."""
    from_string = canonical("auto")
    from_object = canonical({"type": "auto"})
    from_upper = canonical({"type": "AUTO"})

    assert_canonical_state(from_string, mode="auto")
    assert_canonical_state(from_object, mode="auto")
    assert_canonical_state(from_upper, mode="auto")
    assert canonical_fields(from_object) == canonical_fields(from_string), (
        f"the object form normalizes differently than the string form: {from_object!r} != {from_string!r}"
    )
    assert canonical_fields(from_upper) == canonical_fields(from_string), (
        f"the upper-case object form normalizes differently: {from_upper!r} != {from_string!r}"
    )


def test_d_string_simple_choices_stay_supported():
    """``"auto"`` / ``"none"`` / ``"required"`` keep their modes and call duties."""
    assert_canonical_state(canonical("auto"), mode="auto")
    assert_canonical_state(canonical(" none "), mode="none")
    assert_canonical_state(canonical("REQUIRED"), mode="required", requires_call=True)


def test_d_none_means_auto():
    """An absent tool_choice is ``auto``, exactly as before the enforcement existed."""
    assert_canonical_state(canonical(None), mode="auto")

    explicit = canonical_fields(canonical({"type": "auto"}))
    assert canonical_fields(canonical(None)) == explicit, (
        f"absent tool_choice differs from explicit auto: {canonical(None)!r} != {explicit!r}"
    )


def test_d_named_choice_enforces_exactly_that_name():
    """Nested and typeless spellings pin the same single name."""
    nested = canonical({"type": "function", "function": {"name": "alpha"}})
    typeless = canonical({"name": "alpha"})
    as_string = canonical("alpha")

    for state_, label in ((nested, "nested"), (typeless, "typeless"), (as_string, "string")):
        assert_canonical_state(state_, mode="named", single_name="alpha", requires_call=True)
    assert canonical_fields(nested) == canonical_fields(typeless) == canonical_fields(as_string), (
        f"the three named spellings disagree: {nested!r}, {typeless!r}, {as_string!r}"
    )


def test_d_function_without_name_is_an_error():
    """No silent ``auto`` for a nameless function choice."""
    expect_400(lambda: canonical({"type": "function"}), needs=("name",))


def test_d_required_beside_a_name_is_a_conflict():
    """``{"type": "required", "function": {"name": X}}`` is a conflict, not required-any."""
    expect_400(
        lambda: canonical({"type": "required", "function": {"name": "alpha"}}),
        needs=("required", "name"),
    )


def test_d_none_beside_allowed_tools_is_a_conflict():
    """``{"type": "none", "allowed_tools": ...}`` is a conflict, not a subset."""
    expect_400(
        lambda: canonical({"type": "none", "allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}}),
        needs=("none", "allowed_tools"),
    )


def test_d_function_name_beside_allowed_tools_is_a_conflict():
    """A named choice beside a subset is a conflict on both routes' spellings."""
    spec = {"mode": "auto", "tools": [FN_BETA]}
    expect_400(
        lambda: canonical({"type": "function", "function": {"name": "alpha"}, "allowed_tools": spec}),
        needs=("allowed_tools",),
    )
    expect_400(
        lambda: canonical({"type": "allowed_tools", "function": {"name": "alpha"}, "mode": "auto", "tools": [FN_BETA]}),
        needs=("allowed_tools",),
    )


def test_d_non_bool_parallel_tool_calls_is_rejected():
    """Only a boolean limits or leaves the call count open; ``"x"`` is a 400."""
    for raw in ("auto", None, {"type": "auto"}, {"type": "none"}):
        expect_400(
            lambda raw=raw: canonical(raw, parallel_tool_calls="x"),
            needs=("parallel_tool_calls",),
            where=f"parallel_tool_calls='x' with {raw!r}",
        )


@pytest.mark.parametrize(
    "parallel,parallel_ok",
    [(None, True), (True, True), (False, False)],
    ids=["unset", "true", "false"],
)
def test_d_parallel_ok_only_follows_an_explicit_false(parallel, parallel_ok):
    """``parallel_ok`` is ``False`` exactly for an explicit ``False``."""
    assert_canonical_state(
        canonical({"type": "auto"}, parallel_tool_calls=parallel),
        mode="auto",
        parallel_ok=parallel_ok,
    )


def test_d_non_object_non_string_choice_is_rejected():
    """A number or boolean is not a tool choice."""
    expect_400(lambda: canonical(42), needs=("tool_choice",), where="raw=42")
    expect_400(lambda: canonical(True), needs=("tool_choice",), where="raw=True")


def test_d_empty_string_choice_is_rejected():
    """An empty string is an empty declaration, not "no choice"."""
    expect_400(lambda: canonical("   "), needs=("empty",), where="raw='   '")


# ---------------------------------------------------------------------------
# E) The canonical function is the only place reading the raw keys
# ---------------------------------------------------------------------------

RAW_CHOICE_KEYS = frozenset({"type", "allowed_tools", "function", "name", "mode"})
ENFORCEMENT_MODULE = Path(tool_choice_enforcement.__file__)


def first_parameter(node: ast.AST) -> str:
    """The name of a function's first parameter (``""`` when it has none)."""
    params = getattr(getattr(node, "args", None), "args", [])
    return params[0].arg if params else ""


def raw_key_reads(node: ast.AST, receivers: frozenset[str]) -> set[str]:
    """Keys of ``RAW_CHOICE_KEYS`` read from one of ``receivers`` inside ``node``."""
    reads: set[str] = set()
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "get"
            and isinstance(child.func.value, ast.Name)
            and child.func.value.id in receivers
            and child.args
            and isinstance(child.args[0], ast.Constant)
            and child.args[0].value in RAW_CHOICE_KEYS
        ):
            reads.add(str(child.args[0].value))
        elif (
            isinstance(child, ast.Subscript)
            and isinstance(child.value, ast.Name)
            and child.value.id in receivers
            and isinstance(child.slice, ast.Constant)
            and child.slice.value in RAW_CHOICE_KEYS
        ):
            reads.add(str(child.slice.value))
    return reads


def tree_functions(tree: ast.Module) -> dict[str, ast.AST]:
    """Every named function/method of a module, including class members."""
    functions: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[node.name] = node
    return functions


def own_nodes(node: ast.AST) -> list[ast.AST]:
    """The node's own subtree, without descending into nested function definitions."""
    collected: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        collected.append(child)
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(child))
    return collected


def delegated_functions(functions: dict[str, ast.AST], entry: str) -> set[str]:
    """``entry`` plus everything it reaches through direct calls (transitively)."""
    calls: dict[str, set[str]] = {}
    for name, node in functions.items():
        targets: set[str] = set()
        for child in own_nodes(node):
            if isinstance(child, ast.Call):
                func = child.func
                if isinstance(func, ast.Name):
                    targets.add(func.id)
                elif isinstance(func, ast.Attribute):
                    targets.add(func.attr)
        calls[name] = targets

    reached: set[str] = set()
    pending = [entry]
    while pending:
        current = pending.pop()
        if current in reached:
            continue
        reached.add(current)
        pending.extend(calls.get(current, set()) & set(functions))
    return reached


def test_e_app_and_responses_do_not_read_the_raw_choice_keys():
    """
    ``app.py`` and ``responses.py`` consume only the canonical state.

    Reading a raw choice key there means a second, weaker interpretation exists
    next to the canonical one — the defect class this restructure removes.
    """
    receivers = frozenset({"tool_choice", "raw", "choice", "spec", "decision"})
    offenders: list[str] = []

    for relative in ("academicai/app.py", "academicai/responses.py"):
        path = ENFORCEMENT_MODULE.parent.joinpath(Path(relative).name)
        assert path.exists(), f"{relative} is missing; the route guard cannot inspect it"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for name, node in tree_functions(tree).items():
            receivers = frozenset(
                {"tool_choice", "raw", "choice", "spec", "decision", first_parameter(node)}
            ) - {""}
            reads = raw_key_reads(node, receivers)
            if reads:
                offenders.append(f"{relative}:{name} reads {sorted(reads)}")

    assert not offenders, (
        "a route module still interprets the raw tool_choice keys instead of consuming the "
        "canonical state: " + "; ".join(offenders)
    )


def test_e_enforcement_module_has_a_single_raw_key_reader():
    """
    Inside the enforcement module only the canonical function (and helpers it
    delegates to) may read ``type`` / ``allowed_tools`` / ``function`` / ``name``
    / ``mode`` of the raw client declaration.

    Sequential branches each reading their own keys is exactly what produced six
    review rounds of the same finding, so this is pinned structurally.
    """
    functions = tree_functions(ast.parse(ENFORCEMENT_MODULE.read_text(encoding="utf-8")))
    assert CANONICAL_NAME in functions, (
        f"{ENFORCEMENT_MODULE.name} has no {CANONICAL_NAME}(...); the raw keys have no single "
        f"owner, so every branch keeps interpreting a different subset"
    )

    # Helpers the canonical function reaches through direct calls are tolerated:
    # a pure predicate it delegates to is not a second code path.
    allowed_readers = delegated_functions(functions, CANONICAL_NAME)
    raw_receivers = frozenset(
        {"raw", "choice", "spec", first_parameter(functions[CANONICAL_NAME])}
    ) - {""}

    offenders = [
        f"{name} reads {sorted(reads)}"
        for name, node in functions.items()
        for reads in (raw_key_reads(node, raw_receivers),)
        if reads and name not in allowed_readers
    ]

    assert not offenders, (
        f"{ENFORCEMENT_MODULE.name} still interprets the raw client keys outside "
        f"{CANONICAL_NAME}: " + "; ".join(offenders)
    )

    # Non-vacuity: one function must read the declaration *jointly*. A canonical
    # that only ever looked at one key would reproduce the sequential defect.
    joint = set()
    for name in allowed_readers:
        joint |= raw_key_reads(functions[name], raw_receivers)
    for group in ({"type"}, {"allowed_tools"}, {"function", "name"}):
        assert joint & group, (
            f"{CANONICAL_NAME} reads the client declaration without ever looking at "
            f"{sorted(group)}; the whole declaration must be read in one place, which is "
            f"exactly what the sequential branches each failed to do"
        )
