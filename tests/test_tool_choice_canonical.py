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

or raises a ``400`` naming the conflict. It is the only place that *interprets* the raw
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

Key ownership (added by T1c)
----------------------------
Reading the keys a level *knows* is not enough: whatever a level does not know it
silently ignores. The restructure therefore also pins, per accepted form, the
exact top-level key set the form owns. Every key outside that set is a 400 that
names the offending key *and* the permitted keys:

    string form (``"auto"``/``"none"``/``"required"``/tool name)   no keys at all
    ``{"type": "function", "function": {...}, "name": ...}``        type, function, name
    ``{"type": "allowed_tools", "mode": ..., "tools": ...}``        type, mode, tools
    ``{"allowed_tools": {...}}``                                    allowed_tools, type
    ``{"name": ...}`` / ``{"function": {...}}``                     name, function

Consequences the totality cross product of T1b never combined:

* ``mode``/``tools`` are legal at level 2 only; beside ``auto``/``none``/
  ``required`` or beside the ``allowed_tools`` key they are a 400, not a subset.
* A flat ``name`` beside ``function.name`` is the same declaration and must
  agree; disagreeing names are a 400 naming both, because the second name was
  silently dropped before.
* ``allowed_tools.tools`` is all-or-nothing: a single unusable entry (non-object,
  nameless, hosted tool type) rejects the whole subset instead of being dropped,
  and duplicate names are deduplicated in order (one declared subset, not a set
  that depends on iteration).
* ``academicai.tool_emulation`` must consume the canonical state; reading
  ``function``/``name`` off the raw client dict there is a second, weaker
  interpretation of the same request.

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


def name_declarations(container: Any) -> tuple[str, str]:
    """
    Both spellings of the single name: ``(function.name, flat name)``, empty when absent.

    A named choice has exactly one name; the two spellings therefore have to
    agree. Kept separately, because collapsing them (nested first) is precisely
    how the second name was dropped.
    """
    if not isinstance(container, dict):
        return ("", "")
    nested = container.get("function")
    nested_name = nested.get("name") if isinstance(nested, dict) else None
    flat_name = container.get("name")
    return (
        nested_name.strip() if isinstance(nested_name, str) and nested_name.strip() else "",
        flat_name.strip() if isinstance(flat_name, str) and flat_name.strip() else "",
    )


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
    # T1c hygiene axis: every entry must be a usable function declaration.
    ("allowed-junk-strings", {"allowed_tools": {"mode": "auto", "tools": [1, "x", None, FN_ALPHA]}}),
    ("allowed-junk-hosted", {"allowed_tools": {"mode": "auto", "tools": [{"type": "web_search"}, FN_ALPHA]}}),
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

# T1c axis: the flat ``mode``/``tools`` pair must be legal at level 2 only. These
# patches sit at the top level next to every ``type`` variant, so a branch that
# reads ``tools`` without checking the level silently widens a subset.
FLAT_AXIS: list[tuple[str, dict[str, Any]]] = [
    ("flat-absent", {}),
    ("flat-mode", {"mode": "required"}),
    ("flat-tools", {"tools": [FN_ALPHA]}),
    ("flat-mode-and-tools", {"mode": "required", "tools": [FN_ALPHA]}),
]

# T1c axis: one name in two spellings. Nested-first collapsing dropped the second.
DUAL_NAME_AXIS: list[tuple[str, dict[str, Any]]] = [
    ("dual-absent", {}),
    ("dual-agreeing", {"name": "alpha"}),
    ("dual-conflicting", {"name": "beta"}),
]

# T1c axis: an unusable entry in ``allowed_tools.tools`` poisons the whole subset.
ALLOWED_ENTRY_AXIS: list[tuple[str, dict[str, Any]]] = [
    ("entries-usable", {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}}),
    ("entries-duplicate", {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA, FN_ALPHA, FN_BETA]}}),
    ("entries-hosted", {"allowed_tools": {"mode": "auto", "tools": [{"type": "web_search"}, FN_ALPHA]}}),
    ("entries-scalars", {"allowed_tools": {"mode": "auto", "tools": [1, "x", None, FN_ALPHA]}}),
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


def usable_allowed_entry(tool: Any) -> bool:
    """
    Whether one ``allowed_tools.tools`` entry is a usable function declaration.

    All-or-nothing (T1c): a subset is a promise about *which* tools may run, so a
    single entry the proxy cannot emulate poisons the whole promise. Dropping it
    would silently widen the subset, which is the defect class under test.
    """
    if not isinstance(tool, dict):
        return False
    declared_type = tool.get("type", "function")
    if not isinstance(declared_type, str):
        return False
    actual_type = declared_type.strip().lower()
    if actual_type not in ("", "function"):
        return False
    return bool(declared_name(tool))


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
        if not usable_allowed_entry(tool):
            return error("tools")
        name = declared_name(tool)
        assert name is not None
        if name not in names:  # dedupe, keeping the client's order
            names.append(name)

    return state(
        "allowed",
        allowed_names=tuple(names),
        requires_call=normalized_mode == "required",
        parallel_ok=parallel_ok,
    )


# The keys each accepted form owns at the top level. Anything else is a 400 that
# names the stray key and this set; a level that only reads what it knows would
# silently drop it (T1c).
OWNED_KEYS_SIMPLE = frozenset({"type"})
OWNED_KEYS_FLAT_ALLOWED = frozenset({"type", "mode", "tools"})
OWNED_KEYS_NESTED_ALLOWED = frozenset({"allowed_tools", "type"})
OWNED_KEYS_NAMED = frozenset({"type", "function", "name"})


def declared_keys(raw: dict[str, Any]) -> frozenset[str]:
    """
    The top-level keys that actually *declare* something.

    A ``function``/``name`` key without a usable name declares nothing (T1b pins
    that an empty name is not a named choice), so it is not a stray key either:
    ownership is judged on declarations, not on key presence.
    """
    present = set(raw)
    if not (declared_name(raw) or ""):
        present -= {"function", "name"}
    return frozenset(present)


def owned_keys_for(raw: dict[str, Any]) -> frozenset[str] | None:
    """
    The top-level key set the selected form owns, or ``None`` when the form is not
    determinable (hosted, unknown, non-string type: those are errors on their own).

    Ownership is only judged for a form the object actually selects; an
    undeterminable form is reported as such rather than guessed from its keys.
    """
    raw_type = raw.get("type", _ABSENT)
    normalized = raw_type.strip().lower() if isinstance(raw_type, str) else None
    if "allowed_tools" in raw:
        return OWNED_KEYS_NESTED_ALLOWED
    if normalized == "allowed_tools":
        return OWNED_KEYS_FLAT_ALLOWED
    if normalized in SIMPLE_MODES:
        return OWNED_KEYS_SIMPLE
    if raw_type is _ABSENT or normalized == "function":
        return OWNED_KEYS_NAMED
    return None


def oracle(raw: dict[str, Any], *, parallel: Any) -> Expected:
    """
    Independent restatement of the documented precedence for one raw object.

    Order: parallel_tool_calls first (it is independent of the choice), then the
    levels 1..5, and within a level the type conflict before the name conflict
    before the subset conflict. If a level would *accept* the object, its form's
    key ownership is applied last: an accepted form owns a fixed top-level key
    set, and any other key turns the acceptance into a 400 naming it. That gate is
    what makes ``{"type": "required", "tools": [...]}`` a conflict instead of a
    silently widened subset. Returns the declared outcome, never a guess.
    """
    if parallel is not _ABSENT and not isinstance(parallel, bool):
        return error("parallel_tool_calls")
    parallel_ok = parallel is not False

    raw_type = raw.get("type", _ABSENT)
    normalized = raw_type.strip().lower() if isinstance(raw_type, str) else None
    nested_name, flat_name = name_declarations(raw)
    has_allowed_key = "allowed_tools" in raw

    # One name, two spellings: nested-first collapsing is how the second name was
    # dropped, so disagreement is a conflict rather than a silent precedence.
    if nested_name and flat_name and nested_name != flat_name:
        return error("name", nested_name, flat_name)
    name = nested_name or flat_name

    accepted = resolve_level(
        raw, raw_type=raw_type, normalized=normalized, name=name, parallel_ok=parallel_ok
    )

    # Key ownership: only an *accepted* form has to account for its keys. A form
    # that is already a conflict names that conflict, not a leftover key.
    if accepted.kind == "state":
        owned = owned_keys_for(raw)
        if owned is not None:
            stray = sorted(declared_keys(raw) - owned)
            if stray:
                return error(stray[0], *sorted(owned))

    return accepted


def resolve_level(
    raw: dict[str, Any],
    *,
    raw_type: Any,
    normalized: str | None,
    name: str,
    parallel_ok: bool,
) -> Expected:
    """Levels 1..5 of the documented precedence, without the ownership gate."""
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

# The T1c axes, crossed separately: the T1b product above has no flat ``mode``/
# ``tools``, no second name spelling and no unusable ``allowed_tools`` entry, which
# is exactly why those combinations were never interpreted. ``parallel`` is
# reduced to two poles here because the full axis is already covered above.
EXTENDED_PARALLEL_AXIS: list[tuple[str, Any]] = [
    ("parallel-absent", _ABSENT),
    ("parallel-false", False),
]

EXTENDED_TOTALITY_CASES = [
    pytest.param(
        {**type_patch, **flat_patch, **dual_name_patch, **entries_patch},
        parallel,
        id=f"{type_id}--{flat_id}--{dual_id}--{entries_id}--{parallel_id}",
    )
    for type_id, type_patch in TYPE_AXIS
    for flat_id, flat_patch in FLAT_AXIS
    for dual_id, dual_name_patch in DUAL_NAME_AXIS
    for entries_id, entries_patch in ALLOWED_ENTRY_AXIS
    for parallel_id, parallel in EXTENDED_PARALLEL_AXIS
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


def test_c_extended_cross_product_covers_the_full_axes():
    """Guard: the T1c axes are crossed completely as well, without duplicate ids."""
    assert len(EXTENDED_TOTALITY_CASES) == (
        len(TYPE_AXIS) * len(FLAT_AXIS) * len(DUAL_NAME_AXIS) * len(ALLOWED_ENTRY_AXIS)
        * len(EXTENDED_PARALLEL_AXIS)
    )
    assert len({case.id for case in EXTENDED_TOTALITY_CASES}) == len(EXTENDED_TOTALITY_CASES)


def test_c_extended_axes_are_actually_new():
    """Non-vacuity: each added axis must contribute at least one positive and one negative case."""
    outcomes = [oracle(raw, parallel=parallel) for raw, parallel in (case.values for case in EXTENDED_TOTALITY_CASES)]
    assert any(outcome.kind == "state" for outcome in outcomes), "the extended axes yield no valid case"
    assert any(outcome.kind == "error" for outcome in outcomes), "the extended axes yield no 400 case"

    # Each axis must flip the outcome against its own probe, so none is dead weight.
    probes = (
        ("flat mode/tools", FLAT_AXIS, {"type": "required"}),
        ("dual name spelling", DUAL_NAME_AXIS, {"type": "function", "function": {"name": "alpha"}}),
        ("allowed_tools entries", ALLOWED_ENTRY_AXIS, {}),
    )
    for label, axis, base in probes:
        kinds = {oracle({**base, **patch}, parallel=_ABSENT).kind for _, patch in axis}
        assert kinds == {"state", "error"}, (
            f"the {label} axis does not separate a valid from a rejected combination: {kinds}"
        )


@pytest.mark.parametrize("raw,parallel", TOTALITY_CASES)
def test_c_every_combination_lands_in_its_declared_outcome(raw, parallel):
    """
    Totality: valid canonical state or a 400 naming the reason — never a silent reading.

    The expectation is declared by :func:`oracle` from the axes, so a branch that
    reads only its own keys cannot satisfy the cases where another axis already
    decided the outcome.
    """
    check_case(raw, parallel, oracle(raw, parallel=parallel))


@pytest.mark.parametrize("raw,parallel", EXTENDED_TOTALITY_CASES)
def test_c_extended_combinations_land_in_their_declared_outcome(raw, parallel):
    """
    The T1c cross product: flat ``mode``/``tools``, a second name spelling and
    unusable ``allowed_tools`` entries, each crossed with every ``type``.

    Every one of these combinations was silently interpreted before: ``tools``
    beside a simple type widened the subset to all tools, a flat ``name`` beside
    ``function.name`` was dropped, and junk entries vanished from the list.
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
# E) Key ownership — every accepted form declares its exact top-level key set
# ---------------------------------------------------------------------------

# (id, a valid example of the form, the top-level key set the form owns, its mode)
KEY_OWNERSHIP_TABLE: list[tuple[str, dict[str, Any], frozenset[str], str]] = [
    ("simple-object", {"type": "required"}, OWNED_KEYS_SIMPLE, "required"),
    (
        "simple-object-auto",
        {"type": "auto"},
        OWNED_KEYS_SIMPLE,
        "auto",
    ),
    (
        "flat-allowed",
        {"type": "allowed_tools", "mode": "auto", "tools": [FN_ALPHA]},
        OWNED_KEYS_FLAT_ALLOWED,
        "allowed",
    ),
    (
        "nested-allowed",
        {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}},
        OWNED_KEYS_NESTED_ALLOWED,
        "allowed",
    ),
    (
        "named-nested",
        {"type": "function", "function": {"name": "alpha"}},
        OWNED_KEYS_NAMED,
        "named",
    ),
    (
        "named-nested-plus-alias",
        {"type": "function", "function": {"name": "alpha"}, "name": "alpha"},
        OWNED_KEYS_NAMED,
        "named",
    ),
    ("named-typeless", {"name": "alpha"}, OWNED_KEYS_NAMED, "named"),
    ("named-typeless-function", {"function": {"name": "alpha"}}, OWNED_KEYS_NAMED, "named"),
]

# The string form is not an object at all: it owns no keys, so *any* extra key is
# unrepresentable. Pinned by test_e_string_form_has_no_keys.


@pytest.mark.parametrize(
    "form_id,raw,owned,expected_mode",
    KEY_OWNERSHIP_TABLE,
    ids=[form_id for form_id, *_ in KEY_OWNERSHIP_TABLE],
)
def test_e_key_ownership_accepts_exactly_the_declared_key_set(form_id, raw, owned, expected_mode):
    """Positive control: the declared key set of a form is accepted as declared."""
    state_ = canonical(copy.deepcopy(raw))

    assert set(raw) <= owned, (
        f"{form_id}: its own example uses {sorted(set(raw) - owned)}, outside the ownership "
        f"set {sorted(owned)}"
    )
    assert state_.mode == expected_mode, (
        f"{form_id}: expected mode {expected_mode!r}, got {state_.mode!r}"
    )


# A realistic value per key, so a stray key is the shape a client would actually
# send rather than a placeholder that could be rejected for its value instead.
STRAY_VALUES: dict[str, Any] = {
    "mode": "required",
    "tools": [FN_BETA],
    "name": "beta",
    "type": "function",
    "function": {"name": "beta"},
    "functoin": {"name": "beta"},
    "allowed_tool": {"mode": "auto", "tools": [FN_BETA]},
}


@pytest.mark.parametrize(
    "form_id,raw,owned,expected_mode",
    KEY_OWNERSHIP_TABLE,
    ids=[form_id for form_id, *_ in KEY_OWNERSHIP_TABLE],
)
@pytest.mark.parametrize("stray_key", sorted(STRAY_VALUES))
def test_e_key_ownership_rejects_every_key_outside_the_form(form_id, raw, owned, expected_mode, stray_key):
    """
    Negative control: a key the form does not own is a 400 naming it and the form's keys.

    This is the structural rule the six review rounds kept missing: a level that
    reads only its own keys never notices a key another level would have consumed.
    """
    if stray_key in owned:
        pytest.skip(f"{form_id} owns {stray_key!r}; it is not a stray key for this form")

    polluted = {**copy.deepcopy(raw), stray_key: copy.deepcopy(STRAY_VALUES[stray_key])}
    message = expect_400(
        lambda: canonical(polluted),
        needs=(stray_key,),
        where=f"{form_id} with an extra {stray_key!r}",
    )
    named_owned = [key for key in owned if key in message.lower()]
    assert named_owned or "permitted" in message.lower() or "expected" in message.lower(), (
        f"{form_id}: the 400 for {stray_key!r} must name the permitted keys {sorted(owned)}; "
        f"message was {message!r}"
    )


def test_e_string_form_has_no_keys():
    """
    The string form declares nothing but itself.

    It owns no top-level key set, so any additional key is unrepresentable: the
    same value has to be spelled as an object, and that object's form then owns a
    fixed key set (asserted above).
    """
    assert_canonical_state(canonical("auto"), mode="auto")
    assert_canonical_state(canonical("alpha"), mode="named", single_name="alpha", requires_call=True)

    # Wrapping the string form in an object that adds keys does not make them legal:
    # it selects the simple/named form, whose ownership set excludes them.
    expect_400(lambda: canonical({"type": "auto", "tools": [FN_ALPHA]}), needs=("tools",))
    expect_400(lambda: canonical({"type": "alpha", "tools": [FN_ALPHA]}), needs=("tools",))


def test_e_key_ownership_typo_keys_are_rejected_with_a_named_reason():
    """A typo is not a silently ignored key; the message has to carry it."""
    for form_id, raw, _owned, _mode in KEY_OWNERSHIP_TABLE:
        for typo in ("functoin", "allowed_tool", "modes"):
            if typo in raw:
                continue
            expect_400(
                lambda typo=typo, raw=raw: canonical({**copy.deepcopy(raw), typo: "x"}),
                needs=(typo,),
                where=f"{form_id} with typo key {typo!r}",
            )


def test_e_flat_mode_and_tools_are_legal_only_at_level_2():
    """
    ``mode``/``tools`` belong to the flat ``allowed_tools`` form alone.

    ``{"type": "required", "tools": [a]}`` is *not* a subset over all tools: the
    subset was silently widened because the level-2 fields were read late. Every
    level that does not own the pair must reject it.
    """
    expect_400(
        lambda: canonical({"type": "required", "tools": [FN_ALPHA]}),
        needs=("tools",),
        where="required beside tools",
    )
    expect_400(
        lambda: canonical({"type": "auto", "mode": "required"}),
        needs=("mode",),
        where="auto beside mode",
    )
    expect_400(
        lambda: canonical({"type": "none", "tools": [FN_ALPHA]}),
        needs=("tools",),
        where="none beside tools",
    )
    expect_400(
        lambda: canonical(
            {
                "type": "function",
                "function": {"name": "alpha"},
                "mode": "required",
                "tools": [FN_ALPHA],
            }
        ),
        needs=("mode",),
        where="named choice beside the flat subset fields",
    )
    expect_400(
        lambda: canonical({"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}, "mode": "required"}),
        needs=("mode",),
        where="nested allowed_tools beside a flat mode",
    )
    expect_400(
        lambda: canonical({"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}, "tools": [FN_BETA]}),
        needs=("tools",),
        where="nested allowed_tools beside flat tools",
    )


def test_e_flat_form_stays_valid_with_exactly_its_own_keys():
    """Positive control for the level-2 rule: the flat pair is legal where it belongs."""
    flat = canonical({"type": "allowed_tools", "mode": "required", "tools": [FN_ALPHA]})

    assert_canonical_state(flat, mode="allowed", allowed_names=("alpha",), requires_call=True)


# ---------------------------------------------------------------------------
# F) Dual names and allowed_tools hygiene
# ---------------------------------------------------------------------------


def test_f_a_conflicting_second_name_is_rejected():
    """
    ``function.name`` and flat ``name`` are one name in two spellings.

    Nested-first reading dropped the flat one, so this pins that disagreement is a
    conflict naming both names, not a silent precedence.
    """
    message = expect_400(
        lambda: canonical({"type": "function", "function": {"name": "alpha"}, "name": "beta"}),
        needs=("name", "alpha", "beta"),
        where="function.name=alpha + name=beta",
    )
    assert message


def test_f_agreeing_second_name_is_valid():
    """Positive control: the same name twice is one declaration, not a conflict."""
    state_ = canonical({"type": "function", "function": {"name": "alpha"}, "name": "alpha"})

    assert_canonical_state(state_, mode="named", single_name="alpha", requires_call=True)


def test_f_allowed_tools_rejects_every_unusable_entry():
    """
    A subset is all-or-nothing.

    ``[{"type": "web_search"}, alpha]`` used to drop the hosted entry and keep
    alpha, which silently *widened* what the client allowed. The same goes for a
    scalar, a nameless declaration and a hosted tool.
    """
    for tools, label in (
        ([{"type": "web_search"}, FN_ALPHA], "hosted beside a function"),
        ([1, "x", None, FN_ALPHA], "scalars beside a function"),
        ([{"type": "function"}, FN_ALPHA], "nameless beside a function"),
        ([{"type": "function", "function": {}}, FN_ALPHA], "empty name beside a function"),
        ([FN_ALPHA, "alpha"], "bare string beside a function"),
    ):
        expect_400(
            lambda tools=tools: canonical({"type": "allowed_tools", "tools": tools}),
            needs=("tools",),
            where=f"flat allowed_tools with {label}",
        )
        expect_400(
            lambda tools=tools: canonical({"allowed_tools": {"mode": "auto", "tools": tools}}),
            needs=("tools",),
            where=f"nested allowed_tools with {label}",
        )


def test_f_allowed_tools_empty_list_is_rejected():
    """An empty subset is not "no restriction"; it is an unsatisfiable request."""
    for raw in (
        {"type": "allowed_tools", "tools": []},
        {"allowed_tools": {"mode": "auto", "tools": []}},
        {"allowed_tools": {"mode": "required", "tools": []}},
    ):
        expect_400(lambda raw=raw: canonical(raw), needs=("tools",), where=f"empty tools in {raw!r}")


def test_f_allowed_tools_duplicates_are_deduplicated_keeping_order():
    """Pinned: duplicates collapse to one entry, in the client's order."""
    state_ = canonical({"type": "allowed_tools", "tools": [FN_BETA, FN_ALPHA, FN_BETA]})

    assert_canonical_state(state_, mode="allowed", allowed_names=("beta", "alpha"))


def test_f_positive_control_a_usable_subset_is_accepted():
    """Positive control for the hygiene axis: every usable entry stays allowed."""
    state_ = canonical({"type": "allowed_tools", "mode": "required", "tools": [FN_ALPHA, FN_BETA]})

    assert_canonical_state(
        state_, mode="allowed", allowed_names=("alpha", "beta"), requires_call=True
    )


def test_f_overlapping_function_name_and_allowed_tools_is_rejected():
    """
    A single name and a subset are contradictory, even when the name is inside it.

    ``allowed_tools`` is not a filter applied *after* a named choice; honouring the
    name and dropping the subset (or the reverse) is the silent rewrite this axis
    forbids. Both spellings and both orders are covered.
    """
    spec = {"mode": "auto", "tools": [FN_ALPHA, FN_BETA]}

    expect_400(
        lambda: canonical({"type": "function", "function": {"name": "alpha"}, "allowed_tools": spec}),
        needs=("allowed_tools", "function"),
        where="function.name beside a subset containing it",
    )
    expect_400(
        lambda: canonical({"type": "allowed_tools", "allowed_tools": spec, "function": {"name": "alpha"}}),
        needs=("allowed_tools", "name"),
        where="type allowed_tools, nested subset and function.name",
    )
    expect_400(
        lambda: canonical({"type": "allowed_tools", "name": "alpha", "mode": "auto", "tools": [FN_ALPHA]}),
        needs=("allowed_tools", "name"),
        where="flat subset beside a flat name",
    )
    expect_400(
        lambda: canonical({"allowed_tools": spec, "name": "alpha"}),
        needs=("allowed_tools", "name"),
        where="typeless subset beside a flat name",
    )


def test_f_a_name_beside_a_simple_type_is_rejected():
    """A name beside ``auto``/``none``/``required`` is the same conflict, on the flat spelling."""
    for simple in SIMPLE_MODES:
        expect_400(
            lambda simple=simple: canonical({"type": simple, "name": "alpha"}),
            needs=(simple, "name"),
            where=f"flat name beside type {simple!r}",
        )


# ---------------------------------------------------------------------------
# G) Tool emulation consumes the canonical state, not the raw declaration
# ---------------------------------------------------------------------------


def test_g_tool_emulation_names_only_from_a_canonical_state():
    """
    ``_extract_specific_tool_name`` may resolve a name from a canonical state only.

    Reading ``function``/``name`` off the raw client dict there is a second,
    weaker interpretation of the same request (and the one that dropped the flat
    name); the emulation prompt must be driven by the canonical state.
    """
    tool_emulation = pytest.importorskip("academicai.tool_emulation")
    extractor = getattr(tool_emulation, "_extract_specific_tool_name", None) or getattr(
        tool_emulation, "extract_specific_tool_name", None
    )
    assert extractor is not None, (
        "academicai.tool_emulation must expose _extract_specific_tool_name (or its successor) "
        "so the emulation prompt can be driven from the canonical state"
    )

    named = canonical({"type": "function", "function": {"name": "alpha"}})
    assert extractor(named) == "alpha", (
        f"a canonical named state must resolve to 'alpha', got {extractor(named)!r}"
    )

    for label, choice in (
        ("auto", canonical("auto")),
        ("none", canonical("none")),
        ("required", canonical("required")),
        ("allowed", canonical({"type": "allowed_tools", "tools": [FN_ALPHA, FN_BETA]})),
    ):
        assert extractor(choice) is None, (
            f"mode {label} is not a single named tool, but the extractor returned {extractor(choice)!r}"
        )


def test_g_tool_emulation_does_not_interpret_the_raw_declaration():
    """
    A raw client dict must not name a tool in the emulation layer.

    If it does, the emulation reads a second interpretation of the request beside
    the canonical one — the defect this axis pins.
    """
    tool_emulation = pytest.importorskip("academicai.tool_emulation")
    extractor = getattr(tool_emulation, "_extract_specific_tool_name", None) or getattr(
        tool_emulation, "extract_specific_tool_name", None
    )
    assert extractor is not None

    for raw in (
        {"type": "function", "function": {"name": "alpha"}},
        {"name": "alpha"},
        {"type": "function", "function": {"name": "alpha"}, "name": "beta"},
        {"type": "required", "tools": [FN_ALPHA]},
    ):
        assert extractor(raw) is None, (
            f"the emulation layer resolved a name from the raw declaration {raw!r} "
            f"({extractor(raw)!r}); it must read the canonical state only"
        )


# ---------------------------------------------------------------------------
# H) The canonical function is the only place *interpreting* the raw keys
# ---------------------------------------------------------------------------

ENFORCEMENT_MODULE = Path(tool_choice_enforcement.__file__)
RAW_CHOICE_KEYS = frozenset({"type", "allowed_tools", "function", "name", "mode"})


def reachable_functions(functions: dict[str, ast.AST], entries: list[str]) -> set[str]:
    """``entries`` plus everything they reach through direct calls, transitively."""
    reached: set[str] = set()
    pending = list(entries)
    while pending:
        name = pending.pop()
        if name in reached or name not in functions:
            continue
        reached.add(name)
        for child in own_nodes(functions[name]):
            if isinstance(child, ast.Call):
                callee = child.func
                if isinstance(callee, ast.Name):
                    pending.append(callee.id)
                elif isinstance(callee, ast.Attribute):
                    pending.append(callee.attr)
    return reached


def raw_receivers_for() -> frozenset[str]:
    """
    Names under which a function can hold a *client tool choice*.

    Deliberately not "every parameter": ``function``/``name``/``type`` are ordinary
    keys of tool *definitions* and message records, so only a recognisably
    choice-named parameter counts. Otherwise the guard flags unrelated request
    shapes and stops naming real offenders.

    The honest limit of the *name-based* guards: they only see these names. A
    reader that stores the declaration under any other name walks through them --
    that is why the key-agnostic scans below exist, and why the docs say
    "no read through the listed receiver names" rather than "no read at all".

    **Declared blind spots** (measured in review round 6, not guessed):
    * a read on a receiver that is not a bare ``Name`` -- ``self.tool_choice.get``,
      a call result, an attribute chain -- is not followed;
    * a read in a **class body** outside any function is not seen, because the
      walk visits function nodes only;
    * iteration over ``some_dict.items()`` and ``operator.itemgetter("type")``
      are calls but not constant-key ``.get``/``[]`` reads;
    * dynamic key construction, ``**payload`` unpacking, ``getattr``, ``pop``,
      ``setdefault`` and ``in`` are not reads of the kind this guard models.

    None of these is a runtime hole in the proxy: the HTTP path always reaches
    ``translate_tool_choice``. They are limits of what the *structural pin* can
    prove, declared so that no sentence claims more than the guard measures.
    """
    return frozenset({"tool_choice", "raw", "choice", "spec", "decision", "body"})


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


def receiver_agnostic_raw_reads(node: ast.AST) -> set[str]:
    """
    Keys of ``RAW_CHOICE_KEYS`` read from **any** receiver name inside ``node``.

    The name-based guard above only sees the receivers it is told about, so a
    reader that renames its parameter (``payload.get("type")``) walks straight
    through it -- a mutation that survived the whole T1d suite. This scan is
    deliberately blunt: it flags *every* constant-key ``.get``/``[]`` on those
    keys, whatever the variable is called.

    ``function`` and ``name`` are ordinary keys of tool *definitions* and message
    records, so this blunt form is only used where such shapes do not occur: in
    the emulation helpers that build a prompt from one choice value.
    """
    return _agnostic_reads(node, RAW_CHOICE_KEYS)


#: Keys that only a client *choice* declares. ``function``/``name``/``type`` are
#: far too common to be scanned name-agnostically across a package (tool
#: definitions and message records use them everywhere); these two are not.
CHOICE_ONLY_KEYS = frozenset({"allowed_tools", "mode"})


def _agnostic_reads(node: ast.AST, keys: frozenset[str]) -> set[str]:
    """Constant-key ``.get``/``[]`` reads of ``keys`` on any name inside ``node``."""
    reads: set[str] = set()
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "get"
            and child.args
            and isinstance(child.args[0], ast.Constant)
            and child.args[0].value in keys
        ):
            reads.add(str(child.args[0].value))
        elif (
            isinstance(child, ast.Subscript)
            and isinstance(child.slice, ast.Constant)
            and child.slice.value in keys
        ):
            reads.add(str(child.slice.value))
    return reads


def _qualified_name(node: ast.AST, parents: dict[int, str]) -> str:
    """
    ``Klasse.methode`` für eine Methode, sonst der blosse Funktionsname.

    Der Qualifizierer ist der Kern von Review-Runde 6 (F1/F2): ein blosser Name
    macht eine gleichnamige Methode in einer *anderen* Klasse mit-frei, und ein
    Dict nach blossem Namen verschluckt bei Doppelnamen die frühere Definition.
    """
    prefix = parents.get(id(node), "")
    return f"{prefix}.{node.name}" if prefix else node.name


def all_functions(tree: ast.Module) -> list[tuple[str, ast.AST]]:
    """
    **Jede** Definition als ``(qualifizierter_name, node)``, inklusive Methoden.

    Eine Liste, kein Dict: zwei Definitionen gleichen Namens sind zwei Knoten, und
    ein Dict behielte still nur die letzte. Genau diese Lücke fand Review-Runde 5
    (sieben ``__init__`` in ``errors.py``) und Runde 6 (F1: der Route-Guard nutzte
    weiterhin den Dict und übersah die erste Definition; F2: eine Allowlist nach
    blossem Namen befreite eine gleichnamige Methode in einer anderen Klasse).

    Der Qualifizierer wird über die AST-Elternkette gebildet: eine Funktion
    innerhalb einer Klasse heisst ``Klasse.funktion``, eine verschachtelte
    Funktion ``outer.inner``.
    """
    parents: dict[int, str] = {}
    found: list[tuple[str, ast.AST]] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}.{child.name}" if prefix else child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified = f"{prefix}.{child.name}" if prefix else child.name
                found.append((qualified, child))
                # Verschachtelte Funktionen mit eigenem Qualifizierer erfassen.
                walk(child, qualified)
            else:
                walk(child, prefix)

    walk(tree, "")
    return found


def tree_functions(tree: ast.Module) -> dict[str, ast.AST]:
    """
    Qualifizierter Name -> node, für Aufrufer, die eine Map brauchen.

    Nur noch nachrangig: Scannen muss über :func:`all_functions` laufen, weil
    jeder Dict-Zugriff bei Namensgleichheit Definitionen verliert.
    """
    return {qualified: node for qualified, node in all_functions(tree)}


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


def test_h_app_and_responses_do_not_read_the_raw_choice_keys():
    """
    ``app.py`` and ``responses.py`` consume only the canonical state.

    Reading a raw choice key there means a second, weaker interpretation exists
    next to the canonical one — the defect class this restructure removes.
    """
    offenders: list[str] = []

    for relative in ("app.py", "responses.py"):
        path = ENFORCEMENT_MODULE.parent.joinpath(relative)
        assert path.exists(), f"{relative} is missing; the route guard cannot inspect it"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # `all_functions`, not the name-keyed dict: review round 6 (F1) showed
        # that a duplicated function name in a route module hid the first
        # definition, and this guard is the only one covering type/function/name
        # there.
        for qualified, node in all_functions(tree):
            reads = raw_key_reads(node, raw_receivers_for())
            if reads:
                offenders.append(f"{relative}:{qualified} reads {sorted(reads)}")

    assert not offenders, (
        "a route module still interprets the raw tool_choice keys instead of consuming the "
        "canonical state: " + "; ".join(offenders)
    )


def test_h_no_other_package_module_reads_a_choice_only_key():
    """
    Every module under ``academicai/`` is scanned for the keys that only a client
    *choice* declares.

    This is the honest, non-vacuous package-wide claim. ``function`` / ``name`` /
    ``type`` appear in tool definitions and message records everywhere, so a
    name-agnostic scan for those would flag half the package; ``allowed_tools`` and
    ``mode`` are declared by a tool choice and nothing else. A reader that renames
    its variable therefore cannot hide from **this** scan, whichever module it
    lives in.

    The limits, stated rather than implied:
    * ``type`` / ``function`` / ``name`` outside the enforcement module are only
      covered through the choice-named receivers (see the route guard);
    * attribute access (``getattr``), ``pop``/``setdefault``/``in`` and dynamic key
      construction are not constant-key ``.get``/``[]`` reads and are not seen.
    """
    offenders: list[str] = []
    inspected: list[str] = []
    enforcement_name = ENFORCEMENT_MODULE.name

    for path in sorted(ENFORCEMENT_MODULE.parent.glob("*.py")):
        inspected.append(path.name)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = tree_functions(tree)

        if path.name == enforcement_name:
            # The enforcement module legitimately *interprets* the declaration;
            # the companion tests name every reader it may have. Qualified names,
            # so a method that merely shares a helper's name is not exempt.
            allowed = reachable_functions(functions, [CANONICAL_NAME]) | {
                "limit_tool_choice_subset"
            }
        else:
            allowed = set()

        for qualified, node in all_functions(tree):
            reads = _agnostic_reads(node, CHOICE_ONLY_KEYS)
            if reads and qualified not in allowed:
                offenders.append(f"{path.name}:{qualified} reads {sorted(reads)}")

    assert inspected, "the package-wide guard found no modules to inspect"
    assert not offenders, (
        "a module reads a key that only a client tool_choice declares, without being the "
        "named enforcement path: " + "; ".join(offenders)
    )

    # Non-vacuity: the scan must see a renamed reader when one exists.
    probe = ast.parse("def probe(payload):\n    return payload.get('allowed_tools')\n")
    assert _agnostic_reads(probe, CHOICE_ONLY_KEYS) == {"allowed_tools"}, (
        "the package-wide scan is blind; it would not catch a renamed reader"
    )


def test_h_the_enforcement_module_names_every_raw_reader():
    """
    Inside the enforcement module every raw-key reader is named and bounded.

    Two readers may exist: the canonical path and its delegated helpers, and
    ``limit_tool_choice_subset``, which inspects the *envelope* of a subset so a
    hostile body is refused before interpretation. Anything else reading those keys
    is an unnamed third path -- exactly the defect class six review rounds kept
    finding.

    Two mechanisms, two honest limits:
    * the name-based pass sees every read through the listed receiver names,
      including ``function``/``name``/``type``;
    * the choice-only pass is name-agnostic, so it also sees a renamed receiver --
      but only for ``allowed_tools``/``mode``.

    So this test proves: no read through the listed names, and no name-agnostic read
    of the two choice-only keys. It does **not** prove "exactly one reader", and the
    suite does not claim it.
    """
    functions = tree_functions(ast.parse(ENFORCEMENT_MODULE.read_text(encoding="utf-8")))
    assert CANONICAL_NAME in functions, (
        f"{ENFORCEMENT_MODULE.name} has no {CANONICAL_NAME}(...); the raw keys have no single "
        f"owner, so every branch keeps interpreting a different subset"
    )

    allowed_readers = reachable_functions(functions, [CANONICAL_NAME]) | {
        "limit_tool_choice_subset"
    }
    raw_receivers = raw_receivers_for()
    offenders: list[str] = []
    for qualified, node in all_functions(
        ast.parse(ENFORCEMENT_MODULE.read_text(encoding="utf-8"))
    ):
        if qualified in allowed_readers:
            continue
        reads = raw_key_reads(node, raw_receivers)
        reads |= _agnostic_reads(node, CHOICE_ONLY_KEYS)
        if reads:
            offenders.append(f"{qualified} reads {sorted(reads)}")

    assert not offenders, (
        f"{ENFORCEMENT_MODULE.name} interprets the raw client keys outside the named "
        f"readers: " + "; ".join(offenders)
    )

    # Non-vacuity: the canonical path must read the declaration *jointly*. A
    # canonical that only ever looked at one key would reproduce the sequential
    # defect.
    joint: set[str] = set()
    for name in reachable_functions(functions, [CANONICAL_NAME]):
        joint |= raw_key_reads(functions[name], raw_receivers)
        joint |= _agnostic_reads(functions[name], CHOICE_ONLY_KEYS)
    for group in ({"type"}, {"allowed_tools"}, {"function", "name"}):
        assert joint & group, (
            f"{CANONICAL_NAME} reads the client declaration without ever looking at "
            f"{sorted(group)}; the whole declaration must be read in one place, which is "
            f"exactly what the sequential branches each failed to do"
        )


def test_h_the_named_envelope_reader_reads_only_the_subset_container():
    """
    ``limit_tool_choice_subset`` may inspect the subset envelope, nothing else.

    It exists so the HTTP guard can refuse an oversized subset before the
    declaration is interpreted (review MAJOR-1). It must not grow into a second
    interpreter: no ``mode``, no ``function``/``name``/``type``. This is pinned
    name-agnostically, so a local alias cannot hide a widening.
    """
    functions = tree_functions(ast.parse(ENFORCEMENT_MODULE.read_text(encoding="utf-8")))
    budget_reader = "limit_tool_choice_subset"
    assert budget_reader in functions, (
        f"{budget_reader} is the named envelope reader; if it was renamed, update this pin "
        "instead of widening the exemption"
    )

    reads = _agnostic_reads(functions[budget_reader], RAW_CHOICE_KEYS)
    assert reads <= {"allowed_tools"}, (
        f"{budget_reader} reads {sorted(reads)}; it may inspect the subset container only, "
        "never a choice decision (mode/function/name/type)"
    )


def test_h_a_renamed_parameter_reader_in_the_emulation_helpers_is_caught():
    """
    Kill the mutation that survived the whole T1d suite.

    ``tool_emulation._requires_tool_call`` could read ``payload.get("type")`` and
    every test still passed, because the name-based guard only followed receivers
    called tool_choice/raw/choice/spec/decision. The helpers that take a *tool
    choice* must never interpret it themselves -- they consume the canonical
    state. This scan is receiver-agnostic, so a renamed variable cannot hide.

    Scope: the functions that receive a ``tool_choice``. The other helpers in this
    module legitimately read ``name``/``type``/``function`` from tool
    *definitions* and parsed responses; flagging those would be noise, not a
    finding, and the mutation we must kill lives exactly in the choice helpers.
    """
    emulation = ENFORCEMENT_MODULE.parent / "tool_emulation.py"
    assert emulation.exists(), "tool_emulation.py is missing; the guard cannot inspect it"
    functions = tree_functions(ast.parse(emulation.read_text(encoding="utf-8")))

    choice_helpers = [
        name
        for name, node in functions.items()
        if "tool_choice" in [arg.arg for arg in node.args.args]
    ]
    assert choice_helpers, (
        "no function in tool_emulation.py takes a tool_choice parameter; the guard would be "
        "vacuous"
    )

    # Every function in the module is scanned name-agnostically. The only
    # exceptions are the helpers that read a tool *definition* or an already
    # parsed response -- they never receive a tool_choice. That allowlist is
    # named, and the companion assertion proves none of them takes a tool_choice,
    # so a renamed reader cannot hide by moving into one of them.
    tool_definition_readers = {
        "_format_param_type",
        "_compact_tool_def",
        "_normalize_tool_call_entry",
        "parse_json_mode_response",
        "parse_tool_calls",
        "parse_tool_call",
        "format_arbitrary_json_for_humans",
        "build_tool_calls_response",
        "build_tool_calls_sse_chunks",
        "apply_post_tool_guard",
    }
    # Keyed by the **qualified** name: a method in another class that merely shares
    # one of these names is not exempt (review round 6, F2).
    known = dict(all_functions(ast.parse(emulation.read_text(encoding="utf-8"))))
    for qualified in sorted(tool_definition_readers):
        assert qualified in known, (
            f"{qualified} is on the tool-definition allowlist but no longer exists; prune the "
            "list instead of letting it drift"
        )
        receives = [arg.arg for arg in known[qualified].args.args]
        assert "tool_choice" not in receives, (
            f"{qualified} takes a tool_choice but is allowlisted as a tool-definition reader; "
            "it would hide a real reader"
        )

    # Every function in the module is scanned, not only the entry points: that is
    # what kills a renamed reader one hop away (E7: `_requires_tool_call`
    # delegating to `_peek_type(value)`). The call-graph walk below is therefore
    # redundant for coverage -- it is kept only to name which functions are
    # *reachable* from a choice helper. Scan scope, honestly: whole module.
    covered = reachable_functions(functions, choice_helpers)

    offenders = [
        f"{qualified} reads {sorted(reads)}"
        for qualified, node in all_functions(ast.parse(emulation.read_text(encoding="utf-8")))
        for reads in (receiver_agnostic_raw_reads(node),)
        if reads and qualified not in tool_definition_readers
    ]
    assert not offenders, (
        "tool_emulation.py interprets the raw tool_choice keys instead of consuming the "
        "canonical state: " + "; ".join(offenders)
    )

    # Non-vacuity: the scan must see a renamed reader when one exists, and the
    # call graph must actually include a delegate.
    probe = ast.parse("def probe(payload):\n    return payload.get('type')\n")
    probe_reads = receiver_agnostic_raw_reads(probe)
    assert probe_reads == {"type"}, (
        "the receiver-agnostic scan is blind to a renamed parameter; it would not catch the "
        f"mutation it exists for (saw {sorted(probe_reads)})"
    )
    delegate = ast.parse(
        "def outer(tool_choice):\n"
        "    return inner(tool_choice)\n"
        "def inner(value):\n"
        "    return value.get('type')\n"
    )
    delegate_functions = tree_functions(delegate)
    assert "inner" in reachable_functions(delegate_functions, ["outer"]), (
        "the call-graph walk does not follow a one-hop delegate; E7 would survive again"
    )
