"""
Spec T1d — strict input schema: the translation table *is* the contract.

Why this file exists
--------------------
Six review rounds found the same defect class at a different key: a level read
the keys it knew and silently ignored the rest. T1b collapsed the sequential
branches into one canonical normalizer, T1c added a top-level ownership table —
and the next review found the same hole one level down, inside ``allowed_tools``
and inside tool entries. Refining the whitelist a third time would very likely
find the hole on the next level again.

T1d therefore replaces "a whitelist per level, maintained by hand" with two
layers, both total:

    TOOL_CHOICE_FORMS              the table: one row per accepted form
    translate_tool_choice(raw)     table -> canonical state, or 400
    validate_canonical(state)      canonical state in, validated state out

A row declares, at **every** level of the raw declaration:

    form_id       a stable identifier (test ids, messages) — unique
    top_keys      the frozenset of top-level keys the form owns
    nested        path -> frozenset of keys owned by the object at that path
    value_types   full dotted path -> expected Python type (or tuple of types)
    matches       path -> the literal value(s) that select this row (may be empty)
    mode          the canonical ``mode`` the row produces
    example       one valid raw declaration for the row, so it is executable

Paths are dotted from the raw root. A list of objects is written with a ``[]``
suffix (``allowed_tools.tools[]``) or as a bare key (``allowed_tools.tools``);
both mean the same level, which is why :func:`canonical_path` normalizes them.
``value_types`` covers top-level keys too, so every owned key has a declared
type: a key without a type, or a type without a key, is an incomplete row.

``matches`` is what tells apart rows that own the same key set — the three
simple forms all own exactly ``{"type"}`` and all expect a string. Accepted
values are written lowercase because the matcher normalizes ``type`` values
(``strip`` + ``lower``) before comparing, which is exactly why ``{"type":
"AUTO"}`` still matches. Rows with distinct key sets may leave ``matches``
empty; rows sharing a key set may not.

The generic matcher
-------------------
A table is only a contract if the matcher reads it, so this suite pins, at
source level (ast), that the translate function and the helpers it calls
reference ``TOOL_CHOICE_FORMS`` and do not decide the form in a sequential
``if``/``elif`` chain over form names. A dispatch on the *matched row* is
tolerated: a row is data, a row is not a code path.

Damage the contract must prevent (all asserted below)
-----------------------------------------------------
* a foreign key at any level is a 400 naming the **full path**
  (``allowed_tools.Mode``, ``tools[0].foo``, ``function.bogus``);
* JSON keys are case-sensitive — ``Mode`` / ``modes`` / ``Tools`` are typos, not
  aliases. Only ``type`` **values** are normalized;
* an uninterpretable value is never "it declared nothing": ``function: "alpha"``
  is a 400 naming ``function`` and the expected type, not an ``auto``;
* ``function.name`` and the flat ``name`` are one name in two spellings. A
  disagreement is a 400 at top level **and** at tool-entry level. *Identical*
  duplication is accepted and documented here as one declaration — the client
  repeated the same name, which loses no information;
* ``allowed_tools.tools`` is all-or-nothing: an entry with an unknown key makes
  the whole subset a 400 instead of being dropped (dropping it would *widen*
  what the client allowed).

Red intent
----------
``translate_tool_choice``, ``validate_canonical`` and ``TOOL_CHOICE_FORMS`` do
not exist yet. Every access goes through a lazy resolver, so each test fails on
its own with an ``AttributeError`` rather than collapsing the file into a
collection error. That is the intended Red for this dispatch. Nothing here
patches the existing normalizer: the contract is defined from the outside in.

Mutation probe (section I)
--------------------------
Removing the row for a form must make that form unrecognised, and loosening one
row's declared key set must make a previously rejected key acceptable. Both
probes assert the same call *before* and *after* the in-memory mutation, so a
translate that ignored the table fails the "after" half and a translate with a
hardcoded whitelist fails it too. The probes also state a contract requirement:
the table is read per call from the module global, so extending the schema stays
a data change, not a code change.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

import academicai.tool_choice_enforcement as tool_choice_enforcement
from academicai.errors import AcademicAIError

# ---------------------------------------------------------------------------
# Contract seam
# ---------------------------------------------------------------------------

MODULE = tool_choice_enforcement
TABLE_NAME = "TOOL_CHOICE_FORMS"
TRANSLATE_NAME = "translate_tool_choice"
VALIDATE_NAME = "validate_canonical"

STATE_FIELDS = ("mode", "single_name", "allowed_names", "parallel_ok", "requires_call")
ROW_FIELDS = ("form_id", "top_keys", "nested", "value_types", "matches", "mode", "example")

CANONICAL_MODES = ("auto", "none", "required", "named", "allowed")

# The key names a raw client declaration may use. The table may not invent
# vocabulary: a typo inside the table would make the strict schema permissive in
# a way no test case would catch.
RAW_KEY_VOCABULARY = frozenset(
    {"type", "function", "name", "mode", "tools", "allowed_tools"}
)

# Form words that would signal a hand-written dispatch if the matcher compared
# them one by one. Row ids are added to this vocabulary at assertion time.
LEGACY_FORM_WORDS = frozenset({"simple", "named", "allowed", "allowed_flat", "allowed_nested"})

ERROR_CODES = frozenset(
    {MODULE.UNSUPPORTED_TOOL_CHOICE, MODULE.TOOL_CHOICE_VIOLATION}
)

_MISSING = object()


def translation_table() -> Any:
    """The in-memory table; ``AttributeError`` while the contract does not exist (Red)."""
    table = getattr(MODULE, TABLE_NAME, _MISSING)
    if table is _MISSING:
        raise AttributeError(
            f"{MODULE.__name__} must expose {TABLE_NAME}: a sequence of rows that each declare "
            "their top-level keys, every nested object's keys and every key's expected type"
        )
    return table


def translate(raw: Any) -> Any:
    """Call the table-driven translator; ``AttributeError`` while it does not exist (Red)."""
    translator = getattr(MODULE, TRANSLATE_NAME, _MISSING)
    if translator is _MISSING:
        raise AttributeError(
            f"{MODULE.__name__} must expose {TRANSLATE_NAME}(raw): the single table-driven "
            "reader of the raw client declaration"
        )
    return translator(copy.deepcopy(raw))


def validate_canonical(state: Any) -> Any:
    """Call the canonical validator; ``AttributeError`` while it does not exist (Red)."""
    validator = getattr(MODULE, VALIDATE_NAME, _MISSING)
    if validator is _MISSING:
        raise AttributeError(
            f"{MODULE.__name__} must expose {VALIDATE_NAME}(state): it reads only the five "
            "canonical fields, never the raw declaration"
        )
    return validator(state)


# ---------------------------------------------------------------------------
# Reading the table
# ---------------------------------------------------------------------------


def rows() -> list[Any]:
    """The table as a list, with the "sequence, not mapping" check the contract asks for."""
    table = translation_table()
    assert not isinstance(table, Mapping), (
        f"{TABLE_NAME} must be a sequence of rows, not the mapping {type(table).__name__}: a "
        "mapping keyed by form name invites a lookup instead of a generic match"
    )
    assert isinstance(table, Sequence) and not isinstance(table, (str, bytes)), (
        f"{TABLE_NAME} must be an ordered sequence of rows, got {type(table).__name__}"
    )
    return list(table)


def row_field(row: Any, field: str) -> Any:
    """One declared field of a row, tolerating mapping / namedtuple / dataclass rows."""
    if isinstance(row, Mapping):
        assert field in row, (
            f"table row {row!r} does not declare {field!r}; every row must declare "
            f"{list(ROW_FIELDS)}"
        )
        return row[field]
    if hasattr(row, field):
        return getattr(row, field)
    pytest.fail(
        f"table row {row!r} does not declare {field!r} (as attribute or key); every row must "
        f"declare {list(ROW_FIELDS)}"
    )


def form_id(row: Any) -> str:
    """The stable row id."""
    value = row_field(row, "form_id")
    assert isinstance(value, str) and value.strip(), (
        f"a table row declares the form_id {value!r}; it must be a non-empty string"
    )
    return value


def top_keys(row: Any) -> frozenset[str]:
    """The top-level key set a row owns (empty only for a form that owns no keys)."""
    declared = row_field(row, "top_keys")
    assert isinstance(declared, (frozenset, set, tuple, list)), (
        f"row {form_id(row)!r}: top_keys must be a key set, got {declared!r}"
    )
    keys = frozenset(declared)
    assert all(isinstance(key, str) for key in keys), (
        f"row {form_id(row)!r}: top_keys must be a set of strings, got {declared!r}"
    )
    assert keys <= RAW_KEY_VOCABULARY, (
        f"row {form_id(row)!r} owns {sorted(keys - RAW_KEY_VOCABULARY)}, which is not part of the "
        f"raw vocabulary {sorted(RAW_KEY_VOCABULARY)}; a typo in the table would make the schema "
        "permissive rather than strict"
    )
    return keys


def nested_keys(row: Any) -> dict[str, frozenset[str]]:
    """path -> the keys owned by the nested object at that path (empty when there is none)."""
    declared = row_field(row, "nested")
    if declared is None:
        return {}
    assert isinstance(declared, Mapping), (
        f"row {form_id(row)!r}: nested must map a path to its owned key set, got {declared!r}"
    )
    result: dict[str, frozenset[str]] = {}
    for path, keys in declared.items():
        assert isinstance(path, str) and path.strip(), (
            f"row {form_id(row)!r}: nested path {path!r} is not a usable path"
        )
        key_set = frozenset(keys)
        assert key_set and all(isinstance(key, str) for key in key_set), (
            f"row {form_id(row)!r}: nested path {path!r} declares {keys!r}; expected a non-empty "
            "set of string keys"
        )
        assert key_set <= RAW_KEY_VOCABULARY, (
            f"row {form_id(row)!r}: nested path {path!r} owns "
            f"{sorted(key_set - RAW_KEY_VOCABULARY)}, outside the raw vocabulary"
        )
        result[path] = key_set
    return result


def value_types(row: Any) -> dict[str, Any]:
    """full dotted path -> expected Python type (or a tuple of types)."""
    declared = row_field(row, "value_types")
    if declared is None:
        return {}
    assert isinstance(declared, Mapping), (
        f"row {form_id(row)!r}: value_types must map a path to a type, got {declared!r}"
    )
    for path, expected in declared.items():
        assert isinstance(path, str) and path.strip(), (
            f"row {form_id(row)!r}: value_types path {path!r} is not usable"
        )
        candidates = expected if isinstance(expected, tuple) else (expected,)
        assert candidates and all(isinstance(candidate, type) for candidate in candidates), (
            f"row {form_id(row)!r}: path {path!r} declares {expected!r}; expected a Python type "
            "or a tuple of types"
        )
    return dict(declared)


def row_matches(row: Any) -> dict[str, tuple[str, ...]]:
    """
    path -> the literal value(s) that select this row. Lowercase by convention.

    May be empty for a row whose key set is unique; rows sharing a key set must
    say what distinguishes them (asserted in section A).
    """
    declared = row_field(row, "matches")
    if declared is None:
        return {}
    assert isinstance(declared, Mapping), (
        f"row {form_id(row)!r}: matches must map a path to accepted value(s), got {declared!r}"
    )
    result: dict[str, tuple[str, ...]] = {}
    for path, accepted in declared.items():
        assert isinstance(path, str) and path.strip(), (
            f"row {form_id(row)!r}: matches path {path!r} is not usable"
        )
        values = (accepted,) if isinstance(accepted, str) else tuple(accepted)
        assert values and all(isinstance(value, str) for value in values), (
            f"row {form_id(row)!r}: matches[{path!r}] declares {accepted!r}; expected a string or "
            "a tuple of strings"
        )
        result[path] = tuple(value.strip().lower() for value in values)
    return result


def row_mode(row: Any) -> str:
    """The canonical mode the row produces."""
    declared = row_field(row, "mode")
    assert declared in CANONICAL_MODES, (
        f"row {form_id(row)!r} declares mode {declared!r}; expected one of {list(CANONICAL_MODES)}"
    )
    return declared


def row_example(row: Any) -> Any:
    """The row's one valid raw declaration, deep-copied so rows cannot share state."""
    return copy.deepcopy(row_field(row, "example"))


def canonical_path(path: str) -> str:
    """``tools`` / ``tools[]`` / ``tools[0]`` all name the same level."""
    segments = []
    for segment in path.split("."):
        normalized = segment.replace("[0]", "")
        if normalized.endswith("[]"):
            normalized = normalized[:-2]
        segments.append(normalized)
    return ".".join(segments)


def resolve(example: Any, path: str) -> list[Mapping]:
    """Every object reached by a dotted table path (a list of objects is traversed)."""
    nodes: list[Any] = [example]
    for segment in path.split("."):
        key = segment[:-2] if segment.endswith("[]") else segment
        reached: list[Any] = []
        for node in nodes:
            if not isinstance(node, Mapping) or key not in node:
                continue
            value = node[key]
            if isinstance(value, list):
                reached.extend(entry for entry in value if isinstance(entry, Mapping))
            elif isinstance(value, Mapping):
                reached.append(value)
        nodes = reached
    return [node for node in nodes if isinstance(node, Mapping)]


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------


def assert_state(
    state: Any,
    *,
    mode: str,
    single_name: str | None = None,
    allowed_names: tuple[str, ...] = (),
    requires_call: bool = False,
    parallel_ok: bool = True,
    where: str = "",
) -> None:
    """The canonical state shape and the expected values, field by field."""
    prefix = f"{where}: " if where else ""
    missing = [field for field in STATE_FIELDS if not hasattr(state, field)]
    assert not missing, (
        f"{prefix}the translated state must expose {list(STATE_FIELDS)}; missing {missing}"
    )
    assert state.mode == mode, f"{prefix}expected mode {mode!r}, got {state.mode!r}"
    assert state.single_name == single_name, (
        f"{prefix}expected single_name {single_name!r}, got {state.single_name!r}"
    )
    assert tuple(state.allowed_names) == tuple(allowed_names), (
        f"{prefix}expected allowed_names {tuple(allowed_names)!r}, got "
        f"{tuple(state.allowed_names)!r}"
    )
    assert state.requires_call is requires_call, (
        f"{prefix}expected requires_call={requires_call!r}, got {state.requires_call!r}"
    )
    assert state.parallel_ok is parallel_ok, (
        f"{prefix}expected parallel_ok={parallel_ok!r}, got {state.parallel_ok!r}"
    )


def message_tokens(message: str) -> list[str]:
    """Identifier-shaped tokens of a message (``allowed_tools.Mode`` -> 2 tokens)."""
    tokens: list[str] = []
    current: list[str] = []
    for character in message:
        if character.isalnum() or character == "_":
            current.append(character)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def names_path(message: str, path: str) -> bool:
    """
    Whether a message names ``path`` — the chain and the client's exact spelling.

    Tolerances, each for a formatting choice that carries no meaning: quotes,
    spaces and backticks between tokens; ``function.name`` versus ``function ->
    name``; a longer chain that *ends* in the expected one (``allowed_tools.tools
    [0].foo`` for ``tools[0].foo``); and an index written ``[0]``, ``.0.`` or
    ``[]``. What is not tolerated is the spelling: the comparison is
    case-sensitive, so a message that lowercases ``Mode`` to ``mode`` does not
    satisfy an expectation of ``Mode`` — that key is a different key, not an alias.
    """
    wants_index = "[0]" in path
    wanted = [token for token in message_tokens(path.replace("[0]", "")) if token]
    if not wanted:
        return False

    # Index markers are formatting, not identity: drop them so ``tools[0].foo``,
    # ``tools.0.foo`` and ``allowed_tools.tools[3].foo`` all compare alike.
    haystack = [token for token in message_tokens(message) if not token.isdigit()]
    has_bracket_index = "[]" in message
    has_numeric_index = any(token.isdigit() for token in message_tokens(message))

    span = len(wanted)
    for start in range(len(haystack) - span + 1):
        if haystack[start : start + span] != wanted:
            continue
        if wants_index and not (has_bracket_index or has_numeric_index):
            continue
        return True
    return False


def expect_rejection(
    call,
    *,
    needs: tuple[str, ...] = (),
    paths: tuple[str, ...] = (),
    any_of: tuple[tuple[str, ...], ...] = (),
    where: str = "",
) -> str:
    """
    Assert a 400 naming the offending path and, where asked, the expected type.

    ``needs`` are substrings that must all appear (case-insensitive);
    ``paths`` must each appear as a full, case-sensitive path (see
    :func:`names_path`); every group in ``any_of`` must contribute at least one
    hit. ``any_of`` is where the wording of a type hint is tolerated, so the
    expectation stays strict about the path without dictating prose.
    """
    prefix = f"{where}: " if where else ""
    try:
        result = call()
    except AcademicAIError as exc:
        assert exc.status_code == 400, (
            f"{prefix}expected a 400 for an uninterpretable declaration, got "
            f"{exc.status_code} ({type(exc).__name__}: {exc})"
        )
        assert exc.error_code in ERROR_CODES, (
            f"{prefix}the 400 carries error_code {exc.error_code!r}; a schema violation is one of "
            f"{sorted(ERROR_CODES)}"
        )
        message = str(getattr(exc, "message", exc))
        lowered = message.lower()
        for token in needs:
            assert token.lower() in lowered, (
                f"{prefix}the 400 must name {token!r}; message was {message!r}"
            )
        for path in paths:
            assert names_path(message, path), (
                f"{prefix}the 400 must name the full path {path!r} (case-sensitive, e.g. a "
                f"capitalised typo stays capitalised); message was {message!r}"
            )
        for group in any_of:
            assert any(token.lower() in lowered for token in group), (
                f"{prefix}the 400 must describe the expected shape with one of {list(group)}; "
                f"message was {message!r}"
            )
        return message
    raise AssertionError(
        f"{prefix}expected a 400 naming {list(needs) + list(paths)!r}, but the translator "
        f"returned {result!r} instead of rejecting the declaration"
    )


# ---------------------------------------------------------------------------
# Raw declaration fragments
# ---------------------------------------------------------------------------


def function_tool(name: str) -> dict[str, Any]:
    """A nested function tool definition (chat-completions spelling)."""
    return {"type": "function", "function": {"name": name}}


FN_ALPHA = function_tool("alpha")
FN_BETA = function_tool("beta")

NESTED_ALPHA = {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}}
NAMED_ALPHA = {"type": "function", "function": {"name": "alpha"}}

TYPE_HINT_CONTAINER = ("object", "mapping", "dict", "type")
TYPE_HINT_STRING = ("string", "str", "type")
TYPE_HINT_LIST = ("list", "array", "type")
# Wording that conveys the expected shape. A rejection may name the allowed
# keys, the expected type or both; each is informative, so each counts.
TYPE_HINT_WORDING = (
    "expected",
    "must",
    "should",
    "accept",
    "permit",
    "own",
    "allowed",
    "requires",
    "needs",
)


# ---------------------------------------------------------------------------
# A) The table exists and is self-consistent at every level
# ---------------------------------------------------------------------------


def test_a_module_exposes_a_sequence_of_translation_rows():
    """One row per accepted form, every row complete, ids unique, modes canonical."""
    table_rows = rows()

    assert table_rows, (
        f"{TABLE_NAME} is empty; an empty table accepts nothing and explains nothing"
    )
    assert len(table_rows) >= 6, (
        f"{TABLE_NAME} has {len(table_rows)} rows; the accepted forms alone (simple x3, named, "
        "allowed nested, allowed flat) need at least six"
    )

    seen: set[str] = set()
    for row in table_rows:
        identifier = form_id(row)
        assert identifier not in seen, f"{TABLE_NAME} declares the form {identifier!r} twice"
        seen.add(identifier)
        top_keys(row)
        nested_keys(row)
        value_types(row)
        row_matches(row)
        row_mode(row)

    declared_modes = {row_mode(row) for row in table_rows}
    assert declared_modes == set(CANONICAL_MODES), (
        f"{TABLE_NAME} declares the modes {sorted(declared_modes)}; the contract's five canonical "
        f"modes must each be produced by a row: {list(CANONICAL_MODES)}"
    )


def test_a_every_row_declares_a_type_for_every_key_it_owns():
    """
    A key without a type, or a type without a key, is an incomplete row.

    Without this, a row could own a key and never constrain its value — exactly
    the "the level ignores what it does not check" hole one layer up.
    """
    for row in rows():
        identifier = form_id(row)
        declared_types = value_types(row)
        owned_nested = nested_keys(row)

        for key in sorted(top_keys(row)):
            assert key in declared_types, (
                f"row {identifier!r} owns the top-level key {key!r} but declares no expected "
                f"type for {key!r}; the schema would accept any value there"
            )

        for path, keys in owned_nested.items():
            for key in sorted(keys):
                full = f"{path}.{key}"
                assert full in declared_types, (
                    f"row {identifier!r} owns {full!r} but declares no expected type for it"
                )

        if not top_keys(row) and not owned_nested:
            continue
        assert declared_types, (
            f"row {identifier!r} owns keys but declares no value_types at all"
        )


def test_a_every_level_of_the_declaration_has_a_declared_key_set():
    """The levels the decision names — allowed_tools object, function object, tool entry — exist."""
    declared_paths = {canonical_path(path) for row in rows() for path in nested_keys(row)}

    assert {"allowed_tools", "function"} <= declared_paths, (
        f"{TABLE_NAME} declares the nested paths {sorted(declared_paths)}; the contract needs the "
        "key set of the nested allowed_tools object and of a function object"
    )
    assert "allowed_tools.tools.function" in declared_paths, (
        "a nested tool entry owns its own function object; the table must declare the keys of "
        "allowed_tools.tools[].function as well"
    )
    assert "tools.function" in declared_paths, (
        "the flat allowed_tools form has tool entries too; the table must declare the keys of "
        "tools[].function"
    )


def test_a_the_table_runs_the_simple_form_per_type_value():
    """
    One row per simple type value, so the produced mode is a table fact, not a branch.

    Three rows own exactly ``{"type"}``; only their ``matches`` tells them apart.
    Merging them into one row would force the matcher to branch on the value to
    produce ``auto`` versus ``none`` versus ``required``.
    """
    simple_rows = [row for row in rows() if top_keys(row) == frozenset({"type"})]
    simple_modes = {row_mode(row) for row in simple_rows}
    selected = {value for row in simple_rows for value in row_matches(row).get("type", ())}

    assert {"auto", "none", "required"} <= simple_modes, (
        f"the rows owning exactly {{'type'}} declare the modes {sorted(simple_modes)}; the three "
        "simple choices need a row each, so adding a choice is a table change"
    )
    assert {"auto", "none", "required"} <= selected, (
        f"the simple rows accept the values {sorted(selected)}; each simple type value needs its "
        "own row so the matcher never guesses from the value itself"
    )


def test_a_rows_sharing_a_key_set_are_still_distinguishable():
    """
    Rows with the same owned key set must declare different ``matches``.

    Otherwise one row shadows another: the second can never be selected, and the
    table silently holds a form that is not really supported.
    """
    by_keys: dict[frozenset[str], list[Any]] = {}
    for row in rows():
        by_keys.setdefault(top_keys(row), []).append(row)

    for keys, group in by_keys.items():
        if len(group) < 2:
            continue
        signatures: dict[tuple, str] = {}
        for row in group:
            signature = tuple(sorted(row_matches(row).items()))
            assert signature, (
                f"row {form_id(row)!r} shares the key set {sorted(keys)} with other rows but "
                "declares no matches; the matcher cannot prefer it over them"
            )
            assert signature not in signatures, (
                f"rows {signatures.get(signature)!r} and {form_id(row)!r} own the same keys "
                f"{sorted(keys)} and accept the same values {signature}; one can never be matched"
            )
            signatures[signature] = form_id(row)


def test_a_translate_takes_one_raw_declaration():
    """``translate_tool_choice(raw)`` — the raw declaration is the input, nothing else."""
    source = ast.parse(Path(MODULE.__file__).read_text(encoding="utf-8"))
    functions = module_functions(source)

    assert TRANSLATE_NAME in functions, (
        f"{MODULE.__name__} has no {TRANSLATE_NAME}(...); the raw declaration has no single "
        "table-driven reader"
    )
    positional = [argument.arg for argument in functions[TRANSLATE_NAME].args.args]
    assert len(positional) == 1 and positional, (
        f"{TRANSLATE_NAME} takes the positional parameters {positional}; the contract is "
        f"{TRANSLATE_NAME}(raw)"
    )


# ---------------------------------------------------------------------------
# B) The matcher is generic (source-level, ast)
# ---------------------------------------------------------------------------


def module_functions(tree: ast.Module) -> dict[str, ast.AST]:
    """Every named function/method in a parsed module."""
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def own_nodes(node: ast.AST) -> list[ast.AST]:
    """The node's own subtree, not descending into nested function/class definitions."""
    collected: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        collected.append(child)
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(child))
    return collected


def called_functions(functions: Mapping[str, ast.AST], entry: str, depth: int = 3) -> set[str]:
    """The entry function and the named module functions it reaches (bounded depth)."""
    reached = {entry}
    frontier = [entry]
    for _ in range(depth):
        following: list[str] = []
        for name in frontier:
            for child in own_nodes(functions[name]):
                if not isinstance(child, ast.Call):
                    continue
                target = (
                    child.func.attr
                    if isinstance(child.func, ast.Attribute)
                    else getattr(child.func, "id", None)
                )
                if target in functions and target not in reached:
                    reached.add(target)
                    following.append(target)
        frontier = following
    return reached


def equality_constant(test: ast.AST) -> str | None:
    """The string constant of a simple ``x == "literal"`` test, if that is what it is."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        for side in (test.left, test.comparators[0]):
            if isinstance(side, ast.Constant) and isinstance(side.value, str):
                return side.value
    return None


def chain_constants(node: ast.If) -> list[str | None]:
    """The equality constants along one if/elif chain."""
    constants: list[str | None] = []
    current: ast.AST = node
    while isinstance(current, ast.If):
        constants.append(equality_constant(current.test))
        if len(current.orelse) == 1 and isinstance(current.orelse[0], ast.If):
            current = current.orelse[0]
        else:
            break
    return constants


def test_b_translate_consumes_the_table_instead_of_branching_per_form():
    """
    A row only carries the contract if the matcher reads it.

    Checked at source level: the translate function (or a helper it calls) must
    reference ``TOOL_CHOICE_FORMS``, and it must not decide the form in a chain of
    three or more ``elif`` branches comparing form names one by one — the
    construction that lost a key per review round. A two-branch dispatch on the
    matched row stays legal: the row is data, the row is not a code path.
    """
    source = ast.parse(Path(MODULE.__file__).read_text(encoding="utf-8"))
    functions = module_functions(source)

    assert TRANSLATE_NAME in functions, (
        f"{MODULE.__name__} has no {TRANSLATE_NAME}(...); nothing consumes {TABLE_NAME}"
    )

    closure = called_functions(functions, TRANSLATE_NAME)
    referenced = {
        node.id
        for name in closure
        for node in own_nodes(functions[name])
        if isinstance(node, ast.Name) and node.id == TABLE_NAME
    } | {
        node.attr
        for name in closure
        for node in own_nodes(functions[name])
        if isinstance(node, ast.Attribute) and node.attr == TABLE_NAME
    }
    assert referenced, (
        f"{TRANSLATE_NAME} (including the helpers it calls: {sorted(closure)}) never references "
        f"{TABLE_NAME}; a table the matcher does not read is documentation, not a contract"
    )

    vocabulary = {form_id(row) for row in rows()} | set(LEGACY_FORM_WORDS)
    offenders: list[str] = []
    for name in closure:
        for node in own_nodes(functions[name]):
            if not isinstance(node, ast.If):
                continue
            matched = [constant for constant in chain_constants(node) if constant in vocabulary]
            if len(matched) >= 3:
                offenders.append(f"{name} branches on {matched}")

    assert not offenders, (
        "the form is decided by a sequential if/elif chain instead of the table: "
        + "; ".join(offenders)
        + f". Add a row to {TABLE_NAME} instead of another branch"
    )


# ---------------------------------------------------------------------------
# C) Recursive ownership, full path, case-sensitive keys
# ---------------------------------------------------------------------------

# (case id, raw declaration, full path the 400 must name)
OWNERSHIP_CASES: list[tuple[str, Any, str]] = [
    # Level 1: the top-level object.
    ("top-mode-beside-simple", {"type": "auto", "mode": "required"}, "mode"),
    ("top-typo-functoin", {"functoin": {"name": "alpha"}}, "functoin"),
    ("top-typo-Type", {"Type": "auto"}, "Type"),
    ("top-typo-allowed_tool", {"allowed_tool": {"mode": "auto", "tools": [FN_ALPHA]}}, "allowed_tool"),
    ("top-Mode-beside-simple", {"type": "auto", "Mode": "auto"}, "Mode"),
    ("top-extra-beside-named", {**NAMED_ALPHA, "extra": 1}, "extra"),
    # Level 2: the nested allowed_tools object.
    ("nested-Mode", {"allowed_tools": {"Mode": "required", "tools": [FN_ALPHA]}}, "allowed_tools.Mode"),
    ("nested-modes", {"allowed_tools": {"modes": "required", "tools": [FN_ALPHA]}}, "allowed_tools.modes"),
    ("nested-Tools", {"allowed_tools": {"mode": "auto", "Tools": [FN_ALPHA], "tools": [FN_ALPHA]}}, "allowed_tools.Tools"),
    ("nested-extra", {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA], "extra": 1}}, "allowed_tools.extra"),
    # Level 3: the tool entries of both spellings.
    ("entry-unknown-key", {"allowed_tools": {"mode": "auto", "tools": [{**FN_ALPHA, "foo": 1}]}}, "tools[0].foo"),
    (
        "entry-function-bogus",
        {"allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "alpha", "bogus": 1}}]}},
        "tools[0].function.bogus",
    ),
    (
        "entry-function-Name",
        {"allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"Name": "alpha"}}]}},
        "tools[0].function.Name",
    ),
    ("entry-top-Mode", {"allowed_tools": {"mode": "auto", "tools": [{**FN_ALPHA, "Mode": "x"}]}}, "tools[0].Mode"),
    ("flat-entry-unknown-key", {"type": "allowed_tools", "mode": "auto", "tools": [{"name": "alpha", "foo": 1}]}, "tools[0].foo"),
    ("flat-entry-nested-typo", {"type": "allowed_tools", "mode": "auto", "tools": [{"function": {"name": "alpha", "Nmae": 1}}]}, "tools[0].function.Nmae"),
]


@pytest.mark.parametrize(
    "case_id,raw,path",
    OWNERSHIP_CASES,
    ids=[case_id for case_id, *_ in OWNERSHIP_CASES],
)
def test_c_a_foreign_key_is_rejected_with_its_full_path(case_id, raw, path):
    """
    A key outside the row's declared set is a 400 naming the whole path.

    ``Mode`` is not an alias for ``mode``: JSON keys are case-sensitive, so the
    message has to point at the exact spelling the client used. Reporting only the
    bare key would leave the next level undiscovered — the review-round pattern.
    """
    expect_rejection(lambda: translate(raw), paths=(path,), where=case_id)


def test_c_combined_foreign_keys_are_rejected_naming_at_least_one_full_path():
    """
    A level with several foreign keys still fails as one declaration.

    Each key is separately pinned above; this case only guards against a matcher
    that quietly accepts the whole object once one key happens to fit.
    """
    raw = {"allowed_tools": {"mode": "auto", "Tools": [FN_ALPHA], "tools": [FN_ALPHA], "extra": 1}}

    message = expect_rejection(lambda: translate(raw), where="Tools+extra")

    assert any(
        names_path(message, path) for path in ("allowed_tools.Tools", "allowed_tools.extra")
    ), (
        f"the 400 for a level with two foreign keys must name at least one with its full path; "
        f"message was {message!r}"
    )


@pytest.mark.parametrize(
    "raw,mode",
    [
        ({"type": "AUTO"}, "auto"),
        ({"type": " None "}, "none"),
        ({"type": "ReQuIrEd"}, "required"),
        ("AUTO", "auto"),
        (" None ", "none"),
        ("ReQuIrEd", "required"),
    ],
    ids=["AUTO", "None-spaced", "ReQuIrEd", "str-AUTO", "str-None-spaced", "str-ReQuIrEd"],
)
def test_c_type_values_are_case_insensitive(raw, mode):
    """Only ``type`` *values* are normalized (strip + lower) — asserted, and documented."""
    requires_call = mode == "required"

    assert_state(translate(raw), mode=mode, requires_call=requires_call, where=repr(raw))


def test_c_key_case_sensitivity_applies_at_every_level_simultaneously():
    """
    ``Mode``, ``Tools`` and ``function.Name`` are typos at their level — never aliases.

    The same axis as the parametrized cases, stated once for the whole declaration
    so a level cannot be case-insensitive "just here".
    """
    for raw, path in (
        ({"type": "auto", "Mode": "auto"}, "Mode"),
        ({"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA], "Tools": [FN_ALPHA]}}, "allowed_tools.Tools"),
        ({"type": "allowed_tools", "mode": "auto", "tools": [{"function": {"name": "alpha", "Name": "x"}}]}, "tools[0].function.Name"),
    ):
        expect_rejection(
            lambda raw=raw: translate(raw), paths=(path,), where=f"case-sensitivity {path!r}"
        )


# ---------------------------------------------------------------------------
# D) Uninterpretable values are 400, never "declared nothing"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_id,raw,path",
    [
        ("function-is-a-string", {"type": "auto", "function": "alpha"}, "function"),
        ("function-is-null", {"type": "required", "function": None}, "function"),
        ("name-is-an-int", {"type": "required", "name": 5}, "name"),
        ("function-is-empty-object", {"type": "auto", "function": {}}, "function"),
        ("function-name-empty-string", {"type": "function", "function": {"name": ""}, "name": "alpha"}, "function"),
        ("flat-allowed-with-empty-function", {"type": "allowed_tools", "tools": [FN_ALPHA], "function": {}}, "function"),
    ],
    ids=[
        "function-is-a-string",
        "function-is-null",
        "name-is-an-int",
        "function-is-empty-object",
        "function-name-empty-string",
        "flat-allowed-with-empty-function",
    ],
)
def test_d_an_uninterpretable_value_names_its_path_and_expected_type(case_id, raw, path):
    """
    ``{type: auto, function: "alpha"}`` is a 400 — the client asked for alpha.

    Reading it as ``auto`` is the "silently declared nothing" outcome the decision
    forbids. Each rejection carries the path *and* what was expected there,
    otherwise the client cannot repair the request.
    """
    expect_rejection(
        lambda: translate(raw),
        paths=(path,),
        any_of=(TYPE_HINT_WORDING,),
        where=case_id,
    )


def test_d_wrong_value_types_are_named_with_the_expected_container():
    """A string where an object belongs is reported as such, not as "no declaration"."""
    expect_rejection(
        lambda: translate({"type": "auto", "function": "alpha"}),
        paths=("function",),
        any_of=(TYPE_HINT_CONTAINER, TYPE_HINT_WORDING),
        where="function as a string",
    )
    expect_rejection(
        lambda: translate({"type": "required", "name": 5}),
        paths=("name",),
        any_of=(TYPE_HINT_STRING, TYPE_HINT_WORDING),
        where="name as an int",
    )
    expect_rejection(
        lambda: translate({"allowed_tools": "auto"}),
        paths=("allowed_tools",),
        any_of=(TYPE_HINT_CONTAINER, TYPE_HINT_WORDING),
        where="allowed_tools as a string",
    )
    expect_rejection(
        lambda: translate({"allowed_tools": None}),
        paths=("allowed_tools",),
        any_of=(TYPE_HINT_CONTAINER, TYPE_HINT_WORDING),
        where="allowed_tools as null",
    )
    expect_rejection(
        lambda: translate({"allowed_tools": {"mode": "auto", "tools": "alpha"}}),
        paths=("allowed_tools.tools",),
        any_of=(TYPE_HINT_LIST, TYPE_HINT_WORDING),
        where="tools as a string",
    )
    expect_rejection(
        lambda: translate({"allowed_tools": {"mode": "auto", "tools": []}}),
        paths=("allowed_tools.tools",),
        any_of=(("empty", "non-empty", "at least one", "must"),),
        where="tools as an empty list",
    )


def test_d_empty_and_whitespace_values_are_rejected_not_defaulted():
    """An empty object or a whitespace-only type declares nothing usable — that is a 400."""
    expect_rejection(
        lambda: translate({"allowed_tools": {}}),
        needs=("allowed_tools",),
        any_of=(TYPE_HINT_WORDING,),
        where="empty allowed_tools object",
    )
    expect_rejection(
        lambda: translate({"type": "   "}),
        paths=("type",),
        where="whitespace-only type",
    )
    expect_rejection(
        lambda: translate({"type": ""}),
        paths=("type",),
        where="empty type",
    )


def test_d_hosted_and_unknown_types_are_rejected_by_name():
    """A hosted tool is named as hosted; an unknown type is named as unknown."""
    hosted = expect_rejection(
        lambda: translate({"type": "web_search"}),
        needs=("type", "web_search"),
        where="hosted type",
    )
    assert "hosted" in hosted.lower(), (
        f"a hosted tool type must be named as hosted; message was {hosted!r}"
    )

    unknown = expect_rejection(
        lambda: translate({"type": "frobnicate"}),
        needs=("type", "frobnicate"),
        where="unknown type",
    )
    assert "unknown" in unknown.lower(), (
        f"an unknown type must be named as unknown, not as a hosted tool; message was {unknown!r}"
    )


# ---------------------------------------------------------------------------
# E) Dual names: one declaration in two spellings
# ---------------------------------------------------------------------------


def test_e_a_conflicting_dual_name_is_rejected_at_top_level():
    """``function.name`` and flat ``name`` disagree at the top level -> 400 naming both."""
    message = expect_rejection(
        lambda: translate({"type": "function", "function": {"name": "alpha"}, "name": "beta"}),
        needs=("alpha", "beta"),
        where="function.name=alpha, name=beta",
    )
    assert "function" in message.lower() and "name" in message.lower(), (
        f"the conflict is between the spellings function.name and name, so the 400 must name "
        f"both; message was {message!r}"
    )


def test_e_a_conflicting_dual_name_is_rejected_at_tool_entry_level():
    """
    The same conflict inside a tool entry used to keep the first name and drop the
    second (review finding m4). It is now a 400 naming the entry path and both names.
    """
    for raw, path in (
        (
            {"allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "alpha"}, "name": "beta"}]}},
            "allowed_tools.tools[0]",
        ),
        (
            {"type": "allowed_tools", "mode": "auto", "tools": [{"function": {"name": "alpha"}, "name": "beta"}]},
            "tools[0]",
        ),
    ):
        expect_rejection(
            lambda raw=raw: translate(raw),
            needs=("alpha", "beta"),
            paths=(path,),
            where=f"entry-level dual name in {path}",
        )


def test_e_identical_dual_names_are_accepted_as_one_declaration():
    """
    Documented decision: the same name twice is one declaration, not a conflict.

    The contract forbids silently *dropping* a spelling; it does not forbid the
    client repeating itself. Both levels are asserted, so the acceptance cannot be
    implemented only where it is convenient.
    """
    top = translate({"type": "function", "function": {"name": "alpha"}, "name": "alpha"})
    assert_state(top, mode="named", single_name="alpha", requires_call=True, where="top-level")

    entry = translate(
        {
            "allowed_tools": {
                "mode": "auto",
                "tools": [{"type": "function", "function": {"name": "alpha"}, "name": "alpha"}],
            }
        }
    )
    assert_state(entry, mode="allowed", allowed_names=("alpha",), where="tool entry")


# ---------------------------------------------------------------------------
# F) Per-row coverage: every table row is executable, in both directions
# ---------------------------------------------------------------------------


def test_f_every_row_has_a_valid_example_that_produces_its_declared_state():
    """
    Each row is exercised by its own example and by the mode it declares.

    The example is deep-copied per call, so one row cannot make another green by
    mutating shared data.
    """
    for row in rows():
        identifier = form_id(row)
        state = translate(row_example(row))

        assert state.mode == row_mode(row), (
            f"row {identifier!r} declares mode {row_mode(row)!r} but its example produced "
            f"{state.mode!r}; the declared state and the executable row disagree"
        )


def test_f_every_row_example_uses_only_keys_the_row_owns():
    """
    Self-consistency at every level: an example may not use a key its own row does
    not own, at the top level or in any nested object.
    """
    problems: list[str] = []

    for row in rows():
        identifier = form_id(row)
        example = row_example(row)
        if not isinstance(example, Mapping):
            continue

        stray = sorted(set(example) - top_keys(row))
        if stray:
            problems.append(f"{identifier}: top-level keys {stray} are not owned")

        for path, owned in nested_keys(row).items():
            for node in resolve(example, path):
                extra = sorted(set(node) - owned)
                if extra:
                    problems.append(f"{identifier}: {path} uses {extra} not owned")

    assert not problems, (
        "a table row's example contradicts the row's own declarations: " + "; ".join(problems)
    )


def test_f_every_object_row_rejects_a_foreign_key_and_a_typo():
    """
    Per row, two unambiguous negatives: a foreign key and a typo key.

    Both are added *beside* the row's own example, so whichever row the matcher
    selects must reject them — the expectation cannot depend on the matcher's
    preference between rows that share a key set.

    Wrong value types are covered per level in section D, because *which* key a
    wrong value should be reported against can depend on that same preference;
    adding a key that no row owns does not.
    """
    checked = 0

    for row in rows():
        identifier = form_id(row)
        example = row_example(row)
        if not isinstance(example, Mapping):
            # A form that owns no keys (the string spelling) has nothing to pollute;
            # its own negative case lives in the totality axis.
            continue

        checked += 1
        owned = top_keys(row)

        for stray in ("functoin", "Mode", "modes", "extra"):
            if stray in owned:
                continue
            expect_rejection(
                lambda example=example, stray=stray: translate({**example, stray: "x"}),
                paths=(stray,),
                where=f"row {identifier!r} with foreign key {stray!r}",
            )

    assert checked, (
        f"{TABLE_NAME} declares no object form; every accepted object form is pollutable"
    )


def test_f_the_examples_actually_exercise_the_nested_levels():
    """Non-vacuity: the rows' examples reach every level the table declares keys for."""
    examples = [row_example(row) for row in rows()]
    declared_top = {key for row in rows() for key in top_keys(row)}
    used_top = {key for example in examples if isinstance(example, Mapping) for key in example}

    assert declared_top <= used_top, (
        f"the table declares the top-level keys {sorted(declared_top - used_top)} but no example "
        "uses them; an unexercised declaration is not a contract"
    )

    reached = {
        canonical_path(path)
        for row in rows()
        for path in nested_keys(row)
        if resolve(row_example(row), path)
    }
    assert {"allowed_tools", "function"} <= reached, (
        f"the examples reach the nested objects {sorted(reached)}; both the allowed_tools object "
        "and a function object must be executed by at least one row"
    )
    assert any(resolve(example, "allowed_tools.tools[]") for example in examples), (
        "no example reaches a nested tool entry; the entry-level rules would be untested"
    )
    assert any(resolve(example, "tools[]") for example in examples), (
        "no example reaches a flat tool entry"
    )


# ---------------------------------------------------------------------------
# G) Totality across the levels
# ---------------------------------------------------------------------------


class Ok(NamedTuple):
    """The expected canonical state."""

    mode: str
    single_name: str | None = None
    allowed_names: tuple[str, ...] = ()
    requires_call: bool = False


class Reject(NamedTuple):
    """The expected 400: the full paths it must name, plus groups needing one hit each."""

    needs: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()
    any_of: tuple[tuple[str, ...], ...] = ()


# Every case declares one concrete outcome. No case says "whatever comes out".
TOTALITY_CASES: list[tuple[str, Any, Any]] = [
    # -- absent / simple strings, including case and surrounding whitespace -----
    ("absent-None", None, Ok("auto")),
    ("string-auto", "auto", Ok("auto")),
    ("string-AUTO", "AUTO", Ok("auto")),
    ("string-spaced-none", " None ", Ok("none")),
    ("string-ReQuIrEd", "ReQuIrEd", Ok("required", requires_call=True)),
    ("string-tool-name", "alpha", Ok("named", "alpha", requires_call=True)),
    ("string-empty", "", Reject(needs=("tool_choice",))),
    ("string-whitespace", "   ", Reject(needs=("tool_choice",))),
    # -- object simple form -----------------------------------------------------
    ("object-auto", {"type": "auto"}, Ok("auto")),
    ("object-AUTO", {"type": "AUTO"}, Ok("auto")),
    ("object-None-spaced", {"type": " None "}, Ok("none")),
    ("object-required", {"type": "required"}, Ok("required", requires_call=True)),
    # -- named choice, all three spellings --------------------------------------
    ("named-type-function", NAMED_ALPHA, Ok("named", "alpha", requires_call=True)),
    ("named-typeless-function", {"function": {"name": "alpha"}}, Ok("named", "alpha", requires_call=True)),
    ("named-flat", {"name": "alpha"}, Ok("named", "alpha", requires_call=True)),
    (
        "named-dual-identical",
        {"type": "function", "function": {"name": "alpha"}, "name": "alpha"},
        Ok("named", "alpha", requires_call=True),
    ),
    ("named-dual-conflict", {**NAMED_ALPHA, "name": "beta"}, Reject(needs=("alpha", "beta"))),
    ("empty-object", {}, Reject(needs=("name",))),
    # -- allowed_tools, nested form --------------------------------------------
    ("allowed-nested-auto", {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA, FN_BETA]}}, Ok("allowed", allowed_names=("alpha", "beta"))),
    ("allowed-nested-mode-absent", {"allowed_tools": {"tools": [FN_ALPHA]}}, Ok("allowed", allowed_names=("alpha",))),
    ("allowed-nested-required", {"allowed_tools": {"mode": "required", "tools": [FN_ALPHA]}}, Ok("allowed", allowed_names=("alpha",), requires_call=True)),
    (
        "allowed-nested-with-type",
        {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}},
        Ok("allowed", allowed_names=("alpha",)),
    ),
    ("allowed-nested-flat-entry-name", {"allowed_tools": {"mode": "auto", "tools": [{"name": "alpha"}]}}, Ok("allowed", allowed_names=("alpha",))),
    # -- allowed_tools, flat form ----------------------------------------------
    ("allowed-flat", {"type": "allowed_tools", "mode": "required", "tools": [FN_ALPHA, FN_BETA]}, Ok("allowed", allowed_names=("alpha", "beta"), requires_call=True)),
    ("allowed-flat-mode-absent", {"type": "allowed_tools", "tools": [FN_ALPHA]}, Ok("allowed", allowed_names=("alpha",))),
    ("allowed-flat-duplicates", {"type": "allowed_tools", "tools": [FN_BETA, FN_ALPHA, FN_BETA]}, Ok("allowed", allowed_names=("beta", "alpha"))),
    # -- contradictory combinations --------------------------------------------
    ("allowed-beside-none", {"type": "none", "allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}}, Reject(paths=("allowed_tools",))),
    ("allowed-beside-required", {"type": "required", "allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}}, Reject(paths=("allowed_tools",))),
    ("name-beside-allowed", {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA]}, "name": "alpha"}, Reject(paths=("allowed_tools", "name"))),
    ("required-beside-name", {"type": "required", "name": "alpha"}, Reject(paths=("name",))),
    ("simple-beside-tools", {"type": "required", "tools": [FN_ALPHA]}, Reject(paths=("tools",))),
    # -- uninterpretable containers -------------------------------------------
    ("allowed-tools-as-string", {"allowed_tools": "auto"}, Reject(paths=("allowed_tools",), any_of=(TYPE_HINT_CONTAINER, TYPE_HINT_WORDING))),
    ("allowed-tools-as-null", {"allowed_tools": None}, Reject(paths=("allowed_tools",), any_of=(TYPE_HINT_CONTAINER, TYPE_HINT_WORDING))),
    ("allowed-tools-empty-object", {"allowed_tools": {}}, Reject(paths=("allowed_tools",))),
    ("allowed-tools-tools-as-string", {"allowed_tools": {"mode": "auto", "tools": "alpha"}}, Reject(paths=("allowed_tools.tools",), any_of=(TYPE_HINT_LIST,))),
    ("allowed-tools-tools-null", {"allowed_tools": {"mode": "auto", "tools": None}}, Reject(paths=("allowed_tools.tools",), any_of=(TYPE_HINT_LIST,))),
    ("allowed-tools-tools-empty", {"allowed_tools": {"mode": "auto", "tools": []}}, Reject(paths=("allowed_tools.tools",), any_of=(("empty", "non-empty", "at least one", "must"),))),
    ("allowed-tools-bad-mode", {"allowed_tools": {"mode": "never", "tools": [FN_ALPHA]}}, Reject(paths=("mode",), any_of=(("allowed_tools", "auto", "required"),))),
    ("function-as-string", {"type": "auto", "function": "alpha"}, Reject(paths=("function",), any_of=(TYPE_HINT_CONTAINER, TYPE_HINT_WORDING))),
    ("function-as-empty-object", {"type": "auto", "function": {}}, Reject(paths=("function",))),
    ("function-name-empty", {"type": "function", "function": {"name": ""}, "name": "alpha"}, Reject(paths=("function",))),
    ("flat-allowed-with-function-object", {"type": "allowed_tools", "tools": [FN_ALPHA], "function": {}}, Reject(paths=("function",))),
    # -- type variants: hosted, unknown, non-string, typos --------------------
    ("type-hosted", {"type": "web_search"}, Reject(needs=("type", "web_search"))),
    ("type-hosted-preview", {"type": "file_search"}, Reject(needs=("type", "file_search"))),
    ("type-unknown", {"type": "frobnicate"}, Reject(needs=("type", "frobnicate"))),
    ("type-non-string", {"type": 5}, Reject(paths=("type",), any_of=(TYPE_HINT_STRING,))),
    ("type-whitespace", {"type": "   "}, Reject(paths=("type",))),
    ("top-typo-functoin", {"functoin": {"name": "alpha"}}, Reject(paths=("functoin",))),
    ("top-typo-Type", {"Type": "auto"}, Reject(paths=("Type",))),
    ("nested-typo-Mode", {"allowed_tools": {"Mode": "required", "tools": [FN_ALPHA]}}, Reject(paths=("allowed_tools.Mode",))),
    ("nested-typo-modes", {"allowed_tools": {"modes": "required", "tools": [FN_ALPHA]}}, Reject(paths=("allowed_tools.modes",))),
    ("nested-typo-Tools", {"allowed_tools": {"mode": "auto", "Tools": [FN_ALPHA], "tools": [FN_ALPHA]}}, Reject(paths=("allowed_tools.Tools",))),
    ("entry-typo-key", {"allowed_tools": {"mode": "auto", "tools": [{**FN_ALPHA, "foo": 1}]}}, Reject(paths=("tools[0].foo",))),
    ("entry-typo-function-key", {"allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "alpha", "bogus": 1}}]}}, Reject(paths=("tools[0].function.bogus",))),
    ("entry-not-an-object", {"allowed_tools": {"mode": "auto", "tools": ["alpha"]}}, Reject(paths=("tools[0]",))),
    ("entry-nameless", {"allowed_tools": {"mode": "auto", "tools": [{"type": "function"}]}}, Reject(paths=("tools[0]",))),
    ("entry-hosted", {"allowed_tools": {"mode": "auto", "tools": [{"type": "web_search"}]}}, Reject(paths=("tools[0]",))),
    (
        "entry-dual-conflict",
        {"allowed_tools": {"mode": "auto", "tools": [{"function": {"name": "alpha"}, "name": "beta"}]}},
        Reject(needs=("alpha", "beta"), paths=("tools[0]",)),
    ),
]


@pytest.mark.parametrize(
    "case_id,raw,expected",
    TOTALITY_CASES,
    ids=[case_id for case_id, *_ in TOTALITY_CASES],
)
def test_g_every_case_lands_in_its_declared_outcome(case_id, raw, expected):
    """
    Totality: the cross product of type variants, nested typos, wrong value types
    and dual names ends in a declared canonical state or a 400 naming the path.

    The expectation is concrete per case — an ``Ok`` with exact field values or a
    ``Reject`` with what the message must name — so a matcher that accepts or
    rejects for the wrong reason cannot pass.
    """
    if isinstance(expected, Ok):
        assert_state(
            translate(raw),
            mode=expected.mode,
            single_name=expected.single_name,
            allowed_names=expected.allowed_names,
            requires_call=expected.requires_call,
            where=case_id,
        )
        return

    expect_rejection(
        lambda: translate(raw),
        needs=expected.needs,
        paths=expected.paths,
        any_of=expected.any_of,
        where=case_id,
    )


def test_g_the_cross_product_declares_every_mode_and_every_level():
    """
    Non-vacuity of the axis: all five modes appear, all three levels are rejected.

    Also checks the accepted modes against the table's own rows, so the cross
    product cannot drift away from what the table claims to accept.
    """
    accepted = [expected for _case_id, _raw, expected in TOTALITY_CASES if isinstance(expected, Ok)]
    rejected = [expected for _case_id, _raw, expected in TOTALITY_CASES if isinstance(expected, Reject)]

    accepted_modes = {state.mode for state in accepted}
    assert accepted_modes == set(CANONICAL_MODES), (
        f"the totality cases accept the modes {sorted(accepted_modes)}; every canonical mode needs "
        "an accepted case"
    )

    table_modes = {row_mode(row) for row in rows()}
    assert accepted_modes <= table_modes, (
        f"the cross product accepts the modes {sorted(accepted_modes - table_modes)} that no table "
        "row declares; the cases and the table disagree about what is supported"
    )

    named = [token for rejection in rejected for token in rejection.needs]
    paths = [path for rejection in rejected for path in rejection.paths]

    assert any(token in RAW_KEY_VOCABULARY for token in named), (
        "no rejection names a top-level key; the cross product would not cover level 1"
    )
    assert any(path.split(".")[0] == "allowed_tools" for path in paths), (
        "no rejection names a path inside allowed_tools; level 2 would be uncovered"
    )
    assert any(path.split(".")[-1] != path.split(".")[-1].lower() for path in paths), (
        "no rejection carries a capitalised key spelling (Mode/Tools/Name); the "
        "case-sensitivity rule would be unproven"
    )
    assert any("[0]" in path for path in paths), (
        "no rejection names a tool-entry path; level 3 would be uncovered"
    )
    assert len(TOTALITY_CASES) >= 40, (
        f"the cross product has {len(TOTALITY_CASES)} cases; the axes named by the decision need "
        "at least 40 to be covered"
    )


# ---------------------------------------------------------------------------
# H) validate_canonical reads no raw keys
# ---------------------------------------------------------------------------


def test_h_validate_canonical_accepts_a_canonical_state():
    """The validator is the second layer: canonical state in, validated state out."""
    for raw, mode in (
        (None, "auto"),
        ({"type": "none"}, "none"),
        (NAMED_ALPHA, "named"),
        (NESTED_ALPHA, "allowed"),
    ):
        state = translate(raw)
        validated = validate_canonical(state)

        assert_state(
            state if validated is None else validated,
            mode=mode,
            single_name=getattr(state, "single_name", None),
            allowed_names=tuple(getattr(state, "allowed_names", ())),
            requires_call=getattr(state, "requires_call", False),
            where=f"validated {mode}",
        )


def test_h_validate_canonical_rejects_an_inconsistent_canonical_state():
    """A canonical state that contradicts itself is a 400, not a pass-through."""
    for state, label in (
        (SimpleNamespace(mode="named", single_name=None, allowed_names=(), parallel_ok=True, requires_call=True), "named without a name"),
        (SimpleNamespace(mode="allowed", single_name=None, allowed_names=(), parallel_ok=True, requires_call=False), "allowed without names"),
        (SimpleNamespace(mode="bogus", single_name=None, allowed_names=(), parallel_ok=True, requires_call=False), "unknown mode"),
        (SimpleNamespace(mode="auto", single_name=None, allowed_names=(), parallel_ok=True, requires_call="yes"), "non-boolean requires_call"),
    ):
        try:
            validated = validate_canonical(state)
        except (AcademicAIError, TypeError, ValueError) as rejection:
            status = getattr(rejection, "status_code", 400)
            assert status == 400, (
                f"{label}: expected a 400, got {status} ({type(rejection).__name__})"
            )
            continue
        pytest.fail(
            f"{label}: validate_canonical accepted the inconsistent state {state!r} and returned "
            f"{validated!r}; the second layer must reject it rather than pass it through"
        )


def test_h_validate_canonical_does_not_accept_a_raw_declaration():
    """
    The second layer has no raw reader by construction: a raw dispatch is not state.

    This is the behavioural half of "reads no raw keys". Handing it the raw dict
    must fail, otherwise it could re-interpret the declaration that translate has
    already resolved.
    """
    validator = getattr(MODULE, VALIDATE_NAME, _MISSING)
    if validator is _MISSING:
        raise AttributeError(
            f"{MODULE.__name__} must expose {VALIDATE_NAME}(state); without it there is no "
            "second, raw-free layer to hand a declaration to"
        )

    for raw in ({"type": "auto"}, NAMED_ALPHA, NESTED_ALPHA):
        try:
            validated = validator(copy.deepcopy(raw))
        except (AcademicAIError, TypeError, ValueError, AttributeError):
            continue
        pytest.fail(
            f"validate_canonical accepted the raw declaration {raw!r} and returned {validated!r}; "
            "it must read only the canonical fields"
        )


def test_h_validate_canonical_reads_no_raw_key_at_source_level():
    """Pinned in the source: no raw key is read from a declaration-shaped receiver."""
    source = ast.parse(Path(MODULE.__file__).read_text(encoding="utf-8"))
    functions = module_functions(source)

    assert VALIDATE_NAME in functions, f"{MODULE.__name__} has no {VALIDATE_NAME}(state)"

    receivers = {"raw", "tool_choice", "choice", "spec"} | {
        argument.arg for argument in functions[VALIDATE_NAME].args.args
    }
    raw_keys = {"type", "allowed_tools", "tools", "function", "name", "mode"}
    reads: list[str] = []

    for name in called_functions(functions, VALIDATE_NAME):
        for node in own_nodes(functions[name]):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in receivers
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in raw_keys
            ):
                reads.append(f"{name} reads {node.args[0].value!r}")
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in receivers
                and isinstance(node.slice, ast.Constant)
                and node.slice.value in raw_keys
            ):
                reads.append(f"{name} reads {node.slice.value!r}")

    assert not reads, (
        f"{VALIDATE_NAME} still reads the raw client declaration: " + "; ".join(sorted(set(reads)))
    )


# ---------------------------------------------------------------------------
# I) Mutation probe: the table carries the contract
# ---------------------------------------------------------------------------


def same_container(original: Any, replacement_rows: list[Any]) -> Any:
    """Put the mutated rows back into the container type the module used."""
    if isinstance(original, tuple):
        return tuple(replacement_rows)
    return list(replacement_rows)


def row_with_changes(row: Any, **changes: Any) -> Any:
    """A copy of a row with fields replaced, for mapping / dataclass / namedtuple rows."""
    if isinstance(row, Mapping):
        updated = dict(row)
        updated.update(changes)
        return updated
    if dataclasses.is_dataclass(row):
        return dataclasses.replace(row, **changes)
    if hasattr(row, "_replace"):
        return row._replace(**changes)  # type: ignore[attr-defined]
    clone = copy.copy(row)
    for key, value in changes.items():
        object.__setattr__(clone, key, value)
    return clone


def allowed_tools_row() -> Any:
    """
    A row that accepts the nested ``allowed_tools`` form and *uniquely* owns it.

    "Uniquely" matters for the mutation probes: if another row also accepted the
    same declaration, removing this row would change nothing and the probe would
    fail for a reason unrelated to the contract.
    """
    candidates = []
    for row in rows():
        example = row_field(row, "example")
        if not isinstance(example, Mapping):
            continue
        if "allowed_tools" not in example:
            continue
        others = [
            other
            for other in rows()
            if other is not row
            and isinstance(row_field(other, "example"), Mapping)
            and "allowed_tools" in row_field(other, "example")
            and top_keys(other) <= top_keys(row)
        ]
        if not others:
            candidates.append(row)
    assert candidates, (
        f"{TABLE_NAME} has no row that alone accepts the nested 'allowed_tools' form; the "
        "mutation probes need a form whose removal is observable"
    )
    return candidates[0]


def test_i_removing_a_row_makes_its_form_unrecognised(monkeypatch):
    """
    Delete one row in memory: the form it accepted must now be rejected.

    Why this is not vacuous: the very same declaration is translated first and
    asserted to produce the row's mode, then the row is removed from the module
    global and the same call must produce a 400. A translate that ignored the table
    would accept both times and fail the second half; one that hardcoded the form
    would accept both times and fail the same half. The probe therefore also states
    a contract requirement — the table is read per call, so extending the schema
    stays a data change.
    """
    table = translation_table()
    table_rows = rows()
    victim = allowed_tools_row()
    example = row_example(victim)
    declared = row_mode(victim)

    baseline = translate(example)
    assert baseline.mode == declared, (
        f"baseline: the victim row {form_id(victim)!r} does not accept its own example; the "
        "mutation probe would be vacuous"
    )

    surviving = [row for row in table_rows if row is not victim]
    assert len(surviving) == len(table_rows) - 1, (
        "the row identity is not stable enough to remove exactly one row"
    )
    monkeypatch.setattr(MODULE, TABLE_NAME, same_container(table, surviving))

    expect_rejection(
        lambda: translate(example),
        where=f"after removing the row {form_id(victim)!r}",
    )


def test_i_loosening_a_rows_key_set_accepts_a_previously_foreign_key(monkeypatch):
    """
    Add a key to one row's declared set in memory: that key becomes legal there.

    ``{"allowed_tools": {..., "extra": 1}}`` is a 400 before the mutation (the
    ``allowed_tools`` object does not own ``extra``, pinned in section C) and is
    accepted after that object's declared set also owns ``extra``. Nothing about
    ``extra`` can be hardcoded, so only a table-driven ownership check can produce
    this flip; a hardcoded whitelist would reject both times and fail the second
    half. The declared type comes from the row too, so the loosened key carries a
    type rather than slipping past the type check.
    """
    table = translation_table()
    table_rows = rows()
    victim = allowed_tools_row()
    identifier = form_id(victim)

    declared_nested = nested_keys(victim)
    path = next(
        (
            candidate
            for candidate in declared_nested
            if canonical_path(candidate) == "allowed_tools"
        ),
        None,
    )
    assert path is not None, (
        f"row {identifier!r} declares the allowed_tools object's key set, but no such nested path "
        "was found"
    )

    probe = {"allowed_tools": {"mode": "auto", "tools": [FN_ALPHA], "extra": 1}}
    expect_rejection(
        lambda: translate(probe),
        paths=("allowed_tools.extra",),
        where="baseline before loosening the table",
    )

    loosened = row_with_changes(
        victim,
        nested={**declared_nested, path: declared_nested[path] | {"extra"}},
        value_types={**value_types(victim), f"{path}.extra": int},
    )
    mutated = [loosened if row is victim else row for row in table_rows]
    monkeypatch.setattr(MODULE, TABLE_NAME, same_container(table, mutated))

    try:
        translated = translate(probe)
    except AcademicAIError as exc:
        pytest.fail(
            "after the row's nested key set was loosened in memory, the declaration "
            f"{probe!r} was still rejected ({exc}); the ownership check does not come from "
            f"{TABLE_NAME}, so the table does not carry the contract"
        )

    assert translated.mode in CANONICAL_MODES, (
        f"the loosened row produced the mode {translated.mode!r}; a translated state is expected"
    )


def test_i_no_row_is_declared_twice():
    """
    Complement to the mutations: a duplicate row would shadow another silently.

    A table that looks like coverage but holds one form twice hides a missing form
    instead of reporting it.
    """
    identifiers = [form_id(row) for row in rows()]
    duplicates = sorted(
        {identifier for identifier in identifiers if identifiers.count(identifier) > 1}
    )

    assert not duplicates, f"{TABLE_NAME} declares the rows {duplicates} more than once"


# ---------------------------------------------------------------------------
# Fix round after review PR #13: the availability hole and its regressions
# ---------------------------------------------------------------------------
#
# Review MAJOR-1 measured the original `_declared_paths` at 15.9 s for a 248 KB
# body and 48.4 s for a 993 KB one, in a single request, synchronously inside the
# async pipeline. It recursed over the whole declaration including the merely
# tolerated `parameters` and rebuilt the path set at every scope, so cost grew
# quadratically with depth. These tests pin the three things that must stay true:
#
#   1. the work is bounded by construction (no traversal into `parameters`),
#   2. a hostile body is refused *before* it is interpreted,
#   3. no input can turn into a RecursionError.


def _translate_uncopied(raw: Any) -> Any:
    """
    ``translate`` without the defensive deep copy.

    The helper copies its input so the table cannot mutate a caller's fixture.
    That copy is itself recursive, so at the depth these regression tests probe it
    fails first -- and would hide the behaviour under test behind a RecursionError
    from ``copy``. The property under test is the *translator's* bound, so it is
    called directly.
    """
    return MODULE.translate_tool_choice(raw)


def _deep_parameters(depth: int) -> dict:
    """A JSON-schema-shaped object nested ``depth`` levels deep."""
    node: dict = {"type": "object", "properties": {}}
    for _ in range(depth):
        node = {"type": "object", "properties": {"p": node}}
    return node


def _subset_body(entries: int, depth: int) -> dict:
    """A ``tool_choice.allowed_tools`` declaration with *entries* deep tool entries."""
    tools = [
        {
            "type": "function",
            "function": {"name": f"tool_{index}"},
            "parameters": _deep_parameters(depth),
        }
        for index in range(entries)
    ]
    return {"allowed_tools": {"mode": "auto", "tools": tools}}


def _translate_guard_and_time(raw: Any, body: dict) -> tuple[float, dict, Any]:
    """
    Guard + translate one of the review's bodies, returning (seconds, guard, outcome).

    ``guard`` is ``{"accepted": True}`` or ``{"rejected": <status>}``. This mirrors
    :file:`probe_major1_before_after.py` in the run directory, so the numbers the
    evidence file records are the numbers this test asserts on.
    """
    import time

    from academicai.request_guards import validate_chat_request_body

    started = time.perf_counter()
    try:
        validate_chat_request_body(body)
        guard = {"accepted": True}
    except Exception as exc:  # noqa: BLE001
        guard = {"rejected": getattr(exc, "status_code", "?")}
    try:
        outcome = MODULE.canonical_tool_choice(raw)
    except RecursionError:  # pragma: no cover - the defect this test forbids
        outcome = "RecursionError"
    except AcademicAIError as exc:
        outcome = exc
    return time.perf_counter() - started, guard, outcome


def test_j_the_required_groups_are_never_deeper_than_one_level():
    """
    The structural bound behind the cheap path, proven from the table itself.

    :func:`_declared_paths` reads only direct keys (plus ``function.name``), which
    is correct *only because* every ``required`` group is a set of at most one dot.
    This test proves that invariant over ``TOOL_CHOICE_FORMS`` instead of asserting
    it in prose: if a future row requires ``parameters.properties.name``, the cheap
    reader would silently stop honouring it, so the suite must fail here first.
    """
    deepest = 0
    for row in rows():
        for scope, groups in (row_field(row, "required") or {}).items():
            for group in groups:
                assert group, f"row {form_id(row)!r} at {scope!r} declares an empty group"
                for path in group:
                    assert isinstance(path, str) and path, (
                        f"row {form_id(row)!r} at {scope!r} declares a non-path {path!r}"
                    )
                    segments = path.split(".")
                    deepest = max(deepest, len(segments))
                    assert len(segments) <= 2, (
                        f"row {form_id(row)!r} at {scope!r} requires the path {path!r}; the "
                        "direct-key reader reads at most `key` or `function.name`, so a deeper "
                        "requirement would be ignored silently"
                    )
                    if len(segments) == 2:
                        assert segments[0] == "function", (
                            f"row {form_id(row)!r} requires {path!r}; the direct-key reader only "
                            "descends one level, and only into `function`"
                        )

    assert deepest == 2, (
        f"the deepest required path is {deepest} segments; the two-spelling name rule "
        "(`function.name` or `name`) is what makes the second level necessary"
    )


def test_j_the_declared_paths_helper_reads_only_direct_keys():
    """
    Pin the shape of the helper at source level: no call that could recurse.

    The availability defect was a *recursive* helper. A behavioural timing test can
    be satisfied by a recursion that happens to be fast; this one forbids the
    recursion outright, so the quadratic class cannot come back by accident.
    """
    source = ast.parse(Path(MODULE.__file__).read_text(encoding="utf-8"))
    functions = module_functions(source)
    helper = "_declared_paths"
    assert helper in functions, (
        f"{helper} is the direct-key reader; if it was renamed, update this pin rather than "
        "dropping the guarantee"
    )

    own_calls = [
        node.func.id
        for node in own_nodes(functions[helper])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert helper not in own_calls, (
        f"{helper} calls itself; the quadratic traversal is back. A required group is at most "
        "`key` or `function.name`, so no recursion is needed"
    )
    assert "isinstance" in own_calls and "_declares_name" in own_calls, (
        f"{helper} does not look like the direct-key reader any more: calls {own_calls}"
    )


@pytest.mark.parametrize("entries", [20, 40])
def test_j_deeply_nested_parameters_are_interpreted_in_constant_time(
    entries, pinned_limits
):
    """
    The review's own bodies must be fast, not merely correct.

    Measured before the fix on this tree: 20 entries -> 12.6 s, 40 -> 25.6 s
    (the review measured 15.9 s / 35.0 s on its own machine). After the fix both
    are ~0.001 s. A generous ceiling is used on purpose: this is a regression
    guard against quadratic blow-up, not a benchmark.
    """
    probe = _subset_body(entries, depth=300)
    body = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "tool_choice": probe,
    }
    elapsed, guard, outcome = _translate_guard_and_time(probe, body)

    assert guard.get("accepted") is True, f"a legal {entries}-entry subset was refused: {guard}"
    assert not isinstance(outcome, Exception), outcome
    assert outcome.mode == "allowed"
    assert len(outcome.allowed_names) == entries
    assert elapsed < 1.0, (
        f"guard + translate of {entries} entries with 300-deep parameters took {elapsed:.3f}s; "
        "the review measured 15.9s/35.0s for exactly these bodies before the fix. The declared "
        "paths are being traversed recursively again"
    )


def test_j_the_80_entry_review_body_is_refused_by_the_guard_not_interpreted(pinned_limits):
    """
    The worst review body (80 entries, 300-deep, 993 KB) is refused up front.

    Before the fix the guard accepted it and evaluation took 39.5 s here (48.4 s
    in the review). Now the entry ceiling fires first: a `413` naming path, count
    and limit, in milliseconds -- the same status as for too many `tools`.
    """
    probe = _subset_body(80, depth=300)
    body = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "tool_choice": probe,
    }
    elapsed, guard, _outcome = _translate_guard_and_time(probe, body)

    assert guard.get("rejected") == 413, (
        f"the 80-entry subset was not refused with 413 by the guard: {guard}"
    )
    assert elapsed < 1.0, f"the guard took {elapsed:.3f}s to refuse the 80-entry body"


def test_j_the_depth_900_review_body_no_longer_recurses():
    """
    Depth 900 used to be an immediate ``RecursionError``; now it is simply fast.

    ``parameters`` is never entered, so its depth is irrelevant to this
    translator -- the honest contract, and the reason no depth rejection is
    needed for it.
    """
    probe = _subset_body(20, depth=900)
    body = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "tool_choice": probe,
    }
    elapsed, _guard, outcome = _translate_guard_and_time(probe, body)

    assert not isinstance(outcome, str), f"depth 900 still raises {outcome}"
    assert not isinstance(outcome, Exception), outcome
    assert outcome.mode == "allowed"
    assert elapsed < 1.0, f"depth 900 took {elapsed:.3f}s; it must not be traversed"


def test_j_extreme_depth_in_parameters_is_accepted_and_fast():
    """
    Depth 2000 inside `parameters` is accepted, not rejected -- and instantly.

    This is stronger than a depth rejection, and it is the honest contract: the
    translator never enters `parameters`, so a deeply nested schema is simply not
    its business (the upstream validates it). The earlier defect was that it *did*
    walk it, recursively, at every scope. The assertion is that the work does not
    scale with that depth at all.
    """
    import time

    probe = _subset_body(1, depth=2000)
    started = time.perf_counter()
    translated = _translate_uncopied(probe)
    elapsed = time.perf_counter() - started

    assert translated.mode == "allowed"
    assert translated.allowed_names == ("tool_0",)
    assert elapsed < 1.0, (
        f"a 2000-deep parameters object took {elapsed:.3f}s; it must not be traversed at all"
    )


def test_j_the_traversal_budget_refuses_to_go_deeper():
    """
    The depth budget itself, exercised at its own seam.

    No client input can reach it today: the schema nests at most four levels in a
    traversed position, and `parameters` is never entered. The budget is a
    backstop for a future table row, so it is pinned directly rather than through
    a body that could not exist. What matters is that exceeding it is a named 400,
    never a RecursionError.
    """
    budget = MODULE._TraversalBudget(max_depth=2)
    budget.visit("tool_choice")
    budget.descend()
    budget.visit("tool_choice.allowed_tools")
    budget.descend()
    budget.visit("tool_choice.allowed_tools.tools")
    budget.descend()
    with pytest.raises(AcademicAIError) as raised:
        budget.visit("tool_choice.allowed_tools.tools[0]")
    message = str(raised.value)
    assert "deeper than" in message, message
    assert "tools[0]" in message, f"the deepest path is missing: {message}"


def test_j_the_node_budget_is_enforced_with_a_path():
    """A wide declaration past the node budget names the offending path."""
    limit = MODULE._MAX_DECLARATION_NODES
    probe = {
        "allowed_tools": {
            "mode": "auto",
            "tools": [
                {"type": "function", "function": {"name": f"t{index}"}}
                for index in range(limit + 1)
            ],
        }
    }
    with pytest.raises(AcademicAIError) as raised:
        translate(probe)
    message = str(raised.value)
    assert "exceeds the traversal budget" in message, message
    assert "tool_choice" in message or "allowed_tools" in message, (
        f"the budget rejection does not name a path: {message}"
    )


#: Die Grenze, gegen die die Tests unten pruefen. Sie wird **gesetzt**, nicht
#: geerbt: die Suite lief im Primaercheckout rot, weil dort `.env`
#: ``ACADEMICAI_MAX_TOOLS=256`` setzt und diese Tests stillschweigend 64 annahmen.
#: Ein Test, der eine Grenze prueft, nennt sie selbst.
PINNED_MAX_TOOLS = 64


@pytest.fixture()
def pinned_limits(monkeypatch):
    """
    Setzt die Teilmenge-Grenzen fuer die Dauer eines Tests auf die Testwerte.

    Notwendig, weil die Suite die ``.env`` ihrer Umgebung sieht: im
    Primaercheckout steht dort ``ACADEMICAI_MAX_TOOLS=256``, und ein Test, der
    gegen 64 prueft, waere dort falsch-rot. Wer eine Grenze prueft, setzt sie.

    Zwei Stellen, weil ``request_guards._get_limit`` **zuerst** ``server`` liest
    und erst danach ``academicai.config``. Nur ``config`` zu patchen liess die
    Tests im Primaercheckout weiter rot -- nachgemessen, nicht vermutet.
    """
    import sys

    from academicai import config

    server_mod = sys.modules.get("server")
    for module in (config, server_mod):
        if module is None:
            continue
        monkeypatch.setattr(module, "MAX_TOOLS", PINNED_MAX_TOOLS, raising=False)
        monkeypatch.setattr(
            module, "MAX_TOOL_SCHEMA_CHARS", 100_000, raising=False
        )
    monkeypatch.setitem(
        config._default_settings.__dict__, "MAX_TOOLS", PINNED_MAX_TOOLS
    )
    monkeypatch.setitem(
        config._default_settings.__dict__, "MAX_TOOL_SCHEMA_CHARS", 100_000
    )


@pytest.mark.parametrize("entries", [65, 80])
def test_j_the_request_guard_rejects_an_oversized_subset_before_interpretation(
    entries, pinned_limits
):
    """
    The subset entries get the same ceiling as `tools`, and it fires first.

    Review MAJOR-1: `validate_chat_request_body` bounded only `tools`, so 80
    entries under a 2 MB body limit cost 48 s. The guard now answers `413` -- the
    same status as for too many `tools` -- naming path, count and limit, without
    the declaration ever being interpreted.
    """
    from fastapi import HTTPException

    from academicai.request_guards import validate_chat_request_body

    body = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "tool_choice": _subset_body(entries, depth=2),
    }
    with pytest.raises(HTTPException) as raised:
        validate_chat_request_body(body)
    assert raised.value.status_code == 413, (
        f"an {entries}-entry subset was not refused with 413: {raised.value.status_code}"
    )
    detail = str(raised.value.detail)
    assert "allowed_tools.tools" in detail, (
        f"the rejection does not name the offending path: {detail}"
    )
    assert str(entries) in detail, f"the rejection does not name the count: {detail}"


def test_j_a_size_violation_is_413_and_a_non_object_entry_is_422():
    """
    The two statuses the guard produces, pinned at their own seam.

    The status comes from a typed violation, not from matching message text: a
    size limit is the same class of answer as for `tools` (413), a non-object entry
    is the same schema error (422).
    """
    from academicai.tool_choice_enforcement import limit_tool_choice_subset

    legal = limit_tool_choice_subset(
        {"tool_choice": {"allowed_tools": {"mode": "auto", "tools": [{"name": "a"}]}}},
        max_entries=64,
        max_schema_chars=100_000,
    )
    assert legal is None, legal

    too_big = limit_tool_choice_subset(
        {"tool_choice": {"allowed_tools": {"mode": "auto", "tools": [{"name": "a"}]}}},
        max_entries=64,
        max_schema_chars=4,
    )
    assert too_big is not None and too_big.status == 413, too_big

    not_an_object = limit_tool_choice_subset(
        {"tool_choice": {"allowed_tools": {"mode": "auto", "tools": ["nope"]}}},
        max_entries=64,
        max_schema_chars=100_000,
    )
    assert not_an_object is not None and not_an_object.status == 422, not_an_object

    too_many = limit_tool_choice_subset(
        {"tool_choice": {"allowed_tools": {"mode": "auto", "tools": [{"name": "a"}] * 65}}},
        max_entries=64,
        max_schema_chars=100_000,
    )
    assert too_many is not None and too_many.status == 413, too_many


def test_j_the_size_limit_is_inclusive_at_its_exact_boundary():
    """
    Exactly `max_schema_chars` characters pass; one more is a 413.

    Review round 3 (M3) found that no test sat on the boundary, so changing
    ``size > max_schema_chars`` to ``>=`` stayed green. This pins the boundary from
    both sides, measured with the same serialisation the guard uses.
    """
    import json

    from academicai.tool_choice_enforcement import limit_tool_choice_subset

    entry = {"name": "alpha", "description": ""}
    # Die Grenze so waehlen, dass sie exakt der serialisierten Laenge entspricht.
    exact = len(json.dumps(entry, ensure_ascii=False))
    body = {"tool_choice": {"allowed_tools": {"mode": "auto", "tools": [entry]}}}

    at_limit = limit_tool_choice_subset(
        body, max_entries=64, max_schema_chars=exact
    )
    assert at_limit is None, (
        f"an entry of exactly {exact} characters was rejected; the size limit is off by one"
    )

    below = limit_tool_choice_subset(
        body, max_entries=64, max_schema_chars=exact - 1
    )
    assert below is not None and below.status == 413, (
        f"an entry of {exact} characters was not rejected at a limit of {exact - 1}: {below}"
    )


def test_j_the_guard_respects_the_configured_limit_rather_than_a_hardcoded_one():
    """
    Exactly one test reads the **configured** limit instead of pinning it.

    Every other limit test pins ``64``, because a test that checks a boundary must
    set its own precondition. That leaves one gap: nothing would notice if the guard
    stopped honouring configuration and always used a constant. This test closes it
    by setting the limit explicitly and checking that the guard follows.

    It does not read the ambient ``.env``: it *sets* the value, so it is stable
    everywhere. What it proves is the wiring -- configured limit in, same limit
    enforced -- which is the property the pinned tests deliberately do not cover.
    """
    from fastapi import HTTPException

    from academicai import config
    from academicai.request_guards import validate_chat_request_body

    configured = 256
    original = config.MAX_TOOLS
    server_mod = __import__("sys").modules.get("server")
    server_original = getattr(server_mod, "MAX_TOOLS", None)

    def body(entries: int) -> dict:
        return {
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [],
            "tool_choice": _subset_body(entries, depth=2),
        }

    try:
        config.MAX_TOOLS = configured
        if server_mod is not None:
            server_mod.MAX_TOOLS = configured

        # 65 entries are legal under a configured limit of 256 ...
        validate_chat_request_body(body(65))

        # ... and 257 are not. Same guard, same code path, different limit.
        with pytest.raises(HTTPException) as raised:
            validate_chat_request_body(body(257))
        assert raised.value.status_code == 413, raised.value.status_code
        detail = str(raised.value.detail)
        assert str(configured) in detail, (
            f"the rejection does not name the configured limit {configured}: {detail}"
        )
    finally:
        config.MAX_TOOLS = original
        if server_mod is not None and server_original is not None:
            server_mod.MAX_TOOLS = server_original


def test_j_the_request_guard_still_accepts_a_legal_subset():
    """Non-vacuity: the new guard must not reject a normal subset."""
    from academicai.request_guards import validate_chat_request_body

    body = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "tool_choice": _subset_body(3, depth=2),
    }
    validate_chat_request_body(body)  # must not raise


# ---------------------------------------------------------------------------
# The guard must be wired into BOTH routes and pinned there
# ---------------------------------------------------------------------------
#
# Review F4: five single-line mutations of the guard survived the suite --
# including removing the call from the Responses route entirely. The claim "wired
# into both routes" was true but unpinned. These tests drive the actual ASGI
# routes, so a missing call or a swapped status code fails here.


@pytest.fixture()
def guarded_client(monkeypatch):
    """
    An app client whose upstream is provably never reached.

    The stub patches the **real seam** the pipeline calls
    (``server.academicai.completion``), not a name that merely sounds right. An
    earlier version patched ``app.execute_completion`` with ``raising=False`` --
    a function that exists nowhere in the repo. The patch silently created a dead
    attribute, the legal control request reached the real upstream, and
    ``attempted`` stayed empty, so the "no upstream call" assertion proved nothing.
    ``raising=True`` (the default) makes a wrong target fail loudly instead.
    """
    import server
    from fastapi.testclient import TestClient

    app_module = server
    attempted: list[str] = []

    async def refuse(*args, **kwargs):  # noqa: ANN002, ANN003
        attempted.append("upstream")
        raise AssertionError("the upstream was called; the guard did not fire first")

    monkeypatch.setattr(app_module.academicai, "completion", refuse)

    client = TestClient(app_module.app)
    headers = {"Authorization": f"Bearer {app_module.API_KEY}"}
    return client, headers, attempted


def _posted_tool_choice(client, headers, route: str, choice: dict):
    """POST a chat or responses request with ``choice`` and return the response."""
    if route == "chat":
        payload = {
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [],
            "tool_choice": choice,
        }
        return client.post("/v1/chat/completions", headers=headers, json=payload)
    payload = {"model": "gpt-5-mini", "input": "hi", "tool_choice": choice}
    return client.post("/v1/responses", headers=headers, json=payload)


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_k_an_oversized_subset_is_413_on_both_routes(route, guarded_client, pinned_limits):
    """
    65 entries must be refused by the guard, on both routes, before any upstream call.

    The status is 413 -- the same answer a client gets for too many `tools`, because
    it is the same class of limit. This is not the tool-choice 400: an oversized
    subset is a size problem, not an uninterpretable choice.
    """
    client, headers, attempted = guarded_client
    response = _posted_tool_choice(client, headers, route, _subset_body(65, depth=2))
    assert response.status_code == 413, (
        f"{route} returned {response.status_code} for 65 subset entries; expected the guard's "
        f"413 (body: {response.text[:200]})"
    )
    assert "allowed_tools.tools" in response.text, response.text[:200]
    assert not attempted, "the guard did not fire before the upstream call"


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_k_a_non_object_entry_is_422_on_both_routes(route, guarded_client):
    """
    A non-object entry is a schema error (422), not a size error.

    Same class as a malformed entry under `tools`: the shape is wrong, so the
    answer is 422 and names the entry path.
    """
    client, headers, attempted = guarded_client
    choice = {"allowed_tools": {"mode": "auto", "tools": ["not-an-object"]}}
    response = _posted_tool_choice(client, headers, route, choice)
    assert response.status_code == 422, (
        f"{route} returned {response.status_code} for a non-object entry; expected 422 "
        f"(body: {response.text[:200]})"
    )
    assert "tools[0]" in response.text, response.text[:200]
    assert not attempted, "the guard did not fire before the upstream call"


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_k_an_oversized_entry_is_413_on_both_routes(route, guarded_client):
    """
    One entry above ``MAX_TOOL_SCHEMA_CHARS`` is refused, not silently accepted.

    The real configured limit is used (no monkeypatch): ``_get_limit`` prefers the
    ``server`` re-export over ``academicai.config``, so patching only ``config``
    would leave the bound unpinned while looking like a limit test.
    """
    from academicai.config import MAX_TOOL_SCHEMA_CHARS

    client, headers, attempted = guarded_client
    big = {
        "allowed_tools": {
            "mode": "auto",
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "alpha"},
                    "description": "x" * (MAX_TOOL_SCHEMA_CHARS + 1),
                }
            ],
        }
    }
    response = _posted_tool_choice(client, headers, route, big)
    assert response.status_code == 413, (
        f"{route} returned {response.status_code} for an oversized entry; expected 413 "
        f"(body: {response.text[:200]})"
    )
    assert str(MAX_TOOL_SCHEMA_CHARS) in response.text, response.text[:200]
    assert not attempted, "the guard did not fire before the upstream call"


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_k_exactly_the_limit_is_still_accepted(route, guarded_client, pinned_limits):
    """
    The size bound is inclusive: 64 entries are **not** a size violation.

    Scope, explicitly: this proves the *limit* is not off by one, not that the
    declaration is legal. 64 entries without a usable name are still rejected by the
    declaration walk (a different check, and the body below is deliberately minimal).
    An earlier version of this test asserted ``attempted == ["upstream"]`` here and
    failed, because the declaration itself was invalid -- which is the correct
    behaviour and not a stub problem.
    """
    client, headers, attempted = guarded_client
    response = _posted_tool_choice(client, headers, route, _subset_body(64, depth=1))
    assert "exceeds the limit" not in response.text, (
        f"{route} rejected exactly 64 entries at the bound; the limit is off by one "
        f"(body: {response.text[:200]})"
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_k_a_legal_request_really_reaches_the_stubbed_seam(route, guarded_client):
    """
    Prove the fixture's stub is live, so ``assert not attempted`` is not vacuous.

    The request must be legal *end to end*: a subset naming `alpha` needs `alpha` in
    the offered catalogue, otherwise the pipeline rejects it with
    ``tool_choice_violation`` before any upstream call and the stub proves nothing.
    (An earlier version of this test forgot the catalogue and failed for that reason --
    correct behaviour, wrong test.)
    """
    from fastapi.testclient import TestClient

    import server

    _client, _headers, attempted = guarded_client
    own = TestClient(server.app)
    auth = {"Authorization": f"Bearer {server.API_KEY}"}
    tool = {"type": "function", "function": {"name": "alpha", "parameters": {"type": "object"}}}
    choice = {"allowed_tools": {"mode": "auto", "tools": [tool]}}
    if route == "chat":
        payload = {
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [tool],
            "tool_choice": choice,
        }
        response = own.post("/v1/chat/completions", headers=auth, json=payload)
    else:
        payload = {
            "model": "gpt-5-mini",
            "input": "hi",
            "tools": [tool],
            "tool_choice": choice,
        }
        response = own.post("/v1/responses", headers=auth, json=payload)

    assert response.status_code != 413, (
        f"{route}: a legal one-entry subset was rejected by the guard: {response.text[:200]}"
    )
    assert attempted == ["upstream"], (
        f"{route}: a legal request did not reach the stubbed upstream seam "
        f"(attempted={attempted!r}, status={response.status_code}, "
        f"body={response.text[:160]}); the fixture would be vacuous for every refusal test"
    )


def test_k_the_flat_subset_is_bounded_too(guarded_client, pinned_limits):
    """The flat form (`tool_choice.tools`) gets the same bound as the nested one."""
    client, headers, attempted = guarded_client
    choice = {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [
            {"type": "function", "function": {"name": f"t{index}"}} for index in range(65)
        ],
    }
    response = _posted_tool_choice(client, headers, "chat", choice)
    assert response.status_code == 413, (
        f"the flat subset was not bounded: {response.status_code} (body: {response.text[:200]})"
    )
    assert "exceeds the limit" in response.text, response.text[:200]
    assert not attempted, "the guard did not fire before the upstream call"


def test_j_the_request_guard_rejects_an_oversized_subset_entry_by_size():
    """
    The per-entry size check, not only the count (dispatch MAJOR-1 point 3).

    A single entry is as large as ``MAX_TOOL_SCHEMA_CHARS`` allows, which has no
    relation to how many entries there are. The guard must measure it, again
    before any traversal.
    """
    from academicai.config import MAX_TOOL_SCHEMA_CHARS
    from academicai.request_guards import validate_chat_request_body
    from fastapi import HTTPException

    oversized = {
        "type": "function",
        "function": {"name": "alpha", "description": "x" * (MAX_TOOL_SCHEMA_CHARS + 1)},
    }
    body = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "tool_choice": {"type": "allowed_tools", "tools": [oversized]},
    }
    with pytest.raises(HTTPException) as raised:
        validate_chat_request_body(body)
    assert raised.value.status_code == 413, raised.value.status_code
    message = str(raised.value.detail)
    assert "tools[0]" in message, f"the entry path is missing: {message}"
    assert str(MAX_TOOL_SCHEMA_CHARS) in message, (
        f"the size limit is missing from the message: {message}"
    )


def test_j_a_hosted_type_in_a_tool_entry_is_a_named_400():
    """
    Review MINOR-2: an entry `type` was never enum-checked, so a hosted tool
    slipped through the subset while the docs claimed it was rejected.
    """
    cases = [
        {"allowed_tools": {"tools": [{"type": "web_search", "name": "alpha"}]}},
        {"type": "allowed_tools", "tools": [{"type": "file_search", "function": {"name": "alpha"}}]},
    ]
    for probe in cases:
        with pytest.raises(AcademicAIError) as raised:
            translate(probe)
        message = str(raised.value)
        assert "hosted" in message, (
            f"a hosted entry type was not named as hosted: {message}"
        )


@pytest.mark.parametrize("entry_type", ["custom", "AUTO", "allowed_tools", ""])
def test_j_an_unknown_entry_type_is_rejected_with_path_and_enum(entry_type):
    """Every entry type other than `function` is rejected, naming path and allowed value."""
    probe = {"allowed_tools": {"tools": [{"type": entry_type, "name": "alpha"}]}}
    with pytest.raises(AcademicAIError) as raised:
        translate(probe)
    message = str(raised.value)
    assert "tools[0].type" in message or "'type'" in message, (
        f"the rejection does not name the entry path: {message}"
    )


def test_j_an_entry_without_a_type_stays_legal():
    """Non-vacuity: the enum applies only when `type` is present."""
    translated = translate({"allowed_tools": {"tools": [{"name": "alpha"}]}})
    assert translated.allowed_names == ("alpha",)


def test_j_a_non_object_function_under_a_known_type_names_the_path():
    """
    Review MINOR-3: `{"type":"function","function":"alpha"}` used to report
    "unknown tool_choice type 'function'" -- a wrong reason, no path.
    """
    for bad in ("alpha", None, 5):
        with pytest.raises(AcademicAIError) as raised:
            translate({"type": "function", "function": bad})
        message = str(raised.value)
        assert "unknown tool_choice type" not in message, (
            f"the wrong reason is back for function={bad!r}: {message}"
        )
        assert "function" in message, f"the path 'function' is missing: {message}"
        assert "JSON object" in message, (
            f"the expected type is missing for function={bad!r}: {message}"
        )


def test_j_a_non_bool_strict_reads_as_a_boolean_not_a_class_repr():
    """Review MINOR-3: `_TYPE_LABELS` lacked bool, so the message leaked `<class 'bool'>`."""
    with pytest.raises(AcademicAIError) as raised:
        translate(
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "function": {"name": "alpha"}, "strict": "yes"}],
            }
        )
    message = str(raised.value)
    assert "<class" not in message, f"a raw class repr leaked into the message: {message}"
    assert "boolean" in message, f"bool has no human label: {message}"


def test_j_a_tolerated_empty_name_cannot_smuggle_further_keys():
    """
    Review MINOR-4: the tolerated `{"name": ""}` object was skipped entirely, so
    any extra key inside it was silently ignored.
    """
    cases = [
        {"type": "auto", "function": {"name": "", "junk": [1]}},
        {"type": "auto", "function": {"name": " ", "description": 5}},
        {"type": "required", "function": {"name": "", "Name": "x"}},
    ]
    for probe in cases:
        with pytest.raises(AcademicAIError) as raised:
            translate(probe)
        message = str(raised.value)
        assert "function" in message, (
            f"the extra key inside the tolerated function object was accepted: {probe!r}"
        )


def test_j_the_degenerate_empty_name_alone_stays_tolerated():
    """Non-vacuity for MINOR-4: `{"type":"auto","function":{"name":""}}` stays legal."""
    translated = translate({"type": "auto", "function": {"name": ""}})
    assert translated.mode == "auto"
