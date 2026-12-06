"""
Tool-Choice-Enforcement (Spec T1, restrukturiert nach Spec T1b)

Setzt die Toolwahl eines Clients *vor* der Serialisierung der Modellantwort durch.
Ein einziger Prüfpfad wird von der Chat-Completions- und der Responses-Route
genutzt (beide laufen durch ``_execute_completion_pipeline``):

  canonical_tool_choice(raw)   -> der EINE kanonische Zustand (einziger Rohleser
                                  der tool_choice-Angabe in diesem Modul)
  normalize_tool_choice(raw)   -> derselbe Zustand als ToolChoiceDecision
  plan_tools(tools, decision)  -> die tatsächlich anzubietenden Tool-Definitionen
  validate_result(...)         -> typisierte Ausnahme bei Verstoss

**Einziger Rohleser.** ``canonical_tool_choice`` liest die gesamte
Client-Angabe (``type``, ``allowed_tools``, ``function``, ``name``, ``mode``)
gemeinsam und liefert *genau einen* Zustand:

  ``mode``          auto | none | required | named | allowed
  ``single_name``   der genannte Tool-Name (nur ``named``)
  ``allowed_names`` die erlaubte Teilmenge (nur ``allowed``)
  ``parallel_ok``   False nur bei explizitem ``parallel_tool_calls: false``
  ``requires_call`` ob mindestens ein Aufruf verpflichtend ist

Kein anderer Codepfad **in diesem Modul** liest diese Rohschlüssel; ``app.py`` und
``responses.py`` konsumieren nur den normalisierten Zustand. ``tool_emulation.py`` liest
``function``/``name`` weiterhin selbst für die Prompt-Erzeugung — über HTTP kein
Umgehungspfad, weil die Pipeline die normalisierte Entscheidung übergibt, für direkte
Aufrufer der Emulations-Helfer aber ein zweiter Rohleser. Diese Lücke schließt T1d
(striktes Eingangsschema mit genau einem tabellengesteuerten Leser).

**Explizite Präzedenz** (erster Treffer gewinnt, in dieser Reihenfolge):

  1. ``allowed_tools``-Schlüssel vorhanden -> der ``type`` muss fehlen oder
     ``allowed_tools`` sein, sonst 400, das beide nennt.
  2. sonst ``type == "allowed_tools"`` -> flache Form (``mode``/``tools`` auf
     oberster Ebene).
  3. sonst ``type`` in ``auto``/``none``/``required`` (``strip`` + ``lower``) ->
     einfache Wahl; ein Tool-Name daneben ist ein Konflikt.
  4. sonst ``type`` fehlt oder ``function`` -> benannte Wahl, Name erforderlich.
  5. sonst hosted -> 400, das den Typ als hosted nennt; sonst unbekannt -> 400
     ``unknown tool_choice type``.

``parallel_tool_calls`` wird zuerst geprüft, weil es von der Wahl unabhängig ist;
innerhalb einer Stufe gilt die Reihenfolge Typ -> Name -> Teilmenge.

Unterstützte Entscheidungen:

  ``none``      reiner Textpfad: kein Katalog, keine Tool-Anweisung, keine JSON-Hülle;
                ohne mitgeschickte Tool-Definition bleibt eine JSON-Antwort zudem
                unverändert (keine Human-Umschreibung)
  ``auto``      Katalog anbieten, Text oder registrierter Aufruf erlaubt
  ``required``  Katalog anbieten, mindestens ein Aufruf verpflichtend

Die einfachen Wahlen sind in beiden Schreibweisen zulässig: ``"auto"`` und
``{"type": "auto"}`` (analog ``none``/``required``) sind derselbe Vertrag; die
Objektform wird auf ihre Stringform abgebildet. Der ``type`` einer Objektform wird
dafür wie die Stringform normalisiert (``strip`` + ``lower``): ``{"type": "AUTO"}``
ist ``"AUTO"`` und damit ``"auto"``. Ein Tool-Name neben einer einfachen Wahl ist
widersprüchlich und wird fail-closed abgelehnt, statt den Namen still fallen zu
lassen (``{"type": "required", "function": {"name": X}}`` erlaubte sonst jedes
registrierte Tool). Dasselbe gilt für den Schlüssel ``allowed_tools`` neben einem
anderen Typ: ``{"type": "none", "allowed_tools": {...}}``, ``{"type": "required",
...}``, ``{"type": "function", "function": {...}, "allowed_tools": {...}}`` und
``{"type": "web_search", "allowed_tools": {...}}`` sind Widersprüche und werden
mit ``unsupported_tool_choice`` abgewiesen, statt als erlaubte Teilmenge
durchzurutschen.
  ``named``     ausschließlich die Signatur des genannten Tools, Aufruf verpflichtend
  ``allowed``   Teilmenge (``allowed_tools``), ``mode: auto|required``; verschachtelt
                (``{"type": "allowed_tools", "allowed_tools": {...}}``) oder flach
                (``{"type": "allowed_tools", "mode": ..., "tools": [...]}``)
  ``invalid``   nicht interpretierbare Client-Angabe (``unsupported_tool_choice``),
                inklusive hosted tools wie ``{"type": "web_search"}``: die Emulation
                bildet nur Funktions-Tools ab und lehnt den Rest fail-closed ab. Ein
                unbekannter ``type`` wird als unbekannt benannt, nicht als hosted tool.

Jeder Verstoss wird als :class:`ToolChoiceError` (HTTP 400) mit einem stabilen
``code`` und einer Meldung, die den Grund nennt, geworfen. Das ist die einzige
HTTP-Abbildung; die Exception wird zentral vom ``AcademicAIError``-Handler der
App serialisiert (Body: ``{"error": {"code": ..., "message": ...}}``).
"""

from dataclasses import dataclass, field, replace
from typing import Any, Optional

from academicai.errors import BadRequestError
from academicai.tool_emulation import _extract_json_object, _repair_and_load_json

TOOL_CHOICE_VIOLATION = "tool_choice_violation"
UNSUPPORTED_TOOL_CHOICE = "unsupported_tool_choice"

MODE_NONE = "none"
MODE_AUTO = "auto"
MODE_REQUIRED = "required"
MODE_NAMED = "named"
MODE_ALLOWED = "allowed"
MODE_INVALID = "invalid"

_ALLOWED_MODES = (MODE_AUTO, MODE_REQUIRED)
# Bekannte Hosted-/Provider-Tools: von der Emulation nicht abgebildet, aber ein
# benannter Widerspruch zur Client-Angabe -- daher eine eigene, klare Meldung.
_HOSTED_TOOL_TYPES = frozenset(
    {
        "web_search",
        "web_search_preview",
        "file_search",
        "code_interpreter",
        "image_generation",
        "computer_use_preview",
        "local_shell",
        "mcp",
    }
)
_MISSING = object()


# ---------------------------------------------------------------------------
# Fehlerabbildung (eine Stelle, beide Routen)
# ---------------------------------------------------------------------------


class ToolChoiceError(BadRequestError):
    """Expliziter 400-Fehler für die Toolwahl (Code + Klartextgrund)."""

    def __init__(self, message: str, code: str):
        super().__init__(
            message,
            status_code=400,
            error_code=code,
            error_type="invalid_request_error",
        )
        self.code = code


def tool_choice_violation(message: str) -> ToolChoiceError:
    """Antwort des Modells verletzt die Toolwahl des Clients (``tool_choice_violation``)."""
    return ToolChoiceError(message, TOOL_CHOICE_VIOLATION)


def unsupported_tool_choice(message: str) -> ToolChoiceError:
    """Die Toolwahl des Clients ist nicht interpretierbar (``unsupported_tool_choice``)."""
    return ToolChoiceError(message, UNSUPPORTED_TOOL_CHOICE)


# ---------------------------------------------------------------------------
# Entscheidung
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalToolChoice:
    """
    Der EINE kanonische Zustand einer Client-Toolwahl (Spec T1b).

    Genau diese fünf Felder; keine Zweitschreibweise eines Feldes (kein ``name``
    neben ``single_name``, kein ``allows_parallel`` neben ``parallel_ok``), damit
    eine Entscheidung nicht auf zwei Wegen gelesen werden kann.
    """

    mode: str
    single_name: Optional[str] = None
    allowed_names: tuple[str, ...] = ()
    parallel_ok: bool = True
    requires_call: bool = False


@dataclass(frozen=True)
class ToolChoiceDecision:
    """Normalisierte Toolwahl eines Requests (Adapter-Sicht auf den kanonischen Zustand)."""

    mode: str
    requires_call: bool = False
    allows_parallel: bool = True
    name: Optional[str] = None
    allowed_names: tuple[str, ...] = ()
    # Nach plan_tools: Namen, die das Modell aufrufen darf (None = noch nicht aufgeloest).
    permitted_names: Optional[frozenset[str]] = None
    reason: Optional[str] = None
    raw: Any = field(default=None, repr=False)

    @property
    def is_text_path(self) -> bool:
        """True, wenn der Request ohne Toolkatalog und ohne JSON-Hülle laufen muss."""
        return self.mode == MODE_NONE


@dataclass(frozen=True)
class ToolPlan:
    """Welche Tool-Definitionen der Upstream-Prompt anbieten darf."""

    tools: list[dict[str, Any]]
    json_mode: bool
    decision: ToolChoiceDecision


def _tool_name(tool_def: Any) -> str:
    """
    Funktionsname einer **Tool-Definition** (nested oder flach), nicht der Wahl.

    Die Schlüssel ``function``/``name`` einer Tool-*Definition* (Request-Katalog)
    sind etwas anderes als die gleichnamigen Schlüssel der Client-*Wahl*: letztere
    liest allein :func:`canonical_tool_choice`.
    """
    if not isinstance(tool_def, dict):
        return ""
    fn = tool_def.get("function")
    name = fn.get("name") if isinstance(fn, dict) else tool_def.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return ""


def _shown_type(value: Any) -> str:
    """Ein Typ, wie ihn eine Konfliktmeldung nennt (normalisiert, sonst ``repr``)."""
    if isinstance(value, str):
        return value.strip().lower()
    return repr(value)


def _declared_tool_name(nested_function: Any, flat_name: Any) -> str:
    """
    Der genannte Tool-Name aus **bereits gelesenen** Werten (nested vor flach).

    Nimmt bewusst keine Rohangabe entgegen: den Client-Dict liest allein
    :func:`canonical_tool_choice`, damit kein zweiter Codepfad die Schlüssel
    ``function`` / ``name`` interpretiert.
    """
    if isinstance(nested_function, dict):
        value = nested_function.get("name")
    else:
        value = flat_name
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""


def _parse_allowed_tools(
    mode_value: Any,
    tools_value: Any,
    *,
    parallel_ok: bool,
) -> CanonicalToolChoice:
    """
    Der ``allowed_tools``-Teilsatz aus **bereits gelesenen** ``mode``/``tools``-Werten.

    Gilt für beide Formen: verschachtelt (``allowed_tools``-Objekt der Chat-Route)
    und flach (``mode``/``tools`` auf oberster Ebene der Responses-Route).
    """
    mode = MODE_AUTO if mode_value is _MISSING else mode_value
    normalized_mode = mode.strip().lower() if isinstance(mode, str) else None
    if normalized_mode not in _ALLOWED_MODES:
        raise unsupported_tool_choice(
            f"allowed_tools.mode {mode!r} is not supported; expected 'auto' or 'required'"
        )

    listed = tools_value
    if not isinstance(listed, list) or not listed:
        raise unsupported_tool_choice(
            "allowed_tools.tools must be a non-empty list of tool definitions"
        )

    names: list[str] = []
    for tool in listed:
        declared = _tool_name(tool)
        if declared and declared not in names:
            names.append(declared)
    if not names:
        raise unsupported_tool_choice("allowed_tools.tools contains no usable function name")

    return CanonicalToolChoice(
        mode=MODE_ALLOWED,
        allowed_names=tuple(names),
        parallel_ok=parallel_ok,
        requires_call=normalized_mode == MODE_REQUIRED,
    )


def normalize_parallel_tool_calls(raw: Any) -> Optional[bool]:
    """
    Normalisiert ``parallel_tool_calls``.

    ``False`` begrenzt einen Request auf höchstens einen Aufruf; ``True`` und
    nicht gesetzt (``None``) bleiben unbegrenzt. Ein anderer Typ ist keine
    interpretierbare Angabe und wird als ``unsupported_tool_choice`` abgewiesen,
    statt als "unbegrenzt" durchzurutschen.
    """
    if raw is None or isinstance(raw, bool):
        return raw
    raise unsupported_tool_choice(
        f"parallel_tool_calls has unsupported type {type(raw).__name__}; expected a boolean"
    )


def allows_parallel_calls(raw: Any) -> bool:
    """
    Ob die Toolwahl mehr als einen Aufruf zulässt.

    Nur ein **explizites** ``False`` begrenzt; ``True`` und nicht gesetzt bleiben
    unbegrenzt. Die Regel steht genau einmal hier und wird von der
    Normalisierung wie von der Ergebnisprüfung genutzt.
    """
    return normalize_parallel_tool_calls(raw) is not False


def canonical_tool_choice(
    raw: Any,
    *,
    parallel_tool_calls: Optional[bool] = None,
) -> CanonicalToolChoice:
    """
    Der EINE kanonische Normalisierer: liest die gesamte Client-Angabe gemeinsam.

    Dies ist der einzige Ort im Modul, der die Rohschlüssel ``type``,
    ``allowed_tools``, ``function``, ``name`` und ``mode`` liest. Alles wird
    zusammen gelesen und gegen die dokumentierte Präzedenz geprüft, statt in
    sequentiellen Zweigen jeweils nur die Schlüssel zu kennen, die der Zweig
    gerade braucht -- genau daraus entstand die wiederkehrende Fehlerklasse.

    Reihenfolge (erster Treffer gewinnt):

      1. ``allowed_tools``-Schlüssel vorhanden -> ``type`` muss fehlen oder
         ``allowed_tools`` sein; sonst 400, das beide nennt
      2. sonst ``type == "allowed_tools"`` -> flache Form (``mode``/``tools``
         auf oberster Ebene), Default ``mode: auto``
      3. sonst ``type`` in ``auto``/``none``/``required`` (``strip`` + ``lower``)
         -> einfache Wahl; ein Tool-Name daneben ist ein Konflikt
      4. sonst ``type`` fehlt oder ``function`` -> benannte Wahl, Name Pflicht
      5. sonst hosted -> 400 als hosted benannt; sonst unbekannt -> 400
         ``unknown tool_choice type``

    ``parallel_tool_calls`` wird zuerst geprüft (unabhängig von der Wahl); ein
    nicht-boolescher Wert ist ein 400, kein "unbegrenzt". ``None`` als
    ``tool_choice`` ist ``auto`` -- der Vertrag vor der Durchsetzung.

    Raises:
        ToolChoiceError: 400 ``unsupported_tool_choice``, dessen Meldung den
        Konflikt benennt.
    """
    parallel_ok = allows_parallel_calls(parallel_tool_calls)

    if raw is None:
        return CanonicalToolChoice(mode=MODE_AUTO, parallel_ok=parallel_ok)

    if isinstance(raw, str):
        choice = raw.strip()
        if not choice:
            raise unsupported_tool_choice(
                "tool_choice is an empty string; expected 'none', 'auto', 'required' "
                "or a tool name"
            )
        lowered = choice.lower()
        if lowered in (MODE_NONE, MODE_AUTO, MODE_REQUIRED):
            return CanonicalToolChoice(
                mode=lowered,
                parallel_ok=parallel_ok,
                requires_call=lowered == MODE_REQUIRED,
            )
        return CanonicalToolChoice(
            mode=MODE_NAMED,
            single_name=choice,
            parallel_ok=parallel_ok,
            requires_call=True,
        )

    if not isinstance(raw, dict):
        raise unsupported_tool_choice(
            f"tool_choice has unsupported type {type(raw).__name__}; "
            "expected a string or an object"
        )

    # Die gesamte Angabe auf einmal lesen: Typ, Name, Teilmenge, Flachfelder.
    raw_type = raw.get("type", _MISSING)
    nested_allowed = raw.get("allowed_tools", _MISSING)
    declared_name = _declared_tool_name(raw.get("function"), raw.get("name"))
    flat_mode = raw.get("mode", _MISSING)
    flat_tools = raw.get("tools", _MISSING)

    has_type = raw_type is not _MISSING
    normalized_type = raw_type.strip().lower() if isinstance(raw_type, str) else None
    has_allowed_key = nested_allowed is not _MISSING

    # Stufe 1: Der Schlüssel ``allowed_tools`` verlangt einen fehlenden oder
    # passenden Typ. Ein fremder Typ ist ein Widerspruch, keine Rangfolge.
    if has_allowed_key:
        if has_type and normalized_type != "allowed_tools":
            raise unsupported_tool_choice(
                f"tool_choice type {_shown_type(raw_type)!r} must not carry 'allowed_tools'; "
                "use type 'allowed_tools' to restrict the choice to a subset"
            )
        if declared_name:
            raise unsupported_tool_choice(
                "tool_choice carries 'allowed_tools' beside a tool name "
                f"({declared_name!r}); a subset and a single name are contradictory"
            )
        if not isinstance(nested_allowed, dict):
            raise unsupported_tool_choice(
                "tool_choice 'allowed_tools' must be an object with 'mode' and 'tools'"
            )
        return _parse_allowed_tools(
            nested_allowed.get("mode", _MISSING),
            nested_allowed.get("tools", _MISSING),
            parallel_ok=parallel_ok,
        )

    # Stufe 2: ``type == "allowed_tools"`` -> flache Form auf oberster Ebene.
    if normalized_type == "allowed_tools":
        if declared_name:
            raise unsupported_tool_choice(
                "tool_choice type 'allowed_tools' must not carry a tool name "
                f"({declared_name!r}); list it under 'tools' instead"
            )
        return _parse_allowed_tools(flat_mode, flat_tools, parallel_ok=parallel_ok)

    # Stufe 3: einfache Wahlen, case-insensitiv; kein Tool-Name daneben.
    if normalized_type in (MODE_AUTO, MODE_NONE, MODE_REQUIRED):
        if declared_name:
            raise unsupported_tool_choice(
                f"tool_choice type {normalized_type!r} must not carry a tool name "
                f"(got {declared_name!r}); use type 'function' to name exactly one tool"
            )
        return CanonicalToolChoice(
            mode=normalized_type,
            parallel_ok=parallel_ok,
            requires_call=normalized_type == MODE_REQUIRED,
        )

    # Stufe 4: fehlender Typ oder ``function`` -> benannte Wahl, Name erforderlich.
    if not has_type or normalized_type == "function":
        if not declared_name:
            raise unsupported_tool_choice(
                "tool_choice object names no tool; expected "
                '{"type": "function", "function": {"name": ...}}'
            )
        return CanonicalToolChoice(
            mode=MODE_NAMED,
            single_name=declared_name,
            parallel_ok=parallel_ok,
            requires_call=True,
        )

    # Stufe 5: ein Nicht-String-Typ ist kein "kein Typ"; hosted und unbekannt
    # werden unterschiedlich benannt, damit die Meldung den Grund trägt.
    if not isinstance(raw_type, str):
        raise unsupported_tool_choice(
            f"unknown tool_choice type {raw_type!r}; expected a string such as "
            "'auto', 'none', 'required', 'function' or 'allowed_tools'"
        )
    if normalized_type in _HOSTED_TOOL_TYPES:
        raise unsupported_tool_choice(
            f"tool_choice type {normalized_type!r} names a hosted tool that this proxy does "
            "not emulate; only function tools are supported"
        )
    raise unsupported_tool_choice(
        f"unknown tool_choice type {normalized_type!r}; expected 'auto', 'none', 'required', "
        "'function', 'allowed_tools' or no type at all"
    )


def normalize_tool_choice(
    raw: Any,
    *,
    parallel_tool_calls: Optional[bool] = None,
) -> ToolChoiceDecision:
    """
    Adapter auf den kanonischen Zustand (bestehende Aufrufer und Suiten).

    Eine nicht interpretierbare Angabe ergibt ``mode="invalid"`` mit ``reason``;
    ``plan_tools`` weist sie als ``unsupported_tool_choice`` ab, statt sie
    stillschweigend zu erraten. Der Rohwert wird nur für Logging/Diagnose
    mitgeführt und in diesem Modul nicht mehr interpretiert.
    """
    try:
        state = canonical_tool_choice(raw, parallel_tool_calls=parallel_tool_calls)
    except ToolChoiceError as exc:
        return ToolChoiceDecision(mode=MODE_INVALID, reason=exc.message, raw=raw)

    return ToolChoiceDecision(
        mode=state.mode,
        requires_call=state.requires_call,
        allows_parallel=state.parallel_ok,
        name=state.single_name,
        allowed_names=state.allowed_names,
        raw=raw,
    )


def plan_tools(tools: Any, decision: ToolChoiceDecision) -> ToolPlan:
    """
    Bestimmt die Tool-Definitionen, die der Upstream-Prompt anbieten darf.

    ``none`` -> leerer Plan, JSON-Mode aus. ``named`` -> genau eine Signatur.
    ``allowed`` -> nur die erlaubten Signaturen. ``auto``/``required`` -> alle.
    Eine nicht auslieferbare Wahl (unbekannter Name, leerer Katalog) ist ein
    expliziter Fehler statt eines stillschweigend reduzierten Katalogs.
    """
    if decision.mode == MODE_INVALID:
        raise unsupported_tool_choice(
            decision.reason or "tool_choice is not supported by this endpoint"
        )
    if decision.mode == MODE_NONE:
        return ToolPlan(
            tools=[],
            json_mode=False,
            decision=replace(decision, permitted_names=frozenset()),
        )

    catalogue = list(tools) if isinstance(tools, list) else []
    registered = frozenset(name for name in (_tool_name(t) for t in catalogue) if name)

    if decision.mode == MODE_NAMED:
        target = decision.name or ""
        selected = [t for t in catalogue if _tool_name(t) == target]
        if not selected:
            raise tool_choice_violation(
                f"tool_choice names the tool '{target}', but this request provides no such "
                f"tool definition (provided: {sorted(registered) or 'none'})"
            )
        return ToolPlan(
            tools=selected,
            json_mode=True,
            decision=replace(decision, permitted_names=frozenset({target})),
        )

    if decision.mode == MODE_ALLOWED:
        allowed = frozenset(decision.allowed_names)
        selected = [t for t in catalogue if _tool_name(t) in allowed]
        if not selected:
            raise tool_choice_violation(
                f"allowed_tools lists {sorted(allowed)} but this request provides none of "
                f"them (provided: {sorted(registered) or 'none'})"
            )
        exposed = frozenset(name for name in (_tool_name(t) for t in selected) if name)
        return ToolPlan(
            tools=selected,
            json_mode=True,
            decision=replace(decision, permitted_names=exposed),
        )

    if not catalogue:
        if decision.requires_call:
            raise tool_choice_violation(
                f"tool_choice '{decision.mode}' requires at least one tool call, but this "
                "request provides no tool definitions"
            )
        return ToolPlan(
            tools=[],
            json_mode=False,
            decision=replace(decision, permitted_names=registered),
        )

    return ToolPlan(
        tools=catalogue,
        json_mode=True,
        decision=replace(decision, permitted_names=registered),
    )


# ---------------------------------------------------------------------------
# Ergebnisprüfung
# ---------------------------------------------------------------------------


def _raw_call_entries(raw_answer_text: Any) -> list[tuple[str, Any]]:
    """Rohe (Name, arguments) der Modellantwort -- vor jeder Koerzierung."""
    data = _extract_json_object(raw_answer_text) if isinstance(raw_answer_text, str) else None
    if not isinstance(data, dict):
        return []

    action = data.get("action")
    if action == "tool_call":
        entries: list[dict[str, Any]] = [data]
    elif action == "tool_calls":
        calls = data.get("calls")
        entries = [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []
    else:
        return []

    result: list[tuple[str, Any]] = []
    for entry in entries:
        raw_name = entry.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        result.append((name, entry.get("arguments", _MISSING)))
    return result


def _reject_non_object_arguments(raw_answer_text: Any) -> None:
    """Ein Argumentwert, der kein JSON-Objekt ist, wird abgelehnt statt zu ``{}``."""
    for name, raw_args in _raw_call_entries(raw_answer_text):
        if raw_args is _MISSING or isinstance(raw_args, dict):
            continue
        if isinstance(raw_args, str) and isinstance(_repair_and_load_json(raw_args), dict):
            continue
        received = type(raw_args).__name__ if not isinstance(raw_args, str) else "string"
        raise tool_choice_violation(
            f"tool call '{name or '?'}' supplied non-object arguments ({received}); "
            "arguments must be a JSON object -- the proxy does not coerce them to {}"
        )


def _required_parameters(tool_def: Any) -> tuple[str, ...]:
    """Pflichtparameter-Namen aus dem registrierten Schema (nested oder flach)."""
    if not isinstance(tool_def, dict):
        return ()
    fn = tool_def.get("function")
    schema = fn.get("parameters") if isinstance(fn, dict) else tool_def.get("parameters")
    if not isinstance(schema, dict):
        return ()
    required = schema.get("required")
    if not isinstance(required, list):
        return ()
    return tuple(
        entry.strip()
        for entry in required
        if isinstance(entry, str) and entry.strip()
    )


def _reject_missing_arguments(
    raw_answer_text: Any,
    required_by_name: dict[str, tuple[str, ...]],
) -> None:
    """
    Ein Aufruf **ohne** ``arguments``-Schlüssel wird abgelehnt, wenn das
    registrierte Schema Pflichtparameter deklariert.

    ``{}`` wäre hier kein neutraler Platzhalter, sondern eine Erfindung des
    Proxys: der Aufruf kann ohne die Pflichtargumente nicht ausgeführt werden.
    Deklariert das Schema keine Pflichtparameter, bleibt ``{}`` der (unschädliche)
    Normalwert. Ein explizit geliefertes ``{}`` bleibt unverändert Sache des
    Clients; eine Schema-**Wert**prüfung gehört nicht zu T1.
    """
    for name, raw_args in _raw_call_entries(raw_answer_text):
        if raw_args is not _MISSING:
            continue
        required = required_by_name.get(name, ())
        if required:
            raise tool_choice_violation(
                f"tool call '{name or '?'}' supplied no arguments, but its registered schema "
                f"declares the required parameter(s) {list(required)}; the proxy does not "
                "invent them as {}"
            )


def validate_result(
    decision: ToolChoiceDecision,
    parsed_calls: Any,
    raw_answer_text: Any,
    *,
    parallel_tool_calls: Optional[bool] = None,
    tool_definitions: Any = None,
) -> list[dict[str, Any]]:
    """
    Prüft die geparste Modellantwort gegen die normalisierte Toolwahl.

    ``tool_definitions`` sind die in diesem Request angebotenen Tool-Definitionen;
    daraus stammt die Pflichtparameter-Prüfung für Aufrufe ohne ``arguments``.

    Raises:
        ToolChoiceError: 400 ``tool_choice_violation`` mit Klartextgrund bei
        fehlenden Pflichtargumenten, nicht-objektfähigen Argumenten, zu vielen
        parallelen Aufrufen, einer Textantwort trotz Pflichtaufruf oder einem
        nicht erlaubten Tool-Namen.
    """
    calls = [c for c in (parsed_calls or []) if isinstance(c, dict)]
    names = [str(c.get("name") or "") for c in calls]

    _reject_non_object_arguments(raw_answer_text)

    required_by_name: dict[str, tuple[str, ...]] = {}
    for tool_def in tool_definitions or []:
        name = _tool_name(tool_def)
        if name:
            required_by_name[name] = _required_parameters(tool_def)
    _reject_missing_arguments(raw_answer_text, required_by_name)

    allows_parallel = (
        decision.allows_parallel
        if parallel_tool_calls is None
        else allows_parallel_calls(parallel_tool_calls)
    )
    if not allows_parallel and len(calls) > 1:
        raise tool_choice_violation(
            "parallel_tool_calls=false allows at most one tool call, but the model returned "
            f"{len(calls)} calls ({', '.join(n or '?' for n in names)})"
        )

    if decision.requires_call and not calls:
        raise tool_choice_violation(
            f"tool_choice '{decision.mode}' requires at least one tool call, but the model "
            "answered with text"
        )

    permitted = decision.permitted_names
    for name in names:
        if permitted is not None and name not in permitted:
            if decision.mode == MODE_NAMED:
                reason = f"tool_choice named the tool '{decision.name}', but the model called '{name}'"
            else:
                reason = (
                    f"the model called '{name}', which is not an allowed tool for tool_choice "
                    f"'{decision.mode}' (allowed: {sorted(permitted) or 'none'})"
                )
            raise tool_choice_violation(reason)

    return calls


def sanitize_history_for_text_path(messages: Any) -> list[dict[str, Any]]:
    """
    Entfernt Tool-Protokoll-Records aus der Historie für den reinen Textpfad.

    Unter ``tool_choice: "none"`` darf der Prompt keine Tool-Hülle tragen. Die
    Ergebnisse früherer Aufrufe (``role: "tool"`` samt ``tool_call_id``) bleiben
    erhalten; der Aufruf-Record selbst wird auf seinen Textinhalt reduziert.
    """
    cleaned: list[dict[str, Any]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            cleaned.append(message)
            continue
        if message.get("role") != "assistant" or not message.get("tool_calls"):
            cleaned.append(message)
            continue
        remaining = {key: value for key, value in message.items() if key != "tool_calls"}
        content = remaining.get("content")
        if isinstance(content, str) and content.strip():
            cleaned.append(remaining)
        elif content not in (None, ""):
            cleaned.append(remaining)
    return cleaned


__all__ = [
    "TOOL_CHOICE_VIOLATION",
    "UNSUPPORTED_TOOL_CHOICE",
    "MODE_NONE",
    "MODE_AUTO",
    "MODE_REQUIRED",
    "MODE_NAMED",
    "MODE_ALLOWED",
    "MODE_INVALID",
    "ToolChoiceError",
    "CanonicalToolChoice",
    "ToolChoiceDecision",
    "ToolPlan",
    "tool_choice_violation",
    "unsupported_tool_choice",
    "normalize_parallel_tool_calls",
    "allows_parallel_calls",
    "canonical_tool_choice",
    "normalize_tool_choice",
    "plan_tools",
    "validate_result",
    "sanitize_history_for_text_path",
]
