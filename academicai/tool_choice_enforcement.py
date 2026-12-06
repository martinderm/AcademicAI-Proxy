"""
Tool-Choice-Enforcement (Spec T1, striktes Eingangsschema nach Spec T1d)

Setzt die Toolwahl eines Clients *vor* der Serialisierung der Modellantwort durch.
Ein einziger Prüfpfad wird von der Chat-Completions- und der Responses-Route
genutzt (beide laufen durch ``_execute_completion_pipeline``):

  translate_tool_choice(raw)   -> kanonischer Zustand ODER 400 (tabellengesteuert)
  validate_canonical(state)    -> validierter Zustand, liest *keine* Rohschlüssel
  canonical_tool_choice(raw)   -> dünner Wrapper: translate + validate (bestehende Aufrufer)
  normalize_tool_choice(raw)   -> derselbe Zustand als ToolChoiceDecision
  plan_tools(tools, decision)  -> die tatsächlich anzubietenden Tool-Definitionen
  validate_result(...)         -> typisierte Ausnahme bei Verstoss

**Zwei Schichten, beide total.** :func:`translate_tool_choice` ist der einzige
Ort im Modul, der die Rohangabe *interpretiert*, und er ist datengetrieben: die
Übersetzungstabelle :data:`TOOL_CHOICE_FORMS` ist die eigentliche Regel, ein
generischer Matcher wertet sie aus. Auch ``tool_emulation.py`` legt die Angabe
nicht ein zweites Mal aus -- es nimmt den kanonischen Zustand (oder den Adapter
``ToolChoiceDecision``) entgegen. Eine zweite, rein begrenzende Lesestelle gibt es
in :func:`limit_tool_choice_subset`: sie zählt die Einträge einer
``allowed_tools``-Teilmenge und misst ihre Größe, damit der Request-Guard einen
feindlichen Body ablehnen kann, *bevor* die Traversierung startet -- sie
interpretiert die Angabe nicht. Jede Zeile deklariert

  ``top_keys``    die erlaubten Top-Level-Schlüssel der Form,
  ``nested``      Pfad -> erlaubte Schlüssel *jedes* verschachtelten Objekts
                  (``allowed_tools``, ``function``, Tool-Einträge),
  ``value_types`` voller Pfad -> erwarteter Python-Typ,
  ``matches``     Pfad -> die Werte, die diese Zeile auswählen,
  ``mode``        den resultierenden kanonischen ``mode``,
  ``example``     eine gültige Rohangabe, damit die Zeile ausführbar bleibt.

:func:`validate_canonical` liest nur den bereits kanonischen Zustand (``mode``,
``single_name``, ``allowed_names``, ``parallel_ok``, ``requires_call``) und
weist einen in sich widersprüchlichen Zustand mit ``400`` ab.

**Eine Tabelle, nicht eine Kette.** Eine zusätzliche akzeptierte Form ist eine
Datenänderung (eine Zeile), kein neuer Codepfad -- genau die sequentiellen
Zweige hatten über sechs Review-Runden je einen Schlüssel still verworfen.

**Schlüssel-Eigentum rekursiv.** Jede Zeile deklariert die Schlüssel auf *jeder*
Ebene. Ein Schlüssel, den die ausgewählte Zeile dort nicht besitzt, ist ein
``400`` mit **vollem Pfad**: ``allowed_tools.Mode``, ``tools[0].foo``,
``function.bogus``. Auch ein Schlüssel außerhalb des Vokabulars (``functoin``,
``extra``) nennt seinen vollen Pfad. **JSON-Schlüssel sind case-sensitiv**:
``Mode``, ``modes``, ``Tools`` sind Tippfehler, keine Aliase. Nur **Werte** von
``type`` werden normalisiert (``strip`` + ``lower``), weshalb ``{"type": "AUTO"}``
weiterhin ``auto`` ist.

**Uninterpretierbare Werte sind immer 400.** ``{"type": "auto", "function":
"alpha"}`` ist ein ``400`` mit Pfad ``function`` und erwartetem Typ -- niemals ein
stilles „nichts deklariert“ (das wäre ``auto``, obwohl der Client ``alpha``
verlangte). Dasselbe gilt für ``{"allowed_tools": "auto"}``, ``{"name": 5}`` und
für eine ``allowed_tools.tools``-Liste, deren Eintrag kein Objekt ist.

**Doppelnamen.** Ein Tool-Name existiert in zwei Schreibweisen
(``function.name`` und flach ``name``). Beide werden gemeinsam gelesen. Ein
**Widerspruch** ist ein ``400``, das beide Namen und die Schreibweisen nennt --
auf oberster Ebene *und* auf Tool-Eintragsebene (``tools[i]``). Eine
**identische** Doppelung dagegen ist *eine* Angabe und wird akzeptiert: der
Client hat denselben Namen zweimal geschrieben, dabei geht keine Information
verloren.

**``allowed_tools.tools`` ist alles-oder-nichts.** Ein einziger nicht abbildbarer
Eintrag (kein Objekt, ohne Namen, hosted) lehnt die ganze Teilmenge ab, weil ein
stilles Weglassen sie *ausweiten* würde -- der Client erlaubte dann mehr, als er
geschrieben hat. Doppelte Namen werden in Client-Reihenfolge entdoppelt.

**Der ``type`` eines Tool-Eintrags ist aufgezählt.** Fehlt er, ist der Eintrag
eine Funktions-Deklaration (dieselbe Regel wie oben: die Abwesenheit sagt
nichts Falsches). Steht er da, muss er ``"function"`` sein -- ``strip`` + ``lower``
wie überall bei ``type``-**Werten**, also ist ``"FUNCTION"`` zulässig. Jeder andere
Wert ist ein ``400`` mit Pfad ``allowed_tools.tools[i].type`` (bzw.
``tools[i].type``); ein hosted Typ (``web_search``, ``file_search``, …) bekommt
dieselbe eigene Hosted-Meldung wie die oberste Ebene, damit der Client nicht nach
einem Schreibfehler sucht.

Unterstützte Entscheidungen (je eine Tabellenzeile):

  ``none``      reiner Textpfad: kein Katalog, keine Tool-Anweisung, keine JSON-Hülle;
                ohne mitgeschickte Tool-Definition bleibt eine JSON-Antwort zudem
                unverändert (keine Human-Umschreibung)
  ``auto``      Katalog anbieten, Text oder registrierter Aufruf erlaubt
  ``required``  Katalog anbieten, mindestens ein Aufruf verpflichtend
  ``named``     ausschließlich die Signatur des genannten Tools, Aufruf verpflichtend
  ``allowed``   Teilmenge (``allowed_tools``), ``mode: auto|required``; verschachtelt
                (``{"type": "allowed_tools", "allowed_tools": {...}}``) oder flach
                (``{"type": "allowed_tools", "mode": ..., "tools": [...]}``)
  ``invalid``   nicht interpretierbare Client-Angabe (``unsupported_tool_choice``),
                inklusive hosted tools wie ``{"type": "web_search"}``: die Emulation
                bildet nur Funktions-Tools ab und lehnt den Rest fail-closed ab. Ein
                unbekannter ``type`` wird als unbekannt benannt, nicht als hosted tool.

Die einfachen Wahlen sind in beiden Schreibweisen zulässig (``"auto"`` und
``{"type": "auto"}``, analog ``none``/``required``); beide Zeilen erzeugen
denselben kanonischen Zustand. Ein Tool-Name neben einer einfachen Wahl ist
widersprüchlich und wird fail-closed abgelehnt, statt den Namen still fallen zu
lassen. ``parallel_tool_calls`` ist von der Wahl unabhängig und wird deshalb
zuerst geprüft.

Jeder Verstoss wird als :class:`ToolChoiceError` (HTTP 400) mit einem stabilen
``code`` und einer Meldung, die den Grund nennt, geworfen. Das ist die einzige
HTTP-Abbildung *für Toolwahl-Verstöße*; die Größengrenzen der Teilmenge
(:func:`limit_tool_choice_subset`) antworten dagegen ``413``/``422`` wie ``tools``,
weil sie kein Toolwahl-Vertrag sind. Die Exception wird zentral vom
``AcademicAIError``-Handler der App serialisiert
(Body: ``{"error": {"code": ..., "message": ...}}``).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import json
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
#: Harte Schranken der Deklarations-Traversierung. Die Tabelle verschachtelt heute
#: höchstens vier Ebenen; die Grenzen sind bewusst großzügig, damit eine legitime
#: Tabellenerweiterung nicht bricht, aber jede Eingabe endlich bleibt. Eine
#: Überschreitung ist ein ``400`` mit Pfad und Grund -- nie ein ``RecursionError``
#: und nie stilles Abschneiden (Review MAJOR-1).
_MAX_DECLARATION_DEPTH = 16
_MAX_DECLARATION_NODES = 512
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

_CANONICAL_MODES = (MODE_AUTO, MODE_NONE, MODE_REQUIRED, MODE_NAMED, MODE_ALLOWED)

# ---------------------------------------------------------------------------
# Die Übersetzungstabelle (Spec T1d) -- eine Zeile je akzeptierter Form
# ---------------------------------------------------------------------------

# Die Tabelle IST der Vertrag: :func:`translate_tool_choice` entscheidet die Form
# nicht selbst, sondern wählt die Zeile, deren ``matches`` passen, und prüft
# danach genau die Schlüssel, Typen und Pflichtangaben, die die Zeile deklariert.
# Eine zusätzliche akzeptierte Form ist deshalb eine Datenänderung (eine Zeile),
# kein neuer Codepfad -- die sequentiellen Zweige hatten über sechs Review-Runden
# je einen Schlüssel still verworfen.
#
# ``matches`` wird über :func:`_selector_value` ausgewertet: ``raw`` ist die Art
# der Angabe (``null`` | ``string`` | ``object``), ``text`` der normalisierte
# String, jeder andere Pfad der Wert an diesem Pfad (String normalisiert, sonst
# seine Art: ``absent`` | ``null`` | ``object`` | ``list`` | ``string`` |
# ``scalar``). Eine Zeile passt, wenn JEDER Eintrag passt; bei mehreren
# passenden Zeilen gewinnt die spezifischere (mehr Einträge), dann die frühere.
#
# ``nested`` deklariert die erlaubten Schlüssel *jedes* verschachtelten Objekts
# (Pfad -> Schlüsselmenge), ``value_types`` den erwarteten Typ *jedes* Schlüssels
# unter seinem vollen Pfad, ``required`` die Pflichtangaben je Ebene als Gruppen
# (jede Gruppe: mindestens ein Pfad muss deklariert sein) und ``enum`` die
# erlaubten Werte eines Pfades. Damit ist keine Ebene mehr "nur das, was der
# Zweig gerade liest".


@dataclass(frozen=True)
class ToolChoiceForm:
    """Eine Zeile der Übersetzungstabelle: eine akzeptierte Form und ihr Zustand."""

    form_id: str
    top_keys: frozenset[str]
    mode: str
    example: Any
    nested: Mapping[str, frozenset[str]] = field(default_factory=dict)
    value_types: Mapping[str, Any] = field(default_factory=dict)
    required: Mapping[str, tuple[frozenset[str], ...]] = field(default_factory=dict)
    enum: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    matches: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: Tabellenpfad des ``allowed_tools``-Objekts dieser Form ("" = oberste Ebene).
    subset: str = ""
    #: Zusätzlich geduldete Schlüssel je Ebene: die Standardfelder einer
    #: Funktions-Tool-Definition, die der Client unverändert mitschickt. Sie sind
    #: keine Wahl-Angabe (die Emulation liest sie nicht), werden aber typgeprüft,
    #: damit ein Tippfehler nicht als "unbekanntes Feld" durchrutscht.
    extra_keys: Mapping[str, frozenset[str]] = field(default_factory=dict)


_EXAMPLE_FUNCTION_TOOL = {"type": "function", "function": {"name": "alpha"}}

#: Pflichtangaben einer Funktions-Tool-Deklaration: die Signatur braucht einen Namen.
_FUNCTION_SCOPE_REQUIRED: tuple[frozenset[str], ...] = (frozenset({"name"}),)
#: Ein Tool-Eintrag nennt seinen Namen in einer der beiden Schreibweisen.
_ENTRY_NAME_REQUIRED: tuple[frozenset[str], ...] = (
    frozenset({"function.name", "name"}),
)
#: Die Standardfelder einer Funktions-Tool-Definition. Ein Tool-Eintrag darf sie
#: unverändert mitschicken (der Client nennt dort seine echte Signatur), sie sind
#: aber keine Wahl-Angabe: ``type`` wählt den Eintrag, ``description`` und
#: ``parameters`` beschreiben das Tool. Sie stehen als ``extra_keys`` in der Zeile.
_FUNCTION_BODY_KEYS = frozenset({"name", "description", "parameters", "strict"})

TOOL_CHOICE_FORMS: tuple[ToolChoiceForm, ...] = (
    # -- die Angabe fehlt ganz -------------------------------------------------
    ToolChoiceForm(
        form_id="absent",
        top_keys=frozenset(),
        mode=MODE_AUTO,
        example=None,
        matches={"raw": ("null",)},
    ),
    # -- Stringform: dieselben drei einfachen Wahlen, dazu ein Tool-Name --------
    ToolChoiceForm(
        form_id="string-auto",
        top_keys=frozenset(),
        mode=MODE_AUTO,
        example="auto",
        matches={"raw": ("string",), "text": ("auto",)},
    ),
    ToolChoiceForm(
        form_id="string-none",
        top_keys=frozenset(),
        mode=MODE_NONE,
        example="none",
        matches={"raw": ("string",), "text": ("none",)},
    ),
    ToolChoiceForm(
        form_id="string-required",
        top_keys=frozenset(),
        mode=MODE_REQUIRED,
        example="required",
        matches={"raw": ("string",), "text": ("required",)},
    ),
    ToolChoiceForm(
        form_id="string-named",
        top_keys=frozenset(),
        mode=MODE_NAMED,
        example="alpha",
        matches={"raw": ("string",)},
    ),
    # -- Objektform der einfachen Wahlen: {"type": "auto"|"none"|"required"} ----
    ToolChoiceForm(
        form_id="object-auto",
        top_keys=frozenset({"type"}),
        mode=MODE_AUTO,
        example={"type": "auto"},
        value_types={"type": str},
        matches={"raw": ("object",), "type": ("auto",)},
    ),
    ToolChoiceForm(
        form_id="object-none",
        top_keys=frozenset({"type"}),
        mode=MODE_NONE,
        example={"type": "none"},
        value_types={"type": str},
        matches={"raw": ("object",), "type": ("none",)},
    ),
    ToolChoiceForm(
        form_id="object-required",
        top_keys=frozenset({"type"}),
        mode=MODE_REQUIRED,
        example={"type": "required"},
        value_types={"type": str},
        matches={"raw": ("object",), "type": ("required",)},
    ),
    # -- benannte Wahl, verschachtelt: {"type": "function", "function": {...}} --
    ToolChoiceForm(
        form_id="named-object",
        top_keys=frozenset({"type", "function", "name"}),
        mode=MODE_NAMED,
        example=dict(_EXAMPLE_FUNCTION_TOOL),
        nested={"function": frozenset({"name"})},
        value_types={
            "type": str,
            "function": Mapping,
            "name": str,
            "function.name": str,
        },
        required={"function": _FUNCTION_SCOPE_REQUIRED},
        matches={
            "raw": ("object",),
            "type": ("absent", "function"),
            "function": ("object",),
            "allowed_tools": ("absent",),
        },
    ),
    # -- benannte Wahl, flach: {"type": "function", "name": ...} ---------------
    ToolChoiceForm(
        form_id="named-flat",
        top_keys=frozenset({"type", "name"}),
        mode=MODE_NAMED,
        example={"type": "function", "name": "alpha"},
        value_types={"type": str, "name": str},
        required={"": _ENTRY_NAME_REQUIRED},
        matches={
            "raw": ("object",),
            "type": ("absent", "function"),
            "function": ("absent",),
            "allowed_tools": ("absent",),
        },
    ),
    # -- allowed_tools, verschachtelt: {"allowed_tools": {"mode","tools"}} -----
    ToolChoiceForm(
        form_id="allowed-nested",
        top_keys=frozenset({"type", "allowed_tools"}),
        mode=MODE_ALLOWED,
        example={"allowed_tools": {"mode": "auto", "tools": [dict(_EXAMPLE_FUNCTION_TOOL)]}},
        nested={
            "allowed_tools": frozenset({"mode", "tools"}),
            "allowed_tools.tools": frozenset({"type", "function", "name"}),
            "allowed_tools.tools.function": frozenset({"name"}),
        },
        value_types={
            "type": str,
            "allowed_tools": Mapping,
            "allowed_tools.mode": str,
            "allowed_tools.tools": list,
            "allowed_tools.tools.type": str,
            "allowed_tools.tools.function": Mapping,
            "allowed_tools.tools.name": str,
            "allowed_tools.tools.description": str,
            "allowed_tools.tools.parameters": Mapping,
            "allowed_tools.tools.strict": bool,
            "allowed_tools.tools.function.name": str,
            "allowed_tools.tools.function.description": str,
            "allowed_tools.tools.function.parameters": Mapping,
            "allowed_tools.tools.function.strict": bool,
        },
        extra_keys={
            "allowed_tools.tools": frozenset({"description", "parameters", "strict"}),
            "allowed_tools.tools.function": frozenset({"description", "parameters", "strict"}),
        },
        required={
            "allowed_tools": (frozenset({"tools"}),),
            "allowed_tools.tools": _ENTRY_NAME_REQUIRED,
            "allowed_tools.tools.function": _FUNCTION_SCOPE_REQUIRED,
        },
        enum={"allowed_tools.mode": _ALLOWED_MODES, "allowed_tools.tools.type": ("function",)},
        subset="allowed_tools",
        matches={
            "raw": ("object",),
            "type": ("absent", "allowed_tools"),
            "allowed_tools": ("object",),
        },
    ),
    # -- allowed_tools, flach: {"type": "allowed_tools", "mode", "tools"} ------
    ToolChoiceForm(
        form_id="allowed-flat",
        top_keys=frozenset({"type", "mode", "tools"}),
        mode=MODE_ALLOWED,
        example={"type": "allowed_tools", "mode": "auto", "tools": [dict(_EXAMPLE_FUNCTION_TOOL)]},
        nested={
            "tools": frozenset({"type", "function", "name"}),
            "tools.function": frozenset({"name"}),
        },
        value_types={
            "type": str,
            "mode": str,
            "tools": list,
            "tools.type": str,
            "tools.function": Mapping,
            "tools.name": str,
            "tools.description": str,
            "tools.parameters": Mapping,
            "tools.strict": bool,
            "tools.function.name": str,
            "tools.function.description": str,
            "tools.function.parameters": Mapping,
            "tools.function.strict": bool,
        },
        extra_keys={
            "tools": frozenset({"description", "parameters", "strict"}),
            "tools.function": frozenset({"description", "parameters", "strict"}),
        },
        required={
            "": (frozenset({"tools"}),),
            "tools": _ENTRY_NAME_REQUIRED,
            "tools.function": _FUNCTION_SCOPE_REQUIRED,
        },
        enum={"mode": _ALLOWED_MODES, "tools.type": ("function",)},
        subset="",
        matches={
            "raw": ("object",),
            "type": ("allowed_tools",),
            "allowed_tools": ("absent",),
        },
    ),
)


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


# ---------------------------------------------------------------------------
# Generischer Tabellen-Matcher (Spec T1d) -- der interpretierende Rohleser;
# die rein begrenzende zweite Lesestelle ist limit_tool_choice_subset
# ---------------------------------------------------------------------------

#: Das Rohvokabular der Client-Angabe. Eine Zeile darf daraus nichts erfinden --
#: ein Tippfehler in der Tabelle machte das Schema permissiv statt streng.
_RAW_KEY_VOCABULARY = frozenset(
    {"type", "function", "name", "mode", "tools", "allowed_tools", "description", "parameters", "strict"}
)

#: Der Typpfad des Vokabulars für die Meldung "keine Form akzeptiert das zusammen".
_VOCABULARY_TYPES: dict[str, Any] = {
    "type": str,
    "function": Mapping,
    "name": str,
    "allowed_tools": Mapping,
    "mode": str,
    "tools": list,
    "description": str,
    "parameters": Mapping,
    "strict": bool,
}

_TYPE_LABELS: dict[Any, str] = {
    Mapping: "a JSON object (mapping)",
    list: "a JSON array (list)",
    str: "a string",
    bool: "a boolean (true/false)",
}


def _kind_of(value: Any) -> str:
    """Die Art eines Werts, wie sie eine Tabellenzeile in ``matches`` nennt."""
    if value is None:
        return "null"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, list):
        return "list"
    if isinstance(value, str):
        return "string"
    return "scalar"


def _normalized_text(value: Any) -> str:
    """Ein String-Wert normalisiert (``strip`` + ``lower``); sonst leer."""
    return value.strip().lower() if isinstance(value, str) else ""


def _join_scope(scope: str, key: str) -> str:
    """Der Tabellenpfad eines Kindes: ``allowed_tools`` + ``mode`` -> ``allowed_tools.mode``."""
    return f"{scope}.{key}" if scope else key


def _selector_value(shape: Mapping[str, str], path: str) -> str:
    """
    Der Wert eines ``matches``-Pfades als normalisierter Text.

    ``shape`` ist die *einmalig* gelesene Form der Angabe
    (:func:`_declaration_shape`): ``raw`` ist die Art der Angabe, ``text`` ihr
    normalisierter String, jeder andere Pfad ist der Wert an genau diesem Pfad
    (String normalisiert, sonst seine Art). ``absent`` bezeichnet einen fehlenden
    Schlüssel -- bewusst verschieden von ``null``, damit ``{"allowed_tools": null}``
    nicht als "kein allowed_tools" durchrutscht.
    """
    return shape.get(path, "absent")


def _declaration_shape(raw: Any) -> dict[str, str]:
    """
    Die **gemeinsam** gelesene Form der Rohangabe -- der interpretierende Rohzugriff.

    Hier werden alle sechs Rohschlüssel des Vokabulars in einem Zug gelesen und in
    eine flache Pfadkarte übersetzt (``type`` -> Art/Wert, ``allowed_tools``, …),
    die der Tabellen-Matcher auswertet. Kein Zweig liest später einen Schlüssel
    nach, den ein anderer schon hätte sehen müssen -- genau daraus entstand die
    wiederkehrende Fehlerklasse.
    """
    if not isinstance(raw, Mapping):
        return {"raw": _kind_of(raw), "text": _normalized_text(raw)}

    declared = {
        "type": raw.get("type", _MISSING),
        "allowed_tools": raw.get("allowed_tools", _MISSING),
        "function": raw.get("function", _MISSING),
        "name": raw.get("name", _MISSING),
        "mode": raw.get("mode", _MISSING),
        "tools": raw.get("tools", _MISSING),
    }

    shape: dict[str, str] = {"raw": "object", "text": ""}
    for key, value in declared.items():
        if value is _MISSING:
            continue
        shape[key] = _normalized_text(value) if isinstance(value, str) else _kind_of(value)
    return shape


def _row_matches(shape: Mapping[str, str], form: ToolChoiceForm) -> bool:
    """Ob eine Tabellenzeile diese Angabe auswählt (jeder ``matches``-Eintrag passt)."""
    return all(
        _selector_value(shape, path) in accepted for path, accepted in form.matches.items()
    )


def _select_form(raw: Any) -> tuple[ToolChoiceForm, dict[str, str]]:
    """
    Die passende Zeile aus :data:`TOOL_CHOICE_FORMS` -- datengetrieben, nie verzweigt.

    Liest die Rohangabe **einmal** (:func:`_declaration_shape`) und wählt daraus die
    spezifischste passende Zeile (mehr ``matches``-Einträge), bei Gleichstand die
    frühere. Gibt es keine, nennt der ``400`` den Grund: hosted, unbekannt, falscher
    Typ oder ein Schlüssel außerhalb des Vokabulars.
    """
    shape = _declaration_shape(raw)
    candidates = [form for form in TOOL_CHOICE_FORMS if _row_matches(shape, form)]
    if not candidates:
        raise _unmatched_error(raw, shape)
    return max(candidates, key=lambda form: (len(form.matches), -TOOL_CHOICE_FORMS.index(form))), shape


def _unmatched_error(raw: Any, shape: Mapping[str, str]) -> ToolChoiceError:
    """
    Der ``400`` für eine Angabe, die keine Tabellenzeile auswählt.

    Geprüft wird in der Reihenfolge, in der ein Client sich irrt: ein
    ``allowed_tools`` neben einem anderen ``type`` (Widerspruch, beide genannt),
    ein ``type``, das kein String ist, ein leerer/hosted/unbekannter ``type``, ein
    ``allowed_tools``, das kein Objekt ist -- zuletzt ein Schlüssel außerhalb des
    Vokabulars bzw. eine Schlüsselkombination, die keine Form zusammen akzeptiert.
    Jeder Zweig nennt den vollen Pfad.
    """
    if not isinstance(raw, Mapping):
        return unsupported_tool_choice(
            f"tool_choice has unsupported type {type(raw).__name__}; "
            "expected a string, an object or nothing at all"
        )

    has_allowed_tools = shape.get("allowed_tools", "absent") != "absent"
    declared_type = raw.get("type", _MISSING)
    normalized = _normalized_text(declared_type)

    if has_allowed_tools and declared_type is not _MISSING and normalized != "allowed_tools":
        named = normalized if normalized else f"{declared_type!r}"
        return unsupported_tool_choice(
            f"tool_choice type {named} must not carry 'allowed_tools'; a subset and a simple "
            "or named choice are contradictory, so neither is silently chosen. Use type "
            "'allowed_tools' to restrict the choice to a subset"
        )

    if declared_type is not _MISSING and not isinstance(declared_type, str):
        return unsupported_tool_choice(
            f"tool_choice path 'type' must be a string naming the choice form; expected a "
            f"string such as 'auto', got {type(declared_type).__name__}"
        )

    if has_allowed_tools and shape.get("allowed_tools") != "object":
        return unsupported_tool_choice(
            f"tool_choice path 'allowed_tools' must be {_TYPE_LABELS[Mapping]}; expected the "
            "object with 'mode' and 'tools', got "
            f"{type(raw['allowed_tools']).__name__}"
        )

    # Werttypen des Vokabulars **vor** dem Typ-Zweig prüfen: `{"type":"function",
    # "function":"alpha"}` ist kein unbekannter Typ, sondern ein falscher Wert an
    # `function`. Der Client sucht sonst nach einem Fehler, den er nicht gemacht hat
    # (Review MINOR-3).
    for key, expected in _VOCABULARY_TYPES.items():
        if key in raw and not isinstance(raw[key], expected):
            return unsupported_tool_choice(
                f"tool_choice path {key!r} must be {_TYPE_LABELS.get(expected, str(expected))}; "
                f"expected the declared value, got {type(raw[key]).__name__}"
            )

    if declared_type is not _MISSING:
        if not normalized:
            return unsupported_tool_choice(
                "tool_choice path 'type' is empty after stripping; expected one of "
                "'none', 'auto', 'required', 'function' or 'allowed_tools'"
            )
        if normalized in _HOSTED_TOOL_TYPES:
            return unsupported_tool_choice(
                f"tool_choice type {normalized!r} names a hosted tool that this proxy does not "
                "emulate; only function tools are supported"
            )
        return unsupported_tool_choice(
            f"unknown tool_choice type {normalized!r}; expected 'auto', 'none', 'required', "
            "'function', 'allowed_tools' or no type at all"
        )

    if has_allowed_tools:
        return unsupported_tool_choice(
            "tool_choice declares 'allowed_tools' at a form that does not accept a subset; a "
            "subset and a simple or named choice are contradictory, so neither is silently "
            "chosen. Use type 'allowed_tools' to restrict the choice to a subset, or drop the "
            "key entirely"
        )

    foreign = sorted(str(key) for key in raw if key not in _RAW_KEY_VOCABULARY)
    if foreign:
        return unsupported_tool_choice(
            f"tool_choice declares the key {foreign[0]!r}, which is not part of the raw "
            f"vocabulary (declared: {foreign}); permitted keys are exactly "
            f"{sorted(_RAW_KEY_VOCABULARY)} -- JSON keys are case-sensitive, so a different "
            "spelling is a typo, not an alias"
        )

    return unsupported_tool_choice(
        f"the keys {sorted(str(key) for key in raw)} match no accepted tool_choice form; a "
        "named choice needs a name, and every accepted form owns a fixed key set with "
        "case-sensitive JSON keys"
    )


def _keys_at(form: ToolChoiceForm, scope: str) -> frozenset[str]:
    """Die erlaubten Schlüssel des Objekts an ``scope`` (oberste Ebene: ``top_keys``)."""
    declared = form.top_keys if not scope else form.nested.get(scope, frozenset())
    return declared | form.extra_keys.get(scope, frozenset())


def _type_at(form: ToolChoiceForm, scope: str, key: str) -> Any:
    """Der erwartete Werttyp des Schlüssels ``key`` an ``scope``."""
    return form.value_types.get(_join_scope(scope, key), str)


def _permitted_text(keys: frozenset[str]) -> str:
    """Die erlaubten Schlüssel eines Objekts als Text für eine Konfliktmeldung."""
    return ", ".join(repr(key) for key in sorted(keys))


def _stray_key_error(
    *,
    form: ToolChoiceForm,
    key: str,
    full_path: str,
    scope: str,
    node: Mapping[str, Any],
) -> ToolChoiceError:
    """
    Der ``400`` für einen Schlüssel, den die gewählte Zeile an dieser Ebene nicht besitzt.

    Die Meldung nennt den **vollen Pfad** (``allowed_tools.Mode``, ``tools[0].foo``),
    die Form und die erlaubten Schlüssel -- statt den Schlüssel still zu ignorieren.
    Genau dieses Ignorieren erzeugte sechs Review-Runden derselben Fehlerklasse.
    """
    permitted = _keys_at(form, scope)

    if key in ("function", "name") and form.mode == MODE_ALLOWED:
        return unsupported_tool_choice(
            f"tool_choice carries the tool name spelling {full_path!r} beside the "
            "'allowed_tools' subset; a subset and a single name are contradictory, so neither "
            f"is silently chosen. The subset form accepts exactly these keys here: "
            f"{_permitted_text(permitted)}"
        )

    if key in ("function", "name") and form.mode not in (MODE_NAMED, MODE_ALLOWED):
        declared = _normalized_text(node.get("type", ""))
        named = f"type {declared!r}" if declared else f"the form {form.form_id!r}"
        return unsupported_tool_choice(
            f"tool_choice carries a tool name ({full_path!r}) beside {named}; a simple choice "
            "names no tool, so use type 'function' to name exactly one. Permitted keys in this "
            f"form are exactly {_permitted_text(permitted)}"
        )

    if key == "allowed_tools":
        declared = _normalized_text(node.get("type", ""))
        named = f"type {declared!r}" if declared else f"the form {form.form_id!r}"
        if form.mode == MODE_NAMED:
            named = "a named choice ('function'/'name')"
        return unsupported_tool_choice(
            f"tool_choice carries 'allowed_tools' at {full_path!r} beside {named}; a subset "
            "and a simple or named choice are contradictory, so neither is silently chosen. "
            f"This form accepts exactly these keys here: {_permitted_text(permitted)}"
        )

    return unsupported_tool_choice(
        f"tool_choice declares the key {full_path!r}, which the form {form.form_id!r} does not "
        f"own; permitted keys at that level are exactly {_permitted_text(permitted)}. JSON keys "
        "are case-sensitive, so a different spelling is a typo, not an alias"
    )


def _require_type(value: Any, expected: Any, full_path: str, label: str) -> None:
    """Ein Wert muss den von der Zeile deklarierten Typ haben (sonst ``400`` mit Pfad)."""
    candidates = expected if isinstance(expected, tuple) else (expected,)
    if any(isinstance(value, candidate) for candidate in candidates):
        return
    wanted = candidates[0]
    raise unsupported_tool_choice(
        f"tool_choice path {full_path!r} must be {_TYPE_LABELS.get(wanted, str(wanted))}; "
        f"expected {label}, got {type(value).__name__}"
    )


class _TraversalBudget:
    """
    Die harte Schranke über eine Deklarations-Traversierung.

    Zählt besuchte Knoten und die erreichte Tiefe. Beides ist endlich, also kann
    keine Eingabe -- egal wie tief sie verschachtelt ist -- unbegrenzt Arbeit
    auslösen oder den Stack sprengen. Der erste Verstoß nennt Pfad und Grenze.
    """

    __slots__ = ("_nodes", "_depth", "max_nodes", "max_depth")

    def __init__(
        self,
        *,
        max_nodes: int = _MAX_DECLARATION_NODES,
        max_depth: int = _MAX_DECLARATION_DEPTH,
    ) -> None:
        self._nodes = 0
        self._depth = 0
        self.max_nodes = max_nodes
        self.max_depth = max_depth

    def visit(self, display: str) -> None:
        """Einen Knoten betreten; wirft ``400``, wenn eine Grenze erreicht ist."""
        self._nodes += 1
        if self._nodes > self.max_nodes:
            raise unsupported_tool_choice(
                f"tool_choice declaration at {display!r} exceeds the traversal budget of "
                f"{self.max_nodes} nodes; the declaration is too large to be interpreted "
                "exactly, so it is rejected instead of being truncated"
            )
        if self._depth > self.max_depth:
            raise unsupported_tool_choice(
                f"tool_choice declaration at {display!r} nests deeper than the maximum of "
                f"{self.max_depth} levels; the declaration is rejected instead of being "
                "truncated or interpreted partially"
            )

    def descend(self) -> None:
        """Eine Ebene tiefer gehen."""
        self._depth += 1

    def ascend(self) -> None:
        """Eine Ebene zurückgehen."""
        self._depth -= 1


def _declared_paths(node: Mapping[str, Any]) -> set[str]:
    """
    Die Pfade, die *diese* Ebene deklariert -- höchstens eine Ebene tief.

    Die Pflichtgruppen der Tabelle (:data:`TOOL_CHOICE_FORMS`, ``required``) sind
    nie tiefer als ``name``, ``function.name`` oder ``tools``. Deshalb liest diese
    Funktion ausschließlich die direkten Schlüssel und, für die zweite
    Namensschreibweise, genau ein Feld in ``function``.

    Sie betritt **keinen** fremden Teilbaum. Das ist der Kern des Fixes: die
    frühere Fassung lief rekursiv durch das gesamte Objekt — inklusive des nur
    geduldeten ``parameters`` — und baute die Pfadmenge an jedem Scope neu. Die
    Kosten wuchsen quadratisch mit der Tiefe, was einen Sub-MB-Body zu knapp einer
    Minute Arbeit machte (Review MAJOR-1).

    Ein ``function``- oder ``name``-Schlüssel ohne brauchbaren Namen zählt nicht:
    ein leerer Name ist keine Angabe, also erfüllt er auch keine Pflichtangabe.
    """
    found: set[str] = set()
    for key, value in node.items():
        name = str(key)
        if name in ("function", "name") and not _declares_name(node, name):
            continue
        found.add(name)
        if name == "function" and isinstance(value, Mapping) and _declares_name(value, "name"):
            found.add("function.name")
    return found


def _require_groups(
    form: ToolChoiceForm,
    node: Mapping[str, Any],
    *,
    scope: str,
    display: str,
) -> None:
    """Die Pflichtangaben dieser Ebene: jede Gruppe verlangt mindestens einen Pfad."""
    declared = _declared_paths(node)
    for group in form.required.get(scope, ()):
        if declared & set(group):
            continue
        where = display or "tool_choice"
        spellings = " or ".join(f"{_join_scope(where, path)!r}" for path in sorted(group))
        raise unsupported_tool_choice(
            f"{where} declares none of the mandatory tool name spellings; expected {spellings}. "
            "A choice form without its mandatory declaration is not interpretable, so it is "
            "rejected instead of defaulting to something else"
        )


def _require_enum(
    form: ToolChoiceForm,
    node: Mapping[str, Any],
    *,
    scope: str,
    display: str,
) -> None:
    """Ein aufgezählter Wert (``mode``, Eintragstyp) muss einer der erlaubten sein."""
    for key, value in node.items():
        accepted = form.enum.get(_join_scope(scope, str(key)))
        if not accepted:
            continue
        if _normalized_text(value) in accepted:
            continue
        path = _join_scope(display, str(key))
        # Ein hosted Tool-Eintrag ist kein Tippfehler: er nennt eine Tool-Art, die
        # diese Emulation nicht abbildet. Das ist ein eigener Grund, damit der
        # Client nicht nach einem Schreibfehler sucht, den er nicht gemacht hat.
        if str(key) == "type" and _normalized_text(value) in _HOSTED_TOOL_TYPES:
            raise unsupported_tool_choice(
                f"tool_choice path {path!r} names the hosted tool type "
                f"{_normalized_text(value)!r}, which this proxy does not emulate; only function "
                "tools are supported, so the subset is rejected instead of being widened"
            )
        raise unsupported_tool_choice(
            f"tool_choice path {path!r} is {value!r}; expected one of "
            f"{list(accepted)}"
        )


def _walk_declaration(
    form: ToolChoiceForm,
    node: Mapping[str, Any],
    *,
    scope: str,
    display: str,
    budget: "_TraversalBudget",
) -> None:
    """
    Prüft **rekursiv** Schlüssel, Typen, Pflichtangaben und Aufzählungen einer Ebene.

    ``scope`` ist der Tabellenpfad (ohne Indizes), ``display`` der Pfad, den eine
    Meldung nennt (mit ``[i]`` für Listeneinträge). Jedes verschachtelte Objekt,
    für das die Zeile einen Schlüsselsatz deklariert, wird besucht -- deshalb
    gibt es keine Ebene, die nur prüft, was ihr Zweig gerade braucht.

    Reihenfolge je Ebene: **zuerst** die Widersprüche, die der Client selbst benannt
    hat (Tool-Name neben einer Teilmenge oder einer einfachen Wahl, ``allowed_tools``
    neben einem anderen Typ), **dann** Eigentum und Werttyp, **dann** die Rekursion,
    zuletzt die Pflichtangaben. Diese Reihenfolge ist Vertrag: eine Angabe, die zwei
    Formen zugleich verlangt, nennt genau diesen Konflikt -- nicht einen übrig
    gebliebenen Schlüssel, den erst die Eigentumsprüfung gefunden hätte.

    Die Rekursion selbst ist **strukturell begrenzt**: sie folgt nur den Pfaden,
    für die die Zeile in ``nested`` einen Schlüsselsatz deklariert (höchstens vier
    Ebenen tief), und sie betritt ``parameters`` nie. Das ``budget`` ist die
    zusätzliche harte Schranke für den Fall, dass die Tabelle selbst einmal tiefer
    oder breiter wird: es begrenzt Knoten und Tiefe, damit kein Eingang je einen
    ``RecursionError`` oder unbegrenzte Arbeit auslösen kann.
    """
    budget.visit(display or "tool_choice")
    owned = _keys_at(form, scope)
    # ``allowed_tools`` ist Stufe 1 der dokumentierten Präzedenz: es schlägt jeden
    # Namenskonflikt, also nennt es zuerst seinen Pfad.
    conflicting = [
        str(key)
        for key in node
        if key not in owned
        and ((key in ("function", "name") and _declares_name(node, str(key))) or key == "allowed_tools")
    ]
    if conflicting:
        priority = sorted(conflicting, key=lambda key: (key != "allowed_tools", conflicting.index(key)))
        raise _stray_key_error(
            form=form,
            key=priority[0],
            full_path=_join_scope(display, priority[0]),
            scope=scope,
            node=node,
        )

    for key, value in node.items():
        full_path = _join_scope(display, str(key))
        if key in ("function", "name") and not _declares_name(node, str(key)):
            # Ein leerer Name deklariert nichts: in einer Form ohne Namenspflicht
            # ist er damit weder fremd noch ein Widerspruch. Die Duldung ist aber
            # **eng**: sie gilt nur für die degenerierte Form ``{"name": ""}``.
            # Jeder weitere Schlüssel darin wäre eine Angabe, die diese Form nicht
            # interpretiert -- und stilles Ignorieren ist genau der Defekt, den T1d
            # beseitigt (Review MINOR-4).
            if form.mode == MODE_NAMED and key == "function":
                raise unsupported_tool_choice(
                    f"tool_choice path {full_path!r} declares no tool name (the value is an "
                    f"empty name); expected 'function.name' or 'name' with a name such as "
                    "'alpha'. An empty declaration is not a named choice"
                )
            if key == "function" and isinstance(value, Mapping):
                extra = sorted(str(sub) for sub in value if sub != "name")
                if extra:
                    raise unsupported_tool_choice(
                        f"tool_choice path {_join_scope(full_path, extra[0])!r} declares the key "
                        f"{extra[0]!r} inside a 'function' object that names no tool; the form "
                        f"'{form.form_id}' interprets no 'function' body at all. An empty name "
                        "declares nothing, so any further key there is rejected instead of being "
                        "ignored"
                    )
            continue
        if key not in owned:
            raise _stray_key_error(
                form=form, key=str(key), full_path=full_path, scope=scope, node=node
            )
        _require_type(
            value,
            _type_at(form, scope, str(key)),
            full_path,
            "'function'" if str(key) == "function" else "the key's declared value",
        )

    for key, value in node.items():
        full_path = _join_scope(display, str(key))
        child_scope = _join_scope(scope, str(key))
        if child_scope not in form.nested:
            continue
        if isinstance(value, list):
            if not value:
                raise unsupported_tool_choice(
                    f"tool_choice path {full_path!r} is an empty list; expected at least one "
                    "tool declaration, because an empty subset would be unsatisfiable"
                )
            for index, entry in enumerate(value):
                entry_path = f"{full_path}[{index}]"
                if not isinstance(entry, Mapping):
                    raise unsupported_tool_choice(
                        f"tool_choice path {entry_path!r} must be "
                        f"{_TYPE_LABELS[Mapping]}; expected one tool declaration, got "
                        f"{type(entry).__name__}"
                    )
                budget.descend()
                try:
                    _walk_declaration(
                        form, entry, scope=child_scope, display=entry_path, budget=budget
                    )
                finally:
                    budget.ascend()
        elif isinstance(value, Mapping):
            budget.descend()
            try:
                _walk_declaration(form, value, scope=child_scope, display=full_path, budget=budget)
            finally:
                budget.ascend()

    _require_groups(form, node, scope=scope, display=display)
    _require_enum(form, node, scope=scope, display=display)


def _declared_name(raw: Mapping[str, Any], spelling: str, *, display: str) -> str:
    """
    Ein deklarierter Tool-Name einer Schreibweise, ``""`` wenn nicht gesetzt.

    Ein **nicht-string** Wert (auch ``None``) ist nicht interpretierbar und wird mit
    seinem Pfad abgewiesen. Ein String, der nach ``strip`` leer ist, *deklariert
    nichts*: in einer Form, die keinen Namen erwartet, ist er damit kein fremder
    Schlüssel; in der benannten Wahl prüft :func:`_one_tool_name` die Pflichtangabe.
    """
    if spelling not in raw:
        return ""
    value = raw[spelling]
    if isinstance(value, str):
        return value.strip()
    raise unsupported_tool_choice(
        f"tool_choice path {_join_scope(display, spelling)!r} must be a tool name; expected a "
        f"string such as 'alpha', got {type(value).__name__}. A non-string name declares no "
        "tool, which is rejected instead of being read as 'no name'"
    )


def _declares_name(raw: Mapping[str, Any], key: str) -> bool:
    """
    Ob der Schlüssel ``key`` (:``function``/``name``) an dieser Ebene etwas deklariert.

    Ein ``function``-Objekt ohne ``name``-Schlüssel ist keine Namensdeklaration,
    sondern eine uninterpretierbare Angabe -- es wird deshalb immer abgewiesen. Ein
    ``name``-Schlüssel mit leerem String deklariert dagegen nichts (der Client hat
    keinen Namen geschrieben), und eine Form, die keinen Namen erwartet, toleriert
    ihn, ohne ihn zu lesen.
    """
    if key not in raw:
        return False
    value = raw[key]
    if key == "name":
        return bool(value.strip()) if isinstance(value, str) else True
    if not isinstance(value, Mapping):
        return True
    if "name" not in value:
        return True
    nested = value["name"]
    return bool(nested.strip()) if isinstance(nested, str) else True


def _one_tool_name(form: ToolChoiceForm, raw: Mapping[str, Any], *, display: str) -> str:
    """
    Der eine Name einer Deklaration aus ihren beiden Schreibweisen.

    ``function.name`` und das flache ``name`` sind *eine* Angabe in zwei
    Schreibweisen. Ein **Widerspruch** ist ein ``400``, das den Pfad und beide
    Namen nennt -- auf oberster Ebene wie auf Tool-Eintragsebene. Eine
    **identische** Doppelung ist dagegen eine Angabe und wird akzeptiert
    (dokumentiert im Modul-Docstring und in ``docs/system-map/objects.md``).
    """
    nested_source = raw.get("function")
    nested = (
        _declared_name(nested_source, "name", display=_join_scope(display, "function"))
        if isinstance(nested_source, Mapping)
        else ""
    )
    flat = _declared_name(raw, "name", display=display)

    if nested and flat and nested != flat:
        raise unsupported_tool_choice(
            f"tool_choice declares two different tool names at "
            f"{_join_scope(display, 'function.name') if nested else _join_scope(display, 'name')!r}: "
            f"'function.name' is {nested!r} but the flat 'name' is {flat!r}; a named choice has "
            "exactly one name, so both spellings must agree. A conflict is rejected instead of "
            "letting either spelling win"
        )
    return nested or flat


def _subset_node(raw: Mapping[str, Any], scope: str) -> Mapping[str, Any]:
    """Das ``allowed_tools``-Objekt der gewählten Form (``scope`` ist Tabellenpfad)."""
    if not scope:
        return raw
    nested = raw.get(scope)
    return nested if isinstance(nested, Mapping) else {}


def _translated_state(
    form: ToolChoiceForm,
    raw: Any,
    *,
    parallel_ok: bool,
) -> CanonicalToolChoice:
    """
    Der kanonische Zustand, den die gewählte Tabellenzeile erzeugt.

    Läuft **nach** :func:`_walk_declaration`: alle Schlüssel, Typen und Pflicht-
    angaben sind zu diesem Zeitpunkt bereits geprüft, hier wird nur noch der
    Zustand gebildet (``requires_call`` folgt aus der Zeile bzw. dem Teilmode).
    """
    if isinstance(raw, str):
        if form.mode == MODE_NAMED:
            return CanonicalToolChoice(
                mode=MODE_NAMED,
                single_name=raw.strip(),
                parallel_ok=parallel_ok,
                requires_call=True,
            )
        return CanonicalToolChoice(
            mode=form.mode,
            parallel_ok=parallel_ok,
            requires_call=form.mode == MODE_REQUIRED,
        )

    if form.mode == MODE_NAMED:
        return CanonicalToolChoice(
            mode=MODE_NAMED,
            single_name=_one_tool_name(form, raw, display=""),
            parallel_ok=parallel_ok,
            requires_call=True,
        )

    if form.mode == MODE_ALLOWED:
        subset = _subset_node(raw, form.subset)
        sub_mode = _normalized_text(subset.get("mode", MODE_AUTO))
        prefix = f"{form.subset}.tools" if form.subset else "tools"
        names: list[str] = []
        for index, entry in enumerate(subset.get("tools") or []):
            if not isinstance(entry, Mapping):
                continue
            declared = _one_tool_name(form, entry, display=f"{prefix}[{index}]")
            if declared not in names:
                names.append(declared)
        return CanonicalToolChoice(
            mode=MODE_ALLOWED,
            allowed_names=tuple(names),
            parallel_ok=parallel_ok,
            requires_call=sub_mode == MODE_REQUIRED,
        )

    return CanonicalToolChoice(
        mode=form.mode, parallel_ok=parallel_ok, requires_call=form.mode == MODE_REQUIRED
    )


def translate_tool_choice(
    raw: Any,
    *,
    parallel_tool_calls: Optional[bool] = None,
) -> CanonicalToolChoice:
    """
    Schicht 1: die Rohangabe -> kanonischer Zustand ODER ``400`` (tabellengesteuert).

    Dies ist der **einzige** Ort im Modul, der die Rohschlüssel der Client-Angabe
    *interpretiert* -- und er entscheidet nichts selbst: :func:`_select_form` wählt die
    passende Zeile aus :data:`TOOL_CHOICE_FORMS`, :func:`_walk_declaration` prüft
    deren Schlüssel, Typen, Pflichtangaben und Aufzählungen rekursiv, und
    :func:`_translated_state` bildet daraus den Zustand. Eine weitere akzeptierte
    Form ist deshalb eine Zeile, kein neuer Zweig.

    ``parallel_tool_calls`` ist von der Wahl unabhängig und wird zuerst geprüft
    (ein nicht-boolescher Wert ist ein ``400``, kein "unbegrenzt").

    Raises:
        ToolChoiceError: 400 ``unsupported_tool_choice``, dessen Meldung den
        vollen Pfad und den erwarteten Typ nennt.
    """
    parallel_ok = allows_parallel_calls(parallel_tool_calls)

    if isinstance(raw, str) and not raw.strip():
        raise unsupported_tool_choice(
            "tool_choice is an empty string after stripping; expected 'none', 'auto', "
            "'required' or a tool name"
        )

    form, _shape = _select_form(raw)
    if isinstance(raw, Mapping):
        _walk_declaration(form, raw, scope="", display="", budget=_TraversalBudget())
    return _translated_state(form, raw, parallel_ok=parallel_ok)


def validate_canonical(state: Any) -> CanonicalToolChoice:
    """
    Schicht 2: kanonischer Zustand -> validierter Zustand (liest **keine** Rohdaten).

    Geprüft wird ausschließlich die kanonische Struktur: ein bekannter ``mode``,
    boolesche ``requires_call``/``parallel_ok``, ein Name genau bei ``named``,
    eine nicht-leere Teilmenge genau bei ``allowed`` und die Aufrufpflicht, die
    der Modus verlangt. Eine hereingereichte **Rohangabe** fällt bereits daran
    auf, dass sie diese Felder nicht besitzt.

    Raises:
        ToolChoiceError: 400 ``unsupported_tool_choice`` bei widersprüchlichem Zustand.
    """
    mode = getattr(state, "mode", _MISSING)
    single_name = getattr(state, "single_name", _MISSING)
    allowed_names = getattr(state, "allowed_names", _MISSING)
    parallel_ok = getattr(state, "parallel_ok", _MISSING)
    requires_call = getattr(state, "requires_call", _MISSING)

    if not isinstance(mode, str) or mode not in _CANONICAL_MODES:
        raise unsupported_tool_choice(
            f"canonical tool_choice state has mode {mode!r}; expected one of "
            f"{list(_CANONICAL_MODES)}. A state without a canonical mode is not a tool choice"
        )
    if not isinstance(parallel_ok, bool):
        raise unsupported_tool_choice(
            f"canonical tool_choice state has parallel_ok {parallel_ok!r}; expected a boolean"
        )
    if not isinstance(requires_call, bool):
        raise unsupported_tool_choice(
            f"canonical tool_choice state has requires_call {requires_call!r}; expected a boolean"
        )

    names = tuple(allowed_names) if isinstance(allowed_names, (tuple, list)) else None
    if names is None or any(not isinstance(name, str) or not name.strip() for name in names):
        raise unsupported_tool_choice(
            f"canonical tool_choice state has allowed_names {allowed_names!r}; expected a "
            "sequence of non-empty tool names"
        )

    if mode == MODE_NAMED:
        if not isinstance(single_name, str) or not single_name.strip():
            raise unsupported_tool_choice(
                f"canonical tool_choice state has mode 'named' but single_name {single_name!r}; "
                "a named choice names exactly one tool"
            )
        if names:
            raise unsupported_tool_choice(
                f"canonical tool_choice state has mode 'named' and allowed_names {list(names)}; "
                "a named choice and a subset are contradictory"
            )
    elif mode == MODE_ALLOWED:
        if not names:
            raise unsupported_tool_choice(
                "canonical tool_choice state has mode 'allowed' but no allowed_names; expected "
                "at least one permitted tool name"
            )
        if single_name is not None:
            raise unsupported_tool_choice(
                f"canonical tool_choice state has mode 'allowed' and single_name "
                f"{single_name!r}; a subset and a single name are contradictory"
            )
    elif single_name is not None or names:
        raise unsupported_tool_choice(
            f"canonical tool_choice state has mode {mode!r} but also a name "
            f"({single_name!r}) or allowed_names {list(names)}; that mode names no tool"
        )

    expected_requires_call = mode in (MODE_REQUIRED, MODE_NAMED)
    if mode != MODE_ALLOWED and requires_call is not expected_requires_call:
        raise unsupported_tool_choice(
            f"canonical tool_choice state has mode {mode!r} with requires_call="
            f"{requires_call!r}; expected {expected_requires_call!r}"
        )

    return CanonicalToolChoice(
        mode=mode,
        single_name=single_name,
        allowed_names=names,
        parallel_ok=parallel_ok,
        requires_call=requires_call,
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
    Der öffentliche EINE Normalisierer: dünner Wrapper über beide Schichten.

    ``translate_tool_choice`` wertet die Tabelle aus (der interpretierende
    Rohleser), ``validate_canonical`` prüft den resultierenden Zustand. Bestehende
    Aufrufer und Suiten bleiben damit unverändert; die Rohschlüssel *interpretiert*
    ausschließlich die tabellengesteuerte Übersetzung, die sie in **einem** Zug
    (:func:`_declaration_shape`) aufnimmt. Die rein begrenzende zweite Lesestelle
    (:func:`limit_tool_choice_subset`) läuft nur im Request-Guard, vor jeder
    Interpretation, und bildet keinen Zustand.

    Raises:
        ToolChoiceError: 400 ``unsupported_tool_choice`` aus beiden Schichten.
    """
    return validate_canonical(
        translate_tool_choice(raw, parallel_tool_calls=parallel_tool_calls)
    )


@dataclass(frozen=True)
class EntryBoundViolation:
    """Eine überschrittene Grenze der ``tool_choice``-Teilmenge, mit HTTP-Status.

    Diese Prüfung ist **kein** Toolwahl-Vertrag: es geht um Größen und Form, nicht
    um Bedeutung. Deshalb trägt sie ihren HTTP-Status selbst, statt einen
    ``unsupported_tool_choice`` zu erfinden -- eine zu große Teilmenge ist
    dasselbe wie zu viele ``tools`` (``413``), und ein Eintrag, der kein Objekt
    ist, ist derselbe Schemafehler (``422``).
    """

    status: int
    message: str


def limit_tool_choice_subset(
    body: Any,
    *,
    max_entries: int,
    max_schema_chars: int,
) -> Optional[EntryBoundViolation]:
    """
    Begrenzt die Einträge einer ``tool_choice``-Teilmenge, *bevor* sie ausgewertet wird.

    ``validate_chat_request_body`` begrenzt nur ``tools``; die Einträge unter
    ``tool_choice.allowed_tools.tools`` (bzw. flach ``tool_choice.tools``) waren
    dadurch unbegrenzt. Ein Body unter dem 2-MB-Limit mit vielen, tief
    verschachtelten Einträgen kostete die Auswertung knapp eine Minute (Review
    MAJOR-1). Diese Funktion schließt die Lücke an derselben Grenze wie ``tools``.

    Sie lebt hier, weil die Struktur der Angabe hierher gehört: der Request-Guard
    liest die Rohschlüssel nicht selbst, er wendet nur die HTTP-Grenzen an.

    Returns:
        ``None``, wenn die Teilmenge zulässig ist, sonst die benannte Verletzung.
        Es wird **nicht** geworfen: diese Prüfung ist kein Toolwahl-Vertrag, und
        der Aufrufer entscheidet über die HTTP-Abbildung.
    """
    if not isinstance(body, Mapping):
        return None
    choice = body.get("tool_choice")
    if not isinstance(choice, Mapping):
        return None

    entries: Optional[list[Any]] = None
    path = ""
    allowed = choice.get("allowed_tools")
    if isinstance(allowed, Mapping) and isinstance(allowed.get("tools"), list):
        entries = allowed["tools"]
        path = "tool_choice.allowed_tools.tools"
    elif isinstance(choice.get("tools"), list):
        entries = choice["tools"]
        path = "tool_choice.tools"
    if entries is None:
        return None

    if len(entries) > max_entries:
        return EntryBoundViolation(
            status=413,
            message=(
                f"{path} declares {len(entries)} entries, which exceeds the limit of "
                f"{max_entries}; the subset is rejected instead of being truncated"
            ),
        )

    for index, entry in enumerate(entries):
        entry_path = f"{path}[{index}]"
        if not isinstance(entry, Mapping):
            return EntryBoundViolation(
                status=422,
                message=(
                    f"{entry_path} must be {_TYPE_LABELS[Mapping]}; expected one tool "
                    f"declaration, got {type(entry).__name__}"
                ),
            )
        size = len(json.dumps(entry, ensure_ascii=False, default=str))
        if size > max_schema_chars:
            return EntryBoundViolation(
                status=413,
                message=(
                    f"{entry_path} is {size} characters, which exceeds the limit of "
                    f"{max_schema_chars}; the subset is rejected instead of being truncated"
                ),
            )
    return None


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
    "ToolChoiceForm",
    "TOOL_CHOICE_FORMS",
    "tool_choice_violation",
    "unsupported_tool_choice",
    "normalize_parallel_tool_calls",
    "allows_parallel_calls",
    "translate_tool_choice",
    "validate_canonical",
    "canonical_tool_choice",
    "normalize_tool_choice",
    "plan_tools",
    "validate_result",
    "sanitize_history_for_text_path",
]
