"""Ein Tokenlimit pro Modellfamilie: entscheiden, übersetzen, durchsetzen.

Gemessen am echten Upstream am 2026-12-07 (Rohdaten unter
``runs/AcademicAI-Proxy/2026-12-07-t4b/``). Drei Fakten tragen diesen Entwurf:

1. ``maxCompletionTokens`` wird vom Upstream **nirgends** akzeptiert; ``maxTokens``
   wird von ``gpt-4*``, Mistral und ``claude-*`` geehrt. ``max_completion_tokens``
   wird deshalb übersetzt, nicht abgelehnt.
2. ``gpt-5*`` gibt für **jedes** Limitfeld einen 500er. Das Feld wird nicht
   gesendet; der Client erfährt es über :data:`LIMIT_IGNORED_HEADER`.
3. ``claude-opus-4-6`` gibt unterhalb einer gemessenen Grenze einen 500er. Das
   wird zu einem 400er vor dem Upstream-Aufruf.

Alles andere in dieser Datei ist bewusst Daten, keine Logik: eine geänderte
Upstream-Grenze ist eine Zeile, kein Umbau.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

#: Response-Header, der einem Client sagt, dass sein Limit nicht gesendet wurde.
#: Der Wert ist der Parametername, den der Client benutzt hat.
LIMIT_IGNORED_HEADER = "x-academicai-limit-ignored"

#: Familien, die jedes Limitfeld mit einem 500er beantworten (gemessen).
#: Das Limit wird nicht gesendet und der Header gesetzt — nicht still, nicht 400.
LIMIT_IGNORING_PREFIXES = ("gpt-5",)

#: Familien, deren Upstream das Modell selbst ablehnt. Das Limit ist dort
#: bedeutungslos; das bisherige Entfernen bleibt unverändert.
UNSUPPORTED_MODEL_PREFIXES = ("sonar-", "gemini-", "o3")

#: Gemessene Untergrenze für ``maxTokens`` je exakter Modell-ID. Darunter
#: antwortet der Upstream deterministisch mit 500.
MINIMUM_MAX_TOKENS: Dict[str, int] = {"claude-opus-4-6": 41}

#: Fehlercode, wenn ein Client unter die gemessene Grenze geht.
LIMIT_BELOW_MINIMUM = "max_tokens_below_minimum"

#: Client-Parameter, die ein Limit tragen, in Vorzugsreihenfolge.
LIMIT_PARAMS = ("max_tokens", "max_completion_tokens")


@dataclass(frozen=True)
class LimitPlan:
    """Was mit dem Limit eines Requests geschieht — genau eine Antwort.

    ``param`` und ``value`` sind die Angabe des Clients. ``forwarded_value`` ist
    der Wert, der den Upstream erreicht (``None``: kein Feld). ``ignored`` heißt:
    der Client hat ein Limit gesetzt und es wurde bewusst nicht gesendet.
    """

    param: Optional[str] = None
    value: Optional[int] = None
    forwarded_value: Optional[int] = None
    ignored: bool = False
    rejection: Optional[Dict[str, Any]] = None


def _client_limit(optional_params: Dict[str, Any]) -> tuple[Optional[str], Optional[int]]:
    for name in LIMIT_PARAMS:
        if name in optional_params and optional_params[name] is not None:
            return name, optional_params[name]
    return None, None


def resolve_limit(
    model: Optional[str],
    optional_params: Dict[str, Any],
    client_param: Optional[str] = None,
) -> LimitPlan:
    """Entscheide einmal, was mit dem Limit dieses Requests geschieht.

    ``client_param`` ist der Name, den der Client tatsächlich benutzt hat
    (z. B. ``max_output_tokens`` der Responses-API). Ohne Angabe wird der
    interne Name verwendet.
    """
    name, value = _client_limit(optional_params or {})
    if name is None:
        return LimitPlan()

    reported_param = client_param or name
    family = model or ""

    if family.startswith(LIMIT_IGNORING_PREFIXES):
        return LimitPlan(param=reported_param, value=value, ignored=True)

    if family.startswith(UNSUPPORTED_MODEL_PREFIXES):
        # Das Modell wird upstream ohnehin abgelehnt; das Feld entscheidet nichts.
        return LimitPlan(param=reported_param, value=value)

    minimum = MINIMUM_MAX_TOKENS.get(family)
    if minimum is not None and isinstance(value, int) and value < minimum:
        return LimitPlan(
            param=reported_param,
            value=value,
            rejection={
                "param": "max_tokens",
                "code": LIMIT_BELOW_MINIMUM,
                "message": (
                    f"max_tokens {value} is below the supported minimum of {minimum} "
                    f"for model {family}; the upstream rejects smaller limits. "
                    f"Use max_tokens >= {minimum} or omit the limit."
                ),
            },
        )

    return LimitPlan(param=reported_param, value=value, forwarded_value=value)


def reportable_limit_param(body: Dict[str, Any], route: str) -> Optional[str]:
    """Der Name, den ein Client für sein Limit benutzt hat, je Route.

    Die beiden Routen nennen dasselbe Konzept verschieden; der Header soll den
    Namen tragen, den der Client geschrieben hat, nicht den internen.
    """
    if route == "responses":
        candidates = ("max_output_tokens", "max_tokens")
    else:
        candidates = ("max_tokens", "max_completion_tokens")
    for name in candidates:
        if body.get(name) is not None:
            return name
    return None
