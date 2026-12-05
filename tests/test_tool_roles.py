"""E2E-Test mit realistischer OpenClaw-History inkl. tool-Rollen.

Der Test ist ``e2e``-markiert und sendet seinen Request ausschliesslich in der
Testfunktion gegen die isolierte Testinstanz aus :mod:`tests._local_env`. Beim
Import und bei der Collection laeuft kein Netzwerkaufruf; die Fixture
``e2e_server`` aus :mod:`tests._e2e` startet und stoppt nur ihre eigene Instanz.
"""

import json

import httpx
import pytest

from _e2e import e2e_server  # noqa: F401  (Fixture fuer die Testfunktion)

OPENCLAW_HISTORY = [
    {"role": "system", "content": "Du bist Dagobert, ein hilfreicher Assistent."},
    {"role": "user", "content": "Schau mal was in der Datei steht."},
    {
        "role": "assistant",
        "content": "Ich lese die Datei.",
        "tool_calls": [
            {
                "id": "t1",
                "type": "function",
                "function": {"name": "read", "arguments": "{}"},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "t1", "content": "Dateiinhalt: Hallo Welt"},
    {"role": "assistant", "content": "Die Datei enthält: Hallo Welt."},
    {"role": "user", "content": "Danke. Was bedeutet das für das Projekt?"},
]


def _parse_sse_deltas(raw: str) -> tuple[str, bool]:
    """Sammelt die Assistant-Textdeltas und meldet, ob ``data: [DONE]`` kam."""
    content = ""
    saw_done = False
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            saw_done = True
            continue
        chunk = json.loads(data)
        delta = chunk["choices"][0]["delta"].get("content") or ""
        content += delta
    return content, saw_done


@pytest.mark.e2e
def test_tool_role_history_roundtrip(e2e_server):
    payload = {
        "model": e2e_server["model"],
        "messages": OPENCLAW_HISTORY,
        "stream": True,
    }

    with httpx.Client(timeout=30.0) as client:
        with client.stream(
            "POST",
            f"{e2e_server['base']}/v1/chat/completions",
            json=payload,
            headers=e2e_server["headers"],
        ) as response:
            assert response.status_code == 200, (
                f"proxy rejected the tool-role history with HTTP {response.status_code}"
            )
            raw = "".join(response.iter_text())

    content, saw_done = _parse_sse_deltas(raw)
    assert saw_done, "stream did not terminate with 'data: [DONE]'"
    assert content.strip(), "stream contained no assistant content deltas"
