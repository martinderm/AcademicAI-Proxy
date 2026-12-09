"""T4b: ein Tokenlimit pro Familie — übersetzen, dann durchsetzen.

Gemessen am echten Upstream (2026-12-07, siehe
``runs/AcademicAI-Proxy/2026-12-07-t4b/evidence/bestandsaufnahme.md``):

- ``gpt-5*`` gibt für **jedes** Limitfeld 500. Das Limit wird nicht gesendet; der
  Client bekommt 200 und den Header ``x-academicai-limit-ignored``.
- ``claude-opus-4-6`` gibt unter 41 deterministisch 500 → 400 vor dem Upstream.
- ``max_completion_tokens`` wird auf ``maxTokens`` abgebildet, weil der Upstream
  ``maxCompletionTokens`` nirgends akzeptiert.
- ``claude-opus-4-6`` und ``gpt-6.1-sol`` kürzen, melden aber ``stop``. Erkennung
  nur unter der engen Bedingung: Limit gesetzt, Feld gesendet, Ausgabe == Limit.
"""

import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import academicai.responses as responses_module
from academicai.provider import Choice, CompletionResponse, Message, Usage
from academicai.token_limits import (
    LIMIT_IGNORED_HEADER,
    MINIMUM_MAX_TOKENS,
    resolve_limit,
)
from academicai.transformation import build_request_body


# ---------------------------------------------------------------------------
# 1. Feldabbildung je Familie (build_request_body)
# ---------------------------------------------------------------------------


def _body(model, **params):
    return build_request_body(model, [{"role": "user", "content": "hi"}], params)


def test_max_tokens_is_forwarded_as_maxTokens():
    assert _body("gpt-4o", max_tokens=128)["maxTokens"] == 128


def test_max_completion_tokens_is_translated_to_maxTokens():
    """The upstream rejects maxCompletionTokens; the modern name is translated."""
    body = _body("gpt-4o", max_completion_tokens=128)
    assert body["maxTokens"] == 128
    assert "maxCompletionTokens" not in body


def test_the_translation_holds_for_mistral_and_claude():
    assert _body("Mistral-Large-3", max_completion_tokens=64)["maxTokens"] == 64
    assert _body("claude-opus-4-6", max_completion_tokens=64)["maxTokens"] == 64


def test_gpt5_never_receives_a_limit_field():
    for name in ("max_tokens", "max_completion_tokens"):
        body = _body("gpt-5-mini", **{name: 128})
        assert "maxTokens" not in body, name
        assert "maxCompletionTokens" not in body, name


def test_unsupported_model_families_keep_their_previous_stripping():
    """Pre-existing behaviour, unchanged: these models fail on the name itself."""
    for model in ("gemini-3.5-flash", "o3"):
        body = _body(model, max_tokens=100, max_completion_tokens=100)
        assert "maxTokens" not in body, model
        assert "maxCompletionTokens" not in body, model


# ---------------------------------------------------------------------------
# 2. Der Plan selbst (eine Entscheidung, keine Streuung)
# ---------------------------------------------------------------------------


def test_the_plan_marks_gpt5_as_ignored_and_names_the_client_parameter():
    plan = resolve_limit("gpt-5-mini", {"max_tokens": 128}, "max_tokens")
    assert plan.ignored is True
    assert plan.forwarded_value is None
    assert plan.param == "max_tokens"
    assert plan.rejection is None


def test_the_plan_reports_the_responses_parameter_name():
    plan = resolve_limit("gpt-5-mini", {"max_tokens": 128}, "max_output_tokens")
    assert plan.ignored is True
    assert plan.param == "max_output_tokens"


def test_the_plan_forwards_for_an_ordinary_family():
    plan = resolve_limit("gpt-4o", {"max_tokens": 128}, "max_tokens")
    assert plan.ignored is False
    assert plan.forwarded_value == 128
    assert plan.rejection is None


def test_the_plan_rejects_below_the_measured_minimum():
    minimum = MINIMUM_MAX_TOKENS["claude-opus-4-6"]
    plan = resolve_limit("claude-opus-4-6", {"max_tokens": minimum - 1}, "max_tokens")
    assert plan.rejection is not None
    assert plan.rejection["param"] == "max_tokens"
    assert str(minimum) in plan.rejection["message"]


def test_the_plan_accepts_exactly_the_measured_minimum():
    minimum = MINIMUM_MAX_TOKENS["claude-opus-4-6"]
    plan = resolve_limit("claude-opus-4-6", {"max_tokens": minimum}, "max_tokens")
    assert plan.rejection is None
    assert plan.forwarded_value == minimum


def test_the_plan_without_a_client_limit_says_nothing():
    plan = resolve_limit("gpt-4o", {}, None)
    assert plan.param is None
    assert plan.forwarded_value is None
    assert plan.ignored is False
    assert plan.rejection is None


def test_build_request_body_also_refuses_below_the_minimum():
    """The direct path (no route) must not silently drop a too-small limit."""
    import pytest as _pytest

    from academicai.errors import BadRequestError

    minimum = MINIMUM_MAX_TOKENS["claude-opus-4-6"]
    with _pytest.raises(BadRequestError) as info:
        _body("claude-opus-4-6", max_tokens=minimum - 1)
    assert info.value.error_code == "max_tokens_below_minimum"
    assert info.value.param == "max_tokens"


def test_the_larger_of_two_divergent_limit_fields_is_not_used_by_accident():
    """Both fields present with different values: max_tokens wins, deliberately."""
    body = _body("gpt-4o", max_tokens=100, max_completion_tokens=200)
    assert body["maxTokens"] == 100
    assert "maxCompletionTokens" not in body


# ---------------------------------------------------------------------------
# 3. Route: 400 vor jedem Upstream-Aufruf
# ---------------------------------------------------------------------------


def _completion(finish_reason="stop", completion_tokens=1, content="ok"):
    return CompletionResponse(
        id="comp_test",
        object="chat.completion",
        created=1726000000,
        model="claude-opus-4-6",
        choices=[
            Choice(
                index=0,
                message=Message(role="assistant", content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=5, completion_tokens=completion_tokens, total_tokens=5 + completion_tokens
        ),
    )


@pytest.fixture()
def route_client(monkeypatch):
    import server

    mock_academicai = MagicMock()
    monkeypatch.setattr(server, "academicai", mock_academicai)
    monkeypatch.setattr(server, "_build_cost_headers", lambda cache=None: {})
    monkeypatch.setattr(server, "ENABLE_LOCAL_COST_TRACKING", False)
    monkeypatch.setattr(server, "_enforce_chat_rate_limit", lambda *a, **k: None)
    client = TestClient(server.app)
    headers = {"Authorization": f"Bearer {server.API_KEY}"}
    return client, headers, mock_academicai


def test_route_rejects_claude_below_the_minimum_without_calling_upstream(route_client):
    client, headers, mock = route_client
    minimum = MINIMUM_MAX_TOKENS["claude-opus-4-6"]

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": minimum - 1,
        },
    )
    assert r.status_code == 400, r.text[:300]
    body = r.json()
    assert body["error"]["param"] == "max_tokens", body
    assert str(minimum) in body["error"]["message"], body
    mock.completion.assert_not_called()


def test_responses_route_also_rejects_below_the_minimum(route_client):
    """The 400 lives in the shared pipeline; the Responses route must get it too."""
    client, headers, mock = route_client
    minimum = MINIMUM_MAX_TOKENS["claude-opus-4-6"]

    r = client.post(
        "/v1/responses",
        headers=headers,
        json={"model": "claude-opus-4-6", "input": "hi", "max_output_tokens": minimum - 1},
    )
    assert r.status_code == 400, r.text[:300]
    assert r.json()["error"]["param"] == "max_tokens", r.json()
    mock.completion.assert_not_called()


def test_route_accepts_claude_at_the_minimum(route_client):
    client, headers, mock = route_client
    minimum = MINIMUM_MAX_TOKENS["claude-opus-4-6"]
    mock.completion.return_value = _completion(completion_tokens=minimum, content="x")

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": minimum,
        },
    )
    assert r.status_code == 200, r.text[:300]
    mock.completion.assert_called_once()


# ---------------------------------------------------------------------------
# 4. Der Ignorier-Fall ist am Response sichtbar
# ---------------------------------------------------------------------------


def test_route_reports_an_ignored_limit_in_a_header(route_client):
    client, headers, mock = route_client
    mock.completion.return_value = _completion()

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
        },
    )
    assert r.status_code == 200, r.text[:300]
    assert r.headers.get(LIMIT_IGNORED_HEADER) == "max_tokens", dict(r.headers)


def test_route_reports_the_responses_parameter_name_when_ignored(route_client):
    client, headers, mock = route_client
    mock.completion.return_value = _completion()

    r = client.post(
        "/v1/responses",
        headers=headers,
        json={"model": "gpt-5-mini", "input": "hi", "max_output_tokens": 128},
    )
    assert r.status_code == 200, r.text[:300]
    assert r.headers.get(LIMIT_IGNORED_HEADER) == "max_output_tokens", dict(r.headers)


def test_route_logs_the_ignored_limit_structurally(route_client, caplog):
    """Rule 1 names a structured log line; without it the ignore case is half-silent."""
    import logging

    client, headers, mock = route_client
    mock.completion.return_value = _completion()

    with caplog.at_level(logging.WARNING, logger="academicai-proxy"):
        r = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 128,
            },
        )
    assert r.status_code == 200, r.text[:300]
    joined = " ".join(record.getMessage() for record in caplog.records)
    assert "token_limit_ignored" in joined, joined
    assert "gpt-5-mini" in joined, joined
    assert "max_tokens" in joined, joined


def test_route_sets_no_header_when_the_limit_was_forwarded(route_client):
    client, headers, mock = route_client
    mock.completion.return_value = _completion(completion_tokens=3, content="abc")

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
        },
    )
    assert r.status_code == 200, r.text[:300]
    assert LIMIT_IGNORED_HEADER not in {k.lower() for k in r.headers}, dict(r.headers)


def test_streaming_chat_carries_the_ignored_header_too(route_client):
    """A streaming client must see the same signal; the header is not body-only."""
    client, headers, mock = route_client
    mock.completion.return_value = _completion(content="hi")

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
            "stream": True,
        },
    )
    assert r.status_code == 200, r.text[:300]
    assert r.headers.get(LIMIT_IGNORED_HEADER) == "max_tokens", dict(r.headers)


def test_streaming_responses_carries_the_ignored_header_too(route_client):
    client, headers, mock = route_client
    mock.completion.return_value = _completion(content="hi")

    r = client.post(
        "/v1/responses",
        headers=headers,
        json={
            "model": "gpt-5-mini",
            "input": "hi",
            "max_output_tokens": 128,
            "stream": True,
        },
    )
    assert r.status_code == 200, r.text[:300]
    assert r.headers.get(LIMIT_IGNORED_HEADER) == "max_output_tokens", dict(r.headers)


# ---------------------------------------------------------------------------
# 5. Kürzung trotz finish=stop: die enge Bedingung
# ---------------------------------------------------------------------------


def test_route_reports_length_when_the_answer_lands_exactly_on_the_limit(route_client):
    """claude-opus-4-6 truncates and says stop; out == limit is the only evidence."""
    client, headers, mock = route_client
    mock.completion.return_value = _completion(finish_reason="stop", completion_tokens=128)

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
        },
    )
    assert r.status_code == 200, r.text[:300]
    assert r.json()["choices"][0]["finish_reason"] == "length", r.json()


def test_route_keeps_completed_one_token_below_the_limit(route_client):
    """The documented counter-case: limit-1 must stay a normal finish."""
    client, headers, mock = route_client
    mock.completion.return_value = _completion(finish_reason="stop", completion_tokens=127)

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
        },
    )
    assert r.status_code == 200, r.text[:300]
    assert r.json()["choices"][0]["finish_reason"] == "stop", r.json()


def test_route_never_detects_without_a_client_limit(route_client):
    """No client limit, no inference — even if the token count looks like a limit."""
    client, headers, mock = route_client
    mock.completion.return_value = _completion(finish_reason="stop", completion_tokens=128)

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "claude-opus-4-6", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200, r.text[:300]
    assert r.json()["choices"][0]["finish_reason"] == "stop", r.json()


def test_route_never_detects_when_the_limit_was_ignored(route_client):
    """gpt-5* never receives the field, so landing on the value proves nothing."""
    client, headers, mock = route_client
    mock.completion.return_value = _completion(finish_reason="stop", completion_tokens=128)

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
        },
    )
    assert r.status_code == 200, r.text[:300]
    assert r.json()["choices"][0]["finish_reason"] == "stop", r.json()


def test_responses_reports_incomplete_when_it_lands_exactly_on_the_limit(route_client):
    client, headers, mock = route_client
    mock.completion.return_value = _completion(finish_reason="stop", completion_tokens=128)

    r = client.post(
        "/v1/responses",
        headers=headers,
        json={"model": "claude-opus-4-6", "input": "hi", "max_output_tokens": 128},
    )
    assert r.status_code == 200, r.text[:300]
    body = r.json()
    assert body["status"] == "incomplete", body
    assert body["incomplete_details"] == {"reason": "max_output_tokens"}, body


# ---------------------------------------------------------------------------
# 6. Nicht-Regression: das echte `length` bleibt unberührt
# ---------------------------------------------------------------------------


def test_an_upstream_length_is_not_second_guessed(route_client):
    client, headers, mock = route_client
    mock.completion.return_value = _completion(finish_reason="length", completion_tokens=3)

    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
        },
    )
    assert r.status_code == 200, r.text[:300]
    assert r.json()["choices"][0]["finish_reason"] == "length"
