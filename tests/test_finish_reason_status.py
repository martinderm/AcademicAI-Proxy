"""
Spec T4a — a truncated result must not be reported as `completed`.

Measured on the live path before this change (gpt-4o, `max_output_tokens=2`):

    /v1/responses            -> status: completed, incomplete_details: None
    /v1/chat/completions     -> finish_reason: length

The chat side knows the answer was cut off; the Responses side claimed a normal
finish. B without a working limit is not reachable for every family, so this file
pins the mapping from `finish_reason` to the Responses status, and the live probe
in the run directory confirms it end to end on gpt-4o.

Additive: a normal finish keeps `status: completed` exactly as before.
"""

from __future__ import annotations

import json

import pytest

from academicai import responses as responses_module


def _output(finish_reason: str) -> dict:
    return responses_module.build_responses_output(
        completion_id="resp_x",
        created_ts=1,
        model="gpt-4o",
        content="truncated…",
        tool_calls_data=[],
        usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        finish_reason=finish_reason,
    )


def _sse(finish_reason: str) -> list[dict]:
    events = []
    for chunk in responses_module.build_responses_sse_events(
        completion_id="resp_x",
        created_ts=1,
        model="gpt-4o",
        content="truncated…",
        tool_calls_data=[],
        usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        finish_reason=finish_reason,
    ):
        for line in chunk.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw:
                    events.append(json.loads(raw))
    return events


def test_a_length_makes_the_non_streaming_status_incomplete():
    """The measured case: length must not surface as completed."""
    out = _output("length")
    assert out["status"] == "incomplete", out["status"]
    assert out["incomplete_details"] == {"reason": "max_output_tokens"}, out[
        "incomplete_details"
    ]


def test_a_content_filter_gets_its_own_reason():
    out = _output("content_filter")
    assert out["status"] == "incomplete", out["status"]
    assert out["incomplete_details"] == {"reason": "content_filter"}, out[
        "incomplete_details"
    ]


@pytest.mark.parametrize("finish", ["stop", "tool_calls", ""])
def test_a_a_normal_finish_stays_completed(finish):
    """Non-vacuity: every other finish keeps the old shape, byte for byte."""
    out = _output(finish)
    assert out["status"] == "completed", out["status"]
    assert out["incomplete_details"] is None, out["incomplete_details"]


def test_a_the_streamed_completed_event_carries_the_incomplete_status():
    """The SSE path must report the same thing as the non-streaming path."""
    events = _sse("length")
    final = [e for e in events if e.get("type") == "response.completed"]
    assert len(final) == 1, [e.get("type") for e in events]
    response = final[0]["response"]
    assert response["status"] == "incomplete", response["status"]
    assert response["incomplete_details"] == {"reason": "max_output_tokens"}, response[
        "incomplete_details"
    ]


def test_a_the_streamed_normal_finish_stays_completed():
    events = _sse("stop")
    final = [e for e in events if e.get("type") == "response.completed"][0]
    assert final["response"]["status"] == "completed", final["response"]["status"]


def test_a_an_item_may_not_claim_completed_inside_an_incomplete_response():
    """An item inside a truncated response must not say `completed` either."""
    out = _output("length")
    item_statuses = [item["status"] for item in out["output"]]
    assert item_statuses, out["output"]
    assert all(status == "incomplete" for status in item_statuses), item_statuses

    events = _sse("length")
    done_items = [
        e["item"] for e in events if e.get("type") == "response.output_item.done"
    ]
    assert done_items, "no completed item events"
    assert all(item["status"] == "incomplete" for item in done_items), [
        item["status"] for item in done_items
    ]


def test_a_the_default_keeps_the_previous_behaviour():
    """Every existing caller omits the new argument; that must not change."""
    out = responses_module.build_responses_output(
        completion_id="resp_x",
        created_ts=1,
        model="gpt-4o",
        content="ok",
        tool_calls_data=[],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    assert out["status"] == "completed"


# ---------------------------------------------------------------------------
# Route wiring (review round 1, F2): removing `finish_reason` in app.py used to
# survive, because nothing drove the real route with a truncated result.
# ---------------------------------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402


def _route_completion(finish_reason: str):
    """A CompletionResponse whose finish_reason is what the route must pass on."""
    from academicai.provider import Choice, CompletionResponse, Message, Usage

    return CompletionResponse(
        id="comp_test",
        object="chat.completion",
        created=1726000000,
        model="gpt-4o",
        choices=[
            Choice(
                index=0,
                message=Message(role="assistant", content="truncated…"),
                finish_reason=finish_reason,
            )
        ],
        usage=Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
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


def test_f2_the_route_reports_incomplete_for_a_truncated_non_streaming_result(
    route_client,
):
    """Drives the real /v1/responses; a dropped kwarg in app.py fails this."""
    client, headers, mock = route_client
    mock.completion.return_value = _route_completion("length")

    r = client.post(
        "/v1/responses", headers=headers, json={"model": "gpt-4o", "input": "hi"}
    )
    assert r.status_code == 200, r.text[:200]
    body = r.json()
    assert body["status"] == "incomplete", body["status"]
    assert body["incomplete_details"] == {"reason": "max_output_tokens"}, body[
        "incomplete_details"
    ]


def test_f2_the_route_reports_incomplete_for_a_truncated_stream(route_client):
    """The streaming route must derive the same status from the same result."""
    import json

    client, headers, mock = route_client
    mock.completion.return_value = _route_completion("length")

    r = client.post(
        "/v1/responses",
        headers=headers,
        json={"model": "gpt-4o", "input": "hi", "stream": True},
    )
    assert r.status_code == 200, r.text[:200]
    events = []
    for line in r.text.splitlines():
        if line.startswith("data:"):
            raw = line[5:].strip()
            if raw:
                events.append(json.loads(raw))
    final = [e for e in events if e.get("type") == "response.completed"]
    assert final, [e.get("type") for e in events]
    assert final[0]["response"]["status"] == "incomplete", final[0]["response"]["status"]
    assert final[0]["response"]["incomplete_details"] == {
        "reason": "max_output_tokens"
    }, final[0]["response"]["incomplete_details"]


def test_f2_the_route_stays_completed_for_a_normal_finish(route_client):
    """Non-vacuity: the control through the same route."""
    client, headers, mock = route_client
    mock.completion.return_value = _route_completion("stop")

    r = client.post(
        "/v1/responses", headers=headers, json={"model": "gpt-4o", "input": "hi"}
    )
    assert r.status_code == 200, r.text[:200]
    assert r.json()["status"] == "completed"


# ---------------------------------------------------------------------------
# Edge cases (review round 1, F4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["LENGTH", " length ", "Length"])
def test_f4_case_and_whitespace_are_normalised(raw):
    """The upstream finishReason passes through unnormalised, so case can drift."""
    out = _output(raw)
    assert out["status"] == "incomplete", raw
    assert out["incomplete_details"] == {"reason": "max_output_tokens"}, raw


@pytest.mark.parametrize("raw", ["content_filtered", "max_tokens", "stop", "tool_calls"])
def test_f4_unknown_values_fail_open_to_completed(raw):
    """An unrecognised reason must not invent a truncation."""
    out = _output(raw)
    assert out["status"] == "completed", raw
    assert out["incomplete_details"] is None, raw


def test_f4_the_default_also_leaves_incomplete_details_empty():
    """The earlier default test checked status only; the new key must be null too."""
    out = responses_module.build_responses_output(
        completion_id="resp_x",
        created_ts=1,
        model="gpt-4o",
        content="ok",
        tool_calls_data=[],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    assert out["status"] == "completed"
    assert out["incomplete_details"] is None, out["incomplete_details"]


def test_f4_content_filter_over_sse():
    events = _sse("content_filter")
    final = [e for e in events if e.get("type") == "response.completed"][0]
    assert final["response"]["status"] == "incomplete"
    assert final["response"]["incomplete_details"] == {"reason": "content_filter"}


def test_f4_a_truncated_function_call_item_is_incomplete():
    """`length` with tool calls: the function_call item must not say completed."""
    calls = [{"id": "call_a", "name": "lookup", "arguments": "{}"}]
    out = responses_module.build_responses_output(
        completion_id="resp_x",
        created_ts=1,
        model="gpt-4o",
        content="",
        tool_calls_data=calls,
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        finish_reason="length",
    )
    assert out["output"][0]["type"] == "function_call"
    assert out["output"][0]["status"] == "incomplete", out["output"][0]["status"]


def test_f4_a_normal_function_call_item_stays_completed():
    calls = [{"id": "call_a", "name": "lookup", "arguments": "{}"}]
    out = responses_module.build_responses_output(
        completion_id="resp_x",
        created_ts=1,
        model="gpt-4o",
        content="",
        tool_calls_data=calls,
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        finish_reason="tool_calls",
    )
    assert out["output"][0]["status"] == "completed", out["output"][0]["status"]
