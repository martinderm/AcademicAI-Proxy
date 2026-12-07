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
