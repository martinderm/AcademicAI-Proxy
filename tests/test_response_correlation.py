"""
Spec T2 (Zuschnitt A + C) — correlation across the whole dialog.

Why this file exists
--------------------
The ticket originally described the two-call `call_id` and `finish_reason` case.
That already worked and was live-verified, so it would have been no ticket at all.
The two real gaps are here:

A. The Responses SSE carries neither `item_id` nor `sequence_number`.
B. (moved to T4) `finish_reason` never reaches the Responses builder, and `length`
   cannot even arrive while `max_tokens` is dropped for `gpt-5*`.

C. The backend transcript marks a previous call as `[Tool call: name(args)]` with
   no identifier, while the result carries `<tool_result id="...">`. Two calls with
   the same name and different arguments cannot be matched to their results when
   the results come back in reverse order.

Both changes are additive. The existing suites must stay green untouched; if an
old test breaks, that is a finding, not a test to adjust.
"""

from __future__ import annotations

import json
import re

import pytest

from academicai import responses as responses_module
from academicai import transformation


# ---------------------------------------------------------------------------
# A) Responses SSE: item_id and sequence_number
# ---------------------------------------------------------------------------

TOOL_CALLS = [
    {"id": "call_aaa", "name": "get_weather", "arguments": '{"city":"Berlin"}'},
    {"id": "call_bbb", "name": "get_time", "arguments": '{"city":"Berlin"}'},
]


def _parse_sse(chunks: list[str]) -> list[dict]:
    """Every `data:` payload of an SSE chunk list, in order."""
    events = []
    for chunk in chunks:
        for line in chunk.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw:
                    events.append(json.loads(raw))
    return events


def _sse_events(tool_calls):
    return _parse_sse(
        list(
            responses_module.build_responses_sse_events(
                completion_id="resp_test",
                created_ts=1,
                model="gpt-5-mini",
                content="",
                tool_calls_data=tool_calls,
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            )
        )
    )


def test_a_every_sse_event_carries_a_monotonic_sequence_number():
    """
    `sequence_number` is a property of the *stream*, not of an item.

    Spec T2.4: monotonically increasing, starting at 0, across all events. An item
    that restarts at 0 would make a client's reassembly ambiguous, so the assertion
    is on the whole sequence: complete, no gap, no duplicate.
    """
    events = _sse_events(TOOL_CALLS)
    assert events, "the SSE builder produced no events"

    numbers = [event.get("sequence_number") for event in events]
    assert all(number is not None for number in numbers), (
        f"an event carries no sequence_number: {numbers}"
    )
    assert numbers == list(range(len(events))), (
        "sequence_number must be 0,1,2,... over all events (no gap, no duplicate, "
        f"not per item); got {numbers}"
    )


def test_a_item_id_matches_the_non_streaming_path_for_every_item_event():
    """
    The same value as the non-streaming builder: `item_<call_id>`.

    A client correlating a streamed response with a fetched one needs the same
    identifier in both. The expected values are taken from the non-streaming
    builder rather than restated, so the two paths cannot drift apart.
    """
    non_streaming = responses_module.build_responses_output(
        completion_id="resp_test",
        created_ts=1,
        model="gpt-5-mini",
        content="",
        tool_calls_data=TOOL_CALLS,
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    expected_ids = [item["id"] for item in non_streaming["output"]]
    assert expected_ids == ["item_call_aaa", "item_call_bbb"], expected_ids

    events = _sse_events(TOOL_CALLS)
    item_events = [
        event
        for event in events
        if event.get("type", "").startswith("response.output_item.")
        or event.get("type") == "response.function_call_arguments.delta"
        or event.get("type") == "response.function_call_arguments.done"
    ]
    assert item_events, "no per-item events found in the stream"

    seen = set()
    for event in item_events:
        # Deliberately NO fallback to the nested item id: the top-level field is the
        # contract, and a fallback would hide its removal.
        item_id = event.get("item_id")
        assert item_id, (
            f"event {event.get('type')} carries no top-level item_id; it must be one "
            f"of {expected_ids}"
        )
        seen.add(item_id)
    assert seen <= set(expected_ids), (
        f"streamed item ids {sorted(seen)} do not match the non-streaming ids "
        f"{expected_ids}"
    )


def test_a_the_text_path_carries_its_item_id_on_every_event():
    """
    The message path (no tool calls) must carry item_id too -- F1 from round 1.

    Its id is `msg_<completion_id>`, identical in the streaming and non-streaming
    builders, so a client can correlate the two. Only the nested `item.id` was
    present before; the top-level field was missing on all six events.
    """
    events = _sse_events([])

    expected = responses_module.build_responses_output(
        completion_id="resp_test",
        created_ts=1,
        model="gpt-5-mini",
        content="hello",
        tool_calls_data=[],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )["output"][0]["id"]
    assert expected.startswith("msg_"), expected

    item_events = [
        event
        for event in events
        if event.get("type")
        in {
            "response.output_item.added",
            "response.output_item.done",
            "response.content_part.added",
            "response.content_part.done",
            "response.output_text.delta",
            "response.output_text.done",
        }
    ]
    assert item_events, "no per-item events in the text stream"

    missing = [
        event.get("type") for event in item_events if event.get("item_id") != expected
    ]
    assert not missing, (
        f"these text-path events do not carry item_id={expected!r}: {missing}"
    )


def test_a_the_streamed_sequence_is_complete_for_two_calls():
    """Non-vacuity: two calls must produce the full event set, twice the items."""
    events = _sse_events(TOOL_CALLS)
    types = [event.get("type") for event in events]

    assert types.count("response.output_item.added") == 2, types
    assert types.count("response.output_item.done") == 2, types
    assert types[0] == "response.created", types
    assert types[-1] == "response.completed", types


# ---------------------------------------------------------------------------
# C) The transcript must let a result find its call, even in reverse order
# ---------------------------------------------------------------------------

SAME_NAME = "lookup"


def _assistant_with_two_calls() -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_first",
                "type": "function",
                "function": {"name": SAME_NAME, "arguments": '{"q":"alpha"}'},
            },
            {
                "id": "call_second",
                "type": "function",
                "function": {"name": SAME_NAME, "arguments": '{"q":"beta"}'},
            },
        ],
    }


def _results_reversed() -> list[dict]:
    """Results deliberately in the opposite order to the calls."""
    return [
        {"role": "tool", "tool_call_id": "call_second", "name": SAME_NAME, "content": "RESULT-BETA"},
        {"role": "tool", "tool_call_id": "call_first", "name": SAME_NAME, "content": "RESULT-ALPHA"},
    ]


def _transcript() -> str:
    messages = [{"role": "user", "content": "look both up"}]
    messages.append(_assistant_with_two_calls())
    messages.extend(_results_reversed())
    messages.append({"role": "user", "content": "now answer"})
    body = transformation.build_request_body("gpt-5-mini", messages, {})
    # The transcript the backend reads is the concatenated message *content*, not
    # its JSON encoding: the parser sees the raw marker text, unescaped.
    return "\n".join(str(message.get("content") or "") for message in body["messages"])


def _call_marker_ids(transcript: str) -> dict[str, str]:
    """
    argument -> the identifier that call carries in the transcript.

    Accepts both shapes: with an id and without. A marker without an id maps to
    None so the test can tell "unmatched" from "matched wrongly".
    """
    mapping: dict[str, str | None] = {}
    for match in re.finditer(r"\[Tool call\b([^\]]*)\]", transcript):
        body = match.group(1)
        id_match = re.search(r'id="([^"]+)"', body)
        arg_match = re.search(r'"q"\s*:\s*"(alpha|beta)"', body)
        if arg_match is None:
            continue
        mapping[arg_match.group(1)] = id_match.group(1) if id_match else None
    return mapping


def test_c_two_calls_with_the_same_name_are_distinguishable():
    """
    THE test that shows the gap.

    Two calls named `lookup`, different arguments, results returned in reverse
    order. Before the change the transcript marks both calls identically, so no
    result can be matched to its call. After it, each call carries its call_id and
    each result carries the same id.
    """
    transcript = _transcript()
    markers = _call_marker_ids(transcript)

    assert set(markers) == {"alpha", "beta"}, (
        f"both calls must appear in the transcript, got {sorted(markers)}"
    )
    assert markers["alpha"] is not None and markers["beta"] is not None, (
        "a call marker carries no identifier, so a result cannot be matched to it: "
        f"{markers}"
    )
    assert markers["alpha"] != markers["beta"], (
        f"both calls carry the same identifier {markers['alpha']!r}; they are "
        "indistinguishable"
    )


def test_c_the_result_can_be_matched_to_the_right_call():
    """Round trip, not a field comparison: alpha→first, beta→second, reversed input."""
    transcript = _transcript()
    markers = _call_marker_ids(transcript)

    assert markers.get("alpha") == "call_first", (
        f"the alpha call must carry call_first, got {markers.get('alpha')!r}"
    )
    assert markers.get("beta") == "call_second", (
        f"the beta call must carry call_second, got {markers.get('beta')!r}"
    )

    # Parse the result tags out of the transcript: the pairing must be read from
    # the serialised text, not restated as literals.
    results = {
        match.group(1): match.group(2)
        for match in re.finditer(
            r'<tool_result id="([^"]+)"[^>]*>\s*(RESULT-\w+)', transcript
        )
    }
    assert set(results) == {"call_first", "call_second"}, results

    # Each call's argument tells which result belongs to it.
    expected_result = {"alpha": "RESULT-ALPHA", "beta": "RESULT-BETA"}
    for call_id, call_args in (
        ("call_first", "alpha"),
        ("call_second", "beta"),
    ):
        assert markers[call_args] == call_id, (
            f"the {call_args} call carries {markers[call_args]!r}, expected {call_id}"
        )
        assert results[call_id] == expected_result[call_args], (
            f"the result of call {call_id} is {results[call_id]!r}, expected "
            f"{expected_result[call_args]!r}"
        )


def test_c_a_call_without_an_id_still_writes_the_old_marker_form():
    """
    The writer, not a parser, is what has to stay compatible.

    There is no production code that reads `[Tool call: ...]` -- the backend model
    is the only reader. The real property is that a call without a usable id still
    produces exactly the old line, so an id-less transcript is not mangled. This
    goes through the real serialisation entry point, so it can actually fail.
    """
    messages = [
        {"role": "user", "content": "look it up"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q":"alpha"}'},
                }
            ],
        },
    ]
    body = transformation.build_request_body("gpt-5-mini", messages, {})
    transcript = "\n".join(str(m.get("content") or "") for m in body["messages"])

    assert '[Tool call: lookup({"q":"alpha"})]' in transcript, (
        f"a call without an id no longer produces the old marker line: {transcript!r}"
    )
    assert "id=" not in transcript, (
        f"an id-less call invented an identifier: {transcript!r}"
    )


def test_c_an_empty_id_also_falls_back_to_the_old_form():
    """Whitespace-only ids behave like a missing one: the old line, no empty id=."""
    messages = [
        {"role": "user", "content": "look it up"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "   ",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q":"beta"}'},
                }
            ],
        },
    ]
    body = transformation.build_request_body("gpt-5-mini", messages, {})
    transcript = "\n".join(str(m.get("content") or "") for m in body["messages"])

    assert '[Tool call: lookup({"q":"beta"})]' in transcript, transcript
    assert 'id=""' not in transcript, transcript
