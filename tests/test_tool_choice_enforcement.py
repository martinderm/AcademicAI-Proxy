"""
Spec T1 — Toolwahl wird vor der Serialisierung durchgesetzt.

Encodes the contract that ``tool_choice`` / ``allowed_tools`` /
``parallel_tool_calls`` are enforced before a model answer is serialized, on both
public routes (``POST /v1/chat/completions`` and ``POST /v1/responses``) and for
JSON as well as SSE responses.

Every test captures the *actual* upstream completion call (monkeypatched
``server.academicai.completion``) and asserts on the ``messages`` keyword the
pipeline really handed to the backend, so a silently injected full tool
catalogue or a coerced tool call is visible. No network, no real model.
"""

import json

import pytest
from fastapi.testclient import TestClient

import server
from academicai.provider import Choice, CompletionResponse, Message, Usage
from academicai.tool_choice_enforcement import _HOSTED_TOOL_TYPES, normalize_tool_choice

# ---------------------------------------------------------------------------
# Tool definitions used as the request catalogue
# ---------------------------------------------------------------------------

TOOL_ALPHA = {
    "type": "function",
    "function": {
        "name": "alpha_lookup",
        "description": "Look up an alpha record",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}

TOOL_BETA = {
    "type": "function",
    "function": {
        "name": "beta_store",
        "description": "Store a beta record",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    },
}

TOOL_GAMMA = {
    "type": "function",
    "function": {
        "name": "gamma_ping",
        "description": "Ping without parameters",
        "parameters": {"type": "object", "properties": {}},
    },
}

ALPHA = "alpha_lookup"
BETA = "beta_store"
GAMMA = "gamma_ping"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch):
    """Offline TestClient: no cost cache, no cost tracking, no rate limiting."""
    monkeypatch.setattr(server, "_get_cost_cache_with_lazy_refresh", lambda *a, **k: {})
    monkeypatch.setattr(server, "_build_cost_headers", lambda cache=None: {})
    monkeypatch.setattr(server, "ENABLE_LOCAL_COST_TRACKING", False)
    monkeypatch.setattr(server, "_enforce_chat_rate_limit", lambda *a, **k: None)
    return TestClient(server.app)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {server.API_KEY}"}


def _completion_response(content: str, model: str = "gpt-4o") -> CompletionResponse:
    return CompletionResponse(
        id="comp_t1_0001",
        object="chat.completion",
        created=1726000000,
        model=model,
        choices=[
            Choice(
                index=0,
                message=Message(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=Usage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )


class UpstreamCapture:
    """Records every keyword the pipeline passes to the upstream completion."""

    def __init__(self, answer: str):
        self.answer = answer
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return _completion_response(self.answer, model=str(kwargs.get("model") or "gpt-4o"))

    @property
    def last(self) -> dict:
        assert self.calls, "upstream completion was never called"
        return self.calls[-1]

    @property
    def messages(self) -> list:
        return list(self.last.get("messages") or [])

    @property
    def serialized_messages(self) -> str:
        return json.dumps(self.messages, ensure_ascii=False)


@pytest.fixture
def upstream(monkeypatch):
    """Install a capturing upstream completion answering with a fixed model output."""

    def _install(answer: str) -> UpstreamCapture:
        capture = UpstreamCapture(answer)
        monkeypatch.setattr(server.academicai, "completion", capture)
        return capture

    return _install


def _tool_call_answer(name: str, arguments: dict) -> str:
    return json.dumps({"action": "tool_call", "name": name, "arguments": arguments})


def _two_call_answer(first: dict, second: dict) -> str:
    return json.dumps({"action": "tool_calls", "calls": [first, second]})


def _text_answer(text: str) -> str:
    return json.dumps({"action": "respond", "content": text})


def _chat_body(
    tools: list | None = None,
    tool_choice=None,
    stream: bool = False,
    messages: list | None = None,
    extra: dict | None = None,
) -> dict:
    body = {
        "model": "gpt-4o",
        "messages": messages or [{"role": "user", "content": "Find the alpha record"}],
        "stream": stream,
    }
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if extra:
        body.update(extra)
    return body


def _responses_body(
    tools: list | None = None,
    tool_choice=None,
    stream: bool = False,
    extra: dict | None = None,
) -> dict:
    body = {"model": "gpt-4o", "input": "Find the alpha record", "stream": stream}
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if extra:
        body.update(extra)
    return body


def _post_chat(client, body: dict):
    return client.post("/v1/chat/completions", headers=_auth_headers(), json=body)


def _post_responses(client, body: dict):
    return client.post("/v1/responses", headers=_auth_headers(), json=body)


def _assert_tool_choice_violation(resp, expected_status: int = 400) -> None:
    assert resp.status_code == expected_status, resp.text
    assert "tool_choice_violation" in resp.text, resp.text


def _assert_no_tool_catalogue_in_prompt(capture: UpstreamCapture) -> None:
    """`none` must not ship a tool catalogue, tool instruction or JSON envelope."""
    serialized = capture.serialized_messages
    assert "Available tools" not in serialized, serialized
    assert ALPHA not in serialized, f"tool signature of {ALPHA} leaked into prompt: {serialized}"
    assert BETA not in serialized, f"tool signature of {BETA} leaked into prompt: {serialized}"
    assert '"action"' not in serialized, f"JSON tool envelope leaked into prompt: {serialized}"
    assert "MANDATORY" not in serialized, serialized
    response_format = capture.last.get("response_format")
    assert response_format != {"type": "json_object"}, (
        "tool_choice 'none' still forces JSON mode upstream: "
        f"response_format={response_format!r}"
    )


# ---------------------------------------------------------------------------
# 1. tool_choice "none" — pure text path
# ---------------------------------------------------------------------------


def test_none_chat_json_takes_text_path(client, upstream):
    """`none`: no catalogue in the captured body, tool-looking answer stays text."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_chat(
        client,
        _chat_body(
            tools=[TOOL_ALPHA, TOOL_BETA],
            tool_choice="none",
            messages=[
                {"role": "user", "content": "Find the alpha record"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_prev", "type": "function",
                     "function": {"name": BETA, "arguments": "{\"value\": \"old\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_prev", "content": "stored-old-value"},
            ],
        ),
    )

    _assert_no_tool_catalogue_in_prompt(capture)

    assert resp.status_code == 200, resp.text
    data = resp.json()
    message = data["choices"][0]["message"]
    assert not message.get("tool_calls"), (
        f"a tool-looking answer was turned into tool_calls under tool_choice=none: {message}"
    )
    assert data["choices"][0]["finish_reason"] != "tool_calls", data["choices"][0]
    assert "action" in (message.get("content") or ""), (
        f"tool-looking answer must be returned as text, got: {message}"
    )

    # Previous tool results stay in the history the backend receives.
    serialized = capture.serialized_messages
    assert "stored-old-value" in serialized, serialized
    assert "call_prev" in serialized, serialized


def test_none_chat_sse_takes_text_path(client, upstream):
    """`none` over SSE: capture body has no catalogue, stream carries no tool_calls."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_chat(
        client,
        _chat_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice="none", stream=True),
    )

    _assert_no_tool_catalogue_in_prompt(capture)

    assert resp.status_code == 200, resp.text
    assert "text/event-stream" in resp.headers["content-type"]
    assert '"tool_calls"' not in resp.text, resp.text
    assert "action" in resp.text, resp.text


def test_none_responses_json_takes_text_path(client, upstream):
    """`none` on /v1/responses: no catalogue, answer serialized as a message item."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_responses(
        client,
        _responses_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice="none"),
    )

    _assert_no_tool_catalogue_in_prompt(capture)

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["output"][0]["type"] == "message", (
        f"tool-looking answer became a function_call item under tool_choice=none: {data['output'][0]}"
    )
    text = data["output"][0]["content"][0]["text"]
    assert "action" in text, text


def test_none_responses_sse_takes_text_path(client, upstream):
    """`none` over Responses SSE: no catalogue, only text events."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_responses(
        client,
        _responses_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice="none", stream=True),
    )

    _assert_no_tool_catalogue_in_prompt(capture)

    assert resp.status_code == 200, resp.text
    assert "text/event-stream" in resp.headers["content-type"]
    assert "response.output_text.delta" in resp.text, resp.text
    assert "response.function_call_arguments.delta" not in resp.text, resp.text


# ---------------------------------------------------------------------------
# 2. Named choice — only that signature, wrong name/text is a violation
# ---------------------------------------------------------------------------

NAMED_CHOICE = {"type": "function", "function": {"name": ALPHA}}


def test_named_choice_chat_json_sends_only_chosen_signature(client, upstream):
    """Named choice: the captured body contains alpha's signature, never beta's."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_chat(
        client,
        _chat_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE),
    )

    assert resp.status_code == 200, resp.text
    serialized = capture.serialized_messages
    assert ALPHA in serialized, f"chosen tool signature missing in upstream body: {serialized}"
    assert BETA not in serialized, (
        f"unchosen tool signature leaked into upstream body under named tool_choice: {serialized}"
    )


def test_named_choice_responses_json_sends_only_chosen_signature(client, upstream):
    """Named choice on /v1/responses: only the chosen signature reaches the backend."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_responses(
        client,
        _responses_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE),
    )

    assert resp.status_code == 200, resp.text
    serialized = capture.serialized_messages
    assert ALPHA in serialized, serialized
    assert BETA not in serialized, (
        f"unchosen tool signature leaked into upstream body under named tool_choice: {serialized}"
    )


def test_named_choice_wrong_name_rejected_chat_json(client, upstream):
    """Named choice + call to another (registered) name -> 400 tool_choice_violation."""
    upstream(_tool_call_answer(BETA, {"value": "x"}))

    resp = _post_chat(
        client,
        _chat_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE),
    )

    _assert_tool_choice_violation(resp)


def test_named_choice_wrong_name_rejected_chat_sse(client, upstream):
    """Named choice + wrong name over SSE -> 400, not a 200 stream."""
    upstream(_tool_call_answer(BETA, {"value": "x"}))

    resp = _post_chat(
        client,
        _chat_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE, stream=True),
    )

    _assert_tool_choice_violation(resp)


def test_named_choice_wrong_name_rejected_responses_json(client, upstream):
    """Named choice + wrong name on /v1/responses -> 400 tool_choice_violation."""
    upstream(_tool_call_answer(BETA, {"value": "x"}))

    resp = _post_responses(
        client,
        _responses_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE),
    )

    _assert_tool_choice_violation(resp)


# ---------------------------------------------------------------------------
# 3. tool_choice "required"
# ---------------------------------------------------------------------------


def test_required_text_answer_rejected_chat_json(client, upstream):
    """`required` + plain text answer -> 400 tool_choice_violation, not a normal text end."""
    upstream(_text_answer("I will not call a tool."))

    resp = _post_chat(client, _chat_body(tools=[TOOL_ALPHA], tool_choice="required"))

    _assert_tool_choice_violation(resp)


def test_required_text_answer_rejected_chat_sse(client, upstream):
    """`required` + plain text answer over SSE -> 400."""
    upstream(_text_answer("I will not call a tool."))

    resp = _post_chat(
        client,
        _chat_body(tools=[TOOL_ALPHA], tool_choice="required", stream=True),
    )

    _assert_tool_choice_violation(resp)


def test_required_text_answer_rejected_responses_json(client, upstream):
    """`required` + plain text answer on /v1/responses -> 400."""
    upstream(_text_answer("I will not call a tool."))

    resp = _post_responses(client, _responses_body(tools=[TOOL_ALPHA], tool_choice="required"))

    _assert_tool_choice_violation(resp)


def test_required_tool_call_still_succeeds_chat_json(client, upstream):
    """`required` + one call to a registered tool stays a normal 200 tool_calls turn."""
    upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_chat(client, _chat_body(tools=[TOOL_ALPHA], tool_choice="required"))

    assert resp.status_code == 200, resp.text
    message = resp.json()["choices"][0]["message"]
    assert [c["function"]["name"] for c in message.get("tool_calls") or []] == [ALPHA], message


# ---------------------------------------------------------------------------
# 4. tool_choice "auto" rejects unregistered names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_auto_unregistered_tool_name_rejected(client, upstream, route):
    """`auto` + a call to a name that is not registered -> 400 tool_choice_violation."""
    upstream(_tool_call_answer("ghost_tool", {"anything": "x"}))

    if route == "chat":
        resp = _post_chat(client, _chat_body(tools=[TOOL_ALPHA], tool_choice="auto"))
    else:
        resp = _post_responses(client, _responses_body(tools=[TOOL_ALPHA], tool_choice="auto"))

    _assert_tool_choice_violation(resp)


# ---------------------------------------------------------------------------
# 5. allowed_tools — subset semantics, auto and required
# ---------------------------------------------------------------------------

ALLOWED_AUTO = {
    "type": "allowed_tools",
    "allowed_tools": {"mode": "auto", "tools": [TOOL_ALPHA]},
}

ALLOWED_REQUIRED = {
    "type": "allowed_tools",
    "allowed_tools": {"mode": "required", "tools": [TOOL_ALPHA]},
}


def test_allowed_tools_auto_is_a_subset_chat_json(client, upstream, monkeypatch):
    """allowed_tools auto: a call outside the set -> 400; a call inside -> 200."""
    body = _chat_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=ALLOWED_AUTO)

    capture = upstream(_tool_call_answer(BETA, {"value": "x"}))
    resp = _post_chat(client, body)
    _assert_tool_choice_violation(resp)
    # The disallowed signature must not be offered as an emulation target either.
    assert BETA not in capture.serialized_messages, capture.serialized_messages

    monkeypatch.setattr(server.academicai, "completion", UpstreamCapture(
        _tool_call_answer(ALPHA, {"query": "x"})
    ))
    resp_ok = _post_chat(client, body)
    assert resp_ok.status_code == 200, resp_ok.text
    message = resp_ok.json()["choices"][0]["message"]
    assert [c["function"]["name"] for c in message.get("tool_calls") or []] == [ALPHA], message


def test_allowed_tools_required_text_answer_rejected_chat_json(client, upstream):
    """allowed_tools mode=required + plain text answer -> 400 tool_choice_violation."""
    upstream(_text_answer("No tool needed."))

    resp = _post_chat(
        client,
        _chat_body(tools=[TOOL_ALPHA], tool_choice=ALLOWED_REQUIRED),
    )

    _assert_tool_choice_violation(resp)


def test_allowed_tools_required_text_answer_rejected_responses_json(client, upstream):
    """allowed_tools mode=required on /v1/responses + text answer -> 400."""
    upstream(_text_answer("No tool needed."))

    resp = _post_responses(
        client,
        _responses_body(tools=[TOOL_ALPHA], tool_choice=ALLOWED_REQUIRED),
    )

    _assert_tool_choice_violation(resp)


# ---------------------------------------------------------------------------
# 6. parallel_tool_calls
# ---------------------------------------------------------------------------


def test_parallel_tool_calls_false_chat_json(client, upstream, monkeypatch):
    """parallel_tool_calls=false: two calls -> 400, a single call -> 200."""
    body = _chat_body(
        tools=[TOOL_ALPHA, TOOL_BETA],
        tool_choice="auto",
        extra={"parallel_tool_calls": False},
    )

    upstream(_two_call_answer(
        {"name": ALPHA, "arguments": {"query": "x"}},
        {"name": BETA, "arguments": {"value": "y"}},
    ))
    resp = _post_chat(client, body)
    _assert_tool_choice_violation(resp)

    monkeypatch.setattr(server.academicai, "completion", UpstreamCapture(
        _tool_call_answer(ALPHA, {"query": "x"})
    ))
    resp_ok = _post_chat(client, body)
    assert resp_ok.status_code == 200, resp_ok.text
    message = resp_ok.json()["choices"][0]["message"]
    assert len(message.get("tool_calls") or []) == 1, message


def test_parallel_tool_calls_false_responses_json(client, upstream):
    """parallel_tool_calls=false on /v1/responses: two calls -> 400."""
    upstream(_two_call_answer(
        {"name": ALPHA, "arguments": {"query": "x"}},
        {"name": BETA, "arguments": {"value": "y"}},
    ))

    resp = _post_responses(
        client,
        _responses_body(
            tools=[TOOL_ALPHA, TOOL_BETA],
            tool_choice="auto",
            extra={"parallel_tool_calls": False},
        ),
    )

    _assert_tool_choice_violation(resp)


# ---------------------------------------------------------------------------
# 7. Non-object arguments are rejected, never coerced to {}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    ["not an object", [1, 2, 3], 42],
    ids=["string", "list", "number"],
)
def test_non_object_arguments_rejected_chat_json(client, upstream, arguments):
    """A non-object argument value -> 400, not a silently coerced `{}` call."""
    upstream(json.dumps({"action": "tool_call", "name": ALPHA, "arguments": arguments}))

    resp = _post_chat(
        client,
        _chat_body(tools=[TOOL_ALPHA], tool_choice="auto"),
    )

    assert resp.status_code == 400, (
        f"non-object arguments {arguments!r} were accepted instead of rejected: {resp.text}"
    )
    assert "argument" in resp.text.lower(), resp.text


def test_non_object_arguments_rejected_responses_json(client, upstream):
    """A non-object argument value on /v1/responses -> 400, not a coerced `{}` call."""
    upstream(json.dumps({"action": "tool_call", "name": ALPHA, "arguments": "not an object"}))

    resp = _post_responses(
        client,
        _responses_body(tools=[TOOL_ALPHA], tool_choice="auto"),
    )

    assert resp.status_code == 400, resp.text
    assert "argument" in resp.text.lower(), resp.text


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_missing_arguments_key_rejected_when_schema_requires_parameters(client, upstream, route):
    """
    A tool call without any ``arguments`` key is rejected when the registered
    schema declares required parameters.

    ``{}`` is not a neutral placeholder here: the proxy would have to invent the
    required arguments the model never supplied. Fail-closed instead.
    """
    upstream(json.dumps({"action": "tool_call", "name": ALPHA}))

    body_kwargs = dict(tools=[TOOL_ALPHA], tool_choice="auto")
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    _assert_tool_choice_violation(resp)
    assert "argument" in resp.text.lower(), resp.text
    assert "query" in resp.text, f"the missing required parameter is not named: {resp.text}"


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_missing_arguments_key_becomes_empty_object_without_required_parameters(
    client, upstream, route
):
    """
    A tool whose schema declares **no** required parameters may omit ``arguments``.

    Nothing has to be invented, so the call still becomes a normal ``{}`` call.
    """
    upstream(json.dumps({"action": "tool_call", "name": GAMMA}))

    body_kwargs = dict(tools=[TOOL_GAMMA], tool_choice="auto")
    if route == "chat":
        resp = _post_chat(client, _chat_body(**body_kwargs))
        assert resp.status_code == 200, resp.text
        message = resp.json()["choices"][0]["message"]
        assert [c["function"]["arguments"] for c in message.get("tool_calls") or []] == ["{}"], (
            message
        )
    else:
        resp = _post_responses(client, _responses_body(**body_kwargs))
        assert resp.status_code == 200, resp.text
        calls = [i for i in resp.json()["output"] if i["type"] == "function_call"]
        assert [c["arguments"] for c in calls] == ["{}"], calls



# ---------------------------------------------------------------------------
# 8. Plain chat without tools — baseline behaviour must stay untouched
# ---------------------------------------------------------------------------

# A JSON answer with the shape the human formatter rewrites into prose. A plain
# no-tools chat must not be rewritten: without a tool choice there is no text
# path, so the content reaches the client byte for byte.
HUMAN_CHANNEL_SYSTEM = {"role": "system", "content": "channel=whatsapp"}
JSON_ROOMS_ANSWER = '{"rooms":[{"name":"A","url":"http://u"}]}'


def test_plain_chat_without_tools_keeps_json_answer_unchanged(client, upstream):
    """
    Regression: no tools, no tool_choice, human target, JSON answer.

    The text-path human formatting belongs to ``tool_choice: "none"`` only. A
    plain chat has to behave exactly as before the enforcement existed: the
    answer is returned unchanged (no "Hier die bekannten Räume" rewrite).
    """
    upstream(JSON_ROOMS_ANSWER)

    resp = _post_chat(
        client,
        _chat_body(
            messages=[HUMAN_CHANNEL_SYSTEM, {"role": "user", "content": "Which rooms?"}],
        ),
    )

    assert resp.status_code == 200, resp.text
    content = resp.json()["choices"][0]["message"]["content"]
    assert content == JSON_ROOMS_ANSWER, (
        f"a plain no-tools chat rewrote its answer: {content!r}"
    )


def test_plain_responses_without_tools_keeps_json_answer_unchanged(client, upstream):
    """Same regression on /v1/responses: no tools -> content passes through untouched."""
    upstream(JSON_ROOMS_ANSWER)

    resp = _post_responses(
        client,
        {
            "model": "gpt-4o",
            "input": [
                {"type": "message", "role": "system", "content": "channel=whatsapp"},
                {"type": "message", "role": "user", "content": "Which rooms?"},
            ],
            "stream": False,
        },
    )

    assert resp.status_code == 200, resp.text
    data = resp.json()
    text = data["output"][0]["content"][0]["text"]
    assert text == JSON_ROOMS_ANSWER, f"a plain no-tools chat rewrote its answer: {text!r}"


def test_none_plain_text_answer_passes_through_unchanged(client, upstream):
    """`none` + a plain text answer -> 200 with the identical string."""
    upstream("The room is called A.")

    resp = _post_chat(client, _chat_body(tools=[TOOL_ALPHA], tool_choice="none"))

    assert resp.status_code == 200, resp.text
    assert resp.json()["choices"][0]["message"]["content"] == "The room is called A."


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_none_without_tools_keeps_json_answer_byte_identical(client, upstream, route):
    """
    ``tool_choice: "none"`` **without** a supplied tool catalogue has no text-path
    rewrite: the JSON answer reaches the client byte for byte.

    Baseline had no JSON mode for a tool-less request, so the answer passed
    through unchanged. The human rewrite belongs to the text path *with* tools,
    where the client asked for a tool-less but tool-aware answer.
    """
    upstream(JSON_ROOMS_ANSWER)

    if route == "chat":
        resp = _post_chat(
            client,
            _chat_body(
                tool_choice="none",
                messages=[HUMAN_CHANNEL_SYSTEM, {"role": "user", "content": "Which rooms?"}],
            ),
        )
        assert resp.status_code == 200, resp.text
        content = resp.json()["choices"][0]["message"]["content"]
    else:
        resp = _post_responses(
            client,
            {
                "model": "gpt-4o",
                "tool_choice": "none",
                "input": [
                    {"type": "message", "role": "system", "content": "channel=whatsapp"},
                    {"type": "message", "role": "user", "content": "Which rooms?"},
                ],
                "stream": False,
            },
        )
        assert resp.status_code == 200, resp.text
        content = resp.json()["output"][0]["content"][0]["text"]

    assert content == JSON_ROOMS_ANSWER, (
        f"tool_choice=none without tools rewrote its JSON answer: {content!r}"
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_none_with_tools_rewrites_json_answer_for_human_target(client, upstream, route):
    """
    ``tool_choice: "none"`` **with** a supplied catalogue keeps the documented
    text-path human rewrite (JSON -> prose, no code block).
    """
    upstream(JSON_ROOMS_ANSWER)

    if route == "chat":
        resp = _post_chat(
            client,
            _chat_body(
                tools=[TOOL_ALPHA, TOOL_BETA],
                tool_choice="none",
                messages=[HUMAN_CHANNEL_SYSTEM, {"role": "user", "content": "Which rooms?"}],
            ),
        )
        assert resp.status_code == 200, resp.text
        content = resp.json()["choices"][0]["message"]["content"]
    else:
        resp = _post_responses(
            client,
            _responses_body(
                tools=[TOOL_ALPHA, TOOL_BETA],
                tool_choice="none",
                extra={
                    "input": [
                        {"type": "message", "role": "system", "content": "channel=whatsapp"},
                        {"type": "message", "role": "user", "content": "Which rooms?"},
                    ]
                },
            ),
        )
        assert resp.status_code == 200, resp.text
        content = resp.json()["output"][0]["content"][0]["text"]

    assert content != JSON_ROOMS_ANSWER, (
        f"tool_choice=none with tools lost the documented human rewrite: {content!r}"
    )
    assert "Hier die bekannten Räume" in content, content
    assert "```" not in content, f"text path emitted a code block: {content!r}"


# ---------------------------------------------------------------------------
# 9. Named choice answered with text / named tool missing from the catalogue
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_named_choice_text_answer_rejected(client, upstream, route):
    """A named choice insists on that call: a plain text answer is a 400."""
    upstream(_text_answer("I would rather answer in prose."))

    body_kwargs = dict(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE)
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    _assert_tool_choice_violation(resp)


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_named_choice_missing_from_catalogue_rejected(client, upstream, route):
    """A named choice that is not part of this request's tools -> 400, no backend call."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    missing = {"type": "function", "function": {"name": "ghost_tool"}}
    body_kwargs = dict(tools=[TOOL_ALPHA], tool_choice=missing)
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    _assert_tool_choice_violation(resp)
    assert not capture.calls, "an undeliverable tool choice still reached the backend"


# ---------------------------------------------------------------------------
# 10. Unparsable tool_choice / parallel_tool_calls -> unsupported_tool_choice
# ---------------------------------------------------------------------------


def _assert_unsupported_tool_choice(resp) -> None:
    assert resp.status_code == 400, resp.text
    assert "unsupported_tool_choice" in resp.text, resp.text


@pytest.mark.parametrize(
    "raw",
    [42, True, {"type": "function"}, {"allowed_tools": {"mode": "sometimes", "tools": [TOOL_ALPHA]}}],
    ids=["number", "boolean", "nameless-object", "bad-allowed-mode"],
)
def test_unparsable_tool_choice_rejected_chat_json(client, upstream, raw):
    """A tool_choice the proxy cannot interpret -> 400 unsupported_tool_choice."""
    upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_chat(client, _chat_body(tools=[TOOL_ALPHA], tool_choice=raw))

    _assert_unsupported_tool_choice(resp)


@pytest.mark.parametrize("raw", [42, {"type": "function"}], ids=["number", "nameless-object"])
def test_unparsable_tool_choice_rejected_responses_json(client, upstream, raw):
    """The same rejection applies on /v1/responses."""
    upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_responses(client, _responses_body(tools=[TOOL_ALPHA], tool_choice=raw))

    _assert_unsupported_tool_choice(resp)


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_non_boolean_parallel_tool_calls_rejected(client, upstream, route):
    """A non-boolean parallel_tool_calls is rejected by the single enforcement point."""
    upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    body_kwargs = dict(
        tools=[TOOL_ALPHA], tool_choice="auto", extra={"parallel_tool_calls": "yes"}
    )
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    _assert_unsupported_tool_choice(resp)


@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize("parallel", [None, True], ids=["unset", "true"])
def test_parallel_tool_calls_true_or_unset_allows_two_calls(client, upstream, route, parallel):
    """
    Explicit ``parallel_tool_calls: true`` and unset both stay unlimited.

    The explicit ``true`` axis is the one that separates "only ``false`` limits"
    from a stricter reading: an implementation that limited anything but ``None``
    would reject this request.
    """
    upstream(_two_call_answer(
        {"name": ALPHA, "arguments": {"query": "x"}},
        {"name": BETA, "arguments": {"value": "y"}},
    ))

    extra = None if parallel is None else {"parallel_tool_calls": parallel}
    body_kwargs = dict(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice="auto", extra=extra)

    if route == "chat":
        resp = _post_chat(client, _chat_body(**body_kwargs))
        assert resp.status_code == 200, resp.text
        names = [c["function"]["name"] for c in resp.json()["choices"][0]["message"]["tool_calls"]]
        assert names == [ALPHA, BETA], names
    else:
        resp = _post_responses(client, _responses_body(**body_kwargs))
        assert resp.status_code == 200, resp.text
        calls = [item["name"] for item in resp.json()["output"] if item["type"] == "function_call"]
        assert calls == [ALPHA, BETA], calls


@pytest.mark.parametrize(
    "parallel,expected",
    [(None, True), (True, True), (False, False)],
    ids=["unset", "true", "false"],
)
def test_normalized_decision_allows_parallel_except_for_explicit_false(parallel, expected):
    """
    ``allows_parallel`` is ``False`` **only** for an explicit ``False``.

    Pins the normalization directly: ``True`` and unset must both stay unlimited,
    so ``normal_parallel is not False`` cannot silently become ``is None``.
    """
    decision = normalize_tool_choice("auto", parallel_tool_calls=parallel)

    assert decision.allows_parallel is expected, (
        f"parallel_tool_calls={parallel!r} produced allows_parallel={decision.allows_parallel!r}"
    )


# ---------------------------------------------------------------------------
# 11. allowed_tools: duplicates, empty names, flat Responses shape
# ---------------------------------------------------------------------------

ALLOWED_AUTO_FLAT = {
    "type": "allowed_tools",
    "mode": "auto",
    "tools": [{"type": "function", "name": ALPHA}],
}
ALLOWED_REQUIRED_FLAT = {
    "type": "allowed_tools",
    "mode": "required",
    "tools": [{"type": "function", "name": ALPHA}],
}

# The duplicate axis: the same usable name listed twice is one declaration.
DUPLICATE_ALLOWED = {
    "type": "allowed_tools",
    "allowed_tools": {"mode": "auto", "tools": [TOOL_ALPHA, TOOL_ALPHA]},
}

# A single-name subset cannot show *order* preservation, so the same collapse is
# pinned directly on the canonical path with a deliberately unsorted list.
DUPLICATE_MIXED_ALLOWED = {
    "type": "allowed_tools",
    "allowed_tools": {"mode": "auto", "tools": [TOOL_BETA, TOOL_ALPHA, TOOL_BETA]},
}

# Every entry a subset cannot map to a function name (T1c all-or-nothing).
UNUSABLE_ALLOWED_ENTRIES = [
    ({"type": "function", "function": {}}, "nameless-function-object"),
    ({"type": "function", "function": {"name": "   "}}, "whitespace-name"),
    ({"type": "function"}, "type-only"),
    ({"type": "web_search"}, "hosted"),
]


def test_allowed_tools_duplicate_names_are_deduplicated_in_client_order(client, upstream):
    """
    Duplicate names collapse to one permitted name, keeping the client's order.

    Why this assertion changed (T1c): the former version of this test mixed the
    legitimate duplicate with *nameless* declarations (``{"function": {}}``,
    ``{"function": {"name": "   "}}``, ``{"type": "function"}``) and expected
    ``200`` plus a silent drop of those entries. ``allowed_tools`` is now
    all-or-nothing: dropping an unusable entry would *widen* the subset the
    client asked for, so the whole list is rejected with ``400
    unsupported_tool_choice`` (see ``test_allowed_tools_unusable_entry_rejects_the_whole_subset``).
    Only the duplicate axis stays a ``200`` case.
    """
    upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_chat(
        client, _chat_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=DUPLICATE_ALLOWED)
    )

    assert resp.status_code == 200, resp.text
    message = resp.json()["choices"][0]["message"]
    assert [c["function"]["name"] for c in message.get("tool_calls") or []] == [ALPHA], message

    # One declaration, one entry -- and the order is the client's, not sorted.
    decision = normalize_tool_choice(DUPLICATE_MIXED_ALLOWED)
    assert decision.mode == "allowed", decision
    assert decision.allowed_names == (BETA, ALPHA), (
        f"duplicates were not collapsed in client order: {decision.allowed_names!r}"
    )

    # A call outside the (deduplicated) set is still rejected.
    capture = upstream(_tool_call_answer(BETA, {"value": "x"}))
    resp_outside = _post_chat(
        client, _chat_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=DUPLICATE_ALLOWED)
    )
    _assert_tool_choice_violation(resp_outside)
    assert BETA not in capture.serialized_messages, capture.serialized_messages


@pytest.mark.parametrize(
    "unusable_entry",
    [entry for entry, _ in UNUSABLE_ALLOWED_ENTRIES],
    ids=[case_id for _, case_id in UNUSABLE_ALLOWED_ENTRIES],
)
def test_allowed_tools_unusable_entry_rejects_the_whole_subset(
    client, upstream, unusable_entry
):
    """
    A subset is all-or-nothing (T1c): one unusable entry rejects the whole list.

    The entry is listed *beside* a perfectly usable ``TOOL_ALPHA`` on purpose. The
    former behaviour kept alpha and dropped the nameless/hosted entry, i.e. it
    silently widened the client's subset. That is why the assertion moved from
    ``200`` with deduplication to ``400 unsupported_tool_choice``: the proxy may
    not offer more than the client wrote. The request is rejected before any
    upstream call, so the model never sees a widened catalogue.
    """
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    subset = {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "auto", "tools": [TOOL_ALPHA, unusable_entry]},
    }

    resp = _post_chat(client, _chat_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=subset))

    _assert_unsupported_tool_choice(resp)
    assert "allowed_tools" in resp.text, resp.text
    assert not capture.calls, (
        f"a subset with the unusable entry {unusable_entry!r} still reached the backend"
    )


def test_allowed_tools_without_usable_name_is_unsupported(client, upstream):
    """allowed_tools listing only empty names is not interpretable -> 400 unsupported."""
    upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    empty_only = {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {}}]},
    }

    resp = _post_chat(client, _chat_body(tools=[TOOL_ALPHA], tool_choice=empty_only))

    _assert_unsupported_tool_choice(resp)


def test_allowed_tools_flat_form_responses_auto_inside_and_outside(client, upstream, monkeypatch):
    """Flat Responses shape `{type, mode, tools}`: inside -> 200, outside -> 400."""
    body = _responses_body(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=ALLOWED_AUTO_FLAT)

    capture = upstream(_tool_call_answer(BETA, {"value": "x"}))
    resp_outside = _post_responses(client, body)
    _assert_tool_choice_violation(resp_outside)
    assert BETA not in capture.serialized_messages, capture.serialized_messages

    monkeypatch.setattr(server.academicai, "completion", UpstreamCapture(
        _tool_call_answer(ALPHA, {"query": "x"})
    ))
    resp_ok = _post_responses(client, body)
    assert resp_ok.status_code == 200, resp_ok.text
    calls = [i["name"] for i in resp_ok.json()["output"] if i["type"] == "function_call"]
    assert calls == [ALPHA], calls


def test_allowed_tools_flat_form_responses_required_text_answer_rejected(client, upstream):
    """Flat Responses shape with mode=required + text answer -> 400."""
    upstream(_text_answer("No tool needed."))

    resp = _post_responses(
        client,
        _responses_body(tools=[TOOL_ALPHA], tool_choice=ALLOWED_REQUIRED_FLAT),
    )

    _assert_tool_choice_violation(resp)


# ---------------------------------------------------------------------------
# 12. Hosted tool_choice is fail-closed on both routes
# ---------------------------------------------------------------------------

# Parametrized from the module's own set, not a copy: every hosted type the
# enforcement knows about must be rejected, including one added later.
HOSTED_TOOL_TYPES = sorted(_HOSTED_TOOL_TYPES)


@pytest.mark.parametrize("hosted_type", HOSTED_TOOL_TYPES)
def test_hosted_tool_choice_on_responses_rejected(client, upstream, hosted_type):
    """A hosted tool choice (web_search, file_search, code_interpreter) -> 400, not dropped."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_responses(
        client,
        _responses_body(tools=[TOOL_ALPHA], tool_choice={"type": hosted_type}),
    )

    _assert_unsupported_tool_choice(resp)
    assert not capture.calls, (
        f"an unemulated hosted tool choice {hosted_type!r} still reached the backend"
    )


@pytest.mark.parametrize("hosted_type", HOSTED_TOOL_TYPES)
def test_hosted_tool_choice_on_chat_rejected(client, upstream, hosted_type):
    """The same hosted-type rejection applies on the chat route, before any upstream call."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_chat(
        client,
        _chat_body(tools=[TOOL_ALPHA], tool_choice={"type": hosted_type}),
    )

    _assert_unsupported_tool_choice(resp)
    assert not capture.calls, (
        f"an unemulated hosted tool choice {hosted_type!r} still reached the backend"
    )


# ---------------------------------------------------------------------------
# 13. SSE coverage for required / allowed_tools / parallel_tool_calls / arguments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_required_text_answer_rejected_sse(client, upstream, route):
    """`required` + text answer over SSE on both routes -> 400 before any stream."""
    upstream(_text_answer("I will not call a tool."))

    body_kwargs = dict(tools=[TOOL_ALPHA], tool_choice="required", stream=True)
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    _assert_tool_choice_violation(resp)
    assert "text/event-stream" not in resp.headers.get("content-type", ""), resp.headers


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_named_choice_wrong_name_rejected_sse(client, upstream, route):
    """Named choice + wrong name over SSE on both routes -> 400."""
    upstream(_tool_call_answer(BETA, {"value": "x"}))

    body_kwargs = dict(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE, stream=True)
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    _assert_tool_choice_violation(resp)


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_allowed_tools_outside_set_rejected_sse(client, upstream, route):
    """allowed_tools + a call outside the set over SSE on both routes -> 400."""
    upstream(_tool_call_answer(BETA, {"value": "x"}))

    body_kwargs = dict(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=ALLOWED_AUTO, stream=True)
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    _assert_tool_choice_violation(resp)


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_allowed_tools_inside_set_streams_sse(client, upstream, route):
    """allowed_tools inside the set streams normally (200) over SSE on both routes."""
    upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    body_kwargs = dict(tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=ALLOWED_AUTO, stream=True)
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    assert resp.status_code == 200, resp.text
    assert "text/event-stream" in resp.headers["content-type"]
    marker = "tool_calls" if route == "chat" else "response.function_call_arguments.delta"
    assert marker in resp.text, resp.text


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_parallel_tool_calls_false_two_calls_rejected_sse(client, upstream, route):
    """parallel_tool_calls=false + two calls over SSE on both routes -> 400."""
    upstream(_two_call_answer(
        {"name": ALPHA, "arguments": {"query": "x"}},
        {"name": BETA, "arguments": {"value": "y"}},
    ))

    body_kwargs = dict(
        tools=[TOOL_ALPHA, TOOL_BETA],
        tool_choice="auto",
        stream=True,
        extra={"parallel_tool_calls": False},
    )
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    _assert_tool_choice_violation(resp)


@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize("arguments", ["not an object", [1, 2]], ids=["string", "list"])
def test_non_object_arguments_rejected_sse(client, upstream, route, arguments):
    """Non-object arguments over SSE on both routes -> 400, no stream."""
    upstream(json.dumps({"action": "tool_call", "name": ALPHA, "arguments": arguments}))

    body_kwargs = dict(tools=[TOOL_ALPHA], tool_choice="auto", stream=True)
    resp = _post_chat(client, _chat_body(**body_kwargs)) if route == "chat" else _post_responses(
        client, _responses_body(**body_kwargs)
    )

    assert resp.status_code == 400, resp.text
    assert "argument" in resp.text.lower(), resp.text


# ---------------------------------------------------------------------------
# 14. Object form of the simple choices — {"type": "auto"|"none"|"required"}
# ---------------------------------------------------------------------------

# The OpenAI contract allows both spellings of the simple choices: the string
# ``"auto"`` and the object ``{"type": "auto"}``. The object form must not be a
# second, stricter contract: it behaves exactly like its string form.
OBJECT_FORM_AUTO = {"type": "auto"}
OBJECT_FORM_NONE = {"type": "none"}
OBJECT_FORM_REQUIRED = {"type": "required"}

AUTO_TEXT_ANSWER = _text_answer("The alpha record is in room A.")
REQUIRED_CALL_ANSWER = _tool_call_answer(ALPHA, {"query": "x"})


def _route_body(
    route: str,
    *,
    tools: list | None = None,
    tool_choice=None,
    stream: bool = False,
    extra: dict | None = None,
) -> dict:
    """Build the request body for the route under test."""
    if route == "chat":
        return _chat_body(tools=tools, tool_choice=tool_choice, stream=stream, extra=extra)
    return _responses_body(tools=tools, tool_choice=tool_choice, stream=stream, extra=extra)


def _post_route(client, route: str, body: dict):
    return _post_chat(client, body) if route == "chat" else _post_responses(client, body)


def _answered_shape(resp, route: str) -> dict:
    """Client-visible answer, comparable between the two spellings of a choice."""
    data = resp.json()
    if route == "chat":
        choice = data["choices"][0]
        message = choice["message"]
        return {
            "content": message.get("content"),
            "tool_calls": [
                (call["function"]["name"], call["function"]["arguments"])
                for call in message.get("tool_calls") or []
            ],
            "finish_reason": choice.get("finish_reason"),
        }
    return {
        "items": [
            (
                item["type"],
                item.get("name"),
                item.get("arguments"),
                item["content"][0]["text"] if item["type"] == "message" else None,
            )
            for item in data["output"]
        ],
        "status": data.get("status"),
    }


@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize(
    "mode,choice,object_choice,answer",
    [
        ("auto", "auto", OBJECT_FORM_AUTO, AUTO_TEXT_ANSWER),
        ("none", "none", OBJECT_FORM_NONE, AUTO_TEXT_ANSWER),
        ("required", "required", OBJECT_FORM_REQUIRED, REQUIRED_CALL_ANSWER),
    ],
    ids=["auto", "none", "required"],
)
def test_object_form_tool_choice_behaves_like_string_form(
    client, upstream, route, mode, choice, object_choice, answer
):
    """
    ``{"type": X}`` must behave exactly like the string ``"X"`` on both routes.

    Compared are the captured upstream prompt, the JSON-mode flag and the
    client-visible answer shape — not just the status code, so a silently
    narrowed object form (e.g. auto treated as named) would still be caught.
    """
    capture_str = upstream(answer)
    resp_str = _post_route(
        client, route, _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=choice)
    )
    assert resp_str.status_code == 200, resp_str.text

    capture_obj = upstream(answer)
    resp_obj = _post_route(
        client, route, _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=object_choice)
    )

    assert resp_obj.status_code == 200, (
        f"object form {object_choice!r} was rejected although the string form {choice!r} "
        f"is accepted: {resp_obj.text}"
    )
    assert capture_obj.serialized_messages == capture_str.serialized_messages, (
        f"object form {object_choice!r} sent a different prompt than {choice!r}"
    )
    assert capture_obj.last.get("response_format") == capture_str.last.get("response_format"), (
        f"object form {object_choice!r} chose a different JSON mode than {choice!r}"
    )
    assert _answered_shape(resp_obj, route) == _answered_shape(resp_str, route), (
        f"object form {object_choice!r} answered differently than {choice!r}"
    )

    if mode == "none":
        # The text path belongs to `none` in both spellings.
        _assert_no_tool_catalogue_in_prompt(capture_obj)


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_object_form_auto_without_tools_returns_200(client, upstream, route):
    """
    Baseline guard: a tool-less chat with ``{"type": "auto"}`` answers 200.

    The object spelling was accepted before the enforcement existed and ran as
    ``auto``: no catalogue, no JSON mode, JSON answer byte for byte unchanged.
    """
    upstream(JSON_ROOMS_ANSWER)

    if route == "chat":
        body = _chat_body(
            tool_choice=OBJECT_FORM_AUTO,
            messages=[HUMAN_CHANNEL_SYSTEM, {"role": "user", "content": "Which rooms?"}],
        )
    else:
        body = _responses_body(
            tool_choice=OBJECT_FORM_AUTO,
            extra={
                "input": [
                    {"type": "message", "role": "system", "content": "channel=whatsapp"},
                    {"type": "message", "role": "user", "content": "Which rooms?"},
                ]
            },
        )

    resp = _post_route(client, route, body)

    assert resp.status_code == 200, (
        f"a tool-less chat with {OBJECT_FORM_AUTO!r} was rejected: {resp.text}"
    )
    content = (
        resp.json()["choices"][0]["message"]["content"]
        if route == "chat"
        else resp.json()["output"][0]["content"][0]["text"]
    )
    assert content == JSON_ROOMS_ANSWER, f"a tool-less chat with auto rewrote its answer: {content!r}"


@pytest.mark.parametrize(
    "raw,expected_mode,expected_requires",
    [
        (OBJECT_FORM_AUTO, "auto", False),
        (OBJECT_FORM_NONE, "none", False),
        (OBJECT_FORM_REQUIRED, "required", True),
    ],
    ids=["auto", "none", "required"],
)
def test_normalize_object_form_type_names_the_mode(raw, expected_mode, expected_requires):
    """Pins the normalization directly: the object ``type`` selects the mode."""
    decision = normalize_tool_choice(raw)

    assert decision.mode == expected_mode, (
        f"{raw!r} normalized to mode {decision.mode!r} instead of {expected_mode!r}"
    )
    assert decision.requires_call is expected_requires, (
        f"{raw!r} produced requires_call={decision.requires_call!r}"
    )


# ---------------------------------------------------------------------------
# 15. Conflicting simple-object form — a tool name next to a simple type
# ---------------------------------------------------------------------------

# ``{"type": "required"}`` may not carry a tool name: it would leave the request
# looking like "any registered tool" while the client really asked for one. The
# baseline honoured the name, so silently dropping it is a regression.
CONFLICTING_SIMPLE_CHOICES = [
    ({"type": "required", "function": {"name": ALPHA}}, "required"),
    ({"type": "auto", "function": {"name": ALPHA}}, "auto"),
    ({"type": "none", "function": {"name": ALPHA}}, "none"),
]


@pytest.mark.parametrize(
    "raw,mode",
    CONFLICTING_SIMPLE_CHOICES,
    ids=["required", "auto", "none"],
)
def test_normalize_conflicting_simple_object_form_is_invalid(raw, mode):
    """A tool name next to a simple ``type`` is contradictory -> ``invalid``, not dropped."""
    decision = normalize_tool_choice(raw)

    assert decision.mode == "invalid", (
        f"{raw!r} silently normalized to mode {decision.mode!r}; the tool name "
        f"{ALPHA!r} would be dropped and any registered tool allowed"
    )
    assert decision.reason, f"{raw!r} is rejected without naming a reason"
    assert mode in decision.reason, (
        f"the reason does not name the contradicting type {mode!r}: {decision.reason!r}"
    )
    assert ALPHA in decision.reason or "name" in decision.reason, (
        f"the reason does not explain the contradiction: {decision.reason!r}"
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize(
    "raw,mode",
    CONFLICTING_SIMPLE_CHOICES,
    ids=["required", "auto", "none"],
)
def test_conflicting_simple_object_form_rejected_before_upstream(client, upstream, route, raw, mode):
    """The conflicting form is a 400 on both routes and never reaches the backend."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_route(client, route, _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=raw))

    _assert_unsupported_tool_choice(resp)
    assert not capture.calls, (
        f"a contradictory tool_choice {raw!r} still reached the backend; "
        "any registered tool would have been allowed"
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_named_function_choice_still_enforces_only_that_tool(client, upstream, route):
    """
    Positive control: ``{"type": "function", "function": {"name": alpha}}`` stays strict.

    The fail-closed rule above must not tighten or widen the working spelling: the
    chosen tool is the only one offered, and a call to another name is a 400.
    """
    capture = upstream(_tool_call_answer(BETA, {"value": "x"}))
    resp_other = _post_route(
        client, route, _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE)
    )

    _assert_tool_choice_violation(resp_other)
    serialized = capture.serialized_messages
    assert ALPHA in serialized, f"the chosen tool signature is missing upstream: {serialized}"
    assert BETA not in serialized, (
        f"the unchosen tool signature was offered upstream: {serialized}"
    )

    upstream(_tool_call_answer(ALPHA, {"query": "x"}))
    resp_ok = _post_route(
        client, route, _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=NAMED_CHOICE)
    )

    assert resp_ok.status_code == 200, resp_ok.text


# ---------------------------------------------------------------------------
# 16. Object-form ``type`` is normalised like the string form
# ---------------------------------------------------------------------------

CASED_SIMPLE_CHOICES = [
    ({"type": "AUTO"}, "auto", False),
    ({"type": " None "}, "none", False),
    ({"type": "Required"}, "required", True),
]


@pytest.mark.parametrize(
    "raw,expected_mode,expected_requires",
    CASED_SIMPLE_CHOICES,
    ids=["upper-auto", "padded-none", "title-required"],
)
def test_normalize_object_form_type_is_case_insensitive(raw, expected_mode, expected_requires):
    """``{"type": "AUTO"}`` must mean the same as ``"AUTO"``, not a hosted tool."""
    decision = normalize_tool_choice(raw)

    assert decision.mode == expected_mode, (
        f"{raw!r} normalized to mode {decision.mode!r} instead of {expected_mode!r}"
    )
    assert decision.requires_call is expected_requires, (
        f"{raw!r} produced requires_call={decision.requires_call!r}"
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize(
    "raw,answer",
    [({"type": "AUTO"}, AUTO_TEXT_ANSWER), ({"type": " None "}, AUTO_TEXT_ANSWER)],
    ids=["upper-auto", "padded-none"],
)
def test_cased_object_form_accepted_on_both_routes(client, upstream, route, raw, answer):
    """A cased object ``type`` runs like its string form: 200, never a hosted-tool 400."""
    upstream(answer)

    resp = _post_route(client, route, _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=raw))

    assert resp.status_code == 200, (
        f"{raw!r} was rejected although the lower-case string form is accepted: {resp.text}"
    )


def test_unknown_object_type_says_unknown_type_not_hosted_tool():
    """An unknown ``type`` is named as unknown, not mislabelled as a hosted tool."""
    decision = normalize_tool_choice({"type": "sometimes"})

    assert decision.mode == "invalid", decision
    assert decision.reason, "an unknown type is rejected without a reason"
    assert "unknown tool_choice type" in decision.reason, (
        f"the reason mislabels an unknown type: {decision.reason!r}"
    )
    assert "hosted" not in decision.reason, (
        f"an unknown type is reported as a hosted tool: {decision.reason!r}"
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_unknown_object_type_rejected_before_upstream(client, upstream, route):
    """An unknown object ``type`` is a 400 on both routes, before any upstream call."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_route(
        client, route, _route_body(route, tools=[TOOL_ALPHA], tool_choice={"type": "sometimes"})
    )

    _assert_unsupported_tool_choice(resp)
    assert "unknown tool_choice type" in resp.text, resp.text
    assert not capture.calls, "an unknown tool choice still reached the backend"


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_title_cased_required_object_form_accepted_on_both_routes(client, upstream, route):
    """``{"type": "Required"}`` runs like ``"required"``: the call is delivered, not rejected."""
    upstream(REQUIRED_CALL_ANSWER)

    resp = _post_route(
        client,
        route,
        _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice={"type": "Required"}),
    )

    assert resp.status_code == 200, (
        f"{{'type': 'Required'}} was rejected although 'required' is accepted: {resp.text}"
    )
    if route == "chat":
        names = [c["function"]["name"] for c in resp.json()["choices"][0]["message"]["tool_calls"]]
    else:
        names = [i["name"] for i in resp.json()["output"] if i["type"] == "function_call"]
    assert names == [ALPHA], names


# ---------------------------------------------------------------------------
# 17. ``allowed_tools`` next to another type — a conflict, not a coercion
# ---------------------------------------------------------------------------

# The key ``allowed_tools`` used to short-circuit the normalizer *before* any type
# check: ``{"type": "none", "allowed_tools": {...}}`` was accepted as an
# allowed-shape, so the client asked for "no tools" and the proxy offered a
# subset, ``{"type": "required", ...}`` lost its call requirement, a nested
# ``{"type": "function", "function": {"name": alpha}, "allowed_tools": {...}}``
# dropped the named tool in favour of the listed ones, and a hosted type bypassed
# the fail-closed rejection. All of these are conflicts, not defaults.
ALLOWED_KEY = "allowed_tools"

CONFLICTING_ALLOWED_TOOLS = [
    ({"type": "none", ALLOWED_KEY: {"mode": "auto", "tools": [TOOL_ALPHA]}}, "none"),
    ({"type": "required", ALLOWED_KEY: {"mode": "auto", "tools": [TOOL_ALPHA]}}, "required"),
    (
        {
            "type": "function",
            "function": {"name": ALPHA},
            ALLOWED_KEY: {"mode": "auto", "tools": [TOOL_BETA]},
        },
        "function",
    ),
    ({"type": "web_search", ALLOWED_KEY: {"mode": "auto", "tools": [TOOL_ALPHA]}}, "web_search"),
]
CONFLICTING_ALLOWED_IDS = ["none", "required", "function", "web_search"]


@pytest.mark.parametrize(
    "raw,conflicting_type",
    CONFLICTING_ALLOWED_TOOLS,
    ids=CONFLICTING_ALLOWED_IDS,
)
def test_normalize_allowed_tools_next_to_another_type_is_invalid(raw, conflicting_type):
    """``allowed_tools`` next to a non-``allowed_tools`` type is ``invalid``, with a reason."""
    decision = normalize_tool_choice(raw)

    assert decision.mode == "invalid", (
        f"{raw!r} was silently coerced to mode {decision.mode!r} although the client "
        f"asked for type {conflicting_type!r}"
    )
    assert decision.reason, f"{raw!r} is rejected without naming a reason"
    assert conflicting_type in decision.reason, (
        f"the reason does not name the conflicting type {conflicting_type!r}: "
        f"{decision.reason!r}"
    )
    assert ALLOWED_KEY in decision.reason, (
        f"the reason does not name the conflicting key {ALLOWED_KEY!r}: {decision.reason!r}"
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize(
    "raw,conflicting_type",
    CONFLICTING_ALLOWED_TOOLS,
    ids=CONFLICTING_ALLOWED_IDS,
)
def test_conflicting_allowed_tools_rejected_before_upstream(
    client, upstream, route, raw, conflicting_type
):
    """A subset beside a contradictory ``type`` is a 400 on both routes, before the backend."""
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_route(
        client, route, _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=raw)
    )

    _assert_unsupported_tool_choice(resp)
    assert not capture.calls, (
        f"a contradictory tool_choice {raw!r} still reached the backend; the client asked "
        f"for {conflicting_type!r} and got an allowed_tools subset instead"
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize(
    "raw",
    [
        {"type": "allowed_tools", ALLOWED_KEY: {"mode": "auto", "tools": [TOOL_ALPHA]}},
        {ALLOWED_KEY: {"mode": "auto", "tools": [TOOL_ALPHA]}},
    ],
    ids=["typed", "typeless"],
)
def test_allowed_tools_choice_still_accepted_on_both_routes(client, upstream, route, raw):
    """
    Positive control: the working spellings stay untouched.

    ``{"type": "allowed_tools", "allowed_tools": {...}}`` and the typeless nested
    form are the documented contract; the new conflict rule must not tighten them.
    """
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_route(
        client, route, _route_body(route, tools=[TOOL_ALPHA, TOOL_BETA], tool_choice=raw)
    )

    assert resp.status_code == 200, f"a valid allowed_tools choice was rejected: {resp.text}"
    serialized = capture.serialized_messages
    assert ALPHA in serialized, f"the allowed signature is missing upstream: {serialized}"
    assert BETA not in serialized, f"a non-allowed signature was offered upstream: {serialized}"
    if route == "chat":
        names = [c["function"]["name"] for c in resp.json()["choices"][0]["message"]["tool_calls"]]
    else:
        names = [i["name"] for i in resp.json()["output"] if i["type"] == "function_call"]
    assert names == [ALPHA], names


# ---------------------------------------------------------------------------
# 18. Availability: an oversized `allowed_tools` subset is refused up front
# ---------------------------------------------------------------------------


def _oversized_subset_body(route: str, entries: int) -> dict:
    """A route body whose ``tool_choice`` subset carries *entries* entries."""
    choice = {
        "type": "allowed_tools",
        "tools": [
            {"type": "function", "function": {"name": f"tool_{index}"}}
            for index in range(entries)
        ],
    }
    return _route_body(route, tools=[TOOL_ALPHA], tool_choice=choice)


def _legal_subset_body(route: str) -> dict:
    """A subset that names the very tool the request provides, so it must work."""
    return _route_body(
        route,
        tools=[TOOL_ALPHA],
        tool_choice={"type": "allowed_tools", "tools": [TOOL_ALPHA]},
    )


#: Die Grenze, gegen die die Grenz-Tests dieser Datei pruefen. Sie wird
#: **gesetzt**, nicht geerbt: die Suite sieht die ``.env`` ihrer Umgebung, und im
#: Primaercheckout steht dort ``ACADEMICAI_MAX_TOOLS=256``. Ein Test, der eine
#: Grenze prueft, nennt sie selbst.
PINNED_MAX_TOOLS = 64


@pytest.fixture()
def pinned_limits(monkeypatch):
    """Setzt die Teilmenge-Grenzen fuer die Dauer eines Tests auf die Testwerte."""
    from academicai import config

    for module in (config, server):
        monkeypatch.setattr(module, "MAX_TOOLS", PINNED_MAX_TOOLS, raising=False)
        monkeypatch.setattr(module, "MAX_TOOL_SCHEMA_CHARS", 100_000, raising=False)
    monkeypatch.setitem(
        config._default_settings.__dict__, "MAX_TOOLS", PINNED_MAX_TOOLS
    )
    monkeypatch.setitem(
        config._default_settings.__dict__, "MAX_TOOL_SCHEMA_CHARS", 100_000
    )


@pytest.mark.parametrize("route", ["chat", "responses"])
def test_an_oversized_tool_choice_subset_is_rejected_before_any_upstream_call(
    client, upstream, route, pinned_limits
):
    """
    Review MAJOR-1 on the real route: the guard answers, the model is never called.

    ``validate_chat_request_body`` used to bound only ``tools``, so the entries of
    ``tool_choice.allowed_tools.tools`` were unlimited and a sub-MB body could hold
    the event loop for ~48 s. The refusal happens before the pipeline -- which the
    captured upstream proves -- and answers ``413`` like any other size limit, not
    the tool-choice ``400``: an oversized subset is a size problem, not an
    uninterpretable choice.
    """
    capture = upstream(_tool_call_answer(ALPHA, {"query": "x"}))

    resp = _post_route(client, route, _oversized_subset_body(route, entries=80))

    assert resp.status_code == 413, (
        f"{route} returned {resp.status_code} for 80 subset entries; expected 413 "
        f"(body: {resp.text[:200]})"
    )
    assert "declares 80 entries" in resp.text, resp.text
    assert "limit of 64" in resp.text, resp.text
    assert not capture.calls, "an oversized subset still reached the backend"

    # Non-vacuity: a subset under the ceiling still works on this route.
    legal = upstream(_tool_call_answer(ALPHA, {"query": "x"}))
    ok = _post_route(client, route, _legal_subset_body(route))
    assert ok.status_code == 200, f"a legal subset was rejected: {ok.text}"
    assert legal.calls, "the legal control never reached the backend"

