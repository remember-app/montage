"""OpenRouter transport: OpenAI-compatible chat completions, regular and streaming."""

import http.client
import json
import urllib.error
import urllib.request

from src import config
from src.integrations.ai.contract import AnswerError, Reply, Tool, ToolCall, Usage
from src.integrations.ai.messages import tool_specs


def ask(
    messages: list[dict],
    *,
    tools: tuple[Tool, ...] = (),
    stream: bool = False,
    session_id: str | int | None = None,
    max_tokens: int | None = None,
    json_mode: bool = False,
    temperature: float = 0.0,
) -> Reply:
    body: dict = {
        "model": config.openrouter_model(),
        "messages": list(messages),
        "temperature": temperature,
    }
    if tools:
        body["tools"] = tool_specs(tools)
        body["tool_choice"] = "auto"
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if session_id is not None:
        body["session_id"] = str(session_id)
    if stream:
        body["stream"] = True
        return _stream(body)
    return _reply(_post(body))


def _request(body: dict) -> urllib.request.Request:
    return urllib.request.Request(
        config.openrouter_endpoint(),
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Authorization": "Bearer " + config.openrouter_api_key(),
            "Content-Type": "application/json",
        },
    )


def _post(body: dict) -> dict:
    try:
        with urllib.request.urlopen(
            _request(body), timeout=config.ai_timeout_seconds()
        ) as response:
            return json.loads(response.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:800]
        raise RuntimeError(f"model request failed: {exc.code} {detail}") from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise RuntimeError(f"model request failed: {exc}") from None


def _reply(payload: dict) -> Reply:
    usage = _usage(payload)
    choices = payload.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    text = _text(message.get("content"))
    calls = _calls(message.get("tool_calls"))
    if not text and not calls:
        raise AnswerError("the model answered with nothing", usage)
    identifier = payload.get("id")
    return Reply(text, usage, str(identifier) if identifier else None, calls, message)


def _stream(body: dict) -> Reply:
    identifier = None
    usage = None
    text: list[str] = []
    reasoning: list[str] = []
    details: list[dict] = []
    calls: dict[int, dict] = {}
    try:
        with urllib.request.urlopen(
            _request(body), timeout=config.ai_timeout_seconds()
        ) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if event.get("error"):
                    raise RuntimeError(f"model request failed: {json.dumps(event['error'])[:800]}")
                identifier = event.get("id") or identifier
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        text.append(_text(delta["content"]))
                    if delta.get("reasoning"):
                        reasoning.append(str(delta["reasoning"]))
                    if delta.get("reasoning_details"):
                        details.extend(delta["reasoning_details"])
                    for entry in delta.get("tool_calls") or []:
                        index = int(entry.get("index", 0))
                        slot = calls.setdefault(index, {"id": None, "name": None, "arguments": ""})
                        if entry.get("id"):
                            slot["id"] = entry["id"]
                        function = entry.get("function") or {}
                        if function.get("name"):
                            slot["name"] = function["name"]
                        if function.get("arguments"):
                            slot["arguments"] += function["arguments"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:800]
        raise RuntimeError(f"model request failed: {exc.code} {detail}") from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise RuntimeError(f"model request failed: {exc}") from None

    assembled = []
    for index in sorted(calls):
        slot = calls[index]
        assembled.append(
            {
                "id": slot["id"] or f"call-{index}",
                "type": "function",
                "function": {"name": slot["name"] or "", "arguments": slot["arguments"] or "{}"},
            }
        )
    message: dict = {"role": "assistant", "content": "".join(text) or None}
    if assembled:
        message["tool_calls"] = assembled
    if reasoning:
        message["reasoning"] = "".join(reasoning)
    if details:
        message["reasoning_details"] = details
    answer = _usage({"usage": usage}) if usage else None
    call_objects = _calls(assembled)
    if not text and not call_objects:
        raise AnswerError("the model answered with nothing", answer)
    return Reply(
        "".join(text), answer, str(identifier) if identifier else None, call_objects, message
    )


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            entry.get("text", "")
            for entry in content
            if isinstance(entry, dict) and entry.get("type") == "text"
        )
    return ""


def _arguments(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _calls(raw) -> tuple[ToolCall, ...]:
    calls = []
    for index, entry in enumerate(raw or []):
        function = entry.get("function") or {}
        calls.append(
            ToolCall(
                str(entry.get("id") or f"call-{index}"),
                str(function.get("name") or ""),
                _arguments(function.get("arguments")),
            )
        )
    return tuple(calls)


def _usage(payload) -> Usage | None:
    value = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(value, dict):
        return None
    details = value.get("prompt_tokens_details") or {}
    completion = value.get("completion_tokens_details") or {}

    def number(source: dict, key: str) -> int | None:
        amount = source.get(key)
        return int(amount) if isinstance(amount, (int, float)) else None

    cost = value.get("cost")
    return Usage(
        input_tokens=number(value, "prompt_tokens"),
        output_tokens=number(value, "completion_tokens"),
        total_tokens=number(value, "total_tokens"),
        cached_input_tokens=number(details, "cached_tokens"),
        reasoning_tokens=number(completion, "reasoning_tokens"),
        cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
    )


if __name__ == "__main__":
    import base64
    import io
    import os
    from unittest import mock

    os.environ.setdefault("OPENROUTER_API_KEY", "test")
    os.environ.setdefault("OPENROUTER_MODEL", "test/model")
    os.environ.setdefault("OPENROUTER_ENDPOINT", "https://example.test/chat/completions")

    from src.integrations.ai.contract import Blob, Tool
    from src.integrations.ai.messages import user

    seen = []

    class Fake:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps(self.payload).encode()

    class Stream:
        def __init__(self, lines):
            self.lines = lines

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def __iter__(self):
            return iter(self.lines)

    def respond(payload):
        def call(request, timeout):
            seen.append(json.loads(request.data))
            return Fake(payload)

        return call

    payload = {
        "id": "gen1",
        "choices": [{"message": {"role": "assistant", "content": "{}"}}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cost": 0.0001,
            "prompt_tokens_details": {"cached_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    }
    with mock.patch("urllib.request.urlopen", respond(payload)):
        reply = ask([user("hi")])
    assert reply.text == "{}" and reply.response_id == "gen1"
    assert reply.usage == Usage(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        cached_input_tokens=2,
        reasoning_tokens=1,
        cost_usd=0.0001,
    )
    assert seen[-1]["model"] == "test/model"
    assert seen[-1]["temperature"] == 0
    assert "tools" not in seen[-1]

    with mock.patch("urllib.request.urlopen", respond(payload)):
        ask([user("look", (Blob("image/jpeg", b"img"), Blob("audio/mp4", b"aud")))])
    content = seen[-1]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "look"}
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[2] == {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(b"aud").decode(), "format": "m4a"},
    }

    tool = Tool("get_shots", "Full analysis for a batch of shots", {"type": "object"})
    tool_payload = {
        "id": "gen2",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "get_shots", "arguments": '{"itemIds": ["a"]}'},
                        }
                    ],
                }
            }
        ],
    }
    with mock.patch("urllib.request.urlopen", respond(tool_payload)):
        asked = ask([user("go")], tools=(tool,), json_mode=True, session_id=17, max_tokens=123)
    assert asked.tool_calls == (ToolCall("c1", "get_shots", {"itemIds": ["a"]}),)
    assert seen[-1]["tools"][0]["function"]["name"] == "get_shots"
    assert seen[-1]["tool_choice"] == "auto"
    assert seen[-1]["response_format"] == {"type": "json_object"}
    assert seen[-1]["session_id"] == "17"
    assert seen[-1]["max_tokens"] == 123

    def stream_respond(lines):
        def call(request, timeout):
            seen.append(json.loads(request.data))
            return Stream(lines)

        return call

    lines = [
        b'data: {"id":"s1","choices":[{"delta":{"content":"Hel"}}]}\n\n',
        b'data: {"id":"s1","choices":[{"delta":{"content":"lo"}}]}\n\n',
        b'data: {"id":"s1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
        b'"function":{"name":"get_shots","arguments":"{\\"itemIds\\":"}}]}}]}\n\n',
        b'data: {"id":"s1","choices":[{"delta":{"tool_calls":[{"index":0,'
        b'"function":{"arguments":"[\\"a\\"]}"}}]}}]}\n\n',
        b'data: {"id":"s1","choices":[],"usage":{"prompt_tokens":3,'
        b'"completion_tokens":2,"total_tokens":5,"cost":0.0002}}\n\n',
        b"data: [DONE]\n\n",
    ]
    with mock.patch("urllib.request.urlopen", stream_respond(lines)):
        streamed = ask([user("hi")], stream=True)
    assert streamed.text == "Hello"
    assert streamed.tool_calls == (ToolCall("c1", "get_shots", {"itemIds": ["a"]}),)
    assert streamed.usage is not None and streamed.usage.cost_usd == 0.0002
    assert seen[-1]["stream"] is True

    error = urllib.error.HTTPError("https://example.test", 500, "boom", {}, io.BytesIO(b"detail"))
    with mock.patch("urllib.request.urlopen", side_effect=error):
        try:
            ask([user("hi")])
        except RuntimeError as exc:
            assert "model request failed" in str(exc) and "detail" in str(exc)
        else:
            raise AssertionError("an HTTP error must fail loudly")

    with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
        try:
            ask([user("hi")])
        except RuntimeError as exc:
            assert "model request failed" in str(exc)
        else:
            raise AssertionError("a dropped connection must fail loudly")

    with mock.patch("urllib.request.urlopen", respond({"id": "gen3", "choices": []})):
        try:
            ask([user("hi")])
        except AnswerError as exc:
            assert str(exc) == "the model answered with nothing"
        else:
            raise AssertionError("an empty answer must fail loudly")

    print("ok")
