"""OpenRouter transport: OpenAI-compatible chat completions over SSE streams."""

import http.client
import json
import logging
import time
import urllib.error
import urllib.request

from src import config
from src.integrations.ai.contract import AnswerError, ModelError, Reply, Tool, ToolCall, Usage
from src.integrations.ai.messages import tool_specs

log = logging.getLogger("integrations.ai.openrouter")


def ask(
    messages: list[dict],
    *,
    tools: tuple[Tool, ...] = (),
    session_id: str | int | None = None,
    max_tokens: int | None = None,
    json_mode: bool = False,
    temperature: float = 0.0,
    on_event=None,
    idle_timeout: float | None = None,
) -> Reply:
    body: dict = {
        "model": config.openrouter_model(),
        "messages": list(messages),
        "temperature": temperature,
        "stream": True,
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
    return _stream(body, on_event=on_event, idle_timeout=idle_timeout)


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


def _stream(body: dict, *, on_event=None, idle_timeout: float | None = None) -> Reply:
    idle = float(idle_timeout if idle_timeout is not None else config.ai_idle_timeout_seconds())
    started = time.monotonic()
    last_token = started
    first_token = None
    longest_gap = 0.0
    chunks = 0
    identifier = None
    usage = None
    text: list[str] = []
    reasoning: list[str] = []
    details: list[dict] = []
    calls: dict[int, dict] = {}

    def silent() -> ModelError:
        return ModelError(f"model request failed: no tokens for {idle:.0f}s")

    def received() -> None:
        nonlocal last_token, first_token, longest_gap, chunks
        now = time.monotonic()
        longest_gap = max(longest_gap, now - last_token)
        if first_token is None:
            first_token = now - started
        last_token = now
        chunks += 1

    try:
        with urllib.request.urlopen(_request(body), timeout=idle) as response:
            for raw in response:
                now = time.monotonic()
                if now - last_token > idle:
                    raise silent()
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
                if on_event is not None:
                    on_event(event)
                error = event.get("error")
                if error:
                    code = error.get("code") if isinstance(error, dict) else None
                    raise ModelError(
                        f"model request failed: {json.dumps(error)[:800]}",
                        code if isinstance(code, int) else None,
                    )
                identifier = event.get("id") or identifier
                if event.get("usage"):
                    usage = event["usage"]
                active = False
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_details"):
                        details.extend(delta["reasoning_details"])
                        active = True
                    thought = delta.get("reasoning") or delta.get("reasoning_content")
                    if thought:
                        reasoning.append(str(thought))
                        active = True
                    if delta.get("content"):
                        text.append(_text(delta["content"]))
                        active = True
                    if delta.get("tool_calls"):
                        active = True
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
                if active:
                    received()
    except TimeoutError:
        raise silent() from None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:800]
        raise ModelError(f"model request failed: {exc.code} {detail}", exc.code) from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise silent() from None
        raise ModelError(f"model request failed: {exc}") from None
    except (http.client.HTTPException, OSError) as exc:
        raise ModelError(f"model request failed: {exc}") from None

    output = usage.get("completion_tokens") if isinstance(usage, dict) else None
    log.info(
        "model stream: first token %s, longest gap %.1fs, %d chunks, %s output tokens",
        f"{first_token:.1f}s" if first_token is not None else "none",
        longest_gap,
        chunks,
        output if output is not None else "-",
    )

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

    class Stream:
        def __init__(self, lines):
            self.lines = lines

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def __iter__(self):
            return iter(self.lines)

    def respond(lines):
        def call(request, timeout):
            seen.append(json.loads(request.data))
            return Stream(lines)

        return call

    lines = [
        b'data: {"id":"gen1","choices":[{"delta":{"content":"{}"}}]}\n\n',
        b'data: {"id":"gen1","choices":[],"usage":{"prompt_tokens":10,'
        b'"completion_tokens":5,"total_tokens":15,"cost":0.0001,'
        b'"prompt_tokens_details":{"cached_tokens":2},'
        b'"completion_tokens_details":{"reasoning_tokens":1}}}\n\n',
        b"data: [DONE]\n\n",
    ]
    events = []
    with mock.patch("urllib.request.urlopen", respond(lines)):
        reply = ask([user("hi")], on_event=events.append)
    assert reply.text == "{}" and reply.response_id == "gen1"
    assert reply.usage == Usage(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        cached_input_tokens=2,
        reasoning_tokens=1,
        cost_usd=0.0001,
    )
    assert len(events) == 2
    assert seen[-1]["model"] == "test/model"
    assert seen[-1]["temperature"] == 0
    assert seen[-1]["stream"] is True
    assert "tools" not in seen[-1]

    with mock.patch("urllib.request.urlopen", respond(lines)):
        ask([user("look", (Blob("image/jpeg", b"img"), Blob("audio/mp4", b"aud")))])
    content = seen[-1]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "look"}
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[2] == {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(b"aud").decode(), "format": "m4a"},
    }

    tool = Tool("get_shots", "Full analysis for a batch of shots", {"type": "object"})
    tool_lines = [
        b'data: {"id":"gen2","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
        b'"function":{"name":"get_shots","arguments":"{\\"itemIds\\":"}}]}}]}\n\n',
        b'data: {"id":"gen2","choices":[{"delta":{"tool_calls":[{"index":0,'
        b'"function":{"arguments":"[\\"a\\"]}"}}]}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    with mock.patch("urllib.request.urlopen", respond(tool_lines)):
        asked = ask([user("go")], tools=(tool,), json_mode=True, session_id=17, max_tokens=123)
    assert asked.tool_calls == (ToolCall("c1", "get_shots", {"itemIds": ["a"]}),)
    assert seen[-1]["tools"][0]["function"]["name"] == "get_shots"
    assert seen[-1]["tool_choice"] == "auto"
    assert seen[-1]["response_format"] == {"type": "json_object"}
    assert seen[-1]["session_id"] == "17"
    assert seen[-1]["max_tokens"] == 123

    thought_lines = [
        b'data: {"id":"s1","choices":[{"delta":{"reasoning":"think"}}]}\n\n',
        b": OPENROUTER PROCESSING\n\n",
        b'data: {"id":"s1","choices":[{"delta":{"content":"Hel"}}]}\n\n',
        b'data: {"id":"s1","choices":[{"delta":{"content":"lo"}}]}\n\n',
        b'data: {"id":"s1","choices":[],"usage":{"prompt_tokens":3,'
        b'"completion_tokens":2,"total_tokens":5,"cost":0.0002}}\n\n',
        b"data: [DONE]\n\n",
    ]
    with mock.patch("urllib.request.urlopen", respond(thought_lines)):
        streamed = ask([user("hi")])
    assert streamed.text == "Hello"
    assert streamed.raw_message["reasoning"] == "think"
    assert streamed.usage is not None and streamed.usage.cost_usd == 0.0002

    def slowing():
        import time

        for _ in range(20):
            time.sleep(0.03)
            yield b": OPENROUTER PROCESSING\n\n"

    class SlowStream(Stream):
        def __iter__(self):
            return slowing()

    with mock.patch("urllib.request.urlopen", lambda request, timeout: SlowStream([])):
        try:
            ask([user("hi")], idle_timeout=0.08)
        except ModelError as exc:
            assert exc.transient and "no tokens" in str(exc)
        else:
            raise AssertionError("a silent stream must be cut off")

    error = urllib.error.HTTPError("https://example.test", 500, "boom", {}, io.BytesIO(b"detail"))
    with mock.patch("urllib.request.urlopen", side_effect=error):
        try:
            ask([user("hi")])
        except RuntimeError as exc:
            assert "model request failed" in str(exc) and "detail" in str(exc)
            assert isinstance(exc, ModelError) and exc.status == 500 and exc.transient
        else:
            raise AssertionError("an HTTP error must fail loudly")

    with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
        try:
            ask([user("hi")])
        except RuntimeError as exc:
            assert "model request failed" in str(exc)
            assert isinstance(exc, ModelError) and exc.status is None and exc.transient
        else:
            raise AssertionError("a dropped connection must fail loudly")

    with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("slow")):
        try:
            ask([user("hi")])
        except ModelError as exc:
            assert exc.transient and "no tokens" in str(exc)
        else:
            raise AssertionError("a silent connection must be cut off")

    with mock.patch("urllib.request.urlopen", respond([b"data: [DONE]\n\n"])):
        try:
            ask([user("hi")])
        except AnswerError as exc:
            assert str(exc) == "the model answered with nothing"
        else:
            raise AssertionError("an empty answer must fail loudly")

    print("ok")
