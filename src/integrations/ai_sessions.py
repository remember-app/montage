import datetime
import json
import logging
import time

import psycopg
from psycopg.types.json import Jsonb

from src import config
from src.integrations import ai
from src.integrations.ai import messages as ai_messages

log = logging.getLogger("integrations.ai_sessions")

PROVIDER = "openrouter"
TOKEN_KEYS = ("inputTokens", "outputTokens", "totalTokens", "cachedTokens", "reasoningTokens")
ATTEMPTS = 3
RETRY_DELAY_SECONDS = 5


def _tokens(usage: ai.Usage | None) -> dict:
    return {
        "inputTokens": usage.input_tokens if usage else None,
        "outputTokens": usage.output_tokens if usage else None,
        "totalTokens": usage.total_tokens if usage else None,
        "cachedTokens": usage.cached_input_tokens if usage else None,
        "reasoningTokens": usage.reasoning_tokens if usage else None,
    }


def _sum(first, second):
    if first is None:
        return second
    if second is None:
        return first
    return first + second


def _usage(usage: ai.Usage | None, duration: int) -> dict:
    return {
        "tokens": _tokens(usage),
        "duration": duration,
        "costUsd": usage.cost_usd if usage else None,
    }


def _merged(previous: dict, usage: ai.Usage | None, duration: int) -> dict:
    current = _usage(usage, duration)
    previous_tokens = previous.get("tokens") or {}
    return {
        "tokens": {
            key: _sum(previous_tokens.get(key), current["tokens"].get(key)) for key in TOKEN_KEYS
        },
        "duration": _sum(previous.get("duration"), current["duration"]),
        "costUsd": _sum(previous.get("costUsd"), current["costUsd"]),
    }


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _blob_types(content) -> list[str]:
    if not isinstance(content, list):
        return []
    found = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url") or ""
            found.append(url[5:].split(";", 1)[0] if url.startswith("data:") else "image")
        elif part.get("type") == "video_url":
            url = (part.get("video_url") or {}).get("url") or ""
            found.append(url[5:].split(";", 1)[0] if url.startswith("data:") else "video")
        elif part.get("type") == "input_audio":
            fmt = (part.get("input_audio") or {}).get("format") or "audio"
            found.append(f"audio/{fmt}")
    return found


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


def _calls_of(message: dict) -> list[dict]:
    calls = []
    for entry in message.get("tool_calls") or []:
        function = entry.get("function") or {}
        calls.append(
            {
                "id": entry.get("id"),
                "name": function.get("name"),
                "arguments": _arguments(function.get("arguments")),
            }
        )
    return calls


def _message_summary(message: dict) -> dict:
    return {
        "role": message.get("role") or "",
        "text": _text_of(message.get("content")),
        "blobs": _blob_types(message.get("content")),
        "toolCallId": message.get("tool_call_id"),
        "toolCalls": _calls_of(message),
    }


def _entry(messages: list[dict], reply: ai.Reply | None) -> dict:
    return {
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "input": {"messages": [_message_summary(message) for message in messages]},
        "output": {
            "text": reply.text if reply else "",
            "toolCalls": [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in (reply.tool_calls if reply else ())
            ],
            "responseId": reply.response_id if reply else None,
        },
    }


def record(
    conn: psycopg.Connection,
    *,
    session_id: int | None,
    operation: str,
    status: str,
    model: str,
    usage: ai.Usage | None,
    duration: int,
    error: str | None,
    entry: dict,
    job_id: int,
) -> int:
    if session_id is None:
        row = conn.execute(
            """
            insert into ai_sessions
                (job_id, operation, provider, model, status, usage, error, transcript)
            values (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            returning id
            """,
            (
                job_id,
                operation,
                PROVIDER,
                model,
                status,
                Jsonb(_usage(usage, duration)),
                error[:500] if error else None,
                Jsonb([entry]),
            ),
        ).fetchone()
        if row is None:
            raise RuntimeError("the ai session was not created")
        return int(row[0])

    previous = conn.execute("select usage from ai_sessions where id = %s", (session_id,)).fetchone()
    if previous is None:
        raise RuntimeError(f"ai session {session_id} is gone")
    row = conn.execute(
        """
        update ai_sessions
        set status = %s,
            error = %s,
            usage = %s,
            transcript = coalesce(transcript, '[]'::jsonb) || %s::jsonb,
            updated_at = now()
        where id = %s
        returning id
        """,
        (
            status,
            error[:500] if error else None,
            Jsonb(_merged(previous[0] or {}, usage, duration)),
            Jsonb([entry]),
            session_id,
        ),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"ai session {session_id} is gone")
    return int(row[0])


def _json(reply: ai.Reply) -> dict:
    try:
        parsed = json.loads(reply.text)
    except ValueError:
        raise ai.AnswerError(
            f"the model did not answer with JSON: {reply.text[:500]}", reply.usage
        ) from None
    if not isinstance(parsed, dict):
        raise ai.AnswerError(
            f"the model answered with {type(parsed).__name__}, not an object", reply.usage
        )
    return parsed


def turn(
    conn: psycopg.Connection,
    *,
    operation: str,
    messages: list[dict],
    tools: tuple[ai.Tool, ...] = (),
    session_id: int | None = None,
    cache_id: str | int | None = None,
    max_tokens: int | None = None,
    json_mode: bool = False,
    temperature: float = 0.0,
    job_id: int,
) -> tuple[ai.Reply, int]:
    started = time.monotonic()
    model = config.openrouter_model()

    def failed(exc: RuntimeError) -> None:
        record(
            conn,
            session_id=session_id,
            operation=operation,
            status="failed",
            model=model,
            usage=getattr(exc, "usage", None),
            duration=int((time.monotonic() - started) * 1000),
            error=str(exc),
            entry=_entry(messages, None),
            job_id=job_id,
        )

    attempt = 0
    while True:
        attempt += 1
        try:
            reply = ai.ask(
                messages,
                tools=tools,
                session_id=cache_id,
                max_tokens=max_tokens,
                json_mode=json_mode,
                temperature=temperature,
            )
            break
        except ai.ModelError as exc:
            if not exc.transient or attempt >= ATTEMPTS:
                failed(exc)
                raise
            delay = RETRY_DELAY_SECONDS * 2 ** (attempt - 1)
            log.warning(
                "model request failed (attempt %s/%s), retrying in %ss: %s",
                attempt,
                ATTEMPTS,
                delay,
                exc,
            )
            time.sleep(delay)
        except RuntimeError as exc:
            failed(exc)
            raise
    session = record(
        conn,
        session_id=session_id,
        operation=operation,
        status="ok",
        model=model,
        usage=reply.usage,
        duration=int((time.monotonic() - started) * 1000),
        error=None,
        entry=_entry(messages, reply),
        job_id=job_id,
    )
    return reply, session


def as_json(
    conn: psycopg.Connection,
    *,
    operation: str,
    instruction: str,
    prompt: str,
    blobs: tuple[ai.Blob, ...] = (),
    job_id: int,
    cache_id: str | int | None = None,
    max_tokens: int | None = None,
) -> dict:
    messages = [ai_messages.system(instruction), ai_messages.user(prompt, blobs)]
    reply, _ = turn(
        conn,
        operation=operation,
        messages=messages,
        json_mode=True,
        cache_id=cache_id,
        max_tokens=max_tokens,
        job_id=job_id,
    )
    return _json(reply)


if __name__ == "__main__":

    class Conn:
        def execute(self, *_):
            return self

        def fetchone(self):
            return ({"tokens": {"inputTokens": 10, "outputTokens": 5}, "duration": 5},)

    merged = _merged(
        {"tokens": {"inputTokens": 10}, "duration": 5, "costUsd": 0.2},
        ai.Usage(input_tokens=10, output_tokens=5, cost_usd=0.3),
        7,
    )
    assert merged["tokens"]["inputTokens"] == 20
    assert merged["duration"] == 12
    assert merged["costUsd"] == 0.5

    used = _usage(ai.Usage(input_tokens=1, cost_usd=0.25), 4)
    assert used["tokens"]["inputTokens"] == 1
    assert used["costUsd"] == 0.25
    assert _usage(None, 4)["costUsd"] is None

    entry = _entry(
        [
            ai_messages.system("be brief"),
            ai_messages.user(
                "look",
                (
                    ai.Blob("image/jpeg", b"x"),
                    ai.Blob("video/mp4", b"z"),
                    ai.Blob("audio/mp4", b"y"),
                ),
            ),
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
        ai.Reply("done", ai.Usage(cost_usd=0.1), "gen1"),
    )
    assert entry["input"]["messages"][0] == {
        "role": "system",
        "text": "be brief",
        "blobs": [],
        "toolCallId": None,
        "toolCalls": [],
    }
    assert entry["input"]["messages"][1]["blobs"] == ["image/jpeg", "video/mp4", "audio/m4a"]
    assert entry["input"]["messages"][2]["toolCallId"] == "c1"
    assert entry["output"]["responseId"] == "gen1"

    class SessionConn:
        def __init__(self):
            self.sql = ""
            self.args = ()

        def execute(self, sql, args=()):
            self.sql = sql
            self.args = args
            return self

        def fetchone(self):
            return (1,)

    original_ask, original_sleep = ai.ask, time.sleep
    attempts = []
    reply = ai.Reply("done", ai.Usage(cost_usd=0.1), "gen2")

    def flaky(*args, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise ai.ModelError("model request failed: 504", 504)
        return reply

    try:
        ai.ask = flaky
        time.sleep = lambda _: None
        conn = SessionConn()
        answer, session = turn(conn, operation="text", messages=[], job_id=7)
        assert answer is reply and session == 1 and len(attempts) == 3
        assert "insert into ai_sessions" in conn.sql and conn.args[4] == "ok"

        attempts.clear()

        def refused(*args, **kwargs):
            attempts.append(1)
            raise ai.ModelError("model request failed: 400 bad", 400)

        ai.ask = refused
        conn = SessionConn()
        try:
            turn(conn, operation="text", messages=[], job_id=7)
        except ai.ModelError:
            pass
        else:
            raise AssertionError("a non-transient error must not be retried")
        assert len(attempts) == 1 and conn.args[4] == "failed"
    finally:
        ai.ask, time.sleep = original_ask, original_sleep
    print("ok")
