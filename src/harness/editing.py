"""Сессия монтажёра: превращает замысел режиссёра в монтажный лист."""

import json
import logging
import uuid

import psycopg

from src import config
from src.harness import context as harness_context
from src.harness import loop, policies
from src.harness.tools import registry
from src.harness.tools.context import make as make_tool_context
from src.integrations import ai, ai_sessions
from src.integrations.ai import messages as ai_messages
from src.prompts.harness import editing as prompt

log = logging.getLogger("harness.editing")

TEMPERATURE = 1.0


def run(conn: psycopg.Connection, montage_id: uuid.UUID, level: str, job_id: int) -> None:
    policy = policies.get(level)
    brief = _brief(conn, montage_id)
    built = harness_context.build(conn, montage_id, policy)
    tools_context = make_tool_context(
        conn, montage_id, job_id, policy, built.order, role="editor"
    )
    tools_context.brief = brief
    specs = registry.specs(tools_context, prompt.TOOLS)
    tools = tuple(spec[0] for spec in specs.values())
    history = [
        ai_messages.system(prompt.SYSTEM),
        ai_messages.user(prompt.render(built.data, brief, policy, built.order.advance_settings)),
    ]
    first, session_id = ai_sessions.turn(
        conn,
        operation="text",
        messages=history,
        tools=tools,
        stream=config.ai_stream(),
        cache_id=job_id,
        temperature=TEMPERATURE,
        job_id=job_id,
    )

    def send(reply: ai.Reply, results: tuple, message: str) -> ai.Reply:
        nonlocal session_id
        history.append(ai_messages.assistant(reply))
        for call, result in results:
            history.extend(ai_messages.tool_messages(call, result))
        if message:
            history.append(ai_messages.user(message))
        reply, session_id = ai_sessions.turn(
            conn,
            operation="text",
            messages=history,
            tools=tools,
            session_id=session_id,
            stream=config.ai_stream(),
            cache_id=job_id,
            temperature=TEMPERATURE,
            job_id=job_id,
        )
        return reply

    def execute(call: ai.ToolCall) -> ai.ToolResult:
        spec = specs.get(call.name)
        if spec is None:
            return ai.ToolResult(
                call.id,
                json.dumps({"ok": False, "error": f"unknown tool {call.name}"}),
                is_error=True,
                name=call.name,
            )
        return spec[1](tools_context, call)

    def ready() -> str | None:
        if tools_context.versions:
            return None
        return "The edit plan is missing. Call plan_update with the complete plan before finishing."

    summary = loop.run(
        policy.max_turns,
        policy.max_tool_calls,
        first,
        send,
        execute,
        ready,
        "Call plan_update now with the best complete plan you can; do not call anything else.",
    )
    log.info(
        "montage %s edited by the agent: %s plan versions, %d shots",
        montage_id,
        len(tools_context.versions),
        len(
            [
                command
                for command in tools_context.versions[-1]
                if command.get("type") == "shot"
            ]
        ),
    )
    if summary.strip():
        log.info("montage %s editor note: %s", montage_id, summary.strip()[:500])


def _brief(conn: psycopg.Connection, montage_id: uuid.UUID) -> dict:
    row = conn.execute(
        "select manifest -> 'brief' from montages where id = %s", (montage_id,)
    ).fetchone()
    if row is None:
        raise RuntimeError(f"montage {montage_id} is gone")
    brief = row[0]
    if not isinstance(brief, dict):
        raise RuntimeError(f"montage {montage_id} has no director's brief")
    return brief


if __name__ == "__main__":
    from src.harness.tools.context import make
    from src.movie.preparation import Order, ShotRow

    class Row:
        def __init__(self, value):
            self.value = value

        def fetchone(self):
            return (self.value,)

    class Conn:
        def __init__(self, brief):
            self.brief = brief

        def execute(self, _sql, _args):
            return Row(self.brief)

    shot = ShotRow(
        "a", "media-a", "video", None, None, 10.0, 1080, 1920,
        None, None, "0000000000000000", "original", [],
    )
    expected = {"story": "arc", "moments": [{"itemId": "a"}]}
    assert _brief(Conn(expected), "montage") == expected
    try:
        _brief(Conn(None), "montage")
    except RuntimeError as exc:
        assert "no director's brief" in str(exc)
    else:
        raise AssertionError("a montage without a brief must be refused")
    context = make(
        Conn(None), "montage", 0, policies.LOW, Order({}, {}, [shot], []), role="editor"
    )
    assert tuple(registry.specs(context, prompt.TOOLS)) == prompt.TOOLS
    print("ok")
