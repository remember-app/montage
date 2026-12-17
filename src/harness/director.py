"""Сессия режиссёра: выбирает материал и отдаёт замысел."""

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
from src.prompts.harness import directing

log = logging.getLogger("harness.director")

TEMPERATURE = 1.0


def run(conn: psycopg.Connection, montage_id: uuid.UUID, level: str, job_id: int) -> None:
    policy = policies.get(level)
    built = harness_context.build(conn, montage_id, policy)
    tools_context = make_tool_context(conn, montage_id, job_id, policy, built.order)
    specs = registry.specs(tools_context, directing.TOOLS)
    tools = tuple(spec[0] for spec in specs.values())
    history = [
        ai_messages.system(directing.SYSTEM),
        ai_messages.user(directing.render(built.data, policy)),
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

    def send(reply: ai.Reply, results: tuple, prompt: str) -> ai.Reply:
        nonlocal session_id
        history.append(ai_messages.assistant(reply))
        for call, result in results:
            history.extend(ai_messages.tool_messages(call, result))
        if prompt:
            history.append(ai_messages.user(prompt))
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
        if tools_context.brief is not None:
            return None
        return "The brief is missing. Call brief_set with the complete brief before finishing."

    summary = loop.run(
        policy.max_turns,
        policy.max_tool_calls,
        first,
        send,
        execute,
        ready,
        "Call brief_set now with the best complete brief you can; do not call anything else.",
    )
    brief = tools_context.brief
    assert brief is not None
    _journal(conn, montage_id, summary, brief)
    log.info("montage %s directed: %s moments", montage_id, len(brief["moments"]))


def _journal(conn: psycopg.Connection, montage_id: uuid.UUID, summary: str, brief: dict) -> None:
    used: list[str] = []
    for moment in brief["moments"]:
        item_id = str(moment.get("itemId"))
        if item_id not in used:
            used.append(item_id)
    text = (summary or "").strip() or "The brief is ready."
    conn.execute(
        """
        update montages
        set journal = jsonb_set(
                coalesce(journal, '{}'::jsonb), '{directing}',
                jsonb_build_object('text', %s::text, 'usedItemIds', %s::jsonb)
            )
        where id = %s
        """,
        (text, json.dumps(used), montage_id),
    )


if __name__ == "__main__":
    from src.harness.tools.context import make
    from src.movie.preparation import Order, ShotRow

    class Result:
        rowcount = 1

    class Conn:
        def __init__(self):
            self.args = None

        def execute(self, _sql, args):
            self.args = args
            return Result()

    shot = ShotRow(
        "a", "media-a", "video", None, None, 10.0, 1080, 1920,
        None, None, "0000000000000000", "original", [],
    )
    context = make(Conn(), "montage", 0, policies.LOW, Order({}, {}, [shot], []))
    assert tuple(registry.specs(context, directing.TOOLS)) == directing.TOOLS
    assert tuple(registry.specs(context)) == policies.LOW.tools
    conn = Conn()
    brief = {"story": "arc", "moments": [{"itemId": "a"}, {"itemId": "a"}]}
    _journal(conn, "montage", "", brief)
    assert conn.args[0] == "The brief is ready."
    assert json.loads(conn.args[1]) == ["a"]
    print("ok")
