"""Сессия режиссёра: выбирает материал и отдаёт замысел."""

import json
import logging
import uuid

import psycopg

from src.harness import context as harness_context
from src.harness import policies, session
from src.harness.tools import brief_update, registry
from src.harness.tools.context import make as make_tool_context
from src.integrations.ai import messages as ai_messages
from src.jobs import timing
from src.movie import preparation
from src.prompts.harness import directing

log = logging.getLogger("harness.director")


def run(conn: psycopg.Connection, montage_id: uuid.UUID, level: str, job_id: int) -> None:
    timing.start(conn, montage_id, "material")
    order = preparation.load(conn, montage_id)
    policy = policies.get(level, len(order.shots))
    built = harness_context.build(conn, montage_id, policy, order)
    tools_context = make_tool_context(conn, montage_id, job_id, policy, built.order)
    tools_context.finish = brief_update.finish
    specs = registry.specs(tools_context, directing.TOOLS)
    messages = [
        ai_messages.system(directing.SYSTEM),
        ai_messages.user(directing.render(built.data, policy)),
    ]
    summary = session.run(
        conn,
        job_id,
        policy,
        messages=messages,
        specs=specs,
        context=tools_context,
        finish_hint="When the brief is complete, call done with a short summary. If done "
        "returns errors, fix them and call done again.",
    )
    brief = tools_context.brief
    assert brief is not None
    timing.finish(conn, montage_id, "material")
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
        "a",
        "media-a",
        "video",
        None,
        None,
        10.0,
        1080,
        1920,
        None,
        None,
        "0000000000000000",
        "original",
        [],
    )
    context = make(Conn(), "montage", 0, policies.LOW, Order({}, {}, [shot], []))
    assert tuple(registry.specs(context, directing.TOOLS)) == directing.TOOLS
    conn = Conn()
    brief = {"story": "arc", "moments": [{"itemId": "a"}, {"itemId": "a"}]}
    _journal(conn, "montage", "", brief)
    assert conn.args[0] == "The brief is ready."
    assert json.loads(conn.args[1]) == ["a"]
    print("ok")
