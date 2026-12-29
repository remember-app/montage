"""Сессия монтажёра: превращает замысел режиссёра в монтажный лист."""

import logging
import uuid

import psycopg

from src.harness import context as harness_context
from src.harness import policies, session
from src.harness.tools import plan_update, registry
from src.harness.tools.context import make as make_tool_context
from src.integrations.ai import messages as ai_messages
from src.jobs import timing
from src.movie import preparation
from src.prompts.harness import editing as prompt

log = logging.getLogger("harness.editing")


def run(conn: psycopg.Connection, montage_id: uuid.UUID, level: str, job_id: int) -> None:
    timing.start(conn, montage_id, "storyboard")
    order = preparation.load(conn, montage_id)
    policy = policies.get(level, len(order.shots))
    brief = _brief(conn, montage_id)
    built = harness_context.build(conn, montage_id, policy, order)
    tools_context = make_tool_context(conn, montage_id, job_id, policy, built.order, role="editor")
    tools_context.brief = brief
    tools_context.finish = plan_update.finish
    specs = registry.specs(tools_context, prompt.TOOLS)
    messages = [
        ai_messages.system(prompt.SYSTEM),
        ai_messages.user(prompt.render(built.data, brief, policy, built.order.advance_settings)),
    ]
    summary = session.run(
        conn,
        job_id,
        policy,
        messages=messages,
        specs=specs,
        context=tools_context,
        finish_hint="When the edit plan is complete, call done with a short summary. If done "
        "returns errors, fix them and call done again.",
    )
    timing.finish(conn, montage_id, "storyboard")
    log.info(
        "montage %s edited by the agent: %d shots",
        montage_id,
        len([command for command in tools_context.plan_draft if command.get("type") == "shot"]),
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
    expected = {"story": "arc", "moments": [{"itemId": "a"}]}
    assert _brief(Conn(expected), "montage") == expected
    try:
        _brief(Conn(None), "montage")
    except RuntimeError as exc:
        assert "no director's brief" in str(exc)
    else:
        raise AssertionError("a montage without a brief must be refused")
    context = make(Conn(None), "montage", 0, policies.LOW, Order({}, {}, [shot], []), role="editor")
    assert tuple(registry.specs(context, prompt.TOOLS)) == prompt.TOOLS
    print("ok")
