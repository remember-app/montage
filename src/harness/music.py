"""Сессия звукорежиссёра: раскладывает музыку по готовой картинке."""

import json
import logging
import uuid

import psycopg

from src.harness import context as harness_context
from src.harness import policies, session
from src.harness.tools import music_update, registry
from src.harness.tools.context import make as make_tool_context
from src.integrations.ai import messages as ai_messages
from src.jobs import timing
from src.movie import preparation
from src.prompts.harness import music as prompt

log = logging.getLogger("harness.music")


def run(conn: psycopg.Connection, montage_id: uuid.UUID, level: str, job_id: int) -> None:
    timing.start(conn, montage_id, "music")
    order = preparation.load(conn, montage_id)
    policy = policies.get(level, len(order.shots))
    built = harness_context.build(conn, montage_id, policy, order)
    brief = _brief(conn, montage_id)
    plan = _plan(conn, montage_id)
    if not built.order.music:
        _save(conn, montage_id, [])
        _journal(
            conn, montage_id, "No songs were chosen for this movie, so the soundtrack is empty.", []
        )
        timing.finish(conn, montage_id, "music")
        log.info("montage %s music: no songs to place", montage_id)
        return
    tools_context = make_tool_context(conn, montage_id, job_id, policy, built.order, role="music")
    tools_context.brief = brief
    tools_context.finish = music_update.finish
    specs = registry.specs(tools_context, prompt.TOOLS)
    messages = [
        ai_messages.system(prompt.SYSTEM),
        ai_messages.user(
            prompt.render(built.data, brief, plan, policy, built.order.advance_settings)
        ),
    ]
    summary = session.run(
        conn,
        job_id,
        policy,
        messages=messages,
        specs=specs,
        context=tools_context,
        finish_hint="When the music plan is complete, call done with a short summary. If done "
        "returns errors, fix them and call done again.",
    )
    timing.finish(conn, montage_id, "music")
    cues = list(tools_context.music_draft)
    _journal(
        conn,
        montage_id,
        summary,
        [str(cue.get("mediaId")) for cue in cues if isinstance(cue, dict)],
    )
    log.info(
        "montage %s music: %s cues over %s songs", montage_id, len(cues), len(built.order.music)
    )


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


def _plan(conn: psycopg.Connection, montage_id: uuid.UUID) -> list[dict]:
    row = conn.execute(
        "select manifest -> 'editingParams' -> 'commands' from montages where id = %s",
        (montage_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"montage {montage_id} is gone")
    commands = row[0] if isinstance(row[0], list) else []
    shots = [
        command
        for command in commands
        if isinstance(command, dict) and command.get("type") == "shot"
    ]
    if not shots:
        raise RuntimeError(f"montage {montage_id} has no shot plan for the music stage")
    return shots


def _save(conn: psycopg.Connection, montage_id: uuid.UUID, cues: list[dict]) -> None:
    landed = conn.execute(
        """
        update montages
        set manifest = jsonb_set(
                coalesce(manifest, '{}'::jsonb), '{musicParams}',
                jsonb_build_object('cues', %s::jsonb, 'versions', '[]'::jsonb)
            )
        where id = %s
        """,
        (json.dumps(cues), montage_id),
    ).rowcount
    if not landed:
        raise RuntimeError(f"montage {montage_id} went away while saving the music plan")


def _journal(
    conn: psycopg.Connection, montage_id: uuid.UUID, summary: str, used: list[str]
) -> None:
    songs: list[str] = []
    for media_id in used:
        if media_id not in songs:
            songs.append(media_id)
    text = (summary or "").strip() or "The music plan is ready."
    conn.execute(
        """
        update montages
        set journal = jsonb_set(
                coalesce(journal, '{}'::jsonb), '{music}',
                jsonb_build_object('text', %s::text, 'usedSongIds', %s::jsonb)
            )
        where id = %s
        """,
        (text, json.dumps(songs), montage_id),
    )


if __name__ == "__main__":
    from src.harness.tools.context import make
    from src.movie.preparation import Order, ShotRow

    class Result:
        rowcount = 1

    class Conn:
        def __init__(self):
            self.args = None
            self.rows = []

        def execute(self, sql, args):
            self.args = args
            self.rows.append((sql, args))
            return Result()

        def fetchone(self):
            return None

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
    context = make(Conn(), "montage", 0, policies.LOW, Order({}, {}, [shot], []), role="music")
    assert tuple(registry.specs(context, prompt.TOOLS)) == prompt.TOOLS
    conn = Conn()
    _journal(conn, "montage", "", ["song-1", "song-1", "song-2"])
    assert conn.args[0] == "The music plan is ready."
    assert json.loads(conn.args[1]) == ["song-1", "song-2"]
    print("ok")
