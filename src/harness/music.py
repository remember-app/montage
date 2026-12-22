"""Сессия звукорежиссёра: раскладывает музыку по готовой картинке."""

import json
import logging
import uuid

import psycopg

from src.harness import context as harness_context
from src.harness import policies, session
from src.harness.tools import registry
from src.harness.tools.context import make as make_tool_context
from src.integrations.ai import messages as ai_messages
from src.prompts.harness import music as prompt

log = logging.getLogger("harness.music")


def run(conn: psycopg.Connection, montage_id: uuid.UUID, level: str, job_id: int) -> None:
    policy = policies.get(level)
    built = harness_context.build(conn, montage_id, policy)
    brief = _brief(conn, montage_id)
    plan = _plan(conn, montage_id)
    if not built.order.music:
        _save(conn, montage_id, [])
        _journal(
            conn,
            montage_id,
            "No songs were chosen for this movie, so the soundtrack is empty.",
            [],
        )
        log.info("montage %s music: no songs to place", montage_id)
        return
    tools_context = make_tool_context(
        conn, montage_id, job_id, policy, built.order, role="music"
    )
    tools_context.brief = brief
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
        ready=lambda: (
            None
            if tools_context.versions
            else "The music plan is missing. Call music_set with the complete music plan before "
            "finishing."
        ),
        finish_hint="Call music_set now with the best complete music plan you can; do not call "
        "anything else.",
    )
    cues = tools_context.versions[-1] if tools_context.versions else []
    _journal(
        conn,
        montage_id,
        summary,
        [str(cue.get("mediaId")) for cue in cues if isinstance(cue, dict)],
    )
    log.info(
        "montage %s music: %s cues over %s songs",
        montage_id,
        len(cues),
        len(built.order.music),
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
    conn: psycopg.Connection,
    montage_id: uuid.UUID,
    summary: str,
    used: list[str],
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
        "a", "media-a", "video", None, None, 10.0, 1080, 1920,
        None, None, "0000000000000000", "original", [],
    )
    context = make(
        Conn(), "montage", 0, policies.LOW, Order({}, {}, [shot], []), role="music"
    )
    assert tuple(registry.specs(context, prompt.TOOLS)) == prompt.TOOLS
    conn = Conn()
    _journal(conn, "montage", "", ["song-1", "song-1", "song-2"])
    assert conn.args[0] == "The music plan is ready."
    assert json.loads(conn.args[1]) == ["song-1", "song-2"]
    print("ok")
