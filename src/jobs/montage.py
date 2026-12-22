import json
import logging
import uuid

import psycopg

from src.harness import director
from src.harness import editing as editor_agent
from src.harness import music as music_agent
from src.integrations import charges
from src.movie import advance, editor, notify, preparation, rhythm, speech

log = logging.getLogger("jobs.montage")


def _manifest(conn: psycopg.Connection, ref: uuid.UUID) -> dict:
    row = conn.execute("select manifest from montages where id = %s", (ref,)).fetchone()
    return (row[0] if row else None) or {}


def _journal(conn: psycopg.Connection, ref: uuid.UUID, settings: dict, resolved: dict) -> None:
    provided = settings.get("advanceSettings")
    source = (
        "template"
        if settings.get("templateId") is not None and provided is not None
        else "defaults"
    )
    conn.execute(
        """
        update montages
        set journal = jsonb_set(
                coalesce(journal, '{}'::jsonb), '{preparation}',
                jsonb_build_object(
                    'source', %s::text,
                    'provided', %s::jsonb,
                    'resolved', %s::jsonb
                ),
                true
            )
        where id = %s
        """,
        (source, json.dumps(provided), json.dumps(resolved), ref),
    )


def run(conn: psycopg.Connection, ref: uuid.UUID, level: str | None, job_id: int) -> None:
    row = conn.execute("select status, manifest from montages where id = %s", (ref,)).fetchone()
    if row is None:
        log.info("montage %s is gone, nothing to assemble", ref)
        return
    status, manifest = row
    if status == "done":
        charges.settle(conn, job_id)
        log.info("montage %s is ready already, nothing to assemble", ref)
        return
    manifest = manifest or {}
    settings = manifest.get("preparationConfig") or {}
    advance_settings = advance.resolve(settings.get("advanceSettings"))
    _journal(conn, ref, settings, advance_settings)
    log.info("montage %s advance settings: %s", ref, advance_settings)
    level = level or preparation.level(settings)
    conn.execute("update montages set status = 'processing', error = null where id = %s", (ref,))
    log.info("montage %s level: %s", ref, level)

    if not manifest.get("brief"):
        director.run(conn, ref, level, job_id)
        manifest = _manifest(conn, ref)

    if not ((manifest.get("editingParams") or {}).get("commands")):
        editor_agent.run(conn, ref, level, job_id)
        manifest = _manifest(conn, ref)

    if manifest.get("musicParams") is None:
        music_agent.run(conn, ref, level, job_id)
        manifest = _manifest(conn, ref)

    editing = manifest.get("editingParams") or {}
    shots = [
        command
        for command in editing.get("commands") or []
        if isinstance(command, dict) and command.get("type") == "shot"
    ]
    cues = (manifest.get("musicParams") or {}).get("cues") or []
    commands = [*shots, *cues]
    if not commands:
        raise RuntimeError("montage has no editing plan")
    if not editing.get("speech"):
        commands = speech.apply(conn, ref, commands, advance_settings)
    if not editing.get("rhythm"):
        commands = rhythm.apply(conn, ref, commands, advance_settings)

    editor.render(conn, ref, commands)
    charges.settle(conn, job_id)


def give_up(conn: psycopg.Connection, ref: uuid.UUID) -> None:
    row = conn.execute(
        "select error from jobs where kind = 'montage' and ref = %s order by id desc limit 1",
        (ref,),
    ).fetchone()
    error = (row[0] if row and row[0] else "montage failed")[:2000]
    conn.execute(
        "update montages set status = 'failed', error = %s where id = %s and status <> 'done'",
        (error, ref),
    )
    notify.failed(ref, error)
    log.error("montage %s failed for good: %s", ref, error)
