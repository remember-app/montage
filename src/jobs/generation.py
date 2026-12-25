"""Генерация песни: модель слушает воспоминание и пожелание, файл ложится в хранилище."""

import datetime
import logging
import pathlib
import tempfile
import time
import uuid

import psycopg

from src import config
from src.integrations import ai_sessions, charges, ffmpeg, storage
from src.integrations.ai import music
from src.prompts import music as prompts

log = logging.getLogger("jobs.generation")

DEFAULT_SECONDS = 90


def _entry(messages: list[dict], reply: music.Music | music.MusicError | None) -> dict:
    return {
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "input": {"messages": messages},
        "output": {
            "text": reply.text if reply else "",
            "toolCalls": [],
            "responseId": reply.response_id if reply else None,
        },
    }


def run(conn: psycopg.Connection, ref: uuid.UUID, level: str | None, job_id: int) -> None:
    # level не нужен: у генерации один режим, поле задачи осталось ради очереди.
    song = conn.execute(
        """
        select s.id, s.prompt, m.storage_key,
               nullif(m.meta->>'duration', '')::int,
               nullif(m.meta->>'generationProjectId', '')::uuid
        from songs s join media_items m on m.id = s.original_id
        where s.original_id = %s and s.status = 'generating'
        """,
        (ref,),
    ).fetchone()
    if song is None:
        charges.cancel(conn, job_id)
        log.info("song for media %s is gone or no longer waits for music", ref)
        return
    song_id, wish, storage_key, requested, project_id = song
    if project_id is None:
        raise RuntimeError(f"song for media {ref} has no project to generate for")
    project = conn.execute(
        """
        select p.title, p.description, p.event_start::date::text,
               (select count(*) from project_items pi
                 where pi.project_id = p.id and pi.kind = 'photo'),
               (select count(*) from project_items pi
                 where pi.project_id = p.id and pi.kind = 'video')
        from projects p where p.id = %s
        """,
        (project_id,),
    ).fetchone()
    if project is None:
        raise RuntimeError(f"project {project_id} is gone")
    title, description, event_date, photos, videos = project

    seconds = requested or DEFAULT_SECONDS
    system = prompts.system(seconds)
    brief = prompts.brief(
        title=title,
        description=description,
        event_date=event_date,
        photos=int(photos),
        videos=int(videos),
        wish=wish,
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": brief}]

    started = time.monotonic()
    try:
        reply = music.compose(system, brief)
    except music.MusicError as exc:
        ai_sessions.record(
            conn,
            session_id=None,
            operation="audio",
            status="failed",
            model=config.music_model(),
            usage=None,
            duration=int((time.monotonic() - started) * 1000),
            error=str(exc),
            entry=_entry(messages, exc),
            job_id=job_id,
        )
        raise
    elapsed = int((time.monotonic() - started) * 1000)

    still_wanted = conn.execute(
        "select 1 from songs where id = %s and status = 'generating'", (song_id,)
    ).fetchone()
    if still_wanted is None:
        charges.cancel(conn, job_id)
        log.info("song %s was removed while the music was generated", song_id)
        return

    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "song.mp3"
        path.write_bytes(reply.audio)
        measured = ffmpeg.duration(path)
        storage.upload(path, storage_key, "audio/mpeg")

    size = len(reply.audio)
    duration = measured or float(seconds)
    conn.execute(
        """
        update media_items
        set bytes = %s, meta = meta || jsonb_build_object('duration', %s)
        where id = %s
        """,
        (size, duration, ref),
    )
    conn.execute(
        "update projects set storage_used = storage_used + %s where id = %s", (size, project_id)
    )
    conn.execute(
        "update songs set status = 'ready', name = coalesce(%s, name) where id = %s",
        (prompts.title_of(reply.text), song_id),
    )
    ai_sessions.record(
        conn,
        session_id=None,
        operation="audio",
        status="ok",
        model=config.music_model(),
        usage=reply.usage,
        duration=elapsed,
        error=None,
        entry=_entry(messages, reply),
        job_id=job_id,
    )
    charges.settle(conn, job_id)
    log.info(
        "song %s generated: %.1fs, %s bytes, title %r",
        song_id,
        duration,
        size,
        prompts.title_of(reply.text),
    )


def give_up(conn: psycopg.Connection, ref: uuid.UUID) -> None:
    key = conn.execute(
        """
        select m.storage_key
        from songs s join media_items m on m.id = s.original_id
        where s.original_id = %s and s.status = 'generating'
        """,
        (ref,),
    ).fetchone()
    failed = conn.execute(
        """
        update songs set status = 'failed'
        where original_id = %s and status = 'generating'
        returning id
        """,
        (ref,),
    ).rowcount
    if not failed:
        return
    conn.execute(
        "delete from jobs where kind = 'media_analysis' and ref = %s and status = 'queued'", (ref,)
    )
    if key and key[0]:
        try:
            storage.delete(key[0])
        except Exception:
            log.exception("song generation for %s: could not remove the uploaded file", ref)
    log.error("song generation for media %s failed for good", ref)
