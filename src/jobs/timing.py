"""Замеры времени этапов монтажа в journal.timing."""

import datetime
import uuid

import psycopg

STAGES = ("analysis", "material", "storyboard", "music", "render")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def start(
    conn: psycopg.Connection, montage_id: uuid.UUID, stage: str, at: str | None = None
) -> None:
    conn.execute(
        """
        update montages
        set journal = coalesce(journal, '{}'::jsonb) ||
            jsonb_build_object(
                'timing',
                coalesce(journal->'timing', '{}'::jsonb) ||
                    jsonb_build_object(%s::text, jsonb_build_object('startedAt', %s::text))
            )
        where id = %s
        """,
        (stage, at or _now(), montage_id),
    )


def finish(
    conn: psycopg.Connection, montage_id: uuid.UUID, stage: str, at: str | None = None
) -> None:
    conn.execute(
        """
        update montages
        set journal = coalesce(journal, '{}'::jsonb) ||
            jsonb_build_object(
                'timing',
                coalesce(journal->'timing', '{}'::jsonb) ||
                    jsonb_build_object(
                        %s::text,
                        coalesce(journal->'timing'->%s::text, '{}'::jsonb) ||
                            jsonb_build_object('finishedAt', %s::text)
                    )
            )
        where id = %s
        """,
        (stage, stage, at or _now(), montage_id),
    )


def begin_analysis(conn: psycopg.Connection, montage_id: uuid.UUID, created_at) -> None:
    row = conn.execute(
        "select journal -> 'timing' -> 'analysis' from montages where id = %s", (montage_id,)
    ).fetchone()
    if row and row[0]:
        return
    started = created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at)
    start(conn, montage_id, "analysis", at=started)
    finish(conn, montage_id, "analysis")
