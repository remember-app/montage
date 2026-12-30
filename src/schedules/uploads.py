import logging

import psycopg

from src import config
from src.integrations import storage

log = logging.getLogger("schedules.uploads")


def cleanup(conn: psycopg.Connection) -> int:
    rows = conn.execute(
        """
        select id, storage_key, multipart_id, status
        from uploads
        where (
            status in ('pending', 'uploading')
            or (status = 'failed' and failure->>'code' = 'insufficient_storage')
          )
          and updated_at < now() - make_interval(secs => %s)
        """,
        (config.upload_stale_seconds(),),
    ).fetchall()
    for upload_id, key, multipart_id, status in rows:
        try:
            if status == 'failed':
                storage.delete(key)
            elif multipart_id:
                storage.abort_multipart(key, multipart_id)
        except Exception:
            log.exception("upload %s: could not release storage", upload_id)
        conn.execute(
            """
            update uploads
            set status = 'failed',
                failure = jsonb_build_object('code', 'expired', 'message', 'upload expired'),
                updated_at = now()
            where id = %s
              and (
                status in ('pending', 'uploading')
                or (status = 'failed' and failure->>'code' = 'insufficient_storage')
              )
            """,
            (upload_id,),
        )
    if rows:
        log.info("closed %s abandoned uploads", len(rows))
    return len(rows)


def purge_duplicates(conn: psycopg.Connection) -> int:
    rows = conn.execute(
        """
        select id, project_id, uploaded_by, (file->>'bytes')::bigint
        from uploads
        where status = 'duplicate'
          and updated_at < now() - make_interval(secs => %s)
        """,
        (config.duplicate_stale_seconds(),),
    ).fetchall()
    purged = 0
    for upload_id, project_id, user_id, size in rows:
        keys: list[str] = []
        with conn.transaction():
            # Загрузку могли принять, пока планировщик добирался до неё.
            deleted = conn.execute(
                "delete from uploads where id = %s and status = 'duplicate' returning media_id",
                (upload_id,),
            ).fetchone()
            if deleted is None:
                continue
            media_id = deleted[0]
            if media_id is not None:
                keys = [
                    key
                    for (key,) in conn.execute(
                        "select storage_key from media_items where id = %s", (media_id,)
                    ).fetchall()
                ]
                conn.execute("delete from media_items where id = %s", (media_id,))
            if project_id is not None:
                conn.execute(
                    "update projects set storage_used = greatest(0, storage_used - %s) where id = %s",
                    (size, project_id),
                )
            else:
                conn.execute(
                    "update users set storage_used = greatest(0, storage_used - %s) where id = %s",
                    (size, user_id),
                )
        for key in keys:
            storage.delete(key)
        purged += 1
    if purged:
        log.info("removed %s duplicate uploads", purged)
    return purged
