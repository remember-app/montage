import json
import logging
import uuid

import psycopg

from src.harness import director
from src.harness import editing as editor_agent
from src.harness import music as music_agent
from src.integrations import charges, storage
from src.jobs import timing
from src.movie import advance, editor, notify, preparation, rhythm, speech

log = logging.getLogger("jobs.montage")


def _manifest(conn: psycopg.Connection, ref: uuid.UUID) -> dict:
    row = conn.execute("select manifest from montages where id = %s", (ref,)).fetchone()
    return (row[0] if row else None) or {}


def _uuids(values) -> list[uuid.UUID]:
    result = []
    for value in values or []:
        try:
            result.append(uuid.UUID(str(value)))
        except (TypeError, ValueError):
            continue
    return result


def _present_items(conn: psycopg.Connection, ids) -> set[str]:
    found = _uuids(ids)
    if not found:
        return set()
    rows = conn.execute(
        """
        select pi.id
        from project_items pi join media_items m on m.id = pi.original_id
        where pi.id = any(%s)
        """,
        (found,),
    ).fetchall()
    return {str(row[0]) for row in rows}


def _present_songs(conn: psycopg.Connection, ids) -> set[str]:
    found = _uuids(ids)
    if not found:
        return set()
    rows = conn.execute(
        """
        select s.original_id
        from songs s join media_items m on m.id = s.original_id
        where s.original_id = any(%s)
        """,
        (found,),
    ).fetchall()
    return {str(row[0]) for row in rows}


def _stale_stages(brief, commands, cues, items: set[str], songs: set[str]):
    """Ключи manifest и этапы журнала, чьи сохранённые результаты опираются на пропавшее."""
    brief_gone = isinstance(brief, dict) and any(
        isinstance(one, dict) and str(one.get("itemId")) not in items
        for one in brief.get("moments") or []
    )
    plan_gone = isinstance(commands, list) and any(
        isinstance(one, dict) and one.get("type") == "shot" and str(one.get("itemId")) not in items
        for one in commands
    )
    cues_gone = isinstance(cues, list) and any(
        isinstance(one, dict) and str(one.get("mediaId")) not in songs for one in cues
    )
    if brief_gone:
        return ["brief", "editingParams", "musicParams"], ["directing", "music"]
    if plan_gone:
        return ["editingParams", "musicParams"], ["music"]
    if cues_gone:
        return ["musicParams"], ["music"]
    return [], []


def _reconcile(conn: psycopg.Connection, ref: uuid.UUID) -> tuple[dict, bool]:
    """Убрать из заказа пропавший материал и пересчитать этапы, опиравшиеся на него."""
    manifest = _manifest(conn, ref)
    if not manifest:
        return manifest, False
    settings = manifest.get("preparationConfig") or {}
    include_ids = settings.get("includeItemIds") or []
    required_ids = settings.get("requiredItemIds") or []
    music_ids = settings.get("musicIds") or []
    items = _present_items(conn, include_ids)
    songs = _present_songs(conn, music_ids)
    include = [one for one in include_ids if one in items]
    required = [one for one in required_ids if one in items]
    music = [one for one in music_ids if one in songs]
    changed = False
    if include != include_ids or required != required_ids or music != music_ids:
        log.warning(
            "montage %s: material is gone (%s items, %s required, %s songs left)",
            ref,
            len(include),
            len(required),
            len(music),
        )
        conn.execute(
            """
            update montages
            set manifest = jsonb_set(
                    manifest, '{preparationConfig}',
                    (manifest->'preparationConfig') || jsonb_build_object(
                        'includeItemIds', %s::jsonb,
                        'requiredItemIds', %s::jsonb,
                        'musicIds', %s::jsonb
                    )
                )
            where id = %s
            """,
            (json.dumps(include), json.dumps(required), json.dumps(music), ref),
        )
        manifest = _manifest(conn, ref)
        changed = True

    editing = manifest.get("editingParams")
    music_params = manifest.get("musicParams")
    drop, reset = _stale_stages(
        manifest.get("brief"),
        editing.get("commands") if isinstance(editing, dict) else None,
        music_params.get("cues") if isinstance(music_params, dict) else None,
        items,
        songs,
    )
    if drop:
        log.warning("montage %s: redoing stages after material vanished: %s", ref, ", ".join(drop))
        conn.execute(
            """
            update montages
            set manifest = manifest - %s::text[],
                journal = coalesce(journal, '{}'::jsonb) || %s::jsonb
            where id = %s
            """,
            (drop, json.dumps({key: None for key in reset}), ref),
        )
        manifest = _manifest(conn, ref)
        changed = True
    return manifest, changed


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
    row = conn.execute(
        "select status, manifest, created_at from montages where id = %s", (ref,)
    ).fetchone()
    if row is None:
        log.info("montage %s is gone, nothing to assemble", ref)
        return
    status, manifest, created_at = row
    if status == "done":
        charges.settle(conn, job_id)
        log.info("montage %s is ready already, nothing to assemble", ref)
        return
    manifest = manifest or {}
    if not manifest.get("brief"):
        timing.begin_analysis(conn, ref, created_at)
    settings = manifest.get("preparationConfig") or {}
    advance_settings = advance.resolve(settings.get("advanceSettings"))
    _journal(conn, ref, settings, advance_settings)
    log.info("montage %s advance settings: %s", ref, advance_settings)
    level = level or preparation.level(settings)
    conn.execute("update montages set status = 'processing', error = null where id = %s", (ref,))
    log.info("montage %s level: %s", ref, level)

    while True:
        manifest, _ = _reconcile(conn, ref)
        if not manifest.get("brief"):
            director.run(conn, ref, level, job_id)
            continue

        if not ((manifest.get("editingParams") or {}).get("commands")):
            editor_agent.run(conn, ref, level, job_id)
            continue

        if manifest.get("musicParams") is None:
            music_agent.run(conn, ref, level, job_id)
            continue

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
        timing.start(conn, ref, "render")
        try:
            if not editing.get("speech"):
                commands = speech.apply(conn, ref, commands, advance_settings)
            if not editing.get("rhythm"):
                commands = rhythm.apply(conn, ref, commands, advance_settings)
            editor.render(conn, ref, commands)
        except storage.MissingObject as exc:
            log.warning("montage %s lost material during assembly: %s", ref, exc)
            _, changed = _reconcile(conn, ref)
            if changed:
                continue
            raise
        timing.finish(conn, ref, "render")
        break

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


if __name__ == "__main__":
    items = {"a"}
    songs = {"s1"}
    brief = {"story": "arc", "moments": [{"itemId": "a"}]}
    commands = [{"type": "shot", "itemId": "a"}]
    cues = [{"type": "music", "mediaId": "s1"}]
    assert _stale_stages(brief, commands, cues, items, songs) == ([], [])
    assert _stale_stages(brief, commands, cues, set(), songs) == (
        ["brief", "editingParams", "musicParams"],
        ["directing", "music"],
    )
    assert _stale_stages(brief, commands, cues, items, set()) == (["musicParams"], ["music"])
    assert _stale_stages(
        brief, [*commands, {"type": "shot", "itemId": "b"}], cues, items, songs
    ) == (["editingParams", "musicParams"], ["music"])
    print("ok")
