"""Защита речи на склейках: слова не режутся, два голоса не накладываются."""

import json
import logging
import uuid

import psycopg
from psycopg.types.json import Jsonb

from src.movie import editor
from src.movie.types import EditPlan, ShotCommand

log = logging.getLogger("movie.speech")

Span = tuple[float, float]


def words(
    conn: psycopg.Connection, plan: EditPlan, settings: dict
) -> dict[str, list[Span]]:
    """Слова речи по кадрам плана, в секундах исходника."""
    minimum = float((settings.get("speech") or {}).get("minPhraseMs") or 0) / 1000
    ids = [
        uuid.UUID(str(command["itemId"]))
        for command in plan
        if command.get("type") == "shot"
    ]
    if not ids:
        return {}
    rows = conn.execute(
        "select pi.id, pi.analysis from project_items pi where pi.id = any(%s)",
        (list(set(ids)),),
    ).fetchall()
    result: dict[str, list[Span]] = {}
    for item_id, analysis in rows:
        spans = []
        for one in (analysis or {}).get("words") or []:
            if not isinstance(one, dict):
                continue
            start, end = one.get("secStart"), one.get("secEnd")
            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                continue
            if end - start < minimum or end <= start:
                continue
            spans.append((float(start), float(end)))
        result[str(item_id)] = sorted(spans)
    return result


def apply(
    conn: psycopg.Connection,
    montage_id: uuid.UUID,
    plan: EditPlan,
    settings: dict,
) -> EditPlan:
    speech = settings.get("speech") or {}
    protect = bool(speech.get("protectPhrases"))
    avoid = bool(speech.get("avoidOverlap"))
    if not protect and not avoid:
        return plan

    spans = words(conn, plan, settings)
    durations = _durations(conn, plan)
    padding = float(speech.get("paddingMs") or 0) / 1000
    stretch = float(speech.get("maxStretchMs") or 0) / 1000

    shots = [command for command in plan if command.get("type") == "shot"]
    moved = 0
    adjusted: list[ShotCommand] = []
    for shot in shots:
        if protect:
            minimum, maximum = editor.cut_bounds(settings, str(shot.get("kind")))
            shot, changed = _protect(
                shot,
                spans.get(str(shot.get("itemId")), []),
                durations.get(str(shot.get("itemId"))),
                padding,
                stretch,
                minimum,
                maximum,
            )
            moved += changed
        adjusted.append(shot)
    overlaps = 0
    if avoid:
        adjusted, overlaps = _avoid(adjusted, spans)

    result = _rebuild(plan, adjusted)
    try:
        editor.validate(conn, montage_id, result)
    except RuntimeError as exc:
        reason = str(exc)[:300]
        log.warning("montage %s cannot protect speech: %s", montage_id, reason)
        _store(
            conn,
            montage_id,
            plan,
            {"enabled": True, "moved": 0, "overlaps": 0, "rejected": reason},
        )
        return plan
    _store(
        conn,
        montage_id,
        result,
        {"enabled": True, "moved": moved, "overlaps": overlaps},
    )
    log.info(
        "montage %s speech: %s cuts moved, %s overlaps removed",
        montage_id,
        moved,
        overlaps,
    )
    return result


def _protect(
    shot: ShotCommand,
    spans: list[Span],
    duration: float | None,
    padding: float,
    stretch: float,
    minimum: float,
    maximum: float,
) -> tuple[ShotCommand, int]:
    if shot.get("kind") == "photo" or float(shot.get("liveLevel") or 0) <= 0:
        return shot, 0
    if not spans:
        return shot, 0
    start = float(shot.get("sourceStartSeconds") or 0)
    seconds = float(shot.get("seconds") or 0)
    end = start + seconds
    room = duration if duration is not None else float("inf")
    changes = 0

    for word_start, word_end in spans:
        if word_start > start:
            if word_start - padding < start:
                desired = max(0.0, word_start - padding)
                grow = start - desired
                if 0 < grow <= stretch and seconds + grow <= maximum:
                    start = desired
                    seconds += grow
                    changes += 1
            break
        if start < word_end:
            desired = max(0.0, word_start - padding)
            grow = start - desired
            if 0 < grow <= stretch and seconds + grow <= maximum:
                start = desired
                seconds += grow
                changes += 1
            elif start > word_start and end - word_end >= minimum:
                seconds -= word_end - start
                start = word_end
                changes += 1
            elif start > word_start:
                log.warning(
                    "cannot keep the word at %.2f in shot %s",
                    word_start,
                    shot.get("itemId"),
                )
            break

    end = start + seconds
    for word_start, word_end in spans:
        if word_end <= end:
            if padding and end < word_end + padding:
                desired = min(room, word_end + padding)
                grow = desired - end
                if 0 < grow <= stretch and seconds + grow <= maximum:
                    seconds += grow
                    changes += 1
            continue
        if word_start < end < word_end:
            desired = min(room, word_end + padding)
            grow = desired - end
            if 0 < grow <= stretch and seconds + grow <= maximum:
                seconds += grow
                changes += 1
            elif seconds - (end - word_start) >= minimum:
                seconds -= end - word_start
                changes += 1
            else:
                log.warning(
                    "cannot finish the word at %.2f in shot %s",
                    word_end,
                    shot.get("itemId"),
                )
        break

    return (
        {
            **shot,
            "sourceStartSeconds": round(start, 3),
            "seconds": round(max(seconds, minimum), 3),
        },
        changes,
    )


def _avoid(
    shots: list[ShotCommand], spans: dict[str, list[Span]]
) -> tuple[list[ShotCommand], int]:
    result: list[ShotCommand] = []
    removed = 0
    for index, shot in enumerate(shots):
        if index < len(shots) - 1:
            following = shots[index + 1]
            if (
                float(shot.get("transitionSeconds") or 0) > 0
                and _speaks(shot, spans)
                and _speaks(following, spans)
            ):
                shot = {**shot, "transition": "cut", "transitionSeconds": 0.0}
                removed += 1
        result.append(shot)
    return result, removed


def _speaks(shot: ShotCommand, spans: dict[str, list[Span]]) -> bool:
    if shot.get("kind") == "photo" or float(shot.get("liveLevel") or 0) <= 0:
        return False
    start = float(shot.get("sourceStartSeconds") or 0)
    end = start + float(shot.get("seconds") or 0)
    return any(
        left < end and right > start for left, right in spans.get(str(shot.get("itemId")), [])
    )


def _durations(
    conn: psycopg.Connection, plan: EditPlan
) -> dict[str, float | None]:
    ids = [
        uuid.UUID(str(command["itemId"]))
        for command in plan
        if command.get("type") == "shot"
    ]
    if not ids:
        return {}
    rows = conn.execute(
        """
        select pi.id, nullif(m.meta->>'duration', '')::float8
        from project_items pi join media_items m on m.id = pi.original_id
        where pi.id = any(%s)
        """,
        (list(set(ids)),),
    ).fetchall()
    return {str(item_id): duration for item_id, duration in rows}


def _rebuild(plan: EditPlan, shots: list[ShotCommand]) -> EditPlan:
    result: EditPlan = []
    index = 0
    for command in plan:
        if command.get("type") == "shot":
            result.append(shots[index])
            index += 1
        else:
            result.append(command)
    return result


def _store(
    conn: psycopg.Connection,
    montage_id: uuid.UUID,
    plan: EditPlan,
    summary: dict,
) -> None:
    shots = [command for command in plan if command.get("type") == "shot"]
    landed = conn.execute(
        """
        update montages
        set manifest = jsonb_set(
                manifest, '{editingParams}',
                coalesce(manifest->'editingParams', '{}'::jsonb)
                  || jsonb_build_object('commands', %s::jsonb, 'speech', %s::jsonb)
            )
        where id = %s
        """,
        (json.dumps(shots), Jsonb(summary), montage_id),
    ).rowcount
    if not landed:
        raise RuntimeError(f"montage {montage_id} went away while protecting speech")


if __name__ == "__main__":
    def shot(seconds: float, start: float = 0.0, live: float = 1.0) -> ShotCommand:
        return {
            "type": "shot",
            "itemId": "a",
            "mediaId": "a",
            "kind": "video",
            "sourceStartSeconds": start,
            "seconds": seconds,
            "liveLevel": live,
            "framing": None,
            "motion": "none",
            "transition": "dissolve",
            "transitionSeconds": 0.5,
            "role": "action",
        }

    finished, moved = _protect(shot(2.0), [(1.8, 2.5)], 10.0, 0.0, 1.0, 1.5, 6.0)
    assert finished["seconds"] == 2.5 and moved == 1, finished

    trimmed, moved = _protect(shot(2.0), [(1.8, 2.5)], 10.0, 0.0, 0.1, 1.5, 6.0)
    assert trimmed["seconds"] == 1.8 and moved == 1, trimmed

    started, moved = _protect(
        shot(2.0, start=1.0), [(0.5, 1.4)], 10.0, 0.1, 1.0, 1.5, 6.0
    )
    assert started["sourceStartSeconds"] == 0.4 and started["seconds"] == 2.6, started

    muted, moved = _protect(shot(2.0, live=0.0), [(1.8, 2.5)], 10.0, 0.0, 1.0, 1.5, 6.0)
    assert muted == shot(2.0, live=0.0) and moved == 0

    at_start, moved = _protect(
        shot(2.0, start=1.0), [(1.0, 1.5)], 10.0, 0.5, 0.1, 1.5, 6.0
    )
    assert at_start["sourceStartSeconds"] == 1.0 and at_start["seconds"] == 2.0
    assert moved == 0

    pair, removed = _avoid([shot(2.0), shot(2.0)], {"a": [(0.5, 1.0)]})
    assert pair[0]["transition"] == "cut" and pair[0]["transitionSeconds"] == 0.0
    assert removed == 1

    print("ok")
