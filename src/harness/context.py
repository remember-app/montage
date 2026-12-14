"""Компактный контекст для агента: индекс кадров и музыка."""

import dataclasses
import logging
import uuid

import psycopg
from psycopg.types.json import Jsonb

from src.harness.policies import LevelPolicy
from src.media import perceptual
from src.movie import preparation

log = logging.getLogger("harness.context")

SUMMARY_LIMIT = 240
SECTION_LIMIT = 20


@dataclasses.dataclass
class Context:
    order: preparation.Order
    data: dict


def build(conn: psycopg.Connection, montage_id: uuid.UUID, policy: LevelPolicy) -> Context:
    order = preparation.load(conn, montage_id)
    if len(order.shots) > policy.max_shots:
        raise RuntimeError(
            f"the order has {len(order.shots)} shots; level {policy.name} takes up to "
            f"{policy.max_shots}"
        )
    data = _data(order, policy)
    landed = conn.execute(
        """
        update montages
        set manifest = jsonb_set(
                manifest, '{directingInput}',
                jsonb_build_object('mergedMontageData', %s::jsonb)
            )
        where id = %s
        """,
        (Jsonb(data), montage_id),
    ).rowcount
    if not landed:
        raise RuntimeError(f"montage {montage_id} went away while preparing context")
    log.info(
        "montage %s context: %s shots, %s tracks",
        montage_id,
        len(order.shots),
        len(order.music),
    )
    return Context(order, data)


def _direction(settings: dict) -> str | None:
    parts = [settings.get("prompt")]
    parts.extend(
        preference.get("prompt")
        for preference in settings.get("preferences") or []
        if isinstance(preference, dict)
    )
    text = "\n".join(part.strip() for part in parts if isinstance(part, str) and part.strip())
    return text or None


def _data(order: preparation.Order, policy: LevelPolicy) -> dict:
    required = {str(one) for one in order.settings.get("requiredItemIds") or []}
    groups = perceptual.groups(
        [(shot.item_id, shot.perceptual_hash, shot.captured_at) for shot in order.shots]
    )
    return {
        "movie": {
            "event": order.event,
            "span": _span(order.shots),
            "targetSeconds": int(order.settings.get("targetSeconds") or 0),
            "dimensions": order.settings.get("dimensions") or {},
            "direction": _direction(order.settings),
            "requiredItemIds": sorted(required),
            "level": order.settings.get("level") or policy.name,
        },
        "shots": [_shot(shot, required, groups) for shot in order.shots],
        "music": [_music(song) for song in order.music],
    }


def _shot(shot: preparation.ShotRow, required: set[str], groups: dict[str, str]) -> dict:
    analysis = shot.analysis or {}
    entry = {
        "itemId": shot.item_id,
        "mediaId": shot.media_id,
        "kind": shot.kind,
        "capturedAt": shot.captured_at,
        "place": shot.place_text,
        "orientation": shot.orientation,
        "durationSeconds": shot.duration,
        "scoreImportance": analysis.get("scoreImportance"),
        "scoreQuality": analysis.get("scoreQuality"),
        "summary": _text(analysis.get("summary"), SUMMARY_LIMIT),
        "labels": shot.labels,
        "duplicateGroup": groups.get(shot.item_id),
        "required": shot.item_id in required,
        "hasAudio": _has_audio(shot),
    }
    return {key: value for key, value in entry.items() if value is not None or key in _FLAGS}


_FLAGS = ("required", "hasAudio")


def _music(song: preparation.SongRow) -> dict:
    analysis = song.analysis or {}
    sections = []
    for one in (analysis.get("sounds") or [])[:SECTION_LIMIT]:
        if not isinstance(one, dict):
            continue
        text = _text(one.get("description"), 160)
        start, end = one.get("secStart"), one.get("secEnd")
        if text is None or not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        sections.append(
            {
                "secStart": round(float(start), 2),
                "secEnd": round(float(end), 2),
                "description": text,
            }
        )
    entry = {
        "songId": song.song_id,
        "mediaId": song.media_id,
        "name": song.name,
        "author": song.author,
        "durationSeconds": song.duration,
        "summary": _text(analysis.get("summary"), SUMMARY_LIMIT),
        "sections": sections,
    }
    return {key: value for key, value in entry.items() if value is not None}


def _span(shots: list[preparation.ShotRow]) -> dict | None:
    times = sorted(shot.captured_at for shot in shots if shot.captured_at)
    if not times:
        return None
    return {"first": times[0], "last": times[-1], "days": len({time[:10] for time in times})}


def _has_audio(shot: preparation.ShotRow) -> bool:
    if shot.kind == "audio":
        return True
    if shot.kind == "photo":
        return False
    analysis = shot.analysis or {}
    tags = analysis.get("tags") or {}
    return bool(analysis.get("sounds") or analysis.get("words") or tags.get("soundDescription"))


def _text(value, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    text = "".join(character for character in value if character >= " ").strip()
    return text[:limit] or None


if __name__ == "__main__":
    timestamp = "2026-11-16T12:00:00+00:00"

    def shot(item: str, digest: str, audio: bool = False) -> preparation.ShotRow:
        analysis = {
            "summary": "a moment",
            "scoreImportance": 7,
            "scoreQuality": 6,
            "sounds": [{"description": "laughter"}] if audio else [],
            "tags": {"soundDescription": "laughter"} if audio else {},
        }
        return preparation.ShotRow(
            item,
            f"media-{item}",
            "video" if audio else "photo",
            None,
            analysis,
            3.0,
            1080,
            1920,
            timestamp,
            "thumb",
            digest,
            "original",
            [],
        )

    shots = [
        shot("a", "0000000000000000", True),
        shot("b", "0000000000000001", True),
        shot("c", "ffffffffffffffff"),
    ]
    groups = perceptual.groups(
        [(shot.item_id, shot.perceptual_hash, shot.captured_at) for shot in shots]
    )
    assert groups == {"a": "g1", "b": "g1"}, groups
    data = _data(
        preparation.Order(
            {"targetSeconds": 60, "dimensions": {"width": 1080, "height": 1920}},
            {"title": "Evening", "description": ""},
            shots,
            [],
        ),
        type("Policy", (), {"name": "low"})(),
    )
    assert data["shots"][0]["duplicateGroup"] == "g1"
    assert data["shots"][0]["hasAudio"] is True
    assert data["shots"][2]["hasAudio"] is False
    assert "description" not in data["shots"][0]
    assert "frames" not in data["shots"][0]
    assert data["shots"][0]["orientation"] == "portrait"
    assert data["movie"]["span"] == {
        "first": timestamp,
        "last": timestamp,
        "days": 1,
    }
    assert shots[0].place_text is None
    assert shots[0].orientation == "portrait"

    assert _direction({"prompt": None, "preferences": []}) is None
    assert _direction({"prompt": "free"}) == "free"
    assert (
        _direction({"prompt": "free", "preferences": [{"prompt": "chosen"}, {"prompt": " "}]})
        == "free\nchosen"
    )
    print("ok")
