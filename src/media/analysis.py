import io
import json
import logging
import pathlib
import tempfile
import uuid

import numpy as np
import psycopg
from PIL import Image
from psycopg.types.json import Jsonb

from src.integrations import ai, ai_sessions, ffmpeg, storage
from src.prompts.analysis import AUDIO_PROMPT, INSTRUCTION, MUSIC_PROMPT, PHOTO_PROMPT, VIDEO_PROMPT

log = logging.getLogger("media.analysis")

IMAGE_SIDE = 768
METRIC_SIDE = 256
SHARPNESS_FULL = 0.01  # ponytail: one calibration knob; tune it on real footage

# The whole video goes to the model; this copy only keeps the upload small.
ANALYSIS_VIDEO_HEIGHT = 360
ANALYSIS_VIDEO_FPS = 5
ANALYSIS_VIDEO_CRF = 30
ANALYSIS_VIDEO_AUDIO_BITRATE = "64k"

SUMMARY_LIMIT = 500
DESCRIPTION_LIMIT = 4000
SEGMENT_LIMIT = 500
COMMENT_LIMIT = 500

LEVEL_RANK = {"low": 0, "medium": 1, "high": 2}

IMPORTANCE_KEY = "analysis.grading.importance"
QUALITY_KEY = "analysis.grading.quality"
MUSIC_KEY = "music.grading"


def _text(value, limit: int = DESCRIPTION_LIMIT) -> str | None:
    if not isinstance(value, str):
        return None
    text = "".join(character for character in value if character >= " ").strip()
    return text[:limit] or None


def _tags(value) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    tags = {}
    for key, item in value.items():
        if not isinstance(key, str) or item is None:
            continue
        if isinstance(item, (str, int, float, bool)):
            tags[key] = str(item)
        else:
            tags[key] = json.dumps(item, ensure_ascii=False)
    return tags or None


def _score(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 5.0
    return round(min(max(number, 0.0), 10.0), 2)


def _metrics(blob: ai.Blob) -> dict[str, str]:
    with Image.open(io.BytesIO(blob.data)) as opened:
        image = opened.convert("L")
        image.thumbnail((METRIC_SIDE, METRIC_SIDE))
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    laplacian = (
        -4.0 * pixels
        + np.roll(pixels, 1, axis=0)
        + np.roll(pixels, -1, axis=0)
        + np.roll(pixels, 1, axis=1)
        + np.roll(pixels, -1, axis=1)
    )[1:-1, 1:-1]
    clipping = float(((pixels < 0.02) | (pixels > 0.98)).mean())
    return {
        "sharpness": f"{min(float(laplacian.var()) / SHARPNESS_FULL, 1.0):.2f}",
        "brightness": f"{float(pixels.mean()):.2f}",
        "exposure": f"{1.0 - clipping:.2f}",
    }


def _with_metrics(tags: dict[str, str] | None, measured: dict[str, str]) -> dict[str, str] | None:
    if not measured:
        return tags
    merged = dict(tags or {})
    merged.update(measured)
    return merged


def _grading(conn: psycopg.Connection, key: str) -> str:
    row = conn.execute("select value from settings where key = %s", (key,)).fetchone()
    if row is None or not isinstance(row[0], str) or not row[0].strip():
        raise RuntimeError(f"setting {key} is missing")
    return row[0].strip()


def _importance(grading: str, comment: str | None) -> str:
    return grading.replace("{comment}", f'"{comment}"' if comment else "nothing")


def _event_instruction(conn: psycopg.Connection, media_id: uuid.UUID) -> str:
    row = conn.execute(
        """
        select p.title, p.description
        from project_items pi
        join projects p on p.id = pi.project_id
        where pi.original_id = %s
        order by (p.description <> '') desc, pi.created_at
        limit 1
        """,
        (media_id,),
    ).fetchone()
    if row is None:
        return INSTRUCTION
    title, description = row
    description = description.strip()
    if description:
        return f'{INSTRUCTION}\nWhat this event is: "{title}". {description}'
    return f'{INSTRUCTION}\nWhat this event is: "{title}".'


def _spans(value, duration: float | None) -> list[dict] | None:
    if not isinstance(value, list):
        return None
    spans = []
    for one in value[:SEGMENT_LIMIT]:
        if not isinstance(one, dict):
            continue
        text = _text(one.get("description") or one.get("text"))
        if text is None:
            continue
        raw_start, raw_end = one.get("secStart"), one.get("secEnd")
        if raw_start is None or raw_end is None:
            continue
        try:
            start = max(float(raw_start), 0.0)
            end = max(float(raw_end), start)
        except (TypeError, ValueError):
            continue
        if duration:
            start, end = min(start, duration), min(end, duration)
        spans.append(
            {
                "secStart": round(start, 2),
                "secEnd": round(end, 2),
                "description": text,
                "tags": _tags(one.get("tags")),
            }
        )
    spans.sort(key=lambda one: one["secStart"])
    return spans


def _audio_blob(source: pathlib.Path, workdir: pathlib.Path, speech: bool) -> ai.Blob:
    sound = workdir / "sound.m4a"
    if speech:
        options = ("-vn", "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "64k")
    else:
        options = ("-vn", "-ac", "2", "-ar", "44100", "-c:a", "aac", "-b:a", "128k")
    ffmpeg.run("-i", str(source), *options, str(sound))
    return ai.Blob("audio/mp4", sound.read_bytes())


def _image_blob(source: pathlib.Path, workdir: pathlib.Path) -> ai.Blob:
    jpeg = workdir / "still.jpg"
    ffmpeg.run(
        "-i",
        str(source),
        "-vf",
        f"scale={IMAGE_SIDE}:{IMAGE_SIDE}:force_original_aspect_ratio=decrease",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(jpeg),
    )
    return ai.Blob("image/jpeg", jpeg.read_bytes())


def _summary(answer: dict, description: str) -> str:
    return _text(answer.get("summary"), SUMMARY_LIMIT) or description


def _photo_analysis(
    conn: psycopg.Connection,
    job_id: int,
    media_id: uuid.UUID,
    source: pathlib.Path,
    workdir: pathlib.Path,
    importance: str,
    quality: str,
) -> dict:
    blob = _image_blob(source, workdir)
    answer = ai_sessions.as_json(
        conn,
        operation="photo",
        job_id=job_id,
        instruction=_event_instruction(conn, media_id),
        prompt=f"{PHOTO_PROMPT}\n{importance}\n{quality}",
        blobs=(blob,),
    )
    description = _text(answer.get("description"))
    if description is None:
        raise RuntimeError("the model described nothing")
    return {
        "level": "high",
        "summary": _summary(answer, description),
        "description": description,
        "scoreImportance": _score(answer.get("scoreImportance")),
        "scoreQuality": _score(answer.get("scoreQuality")),
        "tags": _with_metrics(_tags(answer.get("tags")), _metrics(blob)),
    }


def _analysis_video(source: pathlib.Path, workdir: pathlib.Path, media_id: uuid.UUID) -> ai.Blob:
    video = workdir / "analysis.mp4"
    ffmpeg.run(
        "-i",
        str(source),
        "-vf",
        f"scale=-2:'min({ANALYSIS_VIDEO_HEIGHT},ih)',fps={ANALYSIS_VIDEO_FPS}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(ANALYSIS_VIDEO_CRF),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        ANALYSIS_VIDEO_AUDIO_BITRATE,
        "-movflags",
        "+faststart",
        str(video),
    )
    data = video.read_bytes()
    log.info("media %s: analysis video %.1f MB", media_id, len(data) / 1e6)
    return ai.Blob("video/mp4", data)


def _video_analysis(
    conn: psycopg.Connection,
    job_id: int,
    media_id: uuid.UUID,
    source: pathlib.Path,
    duration: float | None,
    workdir: pathlib.Path,
    importance: str,
    quality: str,
) -> dict:
    length = duration or ffmpeg.duration(source) or 0.0
    prompt = VIDEO_PROMPT.replace("{seconds}", f"{length:.1f}")
    answer = ai_sessions.as_json(
        conn,
        operation="video",
        job_id=job_id,
        instruction=_event_instruction(conn, media_id),
        prompt=f"{prompt}\n{importance}\n{quality}",
        blobs=(_analysis_video(source, workdir, media_id),),
    )
    description = _text(answer.get("description"))
    if description is None:
        raise RuntimeError("the model described nothing")
    frames = _spans(answer.get("frames"), length) or []
    if not frames:
        frames = [
            {"secStart": 0.0, "secEnd": round(length, 2), "description": description, "tags": None}
        ]
    return {
        "level": "high",
        "summary": _summary(answer, description),
        "description": description,
        "scoreImportance": _score(answer.get("scoreImportance")),
        "scoreQuality": _score(answer.get("scoreQuality")),
        "tags": _tags(answer.get("tags")),
        "frames": frames,
        "sounds": _spans(answer.get("sounds"), length),
        "words": _spans(answer.get("words"), length),
    }


def _audio_analysis(
    conn: psycopg.Connection,
    job_id: int,
    media_id: uuid.UUID,
    source: pathlib.Path,
    duration: float | None,
    workdir: pathlib.Path,
    importance: str,
    quality: str,
) -> dict:
    answer = ai_sessions.as_json(
        conn,
        operation="audio",
        job_id=job_id,
        instruction=_event_instruction(conn, media_id),
        prompt=f"{AUDIO_PROMPT}\n{importance}\n{quality}",
        blobs=(_audio_blob(source, workdir, speech=True),),
    )
    description = _text(answer.get("description"))
    if description is None:
        raise RuntimeError("the model described nothing")
    return {
        "level": "high",
        "summary": _summary(answer, description),
        "description": description,
        "scoreImportance": _score(answer.get("scoreImportance")),
        "scoreQuality": _score(answer.get("scoreQuality")),
        "tags": _tags(answer.get("tags")),
        "sounds": _spans(answer.get("sounds"), duration),
        "words": _spans(answer.get("words"), duration),
    }


def _music_analysis(
    conn: psycopg.Connection,
    job_id: int,
    media_id: uuid.UUID,
    source: pathlib.Path,
    duration: float | None,
    workdir: pathlib.Path,
    grading: str,
) -> dict:
    answer = ai_sessions.as_json(
        conn,
        operation="audio",
        job_id=job_id,
        instruction=INSTRUCTION,
        prompt=f"{MUSIC_PROMPT}\n{grading}",
        blobs=(_audio_blob(source, workdir, speech=False),),
    )
    description = _text(answer.get("description"))
    if description is None:
        raise RuntimeError("the model described nothing")
    return {
        "level": "high",
        "summary": _summary(answer, description),
        "description": description,
        "score": _score(answer.get("score")),
        "tags": _tags(answer.get("tags")),
        "sounds": _spans(answer.get("sounds"), duration),
        "words": _spans(answer.get("words"), duration),
    }


def _download(key: str, workdir: pathlib.Path, name: str) -> pathlib.Path:
    path = workdir / name
    storage.download(key, path)
    ffmpeg.refuse_playlists(path)
    return path


def _item_exists(conn: psycopg.Connection, media_id: uuid.UUID) -> bool:
    [row] = conn.execute(
        "select count(*) from project_items where original_id = %s", (media_id,)
    ).fetchone()
    return row > 0


def _song_exists(conn: psycopg.Connection, media_id: uuid.UUID) -> bool:
    [row] = conn.execute(
        "select count(*) from songs where original_id = %s", (media_id,)
    ).fetchone()
    return row > 0


def _store_item(conn: psycopg.Connection, media_id: uuid.UUID, analysis: dict) -> int:
    rank = LEVEL_RANK.get(str(analysis.get("level")), 0)
    landed = conn.execute(
        """
        update project_items
        set analysis = %s
        where original_id = %s
          and (analysis is null
               or case analysis->>'level'
                    when 'low' then 0
                    when 'medium' then 1
                    when 'high' then 2
                    else 0
                  end < %s)
        """,
        (Jsonb(analysis), media_id, rank),
    ).rowcount
    return landed


def _store_song(conn: psycopg.Connection, media_id: uuid.UUID, analysis: dict) -> int:
    rank = LEVEL_RANK.get(str(analysis.get("level")), 0)
    landed = conn.execute(
        """
        update songs
        set analysis = %s
        where original_id = %s
          and (analysis is null
               or case analysis->>'level'
                    when 'low' then 0
                    when 'medium' then 1
                    when 'high' then 2
                    else 0
                  end < %s)
        """,
        (Jsonb(analysis), media_id, rank),
    ).rowcount
    return landed


def run(conn: psycopg.Connection, ref: uuid.UUID, level: str | None, job_id: int) -> None:
    # Analysis has one mode; the job's level is kept for the queue contract only.
    item = _item_exists(conn, ref)
    song = _song_exists(conn, ref)
    if not item and not song:
        log.info("media %s needs no analysis", ref)
        return

    row = conn.execute(
        """
        select m.kind, m.storage_key, nullif(m.meta->>'duration', '')::float8,
               (select pm.storage_key from project_items pi
                  join media_items pm on pm.id = pi.compressed_id
                 where pi.original_id = m.id limit 1) as compressed_key,
               (select pi.comment from project_items pi
                 where pi.original_id = m.id and pi.comment is not null limit 1) as comment
        from media_items m where m.id = %s
        """,
        (ref,),
    ).fetchone()
    if row is None:
        log.info("media %s is gone, nothing to analyze", ref)
        return
    kind, storage_key, duration, compressed_key, raw_comment = row
    comment = _text(raw_comment, COMMENT_LIMIT)

    with tempfile.TemporaryDirectory() as directory:
        workdir = pathlib.Path(directory)
        if item:
            importance = _importance(_grading(conn, IMPORTANCE_KEY), comment)
            quality = _grading(conn, QUALITY_KEY)
            source_key = compressed_key or storage_key
            source = _download(source_key, workdir, "item-source")
            if kind == "photo":
                analysis = _photo_analysis(conn, job_id, ref, source, workdir, importance, quality)
            elif kind == "video":
                analysis = _video_analysis(
                    conn, job_id, ref, source, duration, workdir, importance, quality
                )
            else:
                analysis = _audio_analysis(
                    conn, job_id, ref, source, duration, workdir, importance, quality
                )
            landed = _store_item(conn, ref, analysis)
            log.info("media %s analyzed for %s item(s)", ref, landed)

        if song:
            grading = _grading(conn, MUSIC_KEY)
            source = _download(storage_key, workdir, "song-source")
            analysis = _music_analysis(conn, job_id, ref, source, duration, workdir, grading)
            landed = _store_song(conn, ref, analysis)
            log.info("media %s analyzed for %s song(s)", ref, landed)


if __name__ == "__main__":
    spans = _spans(
        [
            {"secStart": 3, "secEnd": 1, "description": "the end"},
            {"secStart": -2, "secEnd": 2, "description": "the start"},
        ],
        5,
    )
    assert spans == [
        {"secStart": 0.0, "secEnd": 2.0, "description": "the start", "tags": None},
        {"secStart": 3.0, "secEnd": 3.0, "description": "the end", "tags": None},
    ]
    assert _spans([{"secStart": 0, "secEnd": 1}], 5) == []
    assert _score("20") == 10.0 and _score("bad") == 5.0
    assert "{seconds}" in VIDEO_PROMPT

    class Conn:
        def execute(self, *_args):
            return self

        def fetchone(self):
            return None

    def fake_video(*_args):
        return ai.Blob("video/mp4", b"video")

    def fake_answer(*_args, **_kwargs):
        return {
            "summary": "s",
            "description": "d",
            "scoreImportance": 7,
            "scoreQuality": 6,
            "tags": {"a": "b"},
            "frames": [{"secStart": 0, "secEnd": 4, "description": "f"}],
            "sounds": [],
            "words": [],
        }

    original = (_analysis_video, ai_sessions.as_json)
    try:
        _analysis_video = fake_video
        ai_sessions.as_json = fake_answer
        result = _video_analysis(
            Conn(), 1, uuid.uuid4(), pathlib.Path("x"), 4.0, pathlib.Path("."), "i", "q"
        )
        assert result["level"] == "high"
        assert result["frames"] == [
            {"secStart": 0.0, "secEnd": 4.0, "description": "f", "tags": None}
        ]
        assert result["sounds"] == [] and result["words"] == []
    finally:
        _analysis_video, ai_sessions.as_json = original
    print("ok")
