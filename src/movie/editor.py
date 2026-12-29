import dataclasses
import json
import logging
import math
import pathlib
import tempfile
import uuid
from collections import Counter

import psycopg
from psycopg.types.json import Jsonb

from src import config
from src.integrations import ffmpeg, storage
from src.media import perceptual
from src.movie import advance, mix, notify
from src.movie.types import EditPlan, ShotCommand

log = logging.getLogger("movie.editor")

FPS = 30
CRF = "20"
PRESET = "veryfast"
AUDIO_RATE = "44100"
TARGET_ALLOWANCE = 0.1
TARGET_ALLOWANCE_MIN = 2.0
ZOOM_SMOOTH = 4
# Больше шести входов в одном ffmpeg с xfade не влезает в лимит пода 2 ГиБ;
# тестовый контур опускает группу через CONCAT_GROUP, чтобы влезть в меньший лимит.
CONCAT_GROUP = config.concat_group()
JOIN_INPUT_THREADS = 1
JOIN_FILTER_THREADS = 1
JOIN_ENCODER_THREADS = config.encoder_threads()

EDGE_FADE = 0.05
SDR = (
    "zscale=t=linear:npl=100,format=gbrpf32le,"
    "zscale=p=bt709,tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)
SECTION_TOLERANCE = 1.0
XFADE = {"dissolve": "fade", "dip_black": "fadeblack", "flash": "fadewhite"}
DUCK_THRESHOLD = 0.05  # ponytail: one calibration knob; tune it on real event audio
DUCK_RATIO = 8
DUCK_ATTACK = 20
DUCK_RELEASE = 400


@dataclasses.dataclass
class Item:
    item_id: str
    media_id: str
    kind: str
    key: str
    duration: float | None
    cover_key: str | None
    preview_key: str | None
    perceptual_hash: str
    captured_at: str | None


@dataclasses.dataclass
class Song:
    media_id: str
    key: str
    duration: float | None
    analysis: dict | None


@dataclasses.dataclass
class Montage:
    id: uuid.UUID
    project_id: uuid.UUID
    created_by: uuid.UUID
    title: str
    settings: dict


def _f(value) -> str:
    return f"{float(value):.3f}"


def _output(settings: dict) -> dict:
    output = settings.get("output") or {}
    return {
        "fps": int(output.get("fps") or FPS),
        "crf": str(output.get("crf") or CRF),
        "preset": output.get("preset") or PRESET,
        "audio_bitrate": f"{int(output.get('audioBitrateKbps') or 192)}k",
    }


def _gain(cue) -> float:
    value = cue.get("gain")
    return 1.0 if value is None else float(value)


def _declick(seconds: float, edge: float) -> str:
    fade = min(edge, seconds / 2)
    if fade <= 0:
        return ""
    return f"afade=t=in:st=0:d={_f(fade)},afade=t=out:st={_f(max(seconds - fade, 0))}:d={_f(fade)}"


def _live_audio(level: float, seconds: float, edge: float, normalize: bool, loudness: dict) -> str:
    filters = [f"volume={_f(level)}"]
    if normalize:
        target = float(loudness.get("targetLufs", -14.0))
        peak = float(loudness.get("truePeakDb", -1.5))
        range_ = float(loudness.get("rangeLu", 11.0))
        filters.append(f"loudnorm=I={_f(target)}:TP={_f(peak)}:LRA={_f(range_)}")
    filters.append("apad")
    declick = _declick(seconds, edge)
    if declick:
        filters.append(declick)
    return ",".join(filters)


def overlap(shot: ShotCommand) -> float:
    return float(shot.get("transitionSeconds") or 0)


def cut_bounds(settings: dict, kind: str) -> tuple[float, float]:
    """Shortest and longest piece for a photo or a continuous file."""
    photo = kind == "photo"
    block = (settings.get("cuts") or {}).get("photos" if photo else "videos") or {}
    minimum, maximum = (1500, 6000) if photo else (1000, 10000)
    return (
        float(block.get("minDurationMs", minimum)) / 1000,
        float(block.get("maxDurationMs", maximum)) / 1000,
    )


def transition_of(shot: ShotCommand) -> str:
    return shot.get("transition") or "cut"


def _section_boundaries(song: Song) -> list[float]:
    values = []
    for one in (song.analysis or {}).get("sounds") or []:
        if not isinstance(one, dict):
            continue
        for side in ("secStart", "secEnd"):
            value = one.get(side)
            if isinstance(value, (int, float)):
                values.append(float(value))
    return values


def _near_section(value: float, boundaries: list[float]) -> bool:
    return any(abs(value - boundary) <= SECTION_TOLERANCE for boundary in boundaries)


def timeline_length(shots: list[ShotCommand]) -> float:
    total = 0.0
    for index, shot in enumerate(shots):
        total += float(shot["seconds"])
        if index < len(shots) - 1:
            total -= overlap(shot)
    return total


def _load(conn: psycopg.Connection, montage_id: uuid.UUID) -> Montage:
    row = conn.execute(
        """
        select m.id, m.project_id, m.created_by, m.manifest, p.title
        from montages m join projects p on p.id = m.project_id
        where m.id = %s
        """,
        (montage_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"montage {montage_id} is gone")
    identifier, project_id, created_by, manifest, title = row
    settings = (manifest or {}).get("preparationConfig") or {}
    name = settings.get("name") or title or "Movie"
    return Montage(identifier, project_id, created_by, name, settings)


def _items(conn: psycopg.Connection, item_ids: list[str]) -> dict[str, Item]:
    if not item_ids:
        return {}
    rows = conn.execute(
        """
        select pi.id, pi.original_id, pi.kind, m.storage_key,
               nullif(m.meta->>'duration', '')::float8,
               (select pm.storage_key from media_items pm
                 where pm.id = (pi.previews_ids->>'small')::uuid),
               (select pm.storage_key from media_items pm where pm.id = pi.compressed_id),
               m.perceptual_hash,
               (m.meta->>'at')
        from project_items pi join media_items m on m.id = pi.original_id
        where pi.id = any(%s)
        """,
        ([uuid.UUID(item_id) for item_id in item_ids],),
    ).fetchall()
    return {
        str(item_id): Item(
            str(item_id),
            str(media_id),
            kind,
            key,
            duration,
            cover_key,
            preview_key,
            perceptual_hash or "",
            captured_at,
        )
        for (
            item_id,
            media_id,
            kind,
            key,
            duration,
            cover_key,
            preview_key,
            perceptual_hash,
            captured_at,
        ) in rows
    }


def _songs(conn: psycopg.Connection, media_ids: list[str]) -> dict[str, Song]:
    ids = []
    for media_id in media_ids:
        try:
            ids.append(uuid.UUID(str(media_id)))
        except (TypeError, ValueError):
            continue
    if not ids:
        return {}
    rows = conn.execute(
        """
        select s.original_id, m.storage_key, nullif(m.meta->>'duration', '')::float8,
               s.analysis
        from songs s join media_items m on m.id = s.original_id
        where s.original_id = any(%s)
        """,
        (ids,),
    ).fetchall()
    return {
        str(media_id): Song(str(media_id), key, duration, analysis)
        for media_id, key, duration, analysis in rows
    }


def _cover(conn: psycopg.Connection) -> str | None:
    raw = config.audio_cover_media_id()
    if not raw:
        return None
    row = conn.execute(
        "select storage_key from media_items where id = %s", (uuid.UUID(raw),)
    ).fetchone()
    return row[0] if row else None


def _validate(
    plan: EditPlan,
    montage: Montage,
    items: dict[str, Item],
    songs: dict[str, Song],
    settings: dict,
    final: bool = True,
) -> None:
    issues: list[str] = []
    shots = [command for command in plan if command.get("type") == "shot"]
    music = [command for command in plan if command.get("type") == "music"]
    if final and not shots:
        issues.append("the plan has no shots")
    included = set(montage.settings.get("includeItemIds") or [])
    cuts = settings.get("cuts") or {}
    allowed = set(cuts.get("transitions") or ["cut", "dissolve"])
    max_transition = float(cuts.get("maxTransitionMs", 1000)) / 1000
    fps = _output(settings)["fps"]
    use_sections = bool((settings.get("music") or {}).get("useSections"))
    for command in plan:
        if command.get("type") not in ("shot", "music"):
            issues.append(f"unknown command {command.get('type')!r}")
    for index, shot in enumerate(shots):
        item = items.get(str(shot.get("itemId")))
        if item is None:
            issues.append(f"item {shot.get('itemId')} is not in this project")
            continue
        if str(shot.get("mediaId")) != item.media_id:
            issues.append(f"item {item.item_id} has another media id")
        if shot.get("kind") != item.kind:
            issues.append(f"item {item.item_id} has another kind")
        if included and item.item_id not in included:
            issues.append(f"item {item.item_id} is not among the included items")
        seconds = float(shot.get("seconds") or 0)
        start = float(shot.get("sourceStartSeconds") or 0)
        minimum, maximum = cut_bounds(settings, item.kind)
        if seconds < minimum:
            issues.append(f"item {item.item_id} is shorter than {minimum:.2f} seconds")
        if seconds > maximum:
            issues.append(f"item {item.item_id} is longer than {maximum:.2f} seconds")
        if start < 0:
            issues.append(f"item {item.item_id} starts before the file")
        if item.duration and start + seconds > item.duration + 0.05:
            issues.append(f"item {item.item_id} runs past the file")
        live = float(shot.get("liveLevel") or 0)
        if not 0 <= live <= 1:
            issues.append(f"item {item.item_id} has live level outside 0..1")
        framing = shot.get("framing")
        if framing is not None:
            values = [framing.get(side) for side in ("x", "y", "w", "h")]
            if any(value is None for value in values):
                issues.append(f"item {item.item_id} has an incomplete framing")
            else:
                x, y, w, h = (float(value) for value in values)
                if min(x, y, w, h) < 0 or w <= 0 or h <= 0 or x + w > 1.001 or y + h > 1.001:
                    issues.append(f"item {item.item_id} has framing outside the frame")
        if shot.get("motion") not in ("none", "zoom_in", "zoom_out"):
            issues.append(f"item {item.item_id} has an unknown motion")
        role = shot.get("role")
        if not isinstance(role, str) or not role.strip():
            issues.append(f"item {item.item_id} has no role")
        if index < len(shots) - 1:
            kind = shot.get("transition")
            if kind not in allowed:
                issues.append(
                    f"item {item.item_id} has transition {kind!r} outside the allowed set"
                )
            transition = overlap(shot)
            if kind == "cut" and transition > 0:
                issues.append(f"item {item.item_id} is a cut but overlaps the next shot")
            elif kind != "cut" and transition <= 0:
                issues.append(f"item {item.item_id} has a transition without an overlap")
            if transition > max_transition:
                issues.append(
                    f"item {item.item_id} has a transition longer than {max_transition:.2f} seconds"
                )
    for index, shot in enumerate(shots[:-1]):
        following = float(shots[index + 1]["seconds"])
        transition = overlap(shot)
        if transition < 0:
            issues.append(f"item {shot.get('itemId')} has a negative transition")
        elif 0 < transition < 1 / fps:
            issues.append(f"item {shot.get('itemId')} has a transition shorter than one frame")
        elif transition >= min(float(shot["seconds"]), following):
            issues.append(f"item {shot.get('itemId')} overlaps the next shot entirely")
    used_items = [str(shot.get("itemId")) for shot in shots]
    photo_uses = Counter(str(shot.get("itemId")) for shot in shots if shot.get("kind") == "photo")
    for item_id, count in photo_uses.items():
        if count > 1:
            issues.append(f"photo {item_id} is used {count} times; a photo plays once")
    pieces: dict[str, list[tuple[float, float]]] = {}
    for shot in shots:
        if shot.get("kind") == "photo":
            continue
        start = float(shot.get("sourceStartSeconds") or 0)
        end = start + float(shot.get("seconds") or 0)
        pieces.setdefault(str(shot.get("itemId")), []).append((start, end))
    for item_id, ranges in pieces.items():
        ranges.sort()
        for (_, end), (start, _) in zip(ranges, ranges[1:]):
            if start < end - 0.01:
                issues.append(f"item {item_id} uses overlapping pieces")
    if cuts.get("onePerDuplicateGroup"):
        groups = perceptual.groups(
            [(item.item_id, item.perceptual_hash, item.captured_at) for item in items.values()]
        )
        by_group: dict[str, set[str]] = {}
        for item_id in used_items:
            group = groups.get(item_id)
            if group is not None:
                by_group.setdefault(group, set()).add(item_id)
        for group, members in by_group.items():
            if len(members) > 1:
                issues.append(f"duplicate group {group} is used by {', '.join(sorted(members))}")
    total = timeline_length(shots)
    if final:
        required = set(montage.settings.get("requiredItemIds") or [])
        used = set(used_items)
        for item_id in required - used:
            issues.append(f"required item {item_id} is missing")
        target = float(montage.settings.get("targetSeconds") or 0)
        if target > 0:
            allowance = max(TARGET_ALLOWANCE_MIN, target * TARGET_ALLOWANCE)
            if abs(total - target) > allowance:
                issues.append(
                    f"the plan is {total:.1f} seconds long but the movie was ordered for "
                    f"{target:.0f} seconds"
                )
    pool = set(montage.settings.get("musicIds") or [])
    for cue in music:
        song = songs.get(str(cue.get("mediaId")))
        if song is None:
            issues.append(f"song {cue.get('mediaId')} is not in this project")
            continue
        if song.media_id not in pool:
            issues.append(f"song {song.media_id} is not among the chosen tracks")
        seconds = float(cue.get("seconds") or 0)
        start = float(cue.get("sourceStartSeconds") or 0)
        at = float(cue.get("atSeconds") or 0)
        if seconds <= 0 or start < 0 or at < 0:
            issues.append(f"song {song.media_id} has a negative or empty cue")
        if song.duration and start + seconds > song.duration + 0.05:
            issues.append(f"song {song.media_id} runs past the file")
        if use_sections:
            boundaries = _section_boundaries(song)
            if boundaries:
                if not _near_section(start, boundaries):
                    issues.append(f"song {song.media_id} starts off a section boundary")
                if not _near_section(start + seconds, boundaries):
                    issues.append(f"song {song.media_id} ends off a section boundary")
        if at + seconds > total + 0.05:
            issues.append(f"song {song.media_id} plays past the movie")
        gain = _gain(cue)
        if not 0 <= gain <= 2:
            issues.append(f"song {song.media_id} has gain outside 0..2")
        for side in ("fadeInSeconds", "fadeOutSeconds"):
            fade = float(cue.get(side) or 0)
            if fade < 0 or fade > seconds:
                issues.append(f"song {song.media_id} has {side} outside its cue")
    if issues:
        raise RuntimeError("; ".join(issues))


def _framed_size(shot: ShotCommand, source_width: int, source_height: int) -> tuple[int, int]:
    framing = shot.get("framing")
    if not framing:
        return source_width, source_height
    return (
        max(1, round(source_width * float(framing["w"]))),
        max(1, round(source_height * float(framing["h"]))),
    )


def _fit_size(
    source_width: int, source_height: int, width: int, height: int, fit: str
) -> tuple[int, int]:
    scale = (min if fit == "contain" else max)(width / source_width, height / source_height)
    return max(1, round(source_width * scale)), max(1, round(source_height * scale))


def _crop(shot: ShotCommand) -> str | None:
    framing = shot.get("framing")
    if not framing:
        return None
    return "crop=iw*{w}:ih*{h}:iw*{x}:iw*{y}".format(
        x=_f(framing["x"]), y=_f(framing["y"]), w=_f(framing["w"]), h=_f(framing["h"])
    )


def _motion(shot: ShotCommand, settings: dict) -> str:
    if shot.get("kind") not in ("photo", "audio"):
        return "none"
    chosen = shot.get("motion") or "none"
    if chosen != "none":
        return chosen
    default = (settings.get("photos") or {}).get("motion") or "none"
    return "zoom_in" if default == "auto" else default


def _zoom(motion: str, seconds: float, settings: dict, width: int, height: int) -> list[str]:
    photos = settings.get("photos") or {}
    zoom_percent = 15.0 if photos.get("zoomPct") is None else float(photos["zoomPct"])
    pan_percent = 0.0 if photos.get("panPct") is None else float(photos["panPct"])
    fps = _output(settings)["fps"]
    frames = max(1.0, seconds * fps)
    step = (zoom_percent / 100.0) / frames
    top = 1.0 + zoom_percent / 100.0
    zoom = (
        f"min(1.0+{step:.9f}*on,{top:.4f})"
        if motion == "zoom_in"
        else f"max({top:.4f}-{step:.9f}*on,1.0)"
    )
    pan = min(max(pan_percent / 100.0, 0.0), 1.0)
    if pan > 0:
        x = f"(iw-iw/zoom)*({0.5 - pan / 2:.6f}+{pan:.6f}*on/{frames:.3f})"
    else:
        x = "iw/2-(iw/zoom/2)"
    return [
        f"scale={width * ZOOM_SMOOTH}:{height * ZOOM_SMOOTH}",
        f"zoompan=z='{zoom}':x='{x}':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps={fps}",
    ]


def _color(value: str) -> str:
    return value.replace("#", "0x", 1)


def _video_graph(
    shot: ShotCommand,
    source: pathlib.Path,
    width: int,
    height: int,
    settings: dict,
    seconds: float,
    hdr: bool = False,
) -> str:
    full_width, full_height = ffmpeg.dimensions(source) or (width, height)
    # framing is disabled for now; uncomment this line and the crop line below
    # together to bring cropping back.
    # source_width, source_height = _framed_size(shot, full_width, full_height)
    source_width, source_height = full_width, full_height
    frame = settings.get("frame") or {}
    # "cover" (fill and crop) is disabled for now; uncomment the branch and the
    # fit line to bring it back.
    # fit = frame.get("fit") or "contain"
    background = frame.get("background") or "black"
    # framing is disabled for now.
    # crop = _crop(shot)
    crop = None
    motion = _motion(shot, settings)
    fps = _output(settings)["fps"]
    pre = f"{SDR}," if hdr else ""
    # if fit == "cover":
    #     cover_width, cover_height = _fit_size(
    #         source_width, source_height, width, height, "cover"
    #     )
    #     chain = [crop] if crop else []
    #     chain += [f"scale={cover_width}:{cover_height}", f"crop={width}:{height}"]
    #     if motion != "none":
    #         chain += _zoom(motion, seconds, settings, width, height)
    #     chain += ["setsar=1", f"fps={fps}"]
    #     return f"[0:v]{pre}{','.join(chain)}[v]"

    fit_width, fit_height = _fit_size(source_width, source_height, width, height, "contain")
    front: list[str] = []
    if crop:
        front.append(crop)
    front.append(f"scale={fit_width}:{fit_height}")
    if motion != "none":
        front += _zoom(motion, seconds, settings, fit_width, fit_height)
    front.append("setsar=1")

    if background == "blur":
        cover_width, cover_height = _fit_size(full_width, full_height, width, height, "cover")
        blur = 24.0 if frame.get("blurPx") is None else float(frame["blurPx"])
        blur = max(0.1, blur)
        back = [f"scale={cover_width}:{cover_height}", f"crop={width}:{height}"]
        back += [f"gblur=sigma={blur:.2f}", "setsar=1"]
        return (
            f"[0:v]{pre}split=2[bg][fg];"
            f"[bg]{','.join(back)}[back];"
            f"[fg]{','.join(front)}[front];"
            f"[back][front]overlay=(W-w)/2:(H-h)/2,fps={fps}[v]"
        )

    fill = "black" if background == "black" else _color(str(frame.get("color") or "#000000"))
    front.append(f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={fill}")
    front.append(f"fps={fps}")
    return f"[0:v]{pre}{','.join(front)}[v]"


def _clip(
    shot: ShotCommand,
    item: Item,
    cover: str | None,
    out: pathlib.Path,
    workdir: pathlib.Path,
    width: int,
    height: int,
    settings: dict,
) -> None:
    seconds = float(shot["seconds"])
    start = float(shot["sourceStartSeconds"])
    live = float(shot.get("liveLevel") or 0)
    audio = settings.get("audio") or {}
    output = _output(settings)
    live_gain = 1.0 if audio.get("liveGain") is None else float(audio["liveGain"])
    declick = EDGE_FADE if audio.get("declickMs") is None else float(audio["declickMs"]) / 1000
    normalize = bool(audio.get("normalizeClips"))
    loudness = audio.get("loudness") or {}
    source = workdir / f"source-{uuid.uuid4().hex}"
    key = (item.preview_key or item.key) if shot.get("kind") == "photo" else item.key
    storage.download(key, source)
    ffmpeg.refuse_playlists(source)
    hdr = shot.get("kind") == "video" and ffmpeg.is_hdr(source)

    if shot.get("kind") == "photo":
        picture = source
        inputs = [
            "-loop",
            "1",
            "-framerate",
            str(output["fps"]),
            "-t",
            _f(seconds),
            "-i",
            str(source),
        ]
        inputs += ["-f", "lavfi", "-t", _f(seconds), "-i", "anullsrc=r=44100:cl=stereo"]
        audio_map, audio_filter = "1:a:0", None
    elif shot.get("kind") == "video":
        picture = source
        inputs = ["-ss", _f(start), "-t", _f(seconds), "-i", str(source)]
        if live > 0 and ffmpeg.has_audio(source):
            audio_map, audio_filter = (
                "0:a:0",
                _live_audio(live * live_gain, seconds, declick, normalize, loudness),
            )
        else:
            inputs += ["-f", "lavfi", "-t", _f(seconds), "-i", "anullsrc=r=44100:cl=stereo"]
            audio_map, audio_filter = "1:a:0", None
    else:
        picture = item.cover_key or cover
        if not picture:
            raise RuntimeError(f"audio item {item.item_id} has no cover")
        image = workdir / f"cover-{uuid.uuid4().hex}"
        storage.download(picture, image)
        picture = image
        inputs = [
            "-loop",
            "1",
            "-framerate",
            str(output["fps"]),
            "-t",
            _f(seconds),
            "-i",
            str(image),
        ]
        inputs += ["-ss", _f(start), "-t", _f(seconds), "-i", str(source)]
        audio_map, audio_filter = (
            "1:a:0",
            _live_audio(live * live_gain, seconds, declick, normalize, loudness),
        )

    args = [
        *inputs,
        "-filter_complex",
        _video_graph(shot, picture, width, height, settings, seconds, hdr),
        "-map",
        "[v]",
        "-map",
        audio_map,
    ]
    if audio_filter:
        args += ["-af", audio_filter]
    if hdr:
        args += [
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
        ]
    args += [
        "-t",
        _f(seconds),
        "-r",
        str(output["fps"]),
        "-c:v",
        "libx264",
        "-preset",
        output["preset"],
        "-crf",
        output["crf"],
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        output["audio_bitrate"],
        "-ar",
        AUDIO_RATE,
        "-ac",
        "2",
        str(out),
    ]
    ffmpeg.run(*args)


def _video_duration(path: pathlib.Path) -> float | None:
    for stream in ffmpeg.probe(path).get("streams", []):
        if stream.get("codec_type") != "video":
            continue
        value = stream.get("duration")
        return float(value) if value else None
    return None


def _join(
    clips: list[pathlib.Path],
    transitions: list[tuple[str, float]],
    out: pathlib.Path,
    settings: dict,
) -> None:
    if len(clips) == 1:
        ffmpeg.run("-i", str(clips[0]), "-c", "copy", "-movflags", "+faststart", str(out))
        return
    output = _output(settings)
    fps = output["fps"]
    args: list[str] = []
    for clip in clips:
        args += ["-threads", str(JOIN_INPUT_THREADS), "-i", str(clip)]
    filters = [f"[{index}:v]settb=1/{fps}[n{index}]" for index in range(len(clips))]
    last_video, last_audio = "n0", "0:a"
    durations = [_video_duration(clip) or ffmpeg.duration(clip) or 0.0 for clip in clips]
    total = durations[0]
    for index in range(1, len(clips)):
        kind, duration = transitions[index - 1]
        video, audio = f"v{index}", f"a{index}"
        if kind == "cut" or duration <= 0:
            filters.append(f"[{last_video}][n{index}]concat=n=2:v=1:a=0[cv{index}]")
            filters.append(f"[cv{index}]settb=1/{fps}[{video}]")
            filters.append(f"[{last_audio}][{index}:a]concat=n=2:v=0:a=1[{audio}]")
            total += durations[index]
        else:
            offset = total - duration
            filters.append(
                f"[{last_video}][n{index}]xfade=transition={XFADE.get(kind, 'fade')}"
                f":duration={_f(duration)}:offset={_f(offset)}[cv{index}]"
            )
            filters.append(f"[cv{index}]settb=1/{fps}[{video}]")
            filters.append(f"[{last_audio}][{index}:a]acrossfade=d={_f(duration)}[{audio}]")
            total = total + durations[index] - duration
        last_video, last_audio = video, audio
    args += [
        "-filter_complex_threads",
        str(JOIN_FILTER_THREADS),
        "-filter_complex",
        ";".join(filters),
        "-map",
        f"[{last_video}]",
        "-map",
        f"[{last_audio}]",
        "-c:v",
        "libx264",
        "-preset",
        output["preset"],
        "-crf",
        output["crf"],
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        output["audio_bitrate"],
        "-ar",
        AUDIO_RATE,
        "-ac",
        "2",
        "-threads",
        str(JOIN_ENCODER_THREADS),
        "-movflags",
        "+faststart",
        str(out),
    ]
    ffmpeg.run(*args)


def _join_tree(
    clips: list[pathlib.Path],
    transitions: list[tuple[str, float]],
    out: pathlib.Path,
    settings: dict,
    level: int = 0,
) -> None:
    if len(clips) <= CONCAT_GROUP:
        _join(clips, transitions, out, settings)
        return
    groups = [clips[index : index + CONCAT_GROUP] for index in range(0, len(clips), CONCAT_GROUP)]
    outputs: list[pathlib.Path] = []
    boundaries: list[tuple[str, float]] = []
    for index, group in enumerate(groups):
        start = index * CONCAT_GROUP
        end = start + len(group)
        group_out = out.parent / f"group-{level}-{index}-{uuid.uuid4().hex[:8]}.mp4"
        _join(group, transitions[start : end - 1], group_out, settings)
        outputs.append(group_out)
        if index > 0:
            boundaries.append(transitions[start - 1])
    _join_tree(outputs, boundaries, out, settings, level + 1)


def _concat(
    clips: list[pathlib.Path], shots: list[ShotCommand], out: pathlib.Path, settings: dict
) -> None:
    transitions = [
        (transition_of(shots[index]), overlap(shots[index])) for index in range(len(shots) - 1)
    ]
    _join_tree(clips, transitions, out, settings)


TRIM_NOISE = "-50dB"
TRIM_MIN_SECONDS = 0.1


def _trim(path: pathlib.Path, start: float, seconds: float) -> tuple[float, float]:
    result = ffmpeg.run(
        "-ss",
        _f(start),
        "-t",
        _f(seconds),
        "-i",
        str(path),
        "-af",
        f"silencedetect=noise={TRIM_NOISE}:d=0.1",
        "-f",
        "null",
        "-",
    )
    events: list[tuple[str, float]] = []
    for line in result.stderr.splitlines():
        try:
            if "silence_start:" in line:
                events.append(("start", float(line.split("silence_start:")[1].split()[0])))
            elif "silence_end:" in line:
                events.append(("end", float(line.split("silence_end:")[1].split()[0])))
        except (ValueError, IndexError):
            continue
    leading = 0.0
    trailing = 0.0
    if events and events[0][0] == "start" and events[0][1] <= 0.05:
        for kind, value in events[1:]:
            if kind == "end":
                leading = value
                break
    if events:
        kind, value = events[-1]
        if kind == "start":
            trailing = max(0.0, seconds - value)
        elif seconds - value <= 0.05:
            for kind, value in reversed(events[:-1]):
                if kind == "start":
                    trailing = max(0.0, seconds - value)
                    break
    trimmed = seconds - leading - trailing
    if trimmed < TRIM_MIN_SECONDS:
        return start, seconds
    return start + leading, trimmed


def _music(
    plan: EditPlan,
    songs: dict[str, Song],
    total: float,
    out: pathlib.Path,
    workdir: pathlib.Path,
    settings: dict,
) -> pathlib.Path | None:
    cues = [command for command in plan if command.get("type") == "music"]
    if not cues:
        return None
    music = settings.get("music") or {}
    output = _output(settings)
    crossfade = float(music.get("crossfadeMs") or 0) / 1000
    fade_in_default = crossfade or float(music.get("fadeInMs") or 0) / 1000 or EDGE_FADE
    fade_out_default = crossfade or float(music.get("fadeOutMs") or 0) / 1000 or EDGE_FADE
    tail = float(music.get("tailMs") or 0) / 1000
    master = 1.0 if music.get("masterGain") is None else float(music["masterGain"])
    trim = bool(music.get("trimSilence"))
    inputs: list[str] = []
    chains: list[str] = []
    labels: list[str] = []
    for index, cue in enumerate(cues):
        song = songs[str(cue["mediaId"])]
        path = workdir / f"song-{uuid.uuid4().hex}"
        storage.download(song.key, path)
        ffmpeg.refuse_playlists(path)
        start = float(cue["sourceStartSeconds"])
        seconds = float(cue["seconds"])
        if trim:
            start, seconds = _trim(path, start, seconds)
        at = float(cue.get("atSeconds") or 0)
        inputs += ["-ss", _f(start), "-t", _f(seconds), "-i", str(path)]
        filters = [f"volume={_f(_gain(cue) * master)}"]
        fade_in = float(cue.get("fadeInSeconds") or 0) or fade_in_default
        fade_out = float(cue.get("fadeOutSeconds") or 0) or fade_out_default
        if at + seconds >= total - 0.05:
            fade_out = max(fade_out, min(tail, seconds))
        fade_in = min(fade_in, seconds)
        fade_out = min(fade_out, seconds)
        if fade_in > 0:
            filters.append(f"afade=t=in:st=0:d={_f(fade_in)}")
        if fade_out > 0:
            filters.append(f"afade=t=out:st={_f(max(seconds - fade_out, 0))}:d={_f(fade_out)}")
        filters.append(f"adelay={int(at * 1000)}:all=1")
        label = f"m{index}"
        chains.append(f"[{index}:a]" + ",".join(filters) + f"[{label}]")
        labels.append(f"[{label}]")
    if len(labels) == 1:
        mixed = f"{labels[0]}alimiter=limit=0.95,apad[a]"
    else:
        mixed = (
            "".join(labels)
            + f"amix=inputs={len(labels)}:normalize=0:duration=longest,"
            + "alimiter=limit=0.95,apad[a]"
        )
    ffmpeg.run(
        *inputs,
        "-filter_complex",
        ";".join(chains + [mixed]),
        "-map",
        "[a]",
        "-t",
        _f(total),
        "-c:a",
        "aac",
        "-b:a",
        output["audio_bitrate"],
        "-ar",
        AUDIO_RATE,
        "-ac",
        "2",
        str(out),
    )
    return out


def _loudness(path: pathlib.Path, audio: dict) -> str:
    loudness = audio.get("loudness") or {}
    target = float(loudness.get("targetLufs", -14.0))
    peak = float(loudness.get("truePeakDb", -1.5))
    range_ = float(loudness.get("rangeLu", 11.0))
    spec = f"loudnorm=I={_f(target)}:TP={_f(peak)}:LRA={_f(range_)}"
    result = ffmpeg.run(
        "-hide_banner", "-i", str(path), "-af", f"{spec}:print_format=json", "-f", "null", "-"
    )
    text = result.stderr
    try:
        measured = json.loads(text[text.rfind("{") : text.rfind("}") + 1])
        values = [
            float(measured[key])
            for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        ]
    except (ValueError, KeyError):
        log.warning("cannot measure the loudness of %s, the mix stays as it is", path)
        return spec
    if not all(math.isfinite(value) for value in values):
        log.info("%s is too quiet to measure, the mix stays as it is", path)
        return spec
    return (
        f"{spec}:measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
        f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
        f":offset={measured['target_offset']}:linear=true"
    )


def _final(
    base: pathlib.Path,
    music: pathlib.Path | None,
    out: pathlib.Path,
    settings: dict,
    workdir: pathlib.Path,
) -> None:
    audio = settings.get("audio") or {}
    output = _output(settings)
    ratio = audio.get("musicToLiveMaxRatio")
    if music is not None and ratio is not None:
        capped = workdir / "music-capped.m4a"
        mix.cap_music(base, music, float(ratio), capped, workdir)
        music = capped
    if music is None:
        ffmpeg.run(
            "-i",
            str(base),
            "-af",
            _loudness(base, audio),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            output["audio_bitrate"],
            "-ar",
            AUDIO_RATE,
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(out),
        )
        return
    mixed = out.parent / "mix.m4a"
    ducking = audio.get("ducking") or {}
    threshold = float(ducking.get("threshold", DUCK_THRESHOLD))
    duck_ratio = float(ducking.get("ratio", DUCK_RATIO))
    attack = float(ducking.get("attackMs", DUCK_ATTACK))
    release = float(ducking.get("releaseMs", DUCK_RELEASE))
    ffmpeg.run(
        "-i",
        str(base),
        "-i",
        str(music),
        "-filter_complex",
        (
            "[0:a]asplit=2[live][voice];"
            f"[1:a][voice]sidechaincompress=threshold={_f(threshold)}:ratio={_f(duck_ratio)}"
            f":attack={_f(attack)}:release={_f(release)}[ducked];"
            "[live][ducked]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[a]"
        ),
        "-map",
        "[a]",
        "-c:a",
        "aac",
        "-b:a",
        output["audio_bitrate"],
        "-ar",
        AUDIO_RATE,
        "-ac",
        "2",
        str(mixed),
    )
    ffmpeg.run(
        "-i",
        str(base),
        "-i",
        str(mixed),
        "-filter_complex",
        f"[1:a]{_loudness(mixed, audio)}[a]",
        "-map",
        "0:v",
        "-map",
        "[a]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        output["audio_bitrate"],
        "-ar",
        AUDIO_RATE,
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(out),
    )


def _poster(final: pathlib.Path, total: float, out: pathlib.Path) -> None:
    at = min(1.0, max(total / 3, 0.0))
    ffmpeg.run(
        "-ss",
        _f(at),
        "-i",
        str(final),
        "-frames:v",
        "1",
        "-vf",
        "scale='min(640,iw)':-2",
        "-q:v",
        "3",
        str(out),
    )


def _preview(final: pathlib.Path, out: pathlib.Path) -> None:
    ffmpeg.run(
        "-i",
        str(final),
        "-vf",
        "scale=-2:'min(720,ih)'",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "26",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-movflags",
        "+faststart",
        str(out),
    )


def _meta(width: int | None, height: int | None, duration: float | None) -> dict:
    return {
        "dimensions": {"width": width, "height": height} if width and height else None,
        "duration": duration,
        "at": None,
        "place": None,
        "camera": None,
    }


def _store(
    conn: psycopg.Connection,
    montage: Montage,
    final: pathlib.Path,
    poster: pathlib.Path,
    preview: pathlib.Path,
    total: float,
    width: int,
    height: int,
) -> None:
    movie_id = uuid.uuid5(uuid.NAMESPACE_URL, f"remember:montage:{montage.id}:movie")
    original_id = uuid.uuid5(uuid.NAMESPACE_URL, f"remember:montage:{montage.id}:video")
    compressed_id = uuid.uuid5(uuid.NAMESPACE_URL, f"remember:montage:{montage.id}:compressed")
    preview_id = uuid.uuid5(uuid.NAMESPACE_URL, f"remember:montage:{montage.id}:poster")
    poster_width, poster_height = ffmpeg.dimensions(poster) or (None, None)
    preview_width, preview_height = ffmpeg.dimensions(preview) or (None, None)
    preview_length = ffmpeg.duration(preview) or total
    files = [
        (original_id, "video", "mp4", final, width, height, total),
        (compressed_id, "video", "mp4", preview, preview_width, preview_height, preview_length),
        (preview_id, "photo", "jpeg", poster, poster_width, poster_height, None),
    ]
    keys = [storage.media_key(str(media_id), fmt) for media_id, _, fmt, _, _, _, _ in files]
    # Ролик занимает место в воспоминании один раз; повторная сборка перезаписывает те же файлы.
    previous = conn.execute(
        "select bytes from media_items where id = %s", (original_id,)
    ).fetchone()
    try:
        for media_id, _, fmt, path, _, _, _ in files:
            key = storage.media_key(str(media_id), fmt)
            storage.upload(path, key, f"{'image' if fmt == 'jpeg' else 'video'}/{fmt}")
        with conn.transaction():
            for media_id, kind, fmt, path, w, h, duration in files:
                conn.execute(
                    """
                    insert into media_items (id, kind, storage_key, format, bytes, meta)
                    values (%s, %s, %s, %s, %s, %s)
                    on conflict (id) do update set
                        kind = excluded.kind,
                        storage_key = excluded.storage_key,
                        format = excluded.format,
                        bytes = excluded.bytes,
                        meta = excluded.meta
                    """,
                    (
                        media_id,
                        kind,
                        storage.media_key(str(media_id), fmt),
                        fmt,
                        path.stat().st_size,
                        Jsonb(_meta(w, h, duration)),
                    ),
                )
            conn.execute("delete from movies where montage_id = %s", (montage.id,))
            if previous is None:
                conn.execute(
                    "update projects set storage_used = storage_used + %s where id = %s",
                    (final.stat().st_size, montage.project_id),
                )
            conn.execute(
                """
                insert into movies (
                    id, name, project_id, created_by, montage_id,
                    original_id, compressed_id, preview_id
                )
                values (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    movie_id,
                    montage.title,
                    montage.project_id,
                    montage.created_by,
                    montage.id,
                    original_id,
                    compressed_id,
                    preview_id,
                ),
            )
            landed = conn.execute(
                "update montages set status = 'done', error = null where id = %s", (montage.id,)
            ).rowcount
            if not landed:
                raise RuntimeError(f"montage {montage.id} went away during assembly")
    except Exception:
        for key in keys:
            storage.delete(key)
        raise


def validate(
    conn: psycopg.Connection, montage_id: uuid.UUID, plan: EditPlan, final: bool = True
) -> None:
    montage = _load(conn, montage_id)
    shots = [command for command in plan if command.get("type") == "shot"]
    items = _items(conn, [str(shot["itemId"]) for shot in shots])
    songs = _songs(conn, [str(cue["mediaId"]) for cue in plan if cue.get("type") == "music"])
    settings = advance.resolve(montage.settings.get("advanceSettings"))
    _validate(plan, montage, items, songs, settings, final)


def validate_music(
    conn: psycopg.Connection, montage_id: uuid.UUID, cues: EditPlan, final: bool = True
) -> None:
    montage = _load(conn, montage_id)
    row = conn.execute(
        "select manifest -> 'editingParams' -> 'commands' from montages where id = %s",
        (montage_id,),
    ).fetchone()
    commands = row[0] if row and isinstance(row[0], list) else []
    shots = [
        command
        for command in commands
        if isinstance(command, dict) and command.get("type") == "shot"
    ]
    if not shots:
        raise RuntimeError("the picture plan is missing")
    plan: EditPlan = [*shots, *cues]
    items = _items(conn, [str(shot.get("itemId")) for shot in shots])
    songs = _songs(conn, [str(cue.get("mediaId")) for cue in cues])
    settings = advance.resolve(montage.settings.get("advanceSettings"))
    _validate(plan, montage, items, songs, settings, final)


def render(conn: psycopg.Connection, montage_id: uuid.UUID, plan: EditPlan) -> None:
    montage = _load(conn, montage_id)
    shots = [command for command in plan if command.get("type") == "shot"]
    item_ids = [str(shot["itemId"]) for shot in shots]
    items = _items(conn, item_ids)
    gone = [item_id for item_id in item_ids if item_id not in items]
    if gone:
        raise storage.MissingObject(f"item {gone[0]} is gone")
    song_ids = [str(cue["mediaId"]) for cue in plan if cue.get("type") == "music"]
    songs = _songs(conn, song_ids)
    gone = [media_id for media_id in song_ids if media_id not in songs]
    if gone:
        raise storage.MissingObject(f"song {gone[0]} is gone")
    advance_settings = advance.resolve(montage.settings.get("advanceSettings"))
    _validate(plan, montage, items, songs, advance_settings)

    dimensions = montage.settings.get("dimensions") or {}
    width, height = int(dimensions.get("width") or 1080), int(dimensions.get("height") or 1920)
    cover = _cover(conn)

    with tempfile.TemporaryDirectory() as directory:
        workdir = pathlib.Path(directory)
        clips = []
        for index, shot in enumerate(shots):
            clip = workdir / f"clip-{index}.mp4"
            _clip(
                shot,
                items[str(shot["itemId"])],
                cover,
                clip,
                workdir,
                width,
                height,
                advance_settings,
            )
            clips.append(clip)
        base = workdir / "base.mp4"
        _concat(clips, shots, base, advance_settings)
        total = ffmpeg.duration(base) or timeline_length(shots)
        music = _music(plan, songs, total, workdir / "music.m4a", workdir, advance_settings)
        final = workdir / "final.mp4"
        _final(base, music, final, advance_settings, workdir)
        total = ffmpeg.duration(final) or total
        poster = workdir / "poster.jpg"
        _poster(final, total, poster)
        preview = workdir / "preview.mp4"
        _preview(final, preview)
        _store(conn, montage, final, poster, preview, total, width, height)

    log.info("montage %s is ready: %.1f seconds", montage_id, total)
    notify.ready(montage_id)


if __name__ == "__main__":
    import shutil
    import wave

    import numpy as np

    def sample_shot(item: Item, start: float, seconds: float) -> ShotCommand:
        return {
            "type": "shot",
            "itemId": item.item_id,
            "mediaId": item.media_id,
            "kind": item.kind,
            "sourceStartSeconds": start,
            "seconds": seconds,
            "liveLevel": 0.0,
            "framing": None,
            "motion": "none",
            "transition": "cut",
            "transitionSeconds": 0.0,
            "role": "action",
        }

    def checked(plan: EditPlan) -> str:
        try:
            _validate(plan, montage, items, {}, settings)
        except RuntimeError as exc:
            return str(exc)
        return ""

    photo = Item("p", "mp", "photo", "key", None, None, None, "", None)
    video = Item("v", "mv", "video", "key", 60.0, None, None, "", None)
    items = {"p": photo, "v": video}
    montage = Montage(
        uuid.uuid4(),
        uuid.uuid4(),
        uuid.uuid4(),
        "sample",
        {"includeItemIds": ["p", "v"], "requiredItemIds": [], "targetSeconds": 0, "musicIds": []},
    )
    settings = dict(advance.resolve(None))
    settings["cuts"]["photos"] = {"minDurationMs": 1000, "maxDurationMs": 5000}
    settings["cuts"]["videos"] = {"minDurationMs": 1000, "maxDurationMs": 8000}

    assert "photo p is used 2 times" in checked(
        [sample_shot(photo, 0, 2), sample_shot(photo, 0, 2)]
    )
    assert checked([sample_shot(video, 0, 3), sample_shot(video, 10, 3)]) == ""
    assert "overlapping pieces" in checked([sample_shot(video, 0, 3), sample_shot(video, 2, 3)])
    assert "longer than 8.00 seconds" in checked([sample_shot(video, 0, 9)])
    assert "shorter than 1.00 seconds" in checked([sample_shot(video, 0, 0.5)])

    music_montage = Montage(
        uuid.uuid4(),
        uuid.uuid4(),
        uuid.uuid4(),
        "sample",
        {
            "includeItemIds": ["p", "v"],
            "requiredItemIds": [],
            "targetSeconds": 0,
            "musicIds": ["sm"],
        },
    )
    song = Song("sm", "key", 10.0, None)
    base = [sample_shot(video, 0, 3), sample_shot(video, 10, 3)]
    cue: EditPlan = [
        {
            "type": "music",
            "songId": "sm",
            "mediaId": "sm",
            "sourceStartSeconds": 0.0,
            "seconds": 3.0,
            "atSeconds": 0.0,
            "gain": 1.0,
            "fadeInSeconds": 0.5,
            "fadeOutSeconds": 0.5,
        }
    ]
    _validate([*base, *cue], music_montage, items, {"sm": song}, settings)
    _validate([*base, *cue], music_montage, items, {"sm": song}, settings, final=False)
    try:
        _validate([*base, *cue], montage, items, {"sm": song}, settings)
    except RuntimeError as exc:
        assert "not among the chosen tracks" in str(exc)
    else:
        raise AssertionError("a song outside the chosen tracks must be refused")
    late: EditPlan = [{**cue[0], "atSeconds": 5.0}]
    try:
        _validate([*base, *late], music_montage, items, {"sm": song}, settings)
    except RuntimeError as exc:
        assert "plays past the movie" in str(exc)
    else:
        raise AssertionError("a cue past the end of the film must be refused")

    original_dimensions = ffmpeg.dimensions
    ffmpeg.dimensions = lambda _path: (1280, 720)
    try:
        framed = {**sample_shot(video, 0, 3), "framing": {"x": 0.3, "y": 0, "w": 0.316, "h": 1}}
        graph = _video_graph(framed, pathlib.Path("source"), 1080, 1920, settings, 3.0)
        assert "crop=iw*0.316" not in graph, graph
    finally:
        ffmpeg.dimensions = original_dimensions

    with tempfile.TemporaryDirectory() as directory:
        work = pathlib.Path(directory)
        clips = []
        join_shots = []
        for index in range(CONCAT_GROUP + 1):
            clip = work / f"join-{index}.mp4"
            ffmpeg.run(
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=1:r=30",
                "-f",
                "lavfi",
                "-i",
                "sine=f=440:d=1",
                "-shortest",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                AUDIO_RATE,
                "-ac",
                "2",
                str(clip),
            )
            clips.append(clip)
            transition = "dissolve" if index % 2 == 0 and index < CONCAT_GROUP else "cut"
            join_shots.append(
                {
                    **sample_shot(video, 0, 1.0),
                    "transition": transition,
                    "transitionSeconds": 0.2 if transition == "dissolve" else 0.0,
                }
            )
        joined = work / "joined.mp4"
        _concat(clips, join_shots, joined, settings)
        joined_duration = ffmpeg.duration(joined) or 0.0
        dissolves = sum(1 for shot in join_shots[:-1] if shot["transition"] == "dissolve")
        expected = len(clips) - dissolves * 0.2
        assert abs(joined_duration - expected) < 0.25, joined_duration

    with tempfile.TemporaryDirectory() as directory:
        work = pathlib.Path(directory)
        tone = work / "song.wav"
        ffmpeg.run("-f", "lavfi", "-i", "sine=f=300:d=4", "-ar", AUDIO_RATE, "-ac", "2", str(tone))

        def download(_key, path):
            shutil.copy(tone, path)

        original = storage.download
        storage.download = download
        try:
            plan: EditPlan = [
                {
                    "type": "music",
                    "songId": "s",
                    "mediaId": "s",
                    "sourceStartSeconds": 0.0,
                    "seconds": 4.0,
                    "atSeconds": 0.0,
                    "gain": 1.0,
                    "fadeInSeconds": 0.0,
                    "fadeOutSeconds": 0.0,
                }
            ]
            music = _music(
                plan,
                {"s": Song("s", "key", 4.0, None)},
                4.0,
                work / "music.m4a",
                work,
                advance.resolve(None),
            )
            assert music is not None
            base = work / "base.mp4"
            ffmpeg.run(
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=4:r=30",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=44100:cl=stereo",
                "-t",
                "4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(base),
            )
            final = work / "final.mp4"
            _final(base, music, final, advance.resolve(None), work)
            assert abs((ffmpeg.duration(final) or 0) - 4.0) < 0.2

            def rms(from_second: float) -> float:
                wav = work / f"rms-{from_second}.wav"
                ffmpeg.run(
                    "-ss",
                    f"{from_second}",
                    "-t",
                    "0.2",
                    "-i",
                    str(final),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(wav),
                )
                with wave.open(str(wav)) as file:
                    data = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
                return float(np.sqrt(((data / 32768) ** 2).mean()))

            assert rms(3.8) < rms(2.0) * 0.5, (rms(3.8), rms(2.0))

            song = Song("s", "key", 4.0, {"sounds": [{"secStart": 0, "secEnd": 4}]})
            assert _section_boundaries(song) == [0.0, 4.0]
            assert _near_section(0.5, [0.0, 4.0])
            assert not _near_section(1.5, [0.0, 4.0])
        finally:
            storage.download = original

        hdr = work / "hdr.mp4"
        ffmpeg.run(
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x64:d=1:r=30",
            "-vf",
            "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc",
            "-pix_fmt",
            "yuv420p10le",
            "-c:v",
            "libx264",
            str(hdr),
        )
        assert ffmpeg.is_hdr(hdr)
        hdr_shot: ShotCommand = {
            "type": "shot",
            "itemId": "i",
            "mediaId": "m",
            "kind": "video",
            "sourceStartSeconds": 0.0,
            "seconds": 1.0,
            "liveLevel": 0,
            "framing": None,
            "motion": "none",
            "transition": "cut",
            "transitionSeconds": 0,
            "role": "action",
        }
        graph = _video_graph(hdr_shot, hdr, 64, 64, advance.resolve(None), 1.0, True)
        assert graph.startswith("[0:v]") and SDR in graph
        assert SDR not in _video_graph(hdr_shot, hdr, 64, 64, advance.resolve(None), 1.0, False)
    print("ok")
