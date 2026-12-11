"""Прослушивание звука: песни, а на старших уровнях — и видео."""

import json
import pathlib
import tempfile

from src.harness.tools.context import ToolContext
from src.integrations import ffmpeg, storage
from src.integrations.ai import Blob, ToolCall, ToolResult

EXCERPT_SECONDS = 20


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    ids = call.arguments.get("mediaIds")
    if not isinstance(ids, list) or not ids or any(not isinstance(one, str) for one in ids):
        return _error(call, "mediaIds must be a non-empty array of strings")
    fresh, seen = [], set()
    for media_id in ids:
        entry, problem = _target(context, media_id)
        if problem is not None:
            return _error(call, problem)
        if media_id in context.inspected or media_id in seen:
            continue
        seen.add(media_id)
        fresh.append(entry)
    if not fresh:
        return ToolResult(
            call.id,
            json.dumps(
                {"ok": True, "loaded": [], "note": "already in the conversation"},
                ensure_ascii=False,
            ),
            name=call.name,
        )
    if len(context.inspected) + len(fresh) > context.policy.max_distinct_tracks:
        return _error(
            call, f"at most {context.policy.max_distinct_tracks} different files per montage"
        )

    blobs, loaded = [], []
    with tempfile.TemporaryDirectory() as directory:
        for entry in fresh:
            source = pathlib.Path(directory) / f"source-{entry['mediaId']}"
            clip = pathlib.Path(directory) / f"clip-{entry['mediaId']}.m4a"
            storage.download(entry["key"], source)
            start = min(30.0, max(0.0, (entry["durationSeconds"] or 0) / 3))
            ffmpeg.run(
                "-ss",
                f"{start:.3f}",
                "-t",
                str(EXCERPT_SECONDS),
                "-i",
                str(source),
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                str(clip),
            )
            blobs.append(Blob("audio/mp4", clip.read_bytes()))
            loaded.append(
                {key: value for key, value in entry.items() if key != "key" and value is not None}
                | {"excerptSeconds": EXCERPT_SECONDS}
            )
    context.inspected.update(entry["mediaId"] for entry in fresh)
    return ToolResult(
        call.id,
        json.dumps({"ok": True, "loaded": loaded}, ensure_ascii=False),
        tuple(blobs),
        name=call.name,
    )


def _target(context: ToolContext, media_id: str) -> tuple[dict, str | None]:
    song = context.songs.get(media_id)
    if song is not None:
        return (
            {
                "mediaId": song.media_id,
                "songId": song.song_id,
                "name": song.name,
                "durationSeconds": song.duration,
                "key": song.key,
            },
            None,
        )
    shot = next((one for one in context.shots.values() if one.media_id == media_id), None)
    if shot is None or shot.kind == "photo":
        return {}, f"{media_id} is not a song or a video in this montage"
    if not context.policy.inspect_shots:
        return {}, f"{media_id} is a {shot.kind}; this level listens to songs only"
    return (
        {
            "mediaId": shot.media_id,
            "itemId": shot.item_id,
            "kind": shot.kind,
            "durationSeconds": shot.duration,
            "key": shot.listen_key or shot.key,
        },
        None,
    )


def _error(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(
        call.id,
        json.dumps({"ok": False, "error": message}, ensure_ascii=False),
        is_error=True,
        name=call.name,
    )


if __name__ == "__main__":
    from src.harness.policies import LOW, MEDIUM
    from src.harness.tools.context import ToolContext
    from src.movie.preparation import Order, ShotRow, SongRow

    def song(index: int) -> SongRow:
        return SongRow(
            f"song-{index}", f"media-{index}", f"track {index}", "author", 2.0, {}, "key", "mp3"
        )

    def shot(index: int) -> ShotRow:
        return ShotRow(
            f"item-{index}",
            f"shot-{index}",
            "video",
            None,
            {},
            3.0,
            1080,
            1920,
            None,
            "thumb",
            "0000000000000000",
            "original",
            [],
            None,
            f"listen-{index}",
        )

    songs = [song(index) for index in range(1, 5)]
    shots = [shot(1), shot(2)]
    order = Order({}, {}, shots, songs)
    context = ToolContext(
        None,
        None,
        0,
        LOW,
        order,
        {one.item_id: one for one in shots},
        {one.media_id: one for one in songs},
    )

    original = storage.download
    original_run = ffmpeg.run
    downloaded: list[str] = []
    storage.download = lambda key, path: downloaded.append(key) or path.write_bytes(b"audio")
    ffmpeg.run = lambda *args: pathlib.Path(args[-1]).write_bytes(b"clip")
    try:
        first = run(context, ToolCall("c1", "inspect", {"mediaIds": ["media-1", "media-2"]}))
        assert json.loads(first.text)["ok"] and len(first.blobs) == 2
        again = run(context, ToolCall("c2", "inspect", {"mediaIds": ["media-1"]}))
        assert json.loads(again.text)["loaded"] == []
        refused_song = run(context, ToolCall("c3", "inspect", {"mediaIds": ["media-3", "media-4"]}))
        assert refused_song.is_error, "the fourth different track must be refused"
        refused_video = run(context, ToolCall("c4", "inspect", {"mediaIds": ["shot-1"]}))
        assert refused_video.is_error, "low listens to songs only"
        unknown = run(context, ToolCall("c5", "inspect", {"mediaIds": ["unknown"]}))
        assert unknown.is_error

        context.policy = MEDIUM
        video = run(context, ToolCall("c6", "inspect", {"mediaIds": ["shot-1"]}))
        payload = json.loads(video.text)
        assert payload["ok"] and payload["loaded"][0]["itemId"] == "item-1"
        assert "listen-1" in downloaded
    finally:
        storage.download = original
        ffmpeg.run = original_run
    print("ok")
