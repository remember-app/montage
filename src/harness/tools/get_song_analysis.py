import json

from src.harness.tools.context import ToolContext
from src.integrations.ai import ToolCall, ToolResult


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    media_id = call.arguments.get("mediaId")
    if not isinstance(media_id, str) or not media_id:
        return _error(call, "mediaId must be a string")
    song = context.songs.get(media_id)
    if song is None:
        return _error(call, f"song {media_id} is not in the music block of this order")
    entry = {
        "songId": song.song_id,
        "mediaId": song.media_id,
        "name": song.name,
        "author": song.author,
        "durationSeconds": song.duration,
    }
    entry.update(song.analysis or {})
    return ToolResult(
        call.id,
        json.dumps({"ok": True, "song": entry}, ensure_ascii=False),
        name=call.name,
    )


def _error(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(
        call.id,
        json.dumps({"ok": False, "error": message}, ensure_ascii=False),
        is_error=True,
        name=call.name,
    )


if __name__ == "__main__":
    from src.harness.policies import LOW
    from src.harness.tools.context import ToolContext
    from src.movie.preparation import Order, SongRow

    song = SongRow(
        "s1",
        "song-1",
        "Track",
        "Artist",
        30.0,
        {
            "level": "high",
            "summary": "a song",
            "description": "d" * 1500,
            "score": 8,
            "tags": {"bpm": "120"},
            "sounds": [{"secStart": 0, "secEnd": 15, "description": "verse"}],
            "words": [{"secStart": 0, "secEnd": 5, "description": "la la"}],
        },
        "key",
        "m4a",
    )
    order = Order({}, {}, [], [song])
    context = ToolContext(None, None, 0, LOW, order, {}, {song.media_id: song})
    result = run(context, ToolCall("c1", "get_song_analysis", {"mediaId": "song-1"}))
    payload = json.loads(result.text)
    item = payload["song"]
    assert payload["ok"] and item["name"] == "Track" and item["score"] == 8
    assert item["sounds"][0]["description"] == "verse" and len(item["description"]) == 1500
    missing = run(context, ToolCall("c2", "get_song_analysis", {"mediaId": "nope"}))
    assert missing.is_error
    print("ok")
