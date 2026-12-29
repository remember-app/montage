"""Музыкальный план: можно набирать кусками и переписывать хвост; «готово» проверит весь план."""

import json

from src.harness.tools.context import ToolContext
from src.harness.tools.parts import splice
from src.integrations.ai import ToolCall, ToolResult
from src.movie import editor


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    cues = call.arguments.get("cues")
    if not isinstance(cues, list):
        return _error(call, "cues must be an array")
    for index, cue in enumerate(cues):
        if not isinstance(cue, dict) or cue.get("type") != "music":
            return _error(call, f"cue {index} must be an object with type 'music'")
        if not isinstance(cue.get("mediaId"), str) or not cue.get("mediaId"):
            return _error(call, f"cue {index} has no mediaId")
        if not isinstance(cue.get("songId"), str) or not cue.get("songId"):
            return _error(call, f"cue {index} has no songId")
    try:
        draft = splice(context.music_draft, call.arguments.get("from"), cues)
    except ValueError as exc:
        return _error(call, str(exc))
    try:
        editor.validate_music(context.conn, context.montage_id, draft, final=False)
    except RuntimeError as exc:
        return _errors(call, exc)
    context.music_draft = draft
    return ToolResult(call.id, json.dumps(_progress(draft), ensure_ascii=False), name=call.name)


def finish(context: ToolContext) -> None:
    cues = list(context.music_draft)
    editor.validate_music(context.conn, context.montage_id, cues)
    landed = context.conn.execute(
        """
        update montages
        set manifest = jsonb_set(
                coalesce(manifest, '{}'::jsonb), '{musicParams}',
                jsonb_build_object(
                    'cues', %s::jsonb,
                    'versions', jsonb_build_array(%s::jsonb)
                ),
                true
            )
        where id = %s
        """,
        (json.dumps(cues), json.dumps(cues), context.montage_id),
    ).rowcount
    if not landed:
        raise RuntimeError("the montage went away")


def _progress(draft: list[dict]) -> dict:
    seconds = sum(float(cue.get("seconds") or 0) for cue in draft)
    return {
        "ok": True,
        "cues": len(draft),
        "songs": len({str(cue.get("mediaId")) for cue in draft}),
        "seconds": round(seconds, 2),
        "nextFrom": len(draft),
    }


def _errors(call: ToolCall, exc: RuntimeError) -> ToolResult:
    errors = [part for part in str(exc).split("; ") if part]
    return ToolResult(
        call.id,
        json.dumps({"ok": False, "errors": errors}, ensure_ascii=False),
        is_error=True,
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
    from src.movie.preparation import Order

    class Result:
        rowcount = 1

    class Conn:
        def __init__(self):
            self.args = None

        def execute(self, _sql, args):
            self.args = args
            return Result()

    cues = [
        {
            "type": "music",
            "songId": "s1",
            "mediaId": "song-1",
            "sourceStartSeconds": 0.0,
            "seconds": 5.0,
            "atSeconds": 0.0,
            "gain": 1.0,
            "fadeInSeconds": 0.5,
            "fadeOutSeconds": 0.5,
        },
        {
            "type": "music",
            "songId": "s1",
            "mediaId": "song-1",
            "sourceStartSeconds": 5.0,
            "seconds": 4.0,
            "atSeconds": 5.0,
            "gain": 1.0,
            "fadeInSeconds": 0.5,
            "fadeOutSeconds": 0.5,
        },
    ]
    conn = Conn()
    context = ToolContext(conn, "montage", 0, LOW, Order({}, {}, [], []), {}, {})
    original = editor.validate_music
    seen = []

    def fake_validate(_conn, _montage, plan, final=True):
        seen.append((plan, final))
        if any(cue.get("mediaId") == "bad" for cue in plan):
            raise RuntimeError("song bad is not in this project; bad music")

    editor.validate_music = fake_validate
    try:
        first = run(context, ToolCall("c1", "music_update", {"cues": [cues[0]]}))
        payload = json.loads(first.text)
        assert payload["ok"] and payload["cues"] == 1 and payload["seconds"] == 5.0
        assert payload["nextFrom"] == 1 and seen[-1][1] is False
        second = run(context, ToolCall("c2", "music_update", {"cues": [cues[1]]}))
        assert json.loads(second.text)["cues"] == 2
        tail = run(context, ToolCall("c3", "music_update", {"cues": [cues[1]], "from": 1}))
        assert json.loads(tail.text)["cues"] == 2
        refused = run(
            context, ToolCall("c4", "music_update", {"cues": [{**cues[0], "mediaId": "bad"}]})
        )
        assert refused.is_error and json.loads(refused.text)["errors"][0].startswith("song bad")
        assert len(context.music_draft) == 2
        finish(context)
        assert seen[-1][1] is True and json.loads(conn.args[0]) == cues
        empty = run(context, ToolCall("c5", "music_update", {"cues": [], "from": 0}))
        assert json.loads(empty.text)["cues"] == 0
        bad = run(context, ToolCall("c6", "music_update", {"cues": [{"type": "shot"}]}))
        assert bad.is_error and "type 'music'" in json.loads(bad.text)["error"]
    finally:
        editor.validate_music = original
    print("ok")
