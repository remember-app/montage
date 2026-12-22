import json

from src.harness.tools.context import ToolContext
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
    if len(context.versions) >= context.policy.max_plan_versions:
        return _error(
            call,
            f"at most {context.policy.max_plan_versions} music plan versions; "
            "finish with the current one",
        )
    try:
        editor.validate_music(context.conn, context.montage_id, cues)
    except RuntimeError as exc:
        errors = [part for part in str(exc).split("; ") if part]
        return ToolResult(
            call.id,
            json.dumps({"ok": False, "errors": errors}, ensure_ascii=False),
            is_error=True,
            name=call.name,
        )
    version = len(context.versions) + 1
    landed = context.conn.execute(
        """
        update montages
        set manifest = jsonb_set(
                coalesce(manifest, '{}'::jsonb), '{musicParams}',
                jsonb_build_object(
                    'cues', %s::jsonb,
                    'versions',
                    coalesce(manifest->'musicParams'->'versions', '[]'::jsonb) || %s::jsonb
                )
            )
        where id = %s
        """,
        (json.dumps(cues), json.dumps([cues]), context.montage_id),
    ).rowcount
    if not landed:
        return _error(call, "the montage went away")
    context.versions.append(cues)
    return ToolResult(
        call.id,
        json.dumps({"ok": True, "version": version, "cues": len(cues)}, ensure_ascii=False),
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
        }
    ]
    conn = Conn()
    context = ToolContext(conn, "montage", 0, LOW, Order({}, {}, [], []), {}, {})
    original = editor.validate_music
    editor.validate_music = lambda *_args, **_kwargs: None
    try:
        ok = run(context, ToolCall("c1", "music_set", {"cues": cues}))
        payload = json.loads(ok.text)
        assert payload == {"ok": True, "version": 1, "cues": 1}
        assert context.versions == [cues]
        assert conn.args[0] == json.dumps(cues)
        empty = run(context, ToolCall("c2", "music_set", {"cues": []}))
        assert json.loads(empty.text) == {"ok": True, "version": 2, "cues": 0}
        bad = run(context, ToolCall("c3", "music_set", {"cues": [{"type": "shot"}]}))
        assert bad.is_error
    finally:
        editor.validate_music = original
    print("ok")
