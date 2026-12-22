import json

from src.harness.tools.context import ToolContext
from src.integrations.ai import ToolCall, ToolResult


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    item_id = call.arguments.get("itemId")
    if not isinstance(item_id, str) or not item_id:
        return _error(call, "itemId must be a string")
    if context.brief is not None:
        allowed = {
            str(moment.get("itemId"))
            for moment in context.brief.get("moments") or []
            if isinstance(moment, dict)
        }
        if item_id not in allowed:
            return _error(call, f"item {item_id} is not in the director's brief")
    shot = context.shots.get(item_id)
    if shot is None:
        return _error(call, f"item {item_id} is not in this order")
    required = {
        str(one) for one in context.order.settings.get("requiredItemIds") or []
    }
    entry = {
        "itemId": shot.item_id,
        "mediaId": shot.media_id,
        "kind": shot.kind,
        "capturedAt": shot.captured_at,
        "place": shot.place_text,
        "orientation": shot.orientation,
        "durationSeconds": shot.duration,
        "comment": shot.comment,
        "labels": shot.labels,
        "required": shot.item_id in required,
    }
    entry.update(shot.analysis or {})
    return ToolResult(
        call.id,
        json.dumps({"ok": True, "item": entry}, ensure_ascii=False),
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
    import dataclasses

    from src.harness.policies import LOW
    from src.harness.tools.context import ToolContext
    from src.movie.preparation import Order, ShotRow

    def shot(item: str, kind: str = "photo") -> ShotRow:
        return ShotRow(
            item,
            f"media-{item}",
            kind,
            "the note",
            {
                "level": "high",
                "summary": "a moment",
                "description": "d" * 2000,
                "scoreImportance": 7,
                "scoreQuality": 6,
                "tags": {"light": "warm"},
                "frames": [{"secStart": 0, "secEnd": 2, "description": "frame"}],
                "sounds": [{"secStart": 0, "secEnd": 2, "description": "music"}],
                "words": [{"secStart": 0, "secEnd": 2, "description": "word"}],
            },
            2.0,
            1080,
            1920,
            None,
            "thumb",
            "0000000000000000",
            "original",
            ["family"],
        )

    order = Order({"requiredItemIds": ["a"]}, {}, [shot("a"), shot("b", "video")], [])
    context = ToolContext(None, None, 0, LOW, order, {s.item_id: s for s in order.shots}, {})
    result = run(context, ToolCall("c1", "get_analysis", {"itemId": "a"}))
    payload = json.loads(result.text)
    item = payload["item"]
    assert payload["ok"] and item["required"] is True
    assert len(item["description"]) == 2000
    assert item["frames"][0]["description"] == "frame"
    assert item["sounds"][0]["description"] == "music"
    assert item["words"][0]["description"] == "word"
    assert item["comment"] == "the note" and item["labels"] == ["family"]
    missing = run(context, ToolCall("c2", "get_analysis", {"itemId": "nope"}))
    assert missing.is_error
    editor = dataclasses.replace(context, role="editor", brief={"moments": [{"itemId": "a"}]})
    allowed = run(editor, ToolCall("c3", "get_analysis", {"itemId": "a"}))
    assert json.loads(allowed.text)["ok"]
    outside = run(editor, ToolCall("c4", "get_analysis", {"itemId": "b"}))
    assert outside.is_error and "not in the director's brief" in json.loads(outside.text)["error"]
    print("ok")
