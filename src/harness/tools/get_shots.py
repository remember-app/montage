import json

from src.harness.tools.context import ToolContext
from src.integrations.ai import ToolCall, ToolResult

BATCH_LIMIT = 100


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    ids = call.arguments.get("itemIds")
    if not isinstance(ids, list) or not ids or any(not isinstance(one, str) for one in ids):
        return _error(call, "itemIds must be a non-empty array of strings")
    if len(ids) > BATCH_LIMIT:
        return _error(call, f"at most {BATCH_LIMIT} ids per call")
    allowed = _brief_items(context)
    items, missing, refused = [], [], []
    for item_id in ids:
        if allowed is not None and item_id not in allowed:
            refused.append(item_id)
            continue
        shot = context.shots.get(item_id)
        if shot is None:
            missing.append(item_id)
            continue
        entry = {"itemId": shot.item_id}
        description = _description(shot)
        if description is not None:
            entry["description"] = description
        items.append(entry)
    if refused:
        return _error(call, f"items not in the director's brief: {', '.join(refused)}")
    return ToolResult(
        call.id,
        json.dumps({"ok": True, "items": items, "missing": missing}, ensure_ascii=False),
        name=call.name,
    )


def _brief_items(context: ToolContext) -> set[str] | None:
    if context.brief is None:
        return None
    return {
        str(moment.get("itemId"))
        for moment in context.brief.get("moments") or []
        if isinstance(moment, dict)
    }


def _error(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(
        call.id,
        json.dumps({"ok": False, "error": message}, ensure_ascii=False),
        is_error=True,
        name=call.name,
    )


def _description(shot) -> str | None:
    value = (shot.analysis or {}).get("description")
    if not isinstance(value, str):
        return None
    text = "".join(character for character in value if character >= " ").strip()
    return text or None


if __name__ == "__main__":
    import dataclasses

    from src.harness.policies import LOW
    from src.harness.tools.context import ToolContext
    from src.movie.preparation import Order, ShotRow

    def shot(item: str, text: str = "d" * 2000) -> ShotRow:
        return ShotRow(
            item,
            f"media-{item}",
            "photo",
            "the note",
            {"summary": "a moment", "description": text},
            2.0,
            1080,
            1920,
            None,
            "thumb",
            "0000000000000000",
            "original",
            ["family"],
        )

    many = [shot(f"i{index}", "short") for index in range(101)]
    order = Order({}, {}, [shot("a"), shot("b"), *many], [])
    context = ToolContext(None, None, 0, LOW, order, {row.item_id: row for row in order.shots}, {})
    result = run(context, ToolCall("c1", "get_shots", {"itemIds": ["a", "missing"]}))
    payload = json.loads(result.text)
    assert payload["ok"] and len(payload["items"]) == 1 and payload["missing"] == ["missing"]
    assert payload["items"][0]["description"] == "d" * 2000
    assert set(payload["items"][0]) == {"itemId", "description"}
    over = run(context, ToolCall("c2", "get_shots", {"itemIds": [f"i{n}" for n in range(101)]}))
    assert over.is_error and "at most 100" in json.loads(over.text)["error"]
    hundred = run(context, ToolCall("c3", "get_shots", {"itemIds": [f"i{n}" for n in range(100)]}))
    assert not hundred.is_error and len(json.loads(hundred.text)["items"]) == 100
    editor = dataclasses.replace(context, role="editor", brief={"moments": [{"itemId": "a"}]})
    allowed = run(editor, ToolCall("c4", "get_shots", {"itemIds": ["a"]}))
    assert json.loads(allowed.text)["ok"]
    outside = run(editor, ToolCall("c5", "get_shots", {"itemIds": ["b"]}))
    assert outside.is_error and "not in the director's brief" in json.loads(outside.text)["error"]
    print("ok")
