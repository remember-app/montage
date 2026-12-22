import json

from src.harness.tools.context import ToolContext
from src.integrations.ai import ToolCall, ToolResult
from src.media import perceptual

SUMMARY_LIMIT = 240


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    labels = perceptual.groups(
        [
            (shot.item_id, shot.perceptual_hash, shot.captured_at)
            for shot in context.order.shots
        ]
    )
    members: dict[str, list] = {}
    for shot in context.order.shots:
        label = labels.get(shot.item_id)
        if label is not None:
            members.setdefault(label, []).append(shot)
    groups = []
    grouped = 0
    for label, shots in members.items():
        grouped += len(shots)
        groups.append(
            {
                "group": label,
                "items": [_item(shot) for shot in shots],
            }
        )
    return ToolResult(
        call.id,
        json.dumps(
            {
                "ok": True,
                "groups": groups,
                "ungrouped": len(context.order.shots) - grouped,
            },
            ensure_ascii=False,
        ),
        name=call.name,
    )


def _item(shot) -> dict:
    entry = {
        "itemId": shot.item_id,
        "mediaId": shot.media_id,
        "kind": shot.kind,
        "capturedAt": shot.captured_at,
        "durationSeconds": shot.duration,
        "summary": _text((shot.analysis or {}).get("summary"), SUMMARY_LIMIT),
    }
    return {key: value for key, value in entry.items() if value is not None}


def _text(value, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    text = "".join(character for character in value if character >= " ").strip()
    return text[:limit] or None


if __name__ == "__main__":
    from src.harness.policies import LOW
    from src.harness.tools.context import ToolContext
    from src.movie.preparation import Order, ShotRow

    def shot(item: str, digest: str, kind: str = "photo") -> ShotRow:
        return ShotRow(
            item,
            f"media-{item}",
            kind,
            None,
            {"summary": f"shot {item}"},
            2.0,
            1080,
            1920,
            None,
            "thumb",
            digest,
            "original",
            [],
        )

    shots = [
        shot("a", "0000000000000000"),
        shot("b", "0000000000000001"),
        shot("c", "ffffffffffffffff"),
    ]
    order = Order({}, {}, shots, [])
    context = ToolContext(None, None, 0, LOW, order, {s.item_id: s for s in shots}, {})
    result = run(context, ToolCall("c1", "similar_items", {}))
    payload = json.loads(result.text)
    assert payload["ok"] and payload["ungrouped"] == 1
    assert len(payload["groups"]) == 1
    assert [one["itemId"] for one in payload["groups"][0]["items"]] == ["a", "b"]
    assert payload["groups"][0]["group"] == "g1"
    print("ok")
