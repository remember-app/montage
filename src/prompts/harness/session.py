import json

from src.harness.policies import LOW, LevelPolicy
from src.movie.editor import cut_bounds


def render(
    context: dict, policy: LevelPolicy, contact: list[dict], settings: dict
) -> str:
    cuts = settings.get("cuts") or {}
    photo_min, photo_max = cut_bounds(settings, "photo")
    video_min, video_max = cut_bounds(settings, "video")
    technical = {
        "photoSeconds": {"min": photo_min, "max": photo_max},
        "videoSeconds": {"min": video_min, "max": video_max},
        "photoMaxUses": 1,
        "videoPieces": "any number, not overlapping",
        "transitions": cuts.get("transitions") or ["cut", "dissolve"],
        "transitionSeconds": {
            "default": float(cuts.get("dissolveMs", 500)) / 1000,
            "max": float(cuts.get("maxTransitionMs", 1000)) / 1000,
        },
    }
    if cuts.get("onePerDuplicateGroup"):
        technical["onePerDuplicateGroup"] = True
    if (settings.get("music") or {}).get("useSections"):
        technical["musicSections"] = True
    lines = [
        "Here is the order and the material.",
        json.dumps(context, ensure_ascii=False),
        f"Technical limits: {json.dumps(technical, ensure_ascii=False)}",
        f"Budget: {policy.max_turns} turns, {policy.max_tool_calls} tool calls, "
        f"{policy.max_distinct_tracks} tracks to listen to.",
    ]
    if contact:
        lines.append("The attached contact sheet shows these shots, in this order:")
        lines.append(json.dumps(contact, ensure_ascii=False))
    return "\n".join(lines)


if __name__ == "__main__":
    from src.movie import advance

    text = render({"movie": {}}, LOW, [], advance.resolve(None))
    assert "Technical limits:" in text
    assert '"photoSeconds"' in text and '"videoSeconds"' in text
    assert '"photoMaxUses": 1' in text
    assert '"musicSections"' not in text

    sections = render(
        {"movie": {}},
        LOW,
        [],
        advance.resolve({"music": {"useSections": True}}),
    )
    assert '"musicSections": true' in sections
    print("ok")
