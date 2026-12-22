import json

from src.harness.tools.context import ToolContext
from src.integrations.ai import ToolCall, ToolResult

CONFIG_KEYS = (
    "name",
    "targetSeconds",
    "dimensions",
    "level",
    "prompt",
    "preferences",
    "musicIds",
    "requiredItemIds",
    "templateId",
    "advanceSettings",
)


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    montage_id = call.arguments.get("montageId")
    if montage_id is not None and not isinstance(montage_id, str):
        return _error(call, "montageId must be a string")
    current = context.conn.execute(
        "select project_id from montages where id = %s", (context.montage_id,)
    ).fetchone()
    if current is None:
        return _error(call, "the current montage is gone")
    rows = context.conn.execute(
        """
        select id, status, created_at, manifest, journal
        from montages
        where project_id = %s and id <> %s
        order by created_at desc, id desc
        """,
        (current[0], context.montage_id),
    ).fetchall()
    if montage_id is not None:
        row = next((one for one in rows if str(one[0]) == montage_id), None)
        if row is None:
            return _error(call, f"montage {montage_id} is not an earlier montage of this memory")
        return _ok(call, {"montage": _detail(row)})
    return _ok(call, {"montages": [_summary(row) for row in rows]})


def _ok(call: ToolCall, payload: dict) -> ToolResult:
    return ToolResult(
        call.id,
        json.dumps({"ok": True, **payload}, ensure_ascii=False),
        name=call.name,
    )


def _error(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(
        call.id,
        json.dumps({"ok": False, "error": message}, ensure_ascii=False),
        is_error=True,
        name=call.name,
    )


def _summary(row) -> dict:
    mid, status, created_at, manifest, _ = row
    manifest = manifest if isinstance(manifest, dict) else {}
    config = manifest.get("preparationConfig")
    config = config if isinstance(config, dict) else {}
    brief = manifest.get("brief")
    brief = brief if isinstance(brief, dict) else {}
    shots = _shots(manifest)
    used: list[str] = []
    for shot in shots:
        item_id = str(shot.get("itemId"))
        if item_id not in used:
            used.append(item_id)
    if not used:
        for moment in brief.get("moments") or []:
            if not isinstance(moment, dict):
                continue
            item_id = str(moment.get("itemId"))
            if item_id not in used:
                used.append(item_id)
    cues = _cues(manifest)
    return {
        "id": str(mid),
        "createdAt": _iso(created_at),
        "status": status,
        "name": config.get("name"),
        "targetSeconds": config.get("targetSeconds"),
        "prompt": config.get("prompt"),
        "story": brief.get("story"),
        "usedItemIds": used,
        "musicIds": config.get("musicIds") or [],
        "shotCount": len(shots),
        "musicCueCount": len(cues),
    }


def _detail(row) -> dict:
    mid, status, created_at, manifest, journal = row
    manifest = manifest if isinstance(manifest, dict) else {}
    config = manifest.get("preparationConfig")
    config = config if isinstance(config, dict) else {}
    brief = manifest.get("brief")
    brief = brief if isinstance(brief, dict) else {}
    preferences = config.get("preferences") or []
    view = {
        "id": str(mid),
        "createdAt": _iso(created_at),
        "status": status,
        "config": {
            **{key: config.get(key) for key in CONFIG_KEYS if key in config},
            "preferences": [
                one.get("prompt") if isinstance(one, dict) else one for one in preferences
            ],
        },
        "brief": brief,
        "shots": _shots(manifest),
        "music": _cues(manifest),
        "journal": journal if isinstance(journal, dict) else {},
    }
    return view


def _shots(manifest: dict) -> list[dict]:
    editing = manifest.get("editingParams")
    commands = editing.get("commands") if isinstance(editing, dict) else None
    return [
        command
        for command in commands or []
        if isinstance(command, dict) and command.get("type") == "shot"
    ]


def _cues(manifest: dict) -> list[dict]:
    music = manifest.get("musicParams")
    cues = music.get("cues") if isinstance(music, dict) else None
    return [cue for cue in cues or [] if isinstance(cue, dict) and cue.get("type") == "music"]


def _iso(value) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


if __name__ == "__main__":
    from src.harness.policies import LOW
    from src.harness.tools.context import ToolContext
    from src.movie.preparation import Order

    shot = {
        "type": "shot",
        "itemId": "item-a",
        "mediaId": "media-a",
        "kind": "video",
        "sourceStartSeconds": 0.0,
        "seconds": 2.0,
        "liveLevel": 1.0,
        "framing": None,
        "motion": "none",
        "transition": "cut",
        "transitionSeconds": 0.0,
        "role": "action",
    }
    manifest = {
        "preparationConfig": {
            "name": "Film 1",
            "targetSeconds": 30,
            "dimensions": {"width": 1080, "height": 1920},
            "level": "low",
            "prompt": "wish",
            "preferences": [{"id": "p1", "groupId": "g", "prompt": "be calm"}],
            "musicIds": ["song-1"],
            "requiredItemIds": [],
        },
        "brief": {"story": "one day", "moments": [{"itemId": "item-a"}]},
        "editingParams": {"commands": [shot]},
        "musicParams": {"cues": []},
    }
    row = ("old-id", "done", "2026-12-01T10:00:00+00:00", manifest, {"directing": {"text": "ok"}})
    rows = [row]

    class Conn:
        def __init__(self):
            self.args = None

        def execute(self, _sql, args):
            self.args = args
            return self

        def fetchone(self):
            return ("project-1",)

        def fetchall(self):
            return rows

    context = ToolContext(Conn(), "current-id", 0, LOW, Order({}, {}, [], []), {}, {})
    listed = run(context, ToolCall("c1", "previous_montages", {}))
    payload = json.loads(listed.text)
    assert payload["ok"] and len(payload["montages"]) == 1
    summary = payload["montages"][0]
    assert summary["id"] == "old-id" and summary["story"] == "one day"
    assert summary["usedItemIds"] == ["item-a"] and summary["shotCount"] == 1
    detail = json.loads(
        run(context, ToolCall("c2", "previous_montages", {"montageId": "old-id"})).text
    )
    assert detail["montage"]["config"]["name"] == "Film 1"
    assert detail["montage"]["config"]["preferences"] == ["be calm"]
    assert detail["montage"]["shots"] == [shot]
    assert detail["montage"]["journal"]["directing"]["text"] == "ok"
    unknown = run(context, ToolCall("c3", "previous_montages", {"montageId": "nope"}))
    assert unknown.is_error
    print("ok")
