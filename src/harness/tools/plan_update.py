"""Монтажный лист: можно набирать кусками и переписывать хвост; «готово» проверит весь план."""

import json

from src.harness.tools.context import ToolContext
from src.harness.tools.parts import splice
from src.integrations.ai import ToolCall, ToolResult
from src.movie import editor


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    commands = call.arguments.get("commands")
    if not isinstance(commands, list):
        return _error(call, "commands must be an array")
    if any(not isinstance(command, dict) or command.get("type") != "shot" for command in commands):
        return _error(call, "commands must contain shot commands only")
    start = call.arguments.get("from")
    if start is None and not commands:
        return _error(call, "commands must be a non-empty array")
    try:
        draft = splice(context.plan_draft, start, commands)
    except ValueError as exc:
        return _error(call, str(exc))
    if draft:
        try:
            editor.validate(context.conn, context.montage_id, draft, final=False)
        except RuntimeError as exc:
            return _errors(call, exc)
    context.plan_draft = draft
    return ToolResult(
        call.id, json.dumps(_progress(context, draft), ensure_ascii=False), name=call.name
    )


def finish(context: ToolContext) -> None:
    commands = list(context.plan_draft)
    editor.validate(context.conn, context.montage_id, commands)
    landed = context.conn.execute(
        """
        update montages
        set manifest = jsonb_set(
                coalesce(manifest, '{}'::jsonb), '{editingParams}',
                jsonb_build_object(
                    'commands', %s::jsonb,
                    'versions', jsonb_build_array(%s::jsonb)
                ),
                true
            )
        where id = %s
        """,
        (json.dumps(commands), json.dumps(commands), context.montage_id),
    ).rowcount
    if not landed:
        raise RuntimeError("the montage went away")


def _progress(context: ToolContext, draft: list[dict]) -> dict:
    shots = [command for command in draft if command.get("type") == "shot"]
    required = {str(one) for one in context.order.settings.get("requiredItemIds") or []}
    used = {str(shot.get("itemId")) for shot in shots}
    return {
        "ok": True,
        "shots": len(shots),
        "seconds": round(editor.timeline_length(shots), 2),
        "targetSeconds": float(context.order.settings.get("targetSeconds") or 0),
        "missingRequired": sorted(required - used),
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

    commands = [
        {
            "type": "shot",
            "itemId": "a",
            "mediaId": "a",
            "kind": "photo",
            "sourceStartSeconds": 0.0,
            "seconds": 2.0,
            "liveLevel": 0.0,
            "framing": None,
            "motion": "none",
            "transition": "cut",
            "transitionSeconds": 0.0,
            "role": "action",
        },
        {
            "type": "shot",
            "itemId": "b",
            "mediaId": "b",
            "kind": "photo",
            "sourceStartSeconds": 0.0,
            "seconds": 3.0,
            "liveLevel": 0.0,
            "framing": None,
            "motion": "none",
            "transition": "cut",
            "transitionSeconds": 0.0,
            "role": "action",
        },
    ]
    order = Order({"requiredItemIds": ["a", "b"], "targetSeconds": 5}, {}, [], [])
    conn = Conn()
    context = ToolContext(conn, "montage", 0, LOW, order, {}, {})
    original = editor.validate
    seen = []

    def fake_validate(_conn, _montage, plan, final=True):
        seen.append((plan, final))
        if any(command.get("itemId") == "bad" for command in plan):
            raise RuntimeError("item bad is not in this project; bad plan")

    editor.validate = fake_validate
    try:
        first = run(context, ToolCall("c1", "plan_update", {"commands": [commands[0]]}))
        payload = json.loads(first.text)
        assert payload["ok"] and payload["shots"] == 1 and payload["seconds"] == 2.0
        assert payload["missingRequired"] == ["b"] and payload["nextFrom"] == 1
        assert seen[-1][1] is False
        second = run(context, ToolCall("c2", "plan_update", {"commands": [commands[1]]}))
        payload = json.loads(second.text)
        assert payload["shots"] == 2 and payload["seconds"] == 5.0
        assert payload["missingRequired"] == []
        tail = run(context, ToolCall("c3", "plan_update", {"commands": [commands[1]], "from": 1}))
        assert json.loads(tail.text)["shots"] == 2
        refused = run(
            context, ToolCall("c4", "plan_update", {"commands": [{**commands[0], "itemId": "bad"}]})
        )
        assert refused.is_error
        assert json.loads(refused.text)["errors"] == ["item bad is not in this project", "bad plan"]
        assert len(context.plan_draft) == 2
        finish(context)
        assert seen[-1][1] is True
        assert json.loads(conn.args[0]) == commands
        music = run(
            context, ToolCall("c5", "plan_update", {"commands": [{**commands[0], "type": "music"}]})
        )
        assert music.is_error and "shot commands only" in json.loads(music.text)["error"]
        past = run(context, ToolCall("c6", "plan_update", {"commands": [commands[0]], "from": 5}))
        assert past.is_error and "past the current end" in json.loads(past.text)["error"]
    finally:
        editor.validate = original
    print("ok")
