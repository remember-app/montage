"""Замысел режиссёра: можно набирать моментами частями, а «готово» проверит весь бриф."""

import json

from src.harness.tools.context import ToolContext
from src.harness.tools.parts import splice
from src.integrations.ai import ToolCall, ToolResult
from src.movie import brief as movie_brief


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    arguments = call.arguments
    unknown = sorted(set(arguments) - {"story", "moments", "from"})
    if unknown:
        return _error(call, f"unknown fields: {', '.join(unknown)}")
    if "story" not in arguments and "moments" not in arguments:
        return _error(call, "give story, moments or both")
    if "from" in arguments and "moments" not in arguments:
        return _error(call, "from is only for moments")
    current = context.brief_draft or {}
    story = arguments["story"] if "story" in arguments else current.get("story")
    if "moments" in arguments:
        incoming = arguments["moments"]
        if not isinstance(incoming, list):
            return _error(call, "moments must be an array")
        try:
            moments = splice(list(current.get("moments") or []), arguments.get("from"), incoming)
        except ValueError as exc:
            return _error(call, str(exc))
    else:
        moments = current.get("moments")
    draft: dict = {}
    if story is not None:
        draft["story"] = story
    if moments is not None:
        draft["moments"] = moments
    try:
        movie_brief.validate(draft, context.order, final=False)
    except RuntimeError as exc:
        return _errors(call, exc)
    context.brief_draft = draft
    return ToolResult(
        call.id, json.dumps(_progress(context, draft), ensure_ascii=False), name=call.name
    )


def finish(context: ToolContext) -> None:
    draft = context.brief_draft or {}
    movie_brief.validate(draft, context.order)
    landed = context.conn.execute(
        """
        update montages
        set manifest = jsonb_set(coalesce(manifest, '{}'::jsonb), '{brief}', %s::jsonb, true)
        where id = %s
        """,
        (json.dumps(draft), context.montage_id),
    ).rowcount
    if not landed:
        raise RuntimeError("the montage went away")
    context.brief = draft


def _progress(context: ToolContext, draft: dict) -> dict:
    moments = [moment for moment in draft.get("moments") or [] if isinstance(moment, dict)]
    required = {str(one) for one in context.order.settings.get("requiredItemIds") or []}
    used = {str(moment.get("itemId")) for moment in moments}
    return {
        "ok": True,
        "story": isinstance(draft.get("story"), str) and bool(draft["story"].strip()),
        "moments": len(moments),
        "missingRequired": sorted(required - used),
        "nextFrom": len(moments),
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
    from src.harness.tools.context import make
    from src.movie.preparation import Order, ShotRow

    class Result:
        rowcount = 1

    class Conn:
        def __init__(self):
            self.args = None

        def execute(self, _sql, args):
            self.args = args
            return Result()

    shot = ShotRow(
        "a",
        "media-a",
        "video",
        None,
        None,
        10.0,
        1080,
        1920,
        None,
        None,
        "0000000000000000",
        "original",
        [],
    )
    other = ShotRow(
        "b",
        "media-b",
        "photo",
        None,
        None,
        10.0,
        1080,
        1920,
        None,
        None,
        "0000000000000001",
        "original",
        [],
    )
    order = Order({"requiredItemIds": ["a"]}, {}, [shot, other], [])
    conn = Conn()
    context = make(conn, "montage", 0, LOW, order)
    first = run(context, ToolCall("c1", "brief_update", {"story": "one arc"}))
    assert json.loads(first.text)["story"] is True and json.loads(first.text)["moments"] == 0
    second = run(
        context, ToolCall("c2", "brief_update", {"moments": [{"itemId": "a", "note": "opening"}]})
    )
    payload = json.loads(second.text)
    assert payload["ok"] and payload["moments"] == 1 and payload["missingRequired"] == []
    assert payload["nextFrom"] == 1
    added = run(context, ToolCall("c3", "brief_update", {"moments": [{"itemId": "b"}], "from": 1}))
    assert json.loads(added.text)["moments"] == 2
    tail = run(context, ToolCall("c4", "brief_update", {"moments": [{"itemId": "b"}], "from": 1}))
    assert json.loads(tail.text)["moments"] == 2
    bad = run(context, ToolCall("c5", "brief_update", {"moments": [{"itemId": "nope"}]}))
    assert bad.is_error and json.loads(bad.text)["errors"]
    assert [m["itemId"] for m in context.brief_draft["moments"]] == ["a", "b"]
    finish(context)
    assert context.brief == context.brief_draft
    assert json.loads(conn.args[0])["story"] == "one arc"
    cleared = make(Conn(), "montage", 0, LOW, order)
    run(cleared, ToolCall("c6", "brief_update", {"story": "arc", "moments": [{"itemId": "a"}]}))
    emptied = run(cleared, ToolCall("c7", "brief_update", {"moments": [], "from": 0}))
    assert json.loads(emptied.text)["moments"] == 0
    try:
        finish(cleared)
    except RuntimeError as exc:
        assert "moments must be a non-empty array" in str(exc)
    else:
        raise AssertionError("an empty brief must not finish")
    print("ok")
