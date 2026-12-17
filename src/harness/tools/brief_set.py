import json

from src.harness.tools.context import ToolContext
from src.integrations.ai import ToolCall, ToolResult
from src.movie import brief as movie_brief


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    draft = call.arguments.get("brief")
    try:
        movie_brief.validate(draft, context.order)
    except RuntimeError as exc:
        errors = [part for part in str(exc).split("; ") if part]
        return ToolResult(
            call.id,
            json.dumps({"ok": False, "errors": errors}, ensure_ascii=False),
            is_error=True,
            name=call.name,
        )
    assert isinstance(draft, dict)
    if len(context.versions) >= context.policy.max_plan_versions:
        return _error(
            call,
            f"at most {context.policy.max_plan_versions} brief versions; "
            "finish with the current one",
        )
    landed = context.conn.execute(
        """
        update montages
        set manifest = jsonb_set(coalesce(manifest, '{}'::jsonb), '{brief}', %s::jsonb, true)
        where id = %s
        """,
        (json.dumps(draft), context.montage_id),
    ).rowcount
    if not landed:
        return _error(call, "the montage went away")
    context.brief = draft
    context.versions.append([draft])
    return ToolResult(
        call.id,
        json.dumps(
            {
                "ok": True,
                "version": len(context.versions),
                "moments": len(draft["moments"]),
            },
            ensure_ascii=False,
        ),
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
        "a", "media-a", "video", None, None, 10.0, 1080, 1920,
        None, None, "0000000000000000", "original", [],
    )
    order = Order({"requiredItemIds": []}, {}, [shot], [])
    conn = Conn()
    context = make(conn, "montage", 0, LOW, order)
    draft = {"story": "one arc", "moments": [{"itemId": "a", "note": "opening"}]}
    ok = run(context, ToolCall("c1", "brief_set", {"brief": draft}))
    assert json.loads(ok.text) == {"ok": True, "version": 1, "moments": 1}
    assert context.brief == draft and conn.args[0] == json.dumps(draft)
    bad = run(context, ToolCall("c2", "brief_set", {"brief": {"story": "", "moments": []}}))
    assert bad.is_error and json.loads(bad.text)["errors"]
    print("ok")
