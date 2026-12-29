"""Общее «готово»: проверить и закрепить весь результат, либо вернуть ошибки."""

import json

from src.harness.tools.context import ToolContext
from src.integrations.ai import ToolCall, ToolResult


def run(context: ToolContext, call: ToolCall) -> ToolResult:
    summary = call.arguments.get("summary")
    if summary is not None and not isinstance(summary, str):
        return _error(call, "summary must be a string")
    if context.finish is None:
        return _error(call, "there is nothing to finish in this session")
    try:
        context.finish(context)
    except RuntimeError as exc:
        errors = [part for part in str(exc).split("; ") if part]
        return ToolResult(
            call.id,
            json.dumps({"ok": False, "errors": errors}, ensure_ascii=False),
            is_error=True,
            name=call.name,
        )
    context.finished = True
    text = summary.strip() if isinstance(summary, str) else ""
    context.summary = text or None
    return ToolResult(call.id, json.dumps({"ok": True}, ensure_ascii=False), name=call.name)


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
    from src.movie.preparation import Order

    context = make(None, "montage", 0, LOW, Order({}, {}, [], []))

    refused = run(context, ToolCall("c0", "done", {}))
    assert refused.is_error and not context.finished

    def invalid(_context):
        raise RuntimeError("the plan has no shots; song missing")

    context.finish = invalid
    failed = run(context, ToolCall("c1", "done", {"summary": "note"}))
    payload = json.loads(failed.text)
    assert failed.is_error and payload["errors"] == ["the plan has no shots", "song missing"]
    assert not context.finished

    context.finish = lambda _context: None
    ok = run(context, ToolCall("c2", "done", {"summary": " the film is planned "}))
    assert not ok.is_error and json.loads(ok.text) == {"ok": True}
    assert context.finished and context.summary == "the film is planned"
    print("ok")
