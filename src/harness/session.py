"""Общий диалог агента: вызовы модели, инструменты и сжатие контекста."""

import json

import psycopg

from src import config
from src.harness import compaction, loop
from src.integrations import ai, ai_sessions
from src.integrations.ai import messages as ai_messages

TEMPERATURE = 1.0


def run(
    conn: psycopg.Connection,
    job_id: int,
    policy,
    *,
    messages: list[dict],
    specs: dict,
    context,
    finish_hint: str,
) -> str:
    tools = tuple(spec[0] for spec in specs.values())
    history = list(messages)
    limit = config.ai_context_tokens()

    def summarize(prompt: str) -> str:
        reply, _ = ai_sessions.turn(
            conn,
            operation="text",
            messages=[ai_messages.user(prompt)],
            cache_id=job_id,
            max_tokens=min(compaction.SUMMARY_MAX_TOKENS, max(256, limit // 10)),
            temperature=0.0,
            job_id=job_id,
        )
        return reply.text

    history = compaction.compact(history, limit, compaction.estimate(history), summarize)
    session_id: int | None = None

    def turn() -> ai.Reply:
        nonlocal session_id
        reply, session_id = ai_sessions.turn(
            conn,
            operation="text",
            messages=history,
            tools=tools,
            session_id=session_id,
            cache_id=job_id,
            temperature=TEMPERATURE,
            job_id=job_id,
        )
        return reply

    first = turn()

    def send(previous: ai.Reply, results: tuple, prompt: str) -> ai.Reply:
        nonlocal history
        start = len(history)
        history.append(ai_messages.assistant(previous))
        for call, result in results:
            history.extend(ai_messages.tool_messages(call, result))
        if prompt:
            history.append(ai_messages.user(prompt))
        projected = compaction.projected_tokens(previous, history[start:], history)
        history = compaction.compact(history, limit, projected, summarize)
        return turn()

    def execute(call: ai.ToolCall) -> ai.ToolResult:
        spec = specs.get(call.name)
        if spec is None:
            return ai.ToolResult(
                call.id,
                json.dumps({"ok": False, "error": f"unknown tool {call.name}"}),
                is_error=True,
                name=call.name,
            )
        return spec[1](context, call)

    return loop.run(
        policy.max_turns,
        first,
        send,
        execute,
        lambda: context.finished,
        finish_hint,
        lambda: context.summary,
    )


if __name__ == "__main__":
    import dataclasses
    import os

    from src.harness.policies import LOW
    from src.integrations.ai import Reply, Tool, ToolCall, ToolResult, Usage

    os.environ["AI_CONTEXT_TOKENS"] = "2000"
    seen: list[list[dict]] = []
    summary_prompts: list[str] = []
    replies = [
        Reply("", Usage(input_tokens=100), "r1", (ToolCall("c1", "note", {"n": 1}),)),
        Reply("", Usage(input_tokens=1900), "r2", (ToolCall("c2", "note", {"n": 2}),)),
        Reply("", Usage(input_tokens=100), "r3", (ToolCall("c3", "done", {"summary": "done"}),)),
    ]

    def fake_turn(_conn, **kwargs):
        messages = kwargs["messages"]
        if len(messages) == 1 and messages[0]["role"] == "user":
            summary_prompts.append(messages[0]["content"])
            return Reply("summary of earlier work", Usage(input_tokens=10), "sum"), 2
        seen.append(messages)
        return replies.pop(0), 1

    def note(_context, call):
        if call.name == "done":
            _context.finished = True
            _context.summary = call.arguments.get("summary")
            return ToolResult(call.id, "{}", name=call.name)
        size = 8000 if call.arguments.get("n") == 1 else 2
        return ToolResult(call.id, json.dumps({"text": "x" * size}), name=call.name)

    specs = {
        "note": (Tool("note", "note", {"type": "object"}), note),
        "done": (Tool("done", "done", {"type": "object"}), note),
    }
    context = type("Context", (), {"finished": False, "summary": None})()
    policy = dataclasses.replace(LOW, max_turns=5)
    original = ai_sessions.turn
    ai_sessions.turn = fake_turn
    try:
        summary = run(
            None,
            7,
            policy,
            messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            specs=specs,
            context=context,
            finish_hint="finish",
        )
    finally:
        ai_sessions.turn = original
    assert summary == "done" and len(seen) == 3
    assert summary_prompts and any("x" * 1000 in prompt for prompt in summary_prompts)
    third = seen[2]
    assert third[0] == {"role": "system", "content": "s"}
    assert third[1] == {"role": "user", "content": "u"}
    assert any("summary of earlier work" in str(message.get("content")) for message in third)
    assert not any("x" * 1000 in str(message.get("content")) for message in third)
    assert third[-1]["tool_call_id"] == "c2"
    print("ok")
