"""Общий цикл агента: ходы, вызовы инструментов и условие готовности."""

import json

from src.integrations import ai


def run(max_turns: int, max_tool_calls: int, first: ai.Reply, send, execute, ready, finish_hint):
    """Крутит диалог, пока ready() не вернёт None (готово) или не кончится бюджет."""
    reply = first
    turns = 1
    calls = 0
    while True:
        if reply.tool_calls:
            if turns >= max_turns:
                break
            results = []
            for call in reply.tool_calls:
                calls += 1
                if calls > max_tool_calls:
                    results.append(
                        (
                            call,
                            ai.ToolResult(
                                call.id,
                                json.dumps({"ok": False, "error": "tool call limit reached"}),
                                is_error=True,
                                name=call.name,
                            ),
                        )
                    )
                    continue
                results.append((call, execute(call)))
            warning = ""
            if turns + 1 >= max_turns:
                warning = f"You have one turn left. {finish_hint}"
            reply = send(reply, tuple(results), warning)
            turns += 1
            continue
        problem = ready()
        if problem is None:
            return reply.text or ""
        if turns >= max_turns:
            break
        reply = send(reply, (), problem)
        turns += 1
    if ready() is None:
        return reply.text or ""
    raise RuntimeError("the agent did not finish its work")


if __name__ == "__main__":
    from src.harness.policies import LOW

    def reply(text: str = "", calls=(), interaction: str = "i") -> ai.Reply:
        return ai.Reply(text, response_id=interaction, tool_calls=tuple(calls))

    state = {"done": False}

    def execute(call):
        state["done"] = True
        return ai.ToolResult(call.id, "{}")

    scripted = [
        reply(calls=(ai.ToolCall("c1", "brief_set", {}),), interaction="i1"),
        reply("done", interaction="i2"),
    ]
    sent = []

    def send(reply, results, prompt):
        sent.append((reply, results, prompt))
        return scripted.pop(0)

    summary = run(
        LOW.max_turns,
        LOW.max_tool_calls,
        reply("thinking", interaction="i0"),
        send,
        execute,
        lambda: None if state["done"] else "call brief_set",
        "Call brief_set now.",
    )
    assert summary == "done"
    assert sent[0][0].response_id == "i0"

    stuck = [
        reply(calls=(ai.ToolCall("c1", "get_shots", {}),), interaction=f"i{index}")
        for index in range(10)
    ]
    try:
        run(
            LOW.max_turns,
            LOW.max_tool_calls,
            stuck.pop(0),
            lambda reply, results, prompt: stuck.pop(0),
            lambda call: ai.ToolResult("c1", "{}"),
            lambda: "not ready",
            "Finish now.",
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("a session without a finish must fail")
    print("ok")
