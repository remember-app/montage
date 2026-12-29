"""Общий цикл агента: ходы, вызовы инструментов и явное «готово»."""

from src.integrations import ai


def run(max_turns: int, first: ai.Reply, send, execute, finished, hint, summary):
    """Крутит диалог, пока «готово» не примет результат или не кончится бюджет ходов."""
    reply = first
    turns = 1
    while True:
        if finished():
            return (summary() or reply.text or "").strip()
        if reply.tool_calls:
            if turns >= max_turns:
                break
            results = []
            for call in reply.tool_calls:
                results.append((call, execute(call)))
                if finished():
                    break
            if finished():
                return (summary() or reply.text or "").strip()
            warning = ""
            if turns + 1 >= max_turns:
                warning = f"You have one turn left. {hint}"
            reply = send(reply, tuple(results), warning)
            turns += 1
            continue
        if turns >= max_turns:
            break
        reply = send(reply, (), hint)
        turns += 1
    if finished():
        return (summary() or reply.text or "").strip()
    raise RuntimeError("the agent did not finish its work")


if __name__ == "__main__":
    from src.harness.policies import LOW

    def reply(text: str = "", calls=(), interaction: str = "i") -> ai.Reply:
        return ai.Reply(text, response_id=interaction, tool_calls=tuple(calls))

    state = {"done": False, "summary": None}

    def execute(call):
        if call.name == "done":
            state["done"] = True
            state["summary"] = call.arguments.get("summary")
        return ai.ToolResult(call.id, "{}")

    scripted = [reply("thinking"), reply(calls=(ai.ToolCall("c1", "done", {"summary": "film"}),))]
    sent = []

    def send(previous, results, prompt):
        sent.append((previous, results, prompt))
        return scripted.pop(0)

    result = run(
        LOW.max_turns,
        reply("start"),
        send,
        execute,
        lambda: state["done"],
        "Call done now.",
        lambda: state["summary"],
    )
    assert result == "film" and state["done"] and sent[0][2] == "Call done now."

    state = {"done": False, "summary": None}
    stuck = [
        reply(calls=(ai.ToolCall("c1", "get_shots", {}),), interaction=f"i{index}")
        for index in range(10)
    ]
    try:
        run(
            LOW.max_turns,
            stuck.pop(0),
            lambda previous, results, prompt: stuck.pop(0),
            lambda call: ai.ToolResult(call.id, "{}"),
            lambda: state["done"],
            "Call done now.",
            lambda: None,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("a session without done must fail")

    state = {"done": False, "summary": "late"}
    calls = []

    def execute_done(call):
        calls.append(call.name)
        if call.name == "done":
            state["done"] = True
        return ai.ToolResult(call.id, "{}")

    result = run(
        5,
        reply(calls=(ai.ToolCall("c1", "note", {}), ai.ToolCall("c2", "done", {}))),
        lambda previous, results, prompt: (_ for _ in ()).throw(AssertionError("must stop")),
        execute_done,
        lambda: state["done"],
        "Call done now.",
        lambda: state["summary"],
    )
    assert result == "late" and calls == ["note", "done"]
    print("ok")
