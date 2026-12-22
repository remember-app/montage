"""Сжатие истории диалога, когда она подходит к окну модели.

Старые обмены не выбрасываются: модель пересказывает их в короткую сводку, сводка встаёт на
их место, а свежий хвост диалога остаётся как есть.
"""

import json
import logging
from collections.abc import Callable

log = logging.getLogger("harness.compaction")

TRIGGER_RATIO = 0.85
TAIL_RATIO = 0.25
CHUNK_RATIO = 0.45
SUMMARY_MAX_TOKENS = 6000
SUMMARY_HEADER = "[Compacted context — summary of earlier work]"
SUMMARY_FOOTER = "[End of compacted context]"

SUMMARY_PROMPT = """\
Compress the earlier part of a work conversation of a movie-making agent into a compact \
handoff note. The note replaces those turns, so nothing important may be lost.

Preserve:
- the task, the order and all constraints;
- the organizer's direction;
- facts learned from files: item ids, media ids, song ids, titles, timings, scores and the \
descriptions that informed a choice;
- decisions made, briefs and plans already submitted, and whether the tool accepted or \
rejected them (with errors when rejected);
- tool results that changed the plan or narrowed the choices;
- what the agent was doing next and any open question.

Drop routine confirmations, repetition and chatter. Never invent facts that are not in the text. \
Write in English, in plain prose or short bullet points. Keep ids exact.
"""

NEXT_CHUNK = """\
The note so far:
{summary}

Fold the next part of the conversation into the note; keep it compact and complete.
"""

TRANSCRIPT = """\
Conversation transcript:
{text}
"""


def estimate(messages: list[dict]) -> int:
    return max(1, _chars(messages) // 4)


def projected_tokens(reply, added: list[dict], history: list[dict]) -> int:
    usage = getattr(reply, "usage", None)
    input_tokens = getattr(usage, "input_tokens", None) if usage else None
    if input_tokens:
        return int(input_tokens) + estimate(added)
    return estimate(history)


def compact(
    history: list[dict], limit: int, projected: int, summarize: Callable[[str], str]
) -> list[dict]:
    if projected <= int(limit * TRIGGER_RATIO):
        return history
    lead, rest = _lead(history)
    groups = _groups(rest)
    if not groups:
        return history
    tail_budget = int(limit * TAIL_RATIO)
    tail: list[list[dict]] = []
    used = 0
    for group in reversed(groups):
        size = estimate(group)
        if tail and used + size > tail_budget:
            break
        tail.append(group)
        used += size
    tail.reverse()
    older = groups[: len(groups) - len(tail)]
    if not older:
        return history
    while True:
        transcript = _transcript([message for group in older for message in group])
        summary = _summarize(transcript, limit, summarize)
        summary_message = {
            "role": "user",
            "content": f"{SUMMARY_HEADER}\n{summary}\n{SUMMARY_FOOTER}",
        }
        compacted = lead + [summary_message] + [
            message for group in tail for message in group
        ]
        if estimate(compacted) <= int(limit * TRIGGER_RATIO) or len(tail) == 1:
            break
        older.append(tail[0])
        tail = tail[1:]
    log.info(
        "context compacted by summary: %s messages / ~%s tokens -> %s messages / ~%s tokens "
        "(limit %s)",
        len(history),
        estimate(history),
        len(compacted),
        estimate(compacted),
        limit,
    )
    return compacted


def _summarize(
    transcript: str, limit: int, summarize: Callable[[str], str]
) -> str:
    budget = max(2000, int(limit * CHUNK_RATIO * 4))
    chunks = _chunks(transcript, budget)
    summary: str | None = None
    for chunk in chunks:
        prompt = SUMMARY_PROMPT
        if summary:
            prompt += "\n" + NEXT_CHUNK.format(summary=summary)
        prompt += "\n" + TRANSCRIPT.format(text=chunk)
        text = summarize(prompt)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("the model returned an empty context summary")
        summary = text.strip()
    return summary or ""


def _chunks(text: str, budget: int) -> list[str]:
    if len(text) <= budget:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + budget)
        if end < len(text):
            cut = text.rfind("\n", start, end)
            if cut > start + budget // 2:
                end = cut + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _lead(history: list[dict]) -> tuple[list[dict], list[dict]]:
    lead: list[dict] = []
    index = 0
    while index < len(history) and history[index].get("role") == "system":
        lead.append(history[index])
        index += 1
    if index < len(history) and history[index].get("role") == "user":
        lead.append(history[index])
        index += 1
    return lead, history[index:]


def _groups(messages: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            group = [message]
            index += 1
            while index < len(messages) and messages[index].get("role") == "tool":
                group.append(messages[index])
                index += 1
            groups.append(group)
        else:
            groups.append([message])
            index += 1
    return groups


def _transcript(messages: list[dict]) -> str:
    lines: list[str] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            text = _plain(message.get("content"))
            if text:
                lines.append(f"ASSISTANT: {text}")
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                lines.append(
                    f"ASSISTANT TOOL CALL {function.get('name')}: {function.get('arguments')}"
                )
            reasoning = message.get("reasoning")
            if isinstance(reasoning, str) and reasoning.strip():
                lines.append(f"ASSISTANT REASONING: {reasoning.strip()}")
        elif role == "tool":
            lines.append(
                f"TOOL RESULT {message.get('tool_call_id')}: {_plain(message.get('content'))}"
            )
        elif role == "user":
            lines.append(f"USER: {_plain(message.get('content'))}")
        elif role == "system":
            lines.append(f"SYSTEM: {_plain(message.get('content'))}")
    return "\n".join(lines)


def _plain(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return json.dumps(content, ensure_ascii=False)
    if content is None:
        return ""
    return str(content)


def _chars(messages: list[dict]) -> int:
    total = 1
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            total += len(json.dumps(content, ensure_ascii=False))
        if message.get("tool_calls"):
            total += len(json.dumps(message["tool_calls"], ensure_ascii=False))
        for key in ("reasoning", "reasoning_details"):
            value = message.get(key)
            if value:
                total += len(
                    value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                )
    return total


if __name__ == "__main__":
    def reply(call: str) -> dict:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call,
                    "type": "function",
                    "function": {"name": "get_shots", "arguments": "{}"},
                }
            ],
        }

    def result(call: str, text: str) -> dict:
        return {"role": "tool", "tool_call_id": call, "content": text}

    lead = [{"role": "system", "content": "rules"}, {"role": "user", "content": "order"}]
    history = list(lead)
    for index in range(3):
        history.extend([reply(f"old{index}"), result(f"old{index}", "x" * 2000)])
    history.extend([reply("new"), result("new", "fresh")])

    prompts: list[str] = []

    def summarize(prompt: str) -> str:
        prompts.append(prompt)
        return "summary: old work used items A and B; plan was stored."

    assert compact(history, 10**9, estimate(history), summarize) is history
    assert prompts == []

    compacted = compact(history, 1000, estimate(history), summarize)
    assert compacted[0] == lead[0] and compacted[1] == lead[1]
    assert compacted[2]["content"].startswith(SUMMARY_HEADER)
    assert "summary: old work" in compacted[2]["content"]
    assert compacted[-2]["tool_calls"][0]["id"] == "new"
    assert compacted[-1]["tool_call_id"] == "new"
    assert all(message.get("tool_call_id") != "old0" for message in compacted)
    joined = "\n".join(prompts)
    for index in range(3):
        assert f"old{index}" in joined
        assert f"TOOL RESULT old{index}" in joined
    assert len(prompts) > 1 and "note so far" in prompts[-1].lower()
    assert estimate(compacted) < estimate(history)
    owners = {}
    for message in compacted:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                owners[call["id"]] = message
        elif message.get("role") == "tool":
            assert message["tool_call_id"] in owners
    assert "new" in owners

    prompts.clear()

    def broken(_prompt: str) -> str:
        return "   "

    try:
        compact(history, 1000, estimate(history), broken)
    except RuntimeError as exc:
        assert "empty context summary" in str(exc)
    else:
        raise AssertionError("an empty summary must fail loudly")
    print("ok")
