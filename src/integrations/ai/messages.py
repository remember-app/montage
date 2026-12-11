"""Messages in the OpenAI-compatible shape OpenRouter speaks."""

import base64
import json

from src.integrations.ai.contract import Blob, Reply, Tool, ToolCall, ToolResult

AUDIO_FORMATS = {
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/aac": "aac",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
}


def system(text: str) -> dict:
    return {"role": "system", "content": text}


def user(text: str = "", blobs: tuple[Blob, ...] = ()) -> dict:
    if not blobs:
        return {"role": "user", "content": text}
    parts: list[dict] = []
    if text:
        parts.append({"type": "text", "text": text})
    parts.extend(part(blob) for blob in blobs)
    return {"role": "user", "content": parts}


def part(blob: Blob) -> dict:
    data = base64.b64encode(blob.data).decode()
    if blob.mime_type.startswith("image/"):
        return {"type": "image_url", "image_url": {"url": f"data:{blob.mime_type};base64,{data}"}}
    if blob.mime_type.startswith("video/"):
        return {"type": "video_url", "video_url": {"url": f"data:{blob.mime_type};base64,{data}"}}
    if blob.mime_type.startswith("audio/"):
        fmt = AUDIO_FORMATS.get(blob.mime_type)
        if fmt is None:
            raise ValueError(f"unsupported audio type {blob.mime_type!r}")
        return {"type": "input_audio", "input_audio": {"data": data, "format": fmt}}
    raise ValueError(f"unsupported media type {blob.mime_type!r}")


def assistant(reply: Reply) -> dict:
    if reply.raw_message is not None:
        return reply.raw_message
    message: dict = {"role": "assistant", "content": reply.text or None}
    if reply.tool_calls:
        message["tool_calls"] = tool_calls(reply.tool_calls)
    return message


def tool_calls(calls: tuple[ToolCall, ...]) -> list[dict]:
    return [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
        }
        for call in calls
    ]


def tool_specs(tools: tuple[Tool, ...]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


def tool_messages(call: ToolCall, result: ToolResult) -> list[dict]:
    content = result.text or ("error" if result.is_error else "ok")
    messages = [{"role": "tool", "tool_call_id": call.id, "content": content}]
    if result.blobs:
        messages.append(user("Media loaded for inspection.", result.blobs))
    return messages


if __name__ == "__main__":
    video = part(Blob("video/mp4", b"x"))
    assert video["type"] == "video_url"
    assert video["video_url"]["url"].startswith("data:video/mp4;base64,")
    print("ok")
