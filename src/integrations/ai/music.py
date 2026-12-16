"""Музыка через OpenRouter: аудио приходит потоком в chat completions."""

import base64
import dataclasses
import http.client
import json
import urllib.error
import urllib.request

from src import config
from src.integrations.ai.contract import Usage


@dataclasses.dataclass(frozen=True)
class Music:
    audio: bytes
    text: str
    usage: Usage | None
    response_id: str | None


def compose(system: str, user: str) -> Music:
    body = {
        "model": config.music_model(),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "modalities": ["text", "audio"],
        "audio": {"format": "mp3"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        config.openrouter_endpoint(),
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Authorization": "Bearer " + config.openrouter_api_key(),
            "Content-Type": "application/json",
        },
    )
    chunks: list[str] = []
    text: list[str] = []
    usage = None
    identifier = None
    try:
        with urllib.request.urlopen(request, timeout=config.ai_timeout_seconds()) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if event.get("error"):
                    raise RuntimeError(f"music request failed: {json.dumps(event['error'])[:800]}")
                identifier = event.get("id") or identifier
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    audio = delta.get("audio") or {}
                    if audio.get("data"):
                        chunks.append(audio["data"])
                    if delta.get("content"):
                        text.append(str(delta["content"]))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:800]
        raise RuntimeError(f"music request failed: {exc.code} {detail}") from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise RuntimeError(f"music request failed: {exc}") from None

    if not chunks:
        raise RuntimeError("the music model returned no audio")
    return Music(
        base64.b64decode("".join(chunks)),
        "".join(text),
        _usage(usage),
        str(identifier) if identifier else None,
    )


def _usage(payload: dict | None) -> Usage | None:
    if not payload:
        return None
    cost = payload.get("cost")
    return Usage(
        input_tokens=_int(payload.get("prompt_tokens")),
        output_tokens=_int(payload.get("completion_tokens")),
        total_tokens=_int(payload.get("total_tokens")),
        cost_usd=float(cost) if cost is not None else None,
    )


def _int(value) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
