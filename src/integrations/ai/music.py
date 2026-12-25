"""Музыка через OpenRouter: аудио приходит потоком в chat completions."""

import base64
import dataclasses
import http.client
import json
import urllib.error
import urllib.request

from src import config
from src.integrations.ai.contract import Usage


RAW_LIMIT = 800


@dataclasses.dataclass(frozen=True)
class Music:
    audio: bytes
    text: str
    usage: Usage | None
    response_id: str | None


class MusicError(RuntimeError):
    """Сбой генерации с тем, что успела прислать модель до него."""

    def __init__(self, message: str, *, response_id: str | None = None, text: str = ""):
        super().__init__(message)
        self.response_id = response_id
        self.text = text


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
    raw: list[str] = []

    def failed(message: str) -> MusicError:
        return MusicError(
            message,
            response_id=str(identifier) if identifier else None,
            text="".join(text),
        )

    def keep_raw(line: str) -> None:
        if sum(map(len, raw)) < RAW_LIMIT:
            raw.append(line[:RAW_LIMIT])

    try:
        with urllib.request.urlopen(request, timeout=config.ai_timeout_seconds()) as response:
            for encoded in response:
                line = encoded.decode("utf-8", "replace").strip()
                if not line:
                    continue
                if not line.startswith("data:"):
                    keep_raw(line)
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except ValueError:
                    keep_raw(line)
                    continue
                if event.get("error"):
                    raise failed(f"music request failed: {json.dumps(event['error'])[:800]}")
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
        raise failed(f"music request failed: {exc.code} {detail}") from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise failed(f"music request failed: {exc}") from None

    if not chunks:
        message = "the music model returned no audio"
        if raw:
            message += ": " + " | ".join(raw)
        raise failed(message)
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


if __name__ == "__main__":
    import os
    from unittest import mock

    os.environ.setdefault("OPENROUTER_API_KEY", "test")
    os.environ.setdefault("OPENROUTER_ENDPOINT", "https://example.test/chat/completions")

    class Stream:
        def __init__(self, lines):
            self.lines = lines

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def __iter__(self):
            return iter(self.lines)

    def stream(lines):
        return mock.patch("urllib.request.urlopen", return_value=Stream(lines))

    encoded = base64.b64encode(b"mp3").decode()
    with stream([
        b'data: {"id":"g1","choices":[{"delta":{"content":"# Song\\n"}}]}\n\n',
        b'data: {"id":"g1","choices":[{"delta":{"audio":{"data":"' + encoded.encode() + b'"}}}]}\n\n',
        b"data: [DONE]\n\n",
    ]):
        made = compose("s", "u")
    assert made.audio == b"mp3" and made.text == "# Song\n" and made.response_id == "g1"

    with stream([
        b'data: {"id":"g2","choices":[{"delta":{"content":"sorry"}}]}\n\n',
        b"plain body of an error\n",
        b'data: {"id":"g2","choi\n',
    ]):
        try:
            compose("s", "u")
        except MusicError as exc:
            assert "returned no audio" in str(exc)
            assert "plain body of an error" in str(exc) and '"choi' in str(exc)
            assert exc.response_id == "g2" and exc.text == "sorry"
        else:
            raise AssertionError("no audio must fail loudly")

    with stream([
        b'data: {"id":"g3","choices":[{"delta":{"content":"x"}}]}\n\n',
        b'data: {"error":{"code":502,"message":"upstream"}}\n\n',
    ]):
        try:
            compose("s", "u")
        except MusicError as exc:
            assert "upstream" in str(exc)
            assert exc.response_id == "g3" and exc.text == "x"
        else:
            raise AssertionError("an error event must fail loudly")

    print("music ok")
