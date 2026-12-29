from dataclasses import dataclass


@dataclass(frozen=True)
class Blob:
    mime_type: str
    data: bytes


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    text: str = ""
    is_error: bool = False
    name: str = ""


@dataclass(frozen=True)
class Reply:
    text: str
    usage: Usage | None = None
    response_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    raw_message: dict | None = None


class AnswerError(RuntimeError):
    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class ModelError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def transient(self) -> bool:
        return self.status is None or self.status == 429 or self.status >= 500
