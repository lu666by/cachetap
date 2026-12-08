"""What the provider said it billed, read from JSON responses and SSE streams."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

_EVENT_END = re.compile(rb"\r?\n\r?\n")


@dataclass
class Usage:
    input: int = 0  # prompt tokens neither read from nor written to the cache
    cache_read: int = 0
    write_5m: int = 0
    write_1h: int = 0
    output: int = 0
    reasoning: int | None = None

    @property
    def cache_write(self) -> int:
        return self.write_5m + self.write_1h

    @property
    def prompt(self) -> int:
        return self.input + self.cache_read + self.cache_write

    def as_dict(self) -> dict[str, int | None]:
        return {
            "input": self.input,
            "cache_read": self.cache_read,
            "write_5m": self.write_5m,
            "write_1h": self.write_1h,
            "output": self.output,
            "reasoning": self.reasoning,
        }


@dataclass
class Response:
    usage: Usage | None = None
    model: str | None = None
    id: str | None = None
    error: str | None = None
    stop: str | None = None
    diagnostics: Any = None  # Anthropic's cache diagnostics, when the client asked for them
    events: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def anthropic_usage(u: Mapping[str, Any], ttl: str = "5m") -> Usage:
    written = _int(u.get("cache_creation_input_tokens"))
    detail = u.get("cache_creation")
    if isinstance(detail, Mapping) and (
        "ephemeral_5m_input_tokens" in detail or "ephemeral_1h_input_tokens" in detail
    ):
        w5, w1 = _int(detail.get("ephemeral_5m_input_tokens")), _int(detail.get("ephemeral_1h_input_tokens"))
    else:
        w5, w1 = (0, written) if ttl == "1h" else (written, 0)
    return Usage(
        input=_int(u.get("input_tokens")),
        cache_read=_int(u.get("cache_read_input_tokens")),
        write_5m=w5,
        write_1h=w1,
        output=_int(u.get("output_tokens")),
    )


def openai_usage(u: Mapping[str, Any]) -> Usage:
    """Chat Completions (``prompt_tokens``) or Responses (``input_tokens``) usage."""
    if "prompt_tokens" in u:
        prompt, output = _int(u.get("prompt_tokens")), _int(u.get("completion_tokens"))
        details = u.get("prompt_tokens_details") or {}
        out_details = u.get("completion_tokens_details") or {}
    else:
        prompt, output = _int(u.get("input_tokens")), _int(u.get("output_tokens"))
        details = u.get("input_tokens_details") or {}
        out_details = u.get("output_tokens_details") or {}
    if isinstance(details, Mapping) and "cached_tokens" in details:
        cached = _int(details.get("cached_tokens"))
    elif "prompt_cache_hit_tokens" in u:  # DeepSeek
        cached = _int(u.get("prompt_cache_hit_tokens"))
    else:
        cached = _int(u.get("cached_tokens"))
    reasoning = out_details.get("reasoning_tokens") if isinstance(out_details, Mapping) else None
    cached = min(cached, prompt)
    return Usage(
        input=prompt - cached,
        cache_read=cached,
        output=output,
        reasoning=reasoning if isinstance(reasoning, int) else None,
    )


def sse_events(body: bytes) -> Iterator[tuple[str | None, str]]:
    """``(event, data)`` for each event of a server-sent-event stream."""
    for raw in _EVENT_END.split(body):
        name, data = None, []
        for line in raw.decode("utf-8", "replace").splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[6:] if line[5:6] == " " else line[5:])
        if data:
            yield name, "\n".join(data)


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _error(payload: Any) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    err = payload.get("error")
    if isinstance(err, Mapping):
        kind = err.get("type") or err.get("code") or "error"
        return f"{kind}: {err.get('message', '')}".strip()
    if isinstance(err, str):
        return err
    return None


def parse_response(api: str, body: bytes, content_type: str = "", ttl: str = "5m") -> Response:
    """Usage, model, id and error from a recorded response, streamed or not."""
    streamed = "event-stream" in content_type or body.lstrip()[:6] in (b"event:", b"data: ", b"data:{")
    if not streamed:
        payload = _json(body.decode("utf-8", "replace"))
        out = Response(error=_error(payload))
        if isinstance(payload, Mapping):
            _absorb(api, payload, out, ttl)
        return out
    out = Response()
    for name, data in sse_events(body):
        out.events += 1
        if data.strip() == "[DONE]":
            continue
        payload = _json(data)
        if not isinstance(payload, Mapping):
            continue
        kind = payload.get("type", name)
        if api == "anthropic":
            if kind == "message_start" and isinstance(payload.get("message"), Mapping):
                _absorb(api, payload["message"], out, ttl)
            elif kind == "message_delta":
                _merge_anthropic(out, payload.get("usage"), ttl)
                stop = (payload.get("delta") or {}).get("stop_reason")
                out.stop = stop or out.stop
                if payload.get("diagnostics") is not None:
                    out.diagnostics = payload["diagnostics"]
            elif kind == "error":
                out.error = _error(payload) or "error"
        elif api == "openai-responses":
            if kind in ("response.completed", "response.incomplete", "response.failed") and isinstance(
                payload.get("response"), Mapping
            ):
                _absorb(api, payload["response"], out, ttl)
            elif kind == "error":
                out.error = _error({"error": payload}) or "error"
        else:
            _absorb(api, payload, out, ttl)
    return out


def _absorb(api: str, payload: Mapping[str, Any], out: Response, ttl: str) -> None:
    if isinstance(payload.get("model"), str):
        out.model = payload["model"]
    if isinstance(payload.get("id"), str) and not out.id:
        out.id = payload["id"]
    out.error = _error(payload) or out.error
    if api == "anthropic":
        _merge_anthropic(out, payload.get("usage"), ttl)
        out.stop = payload.get("stop_reason") or out.stop
        if payload.get("diagnostics") is not None:
            out.diagnostics = payload["diagnostics"]
    else:
        usage = payload.get("usage")
        if isinstance(usage, Mapping):
            out.usage = openai_usage(usage)
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            out.stop = choices[0].get("finish_reason") or out.stop
        if api == "openai-responses" and isinstance(payload.get("status"), str):
            out.stop = payload["status"]


def _merge_anthropic(out: Response, usage: Any, ttl: str) -> None:
    """message_delta carries cumulative counts; later non-null fields win."""
    if not isinstance(usage, Mapping):
        return
    new = anthropic_usage(usage, ttl)
    if out.usage is None:
        out.usage = new
        return
    old = out.usage
    present = {k for k, v in usage.items() if v is not None}
    out.usage = Usage(
        input=new.input if "input_tokens" in present else old.input,
        cache_read=new.cache_read if "cache_read_input_tokens" in present else old.cache_read,
        write_5m=new.write_5m if "cache_creation_input_tokens" in present else old.write_5m,
        write_1h=new.write_1h if "cache_creation_input_tokens" in present else old.write_1h,
        output=new.output if "output_tokens" in present else old.output,
    )


# -- the live stream ----------------------------------------------------------------


def _first_token(api: str, event: bytes) -> bool:
    if api == "anthropic":
        return b"content_block_delta" in event
    if api == "openai-responses":
        return b'.delta"' in event
    for _, data in sse_events(event):
        payload = _json(data)
        if not isinstance(payload, Mapping):
            continue
        for choice in payload.get("choices") or []:
            delta = choice.get("delta") if isinstance(choice, Mapping) else None
            if isinstance(delta, Mapping) and any(
                delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls", "refusal")
            ):
                return True
    return False


def _injected_usage_chunk(event: bytes) -> bool:
    if b'"usage"' not in event:
        return False
    for _, data in sse_events(event):
        payload = _json(data)
        if isinstance(payload, Mapping) and payload.get("choices") == [] and payload.get("usage"):
            return True
    return False


class StreamTap:
    """Watches a response stream as it is forwarded.

    It notes when the first token arrives and, when cachetap asked an OpenAI
    endpoint for usage the client did not ask for, removes that extra chunk so
    the client sees the stream it requested.  Without that it forwards every
    chunk unchanged, the moment it arrives.
    """

    def __init__(self, api: str, streaming: bool = True, strip_usage: bool = False) -> None:
        self.api = api
        self.streaming = streaming
        self.strip_usage = strip_usage and streaming
        self.raw = bytearray()
        self.first_token: float | None = None
        self._pending = b""

    def feed(self, chunk: bytes, now: float) -> bytes:
        self.raw += chunk
        if not self.streaming or (self.first_token is not None and not self.strip_usage):
            return chunk
        self._pending += chunk
        events = _EVENT_END.split(self._pending)
        self._pending = events.pop()
        kept = []
        for event in events:
            if self.first_token is None and _first_token(self.api, event):
                self.first_token = now
            if self.strip_usage and _injected_usage_chunk(event):
                continue
            kept.append(event + b"\n\n")
        if not self.strip_usage:
            if self.first_token is not None:
                self._pending = b""
            return chunk
        return b"".join(kept)

    def flush(self) -> bytes:
        rest, self._pending = self._pending, b""
        return rest if self.strip_usage else b""
