"""What the provider said it billed, read from JSON responses and SSE streams."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

_EVENT_END = re.compile(rb"\r?\n\r?\n")
# What was written to the cache, by how long it is kept: 5m and 1h are Anthropic's, 30m and 12h OpenAI's.
WRITES = ("write_5m", "write_30m", "write_1h", "write_12h")
# OpenAI's service tiers with prices of their own; "priority" is what fast mode used to be called.
_MODES = {"priority": "fast", "fast": "fast", "ultrafast": "ultrafast", "flex": "flex"}
# Claude refusals are free when they come before any output, except in these categories.
_BILLED_REFUSALS = ("bio", "frontier_llm", "reasoning_extraction")


@dataclass
class Usage:
    input: int = 0  # prompt tokens neither read from nor written to the cache
    cache_read: int = 0
    write_5m: int = 0
    write_1h: int = 0
    output: int = 0
    reasoning: int | None = None
    write_30m: int = 0
    write_12h: int = 0

    @property
    def cache_write(self) -> int:
        return self.write_5m + self.write_30m + self.write_1h + self.write_12h

    @property
    def prompt(self) -> int:
        return self.input + self.cache_read + self.cache_write

    @property
    def written(self) -> dict[str, int]:
        """Tokens written to the cache by lifetime, such as ``{"5m": 1200}``."""
        return {w[6:]: getattr(self, w) for w in WRITES if getattr(self, w)}

    def as_dict(self) -> dict[str, int | None]:
        return asdict(self)


@dataclass
class Call:
    """One model call a request was made of: see ``Response.calls``."""

    usage: Usage
    kind: str = "message"
    model: str | None = None  # None: the one that answered
    billed: bool = True


@dataclass
class Response:
    usage: Usage | None = None  # the request's totals, as reported
    # The model calls it took. Usually one; server tools make the model run again on a longer prompt,
    # and compaction, an advisor or a fallback model are extra calls that the totals leave out.
    calls: list[Call] = field(default_factory=list)
    model: str | None = None
    id: str | None = None
    error: str | None = None
    stop: str | None = None
    mode: str = "standard"  # or "fast", "flex", "ultrafast": ways to be served that have their own price
    us_only: bool = False  # so has Claude inference kept in the US
    cleared: int = 0  # prompt tokens the API removed first (context editing)
    unbilled: set[str | None] = field(default_factory=set)  # models that refused for free
    fallback: bool = False  # another model answered than the one asked for, which refused
    silent: bool = False  # the usage does not say what was read from the cache
    diagnostics: Any = None  # the API's own cache diagnostics, when the client asked for them
    thinking: list[bytes] = field(default_factory=list)  # its thinking blocks, see ``thinking_id``
    # What the API says it did with thinking that was sent back, when the client asked: type and path.
    misplaced: list[tuple[str, str]] = field(default_factory=list)
    # The reasoning items OpenAI left out of the prompt although they were sent back: ID and reason.
    withheld: dict[str, str] = field(default_factory=dict)
    events: int = 0

    @property
    def first(self) -> Usage | None:
        """The first call that ran the prompt: what the cache held for it as it was sent."""
        return next((c.usage for c in self.calls if c.kind != "advisor_message"), self.usage)


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def thinking_id(block: Any) -> bytes | None:
    """What tells a thinking block apart from all others; None if it is another kind of block."""
    if not isinstance(block, Mapping) or block.get("type") not in ("thinking", "redacted_thinking"):
        return None
    seal = block.get("signature") or block.get("data")
    if not isinstance(seal, str):
        return None
    return hashlib.blake2b(seal.encode("utf-8", "surrogatepass"), digest_size=16).digest()


def _part(u: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = u.get(name)
    return value if isinstance(value, Mapping) else {}


def _parts(u: Mapping[str, Any], name: str) -> list[Mapping[str, Any]]:
    value = u.get(name)
    return [part for part in value if isinstance(part, Mapping)] if isinstance(value, list) else []


def _word(u: Mapping[str, Any], name: str) -> str | None:
    value = u.get(name)
    return value if isinstance(value, str) else None


def _cached(u: Mapping[str, Any], details: Mapping[str, Any]) -> int | None:
    """Prompt tokens an OpenAI-compatible server read from its cache; None when it does not say.

    vLLM and SGLang leave the count out unless they are told to report it. DeepSeek has a name of its
    own for it, and others put it next to the prompt tokens.
    """
    counts = (details.get("cached_tokens"), u.get("prompt_cache_hit_tokens"), u.get("cached_tokens"))
    return next((_int(count) for count in counts if count is not None), None)


def anthropic_usage(u: Mapping[str, Any], ttl: str = "5m") -> Usage:
    """``ttl`` is the lifetime of what was written, where the usage does not say."""
    usage = Usage(
        input=_int(u.get("input_tokens")),
        cache_read=_int(u.get("cache_read_input_tokens")),
        output=_int(u.get("output_tokens")),
    )
    split = _part(u, "cache_creation")
    if "ephemeral_5m_input_tokens" in split or "ephemeral_1h_input_tokens" in split:
        usage.write_5m = _int(split.get("ephemeral_5m_input_tokens"))
        usage.write_1h = _int(split.get("ephemeral_1h_input_tokens"))
    else:
        setattr(usage, f"write_{ttl}", _int(u.get("cache_creation_input_tokens")))
    thinking = _part(u, "output_tokens_details").get("thinking_tokens")
    usage.reasoning = thinking if isinstance(thinking, int) else None
    return usage


def openai_usage(u: Mapping[str, Any], ttl: str = "30m") -> Usage:
    """Chat Completions (``prompt_tokens``) or Responses (``input_tokens``) usage."""
    if "prompt_tokens" in u:
        prompt, output = _int(u.get("prompt_tokens")), _int(u.get("completion_tokens"))
        details, out_details = _part(u, "prompt_tokens_details"), _part(u, "completion_tokens_details")
    else:
        prompt, output = _int(u.get("input_tokens")), _int(u.get("output_tokens"))
        details, out_details = _part(u, "input_tokens_details"), _part(u, "output_tokens_details")
    reasoning = out_details.get("reasoning_tokens")
    cached = min(_cached(u, details) or 0, prompt)
    written = min(_int(details.get("cache_write_tokens")), prompt - cached)
    usage = Usage(
        input=prompt - cached - written,
        cache_read=cached,
        output=output,
        reasoning=reasoning if isinstance(reasoning, int) else None,
    )
    long = _part(details, "cache_write_tokens_details").get("ttl_12h_tokens")
    if isinstance(long, int):
        usage.write_12h = min(long, written)
        usage.write_30m = written - usage.write_12h
    else:
        setattr(usage, f"write_{ttl}", written)
    return usage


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
    """Usage, model, id and error from a recorded response, streamed or not.

    ``ttl`` is the lifetime the request asked for, for a provider that reports writes without one.
    """
    streamed = "event-stream" in content_type or body.lstrip()[:6] in (b"event:", b"data: ", b"data:{")
    if not streamed:
        payload = _json(body.decode("utf-8", "replace"))
        out = Response(error=_error(payload))
        if isinstance(payload, Mapping):
            _absorb(api, payload, out, ttl)
        return _settled(out)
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
            elif kind == "content_block_start":
                _absorb(api, {"content": [payload.get("content_block")]}, out, ttl)
            elif kind == "content_block_delta" and "signature" in _part(payload, "delta"):
                _absorb(api, {"content": [{**payload["delta"], "type": "thinking"}]}, out, ttl)
            elif kind == "message_delta":  # what message_start could not know yet
                _absorb(api, {**payload, **_part(payload, "delta")}, out, ttl)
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
    return _settled(out)


def _settled(out: Response) -> Response:
    if out.usage is not None and [c.kind for c in out.calls] in ([], ["message"]):
        out.calls = [Call(out.usage)]
    out.fallback = out.fallback or any(c.kind == "fallback_message" for c in out.calls)
    for call in out.calls:
        call.billed = call.usage.output > 0 or (call.model or out.model) not in out.unbilled
    return out


def _absorb(api: str, payload: Mapping[str, Any], out: Response, ttl: str) -> None:
    out.model = _word(payload, "model") or out.model
    out.id = out.id or _word(payload, "id")
    out.error = _error(payload) or out.error
    if api == "anthropic":
        _merge_anthropic(out, payload.get("usage"), ttl)
        out.stop = _word(payload, "stop_reason") or out.stop
        content, refusals = _parts(payload, "content"), []
        out.thinking += [name for name in map(thinking_id, content) if name is not None]
        if "input_transformations" in payload:  # a second list is that of the model it fell back to
            out.misplaced = [
                (str(move.get("type")), str(move.get("path")))
                for move in _parts(payload, "input_transformations")
                if move.get("reason") == "prefix_binding_mismatch"
            ]
        for block in content:
            if block.get("type") == "fallback":  # the rest of the content is the next model's
                refusals.append((_word(_part(block, "from"), "model"), _part(block, "trigger")))
                out.model = _word(_part(block, "to"), "model") or out.model
                out.fallback = True
        if payload.get("stop_reason") == "refusal":
            refusals.append((out.model, _part(payload, "stop_details")))
        out.unbilled |= {who for who, why in refusals if _word(why, "category") not in _BILLED_REFUSALS}
        edits = _parts(_part(payload, "context_management"), "applied_edits")
        cleared = sum(_int(edit.get("cleared_input_tokens")) for edit in edits)
        out.cleared = cleared or out.cleared
        if payload.get("diagnostics") is not None:
            out.diagnostics = payload["diagnostics"]
    else:
        usage = payload.get("usage")
        if isinstance(usage, Mapping):
            out.usage = openai_usage(usage, ttl)
            details = {**_part(usage, "prompt_tokens_details"), **_part(usage, "input_tokens_details")}
            out.silent = _cached(usage, details) is None
        out.mode = _MODES.get(str(payload.get("service_tier")), out.mode)
        if payload.get("prompt_cache_diagnostics") is not None:
            out.diagnostics = payload["prompt_cache_diagnostics"]
        for choice in _parts(payload, "choices")[:1]:
            out.stop = _word(choice, "finish_reason") or out.stop
        if api == "openai-responses":
            out.stop = _word(payload, "status") or out.stop
            items = _parts(payload, "input_transformations")
            out.withheld |= {str(item.get("id")): str(item.get("reason")) for item in items}


def _merge_anthropic(out: Response, usage: Any, ttl: str) -> None:
    """message_start counts the prompt and message_delta everything; a field left out keeps its value."""
    if not isinstance(usage, Mapping):
        return
    usage = {k: v for k, v in usage.items() if v is not None}
    new, old = anthropic_usage(usage, ttl), out.usage
    out.silent = (old is None or out.silent) and "cache_read_input_tokens" not in usage
    if old is not None:
        new.input = new.input if "input_tokens" in usage else old.input
        new.cache_read = new.cache_read if "cache_read_input_tokens" in usage else old.cache_read
        new.output = new.output if "output_tokens" in usage else old.output
        if "cache_creation" not in usage:
            # At most a total. The split by lifetime stays, and what later calls added is at ``ttl``.
            added = max(0, new.cache_write - old.cache_write)
            new.write_5m, new.write_1h = old.write_5m, old.write_1h
            setattr(new, f"write_{ttl}", getattr(new, f"write_{ttl}") + added)
    out.usage = new
    if usage.get("speed") == "fast":
        out.mode = "fast"
    out.us_only = out.us_only or usage.get("inference_geo") == "us"
    out.calls = [
        Call(anthropic_usage(c, ttl), _word(c, "type") or "message", _word(c, "model"))
        for c in _parts(usage, "iterations")
    ]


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
        for choice in _parts(payload, "choices"):
            delta = _part(choice, "delta")
            if any(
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
        kept = []
        pos = 0
        for match in _EVENT_END.finditer(self._pending):
            event = self._pending[pos : match.start()]
            raw_event = self._pending[pos : match.end()]
            pos = match.end()
            if self.first_token is None and _first_token(self.api, event):
                self.first_token = now
            if self.strip_usage and _injected_usage_chunk(event):
                continue
            kept.append(raw_event)
        self._pending = self._pending[pos:]
        if not self.strip_usage:
            if self.first_token is not None:
                self._pending = b""
            return chunk
        return b"".join(kept)

    def flush(self) -> bytes:
        rest, self._pending = self._pending, b""
        return rest if self.strip_usage else b""
