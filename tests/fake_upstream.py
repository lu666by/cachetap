"""A fake Claude and OpenAI API that caches prompts by the documented rules.

It shares no code with cachetap: it renders prompts its own way, counts one
token per four bytes, and applies the rules as the providers document them,
so the tests check cachetap's reasoning against an independent model of the
providers rather than against itself.

Claude API: entries at cache_control breakpoints (explicit, or the automatic
one on the last eligible block), a 20-position lookback in which a run of
tool_use or tool_result blocks is one position, TTLs measured from the start
of the request that wrote or last read the entry, entries readable only once
the writer's response starts, per-model minimums, writes billed past the
longest read.

OpenAI: automatic caching of the longest shared prefix once it is 1,024
tokens or more, reported in 128-token steps; prefixes idle for five minutes
are dropped.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web

MINIMUM = {"claude-sonnet-4-6": 1024, "claude-haiku-4-5": 4096, "claude-opus-5-5": 512}


class Clock:
    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> float:
        return time.time() + self.offset

    def advance(self, seconds: float) -> None:
        self.offset += seconds


def _dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _clean(block: Any) -> Any:
    if isinstance(block, dict):
        return {k: _clean(v) for k, v in block.items() if k != "cache_control"}
    if isinstance(block, list):
        return [_clean(v) for v in block]
    return block


def tokens_of(text: str) -> int:
    return max(1, math.ceil(len(text.encode()) / 4))


@dataclass
class Piece:
    text: str
    tokens: int
    block: str = ""  # "": a parameter; else the block type, for lookback positions
    marker: dict[str, Any] | None = None


@dataclass
class Fake:
    clock: Clock
    first_byte_delay: float = 0.0
    reject_stream_options: bool = False
    output_tokens: int = 5
    cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    openai_cache: list[dict[str, Any]] = field(default_factory=list)
    requests: list[dict[str, Any]] = field(default_factory=list)
    seen_headers: list[dict[str, str]] = field(default_factory=list)

    def evict_all(self) -> None:
        self.cache.clear()
        self.openai_cache.clear()

    # -- Claude --------------------------------------------------------------

    def render_claude(self, body: dict[str, Any]) -> list[Piece]:
        pieces = [Piece("model:" + _dump(body.get("model")), 1)]
        for tool in body.get("tools") or []:
            text = _dump(_clean(tool))
            pieces.append(Piece(text, tokens_of(text), "tool", tool.get("cache_control")))
        pieces.append(Piece("speed:" + _dump(body.get("speed")), 1))
        system = body.get("system")
        if isinstance(system, str):
            pieces.append(Piece(system, tokens_of(system), "text"))
        for block in system if isinstance(system, list) else []:
            text = _dump(_clean(block))
            pieces.append(Piece(text, tokens_of(text), "text", block.get("cache_control")))
        images = "image" in _dump(body.get("messages"))
        pieces.append(Piece("tool_choice:" + _dump(body.get("tool_choice")), 1))
        pieces.append(Piece("images:" + _dump(images), 1))
        pieces.append(
            Piece(
                "thinking:" + _dump([body.get("thinking"), (body.get("output_config") or {}).get("effort")]),
                1,
            )
        )
        for message in body.get("messages") or []:
            content = message["content"]
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for block in blocks:
                text = message["role"] + ":" + _dump(_clean(block))
                pieces.append(
                    Piece(text, tokens_of(text), block.get("type", "text"), block.get("cache_control"))
                )
        auto = body.get("cache_control")
        if auto:
            for piece in reversed(pieces):
                if piece.block and piece.block not in ("thinking", "redacted_thinking"):
                    piece.marker = piece.marker or auto
                    break
        return pieces

    @staticmethod
    def _positions(pieces: list[Piece]) -> list[int]:
        out, pos, run = [], -1, ""
        for piece in pieces:
            if piece.block:
                grouped = piece.block in ("tool_use", "tool_result")
                if not (grouped and piece.block == run):
                    pos += 1
                run = piece.block if grouped else ""
            out.append(pos)
        return out

    @staticmethod
    def _keys(pieces: list[Piece]) -> list[str]:
        keys, h = [], hashlib.sha256()
        for piece in pieces:
            h.update(piece.text.encode() + b"\x00")
            keys.append(h.copy().hexdigest())
        return keys

    def claude_usage(self, body: dict[str, Any], now: float) -> tuple[dict[str, int], list[str]]:
        pieces = self.render_claude(body)
        keys, positions = self._keys(pieces), self._positions(pieces)
        cumulative = list(_running(p.tokens for p in pieces))
        total = cumulative[-1]
        marks = [i for i, p in enumerate(pieces) if p.marker]
        if len(marks) > 4:
            raise web.HTTPBadRequest(
                text=_dump(
                    {
                        "type": "error",
                        "error": {"type": "invalid_request_error", "message": "too many breakpoints"},
                    }
                )
            )
        read_at = -1
        for b in marks:
            for j in range(b, -1, -1):
                if positions[b] - positions[j] > 20:
                    break
                entry = self.cache.get(keys[j])
                if entry and entry["ready"] is not None and entry["ready"] <= now and entry["expires"] > now:
                    read_at = max(read_at, j)
                    break
        if read_at >= 0:
            entry = self.cache[keys[read_at]]
            entry["expires"] = now + entry["ttl"]
        minimum = MINIMUM.get(body.get("model", ""), 1024)
        pending, written_to = [], read_at
        for b in marks:
            if b > read_at and cumulative[b] >= minimum:
                ttl = 3600.0 if (pieces[b].marker or {}).get("ttl") == "1h" else 300.0
                self.cache[keys[b]] = {"expires": now + ttl, "ttl": ttl, "ready": None}
                pending.append(keys[b])
                written_to = max(written_to, b)
        read = cumulative[read_at] if read_at >= 0 else 0
        written = cumulative[written_to] - read if written_to > read_at else 0
        usage = {
            "input_tokens": total - read - written,
            "cache_creation_input_tokens": written,
            "cache_read_input_tokens": read,
            "cache_creation": {"ephemeral_5m_input_tokens": written, "ephemeral_1h_input_tokens": 0},
            "output_tokens": self.output_tokens,
        }
        if any((pieces[b].marker or {}).get("ttl") == "1h" for b in marks if b > read_at):
            usage["cache_creation"] = {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": written}
        return usage, pending

    def _ready(self, keys: list[str]) -> None:
        now = self.clock()
        for key in keys:
            if key in self.cache:
                self.cache[key]["ready"] = now

    async def messages(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)
        self.seen_headers.append(dict(request.headers))
        usage, pending = self.claude_usage(body, self.clock())
        if self.first_byte_delay:
            await asyncio.sleep(self.first_byte_delay)
        message = {
            "id": f"msg_{len(self.requests):04d}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [{"type": "text", "text": "ok " * self.output_tokens}],
            "stop_reason": "end_turn",
            "usage": usage,
        }
        if not body.get("stream"):
            self._ready(pending)
            return web.json_response(message)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        self._ready(pending)
        start = dict(message, content=[], stop_reason=None, usage=dict(usage, output_tokens=1))
        events = [
            ("message_start", {"type": "message_start", "message": start}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            ("ping", {"type": "ping"}),
        ]
        events += [
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok "}},
            )
            for _ in range(self.output_tokens)
        ]
        events += [
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": self.output_tokens},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        for name, data in events:
            await response.write(f"event: {name}\ndata: {_dump(data)}\n\n".encode())
        await response.write_eof()
        return response

    # -- OpenAI ------------------------------------------------------------------

    def render_openai(self, body: dict[str, Any]) -> list[Piece]:
        pieces = [Piece("model:" + _dump(body.get("model")), 1)]
        for tool in body.get("tools") or []:
            text = _dump(tool)
            pieces.append(Piece(text, tokens_of(text)))
        for message in body.get("messages") or []:
            text = _dump(message)
            pieces.append(Piece(text, tokens_of(text)))
        return pieces

    def openai_usage(self, body: dict[str, Any], now: float) -> dict[str, Any]:
        pieces = self.render_openai(body)
        texts = [p.text for p in pieces]
        cumulative = list(_running(p.tokens for p in pieces))
        self.openai_cache = [c for c in self.openai_cache if c["touched"] + 300 > now]
        shared = 0
        for cached in self.openai_cache:
            n = 0
            while n < min(len(texts), len(cached["texts"])) and texts[n] == cached["texts"][n]:
                n += 1
            if n:
                shared = max(shared, cumulative[n - 1])
                cached["touched"] = now
        read = 0 if shared < 1024 else 1024 + (shared - 1024) // 128 * 128
        if cumulative[-1] >= 1024:
            self.openai_cache.append({"texts": texts, "touched": now})
        prompt = cumulative[-1]
        return {
            "prompt_tokens": prompt,
            "completion_tokens": self.output_tokens,
            "total_tokens": prompt + self.output_tokens,
            "prompt_tokens_details": {"cached_tokens": read},
        }

    async def chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)
        self.seen_headers.append(dict(request.headers))
        if self.reject_stream_options and "stream_options" in body:
            return web.json_response(
                {
                    "error": {
                        "message": "Unrecognized request argument supplied: stream_options",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": None,
                    }
                },
                status=400,
            )
        usage = self.openai_usage(body, self.clock())
        base = {"id": "chatcmpl-1", "object": "chat.completion", "model": body["model"], "created": 0}
        if not body.get("stream"):
            return web.json_response(
                dict(
                    base,
                    choices=[
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    usage=usage,
                )
            )
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        include = bool((body.get("stream_options") or {}).get("include_usage"))
        chunk = dict(base, object="chat.completion.chunk")
        extra = {"usage": None} if include else {}
        for piece in ["ok", " fine"]:
            data = dict(
                chunk, choices=[{"index": 0, "delta": {"content": piece}, "finish_reason": None}], **extra
            )
            await response.write(f"data: {_dump(data)}\n\n".encode())
        data = dict(chunk, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], **extra)
        await response.write(f"data: {_dump(data)}\n\n".encode())
        if include:
            await response.write(f"data: {_dump(dict(chunk, choices=[], usage=usage))}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    async def models(self, request: web.Request) -> web.Response:
        self.seen_headers.append(dict(request.headers))
        return web.json_response({"data": [{"id": "fake"}], "query": request.query_string})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024**2)
        app.router.add_post("/v1/messages", self.messages)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/v1/models", self.models)
        return app


def _running(values: Any) -> Any:
    total = 0
    for v in values:
        total += v
        yield total
