"""A fake Claude and OpenAI API that caches prompts by the documented rules.

It shares no code with cachetap: it renders prompts its own way, counts one
token per four bytes, and applies the rules as the providers document them,
so the tests check cachetap's reasoning against an independent model of the
providers rather than against itself.

Claude API: entries at cache_control breakpoints (explicit, or the automatic
one on the last eligible block), a lookback of 20 positions, the breakpoint's
own included, in which a run of tool_use or tool_result blocks is one
position, TTLs measured from the start of the request that wrote or last read
the entry, entries readable only once the writer's response starts, per-model
minimums, writes billed past the longest read and split by TTL.  Left out of
the prompt: the history before a compaction block, the thinking of earlier
turns on older models, deferred tools and, on Anthropic's own API, the line
Claude Code puts first in the system prompt.

Models in ``CHECKS`` sign their thinking with a hash of all that came before it, and refuse a request
that sends it back after anything else.  A system message with ``clear_at`` is in the prompt until the
next user message.

OpenAI before GPT-5.6: automatic caching of the longest shared prefix once it
is 1,024 tokens or more, reported in 128-token steps; prefixes idle for five
minutes are dropped.

OpenAI from GPT-5.6 on: entries at breakpoints, one of them implicit at the
end of the latest message that can have one; reads only at the breakpoints
and message ends the request offers; lifetimes of 30 minutes and 12 hours.

Reasoning that is sent back to OpenAI: models before GPT-5.6 leave out that of
earlier turns, and those from GPT-6.2 on all that does not follow what it
followed when it was made.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web

MINIMUM = {
    "claude-sonnet-4-6": 1024,
    "claude-haiku-4-5": 4096,
    "claude-opus-5-5": 512,
    "claude-opus-5-6": 512,
}
FORGETS_THINKING = ("claude-sonnet-4-5", "claude-haiku-4-5")  # of all turns but the last
DEFAULTS = {  # thinking and effort; other models:
    "claude-opus-5-5": ("adaptive", "medium"),
    "claude-opus-5-6": ("adaptive", "medium"),
}
OLD_DEFAULTS = ("disabled", "high")
CHECKS = ("claude-opus-5-6",)
MARKERS = ("cache_control", "prompt_cache_breakpoint")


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
        return {k: _clean(v) for k, v in block.items() if k not in MARKERS}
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
    once: bool = False  # in the prompt for one turn


@dataclass
class Fake:
    clock: Clock
    first_byte_delay: float = 0.0
    reject_stream_options: bool = False
    output_tokens: int = 5
    first_party: bool = True  # the Claude API itself, not a gateway or a cloud
    cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    openai_cache: list[dict[str, Any]] = field(default_factory=list)
    requests: list[dict[str, Any]] = field(default_factory=list)
    seen_headers: list[Mapping[str, str]] = field(default_factory=list)
    seen_paths: list[str] = field(default_factory=list)

    def evict_all(self) -> None:
        self.cache.clear()
        self.openai_cache.clear()

    # -- Claude --------------------------------------------------------------

    def render_claude(self, body: dict[str, Any]) -> list[Piece]:
        pieces = [Piece("model:" + _dump(body.get("model")), 1)]
        for tool in body.get("tools") or []:
            if tool.get("defer_loading"):
                continue
            text = _dump(_clean(tool))
            pieces.append(Piece(text, tokens_of(text), "tool", tool.get("cache_control")))
        pieces.append(Piece("speed:" + _dump(body.get("speed")), 1))
        system = body.get("system")
        if self.first_party and isinstance(system, list) and system[0]["text"].startswith("x-anthropic-bill"):
            system = system[1:]
        if isinstance(system, str):
            pieces.append(Piece(system, tokens_of(system), "text"))
        for block in system if isinstance(system, list) else []:
            text = _dump(_clean(block))
            pieces.append(Piece(text, tokens_of(text), "text", block.get("cache_control")))
        images = "image" in _dump(body.get("messages"))
        pieces.append(Piece("tool_choice:" + _dump(body.get("tool_choice")), 1))
        pieces.append(Piece("images:" + _dump(images), 1))
        thinking, effort = DEFAULTS.get(body.get("model", ""), OLD_DEFAULTS)
        settings = {
            "type": thinking,
            **(body.get("thinking") or {}),
            "effort": (body.get("output_config") or {}).get("effort", effort),
        }
        settings.pop("display", None)  # only what the client gets to see
        pieces.append(Piece("thinking:" + _dump(settings), 1))
        blocks: list[tuple[str, int, dict[str, Any]]] = []
        turn = 0
        messages = body.get("messages") or []
        newest = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        for i, message in enumerate(messages):
            once = message.get("clear_at") == "next_user_message"
            if once and i < newest:
                continue
            content = message["content"]
            content = [{"type": "text", "text": content}] if isinstance(content, str) else content
            if message["role"] == "user" and any(b.get("type") != "tool_result" for b in content):
                turn += 1
            blocks += [(message["role"] + "!" * once, turn, block) for block in content]
        summaries = [
            i for i, (_, _, b) in enumerate(blocks) if b.get("type") == "compaction" and b["content"]
        ]
        for role, n, block in blocks[summaries[-1] if summaries else 0 :]:
            kind = block.get("type", "text")
            if kind == "thinking" and n < turn and body.get("model") in FORGETS_THINKING:
                continue
            text = role.strip("!") + ":" + _dump(_clean(block))
            pieces.append(Piece(text, tokens_of(text), kind, block.get("cache_control")))
            pieces[-1].once = role.endswith("!")
        auto = body.get("cache_control")
        if auto:
            for piece in reversed(pieces):
                if piece.block and piece.block not in ("thinking", "redacted_thinking") and not piece.once:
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
        minimum = MINIMUM.get(body.get("model", ""), 1024)
        ttls = {b: 3600.0 if (pieces[b].marker or {}).get("ttl") == "1h" else 300.0 for b in marks}

        def live(j: int) -> bool:
            entry = self.cache.get(keys[j])
            return (
                entry is not None and entry["ready"] is not None and entry["ready"] <= now < entry["expires"]
            )

        read_at = -1
        for b in marks:
            for j in range(b, -1, -1):
                if positions[b] - positions[j] >= 20:
                    break
                if live(j):
                    # A 5-minute entry does not count if a 1-hour block after it is a miss.
                    missed = [h for h in marks if ttls[h] == 3600 and h > j and not live(h)]
                    if self.cache[keys[j]]["ttl"] == 3600 or not missed:
                        read_at = max(read_at, j)
                        break
        for j in {read_at, *(b for b in marks if b < read_at and live(b))} - {-1}:
            self.cache[keys[j]]["expires"] = now + self.cache[keys[j]]["ttl"]
        writes = [b for b in marks if b > read_at and cumulative[b] >= minimum]
        for b in writes:
            self.cache[keys[b]] = {"expires": now + ttls[b], "ttl": ttls[b], "ready": None}
        read = cumulative[read_at] if read_at >= 0 else 0
        long = (
            cumulative[max(b for b in writes if ttls[b] == 3600)] if 3600 in map(ttls.get, writes) else read
        )
        end = cumulative[writes[-1]] if writes else read
        usage = {
            "input_tokens": total - end,
            "cache_creation_input_tokens": end - read,
            "cache_read_input_tokens": read,
            "cache_creation": {
                "ephemeral_5m_input_tokens": end - long,
                "ephemeral_1h_input_tokens": long - read,
            },
            "output_tokens": self.output_tokens,
        }
        return usage, [keys[b] for b in writes]

    def signature(self, body: dict[str, Any], messages: list[Any], before: str) -> str:
        """Seals thinking that follows ``messages``, and in which the thinking ``before`` comes first."""
        history = [{k: _without_thinking(v) if k == "content" else v for k, v in m.items()} for m in messages]
        tools = [t for t in body.get("tools") or [] if not t.get("defer_loading")]
        sent = json.dumps(_clean([tools, body.get("system"), history]), sort_keys=True)
        names = (hashlib.sha256(text.encode()).hexdigest()[:24] for text in (sent, before))
        return ".".join([*names, str(len(self.requests))])

    def misplaced(self, body: dict[str, Any]) -> list[str]:
        """The thinking blocks that do not follow what they followed when they were written."""
        out, before = [], ""
        for i, message in enumerate(body["messages"]):
            content = message["content"] if isinstance(message["content"], list) else []
            for j, block in enumerate(content):
                if block.get("type") != "thinking":
                    continue
                part = [{**message, "content": content[:j]}] if j else []
                is_now = self.signature(body, [*body["messages"][:i], *part], before).split(".")
                was = block["signature"].split(".")
                if is_now[0] != was[0] or (before and is_now[1] != was[1]):
                    out.append(f"messages.{i}.content.{j}")
                before = block["signature"]
        return out

    def _ready(self, keys: list[str], now: float | None = None) -> None:
        for key in keys:
            if key in self.cache:
                self.cache[key]["ready"] = self.clock() if now is None else now

    def _saw(self, request: web.Request, body: dict[str, Any] | None = None) -> None:
        self.seen_headers.append(request.headers)
        self.seen_paths.append(request.path_qs)
        if body is not None:
            self.requests.append(body)

    async def messages(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self._saw(request, body)
        content: list[dict[str, Any]] = [{"type": "text", "text": "ok " * self.output_tokens}]
        extra: dict[str, Any] = {}
        if body["model"] in CHECKS:
            wrong = self.misplaced(body)
            binding = (body.get("thinking") or {}).get("block_binding") or {}
            if wrong and binding.get("prefix_mismatch_behavior") != "drop_block":
                return web.json_response(_bound(wrong[0]), status=400)
            if binding:
                entry = {"type": "thinking_dropped", "reason": "prefix_binding_mismatch"}
                extra["input_transformations"] = [{**entry, "path": path} for path in wrong]
            blocks = [b for m in body["messages"] if isinstance(m["content"], list) for b in m["content"]]
            last = next((b["signature"] for b in reversed(blocks) if b.get("type") == "thinking"), "")
            seal = self.signature(body, body["messages"], last)
            content.insert(0, {"type": "thinking", "thinking": "", "signature": seal})
        usage, pending = self.claude_usage(body, self.clock())
        if self.first_byte_delay:
            await asyncio.sleep(self.first_byte_delay)
        message = {
            "id": f"msg_{len(self.requests):04d}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": content,
            "stop_reason": "end_turn",
            "usage": usage,
            **extra,
        }
        if not body.get("stream"):
            self._ready(pending)
            return web.json_response(message)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        self._ready(pending)
        start = dict(message, content=[], stop_reason=None, usage=dict(usage, output_tokens=1))
        events: list[tuple[str, dict[str, Any]]] = [
            ("message_start", {"type": "message_start", "message": start})
        ]
        for block in content[:-1]:
            delta = {"type": "signature_delta", "signature": block["signature"]}
            events += [
                ("content_block_start", {"index": 0, "content_block": {**block, "signature": ""}}),
                ("content_block_delta", {"index": 0, "delta": delta}),
            ]
        events += [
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
            await response.write(f"event: {name}\ndata: {_dump({'type': name, **data})}\n\n".encode())
        await response.write_eof()
        return response

    # -- OpenAI ------------------------------------------------------------------

    def thought(self, body: dict[str, Any]) -> dict[str, Any]:
        """The reasoning in the answer to a Responses request. Its ID stands for what came before it."""
        before = [item for item in body["input"] if item.get("type") != "reasoning"]
        seen = [body.get("tools"), before] + [body.get("instructions")] * (_version(body) < (6, 2))
        name = hashlib.sha256(_dump(seen).encode()).hexdigest()
        user = hashlib.sha256(_dump(body.get("safety_identifier")).encode()).hexdigest()[:8]
        name = f"rs_{name[:24]}{user}"
        return {"type": "reasoning", "id": name, "summary": [], "encrypted_content": name * 20}

    def withheld(self, body: dict[str, Any]) -> list[dict[str, str]]:
        """The reasoning in the request that the model does not get to see."""
        history = body.get("input") if isinstance(body.get("input"), list) else []
        turn = max((i for i, item in enumerate(history) if item.get("role") == "user"), default=0)
        out = []
        for i, item in enumerate(history):
            if item.get("type") != "reasoning":
                continue
            reason = "turn_boundary" if _version(body) < (5, 6) and i < turn else ""
            if _version(body) >= (6, 2):
                expected = self.thought({**body, "input": history[:i]})["id"]
                if expected[-8:] != item["id"][-8:]:
                    reason = "end_user_mismatch"
                elif expected != item["id"]:
                    reason = "prefix_mismatch"
            if reason:
                out.append({"type": "reasoning", "id": item["id"], "action": "removed", "reason": reason})
        return out

    def render_openai(self, body: dict[str, Any]) -> list[Piece]:
        pieces = [Piece("model:" + _dump(body.get("model")), 1)]
        for tool in body.get("tools") or []:
            text = _dump(tool)
            pieces.append(Piece(text, tokens_of(text)))
        if body.get("instructions"):
            pieces.append(Piece(body["instructions"], tokens_of(body["instructions"])))
        gone = {item["id"] for item in self.withheld(body)}
        for message in body.get("messages") or body.get("input") or []:
            if message.get("id") in gone:
                continue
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
        if "input" in body:
            usage = {"input_tokens": prompt, "output_tokens": self.output_tokens}
            return {**usage, "input_tokens_details": {"cached_tokens": read}}
        return {
            "prompt_tokens": prompt,
            "completion_tokens": self.output_tokens,
            "total_tokens": prompt + self.output_tokens,
            "prompt_tokens_details": {"cached_tokens": read},
        }

    def gpt56_usage(self, body: dict[str, Any], now: float) -> tuple[dict[str, Any], list[str]]:
        """GPT-5.6 and later, for Chat Completions (``messages``) and Responses (``input``) requests."""
        chat = "messages" in body
        apart = ("tools", "messages", "input", "instructions", "prompt_cache_options", "stream")
        apart += ("safety_identifier", "metadata", "client_metadata")
        pieces = [Piece(_dump({k: v for k, v in sorted(body.items()) if k not in apart}), 1)]
        for tool in body.get("tools") or []:
            passed_on = ("authorization", "headers") if tool.get("type") == "mcp" else ()
            text = _dump({k: v for k, v in tool.items() if k not in passed_on})
            pieces.append(Piece(text, tokens_of(text)))
        messages: list[tuple[str, int]] = []  # role, last piece
        late = _version(body) >= (6, 2)
        instructions = body.get("instructions")
        if instructions and not late:
            pieces.append(Piece(instructions, tokens_of(instructions)))
            messages.append(("developer", len(pieces) - 1))
        items = body["messages"] if chat else body["input"]
        gone = {item["id"] for item in self.withheld(body)}
        for item in [{"role": "user", "content": items}] if isinstance(items, str) else items:
            if item.get("id") in gone:
                continue
            role = item.get("role") or item["type"]
            role = {"system": "developer", "function_call_output": "tool"}.get(role, role)
            field_ = "content" if "content" in item else "output"
            head = role + _dump({k: v for k, v in item.items() if k != field_})
            pieces.append(Piece(head, tokens_of(head)))
            parts = item.get(field_)
            for part in parts if isinstance(parts, list) else [parts] if parts else []:
                marker = part.get("prompt_cache_breakpoint") if isinstance(part, dict) else None
                pieces.append(Piece(_dump(_clean(part)), tokens_of(_dump(_clean(part))), "part", marker))
            messages.append((role, len(pieces) - 1))
        if instructions and late:
            pieces.append(Piece(instructions, tokens_of(instructions)))

        opening = 0
        while opening < len(messages) and messages[opening][0] == "developer":
            opening += 1
        eligible = [messages[opening - 1][1]] if opening else []
        for n in range(opening, len(messages)):
            role, end = messages[n]
            last_of_group = n + 1 == len(messages) or messages[n + 1][0] != role
            if role == "user" or (role == "tool" and last_of_group):
                eligible.append(end)
        options = body.get("prompt_cache_options") or {}
        explicit = [i for i, p in enumerate(pieces) if p.marker]
        implicit = eligible[-1:] if options.get("mode") != "explicit" else []
        long = {
            i: ((pieces[i].marker or {}).get("ttl") or options.get("ttl")) == "12h"
            for i in range(len(pieces))
        }
        offered = {*explicit[:2], *explicit[-50:], *implicit}
        if implicit:
            offered |= {*eligible[-21:], *([messages[opening - 1][1]] if opening else [])}
        keys, cumulative = self._keys(pieces), list(_running(p.tokens for p in pieces))
        chosen = sorted({*implicit, *explicit[-4 + len(implicit) :]})
        chosen = [i for i in chosen if cumulative[i] >= 1024]
        asked = max((i for i in chosen if long[i]), default=-1)  # 12 hours, for everything through here

        def size(i: int) -> int:
            return cumulative[i] if i >= 0 else 0

        entries = {i: self.cache[keys[i]] for i in offered if keys[i] in self.cache}
        live = [i for i, e in entries.items() if e["ready"] is not None and e["ready"] <= now < e["expires"]]
        read_at = max(live, default=-1)
        covered = max((i for i in live if entries[i]["long"]), default=-1)  # has the 12 hours already
        read, written_long = size(read_at), 0
        if asked > covered:  # no credit for shorter coverage
            written_long = size(asked) - size(covered)
            read = size(covered) + max(0, size(read_at) - size(asked))
        for i in live:
            if i in (read_at, covered):
                entries[i]["expires"] = max(entries[i]["expires"], now + 1800)
        writes = [i for i in chosen if i > read_at or covered < i <= asked]
        for i in writes:
            life = 43200 if i <= asked else 1800
            self.cache[keys[i]] = {"expires": now + life, "long": i <= asked, "ready": None}
        written = max(size(max(writes, default=-1)), size(read_at)) - read
        details = {"cached_tokens": read, "cache_write_tokens": written}
        if chat:
            usage = {"prompt_tokens": cumulative[-1], "completion_tokens": self.output_tokens}
            return {**usage, "prompt_tokens_details": details}, [keys[i] for i in writes]
        details["cache_write_tokens_details"] = {
            "ttl_30m_tokens": written - written_long,
            "ttl_12h_tokens": written_long,
        }
        usage = {"input_tokens": cumulative[-1], "output_tokens": self.output_tokens}
        return {**usage, "input_tokens_details": details}, [keys[i] for i in writes]

    async def chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self._saw(request, body)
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

    async def responses(self, request: web.Request) -> web.Response:
        body = await request.json()
        self._saw(request, body)
        usage, written = self.gpt56_usage(body, self.clock())
        self._ready(written)
        said = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}
        return web.json_response(
            {"id": "resp_1", "object": "response", "model": body["model"], "output": [said], "usage": usage}
        )

    async def models(self, request: web.Request) -> web.Response:
        self._saw(request)
        return web.json_response({"data": [{"id": "fake"}], "query": request.query_string})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024**2)
        app.router.add_post("/v1/messages", self.messages)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/responses", self.responses)
        app.router.add_get("/v1/models", self.models)
        return app


def _version(body: dict[str, Any]) -> tuple[int, ...]:
    return tuple(map(int, re.findall(r"\d+", str(body["model"]))[:2]))


def _without_thinking(content: Any) -> Any:
    return [b for b in content if b.get("type") != "thinking"] if isinstance(content, list) else content


def _bound(path: str) -> dict[str, Any]:
    message = (
        f"{path}: Invalid `signature` in `thinking` block. The block is bound to a different conversation. "
        'Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to "drop_block".'
    )
    return {"type": "error", "error": {"type": "invalid_request_error", "message": message}}


def _running(values: Any) -> Any:
    total = 0
    for v in values:
        total += v
        yield total
