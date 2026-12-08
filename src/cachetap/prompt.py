"""Prompts as the provider's cache sees them: an ordered list of segments.

Prompt caching is a prefix match over the rendered prompt.  Anthropic renders
tools, then the system prompt, then the messages, and a few request
parameters sit between those tiers: changing ``speed`` keeps the tools cache
but invalidates the system prompt and everything after it; changing
``tool_choice``, adding the first image or changing ``thinking`` keeps tools
and system but invalidates the messages.  OpenAI caches the longest common
prefix automatically, tools and structured-output schemas first.

A :class:`Prompt` makes that order explicit.  Each segment is one tool
definition, one system block, one content block of one message, or one
parameter, serialised as compact JSON with ``cache_control`` markers removed:
the marker moves from turn to turn and is not part of the content.  A chain
of hashes over the segments finds the longest common prefix of two prompts
in O(log n) dictionary lookups, the way vLLM and SGLang find cached KV
blocks.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

LOOKBACK = 20  # positions an Anthropic breakpoint walks back to find an entry
BYTES_PER_TOKEN = 3.6  # fallback when the response reports no usage


@dataclass(frozen=True)
class Segment:
    path: str  # where it is in the request, e.g. "messages[3].content[0]"
    kind: str  # "tool", "system.text", "user.text", "assistant.tool_use", "param", ...
    data: str  # compact JSON, cache_control removed
    position: bool = True  # a content block (counts towards Anthropic's lookback)
    image_tokens: float | None = None  # estimated tokens, for image blocks

    @property
    def text(self) -> str:
        """The human-readable content: the ``text`` field of a text block, else the JSON."""
        try:
            value = json.loads(self.data)
        except ValueError:
            return self.data
        if isinstance(value, dict):
            for key in ("text", "content", "thinking"):
                if isinstance(value.get(key), str):
                    return value[key]
        return self.data


@dataclass
class Prompt:
    api: str  # "anthropic", "openai-chat", "openai-responses"
    model: str
    segments: list[Segment]
    breakpoints: dict[int, str] = field(default_factory=dict)  # segment index -> TTL "5m"/"1h"
    cache_key: str | None = None  # OpenAI prompt_cache_key
    retention: str | None = None  # OpenAI prompt_cache_retention
    hidden_prefix: bool = False  # part of the prompt is server-side (previous_response_id)
    chain: list[bytes] = field(default_factory=list)
    hashes: list[bytes] = field(default_factory=list)  # each segment on its own
    by_path: dict[str, bytes] = field(default_factory=dict)
    positions: list[int] = field(default_factory=list)
    tokens: list[float] = field(default_factory=list)  # cumulative estimate after each segment

    def __post_init__(self) -> None:
        self.chain = chain_hashes(self.segments)
        self.hashes = [_digest(s) for s in self.segments]
        self.by_path = {s.path: h for s, h in zip(self.segments, self.hashes, strict=True)}
        self.positions = block_positions(self.segments)
        self.estimate(None)

    def __len__(self) -> int:
        return len(self.segments)

    @property
    def last_breakpoint(self) -> int | None:
        return max(self.breakpoints) if self.breakpoints else None

    def _weights(self) -> list[float]:
        return [
            s.image_tokens if s.image_tokens is not None else len(s.data.encode()) / BYTES_PER_TOKEN
            for s in self.segments
        ]

    def estimate(self, total_tokens: int | None) -> None:
        """Spread the billed prompt size over the segments, images by their own estimate."""
        images = sum(s.image_tokens or 0 for s in self.segments)
        text = sum(len(s.data.encode()) for s in self.segments if s.image_tokens is None)
        if total_tokens and total_tokens > images and text:
            per_byte = (total_tokens - images) / text
        else:
            per_byte = 1 / BYTES_PER_TOKEN
        running, out = 0.0, []
        for s in self.segments:
            running += s.image_tokens if s.image_tokens is not None else len(s.data.encode()) * per_byte
            out.append(running)
        self.tokens = out

    def nearest(self, tokens: float, among: Iterable[int]) -> int:
        """The segment in ``among`` whose prefix, as currently estimated, is closest to ``tokens``."""
        return min(among, key=lambda i: abs(math.log(max(self.tokens[i], 1.0) / max(tokens, 1.0))))

    def calibrate(self, total: int, anchors: dict[int, float] | None = None) -> None:
        """Fit the estimate to the bill.

        ``anchors`` pins the prefix through a segment to a size the provider
        reported: where its cache read ended, where its cache write ended.
        Between anchors the tokens are spread by bytes (images by their own
        estimate), so every boundary cachetap reasons about is either exact
        or interpolated between two exact ones.
        """
        if total <= 0 or not self.segments:
            return
        weights = self._weights()
        last = len(weights) - 1
        points: list[tuple[int, float]] = []
        for seg, value in sorted((anchors or {}).items()):
            if 0 <= seg < last and 0 < value <= total and (not points or (value >= points[-1][1])):
                points.append((seg, float(value)))
        points.append((last, float(total)))
        scaled: list[float] = []
        start, base = 0, 0.0
        for seg, value in points:
            chunk = weights[start : seg + 1]
            if chunk:
                need, mass = value - base, sum(chunk)
                scaled += [w * need / mass for w in chunk] if mass > 0 else [need / len(chunk)] * len(chunk)
            start, base = seg + 1, value
        self.tokens = list(_cumulative(scaled))

    def tokens_before(self, index: int) -> float:
        """Estimated tokens in segments ``[0, index)``."""
        return self.tokens[index - 1] if index > 0 else 0.0

    def tokens_through(self, index: int) -> float:
        """Estimated tokens in segments ``[0, index]``."""
        return self.tokens[index] if index >= 0 else 0.0


def canon(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def strip_cache_control(block: Any) -> Any:
    """``block`` without ``cache_control`` markers, in it or in nested content blocks."""
    if isinstance(block, list):
        return [strip_cache_control(b) for b in block]
    if not isinstance(block, dict):
        return block
    out = {}
    for key, value in block.items():
        if key == "cache_control":
            continue
        # tool inputs and schemas are the user's data: leave them alone
        out[key] = value if key in ("input", "input_schema", "parameters") else strip_cache_control(value)
    return out


def _cumulative(values: Iterable[float]) -> Iterable[float]:
    running = 0.0
    for v in values:
        running += v
        yield running


def _digest(s: Segment) -> bytes:
    h = hashlib.blake2b(digest_size=12)
    h.update(s.kind.encode())
    h.update(b"\0")
    h.update(s.data.encode())
    return h.digest()


def chain_hashes(segments: Iterable[Segment]) -> list[bytes]:
    chain, previous = [], b""
    for s in segments:
        h = hashlib.blake2b(previous, digest_size=16)
        h.update(s.kind.encode())
        h.update(b"\0")
        h.update(s.data.encode())
        previous = h.digest()
        chain.append(previous)
    return chain


def block_positions(segments: list[Segment]) -> list[int]:
    """Anthropic's lookback positions: one per block, a run of tool_use (or tool_result) is one."""
    out, pos, previous = [], -1, ""
    for s in segments:
        if s.position:
            run = s.kind.endswith((".tool_use", ".tool_result"))
            if not (run and s.kind.split(".")[-1] == previous):
                pos += 1
            previous = s.kind.split(".")[-1] if run else ""
        out.append(max(pos, 0))
    return out


def common_prefix(a: Prompt, b: Prompt) -> int:
    """Number of leading segments ``a`` and ``b`` share."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:  # the chain makes "shares k segments" monotone in k
        mid = (lo + hi + 1) // 2
        if a.chain[mid - 1] == b.chain[mid - 1]:
            lo = mid
        else:
            hi = mid - 1
    return lo


# -- images -------------------------------------------------------------------


def image_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from a PNG, GIF, WebP or JPEG header."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        return w, h
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        w, h = struct.unpack("<HH", data[6:10])
        return w, h
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        chunk = data[12:16]
        if chunk == b"VP8 ":
            w, h = struct.unpack("<HH", data[26:30])
            return w & 0x3FFF, h & 0x3FFF
        if chunk == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if chunk == b"VP8X":
            return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            length = struct.unpack(">H", data[i + 2 : i + 4])[0]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return w, h
            i += 2 + length
    return None


def _decode(data: str) -> bytes:
    if data.startswith("data:"):
        data = data.partition(",")[2]
    try:
        return base64.b64decode(data[: 4 * 1024 * 1024], validate=False)
    except (binascii.Error, ValueError):
        return b""


def anthropic_image_tokens(size: tuple[int, int] | None) -> float:
    """About (width x height) / 750 after the API's resize to 1568 px and 1.15 MP."""
    if size is None:
        return 1600.0
    w, h = size
    if w <= 0 or h <= 0:
        return 1600.0
    scale = min(1.0, 1568 / max(w, h), math.sqrt(1_150_000 / (w * h)))
    return math.ceil((w * scale) * (h * scale) / 750)


def openai_image_tokens(size: tuple[int, int] | None, detail: str | None) -> float:
    """GPT-4o-style tiles: 85 + 170 per 512 px tile after fitting 2048 px and a 768 px short side."""
    if detail == "low":
        return 85.0
    if size is None:
        return 765.0
    w, h = size
    if w <= 0 or h <= 0:
        return 765.0
    scale = min(1.0, 2048 / max(w, h))
    fw, fh = w * scale, h * scale
    scale = min(1.0, 768 / min(fw, fh))
    fw, fh = fw * scale, fh * scale
    return 85 + 170 * math.ceil(fw / 512) * math.ceil(fh / 512)


# -- Anthropic Messages ---------------------------------------------------------


def _param(path: str, value: Any) -> Segment:
    return Segment(path, "param", canon(value), position=False)


def _ttl(marker: Any) -> str:
    return str(marker.get("ttl", "5m")) if isinstance(marker, dict) else "5m"


def _anthropic_block(path: str, kind: str, block: Any) -> Segment:
    image = None
    if isinstance(block, dict) and block.get("type") == "image":
        source = block.get("source") or {}
        size = image_size(_decode(source["data"])) if source.get("type") == "base64" else None
        image = anthropic_image_tokens(size)
    return Segment(path, kind, canon(strip_cache_control(block)), image_tokens=image)


def _has_image(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("type") == "image":
            return True
        return any(_has_image(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_image(v) for v in value)
    return False


def anthropic_prompt(body: Mapping[str, Any]) -> Prompt:
    """Linearize a ``/v1/messages`` request in render order."""
    segs: list[Segment] = [_param("model", body.get("model"))]
    breakpoints: dict[int, str] = {}

    def add(seg: Segment, marker: Any = None) -> None:
        segs.append(seg)
        if marker is not None:
            breakpoints[len(segs) - 1] = _ttl(marker)

    for i, tool in enumerate(body.get("tools") or []):
        add(
            Segment(f"tools[{i}]", "tool", canon(strip_cache_control(tool))),
            (tool or {}).get("cache_control"),
        )
    add(_param("speed", body.get("speed")))
    system = body.get("system")
    if isinstance(system, str):
        add(Segment("system", "system.text", canon({"type": "text", "text": system})))
    elif isinstance(system, list):
        for j, block in enumerate(system):
            marker = block.get("cache_control") if isinstance(block, dict) else None
            add(_anthropic_block(f"system[{j}]", f"system.{_type(block)}", block), marker)
    add(_param("tool_choice", body.get("tool_choice")))
    add(_param("images", _has_image(body.get("messages"))))
    thinking = {"thinking": body.get("thinking"), "effort": (body.get("output_config") or {}).get("effort")}
    add(_param("thinking", thinking))
    for i, message in enumerate(body.get("messages") or []):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role"))
        extra = {k: v for k, v in message.items() if k not in ("role", "content")}
        if extra:
            add(_param(f"messages[{i}]", extra))
        content = message.get("content")
        if isinstance(content, str):
            add(Segment(f"messages[{i}].content", f"{role}.text", canon({"type": "text", "text": content})))
        elif isinstance(content, list):
            for j, block in enumerate(content):
                marker = block.get("cache_control") if isinstance(block, dict) else None
                add(_anthropic_block(f"messages[{i}].content[{j}]", f"{role}.{_type(block)}", block), marker)
    auto = body.get("cache_control")
    if isinstance(auto, dict):
        # Automatic caching: the last block that can carry a marker.
        for k in range(len(segs) - 1, -1, -1):
            if segs[k].position and not segs[k].kind.endswith(("thinking", "redacted_thinking")):
                breakpoints.setdefault(k, _ttl(auto))
                break
    return Prompt("anthropic", str(body.get("model")), segs, breakpoints)


def _type(block: Any) -> str:
    return str(block.get("type", "text")) if isinstance(block, dict) else "text"


# -- OpenAI Chat Completions and Responses --------------------------------------


def _openai_image(part: Mapping[str, Any]) -> float | None:
    if part.get("type") == "image_url":
        spec = part.get("image_url") or {}
        url = spec.get("url", "") if isinstance(spec, dict) else str(spec)
        detail = spec.get("detail") if isinstance(spec, dict) else None
    elif part.get("type") == "input_image":
        url, detail = str(part.get("image_url") or ""), part.get("detail")
    else:
        return None
    size = image_size(_decode(url)) if url.startswith("data:") else None
    return openai_image_tokens(size, detail)


def _openai_part(path: str, kind: str, part: Any) -> Segment:
    image = _openai_image(part) if isinstance(part, dict) else None
    return Segment(path, kind, canon(part), image_tokens=image)


def openai_chat_prompt(body: Mapping[str, Any]) -> Prompt:
    """Linearize a ``/v1/chat/completions`` request: tools, response format, then messages."""
    segs: list[Segment] = [_param("model", body.get("model"))]
    for i, tool in enumerate(body.get("tools") or body.get("functions") or []):
        segs.append(Segment(f"tools[{i}]", "tool", canon(tool)))
    if body.get("response_format") is not None:
        segs.append(Segment("response_format", "param", canon(body["response_format"])))
    for i, message in enumerate(body.get("messages") or []):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role"))
        header = {k: v for k, v in message.items() if k not in ("content", "tool_calls")}
        segs.append(Segment(f"messages[{i}]", f"{role}.header", canon(header)))
        content = message.get("content")
        if isinstance(content, str):
            text = {"type": "text", "text": content}
            segs.append(Segment(f"messages[{i}].content", f"{role}.text", canon(text)))
        elif isinstance(content, list):
            for j, part in enumerate(content):
                segs.append(_openai_part(f"messages[{i}].content[{j}]", f"{role}.{_type(part)}", part))
        for j, call in enumerate(message.get("tool_calls") or []):
            segs.append(Segment(f"messages[{i}].tool_calls[{j}]", f"{role}.tool_call", canon(call)))
    return Prompt(
        "openai-chat",
        str(body.get("model")),
        segs,
        cache_key=body.get("prompt_cache_key"),
        retention=body.get("prompt_cache_retention"),
    )


def openai_responses_prompt(body: Mapping[str, Any]) -> Prompt:
    """Linearize a ``/v1/responses`` request: tools, instructions, text format, then input."""
    segs: list[Segment] = [_param("model", body.get("model"))]
    for i, tool in enumerate(body.get("tools") or []):
        segs.append(Segment(f"tools[{i}]", "tool", canon(tool)))
    if body.get("instructions") is not None:
        text = {"type": "text", "text": body["instructions"]}
        segs.append(Segment("instructions", "system.text", canon(text)))
    fmt = (body.get("text") or {}).get("format") if isinstance(body.get("text"), dict) else None
    if fmt is not None:
        segs.append(Segment("text.format", "param", canon(fmt)))
    items = body.get("input")
    if isinstance(items, str):
        segs.append(Segment("input", "user.text", canon({"type": "text", "text": items})))
    elif isinstance(items, list):
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            if item.get("type", "message") == "message":
                role = str(item.get("role"))
                content = item.get("content")
                if isinstance(content, str):
                    text = {"type": "text", "text": content}
                    segs.append(Segment(f"input[{i}].content", f"{role}.text", canon(text)))
                elif isinstance(content, list):
                    for j, part in enumerate(content):
                        path = f"input[{i}].content[{j}]"
                        segs.append(_openai_part(path, f"{role}.{_type(part)}", part))
            else:
                segs.append(Segment(f"input[{i}]", str(item.get("type")), canon(item)))
    return Prompt(
        "openai-responses",
        str(body.get("model")),
        segs,
        cache_key=body.get("prompt_cache_key"),
        retention=body.get("prompt_cache_retention"),
        hidden_prefix=bool(body.get("previous_response_id") or body.get("conversation")),
    )


def parse_prompt(api: str, body: Any) -> Prompt | None:
    if not isinstance(body, dict):
        return None
    if api == "anthropic":
        return anthropic_prompt(body)
    if api == "openai-chat":
        return openai_chat_prompt(body)
    if api == "openai-responses":
        return openai_responses_prompt(body)
    return None
