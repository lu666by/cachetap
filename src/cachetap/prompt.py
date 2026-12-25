"""Prompts as the provider's cache sees them: an ordered list of segments.

Prompt caching is a prefix match over the rendered prompt.  Anthropic renders
tools, then the system prompt, then the messages, and a few request
parameters sit between those tiers: changing ``speed`` keeps the tools cache
but invalidates the system prompt and everything after it; changing
``tool_choice``, adding the first image or changing ``thinking`` keeps tools
and system but invalidates the messages.  OpenAI renders tools and output
schemas first, behind instructions of its own that settings such as the
reasoning effort can change.

A :class:`Prompt` makes that order explicit.  Each segment is one tool
definition, one system block, one content block of one message, or one
parameter, serialised as compact JSON without cache markers: a marker moves
from turn to turn and is not part of the content.  What the API leaves out of
the prompt is left out here too, such as the history before a compaction.  A
chain of hashes over the segments finds the longest common prefix of two
prompts in O(log n) dictionary lookups, the way vLLM and SGLang find cached
KV blocks.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
import struct
from array import array
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, partial
from itertools import accumulate, takewhile
from typing import Any, TypeVar
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

from .pricing import gpt_version, normalize, strips_thinking

T = TypeVar("T")

BYTES_PER_TOKEN = 3.6  # fallback when the response reports no usage
MARKERS = ("cache_control", "prompt_cache_breakpoint")
ATTRIBUTION = "x-anthropic-billing-header:"  # how the first system block of Claude Code's requests starts
# And how the next one does, in Claude Code itself and in programs built on its Agent SDK.
CLAUDE_CODE = ("You are Claude Code", "You are a Claude agent, built on Anthropic's Claude Agent SDK")


class Segment:
    """One piece of a prompt. Prompts from one ``Pool`` share the pieces they have in common."""

    __slots__ = (
        "__weakref__",
        "data",
        "digest",
        "image",
        "image_tokens",
        "kind",
        "path",
        "position",
        "run",
        "size",
    )

    def __init__(
        self, path: str, kind: str, data: str, position: bool = True, image_tokens: float | None = None
    ) -> None:
        raw = data.encode("utf-8", "surrogatepass")
        self.path = path  # where it is in the request, e.g. "messages[3].content[0]"
        self.kind = kind  # "tool", "system.text", "user.text", "assistant.tool_use", "param", ...
        self.data = data  # compact JSON, cache markers removed
        self.position = position  # a block of content: these are what Anthropic's lookback counts
        self.image_tokens = image_tokens  # estimated tokens, for image blocks
        self.size = len(raw)
        # Of the content, wherever it is: a message that moves up when older ones go is the same message.
        # Parameters have to be told apart by name.
        name = re.sub(r"\d+", "", path) if kind == "param" else kind
        name = f"{name}\0"
        self.digest = hashlib.blake2b(name.encode("utf-8", "surrogatepass") + raw, digest_size=16).digest()
        # It is or contains an image, on the Claude API. (What a tool is called with is not content.)
        self.image = '"type":"image"' in data and not kind.endswith(".tool_use")
        # Neighbours of the same run share one lookback position.
        self.run = kind.rpartition(".")[2] if kind.endswith((".tool_use", ".tool_result")) else ""

    def __repr__(self) -> str:
        return f"Segment({self.path!r}, {self.kind!r}, {self.data[:60]!r})"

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

    @property
    def answer(self) -> bool:
        """Whether the model wrote it."""
        if self.kind.endswith(".header"):
            return False
        return self.kind.startswith(("assistant.", "reasoning")) or self.kind.endswith("_call")


class Pool:
    """Segments by content. Each turn of a conversation repeats its history; this keeps one copy."""

    def __init__(self) -> None:
        self._known: WeakValueDictionary[tuple[str, str, str], Segment] = WeakValueDictionary()
        self.created = 0  # bytes of the segments that were new

    def segment(
        self,
        path: str,
        kind: str,
        data: str,
        position: bool = True,
        image_tokens: Callable[[], float | None] | None = None,
    ) -> Segment:
        key = (path, kind, data)
        known = self._known.get(key)
        if known is None:
            known = Segment(path, kind, data, position, image_tokens() if image_tokens else None)
            self._known[key] = known
            self.created += known.size
        return known

    def once(self, key: tuple[Any, ...], value: Any, make: Callable[[], T]) -> T:
        """``make()``, which works something out from a part of a request. ``repair.Shared`` keeps it."""
        return make()


@dataclass
class Prompt:
    api: str  # "anthropic", "openai-chat", "openai-responses"
    model: str
    segments: list[Segment]
    breakpoints: dict[int, str] = field(default_factory=dict)  # where it writes: segment -> lifetime
    # Where a read may end, for OpenAI's GPT-5.6 and later; None when the rules allow it anywhere.
    boundaries: set[int] | None = None
    cache_key: str | None = None  # OpenAI prompt_cache_key
    retention: str | None = None  # OpenAI prompt_cache_retention
    ends: list[tuple[str, int]] = field(default_factory=list)  # OpenAI: each message's role, last segment
    hidden_prefix: str = ""  # the parameter that continues a prompt kept on the server
    thinking_from: int = 0  # the API drops the thinking in messages before this one
    absent: set[int] = field(default_factory=set)  # segments that it says it left out of the prompt
    claude_code: bool = False  # the client is Claude Code
    chain: list[bytes] = field(default_factory=list)  # a hash for each prefix
    positions: array[int] = field(default_factory=lambda: array("i"))
    tokens: array[float] = field(default_factory=lambda: array("d"))  # estimate through each segment

    def __post_init__(self) -> None:
        self.chain = chain_hashes(self.segments)
        self.positions = array("i", block_positions(self.segments))
        self.estimate(None)

    def __len__(self) -> int:
        return len(self.segments)

    @cached_property
    def index(self) -> dict[str, int]:
        """The segments by their path."""
        return {s.path: i for i, s in enumerate(self.segments)}

    @property
    def system(self) -> str:
        """The instructions it begins with."""
        start = takewhile(lambda s: not s.kind.startswith(("user.", "assistant.")), self.segments)
        parts = [s for s in start if s.kind.startswith(("system.", "developer."))]
        return "\n".join(s.text for s in parts or self.segments[-1:] if s.kind.startswith(("sys", "dev")))

    def _weights(self, per_byte: float = 1 / BYTES_PER_TOKEN) -> list[float]:
        weights = [s.image_tokens if s.image_tokens is not None else s.size * per_byte for s in self.segments]
        for i in self.absent:
            weights[i] = 0.0
        return weights

    def estimate(self, total_tokens: int | None) -> None:
        """Spread the billed prompt size over the segments, images by their own estimate."""
        images = sum(s.image_tokens or 0 for s in self.segments)
        text = sum(s.size for s in self.segments if s.image_tokens is None)
        if total_tokens and total_tokens > images and text:
            weights = self._weights((total_tokens - images) / text)
        else:
            weights = self._weights()
        self.tokens = array("d", accumulate(weights))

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
        self.tokens = array("d", accumulate(scaled))

    def tokens_of(self, index: int) -> float:
        """Estimated tokens in one segment."""
        return self.tokens_through(index) - self.tokens_before(index)

    def tokens_before(self, index: int) -> float:
        """Estimated tokens in segments ``[0, index)``."""
        return self.tokens[index - 1] if index > 0 else 0.0

    def tokens_through(self, index: int) -> float:
        """Estimated tokens in segments ``[0, index]``."""
        return self.tokens[index] if index >= 0 else 0.0


_encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode


def canon(value: Any) -> str:
    """Compact JSON without cache markers."""
    text = _encode(value)
    if '"cache_control":' in text or '"prompt_cache_breakpoint":' in text:
        text = _encode(unmarked(value))
    return text


def unmarked(block: Any) -> Any:
    """``block`` without cache markers, in it or in nested content blocks."""
    if isinstance(block, list):
        return [unmarked(b) for b in block]
    if not isinstance(block, dict):
        return block
    # tool inputs and schemas are the user's data: leave them alone
    return {
        key: value if key in ("input", "input_schema", "parameters") else unmarked(value)
        for key, value in block.items()
        if key not in MARKERS
    }


def chain_hashes(segments: Iterable[Segment]) -> list[bytes]:
    chain, previous = [], b""
    for s in segments:
        previous = hashlib.blake2b(previous + s.digest, digest_size=16).digest()
        chain.append(previous)
    return chain


def block_positions(segments: Iterable[Segment]) -> list[int]:
    """Anthropic's lookback positions: one per block, a run of tool_use (or tool_result) is one."""
    out, pos, previous = [], -1, ""
    for s in segments:
        if s.position:
            if not (s.run and s.run == previous):
                pos += 1
            previous = s.run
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


def message_index(path: str) -> int | None:
    """Which message a segment belongs to: 3 for ``messages[3].content[0]``, None outside messages."""
    match = re.match(r"(?:messages|input)\[(\d+)\]", path)
    return int(match.group(1)) if match else None


class _Builder:
    """Collects a prompt's segments, and which of them carry a cache marker."""

    marker = "cache_control"

    def __init__(self, pool: Pool | None) -> None:
        self.pool = pool or Pool()
        self.segments: list[Segment] = []
        self.marks: dict[int, Any] = {}

    def param(self, path: str, value: Any) -> None:
        self.segments.append(self.pool.segment(path, "param", canon(value), position=False))

    def text(self, path: str, kind: str, text: Any, position: bool = True) -> None:
        """A plain string, which is the same to the model as a text block of its own."""

        def make() -> Segment:
            return self.pool.segment(path, kind, canon({"type": "text", "text": text}), position)

        self.segments.append(self.pool.once((path, kind), text, make))

    def block(
        self, path: str, kind: str, value: Any, image_tokens: Callable[[], float | None] | None = None
    ) -> None:
        def make() -> Segment:
            return self.pool.segment(path, kind, canon(value), True, image_tokens)

        if isinstance(value, dict) and value.get(self.marker) is not None:
            self.marks[len(self.segments)] = value[self.marker]
        self.segments.append(self.pool.once((path, kind), value, make))

    def add(self, part: _Builder) -> None:
        self.marks.update((len(self.segments) + k, marker) for k, marker in part.marks.items())
        self.segments += part.segments


def _type(block: Any) -> str:
    return str(block.get("type", "text")) if isinstance(block, dict) else "text"


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _tools(value: Any) -> list[tuple[str, Any]]:
    """The tools that are part of the prefix. Deferred ones are not: they are added to the history, once
    the model has searched for them."""
    return [
        (f"tools[{i}]", _rendered(t)) for i, t in enumerate(_list(value)) if not _dict(t).get("defer_loading")
    ]


def _rendered(tool: Any) -> Any:
    """A tool without what OpenAI only passes on to its MCP server."""
    if _type(tool) != "mcp":
        return tool
    return {k: v for k, v in tool.items() if k not in ("authorization", "headers")}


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


def _anthropic_image(block: Any) -> Callable[[], float | None] | None:
    if _type(block) != "image":
        return None
    source = _dict(block.get("source"))
    data = source.get("data") if source.get("type") == "base64" else None
    return lambda: anthropic_image_tokens(image_size(_decode(data)) if isinstance(data, str) else None)


def _thinking(body: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The thinking settings as they are rendered: how thinking is displayed is not part of the prompt,
    and a setting that is spelled out at its default is the same as one left out."""
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        thinking = {k: v for k, v in thinking.items() if k != "display"}
        fifth = re.match(r"claude-[a-z]+-5(?!\d)", name)
        if name.startswith("claude") and thinking == {"type": "adaptive" if fifth else "disabled"}:
            thinking = None
    effort = _dict(body.get("output_config")).get("effort")
    medium = re.match(r"claude-(?:opus-5-[56]|sonnet-5-6|haiku-5-5)(?!\d)", name)
    if effort == ("medium" if medium else "high"):
        effort = None
    return {"thinking": thinking, "effort": effort}


def _thinking_from(body: Mapping[str, Any], name: str, messages: list[Any]) -> int:
    """The message from which on the prompt keeps thinking blocks.

    Most models keep them all. Older ones, and any request that uses ``clear_thinking``, keep those
    of the last turns only; a turn starts with a user message that is not just tool results.
    """
    keep: Any = 1 if strips_thinking(name) else 0
    for edit in _list(_dict(body.get("context_management")).get("edits")):
        if _dict(edit).get("type") == "clear_thinking_20251015":
            value = edit.get("keep", 1)
            keep = value.get("value") if isinstance(value, dict) else value
    if not isinstance(keep, int) or keep < 1:  # "all"
        return 0
    turns = [
        i
        for i, message in enumerate(messages)
        if _dict(message).get("role") == "user"
        and (
            not isinstance(message.get("content"), list)
            or any(_type(block) != "tool_result" for block in message["content"])
        )
    ]
    return turns[-keep] if len(turns) >= keep else 0


def _ttl(marker: Any, default: str, longer: str) -> str:
    return longer if _dict(marker).get("ttl") == longer else default


def _compaction(messages: list[Any], pool: Pool) -> tuple[int, int]:
    """Where the last compaction block is: the API reads the history from there."""

    def last(message: Any) -> int | None:
        content = _list(_dict(message).get("content"))
        for j in range(len(content) - 1, -1, -1):
            # One without a summary (it failed) does not count.
            if _type(content[j]) == "compaction" and content[j].get("content") is not None:
                return j
        return None

    for i in range(len(messages) - 1, -1, -1):
        j = pool.once(("compaction",), messages[i], partial(last, messages[i]))
        if j is not None:
            return i, j
    return 0, 0


def _for_one_turn(message: Mapping[str, Any]) -> bool:
    """A system message that the API leaves out of the prompt once another user message has followed.
    It cannot carry a cache marker, and automatic caching passes over it."""
    return message.get("clear_at") == "next_user_message"


def _anthropic_message(
    pool: Pool, i: int, message: Mapping[str, Any], start: int, thinking: bool
) -> _Builder:
    """One message, from content block ``start`` on."""
    build = _Builder(pool)
    role = str(message.get("role"))
    extra = {k: v for k, v in message.items() if k not in ("role", "content", "clear_at")}
    if extra:
        build.param(f"messages[{i}]", extra)
    content = message.get("content")
    if _for_one_turn(message):
        blocks = [content] if isinstance(content, str) else [_dict(b).get("text") for b in _list(content)]
        for j, text in enumerate(blocks):
            build.text(f"messages[{i}].content[{j}]", f"{role}.reminder", text, position=False)
        return build
    if isinstance(content, str):
        build.text(f"messages[{i}].content", f"{role}.text", content)
    for j, block in enumerate(_list(content)):
        kind = _type(block)
        if j >= start and (thinking or kind not in ("thinking", "redacted_thinking")):
            build.block(f"messages[{i}].content[{j}]", f"{role}.{kind}", block, _anthropic_image(block))
    return build


def claude_code(body: Any) -> bool:
    """Whether the request is from Claude Code: its user can change settings, not requests."""
    first = _list(_dict(body).get("system"))[:3]
    return any(str(_dict(block).get("text")).startswith((ATTRIBUTION, *CLAUDE_CODE)) for block in first)


def anthropic_prompt(
    body: Mapping[str, Any], model: str = "", upstream: str = "", pool: Pool | None = None
) -> Prompt:
    """Linearize a ``/v1/messages`` request in render order."""
    name = normalize(model or str(body.get("model")))
    build = _Builder(pool)
    build.param("model", body.get("model"))
    for path, tool in _tools(body.get("tools")):
        build.block(path, "tool", tool)
    build.param("speed", body.get("speed"))
    schema = _dict(body.get("output_config")).get("format") or body.get("output_format")
    if schema is not None:
        build.param("output_config.format", schema)
    system = body.get("system")
    if isinstance(system, str):
        build.text("system", "system.text", system)
    for j, block in enumerate(_list(system)):
        if j == 0 and str(_dict(block).get("text")).startswith(ATTRIBUTION):
            host = urlsplit(upstream).hostname or ""
            if host == "anthropic.com" or host.endswith(".anthropic.com"):
                continue  # Anthropic takes it out before the cache; other upstreams pass it on
        build.block(f"system[{j}]", f"system.{_type(block)}", block)

    messages = _list(body.get("messages"))
    thinking_from = _thinking_from(body, name, messages)
    first, first_block = _compaction(messages, build.pool)
    history = _Builder(build.pool)
    newest = max((i for i, m in enumerate(messages) if _dict(m).get("role") == "user"), default=-1)
    for i, message in enumerate(messages):
        if i >= first and isinstance(message, dict) and (i > newest or not _for_one_turn(message)):
            how = i, first_block if i == first else 0, i >= thinking_from
            make = partial(_anthropic_message, build.pool, i, message, *how[1:])
            history.add(build.pool.once(how, message, make))
    build.param("tool_choice", body.get("tool_choice"))
    build.param("images", any(s.image for s in history.segments))
    build.param("thinking", _thinking(body, name))
    build.add(history)
    continues = _dict(body.get("thread")).get("type") == "continue"
    return Prompt(
        "anthropic",
        str(body.get("model")),
        build.segments,
        anthropic_breakpoints(build.segments, build.marks, body.get("cache_control")),
        hidden_prefix="thread" if continues else "",
        thinking_from=thinking_from,
        claude_code=claude_code(body),
    )


def anthropic_breakpoints(
    segments: Sequence[Segment], marks: Mapping[int, Any], automatic: Any
) -> dict[int, str]:
    """Where a request writes to the cache: at the segments that carry a marker and, with automatic
    caching, at the last one that can."""
    out = {k: _ttl(marker, "5m", "1h") for k, marker in marks.items()}
    if isinstance(automatic, dict) and len(out) < 4:
        for k in range(len(segments) - 1, -1, -1):
            s = segments[k]
            if s.position and not s.kind.endswith("thinking") and s.data != '{"type":"text","text":""}':
                out.setdefault(k, _ttl(automatic, "5m", "1h"))
                break
    return out


# -- OpenAI Chat Completions and Responses --------------------------------------


def _openai_image(part: Any) -> Callable[[], float | None] | None:
    if _type(part) == "image_url":
        spec = part.get("image_url") or {}
        url = str(spec.get("url", "")) if isinstance(spec, dict) else str(spec)
        detail = spec.get("detail") if isinstance(spec, dict) else None
    elif _type(part) == "input_image":
        url, detail = str(part.get("image_url") or ""), part.get("detail")
    else:
        return None
    return lambda: openai_image_tokens(image_size(_decode(url)) if url.startswith("data:") else None, detail)


_OPENAI_DEFAULTS = [("parallel_tool_calls", True), ("service_tier", "auto"), ("service_tier", "default")]


class _Parts(_Builder):
    marker = "prompt_cache_breakpoint"

    def part(self, path: str, role: str, part: Any) -> None:
        self.block(path, f"{role}.{_type(part)}", part, _openai_image(part))


class _OpenAI(_Parts):
    """What the two OpenAI request formats have in common."""

    def __init__(self, body: Mapping[str, Any], model: str, pool: Pool | None) -> None:
        super().__init__(pool)
        self.body = body
        self.version = gpt_version(model or str(body.get("model")))
        self.messages: list[tuple[str, int]] = []  # each message's role and last segment
        self.param("model", body.get("model"))
        if self.version >= (5, 6) and body.get("prompt_cache_key") is not None:
            self.param("prompt_cache_key", body["prompt_cache_key"])  # each key has a cache of its own

    def settings(self, effort: str, verbosity: str) -> None:
        """Settings that can change the instructions OpenAI puts before the prompt."""
        for path in (effort, verbosity, "parallel_tool_calls", "service_tier"):
            value: Any = self.body
            for name in path.split("."):
                value = _dict(value).get(name)
            if value is not None and (path, value) not in _OPENAI_DEFAULTS:
                self.param(path, value)

    def end(self, role: str) -> None:
        """A message (or another input item) ends here."""
        role = {"system": "developer", "function": "tool"}.get(role, role)
        self.messages.append((role, len(self.segments) - 1))

    def prompt(self, api: str, hidden_prefix: str = "") -> Prompt:
        out = Prompt(
            api,
            str(self.body.get("model")),
            self.segments,
            cache_key=self.body.get("prompt_cache_key"),
            retention=self.body.get("prompt_cache_retention"),
            ends=self.messages,
            hidden_prefix=hidden_prefix,
        )
        if self.version >= (5, 6):
            options = self.body.get("prompt_cache_options")
            out.breakpoints, out.boundaries = openai_breakpoints(out.ends, self.marks, options)
        return out


def openai_breakpoints(
    messages: Sequence[tuple[str, int]], marks: Mapping[int, Any], options: Any
) -> tuple[dict[int, str], set[int]]:
    """Where GPT-5.6 and later write to the cache, and where they look for a prefix to read.

    They write at up to four breakpoints. One is implicit, unless the request turns that off: at the
    end of the latest user message, group of tool results or opening developer message. They read at
    the breakpoints, and in implicit mode at the ends of earlier such messages.
    """
    ends: list[int] = []
    opening: set[int] = set()  # where the developer messages at the start end
    for n, (role, end) in enumerate(messages):
        following = messages[n + 1][0] if n + 1 < len(messages) else ""
        if role == "developer" and not ends and following != role and not opening:
            if all(earlier == role for earlier, _ in messages[:n]):
                opening = {end}
                ends.append(end)
        elif role == "user" or (role == "tool" and following != role):
            ends.append(end)
    options, order = _dict(options), sorted(marks)
    reads = {*order[:2], *order[-50:]}
    if options.get("mode") == "explicit" or not ends:
        writes = order[-4:]
    else:
        writes = sorted({ends[-1], *order[-3:]})
        reads |= opening | set(ends[-21:])
    out, ttl = {}, "30m"
    for k in reversed(writes):  # each lifetime covers everything before it
        own = _dict(marks.get(k)).get("ttl") or options.get("ttl")
        ttl = "12h" if own == "12h" else ttl
        out[k] = ttl
    return out, reads


def openai_chat_prompt(body: Mapping[str, Any], model: str = "", pool: Pool | None = None) -> Prompt:
    """Linearize a ``/v1/chat/completions`` request: tools, response format, then messages."""
    build = _OpenAI(body, model, pool)
    build.settings("reasoning_effort", "verbosity")
    for path, tool in _tools(body.get("tools") or body.get("functions")):
        build.block(path, "tool", tool)
    if body.get("response_format") is not None:
        build.param("response_format", body["response_format"])
    for i, message in enumerate(_list(body.get("messages"))):
        if isinstance(message, dict):
            make = partial(_chat_message, build.pool, i, message)
            build.add(build.pool.once(("chat", i), message, make))
            build.end(str(message.get("role")))
    return build.prompt("openai-chat")


def _chat_message(pool: Pool, i: int, message: Mapping[str, Any]) -> _Builder:
    build = _Parts(pool)
    role = str(message.get("role"))
    header = {k: v for k, v in message.items() if k not in ("content", "tool_calls")}
    build.block(f"messages[{i}]", f"{role}.header", header)
    content = message.get("content")
    if isinstance(content, str):
        build.text(f"messages[{i}].content", f"{role}.text", content)
    for j, part in enumerate(_list(content)):
        build.part(f"messages[{i}].content[{j}]", role, part)
    for j, call in enumerate(_list(message.get("tool_calls"))):
        build.block(f"messages[{i}].tool_calls[{j}]", f"{role}.tool_call", call)
    return build


def openai_responses_prompt(body: Mapping[str, Any], model: str = "", pool: Pool | None = None) -> Prompt:
    """Linearize a ``/v1/responses`` request: tools, text format, instructions, then input."""
    build = _OpenAI(body, model, pool)
    build.settings("reasoning.effort", "text.verbosity")
    for path, tool in _tools(body.get("tools")):
        build.block(path, "tool", tool)
    schema = _dict(body.get("text")).get("format")
    if schema is not None:
        build.param("text.format", schema)
    instructions = body.get("instructions")
    last = build.version >= (6, 2)  # these models read them after the input, and never cache them
    if instructions is not None and not last:
        build.text("instructions", "system.text", instructions)
        build.end("developer")
    items = body.get("input")
    if isinstance(items, str):
        build.text("input", "user.text", items)
        build.end("user")
    thinking_from = _reasoning_from(body, build.version, _list(items))
    for i, item in enumerate(_list(items)):
        if isinstance(item, dict) and (i >= thinking_from or item.get("type") != "reasoning"):
            build.add(build.pool.once(("input", i), item, partial(_input_item, build.pool, i, item)))
            kind = str(item.get("type", "message"))
            build.end(
                str(item.get("role")) if kind == "message" else "tool" if kind.endswith("_output") else kind
            )
    if instructions is not None and last:
        build.text("instructions", "system.text", instructions)
    hidden = [name for name in ("previous_response_id", "conversation") if body.get(name)]
    out = build.prompt("openai-responses", *hidden[:1])
    out.thinking_from = thinking_from
    return out


def _reasoning_from(body: Mapping[str, Any], version: tuple[int, int], items: list[Any]) -> int:
    """The item from which on the prompt keeps reasoning. Before GPT-5.6, that is where the turn began."""
    context = _dict(body.get("reasoning")).get("context")
    if context == "all_turns" or (context != "current_turn" and not (0, 0) < version < (5, 6)):
        return 0
    return max((i for i, item in enumerate(items) if _dict(item).get("role") == "user"), default=0)


def _input_item(pool: Pool, i: int, item: Mapping[str, Any]) -> _Builder:
    build = _Parts(pool)
    kind = str(item.get("type", "message"))
    if kind != "message":
        if kind == "additional_tools":
            item = {**item, "tools": [_rendered(tool) for tool in _list(item.get("tools"))]}
        output = item.get("output")
        parts = output if kind.endswith("_output") and isinstance(output, list) else []
        build.block(f"input[{i}]", kind, {**item, "output": None} if parts else item)
        for j, part in enumerate(parts):  # each can carry a breakpoint
            build.part(f"input[{i}].output[{j}]", kind, part)
        return build
    role = str(item.get("role"))
    content = item.get("content")
    if isinstance(content, str):
        build.text(f"input[{i}].content", f"{role}.text", content)
    for j, part in enumerate(_list(content)):
        build.part(f"input[{i}].content[{j}]", role, part)
    return build


def parse_prompt(
    api: str, body: Any, model: str = "", upstream: str = "", pool: Pool | None = None
) -> Prompt | None:
    """The prompt of a request. ``model`` is the model behind the name in the request, when that is an
    alias; prompts of one ``pool`` share their common segments."""
    if not isinstance(body, dict):
        return None
    if api == "anthropic":
        return anthropic_prompt(body, model, upstream, pool)
    if api == "openai-chat":
        return openai_chat_prompt(body, model, pool)
    if api == "openai-responses":
        return openai_responses_prompt(body, model, pool)
    return None
