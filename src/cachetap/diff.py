"""Where two prompts stop sharing a prefix, and what kind of change it was."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .prompt import Prompt, Segment


@dataclass
class Change:
    kind: str  # see FIXES
    path: str  # where, in the newer request
    region: str  # "tools", "system", "messages", "parameters"
    detail: str  # one line: what changed
    old: str = ""  # the old text around the change
    new: str = ""  # the new text around the change
    offset: int | None = None  # character offset of the change within the block

    @property
    def fix(self) -> str:
        return FIXES.get(self.kind, FIXES["edited"])


FIXES = {
    "timestamp": "Keep dates and times out of the cached prefix: put them in the newest message, "
    "after the last cache breakpoint.",
    "uuid": "A per-request ID is rendered into the cached prefix. Send it as metadata, or after "
    "the last breakpoint.",
    "id": "A per-request ID is rendered into the cached prefix. Send it as metadata, or after "
    "the last breakpoint.",
    "number": "A number that changes every request (a counter, a token count, a price) sits in the "
    "cached prefix. Move it after the last breakpoint.",
    "whitespace": "Only whitespace differs: the template does not render the same text twice. Normalize it.",
    "key_order": "Same JSON, keys in a different order: serialization is not deterministic "
    "(Go maps, dicts built in varying order). Serialize with sorted or fixed key order.",
    "reordered": "Same items in a different order: a set or another unordered collection is serialized "
    "(Python set order changes between processes). Sort it.",
    "tools_reordered": "Same tools, different order. Sort the tool list (by name) before sending.",
    "tool_added": "The tool list changed, which invalidates the whole cache. Keep one tool set "
    "for a conversation; express modes as message content instead of swapping tools.",
    "tool_removed": "The tool list changed, which invalidates the whole cache. Keep one tool set "
    "for a conversation; express modes as message content instead of swapping tools.",
    "tool_changed": "A tool definition changed between requests. Make descriptions and schemas static.",
    "model": "Caches belong to one model: switching models re-processes the whole prompt. "
    "Keep a conversation on one model; hand cheaper subtasks to a separate conversation.",
    "speed": "Switching speed invalidates the system prompt and message caches. Pick one per conversation.",
    "tool_choice": "tool_choice changed, which invalidates the message cache (tools and system survive).",
    "images": "The first image in a conversation invalidates the message cache.",
    "thinking": "Changing thinking or effort invalidates the message cache "
    "(on some models the tools and system caches too). Pin them per conversation.",
    "format": "The structured-output schema changed. Keep it fixed for a conversation.",
    "message_options": "Per-message options changed on an earlier message.",
    "structure": "An earlier part of the prompt was replaced by a different kind of block.",
    "history_edited": "An earlier message was changed (truncated, summarized or rewritten), so everything "
    "after it is re-processed. Only append to the history; compact rarely.",
    "removed": "Part of the prompt was removed before the end; everything after it is re-processed.",
    "system": "The system prompt changed. Keep it static and send per-turn instructions as a message "
    "after the cached history.",
    "edited": "Content before the cache breakpoint changed. Keep everything before the breakpoint "
    "byte-identical between requests.",
}

_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:\s?(?:Z|UTC|[+-]\d{2}:?\d{2}))?)?"
    r"|\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s?[AaPp]\.?[Mm]\.?)?"
    r"|\d{1,2}/\d{1,2}/\d{2,4}"
    r"|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,?\s+\d{1,2}\s+[A-Z][a-z]{2}\s+\d{4}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?(?:\s+\d{4})?"
    r"|\b1[6-9]\d{8}(?:\d{3})?\b"
)
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_ID = re.compile(
    r"\b(?:req|msg|toolu|call|chatcmpl|resp|run|sess|session|trace|span|evt|job|task|srvtoolu)_[A-Za-z0-9_-]{6,}"
    r"|\b[0-9a-fA-F]{12,}\b|\b(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{20,}\b"
)
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")
CLASSES = (("timestamp", _TIMESTAMP), ("uuid", _UUID), ("id", _ID), ("number", _NUMBER))


def _common(a: str, b: str, step: int) -> int:
    """Characters ``a`` and ``b`` share from the start (step 1) or the end (step -1)."""
    n = min(len(a), len(b))
    lo, hi = 0, n
    while lo < hi:  # binary search on slice equality: C-speed compares, O(log n) of them
        mid = (lo + hi + 1) // 2
        if (a[:mid] == b[:mid]) if step > 0 else (a[len(a) - mid :] == b[len(b) - mid :]):
            lo = mid
        else:
            hi = mid - 1
    return lo


def first_difference(a: str, b: str) -> tuple[int, int, int]:
    """``(start, end_a, end_b)``: the differing middle of ``a`` and ``b``."""
    start = _common(a, b, 1)
    suffix = _common(a[start:], b[start:], -1)
    return start, len(a) - suffix, len(b) - suffix


def _covering(pattern: re.Pattern[str], text: str, start: int, end: int) -> str | None:
    """The match of ``pattern`` that contains the change ``[start, end)``, or touches it when
    nothing was there (an insertion next to a date is still a date change)."""
    lo, hi = max(0, start - 48), min(len(text), max(end, start + 1) + 48)
    for m in pattern.finditer(text, lo, hi):
        if m.end() <= m.start():
            continue
        if end > start and m.start() <= start and m.end() >= end:
            return m.group()
        if end <= start and m.start() <= start <= m.end():
            return m.group()
    return None


def classify_text(a: str, b: str) -> tuple[str, int]:
    """The kind of change between two texts, and where it starts."""
    start, end_a, end_b = first_difference(a, b)
    if re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b):
        return "whitespace", start
    for name, pattern in CLASSES:
        old = _covering(pattern, a, start, end_a)
        new = _covering(pattern, b, start, end_b)
        if old and new and old != new:
            return name, start
    return "edited", start


def snippet(text: str, start: int, end: int, width: int = 48) -> str:
    """``text[start:end]`` with some context, on one line."""
    lo, hi = max(0, start - width), min(len(text), max(end, start) + width)
    if hi - lo > 3 * width + 40:
        hi = lo + 3 * width + 40
    out = text[lo:hi].replace("\r", "").replace("\n", "⏎").replace("\t", "→")
    return ("…" if lo > 0 else "") + out + ("…" if hi < len(text) else "")


def _canonical(value: Any) -> Any:
    """``value`` with object keys sorted and lists of equal items sorted, for comparing content."""
    if isinstance(value, dict):
        return {k: _canonical(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        items = [_canonical(v) for v in value]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False))
    return value


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _tool_name(segment: Segment) -> str:
    data = _loads(segment.data)
    if isinstance(data, dict):
        fn = data.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return str(fn["name"])
        return str(data.get("name") or data.get("type") or "?")
    return "?"


def tool_names(prompt: Prompt) -> list[str]:
    return [_tool_name(s) for s in prompt.segments if s.kind == "tool"]


def _region(path: str) -> str:
    if path.startswith(("tools", "functions")):
        return "tools"
    if path.startswith(("system", "instructions")):
        return "system"
    if path.startswith(("messages", "input")):
        return "messages"
    return "parameters"


def _short(value: str, width: int = 60) -> str:
    return value if len(value) <= width else value[: width - 1] + "…"


def _names(names: list[str]) -> str:
    return ", ".join(f"`{n}`" for n in names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")


PARAMS = {
    "model": "model",
    "speed": "speed",
    "tool_choice": "tool_choice",
    "images": "images",
    "thinking": "thinking",
    "response_format": "format",
    "text.format": "format",
}


def compare(old: Prompt, new: Prompt, k: int) -> Change | None:
    """Describe the first difference between ``old`` and ``new``, at segment ``k``."""
    a = old.segments[k] if k < len(old) else None
    b = new.segments[k] if k < len(new) else None
    if a is None or b is None:
        return None
    if a.kind == "tool" or b.kind == "tool":
        return _tools(old, new, k)
    if a.kind == "param" or b.kind == "param":
        if a.kind == "param" and b.kind == "param" and a.path == b.path:
            kind = PARAMS.get(a.path, "message_options")
            return Change(
                kind, b.path, "parameters", f"`{b.path}` changed from {_short(a.data)} to {_short(b.data)}"
            )
        if a.kind == "param":  # the newer prompt has a block where the older had a parameter
            return Change("structure", b.path, _region(b.path), f"`{b.path}` was inserted")
        return Change("removed", a.path, _region(a.path), f"`{a.path}` is gone from the newer request")
    region = _region(b.path)
    if a.kind != b.kind or a.path != b.path:
        what = f"`{a.path}` ({a.kind}) became `{b.path}` ({b.kind})"
        return Change("structure", b.path, region, what)
    return _content(a, b, region, k, len(old))


def _tools(old: Prompt, new: Prompt, k: int) -> Change:
    before, after = tool_names(old), tool_names(new)
    path = new.segments[k].path if k < len(new) else "tools"
    if before != after:
        if sorted(before) == sorted(after):
            return Change(
                "tools_reordered", "tools", "tools", "the same tools were sent in a different order"
            )
        added = [n for n in after if n not in before]
        removed = [n for n in before if n not in after]
        if added and not removed:
            return Change("tool_added", "tools", "tools", f"tool {_names(added)} added")
        if removed and not added:
            return Change("tool_removed", "tools", "tools", f"tool {_names(removed)} removed")
        return Change(
            "tool_added", "tools", "tools", f"tools {_names(added)} added, {_names(removed)} removed"
        )
    a, b = old.segments[k], new.segments[k]
    change = _content(a, b, "tools", k, len(old))
    change.kind = change.kind if change.kind in ("key_order", "reordered", "whitespace") else "tool_changed"
    change.detail = f"the definition of `{_tool_name(b)}` changed" + (
        f" ({change.detail})" if change.kind != "tool_changed" else ""
    )
    change.path = path
    return change


def _content(a: Segment, b: Segment, region: str, k: int, old_len: int) -> Change:
    old_value, new_value = _loads(a.data), _loads(b.data)
    if old_value is not None and old_value == new_value:
        return Change(
            "key_order", b.path, region, "same JSON, keys in a different order", a.data[:120], b.data[:120]
        )
    if old_value is not None and _canonical(old_value) == _canonical(new_value):
        return Change(
            "reordered", b.path, region, "same items in a different order", a.data[:120], b.data[:120]
        )
    text_a, text_b = a.text, b.text
    if text_a == text_b:  # the text is the same; something else in the block changed
        text_a, text_b = a.data, b.data
    kind, start = classify_text(text_a, text_b)
    _, end_a, end_b = first_difference(text_a, text_b)
    old, new = snippet(text_a, start, end_a), snippet(text_b, start, end_b)
    if kind == "edited":
        kind = {"system": "system", "messages": "history_edited"}.get(region, "edited")
    noun = {
        "timestamp": "a timestamp",
        "uuid": "a UUID",
        "id": "an ID",
        "number": "a number",
        "whitespace": "whitespace",
    }.get(kind, "the content")
    where = f"`{b.path}`" + (f", character {start:,}" if start else "")
    return Change(kind, b.path, region, f"{noun} changed in {where}", old, new, start)
