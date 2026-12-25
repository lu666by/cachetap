"""Where two prompts stop sharing a prefix, and what kind of change it was."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .prompt import ATTRIBUTION, Prompt, Segment, message_index


@dataclass
class Change:
    kind: str  # see FIXES
    path: str  # where, in the newer request
    region: str  # "tools", "system", "messages", "parameters"
    detail: str  # one line: what changed
    old: str = ""  # the old text around the change
    new: str = ""  # the new text around the change
    offset: int | None = None  # character offset of the change within the block
    before: float = 0.0  # the share of the block that comes before the change
    after: float = 0.0  # and after it, where the two agree again

    @property
    def fix(self) -> str:
        return FIXES.get(self.kind, FIXES["edited"])


TOOL_LIST = (
    "The tool list changed, which invalidates the whole cache. Keep one tool set for a conversation, and "
    "say in a message which of them to use. Newer models take a new tool at the end of the conversation: "
    "Claude as a `tool_addition` in a system message, GPT as an `additional_tools` item."
)
FIXES = {
    "timestamp": "Keep dates and times out of the cached prefix: put them in the newest message, "
    "after the last cache breakpoint, and leave them there in later requests.",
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
    "tool_added": TOOL_LIST,
    "tool_removed": TOOL_LIST,
    "tool_changed": "A tool definition changed between requests. Make descriptions and schemas static.",
    "model": "Caches belong to one model: switching models re-processes the whole prompt. "
    "Keep a conversation on one model; hand cheaper subtasks to a separate conversation.",
    "speed": "Switching speed invalidates the system prompt and message caches. Pick one per conversation.",
    "tool_choice": "tool_choice changed, which invalidates the message cache (tools and system survive).",
    "images": "The first image in a conversation invalidates the message cache.",
    "thinking": "Changing thinking or effort invalidates the message cache "
    "(on some models the tools and system caches too). Pin them per conversation. From Claude Opus 5 on, "
    "a system message can set another effort for the rest of it (`output_config`, beta).",
    "format": "The structured-output schema changed. Keep it fixed for a conversation. GPT-6 and later take "
    "a new one at the end of it, as a `configuration_update` item (Responses API).",
    "settings": "OpenAI renders this setting ahead of the prompt, or may: keep it fixed for requests that "
    "share a prefix. GPT-6 and later take a new effort at the end of the conversation, as a "
    "`configuration_update` item (Responses API).",
    "cache_key": "From GPT-5.6 on, each prompt_cache_key has a cache of its own. Use one key for the "
    "requests that share a prefix, or none.",
    "message_options": "Per-message options changed on an earlier message.",
    "structure": "An earlier part of the prompt was replaced by a different kind of block.",
    "history_edited": "An earlier message was changed (truncated, summarized or rewritten), so everything "
    "after it is re-processed. Only append to the history; compact rarely.",
    "removed": "Part of the prompt was removed before the end; everything after it is re-processed.",
    "thinking_gap": "Send every thinking block back, or leave out the oldest, the newest or all of them, "
    "but none from in between.",
    "truncated": "Every message that is dropped from the start moves all the others, so the whole history "
    "is re-processed. Drop many at a time and rarely, or summarize them once.",
    "thinking_dropped": "Nothing to fix in the messages: this model keeps the thinking of the current turn "
    'only, newer ones keep all of it. If the request sets clear_thinking, "keep": "all" spares the cache; '
    'if it sets `reasoning.context` to "current_turn", "all_turns" does.',
    "compaction": "Expected: the summary replaces the history it was made from. A cache breakpoint at the "
    "end of the system prompt keeps that part cached.",
    "attribution": "Claude Code puts a line for billing first in the system prompt, and only Anthropic's own "
    "API takes it out again. Set CLAUDE_CODE_ATTRIBUTION_HEADER=0, or update Claude Code: since 2.1.181 "
    "the line stays the same for a whole conversation.",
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
NOUNS = {
    "timestamp": "a timestamp",
    "uuid": "a UUID",
    "id": "an ID",
    "number": "a number",
    "whitespace": "whitespace",
}
_PIECES = re.compile(r'[\n.!?,;"。！？，；]|\\n')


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


def _token(pattern: re.Pattern[str], text: str, at: int) -> re.Match[str] | None:
    """The match of ``pattern`` that the character ``at`` belongs to, or comes right after."""
    for m in pattern.finditer(text, max(0, at - 256), at + 256):
        if m.start() <= at <= m.end():
            return m
    return None


def classify_text(a: str, b: str) -> tuple[str, int, int, int]:
    """What kind of change made ``b`` out of ``a``, by the first place they differ.

    Returns ``(kind, start, end_a, end_b)``: ``a[start:end_a]`` became ``b[start:end_b]``. There can be
    more changes after it: a clock and a counter in one block, say.
    """
    start, end_a, end_b = first_difference(a, b)
    if re.sub(r"\s+", "", a[start:end_a]) == re.sub(r"\s+", "", b[start:end_b]):
        return "whitespace", start, end_a, end_b
    for name, pattern in CLASSES:
        old, new = _token(pattern, a, start), _token(pattern, b, start)
        if old is None or new is None or old.group() == new.group():
            continue
        if a[old.end() : old.end() + 4] == b[new.end() : new.end() + 4]:  # the text goes on as before
            return name, start, old.end(), new.end()
    return "edited", start, end_a, end_b


def alike(a: str, b: str, share: float = 0.5) -> bool:
    """Whether ``b`` is an edited ``a``, not another text: this share of it was there before."""
    start, _, end_b = first_difference(a, b)
    if start + len(b) - end_b >= share * len(b):
        return True
    pieces = [p for p in map(str.strip, _PIECES.split(b)) if len(p) >= 8]
    known = set(map(str.strip, _PIECES.split(a)))
    return sum(len(p) for p in pieces if p in known) > share * sum(len(p) for p in pieces)


def goes_on(old: Prompt, new: Prompt) -> bool:
    """Whether ``new`` belongs to the conversation of ``old``: it has an answer that is in ``old`` or, where
    ``old`` has none yet, an answer to all that ``old`` asks."""
    theirs = {s.digest for s in old.segments if s.answer}
    mine = {s.digest for s in new.segments}
    if theirs:
        return not theirs.isdisjoint(mine)
    asked = {s.digest for s in old.segments if s.kind.startswith("user.") and not s.kind.endswith(".header")}
    return bool(asked) and asked <= mine and any(s.answer for s in new.segments)


def related(old: Prompt, new: Prompt, change: Change) -> bool:
    """Whether ``new`` goes on with the conversation of ``old``, or puts another question to the same agent.

    A program that runs several agents gives each its own instructions. What two of them have in
    common, some tools say, is no sign that one is the other with a change.
    """
    if goes_on(old, new):
        return True
    if new.claude_code:  # it starts many conversations, and the user cannot change how
        return change.kind == "attribution"
    return not old.system or not new.system or alike(old.system, new.system, 0.25)


def carried_over(old: Prompt, new: Prompt, k: int, old_end: int, new_end: int) -> list[int]:
    """The segments of ``new`` after the change at ``k`` that ``old`` had as well, or in another version.

    Only up to ``new_end``, and ``old_end`` in ``old``. Nothing but the change kept them from being read.
    """
    theirs = old.segments[k : old_end + 1]
    known = {s.digest for s in theirs}
    places = {(s.path, s.kind): s for s in theirs}
    out, compared = [], 0
    for i in range(k, new_end + 1):
        s = new.segments[i]
        if s.digest in known:
            out.append(i)
        elif s.kind != "param" and (s.path, s.kind) in places and compared < 8:
            compared += 1
            if alike(places[s.path, s.kind].text, s.text):
                out.append(i)
    return out


def snippet(text: str, start: int, end: int, width: int = 48) -> str:
    """``text[start:end]`` with some context, on one line."""
    lo, hi = max(0, start - width), min(len(text), max(end, start) + width)
    if hi - lo > 3 * width + 40:
        hi = lo + 3 * width + 40
    out = text[lo:hi].replace("\r", "").replace("\n", "⏎").replace("\t", "→")
    return ("…" if lo > 0 else "") + out + ("…" if hi < len(text) else "")


def canonical(value: Any) -> Any:
    """``value`` with object keys sorted and lists of equal items sorted, for comparing content."""
    if isinstance(value, dict):
        return {k: canonical(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        items = [canonical(v) for v in value]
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


def _region(segment: Segment) -> str:
    path = segment.path
    if path.startswith(("tools", "functions")):
        return "tools"
    if path.startswith(("system", "instructions")):
        return "system"
    if message_index(path) == 0 and segment.kind.startswith(("system", "developer")):
        return "system"  # OpenAI's place for it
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
    "output_config.format": "format",
    "response_format": "format",
    "text.format": "format",
    "prompt_cache_key": "cache_key",
    "reasoning_effort": "settings",
    "reasoning.effort": "settings",
    "verbosity": "settings",
    "text.verbosity": "settings",
    "parallel_tool_calls": "settings",
    "service_tier": "settings",
}


def compare(old: Prompt, new: Prompt, k: int) -> Change | None:
    """Describe the first difference between ``old`` and ``new``, at segment ``k``."""
    if k >= len(old) or k >= len(new):
        return None
    a, b = old.segments[k], new.segments[k]
    if a.kind == b.kind == "param" and a.path == b.path:
        return _parameter(a.path, a.data, b.data)
    if a.kind == "param" and all(s.path != a.path for s in new.segments):
        return _parameter(a.path, a.data, "unset")
    if b.kind == "param" and all(s.path != b.path for s in old.segments):
        return _parameter(b.path, "unset", b.data)
    if a.kind == "tool" or b.kind == "tool":
        return _tools(old, new, k)
    if a.kind.endswith(("thinking", "reasoning")) and (message_index(a.path) or 0) < new.thinking_from:
        what = "reasoning" if a.kind == "reasoning" else "thinking"
        detail = f"the {what} in `{a.path}` is no longer part of the prompt: a new turn has begun"
        return Change("thinking_dropped", a.path, "messages", detail)
    if b.kind.endswith(".compaction"):
        return Change("compaction", b.path, "messages", f"`{b.path}` sums up the messages before it")
    if a.text.startswith(ATTRIBUTION) and b.text.startswith(ATTRIBUTION):
        detail = f"the attribution line of Claude Code changed in `{b.path}`"
        return Change("attribution", b.path, "system", detail, a.text[:160], b.text[:160])
    return _moved(old, new, k) or _content(a, b, _region(b))


def _parameter(path: str, old: str, new: str) -> Change:
    changed, words = [(path, old, new)], {"null": "unset"}
    if path == "thinking":  # it holds two settings, and null for one at its default
        before, after = json.loads(old), json.loads(new)
        changed = [(k, json.dumps(before[k]), json.dumps(after[k])) for k in after if before[k] != after[k]]
        words = {"null": "the default"}
    detail = " and ".join(
        f"`{name}` changed from {words.get(a, _short(a))} to {words.get(b, _short(b))}"
        for name, a, b in changed
    )
    return Change(PARAMS.get(path, "message_options"), path, "parameters", detail)


def _moved(old: Prompt, new: Prompt, k: int) -> Change | None:
    """Blocks that were taken out at ``k``, or put in: what is there now was, or comes, further on."""
    a, b = old.segments[k], new.segments[k]

    def gap(within: Prompt, block: Segment, following: list[Segment]) -> int | None:
        for i in range(k + 1, len(within)):
            if within.segments[i].digest == block.digest and (
                not following or i + 1 == len(within) or within.segments[i + 1].digest == following[0].digest
            ):
                return i - k
        return None

    removed = gap(old, b, new.segments[k + 1 : k + 2])
    inserted = gap(new, a, old.segments[k + 1 : k + 2])
    if removed is not None and (inserted is None or removed <= inserted):
        region = _region(a)
        first, upto = message_index(a.path), message_index(old.segments[k + removed].path)
        opening = all(
            message_index(s.path) in (None, first) or s.kind.startswith(("system", "developer"))
            for s in old.segments[:k]
        )
        if first is not None and upto is not None and upto > first and opening:
            dropped = upto - first
            what = f"the oldest {dropped} messages were" if dropped > 1 else "the oldest message was"
            return Change("truncated", b.path, region, f"{what} dropped from the history")
        blocks = f"`{a.path}`" + (f" and {removed - 1} more blocks are" if removed > 1 else " is")
        return Change("removed", b.path, region, f"{blocks} gone from the newer request", _short(a.text, 120))
    if inserted is not None:
        blocks = f"`{b.path}`" + (f" and {inserted - 1} more blocks were" if inserted > 1 else " was")
        return Change("structure", b.path, _region(b), f"{blocks} inserted", "", _short(b.text, 120))
    if a.kind != b.kind:
        what = f"`{a.path}` ({a.kind}) became `{b.path}` ({b.kind})"
        return Change("structure", b.path, _region(b), what)
    return None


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
    change = _content(a, b, "tools")
    definition = f"the definition of `{_tool_name(b)}`"
    if change.kind in ("key_order", "reordered", "whitespace"):
        change.detail = f"{definition} changed ({change.detail})"
    else:
        noun = NOUNS.get(change.kind)
        change.detail = f"{noun} changed in {definition}" if noun else f"{definition} changed"
        change.kind = "tool_changed"
    change.path = path
    return change


def _content(a: Segment, b: Segment, region: str) -> Change:
    old_value, new_value = _loads(a.data), _loads(b.data)
    if old_value is not None and old_value == new_value:
        return Change(
            "key_order", b.path, region, "same JSON, keys in a different order", a.data[:120], b.data[:120]
        )
    if old_value is not None and canonical(old_value) == canonical(new_value):
        return Change(
            "reordered", b.path, region, "same items in a different order", a.data[:120], b.data[:120]
        )
    text_a, text_b = a.text, b.text
    if text_a == text_b:  # the text is the same; something else in the block changed
        text_a, text_b = a.data, b.data
    kind, start, end_a, end_b = classify_text(text_a, text_b)
    noun = NOUNS.get(kind, "the content")
    if kind == "edited":
        kind = {"system": "system", "messages": "history_edited"}.get(region, "edited")
    detail = f"{noun} changed in `{b.path}`" + (f", character {start:,}" if start else "")
    if text_a[end_a:] != text_b[end_b:]:
        detail += ", and more after it"
    last = first_difference(text_a, text_b)[2]
    size = len(text_b) or 1
    return Change(
        kind,
        b.path,
        region,
        detail,
        snippet(text_a, start, end_a),
        snippet(text_b, start, end_b),
        start,
        before=start / size,
        after=(len(text_b) - last) / size,
    )
