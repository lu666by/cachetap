"""Why the Claude API refuses a request: "The block is bound to a different conversation".

On Claude Opus 5.6, Sonnet 5.6 and Fable 5.2, a thinking block that is sent back has to follow what it
followed when the model wrote it: the same tools, system prompt and messages.  What breaks this is
what breaks the cache, such as a clock in the system prompt.  The recording has the request that the
thinking was part of the answer to, so the two can be compared.

The API compares what was sent, not what the model read of it.  The order of JSON keys does not
count, and neither do cache markers or parameters.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from .diff import Change, compare
from .prompt import Prompt, anthropic_prompt, common_prefix
from .repair import items, look
from .usage import thinking_id

BOUND = "The block is bound to a different conversation"  # the part of the message that will not change


@dataclass(frozen=True)
class Origin:
    """Where a thinking block comes from."""

    rid: int  # the request it was part of the answer to
    before: bytes | None  # the thinking block before it in that answer


@dataclass
class Mismatch:
    path: str  # of the thinking block
    rid: int  # the request that shows what came before it
    wrote: bool  # and that the block was part of the answer to
    change: Change


def mismatch(
    error: str,
    body: Any,
    origins: Mapping[bytes, Origin],
    ancestor: int | None,
    load: Callable[[int], Any],
) -> Mismatch | None:
    """The first thinking block that is out of place, and what changed before it.

    ``ancestor`` is the request to compare with where the recording lacks the one that the block
    comes from. ``load`` reads the body of a request.
    """
    named = re.search(r"messages\.(\d+)\.", error)  # the API can count fewer messages, but not more
    start = int(named.group(1)) if named else 0
    last: bytes | None = None
    for i, j, name in _thinking(body):
        before, last = last, name
        origin = origins.get(name)
        rid = origin.rid if origin is not None else ancestor
        old = load(rid) if rid is not None and i >= start else None
        if rid is None or not isinstance(old, dict):
            continue
        path = f"messages[{i}].content[{j}]"
        change = _difference(old, body, i, j, origin is not None)
        if change is None and origin is not None and before is not None:
            earlier = origin.before or next((n for _, _, n in reversed([*_thinking(old)])), None)
            if before != earlier:
                change = Change("thinking_gap", path, "messages", "the thinking before it is not the same")
        if change is not None:
            return Mismatch(path, rid, origin is not None, change)
    return None


def _thinking(body: Any) -> Iterator[tuple[int, int, bytes]]:
    """The thinking blocks of a request: the message, the place in it, and what identifies them."""
    for i, message in enumerate(items(body, "messages")):
        for j, block in enumerate(items(message, "content")):
            name = thinking_id(block)
            if name is not None:
                yield i, j, name


def _difference(old: Any, new: Any, i: int, j: int, wrote: bool) -> Change | None:
    """What changed before block ``j`` of message ``i`` of ``new`` since ``old`` was sent."""
    upto = i
    if any(look(block, ("type",)) == "compaction" for block in new["messages"][i]["content"][:j]):
        upto = 0  # it stands for the messages before it
    elif not wrote:
        upto = min(i, len(items(old, "messages")))
    a, b = _compared(old, None if wrote and upto else upto), _compared(new, upto)
    k = common_prefix(a, b)
    if k < min(len(a), len(b)):
        return compare(a, b, k)
    if len(a) == len(b):
        return None
    path = (a if len(a) > len(b) else b).segments[k].path
    what = f"`{path}` was " + ("left out" if len(a) > len(b) else "put in")
    return Change("history_edited", path, "messages", what)


def _compared(body: Any, upto: int | None) -> Prompt:
    """The tools, the system prompt and the first ``upto`` messages, with JSON keys in one order."""
    messages = [
        {k: v for k, v in message.items() if k != "clear_at"}
        for message in items(body, "messages")[:upto]
        if isinstance(message, dict)
    ]
    parts = {"tools": body.get("tools"), "system": body.get("system"), "messages": messages}
    prompt = anthropic_prompt(json.loads(json.dumps(parts, sort_keys=True)), upstream="https://anthropic.com")
    segments = [
        s
        for s in prompt.segments
        if not s.kind.endswith("thinking") and (s.kind != "param" or s.path.startswith("messages"))
    ]
    return Prompt("anthropic", "", segments)
