"""Where a request asks for its cache entries to end, and for how long they are to be kept.

On Claude and, from GPT-5.6 on, at OpenAI that is up to the request.  ``Caching`` is one way to do it,
``mark`` sets a request's breakpoints accordingly, and ``options`` lists the ways worth trying.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from copy import copy
from dataclasses import dataclass
from typing import Any

from .prompt import Prompt, anthropic_breakpoints, openai_breakpoints
from .repair import HISTORY, Path, Shared, first_message, items, look, put, shown
from .rules import SPOKEN, Rules

LONGER = {"5m": "1h", "30m": "12h"}  # the two lifetimes a provider has
SLOTS = 4  # breakpoints a request can have


@dataclass(frozen=True)
class Caching:
    # The breakpoints that move on with the conversation: "recorded"; "automatic", which leaves the place
    # to the provider; "previous", which adds one where the last turn ended; or "none", which without a
    # stable one means that nothing is cached.
    moving: str = "recorded"
    ttl: str = ""  # their lifetime; "" is the recorded one
    stable: tuple[str, ...] = ()  # places that stay where they are, see ``places``
    stable_ttl: str = ""

    @property
    def markers(self) -> int:
        """How much of it a person has to write."""
        moving = {"recorded": 0, "none": 1, "automatic": 1, "previous": 2}[self.moving]
        return moving + len(self.stable) + (self.ttl in LONGER.values()) + (self.stable_ttl != self.ttl)


RECORDED = Caching()


def _marker(api: str, ttl: str) -> dict[str, str]:
    marker = {"type": "ephemeral"} if api == "anthropic" else {"mode": "explicit"}
    return {**marker, "ttl": ttl} if ttl in LONGER.values() else marker


def _name(api: str) -> str:
    return "cache_control" if api == "anthropic" else "prompt_cache_breakpoint"


def places(api: str, body: Any) -> dict[str, Path]:
    """The blocks that can carry a marker and do not move: the last tool, the system prompt, and the first
    message. By name; ``system`` is its last block."""
    out: dict[str, Path] = {}
    if api == "anthropic":
        tools = items(body, "tools")
        fixed = [i for i, t in enumerate(tools) if isinstance(t, dict) and not t.get("defer_loading")]
        if fixed:
            out["tools"] = ("tools", fixed[-1])
        out.update(_blocks(body, ("system",)))
    history = HISTORY[api]
    first = first_message(api, body)
    for i in range(first or 0):
        blocks = _blocks(body, (history, i, "content"))
        if blocks:
            out["the system message"] = list(blocks.values())[-1]
    if first is not None:
        blocks = _blocks(body, (history, first, "content"))
        out.update((name, path) for name, path in list(blocks.items())[:4] if name.endswith("]"))
    return out


def _blocks(body: Any, path: Path) -> dict[str, Path]:
    content = look(body, path)
    if isinstance(content, str) and content:
        return {shown(path): path}
    if not isinstance(content, list) or not content:
        return {}
    out = {shown((*path, i)): (*path, i) for i, block in enumerate(content) if _markable(block)}
    return {**out, shown(path): out[next(reversed(out))]} if out else {}


def _markable(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") not in ("thinking", "redacted_thinking")


def _put_marker(api: str, pool: Shared, body: Any, path: Path, ttl: str) -> Any:
    whole, inner = path[:2], path[2:]  # the tool, system block or message, and where in it
    part, marker = look(body, whole), {_name(api): _marker(api, ttl)}

    def make() -> Any:
        block = look(part, inner)
        if isinstance(block, str):  # a plain string cannot carry one
            kind = "input_text" if api == "openai-responses" else "text"
            new = put(part, inner, [pool.share({"type": kind, "text": block, **marker})])
        else:
            new = put(part, inner, {**block, **marker})
        return new if isinstance(new, list) else pool.share(new)

    return put(body, whole, pool.once(("marked", inner, ttl), part, make))


def _regions(api: str, body: Any) -> list[tuple[str, bool]]:
    """The lists of a body whose parts can be marked, and whether they stay where they are."""
    regions = [("tools", True), ("system", True)] if api == "anthropic" else []
    return [
        (key, stays) for key, stays in [*regions, (HISTORY[api], False)] if isinstance(body.get(key), list)
    ]


def _marks(api: str, pool: Shared, body: Any) -> int:
    parts = sum(pool.marks(part) for key, _ in _regions(api, body) for part in body[key])
    return parts + bool(body.get("cache_control"))


def marked(api: str, pool: Shared, body: Any) -> bool:
    """Whether the request says itself where to cache."""
    return _marks(api, pool, body) > 0


def _plain(api: str, pool: Shared, body: Any) -> Any:
    """The body without any breakpoints."""
    out = {k: v for k, v in body.items() if k not in ("cache_control", "prompt_cache_options")}
    options = body.get("prompt_cache_options")
    rest = {k: v for k, v in options.items() if k not in ("mode", "ttl")} if isinstance(options, dict) else {}
    if rest:  # "prewarm"
        out["prompt_cache_options"] = rest
    for key, _ in _regions(api, body):
        out[key] = [pool.plain(part) for part in out[key]]
    return out


def _with_ttl(value: Any, name: str, marker: dict[str, str]) -> Any:
    """``value`` with ``marker`` in place of the markers it has."""
    if isinstance(value, list):
        return [_with_ttl(v, name, marker) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: _with_ttl(v, name, marker) if k == "content" else v for k, v in value.items()}
    return {**out, name: marker} if value.get(name) else out


def mark(api: str, pool: Shared, body: Any, how: Caching) -> Any:
    """The body with breakpoints as ``how`` says."""
    if how == RECORDED:
        return body
    name = _name(api)
    if how.moving != "recorded":
        body = _plain(api, pool, body)
    elif how.ttl:
        body = dict(body)
        for key, stays in _regions(api, body):
            marker = _marker(api, how.stable_ttl if stays else how.ttl)
            body[key] = [
                pool.share(_with_ttl(part, name, marker)) if pool.marks(part) else part for part in body[key]
            ]
        if body.get("cache_control"):
            body["cache_control"] = _marker(api, how.ttl)
        if api != "anthropic" and look(body, ("prompt_cache_options", "ttl")):
            body["prompt_cache_options"] = {**body["prompt_cache_options"], "ttl": how.ttl}
    if how.moving in ("automatic", "previous") and api == "anthropic":
        body = {**body, "cache_control": _marker(api, how.ttl)}
    if api != "anthropic" and how.moving != "recorded":
        options = {} if how.moving == "automatic" else {"mode": "explicit"}
        if how.moving == "automatic" and how.ttl in LONGER.values():
            options["ttl"] = how.ttl
        if options:
            body = {**body, "prompt_cache_options": {**body.get("prompt_cache_options", {}), **options}}
    if how.moving == "previous":
        messages = items(body, "messages")
        users = [i for i, m in enumerate(messages) if look(m, ("role",)) == "user"]
        if len(users) > 1:
            path = ("messages", users[-2])
            last = list(_blocks(messages[users[-2]], ("content",)).values())[-1:]
            if last:
                body = _put_marker(api, pool, body, (*path, *last[0]), how.ttl)
    for place in how.stable:
        spots = places(api, body)
        if place in spots:
            body = _put_marker(api, pool, body, spots[place], how.stable_ttl)
    return body


def remark(api: str, pool: Shared, prompt: Prompt, body: Any) -> Prompt:
    """The prompt of ``body``, which is the request of ``prompt`` with other breakpoints: what
    ``parse_prompt`` would return, for a fraction of its time."""
    name, found = _name(api), {}
    for key, _ in _regions(api, body):
        for i, part in enumerate(body[key]):
            if not pool.marks(part):
                continue
            found[f"{key}[{i}]"] = look(part, (name,))
            for inner in ("content", "output"):
                for j, block in enumerate(items(part, inner)):
                    found[f"{key}[{i}].{inner}[{j}]"] = look(block, (name,))
    marks = {}
    for path, marker in found.items():
        seg = prompt.index.get(path, prompt.index.get(path.removesuffix("[0]")))  # it may have been a string
        if marker is not None and seg is not None:
            marks[seg] = marker
    out = copy(prompt)
    if api == "anthropic":
        out.breakpoints = anthropic_breakpoints(prompt.segments, marks, body.get("cache_control"))
    elif prompt.boundaries is not None:
        options = body.get("prompt_cache_options")
        out.breakpoints, out.boundaries = openai_breakpoints(prompt.ends, marks, options)
    return out


def legal(api: str, pool: Shared, body: Any, prompt: Prompt) -> bool:
    """Whether the API takes the request. Claude's refuses a fifth breakpoint, and one with a longer
    lifetime after one with a shorter."""
    if api != "anthropic":
        return True
    ttls = [ttl for _, ttl in sorted(prompt.breakpoints.items())]
    return _marks(api, pool, body) <= SLOTS and ttls == sorted(ttls, key=lambda ttl: ttl != "1h")


def lifetimes(api: str, rules: Rules) -> list[str]:
    """Those a request can ask for, the default first."""
    if rules.vendor == "anthropic":
        return ["5m", "1h"]
    return ["30m", "12h"] if api == "openai-responses" else ["30m"]  # Chat Completions has only the one


def options(ttls: list[str], marked: bool, stable: Collection[str], long_turns: bool) -> list[Caching]:
    """The ways to try. ``marked``: some requests have breakpoints already."""
    out = [RECORDED]
    if marked:
        out += [Caching("recorded", ttl, (), longer) for ttl, longer in _pairs(ttls)]
    if marked or ttls[0] == "30m":  # OpenAI caches without being asked
        out.append(Caching("none"))
    kinds = ["automatic", *(["previous"] if long_turns else [])]
    if marked:
        kinds.insert(0, "recorded")
    for moving in kinds:
        if moving != "recorded":
            out += [Caching(moving, ttl, (), ttl) for ttl in ttls]
        for place in stable:
            out += [Caching(moving, ttl, (place,), longer) for ttl, longer in _pairs(ttls)]
    out += [Caching("none", ttl, (place,), ttl) for place in stable for ttl in ttls]
    return out


def _pairs(ttls: list[str]) -> list[tuple[str, str]]:
    """The lifetimes of what moves and of what stays. What is kept for longer has to come first."""
    return [(a, b) for i, a in enumerate(ttls) for b in ttls[i:]]


# -- in words ------------------------------------------------------------------------


def _spelled(api: str, ttl: str) -> str:
    return f'`"{_name(api)}": {json.dumps(_marker(api, ttl))}`'


def _named(place: str) -> str:
    names = {"tools": "the tools", "system": "the system prompt"}
    return names.get(place, place if place.startswith("the ") else f"`{place}`")


def _block(place: str) -> str:
    names = {"tools": "last tool", "system": "last block of `system`"}
    return names.get(place, f"last content part of {place}" if place.startswith("the ") else f"`{place}`")


def _listed(parts: list[str], last: str = ", and ") -> str:
    return last.join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)


def describe(
    api: str, how: Caching, ttls: Collection[str], plain_strings: Collection[str]
) -> tuple[str, list[str]]:
    """A title, and what to write into the request. ``ttls``: the lifetimes of the breakpoints it has.
    ``plain_strings``: the places where it has a string, which cannot carry one."""
    claude, long = api == "anthropic", tuple(LONGER.values())
    ends = _listed([_named(place) for place in how.stable], " and of ")
    title: list[str] = []
    todo: list[str] = []
    options: dict[str, str] = {}
    if how.moving in ("automatic", "previous"):
        if claude:
            title.append("turn on automatic caching")
            todo.append(f"top level of the request: add {_spelled(api, how.ttl)}")
        elif how.ttl in long:
            options = {"ttl": how.ttl}
        else:
            title.append("leave it to OpenAI where the latest entry ends")
    if how.moving == "previous":
        title.append("mark where the last turn ended")
        todo.append(f"last block of the user message before the newest one: add {_spelled(api, how.ttl)}")
    if how.moving == "none":
        title.append(f"cache up to the end of {ends} and no further" if how.stable else "do not cache")
        options = {} if claude else {"mode": "explicit"}
    elif how.stable:
        title.append(f"mark the end of {ends}")
    if how.ttl in long:
        title.append(f"keep the cache entries for {SPOKEN[how.ttl]}")
    elif how.stable_ttl in long:
        what = "the part up to there" if how.stable else "tools and system prompt"
        title.append(f"keep {what} for {SPOKEN[how.stable_ttl]}")
    elif not title:
        title.append(f"keep the cache entries for {SPOKEN[how.ttl]} only")
    if how.moving == "recorded" and {*ttls} != {how.ttl if how.stable else how.stable_ttl}:
        where = "" if how.ttl == how.stable_ttl or how.stable else " in `tools` and `system`"
        ttl = how.ttl if how.stable else how.stable_ttl
        change = f'set `"ttl": "{ttl}"`' if ttl in long else 'leave out `"ttl"`'
        todo.append(f"every `{_name(api)}`{where}: {change}")
    if options:
        todo.append(f'top level of the request: `"prompt_cache_options": {json.dumps(options)}`')
    marker = _spelled(api, how.stable_ttl)
    for place in how.stable:
        block = _block(place)
        if place in plain_strings:
            block = block.replace("last block of ", "").replace("last content part", "content")
            todo.append(f"{block}: make it a list with one text block, and add {marker} to that")
        else:
            todo.append(f"{block}: add {marker}")
    if ttls and how.moving not in ("recorded", "none"):
        todo.append("leave out the breakpoints it has now")
    elif ttls and how.moving == "none":
        todo.append(f"leave out {'every other' if how.stable else 'every'} `{_name(api)}`")
    return _listed(title), todo
