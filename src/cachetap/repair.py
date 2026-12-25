"""Edits of recorded requests that keep a repeated prompt the same from one request to the next.

``find`` compares each request with the earlier one that is most like it, wherever a prompt should
repeat: in the tools, the system prompt and the first message.  Where the two differ in a way that a
program could have avoided, it proposes a repair:

* text that varies, such as a clock, leaves the block it is in.  The newest message states it instead,
  when it has changed, and later requests repeat that message as it was;
* tools and JSON keys come in one order, whitespace is the same every time;
* a block whose beginning repeats is split where the repetition ends.

A repair edits the body of a request, JSON in and JSON out: what is priced can also be sent.  What
takes a decision by a person is not among them: a history that was rewritten, another model, other
settings.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise
from typing import Any, TypeVar
from urllib.parse import urlsplit

from .diff import alike, canonical, classify_text, first_difference
from .pricing import gpt_version
from .prompt import ATTRIBUTION, MARKERS, Pool, canon, claude_code, unmarked

T = TypeVar("T")
Path = tuple[Any, ...]  # where something is in a body: the keys and indexes that lead there
Edit = Callable[[Any], Any]

SPLIT = 2000  # characters that have to repeat before a block is worth splitting
WHOLE = 2000  # characters of a block that can move as a whole


# -- bodies ---------------------------------------------------------------------


def look(value: Any, path: Path) -> Any:
    """What is at ``path``, or None."""
    for step in path:
        try:
            value = value[step]
        except (KeyError, IndexError, TypeError):
            return None
    return value


def items(value: Any, *path: str | int) -> list[Any]:
    """The list at ``path``, or an empty one. A recording also has requests that no API would take."""
    found = look(value, path)
    return found if isinstance(found, list) else []


def _text_at(body: Any, path: Path) -> Path:
    """``path``, or where the text went that was there: an edit has made a list of blocks of a string."""
    return (*path, 0, "text") if isinstance(look(body, path), list) else path


def put(value: Any, path: Path, new: Any) -> Any:
    """A copy with ``new`` at ``path``; the rest is shared with the original."""
    if not path:
        return new
    copy = dict(value) if isinstance(value, dict) else list(value)
    copy[path[0]] = put(copy[path[0]], path[1:], new)
    return copy


def shown(path: Path) -> str:
    """``system[0]`` for the text in the first system block."""
    out = ""
    for step in path[:-1] if path[-1:] == ("text",) else path:
        out += f"[{step}]" if isinstance(step, int) else f".{step}" if out else str(step)
    return out


def _marks(value: Any) -> int:
    if isinstance(value, list):
        return sum(map(_marks, value))
    if not isinstance(value, dict):
        return 0
    return sum(value.get(name) is not None for name in MARKERS) + _marks(value.get("content"))


class Shared(Pool):
    """Bodies whose equal parts are one object, so that each part is worked out once.

    The requests of a conversation repeat its history. Editing and pricing them many times over is
    affordable because all but the edited parts are known already.
    """

    def __init__(self) -> None:
        super().__init__()
        self._parts: dict[str, Any] = {}  # by their JSON
        self._made: dict[tuple[Any, ...], tuple[Any, Any]] = {}  # with the part, or its id could be reused

    def once(self, key: tuple[Any, ...], value: Any, make: Callable[[], T]) -> T:
        name = *key, id(value)
        known = self._made.get(name)
        if known is None:
            known = self._made[name] = value, make()
        made: T = known[1]
        return made

    def share(self, value: Any) -> Any:
        """``value``, or the equal one that came first."""
        return self._parts.setdefault(json.dumps(value, ensure_ascii=False), value)

    def marks(self, value: Any) -> int:
        """The number of cache markers in it."""
        return self.once(("marks",), value, lambda: _marks(value))

    def plain(self, value: Any) -> Any:
        """``value`` without them."""
        if not self.marks(value):
            return value
        return self.once(("plain",), value, lambda: self.share(unmarked(value)))

    def digest(self, value: Any) -> bytes:
        """Of its content: cache markers do not count."""

        def make() -> bytes:
            raw = canon(value).encode("utf-8", "surrogatepass")
            return hashlib.blake2b(raw, digest_size=16).digest()

        return self.once(("digest",), value, make)

    def body(self, value: Any) -> Any:
        """A request body made of shared parts."""
        out = dict(value)
        for key in ("tools", "functions", "system", "messages", "input"):
            if isinstance(out.get(key), list):
                out[key] = [self.share(part) for part in out[key]]
            elif key in out:
                out[key] = self.share(out[key])
        return out


# -- the text that should repeat ----------------------------------------------------


def _opening(api: str, body: Any) -> Iterator[tuple[int, str]]:
    """The first messages, up to the first one of the user: their index and role."""
    for i, message in enumerate(items(body, HISTORY[api])):
        role = str(look(message, ("role",)))
        if look(message, ("type",)) in (None, "message"):
            yield i, role
        if role not in ("system", "developer"):
            return


HISTORY = {"anthropic": "messages", "openai-chat": "messages", "openai-responses": "input"}


def _texts(value: Any, path: Path) -> Iterator[tuple[Path, str]]:
    """A string, or the text blocks of a list."""
    if isinstance(value, str):
        yield path, value
    for i, block in enumerate(value if isinstance(value, list) else ()):
        if isinstance(look(block, ("text",)), str):
            yield (*path, i, "text"), block["text"]


def system_texts(api: str, body: Any) -> dict[Path, str]:
    out: list[tuple[Path, str]] = []
    if api == "anthropic":
        out += _texts(body.get("system"), ("system",))
    if api == "openai-responses":
        out += _texts(body.get("instructions"), ("instructions",))
    if api != "anthropic":
        for i, role in _opening(api, body):
            if role in ("system", "developer"):
                path = (HISTORY[api], i, "content")
                out += _texts(look(body, path), path)
    return {path: text for path, text in out if not text.startswith(ATTRIBUTION)}


def first_message(api: str, body: Any) -> int | None:
    """The index of the first message that is not part of the system prompt."""
    return next((i for i, role in _opening(api, body) if role not in ("system", "developer")), None)


def first_texts(api: str, body: Any) -> dict[Path, str]:
    i, history = first_message(api, body), HISTORY[api]
    if i is None:
        return dict(_texts(body.get(history), (history,)) if isinstance(body.get(history), str) else ())
    return dict(_texts(look(body, (history, i, "content")), (history, i, "content")))


def _tool(tool: Any) -> Any:
    """The definition proper: Chat Completions wraps it."""
    return tool["function"] if isinstance(look(tool, ("function",)), dict) else tool


def _name(tool: Any) -> str:
    return str(look(_tool(tool), ("name",)) or look(tool, ("type",)))


def _tool_key(body: Any) -> str:
    return "tools" if body.get("tools") or "functions" not in body else "functions"


def tools_of(body: Any) -> list[Any]:
    return [t for t in items(body, _tool_key(body)) if isinstance(t, dict)]


# -- what varies ------------------------------------------------------------------------

_UNIT = re.compile(r"[^\n]*?(?:[.!?](?=\s)[^\S\n]*\n?|[。！？]\n?|\n|\Z)")
_NOUNS = {"timestamp": "the time", "uuid": "the UUID", "id": "the ID", "number": "the number"}


def _units(text: str) -> list[str]:
    """Its sentences and lines, whichever is shorter: what can be taken out and still makes sense."""
    return [unit for unit in _UNIT.findall(text) if unit]


def _kept(common: Sequence[str], units: Sequence[str]) -> list[str]:
    """The part of ``common`` that ``units`` have as well, in the same order."""
    head = 0
    while head < min(len(common), len(units)) and common[head] == units[head]:
        head += 1
    tail = 0
    while tail < min(len(common), len(units)) - head and common[-1 - tail] == units[-1 - tail]:
        tail += 1
    middle = common[head : len(common) - tail]
    blocks = SequenceMatcher(None, middle, units[head : len(units) - tail], False).get_matching_blocks()
    between = [middle[i] for block in blocks for i in range(block.a, block.a + block.size)]
    return [*common[:head], *between, *common[len(common) - tail :]]


def divide(versions: Iterable[str]) -> dict[str, tuple[str, str]] | None:
    """For each version of a text: the part that all of them have, and the rest of it.

    None if they have less than half of the text in common.
    """
    parts = {text: _units(text) for text in versions}
    size = max(map(len, parts))
    stays: list[str] = []
    if len({len(units) for units in parts.values()}) == 1:  # one template: compare unit by unit
        stays = [column[0] for column in zip(*parts.values(), strict=True) if len({*column}) == 1]
    if sum(map(len, stays)) < size / 2:
        stays = min(parts.values(), key=len)
        for units in parts.values():
            stays = _kept(stays, units)
    if sum(map(len, stays)) < size / 2:
        return None
    out = {}
    for text, units in parts.items():
        rest, k = [], 0
        for unit in units:
            if k < len(stays) and unit == stays[k]:
                k += 1
            else:
                rest.append(unit)
        out[text] = "".join(stays), "".join(rest).strip()
    return out


def families(pairs: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Texts that are versions of one another, going by pairs of them."""
    group: dict[str, list[str]] = {}
    for a, b in pairs:
        one, two = group.setdefault(a, [a]), group.setdefault(b, [b])
        if one is not two:
            one += two
            for text in two:
                group[text] = one
    return list({id(texts): texts for texts in group.values()}.values())


# -- repairs ------------------------------------------------------------------------------


@dataclass
class Repair:
    """An edit of every request of a conversation. ``start`` returns it, to be used on them in order."""

    title: str
    todo: list[str]  # what to change, for a person

    def start(self) -> Edit:
        raise NotImplementedError


@dataclass
class Simple(Repair):
    """An edit that does not depend on the requests before."""

    edit: Edit

    def start(self) -> Edit:
        return self.edit


@dataclass
class Move(Repair):
    """Text that varies goes from the block it is in to the end of the newest message.

    It is stated there when it is new or has changed, and stays there. That way the history only
    grows, which is what a cache needs, and what the API demands that checks if the thinking it is
    sent back belongs to the conversation.
    """

    api: str
    pool: Shared
    where: Path  # for a tool, with its name in place of the index
    table: Mapping[str, tuple[str, str]]  # text -> what stays, and what is stated at the end

    def start(self) -> Edit:
        said: dict[bytes, dict[int, str]] = {}  # by the history through a message: what was added after which
        made: dict[tuple[int, str], list[Any]] = {}

        def edit(body: Any) -> Any:
            body, value = self._take(body)
            history = HISTORY[self.api]
            if isinstance(body.get(history), str):
                body = put(body, (history,), [{"role": "user", "content": body[history]}])
            messages = items(body, history)
            newest = self._newest(messages)
            if newest is None:
                return body
            through, names = b"", []
            for message in messages[: newest + 1]:
                through = hashlib.blake2b(through + self.pool.digest(message), digest_size=16).digest()
                names.append(through)
            before = next((said[name] for name in reversed(names[:-1]) if name in said), {})
            changed = value and value != (before[max(before)] if before else None)
            now = said[names[-1]] = {**before, newest: value} if changed else before
            if not now:
                return body
            stated: list[Any] = []
            for i, message in enumerate(messages):
                if i in now and (id(message), now[i]) not in made:
                    made[id(message), now[i]] = self._state(message, now[i])
                stated += made[id(message), now[i]] if i in now else [message]
            return {**body, history: stated}

        return edit

    def _take(self, body: Any) -> tuple[Any, str]:
        """The body without the text that varies, and that text."""
        where = self.where
        if where[0] == "tools":
            key = _tool_key(body)
            index = next((i for i, t in enumerate(items(body, key)) if _name(t) == where[1]), None)
            inner = ("function",) if look(body, (key, index, "function")) is not None else ()
            where = (key, index, *inner, *where[2:])
        where = _text_at(body, where)
        text = look(body, where)
        if not isinstance(text, str) or text not in self.table:
            return body, ""
        stays, value = self.table[text]
        if stays or where[-1] != "text":
            body = put(body, where, stays)
            holder = where[:2] if where[0] in ("tools", "functions", "system") else ()
            return (
                put(body, holder, self.pool.share(look(body, holder))) if len(holder) > 1 else body
            ), value
        holder = where[:-2]  # nothing is left of the block
        blocks = list(look(body, holder))
        gone = blocks.pop(where[-2])
        marker = next((name for name in MARKERS if name in gone), None)
        if marker is not None and where[-2] > 0 and marker not in blocks[where[-2] - 1]:
            blocks[where[-2] - 1] = {**blocks[where[-2] - 1], marker: gone[marker]}
        return put(body, holder, blocks), value

    def _newest(self, messages: Sequence[Any]) -> int | None:
        """The message the text goes to, or behind."""
        for i in range(len(messages) - 1, -1, -1):
            role, kind = look(messages[i], ("role",)), str(look(messages[i], ("type",)))
            results = role in ("tool", "function") or kind.endswith("_output")
            if role == "user" or (results and self.api != "anthropic"):
                return i
        return None

    def _state(self, message: Any, value: str) -> list[Any]:
        """The message with ``value`` at its end, or a message of its own after the results of tools."""
        kind = "input_text" if self.api == "openai-responses" else "text"
        block = {"type": kind, "text": value}
        if look(message, ("role",)) != "user":
            return [message, self.pool.share({"role": "user", "content": [block]})]
        content = look(message, ("content",))
        blocks = [{"type": kind, "text": content}] if isinstance(content, str) else items(content)
        return [self.pool.share({**message, "content": [*blocks, block]})]


def _short(text: str, width: int = 72) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


NEWEST = {
    "anthropic": "the end of the newest user message, as a text block of its own",
    "openai-chat": "the end of the prompt: a text part of the newest user message, or a user message after "
    "the results of tools",
    "openai-responses": "the end of `input`: a text part of the newest user message, or a user message after "
    "the results of tools",
}


def _move(api: str, pool: Shared, where: Path, texts: Sequence[str]) -> Repair | None:
    """The repair for versions of one text, oldest first."""
    place = shown(where) if where[0] != "tools" else f"tools: {where[1]}.{where[2]}"
    first = texts[0]
    if all("".join(text.split()) == "".join(first.split()) for text in texts):

        def pin(body: Any) -> Any:
            at = _text_at(body, where)
            return put(body, at, first) if look(body, at) in texts else body

        if where[0] == "tools":
            return None
        return Simple(
            f"render the whitespace in `{place}` the same way every time",
            [f"`{place}`: only the whitespace differs between requests"],
            pin,
        )
    table = divide(texts)
    if table is None and where[-1] == "text" and max(map(len, texts)) <= WHOLE:
        table = {text: ("", text.strip()) for text in texts}  # a block of its own
    if table is None:
        return None
    noun = _NOUNS.get(classify_text(texts[-2], texts[-1])[0], "the part that varies")
    values = [value for _, value in (table[text] for text in texts) if value]
    return Move(
        f"take {noun} out of `{place}`",
        [
            f"`{place}`: take out “{_short(values[-1])}”",
            f"if the model needs it, state it at {NEWEST[api]}, when it has changed, and leave it there in "
            "later requests",
        ],
        api,
        pool,
        where,
        table,
    )


def _repeated(texts: Iterable[str]) -> dict[str, int]:
    """How much of its beginning each text has in common with the ones most like it, in characters."""
    order = sorted({*texts})  # the most alike are neighbours
    shared = [first_difference(a, b)[0] for a, b in pairwise(order)]
    best = [max(pair) for pair in zip([0, *shared], [*shared, 0], strict=True)]
    out: dict[str, int] = {}
    start = 0
    for i in range(len(order)):
        if i < len(shared) and shared[i] >= max(SPLIT, 0.8 * max(best[i : i + 2])):
            continue  # the next one belongs with it
        if i > start:
            end = _boundary(order[i], min(shared[start:i]))
            out.update((text, end) for text in order[start : i + 1])
        start = i + 1
    return out


def _split(where: Path, table: Mapping[str, int]) -> Repair:
    """Cut the block in two where the versions of it stop being the same."""
    place, last = shown(where), max(table, key=table.__getitem__)

    def edit(body: Any) -> Any:
        at = _text_at(body, where)
        text = look(body, at)
        if not isinstance(text, str) or not 0 < table.get(text, 0) < len(text):
            return body
        parts = text[: table[text]], text[table[text] :]
        if at[-1] != "text":  # a plain string
            kind = "input_text" if at[0] == "input" else "text"
            return put(body, at, [{"type": kind, "text": part} for part in parts])
        holder, i = at[:-2], at[-2]
        blocks = list(look(body, holder))
        blocks[i : i + 1] = [
            {**{k: v for k, v in blocks[i].items() if k not in MARKERS}, "text": parts[0]},
            {**blocks[i], "text": parts[1]},
        ]
        return put(body, holder, blocks)

    ending = _short(last[max(0, table[last] - 48) : table[last]], 60)
    return Simple(
        f"split `{place}` where the repetition ends",
        [
            f"`{place}`: put the part that repeats, up to “…{ending}”, in a block of its own, "
            "and the rest in the next one"
        ],
        edit,
    )


def _boundary(text: str, end: int) -> int:
    """The last end of a line, sentence or word up to ``end``."""
    for mark in (r"\n+", r"[.!?。！？]\s*", r"\s+"):
        last = max((m.end() for m in re.finditer(mark, text[:end])), default=0)
        if last > end * 0.8:
            return last
    return end


def _sorted_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sorted_keys(value[key]) for key in sorted(value)}
    return [_sorted_keys(v) for v in value] if isinstance(value, list) else value


def _on_tools(change: Callable[[list[Any]], list[Any]], pool: Shared) -> Edit:
    """An edit of the list of tools. A cache marker on one of them goes to the last: it ends the list."""
    known: dict[tuple[int, ...], Any] = {}

    def edit(body: Any) -> Any:
        key = _tool_key(body)
        tools = body.get(key)
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
            return body
        ids = tuple(map(id, tools))
        if ids not in known:
            marker = next((t["cache_control"] for t in tools if t.get("cache_control")), None)
            new = change([{k: v for k, v in t.items() if k != "cache_control"} for t in tools])
            if marker is not None:
                new[-1] = {**new[-1], "cache_control": marker}
            known[ids] = [pool.share(t) for t in new]
        return {**body, key: known[ids]}

    return edit


def _instructions(body: Any) -> Any:
    """``instructions`` as a developer message, which can carry a breakpoint, and is cached at all from
    GPT-6.2 on."""
    text, items = body.get("instructions"), body.get("input")
    if not isinstance(text, str) or not text:
        return body
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    message = {"role": "developer", "content": [{"type": "input_text", "text": text}]}
    return {**{k: v for k, v in body.items() if k != "instructions"}, "input": [message, *(items or ())]}


def _without_attribution(body: Any) -> Any:
    system = body.get("system")
    if isinstance(system, list) and str(look(system, (0, "text"))).startswith(ATTRIBUTION):
        return {**body, "system": system[1:]}
    return body


@dataclass
class _Found:
    """The differences between requests that should have been alike."""

    moved: dict[Path, list[tuple[str, str]]] = field(default_factory=dict)
    split: dict[Path, set[str]] = field(default_factory=dict)
    order: bool = False
    keys: bool = False
    lists: bool = False
    attribution: bool = False


def find(
    api: str,
    upstream: str,
    model: str,
    bodies: Mapping[int, Any],
    pairs: Iterable[tuple[int, int]],
    pool: Shared,
) -> list[Repair]:
    """Repairs for the requests in ``bodies``. ``pairs`` are requests that should share a prefix, the
    earlier one first."""
    seen = _Found()
    for a, b in pairs:
        _compare(api, bodies[a], bodies[b], seen)
    out: list[Repair] = []
    host = urlsplit(upstream).hostname or ""
    if seen.attribution and not (host == "anthropic.com" or host.endswith(".anthropic.com")):
        todo = "Claude Code: set `CLAUDE_CODE_ATTRIBUTION_HEADER=0`"
        out.append(Simple("leave out Claude Code's attribution line", [todo], _without_attribution))
    if any(claude_code(body) for body in bodies.values()):
        return out
    if seen.order:
        out.append(
            Simple(
                "send the tools in one order",
                ["`tools`: sort them by name"],
                _on_tools(lambda tools: sorted(tools, key=_name), pool),
            )
        )
    if seen.keys or seen.lists:
        what = "sort the keys" + (", and lists that come from a set" if seen.lists else "")
        out.append(
            Simple(
                "write the tools as JSON in one order",
                [f"`tools`: {what} when they are serialized"],
                _on_tools(
                    lambda tools: [(canonical if seen.lists else _sorted_keys)(t) for t in tools], pool
                ),
            )
        )
    for where, versions in seen.moved.items():
        for texts in families(versions):
            repair = _move(api, pool, where, texts)
            if repair is not None:
                out.append(repair)
            elif where[0] != "tools":
                seen.split.setdefault(where, set()).update(texts)
    if api == "anthropic" or gpt_version(model) >= (5, 6):  # elsewhere a read can end within a block
        for body in bodies.values():
            for where, text in first_texts(api, body).items():  # requests about the same document, say
                seen.split.setdefault(where, set()).add(text)
        for where, texts_ in seen.split.items():
            table = _repeated(texts_)
            if table:
                out.append(_split(where, table))
    if gpt_version(model) >= (5, 6) and any(body.get("instructions") for body in bodies.values()):
        todo = "`instructions`: send them as a developer message at the start of `input`"
        out.append(Simple("send `instructions` as a developer message", [todo], _instructions))
    return out


def _compare(api: str, old: Any, new: Any, seen: _Found) -> None:
    """Note where two requests differ that should be alike."""
    before, after = tools_of(old), tools_of(new)
    names, others = [_name(t) for t in before], [_name(t) for t in after]
    if names != others and sorted(names) == sorted(others):
        seen.order = True
    theirs = dict(zip(names, before, strict=True))
    for name, tool in zip(others, after, strict=True):
        was = theirs.get(name)
        if was is None or was is tool or canon(was) == canon(tool):
            continue
        a, b = json.loads(canon(was)), json.loads(canon(tool))
        if a == b:
            seen.keys = True
        elif canonical(a) == canonical(b):
            seen.lists = True
        else:
            one, two = _tool(a).get("description"), _tool(b).get("description")
            _tool(a)["description"] = _tool(b)["description"] = ""
            if a == b and isinstance(one, str) and isinstance(two, str):
                seen.moved.setdefault(("tools", name, "description"), []).append((one, two))
    system = look(old, ("system", 0, "text")), look(new, ("system", 0, "text"))
    if system[0] != system[1] and str(system[1]).startswith(ATTRIBUTION):
        seen.attribution = True
    versions = system_texts(api, old), system_texts(api, new)
    _note(versions, seen.moved)
    first, history = first_message(api, new), HISTORY[api]
    messages = new.get(history)
    if first is not None and isinstance(messages, list) and first < len(messages) - 1:
        answer = look(old, (history, first + 1))
        if answer is None or canon(answer) == canon(messages[first + 1]):  # it is the same conversation
            _note((first_texts(api, old), first_texts(api, new)), seen.moved)


def _note(
    versions: tuple[Mapping[Path, str], Mapping[Path, str]], out: dict[Path, list[tuple[str, str]]]
) -> None:
    for path, text in versions[1].items():
        was = versions[0].get(path)
        if was is not None and was != text and alike(was, text):
            out.setdefault(path, []).append((was, text))
