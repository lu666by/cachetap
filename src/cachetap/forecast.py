"""What the recorded requests would have cost, had they been sent in another version.

The versions go through the rules of ``analyze`` once more, at the times the originals were sent.
Only the bill is new: it does not come from a response, but from what the rules say a request finds
in the cache and what it puts there.

What the original bills tell is kept.  They give the size of every prompt in tokens, so whatever an
edit leaves alone keeps its size, and new text is counted at the tokens per byte of the text around
it.  They also show entries that nothing in the recording explains, such as those written before it
began: these are taken as given.
"""

from __future__ import annotations

from array import array
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import accumulate

from .analyze import Analyzer, Space, events
from .diff import first_difference
from .findings import Finding, Plan, reported
from .pricing import Price, Prices
from .pricing import cost as cost_of
from .prompt import Prompt, Segment
from .rules import Entry
from .store import Record
from .usage import Call, Response, Usage

# For models without a price: what is not read from the cache has to be processed, and that is counted.
TOKENS = Price(1e6, 0, 0, 1e6, 1e6, 1e6, 1e6)


@dataclass
class Sent:
    """A recorded request, and what the analysis of its bill told."""

    rec: Record
    model: str  # the one behind the name in the request
    prompt: Prompt  # with its token counts fitted to the bill
    finding: Finding
    response: Response
    since: float  # seconds since the request started that it continues
    read_at: int  # where a cache read ended that the rules do not explain, a segment; -1 if they do
    pinned: tuple[int, ...]  # where the prompt's size is exact, as the bill tells it

    @property
    def usage(self) -> Usage | None:
        return self.response.first

    @cached_property
    def _sizes(self) -> tuple[dict[bytes, float], dict[tuple[str, str], float], dict[str, float], float]:
        """Tokens by content, and tokens per byte by place, by kind of segment, and of the whole prompt."""
        prompt = self.prompt
        tokens: dict[bytes, list[float]] = defaultdict(list)
        places: dict[tuple[str, str], float] = {}
        kinds: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for i, s in enumerate(prompt.segments):
            size = prompt.tokens_of(i)
            tokens[s.digest].append(size)
            if s.image_tokens is None:
                places[s.path, s.kind] = size / s.size
                kinds[s.kind][0] += size
                kinds[s.kind][1] += s.size
        text = sum(size for size, _ in kinds.values()) / (sum(n for _, n in kinds.values()) or 1)
        return (
            {digest: sum(sizes) / len(sizes) for digest, sizes in tokens.items()},
            places,
            {kind: size / n for kind, (size, n) in kinds.items()},
            text,
        )

    def measure(self, prompt: Prompt) -> None:
        """Count the tokens of another version of the prompt."""
        if prompt.chain[-1] == self.prompt.chain[-1]:
            prompt.tokens = self.prompt.tokens
            return
        tokens, places, kinds, text = self._sizes

        def size(s: Segment) -> float:
            if s.digest in tokens:
                return tokens[s.digest]
            if s.image_tokens is not None:
                return s.image_tokens
            return s.size * places.get((s.path, s.kind), kinds.get(s.kind, text))

        prompt.tokens = array("d", accumulate(size(s) for s in prompt.segments))


def sent(analyzer: Analyzer, rec: Record) -> Sent:
    """A request the analyzer has replayed."""
    finding, plan = analyzer.findings[rec.id], analyzer.plans[rec.id]
    more = finding.read > finding.expected + max(plan.rules.step, 48, 0.04 * finding.expected)
    ends = (plan.read_at, plan.cut) if plan.rules.breakpoints else ()
    return Sent(
        rec,
        plan.model,
        analyzer.prompts[rec.id],
        finding,
        analyzer.responses[rec.id],
        plan.since,
        plan.read_at if more else -1,
        tuple(seg for seg in ends if seg is not None and seg >= 0),
    )


@dataclass
class Warm:
    """A cached prefix that the recording shows was there when a request started, and does not explain."""

    keys: list[tuple[bytes, int]]  # the hash of the prefix, and the segment it ends with
    ttl: str
    known: bool  # it was written in the recording, and the API kept it for longer than it promises


class Replay(Analyzer):
    """Sends prompts at recorded times to a cache that keeps to the rules.

    Where ``read_at`` tells how far the bill's cache reads went, reads that the rules do not explain are
    added to ``warm``.
    """

    def __init__(
        self, rules: str | None, warm: dict[int, Warm], read_at: Mapping[int, int] | None = None
    ) -> None:
        super().__init__(rules=rules)
        self.warm = warm
        self.read_at = read_at or {}
        self.following: dict[bytes, Segment] = {}  # what came after a prefix, by its hash
        self.partly = 0.0  # tokens the request reads of the block where it goes on differently

    def send(self, rec: Record, prompt: Prompt, model: str) -> Usage:
        """The usage the API would report."""
        self.prompts[rec.id] = prompt
        self._enter(rec, prompt, model)
        plan = self.plans[rec.id]
        if not plan.rules.breakpoints:
            total = round(prompt.tokens[-1])
            read = min(total, reported(plan, prompt.tokens_through(plan.read_seg) + self.partly))
            return Usage(input=total - read, cache_read=read)
        return _claude(prompt, plan) if plan.rules.vendor == "anthropic" else _gpt56(prompt, plan)

    def _look_up(self, space: Space, rec: Record, prompt: Prompt, plan: Plan) -> None:
        if rec.id in self.warm:
            self._heat(space, self.warm[rec.id], rec.started)
        super()._look_up(space, rec, prompt, plan)
        at = self.read_at.get(rec.id, -1)
        if at > plan.read_seg:
            first = at if plan.rules.breakpoints else 0
            keys = [(prompt.chain[seg], seg) for seg in range(first, at + 1)]
            self.warm[rec.id] = Warm(keys, plan.ttl, known=prompt.chain[at] in space.entries)
            self._heat(space, self.warm[rec.id], rec.started)
            super()._look_up(space, rec, prompt, plan)

    def _heat(self, space: Space, warm: Warm, t: float) -> None:
        for key, seg in warm.keys:
            entry = space.entries.get(key)
            if entry is None and not warm.known:
                space.entries[key] = Entry(-1, seg, warm.ttl, t, ready=t)
            elif entry is not None and entry.state(t) != "ok":
                entry.ready = t
                entry.touch(t)

    def _compare(self, space: Space, rec: Record, prompt: Prompt, plan: Plan) -> None:
        """Instead of what changed: where any prefix is cached, a read can end within a block."""
        self.partly = 0.0
        k = plan.read_seg + 1
        if plan.rules.breakpoints or k >= len(prompt):
            return
        earlier = self.following.get(prompt.chain[k - 1]) if k else None
        if earlier is not None and earlier.kind == prompt.segments[k].kind != "param":
            old, new = earlier.data, prompt.segments[k].data
            self.partly = first_difference(old, new)[0] / len(new) * prompt.tokens_of(k)
        for i in range(max(k, 1), len(prompt)):
            self.following[prompt.chain[i - 1]] = prompt.segments[i]

    def _write(self, space: Space, rec: Record, prompt: Prompt, plan: Plan) -> None:
        super()._write(space, rec, prompt, plan)
        if not plan.rules.breakpoints:
            return
        for seg, entry in plan.writes:  # the analyzer leaves this to the bill
            key = prompt.chain[seg]
            if prompt.tokens[seg] < plan.minimum and entry.rid == rec.id and space.entries.get(key) is entry:
                del space.entries[key]


def _writes(prompt: Prompt, plan: Plan) -> dict[int, str]:
    """The breakpoints past the cache read that are far enough into the prompt to be cached."""
    return {
        seg: ttl
        for seg, ttl in prompt.breakpoints.items()
        if seg > plan.read_seg and prompt.tokens[seg] >= plan.minimum
    }


def _claude(prompt: Prompt, plan: Plan) -> Usage:
    """Read to the end of the longest entry, then written to the last 1-hour breakpoint for an hour, and
    from there to the last breakpoint for 5 minutes."""
    writes = _writes(prompt, plan)
    long = max((seg for seg, ttl in writes.items() if ttl == "1h"), default=plan.read_seg)
    end = max((long, *writes))
    read, hour, all_, total = (
        round(prompt.tokens_through(seg)) for seg in (plan.read_seg, long, end, len(prompt) - 1)
    )
    return Usage(input=total - all_, cache_read=read, write_5m=all_ - hour, write_1h=hour - read)


def _gpt56(prompt: Prompt, plan: Plan) -> Usage:
    """The same with 30 minutes and 12 hours. But what comes after the part that is now kept for 12
    hours, and has an entry for 30 minutes, is still read."""
    writes = _writes(prompt, plan)
    long = max((seg for seg, ttl in writes.items() if ttl == "12h"), default=plan.read_seg)
    after = max((seg for seg, _, why in plan.blocked if why == "longer_ttl" and seg > long), default=long)
    end = max((after, *writes))
    read, hours, again, all_, total = (
        round(prompt.tokens_through(seg)) for seg in (plan.read_seg, long, after, end, len(prompt) - 1)
    )
    return Usage(
        input=total - all_,
        cache_read=read + again - hours,
        write_30m=all_ - again,
        write_12h=hours - read,
    )


@dataclass
class Traffic:
    """Requests that share a cache, to be billed in one version after another."""

    sent: Sequence[Sent]
    prices: Prices
    rules: str | None = None  # what --rules asks for
    counted: frozenset[int] = frozenset()  # the requests whose cost counts; the others only fill the cache
    warm: dict[int, Warm] = field(default_factory=dict)
    priced: bool = True  # in dollars; else in tokens

    def __post_init__(self) -> None:
        self.events = events(s.rec for s in self.sent)
        self.by_id = {s.rec.id: s for s in self.sent}
        self.priced = all(self._cost(s, s.usage) is not None for s in self.sent if s.rec.id in self.counted)
        self._pin()
        reads = {s.rec.id: s.read_at for s in self.sent}
        self._run(Replay(self.rules, self.warm, reads), prompts_of(self.sent))

    def _pin(self) -> None:
        """Fit the token counts to the bills of earlier requests, too.

        A request that goes on from another one contains all of its prompt, and the size of that one
        is known. In a conversation without caching, no other bill says where its tokens are.
        """
        ends: dict[bytes, int] = {}
        for s in sorted(self.sent, key=lambda s: (s.rec.started, s.rec.id)):
            if s.usage is None:
                continue
            prompt = s.prompt
            known: dict[int, float] = {i: ends[k] for i, k in enumerate(prompt.chain[:-1]) if k in ends}
            if known:
                known.update((seg, prompt.tokens[seg]) for seg in s.pinned)
                prompt.calibrate(s.usage.prompt, known)
            ends[prompt.chain[-1]] = s.usage.prompt

    def _run(self, replay: Replay, prompts: Mapping[int, Prompt]) -> dict[int, Usage]:
        out = {}
        for _, _, kind, rec in self.events:
            if kind == 0:
                out[rec.id] = replay.send(rec, prompts[rec.id], self.by_id[rec.id].model)
            else:
                replay.first_byte(rec)
        return out

    def bills(self, prompts: Mapping[int, Prompt]) -> dict[int, Usage]:
        """The usage of every request, sent with these prompts."""
        return self._run(Replay(self.rules, self.warm), prompts)

    def _price(self, s: Sent, call: Call, usage: Usage) -> Price | None:
        model, response = call.model or s.finding.model, s.response
        return self.prices.price(model, usage.prompt, response.mode, response.us_only)

    def _cost(self, s: Sent, usage: Usage | None) -> float | None:
        """What the prompts of a request cost, if the first model call had this usage."""
        total = 0.0
        for call in s.response.calls:
            if call.billed:
                spent = usage if usage is not None and call.usage is s.usage else call.usage
                price = self._price(s, call, spent) if self.priced else TOKENS
                if price is None:
                    return None
                total += cost_of(price, replace(spent, output=0))
        return total

    def cost(self, bills: Mapping[int, Usage]) -> float:
        """What the prompts cost, in dollars or, for a model without a price, in tokens to process."""
        return sum(self._cost(self.by_id[rid], bills[rid]) or 0.0 for rid in self.counted)

    def billed(self) -> float:
        """The same, going by the real bills."""
        return self.cost({s.rec.id: s.usage for s in self.sent if s.usage is not None})


def prompts_of(sent: Iterable[Sent]) -> dict[int, Prompt]:
    return {s.rec.id: s.prompt for s in sent}
