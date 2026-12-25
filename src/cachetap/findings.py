"""The verdict on one request: what it read from the cache, what it could have read, and why it did not.

``analyze`` replays the requests, so it knows which cache entries existed when
a request started: the one it should have read, and those that something kept
it from reading.  The bill says how much it did read.  ``judge`` compares the
two, and names the cause of the difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from .diff import Change
from .pricing import Price
from .pricing import cost as cost_of
from .prompt import Prompt
from .rules import LIFETIMES, LOOKBACK, Entry, Rules
from .usage import WRITES, Response, Usage

# Changes that may or may not cost the cache, depending on the model or on where the provider puts them.
SOFT = ("thinking", "format", "settings")


@dataclass
class Plan:
    """What the rules said when the request started."""

    model: str  # the model behind the name in the request, as far as known
    rules: Rules
    minimum: int  # tokens a cached prefix needs
    minimum_known: bool
    ttl: str  # the lifetime the request asks for
    key: str = ""  # its API key
    # The cache as the request found it.
    matches: dict[int, Entry] = field(default_factory=dict)  # entries that are a prefix of the prompt
    read_seg: int = -1  # where the longest one it can read ends
    read_entry: Entry | None = None
    idle: float = 0.0  # seconds since that one was last used
    # Longer ones that it cannot read, and why; those used last come first.
    blocked: list[tuple[int, Entry, str]] = field(default_factory=list)
    # The earlier request that is most like this one.
    ancestor: int | None = None
    since: float = 0.0  # seconds since it started
    shared: int = 0  # leading segments they have in common
    change: Change | None = None
    newest: bool = False  # the change is in the newest message
    lost: tuple[Entry, str] | None = None  # the ancestor's entry beyond the change, and its state
    carried: list[int] = field(default_factory=list)  # what the change moved out of reach (segments)
    switched: tuple[int, str, list[int]] | None = None  # a more similar one on another model
    routing: int = 0  # requests with this prefix in the last minute
    rerouted: tuple[str | None, str | None] | None = None  # the ancestor's prompt_cache_key and this one's
    # What the request does to the cache.
    writes: list[tuple[int, Entry]] = field(default_factory=list)
    owned: list[int] = field(default_factory=list)  # where the entries it writes and reads end
    touched: list[Entry] = field(default_factory=list)
    replaced: dict[bytes, Entry] = field(default_factory=dict)
    # Where it ended, going by the bill.
    read_at: int = -1
    cut: int | None = None  # the breakpoint its write ended on
    # Reasoning that the API says it left out now, and had not for the ancestor: segment and reason.
    withheld: dict[int, str] = field(default_factory=dict)


@dataclass
class Finding:
    rid: int
    started: float
    api: str
    model: str
    rules: str
    status: str  # hit, partial, miss, cold, uncached, error, skipped
    message: str
    usage: Usage | None = None
    cost: float | None = None
    lost: float | None = None  # dollars the cause cost, when prices are known
    lost_tokens: int = 0  # prompt tokens that could have been read and were not
    cause: str | None = None
    fix: str | None = None
    change: Change | None = None
    ancestor: int | None = None
    # Prompt tokens. Where the API ran the model several times (server tools), of the first run.
    expected: int = 0  # the rules said it would read
    possible: int = 0  # it could have read without the cause
    read: int = 0  # it did read; by the rules, when the server does not say
    silent: bool = False  # the server does not say what it read
    ttft: float | None = None
    duration: float | None = None
    notes: list[str] = field(default_factory=list)
    unread: bool = False  # wrote cache entries no later request read
    premium: float = 0.0  # what those writes cost over plain input

    @property
    def read_share(self) -> float | None:
        if self.usage is None or self.usage.prompt == 0:
            return None
        return self.usage.cache_read / self.usage.prompt

    def as_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k not in ("usage", "change")}
        out["usage"] = self.usage.as_dict() if self.usage else None
        out["change"] = None
        if self.change is not None:
            names = ("kind", "path", "region", "detail", "old", "new")
            out["change"] = {name: getattr(self.change, name) for name in names}
        return out


@dataclass
class Candidate:
    """A read that was out of reach, and the one thing that kept the request from it."""

    tokens: int
    cause: str
    seg: int = -1
    entry: Entry | None = None


def ago(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s:02d}s"
    h, rest = divmod(int(seconds), 3600)
    return f"{h}h {rest // 60:02d}m"


def judge(
    out: Finding,
    prompt: Prompt,
    plan: Plan,
    response: Response,
    before: Response | None,
    price: Price | None,
) -> None:
    """Fill in ``out``. ``before`` is the ancestor's response, ``price`` what the model charges."""
    rules = plan.rules
    usage = response.first or Usage()
    out.ancestor, out.change = plan.ancestor, plan.change
    expected = 0
    if plan.read_seg >= 0:
        tokens = prompt.tokens_through(plan.read_seg)
        if not rules.breakpoints and plan.change is not None and plan.read_seg == plan.shared - 1:
            tokens += plan.change.before * prompt.tokens_of(plan.shared)  # a read can end within a block
        # Where entries end on breakpoints, this one passed the minimum when it was written.
        expected = round(tokens) if rules.breakpoints else reported(plan, tokens)
    if out.silent:
        expected = min(expected, usage.prompt)
        usage = replace(usage, cache_read=expected, input=usage.input - expected)
    read = out.read = usage.cache_read
    candidates = _candidates(prompt, plan)
    possible = max([expected, read, *(c.tokens for c in candidates)])
    tol = max(rules.step, 48, 0.04 * possible)
    verdict = _Verdict(out, prompt, plan, usage, price, expected, tol)

    if rules.breakpoints and not prompt.breakpoints:
        if plan.ancestor is not None and plan.since < rules.longest:
            possible = max(possible, reported(plan, prompt.tokens_before(plan.shared)))
        out.expected, out.possible = expected, possible
        verdict.without_breakpoints(possible)
        return
    out.expected, out.possible = expected, possible
    cacheable = prompt.tokens_through(max(prompt.breakpoints)) if rules.breakpoints else usage.prompt
    if rules.vendor and read <= tol and not usage.cache_write and cacheable < plan.minimum:
        verdict.too_short(cacheable)
        return
    # Of the causes that explain the read, the first in order: see ``_candidates``.
    best = next((c for c in candidates if c.tokens >= possible - tol), None)
    # On breakpoint rules, tell by where the read ended.
    short = expected > read + tol and (not rules.breakpoints or plan.read_at < plan.read_seg)
    if read < possible - tol and best is not None and best.tokens > expected + tol:
        verdict.blame(best)
        if short:
            out.notes.append(
                f"the API also read less than the rules allow: {read:,} tokens, not {expected:,}"
            )
    elif not short:
        verdict.hit(before)
    elif response.cleared != (before.cleared if before else 0):
        verdict.blame(Candidate(expected, "context_editing", plan.read_seg, plan.read_entry))
        earlier = f", {before.cleared:,} in #{plan.ancestor}" if before else ""
        out.message = (
            f"context editing: the API first cleared {response.cleared:,} tokens of the history{earlier}, "
            "and the cached prefix ends where it cleared"
        )
    elif plan.withheld and _reached(prompt, plan, min(plan.withheld), read + tol):
        verdict.blame(Candidate(expected, "withheld", plan.read_seg, plan.read_entry))
    elif plan.change is not None and plan.change.kind in SOFT:
        verdict.blame(Candidate(expected, plan.change.kind, plan.read_seg, plan.read_entry))
    elif expected - read <= rules.slack:
        verdict.hit(before)
    else:
        verdict.blame(Candidate(expected, "provider", plan.read_seg, plan.read_entry))


def advice(cause: str, ttl: str) -> str | None:
    """What a user of Claude Code can do about a cause: change settings and habits, not requests."""
    return CLAUDE_CODE.get(f"{cause}/{ttl}") or CLAUDE_CODE.get(cause)


def _reached(prompt: Prompt, plan: Plan, seg: int, read: float) -> bool:
    """Whether the read got as far as it can when something is different from ``seg`` on."""
    if plan.rules.breakpoints:
        return plan.read_at >= max((s for s in plan.matches if s < seg), default=-1)
    return prompt.tokens_before(seg) <= read + plan.rules.slack


def left_out(prompt: Prompt, plan: Plan) -> tuple[str, str]:
    """What the API says about the reasoning it left out, and what helps."""
    first, count = min(plan.withheld), len(plan.withheld)
    path, reason = prompt.segments[first].path, plan.withheld[first]
    why, fix = WITHHELD.get(reason, (f"`{reason}`", ""))
    what = f"the reasoning in `{path}`" if count == 1 else f"{count} reasoning items (from `{path}` on)"
    return f"the API left {what} out of the prompt: {why}", fix


def reported(plan: Plan, tokens: float) -> int:
    """What the bill says for a read of a prefix this long."""
    size, step = round(tokens), plan.rules.step
    if size < max(plan.minimum, 1):
        return 0
    return plan.minimum + (size - plan.minimum) // step * step


def _unmarked_end(prompt: Prompt, plan: Plan) -> int | None:
    """The last block the request shares with its ancestor, if it lacks the breakpoint it needs: the two go
    on differently from there, and are not versions of one conversation."""
    if not plan.rules.breakpoints or (plan.carried and not plan.newest):
        return None
    if plan.change is not None and plan.change.kind == "compaction":  # it is one, and that says what to do
        return None
    end = next((i for i in range(plan.shared - 1, -1, -1) if prompt.segments[i].position), None)
    if end is None or any(end <= b < plan.shared for b in prompt.breakpoints):
        return None
    return end


def _candidates(prompt: Prompt, plan: Plan) -> list[Candidate]:
    """What could have been read but for one thing. When two explain the same read, the first counts."""
    out: list[Candidate] = []

    def add(tokens: float, cause: str, seg: int, entry: Entry | None = None) -> None:
        out.append(Candidate(reported(plan, tokens), cause, seg, entry))

    for seg, entry, why in plan.blocked:
        add(prompt.tokens_through(seg), why, seg, entry)
    change, k = plan.change, plan.shared
    if change is not None:
        head, block = prompt.tokens_before(k), prompt.tokens_of(k)
        lost, state = plan.lost or (None, "")
        end = _unmarked_end(prompt, plan)
        if end is not None or plan.newest:
            # Another question about the same context, not an edit of the earlier request. An entry that
            # ended with what the two have in common would have been read, or could have been kept.
            if state == "ok" or plan.since < LIFETIMES[plan.ttl][0]:
                if end is not None:
                    add(head, "after_breakpoint", end)
                if plan.newest and plan.rules.breakpoints:
                    add(head + change.before * block, "inside_block", k)
            elif end is not None and state == "expired" and plan.since < plan.rules.longest:
                add(head, "expired", end, lost)
        if lost is not None and (plan.carried or change.kind == "compaction"):
            tokens = head + sum(prompt.tokens_of(i) for i in plan.carried)
            if plan.newest and k in plan.carried:  # what is different had to be processed in any case
                tokens -= (1 - change.before - change.after) * block
            add(tokens, change.kind if state == "ok" else state, k, lost)
    if plan.switched is not None:
        rid, _, carried = plan.switched
        add(sum(prompt.tokens_of(i) for i in carried), "model", rid)
    return out


@dataclass
class _Verdict:
    """Puts the verdict on a request into words."""

    out: Finding
    prompt: Prompt
    plan: Plan
    usage: Usage
    price: Price | None
    expected: int
    tol: float

    def without_breakpoints(self, possible: int) -> None:
        out, plan = self.out, self.plan
        cause = "no_cache_control" if plan.rules.vendor == "anthropic" else "no_breakpoint"
        what = {
            "no_cache_control": "no cache_control",
            "no_breakpoint": "explicit caching without a prompt_cache_breakpoint",
        }[cause]
        if self.usage.cache_read > self.tol:
            self.hit(None)
        elif self.usage.cache_write:
            out.status = "cold"
            out.message = (
                f"wrote {self.usage.cache_write:,} tokens to the cache at a breakpoint that is not in the "
                "request: something between cachetap and the API adds one"
            )
        elif possible > self.tol:
            self.blame(Candidate(possible, cause))
            out.message = f"{what}: ≈{possible:,} tokens shared with #{plan.ancestor} were processed again"
        else:
            out.status, out.message = "uncached", f"{what}: nothing was read or written"
            out.fix = FIX[cause]

    def too_short(self, cacheable: float) -> None:
        out, plan = self.out, self.plan
        out.status = "uncached"
        assumed = "" if plan.minimum_known else " (assumed; this model is not in cachetap's table)"
        if plan.rules.name == "openai":
            assumed = " (roughly: it depends on the request's settings)"
        out.message = (
            f"the cacheable prefix is ≈{cacheable:,.0f} tokens; {out.model} caches {plan.minimum:,}+{assumed}"
        )
        out.cause, out.fix = "below_minimum", FIX["below_minimum"]

    def hit(self, before: Response | None) -> None:
        out, plan, usage = self.out, self.plan, self.usage
        read, change = usage.cache_read, plan.change
        if read <= self.tol:
            out.status = "cold"
            if self.expected > self.tol:
                why = "a server caches whole blocks of tokens"
                if plan.rules.vendor == "openai":
                    why = "before GPT-5.6, OpenAI caches a prefix up to a point every 2,048 tokens or so"
                out.message = (
                    f"read nothing of the ≈{self.expected:,} tokens it shares with #{plan.ancestor}: {why}"
                )
            elif usage.cache_write:
                since = "first request with this prefix"
                if plan.ancestor is not None and plan.since > plan.rules.longest:
                    since = f"nothing cached since #{plan.ancestor}, {ago(plan.since)} before"
                out.message = f"{since}: wrote {usage.cache_write:,} tokens to the cache"
            elif plan.rules.breakpoints:
                out.message = "nothing cached yet"
            else:
                out.message = "first request with this prefix"
            return
        out.status = "hit"
        more = read > self.expected + self.tol
        entry = plan.matches.get(plan.read_at) if more else plan.read_entry
        source = f" (#{entry.rid}'s entry)" if entry is not None and entry.rid >= 0 else ""
        if out.silent:
            out.status, out.fix = "skipped", FIX.get(f"silent/{plan.rules.name}", FIX["silent"])
            out.message = f"≈{read:,} tokens may have come from the cache{source}: the server does not say"
            return
        out.message = f"read {read:,} of {usage.prompt:,} prompt tokens from the cache{source}"
        if not more:
            return
        if change is not None and change.kind in SOFT:
            out.notes.append(f"{change.detail}, and the cache was read anyway")
        elif entry is not None:
            if any(late is entry and why == "expired" for _, late, why in plan.blocked):
                out.notes.append("the entry was past its lifetime, and the API still had it")
        elif before is None or len(before.calls) < 2:  # else: the API's own next call wrote it
            out.notes.append(
                f"read {read - self.expected:,} tokens more than cachetap expected: their writer is traffic "
                "cachetap did not see (another client on the same key, or before cachetap started)"
            )

    def blame(self, why: Candidate) -> None:
        out, plan, usage = self.out, self.plan, self.usage
        read = usage.cache_read
        out.cause = why.cause
        out.lost_tokens = max(0, why.tokens - read)
        out.status = "miss" if read <= max(48, 0.1 * why.tokens) else "partial"
        out.lost = self._loss(why.tokens)
        variant = why.entry.ttl if why.cause == "expired" and why.entry else plan.rules.name
        out.fix = FIX.get(f"{why.cause}/{variant}") or FIX.get(why.cause)
        change = plan.change
        if change is not None and why.cause == change.kind:
            out.message, out.fix = f"{change.detail} (compared with #{plan.ancestor})", change.fix
            if self._unbinds(change):
                out.notes.append(
                    "Claude Opus 5.6, Sonnet 5.6 and Fable 5.2 refuse a request like this: the thinking it "
                    "sends back is bound to what came before it"
                )
            return
        words = getattr(self, f"_{why.cause}", None)
        if words is not None:
            words(why)
        lost = plan.lost
        if change is None or lost is None or lost[0] is not why.entry or lost[1] != why.cause:
            return
        end = _unmarked_end(self.prompt, plan)
        if end is not None:
            path = self.prompt.segments[end].path
            out.notes.append(
                f"it takes a cache breakpoint on `{path}` as well, where the part shared with "
                f"#{plan.ancestor} ends"
            )
        else:
            out.notes.append(f"the prompt also changed: {change.detail} (compared with #{plan.ancestor})")
            out.notes.append(change.fix)

    def _unbinds(self, change: Change) -> bool:
        """Whether thinking comes after the change that was there before it."""
        return (
            self.plan.rules.vendor == "anthropic"
            and change.region != "parameters"
            and change.kind not in ("key_order", "compaction", "attribution", "thinking_dropped")
            and any(self.prompt.segments[i].kind.endswith("thinking") for i in self.plan.carried)
        )

    def _loss(self, possible: int) -> float | None:
        """What the request cost more than it would have with ``possible`` tokens read from the cache."""
        usage, plan = self.usage, self.plan
        if self.price is None:
            return None
        read, written, total = usage.cache_read, usage.cache_write, usage.prompt
        possible = min(possible, total)
        if possible <= read:
            return 0.0
        other = Usage(cache_read=possible, output=usage.output)
        if not plan.rules.breakpoints:
            other.input = total - possible
        elif possible <= read + written:
            for name in WRITES:
                setattr(other, name, getattr(usage, name) * (read + written - possible) / written)
            other.input = usage.input
        else:  # it takes a breakpoint further on, which writes the rest
            setattr(other, f"write_{plan.ttl}", total - possible)
        return max(0.0, cost_of(self.price, usage) - cost_of(self.price, other))

    # -- the causes, in words: one method for each, named after it --------------------

    def _writer(self, why: Candidate) -> str:
        return f"#{why.entry.rid}" if why.entry is not None and why.entry.rid >= 0 else "an earlier request"

    def _expired(self, why: Candidate) -> None:
        assert why.entry is not None
        idle = ago(self.out.started - why.entry.used)
        ttl = why.entry.ttl
        if ttl in KEPT:
            self.out.message = (
                f"the prefix {self._writer(why)} cached was last used {idle} before this request; "
                f"OpenAI keeps prefixes {KEPT[ttl]}"
            )
        else:
            self.out.message = (
                f"the entry {self._writer(why)} cached expired: last used {idle} before this request, "
                f"TTL {ttl}"
            )

    def _pending(self, why: Candidate) -> None:
        self.out.message = (
            f"sent while {self._writer(why)} was still processing the same prefix: a cache entry is readable "
            "only once its response starts streaming"
        )

    def _lookback(self, why: Candidate) -> None:
        positions = self.prompt.positions
        gap = min(positions[b] - positions[why.seg] for b in self.prompt.breakpoints if b >= why.seg)
        self.out.message = (
            f"the nearest breakpoint is {gap} blocks after the entry {self._writer(why)} cached; "
            f"the API looks back at most {LOOKBACK}, the breakpoint's own block included"
        )

    def _after_breakpoint(self, why: Candidate) -> None:
        out, prompt, plan = self.out, self.prompt, self.plan
        if why.entry is not None:
            out.message = (
                f"every cache breakpoint comes before the part this request shares with {self._writer(why)}"
            )
            return
        end = prompt.segments[why.seg].path
        differs = prompt.segments[plan.shared].path
        marks = sorted(prompt.breakpoints)
        following = [b for b in marks if b >= plan.shared]
        where = f"the last is on `{prompt.segments[marks[-1]].path}`"
        if following:
            past = f", past `{differs}`" if following[0] > plan.shared else ""
            where = f"the next is on `{prompt.segments[following[0]].path}`{past}, which differs per request"
        out.message = (
            f"shares ≈{why.tokens:,} tokens with #{plan.ancestor} up to `{end}`, but no breakpoint ends "
            f"there: {where}"
        )
        out.fix = f"Put a cache breakpoint on `{end}`, the end of the part the requests share."
        if end == "instructions":
            out.fix = (
                "Send the instructions as a developer message at the start of `input`, with a cache "
                "breakpoint at its end: `instructions` cannot carry one."
            )
        elif not end.endswith("]"):
            out.fix += " It has to be a content block for that: a plain string cannot carry one."
        if plan.change is not None:
            out.notes.append(f"what differs: {plan.change.detail}")
        if plan.lost is not None and plan.lost[1] == "pending":
            out.notes.append(
                f"#{plan.ancestor} was still being processed, too: a cache entry is readable only once its "
                "response starts streaming"
            )

    def _inside_block(self, why: Candidate) -> None:
        out, change = self.out, self.plan.change
        assert change is not None
        out.message = (
            f"`{change.path}` is the same as in #{self.plan.ancestor} for its first {change.offset or 0:,} "
            "characters, but a cache entry can only end where a block ends"
        )
        out.fix = (
            f"Split `{change.path}`: put the part that repeats in a content block of its own, with a cache "
            "breakpoint on it, and what differs in the next one."
        )
        out.notes.append(f"what differs: {change.detail}")

    def _unmarked(self, why: Candidate) -> None:
        end = self.prompt.segments[why.seg].path
        self.out.message = (
            f"the prefix {self._writer(why)} cached ends at `{end}`, where this request has no breakpoint: "
            "from GPT-5.6 on, a read ends at one"
        )

    def _longer_ttl(self, why: Candidate) -> None:
        assert why.entry is not None
        self.out.message = (
            f"the entry {self._writer(why)} cached has a lifetime of {why.entry.ttl}, and this request asks "
            "for a longer one further on: the API writes the whole prefix again"
        )

    def _model(self, why: Candidate) -> None:
        assert self.plan.switched is not None
        rid, model, _ = self.plan.switched
        self.out.message = f"switched from {model} (#{rid}) to {self.out.model}: caches belong to one model"

    def _withheld(self, why: Candidate) -> None:
        self.out.message, self.out.fix = left_out(self.prompt, self.plan)

    def _provider(self, why: Candidate) -> None:
        out, plan = self.out, self.plan
        out.message = (
            f"the API read {self.usage.cache_read:,} tokens where the rules allow {self.expected:,}: "
            f"the entry {self._writer(why)} cached was last used {ago(plan.idle)} ago"
        )
        if why.entry is not None and why.entry.rid >= 0 and why.entry.key != plan.key:
            owner = "organization" if plan.rules.vendor == "openai" else "workspace"
            out.notes.append(f"it was written with a different API key; caches are isolated per {owner}")
        if plan.routing > 15:
            out.notes.append(
                f"{plan.routing} requests shared this prefix in the last minute; above ~15 a minute "
                "OpenAI spreads them over more machines, and some miss"
            )
        if plan.rerouted is not None:
            old, new = plan.rerouted
            out.notes.append(f"prompt_cache_key changed from {old!r} to {new!r}; requests are routed by it")


# How long OpenAI keeps a cached prefix, by the lifetime it was written with.
KEPT = {
    "30m": "for 30 minutes after the last use",
    "12h": "for 12 hours, or 30 minutes after the last read",
    "in_memory": "for 5-10 minutes of inactivity (up to an hour off-peak)",
    "24h": "for about 30 minutes as a rule (up to 24 hours)",
}

# Why OpenAI leaves out reasoning that is sent back, and what helps.
WITHHELD = {
    "prefix_mismatch": (
        "something earlier has changed",
        "Only append to the history: GPT-6.2 and later check that what comes before their reasoning is what "
        "it was, and think again without it.",
    ),
    "end_user_mismatch": (
        "written with another `safety_identifier`",
        "Send the same `safety_identifier` with every request of a conversation, or none.",
    ),
    "model_mismatch": (
        "written by another model",
        "A model reads the reasoning of its own family only, and not that of a more capable one: keep a "
        "conversation on one model.",
    ),
    "organization_mismatch": (
        "written for another organization or user",
        "Send all requests of a conversation with keys of the same organization.",
    ),
    "turn_boundary": (
        "written in an earlier turn",
        "Nothing to fix in the messages: this model reads the reasoning of the current turn only. Where the "
        'model supports it, `"reasoning": {"context": "all_turns"}` keeps the rest.',
    ),
}

FIX = {
    "expired": "Keep requests that share this prefix less than the TTL apart; for 5-60 minute gaps use "
    '"ttl": "1h", or re-send the prompt with max_tokens: 0 shortly before the entry expires.',
    "expired/1h": "Keep requests that share this prefix less than an hour apart, or re-send the prompt with "
    "max_tokens: 0 shortly before the entry expires.",
    "expired/30m": "Keep requests that share this prefix less than 30 minutes apart, or ask for "
    '"ttl": "12h" on the part that is used all day (Responses API).',
    "expired/12h": "Keep requests that share this prefix less than 12 hours apart.",
    "expired/in_memory": "Keep requests that share this prefix closer together. Where the model supports it, "
    'prompt_cache_retention: "24h" keeps it for longer.',
    "expired/24h": "Keep requests that share this prefix closer together.",
    "pending": "Send one request first and wait for its first streamed token before fanning out the rest.",
    "lookback": "Long turns need more breakpoints: put a cache_control marker at least every ~15 blocks.",
    "after_breakpoint": "Put a cache breakpoint at the end of the part this request shares with "
    "earlier ones.",
    "unmarked": "Mark the end of what is to be read again with a prompt_cache_breakpoint, in every request. "
    "Without a marker only the end of a whole message counts, and only in implicit mode.",
    "longer_ttl": "Give the shared prefix the same lifetime in every request.",
    "no_cache_control": 'Add "cache_control": {"type": "ephemeral"} at the top level of the request '
    "(automatic caching), or mark the end of the shared prefix.",
    "no_breakpoint": "Put a prompt_cache_breakpoint at the end of the shared prefix, or leave "
    "prompt_cache_options.mode on implicit.",
    "below_minimum": "Nothing to fix: the prefix is too short to cache. Caching starts once it "
    "passes the minimum.",
    "model": "Caches belong to one model: switching models re-processes the whole prompt. Keep a "
    "conversation on one model; hand cheaper subtasks to a separate conversation.",
    "context_editing": "Clear rarely, and much at a time: raise clear_at_least, so that each clearing is "
    "worth the cache write it causes.",
    "bound": "Send every answer back as it came, build `system` and `tools` once for a conversation, and put "
    "what is new in a message at the end. If that is so: a file sent by URL can have changed, or the tools "
    "of an MCP server.",
    "bound/messages": "Leave what was sent as it is, and put what is new at the end. If the change is meant "
    "(a summary, a shorter tool result), leave out all thinking after it, or let the API do that: "
    '`"block_binding": {"prefix_mismatch_behavior": "drop_block"}` in `thinking` (beta).',
    "provider": "Nothing in the requests explains it. Provider caches are best-effort and per workspace: "
    "check that the requests share a workspace, and watch whether it repeats.",
    "provider/anthropic": "Nothing in the requests explains it. Provider caches are best-effort and per "
    "workspace: check that the requests share a workspace and send the same anthropic-beta headers, and "
    "watch whether it repeats.",
    "provider/auto": "Nothing in the requests explains it: the server may have needed the space, or a load "
    "balancer sent the request to another replica.",
    "silent": "The usage in the responses has no cached tokens. The API reports them: something between it "
    "and cachetap leaves them out.",
    "silent/auto": "The usage in the responses has no cached tokens. vLLM reports them when it is started "
    "with --enable-prompt-tokens-details, SGLang with --enable-cache-report.",
}
TOOLS = (
    "The tools changed in the middle of a session: an MCP server or a plugin came or went. Connect them "
    "before it starts, or let tool search keep their tools out of the cached part (`ENABLE_TOOL_SEARCH`)."
)
CLAUDE_CODE = {
    "expired": "Set `promptCacheTtl` to `1h` in Claude Code's settings (`subagentPromptCacheTtl` for "
    "subagents): it asks for an hour by itself only where a Claude plan pays. Before a long break, /compact "
    "leaves less to process after it.",
    "expired/1h": "An hour is the longest there is. Before a long break, /compact leaves less to process "
    "after it.",
    "model": "Each model has a cache of its own. Choose the model when a session starts; a subagent can use "
    "another one without a cost to the session.",
    "thinking": "Choose the effort when a session starts, and resume it with the same one. In a running "
    "session, Claude Code keeps the cache when the effort of a recent model changes (Opus, Sonnet and "
    "Haiku 5.5, Fable 5.1, and later).",
    "speed": "Fast mode has a cache of its own. Turn it on when a session starts.",
    "pending": "Subagents that start at the same moment each process what they share. To save that, let "
    "Claude start one first and the others once it is running.",
    "tool_added": TOOLS,
    "tool_removed": TOOLS,
    "tool_changed": TOOLS,
    "tools_reordered": TOOLS,
    "compaction": "Expected: a summary replaces the history. Run /compact between two tasks, while the cache "
    "is warm.",
    "bound": "Claude Code sends every answer back as it came. Update it, and look for something between it "
    "and the API that changes requests.",
}
