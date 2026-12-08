"""Replays the recorded requests against the providers' caching rules.

For every request cachetap works out three numbers: what the provider
reported reading from the cache, what the caching rules say it could read
given the requests before it, and what it could have read had nothing
changed.  The gaps between them are the findings: a prefix that changed (and
how), an entry that expired, a request sent before the entry was readable, a
breakpoint out of lookback range, or, when the rules and the bill disagree,
the provider.

The simulation is event-driven: a request's cache entries are created when
it starts, become readable when its response starts streaming (the Claude
API rule), and are reconciled with what the bill says when it finishes.  The
proxy feeds it live; ``replay`` feeds it the same events from the recording,
in the same order, so the live line and the report agree.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from .diff import Change, compare
from .pricing import Prices, anthropic_minimum, normalize
from .pricing import cost as cost_of
from .prompt import LOOKBACK, Prompt, common_prefix, parse_prompt
from .store import Record
from .usage import Response, Usage, parse_response

INF = math.inf
APIS = ("anthropic", "openai-chat", "openai-responses")
TTL = {"5m": 300.0, "1h": 3600.0}


@dataclass(frozen=True)
class Rules:
    name: str
    breakpoints: bool  # entries exist only where cache_control puts them
    lookback: int | None  # positions a breakpoint walks back
    minimum: int | None  # tokens; None: depends on the model
    step: int  # reads come in multiples of this, above the minimum
    ttl: float  # how long an unused entry is sure to last


ANTHROPIC = Rules("anthropic", True, LOOKBACK, None, 1, 300.0)
OPENAI = Rules("openai", False, None, 1024, 128, 300.0)
AUTO = Rules("auto", False, None, 0, 1, INF)
RULES = {r.name: r for r in (ANTHROPIC, OPENAI, AUTO)}


def rules_for(api: str, upstream: str, model: str = "", override: str | None = None) -> Rules:
    """The caching rules a request is held to.

    Claude's for the Messages API on api.anthropic.com, and for Claude models wherever they are
    served: a gateway such as LiteLLM or a company proxy forwards to the same cache. OpenAI's for
    api.openai.com and Azure OpenAI, and for OpenAI's own models behind a gateway. Plain prefix
    caching for the rest: vLLM, SGLang, llama.cpp, DeepSeek, open-weights models (gpt-oss
    included), and the Anthropic-compatible endpoints other vendors serve their models on.
    """
    if override:
        return RULES[override]
    host = (urlsplit(upstream).hostname or "").lower()
    name = normalize(model)
    if api == "anthropic":
        claude = host == "anthropic.com" or host.endswith(".anthropic.com") or name.startswith("claude")
        return ANTHROPIC if claude else AUTO
    if host == "api.openai.com" or host.endswith(".openai.azure.com"):
        return OPENAI
    if re.match(r"(?:gpt-|chatgpt-|o[134](?:-|$))", name) and not name.startswith("gpt-oss"):
        return OPENAI
    return AUTO


_MESSAGE = re.compile(r"(?:messages|input)\[(\d+)\]")


def _message_index(path: str) -> int | None:
    match = _MESSAGE.match(path)
    return int(match.group(1)) if match else None


def _last_message(prompt: Prompt) -> int | None:
    for segment in reversed(prompt.segments):
        index = _message_index(segment.path)
        if index is not None:
            return index
    return None


def _varying_suffix(old: Prompt, new: Prompt, shared: int) -> bool:
    """Whether two prompts differ only from inside their newest message, the same message in both.

    That is one question asked after the same context, not a history that was edited: an agent loop
    appends messages, so the newest message of one request is never the newest of the next.
    """
    if shared >= len(new) or shared >= len(old):
        return False
    index = _message_index(new.segments[shared].path)
    return index is not None and index == _last_message(new) == _last_message(old)


@dataclass(eq=False)
class Entry:
    rid: int  # the request that wrote it; -1 when cachetap did not see the writer
    seg: int  # its last segment, in the writer's prompt
    ttl: float
    touched: float  # start of the last request that wrote or read it
    ready: float | None = None  # when it became readable
    reads: int = 0


@dataclass
class Space:
    """Cache state for one upstream."""

    entries: dict[bytes, Entry] = field(default_factory=dict)
    index: dict[bytes, int] = field(default_factory=dict)  # prefix hash -> latest request with that prefix
    holders: dict[bytes, deque[int]] = field(default_factory=dict)  # segment hash -> recent requests with it
    recent: deque[int] = field(default_factory=lambda: deque(maxlen=12))
    routing: deque[tuple[float, Any]] = field(default_factory=deque)


@dataclass
class Candidate:
    """A read the request could have made but for ``cause``."""

    tokens: int
    cause: str
    seg: int
    entry: Entry | None


@dataclass
class Plan:
    """What the rules said when the request started."""

    rules: Rules
    minimum: int
    minimum_known: bool
    fast: bool = False
    ttl: str = "5m"
    ancestor: int | None = None  # the earlier request most like this one
    shared: int = 0  # leading segments shared with it
    change: Change | None = None
    switched_from: int | None = None
    read_seg: int = -1
    read_entry: Entry | None = None
    blocked: tuple[int, Entry, str] | None = None  # the longest matching entry it could not read, and why
    lost: tuple[int, Entry, str] | None = None  # the ancestor's entry the change put out of reach
    suffix: bool = False  # the change is in the newest message, which the ancestor's breakpoint followed
    writes: list[tuple[int, bytes, Entry]] = field(default_factory=list)
    matches: list[int] = field(default_factory=list)  # segments with an entry in the cache, readable or not
    routing: int = 0
    cut: int | None = None  # the breakpoint the provider's write ended on
    read_at: int = -1  # the segment the provider's read ended on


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
    expected: int = 0  # tokens the rules said it would read
    possible: int = 0  # tokens it could have read without the cause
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
        out = {
            k: v for k, v in self.__dict__.items() if k not in ("usage", "change") and not k.startswith("_")
        }
        out["usage"] = self.usage.as_dict() if self.usage else None
        out["change"] = None
        if self.change is not None:
            out["change"] = {
                "kind": self.change.kind,
                "path": self.change.path,
                "region": self.change.region,
                "detail": self.change.detail,
                "old": self.change.old,
                "new": self.change.new,
            }
        return out


def ago(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s:02d}s"
    h, rest = divmod(int(seconds), 3600)
    return f"{h}h {rest // 60:02d}m"


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return None


class Analyzer:
    def __init__(self, prices: Prices | None = None, rules: str | None = None) -> None:
        self.prices = prices or Prices()
        self.override = rules
        self.spaces: dict[str, Space] = defaultdict(Space)
        self.records: dict[int, Record] = {}
        self.prompts: dict[int, Prompt] = {}
        self.plans: dict[int, Plan] = {}
        self.responses: dict[int, Response] = {}
        self.owned: dict[int, list[tuple[int, bytes]]] = {}  # entries each request wrote or read
        self.findings: dict[int, Finding] = {}
        self.last_time = 0.0

    # -- events -------------------------------------------------------------

    def begin(self, rec: Record) -> None:
        self.records[rec.id] = rec
        self.last_time = max(self.last_time, rec.started)
        if rec.api not in APIS:
            return
        body = _json(rec.request)
        prompt = parse_prompt(rec.api, body)
        if prompt is None:
            return
        self.prompts[rec.id] = prompt
        if prompt.hidden_prefix:
            return
        rules = rules_for(rec.api, rec.upstream, prompt.model, self.override)
        minimum, known = anthropic_minimum(prompt.model) if rules.minimum is None else (rules.minimum, True)
        plan = Plan(rules, minimum, known)
        plan.fast = isinstance(body, dict) and body.get("speed") == "fast"
        if prompt.breakpoints and all(ttl == "1h" for ttl in prompt.breakpoints.values()):
            plan.ttl = "1h"
        self.plans[rec.id] = plan
        space = self.spaces[rec.upstream]
        t = rec.started

        self._find_ancestor(space, prompt, plan)
        best, blocked = -1, None
        for j, key in enumerate(prompt.chain):
            entry = space.entries.get(key)
            if entry is None:
                continue
            plan.matches.append(j)
            status = self._status(rules, prompt, j, entry, t)
            if status == "ok":
                if j > best:
                    best, plan.read_entry = j, entry
            elif blocked is None or j > blocked[0]:
                blocked = (j, entry, status)
        plan.read_seg = best
        if blocked is not None and blocked[0] > best:
            plan.blocked = blocked

        if plan.ancestor is not None and plan.change is not None:
            limit = len(prompt) - 1
            if rules.breakpoints:
                limit = min(limit, prompt.last_breakpoint if prompt.last_breakpoint is not None else -1)
            beyond = [
                (seg, key) for seg, key in self.owned.get(plan.ancestor, []) if plan.shared <= seg <= limit
            ]
            if beyond:
                seg, key = max(beyond)
                entry = space.entries.get(key)
                if entry is not None:
                    plan.lost = (seg, entry, self._status(rules, prompt, seg, entry, t))
            plan.suffix = rules.breakpoints and _varying_suffix(
                self.prompts[plan.ancestor], prompt, plan.shared
            )

        if rules.name == "openai":
            route = (prompt.chain[self._segment_at(prompt, 256)], prompt.cache_key)
            while space.routing and space.routing[0][0] < t - 60:
                space.routing.popleft()
            plan.routing = 1 + sum(1 for _, r in space.routing if r == route)
            space.routing.append((t, route))

        self._write(space, rec, prompt, plan)
        for key in prompt.chain:
            space.index[key] = rec.id
        for h in set(prompt.hashes):
            space.holders.setdefault(h, deque(maxlen=12)).append(rec.id)
        space.recent.append(rec.id)

    def first_byte(self, rec: Record) -> None:
        self.records[rec.id] = rec
        if rec.first_byte is None or (rec.status or 0) >= 400:
            return
        plan = self.plans.get(rec.id)
        for _, _, entry in plan.writes if plan else []:
            if entry.rid == rec.id and entry.ready is None:
                entry.ready = rec.first_byte

    def finish(self, rec: Record) -> Finding:
        self.records[rec.id] = rec
        self.last_time = max(self.last_time, rec.finished or rec.started)
        prompt, plan = self.prompts.get(rec.id), self.plans.get(rec.id)
        base = Finding(
            rec.id, rec.started, rec.api, rec.model, plan.rules.name if plan else "", "skipped", ""
        )
        base.ttft, base.duration = rec.ttft, rec.duration
        self.findings[rec.id] = base
        if rec.api not in APIS:
            base.message = f"{rec.method} {rec.path}: not a generation request"
            return base
        response = parse_response(rec.api, rec.response, rec.content_type, plan.ttl if plan else "5m")
        self.responses[rec.id] = response
        base.model = response.model or rec.model
        if rec.status is None or rec.status >= 400:
            self._discard(rec.id)
            base.status = "error"
            base.message = rec.error or response.error or f"HTTP {rec.status}"
            return base
        if response.usage is None:
            base.message = response.error or rec.error or "the response reported no usage"
            if rec.api == "openai-chat" and rec.stream and not rec.injected:
                base.message = (
                    "streamed without usage (no stream_options.include_usage, and the upstream refused it)"
                )
            return base
        usage = base.usage = response.usage
        base.cost = self.prices.cost(base.model, usage, plan.fast if plan else False)
        if prompt is None or plan is None:
            base.status = "skipped"
            base.message = (
                "continues a server-side conversation (previous_response_id): only the new input is visible"
                if prompt is not None and prompt.hidden_prefix
                else "request body is not a prompt cachetap can read"
            )
            return base
        self._fit(prompt, plan, usage)
        self._explain(rec, prompt, plan, usage, base)
        self._reconcile(rec, prompt, plan, usage, base)
        return base

    def close(self) -> list[Finding]:
        """Mark requests whose cache writes nobody read, once their entries have expired."""
        for rid, finding in self.findings.items():
            plan = self.plans.get(rid)
            if (
                plan is None
                or finding.usage is None
                or finding.usage.cache_write == 0
                or not plan.rules.breakpoints
            ):
                continue
            mine = [e for _, _, e in plan.writes if e.rid == rid]
            if (
                not mine
                or any(e.reads for e in mine)
                or any(e.touched + e.ttl > self.last_time for e in mine)
            ):
                continue
            finding.unread = True
            price = self.prices.price(finding.model, finding.usage.prompt, plan.fast)
            if price is not None:
                finding.premium = (
                    finding.usage.write_5m * (price.write_5m - price.input)
                    + finding.usage.write_1h * (price.write_1h - price.input)
                ) / 1e6
        return [self.findings[r] for r in sorted(self.findings)]

    def replay(self, records: Iterable[Record]) -> list[Finding]:
        events = []
        for r in records:
            events.append((r.started, 0, r.id, r))
            if r.first_byte is not None:
                events.append((r.first_byte, 1, r.id, r))
            events.append((max(r.finished or r.started, r.first_byte or r.started), 2, r.id, r))
        # Recordings from cachetap's proxy never tie. In one that does, the earlier request's
        # events go first: an agent loop sends its next request once the last one is done.
        events.sort(key=lambda e: (e[0], e[2], e[1]))
        for _, kind, _, r in events:
            if kind == 0:
                self.begin(r)
            elif kind == 1:
                self.first_byte(r)
            else:
                self.finish(r)
        return self.close()

    # -- the rules ---------------------------------------------------------

    def _status(self, rules: Rules, prompt: Prompt, j: int, entry: Entry, t: float) -> str:
        if entry.ready is None or entry.ready > t:
            return "pending"
        if entry.touched + entry.ttl <= t:
            return "expired"
        if rules.breakpoints:
            after = [b for b in prompt.breakpoints if b >= j]
            if not after:
                return "after_breakpoint"
            if rules.lookback is not None and all(
                prompt.positions[b] - prompt.positions[j] > rules.lookback for b in after
            ):
                return "lookback"
        return "ok"

    def _segment_at(self, prompt: Prompt, tokens: float) -> int:
        for j, cumulative in enumerate(prompt.tokens):
            if cumulative >= tokens:
                return j
        return len(prompt) - 1

    def _find_ancestor(self, space: Space, prompt: Prompt, plan: Plan) -> None:
        candidates: set[int] = set(space.recent)
        found = 0
        for h in reversed(prompt.hashes[-400:]):
            holders = space.holders.get(h)
            if holders:
                candidates.update(holders)
                found += 1
                if found == 2:
                    break
        lo, hi = 0, len(prompt)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if prompt.chain[mid - 1] in space.index:
                lo = mid
            else:
                hi = mid - 1
        if lo:
            candidates.add(space.index[prompt.chain[lo - 1]])
        size = sum(len(s.data) for s in prompt.segments) or 1
        same: tuple[int, int] | None = None
        other: tuple[int, int] | None = None
        for rid in candidates:
            them = self.prompts.get(rid)
            if them is None or them.hidden_prefix:
                continue
            score = sum(
                len(s.data)
                for s, h in zip(prompt.segments, prompt.hashes, strict=True)
                if them.by_path.get(s.path) == h
            )
            if them.chain[0] == prompt.chain[0]:
                same = max(same, (score, rid)) if same else (score, rid)
            else:
                other = max(other, (score, rid)) if other else (score, rid)
        if same is not None:
            plan.ancestor = same[1]
            them = self.prompts[same[1]]
            plan.shared = common_prefix(them, prompt)
            if plan.shared < len(them) and plan.shared < len(prompt):
                plan.change = compare(them, prompt, plan.shared)
        if other is not None and other[0] > 0.5 * size and (same is None or other[0] > 1.5 * same[0]):
            plan.switched_from = other[1]

    def _write(self, space: Space, rec: Record, prompt: Prompt, plan: Plan) -> None:
        t, rules = rec.started, plan.rules
        owned: list[tuple[int, bytes]] = []
        if plan.read_entry is not None:
            plan.read_entry.touched = t
            plan.read_entry.reads += 1
            owned.append((plan.read_seg, prompt.chain[plan.read_seg]))
        if rules.breakpoints:
            for b in sorted(prompt.breakpoints):
                entry = space.entries.get(prompt.chain[b])
                if (
                    b < plan.read_seg
                    and entry is not None
                    and self._status(rules, prompt, b, entry, t) == "ok"
                ):
                    entry.touched = t
            targets = [
                (b, TTL.get(ttl, 300.0)) for b, ttl in sorted(prompt.breakpoints.items()) if b > plan.read_seg
            ]
        else:
            ttl = 86400.0 if prompt.retention == "24h" else rules.ttl
            for j in range(plan.read_seg + 1):
                entry = space.entries.get(prompt.chain[j])
                if entry is not None:
                    entry.touched = t
            targets = [(j, ttl) for j in range(plan.read_seg + 1, len(prompt))]
        for seg, ttl in targets:
            key = prompt.chain[seg]
            entry = space.entries.get(key)
            if entry is None or self._status(rules, prompt, seg, entry, t) != "pending":
                entry = Entry(rec.id, seg, ttl, t)
                space.entries[key] = entry
            plan.writes.append((seg, key, entry))
            owned.append((seg, key))
        self.owned[rec.id] = owned

    def _discard(self, rid: int) -> None:
        """Forget the entries a failed request would have written."""
        plan = self.plans.get(rid)
        if plan is None:
            return
        space = self.spaces[self.records[rid].upstream]
        for _, key, entry in plan.writes:
            if entry.rid == rid and space.entries.get(key) is entry:
                del space.entries[key]
        plan.writes = []
        self.owned[rid] = [(s, k) for s, k in self.owned.get(rid, []) if k in space.entries]

    def _fit(self, prompt: Prompt, plan: Plan, usage: Usage) -> None:
        """Calibrate the token estimate on the bill, and find where the provider's read ended.

        On the Claude API a read ends on an entry and a write on a breakpoint,
        so both are segment boundaries: pin the estimate to them and compare
        reads segment by segment, not by tolerances.
        """
        read, end = usage.cache_read, usage.cache_read + usage.cache_write
        prompt.estimate(usage.prompt)
        anchors: dict[int, float] = {}
        if plan.rules.breakpoints and prompt.breakpoints and end > 0:
            plan.cut = prompt.nearest(end, prompt.breakpoints)
            anchors[plan.cut] = end
            prompt.calibrate(usage.prompt, anchors)
            if read > 0:
                among = {j for j in set(plan.matches) | set(prompt.breakpoints) if j <= plan.cut}
                plan.read_at = prompt.nearest(read, among) if among else -1
                if plan.read_at >= 0:
                    anchors[plan.read_at] = read
        elif read > 0:
            plan.read_at = prompt.nearest(read, range(len(prompt)))
        prompt.calibrate(usage.prompt, anchors)

    def _readable(self, plan: Plan, tokens: float) -> int:
        """Tokens a read of a ``tokens``-long prefix would report, under the rules."""
        if tokens < max(plan.minimum, 1):
            return 0
        if plan.rules.step > 1:
            return int(plan.minimum + (tokens - plan.minimum) // plan.rules.step * plan.rules.step)
        return int(tokens)

    def _tokens(self, rid: int, seg: int) -> float:
        return self.prompts[rid].tokens_through(seg)

    # -- explanations -------------------------------------------------------

    def _explain(self, rec: Record, prompt: Prompt, plan: Plan, usage: Usage, out: Finding) -> None:
        rules = plan.rules
        read, total = usage.cache_read, usage.prompt
        out.ancestor = plan.ancestor
        out.change = plan.change
        cap = float(total)
        if rules.breakpoints:
            last = prompt.last_breakpoint
            cap = prompt.tokens_through(last) if last is not None else 0.0
        if plan.read_seg < 0:
            expected = 0
        elif rules.breakpoints:  # the entry exists, so it passed the minimum when it was written
            expected = int(prompt.tokens_through(plan.read_seg))
        else:
            expected = self._readable(plan, prompt.tokens_through(plan.read_seg))
        candidates: list[Candidate] = []
        if plan.suffix and plan.shared > 0:
            # The requests differ in their newest message: one question after the same context. The
            # ancestor's entry ends after its own question and was never readable here; what could have
            # been read is the shared part, given a breakpoint at its end.
            tokens = self._readable(plan, min(prompt.tokens_through(plan.shared - 1), cap))
            candidates.append(Candidate(tokens, "after_breakpoint", plan.shared - 1, None))
        elif plan.lost is not None and plan.change is not None and plan.ancestor is not None:
            seg, entry, status = plan.lost
            tokens = self._readable(plan, min(self._tokens(plan.ancestor, seg), cap))
            candidates.append(Candidate(tokens, plan.change.kind if status == "ok" else status, seg, entry))
        if plan.blocked is not None:
            seg, entry, status = plan.blocked
            tokens = self._readable(plan, min(prompt.tokens_through(seg), cap))
            candidates.append(Candidate(tokens, status, seg, entry))
        if plan.switched_from is not None:
            other = self.prompts[plan.switched_from]
            segs = [s for s, _ in self.owned.get(plan.switched_from, []) if s < len(prompt)]
            if segs:
                tokens = self._readable(plan, min(other.tokens_through(max(segs)), cap))
                candidates.append(Candidate(tokens, "model", max(segs), None))
        possible = max([expected, read] + [c.tokens for c in candidates])
        tol = max(rules.step, 48, 0.04 * possible)
        out.expected, out.possible = int(expected), int(possible)

        if rules.breakpoints and not prompt.breakpoints:
            shared_tokens = prompt.tokens_through(plan.shared - 1) if plan.ancestor is not None else 0.0
            out.possible = possible = max(possible, self._readable(plan, shared_tokens))
            if read > tol:
                self._hit(out, plan, read, expected, tol)
            elif possible > tol:
                self._cause(out, plan, rec, prompt, Candidate(possible, "no_cache_control", -1, None), usage)
            else:
                out.status, out.message = "uncached", "no cache_control: nothing was read or written"
                out.fix = FIX["no_cache_control"]
            return
        if (
            read <= tol
            and usage.cache_write == 0
            and (
                (rules.breakpoints and cap < plan.minimum)
                or (rules.name == "openai" and total < plan.minimum)
            )
        ):
            out.status = "uncached"
            size = cap if rules.breakpoints else total
            assumed = "" if plan.minimum_known else " (assumed; this model is not in cachetap's table)"
            out.message = (
                f"the cacheable prefix is ≈{size:,.0f} tokens; {out.model} caches {plan.minimum:,}+{assumed}"
            )
            out.cause, out.fix = "below_minimum", FIX["below_minimum"]
            return
        if read >= possible - tol:
            self._hit(out, plan, read, expected, tol)
            return
        short = expected > read + tol
        if rules.breakpoints:  # reads end on entries: compare where, not how much
            short = short and plan.read_at < plan.read_seg
        if short or not candidates:
            self._cause(
                out, plan, rec, prompt, Candidate(possible, "provider", plan.read_seg, plan.read_entry), usage
            )
            return
        best = max(candidates, key=lambda c: c.tokens)
        self._cause(out, plan, rec, prompt, best, usage)

    def _hit(self, out: Finding, plan: Plan, read: int, expected: int, tol: float) -> None:
        usage = out.usage
        assert usage is not None
        if read <= tol:
            out.status = "cold"
            if usage.cache_write:
                out.message = (
                    f"first request with this prefix: wrote {usage.cache_write:,} tokens to the cache"
                )
            elif plan.rules.breakpoints:
                out.message = "nothing cached yet"
            else:
                out.message = "first request with this prefix"
            return
        out.status = "hit"
        writer = plan.read_entry.rid if plan.read_entry is not None else None
        source = f" (#{writer}'s entry)" if writer is not None and writer >= 0 else ""
        out.message = f"read {read:,} of {usage.prompt:,} prompt tokens from the cache{source}"
        if read > expected + tol:
            out.notes.append(
                f"read {read - expected:,} tokens more than cachetap expected: their writer is traffic "
                "cachetap did not see (another client on the same key, or before cachetap started)"
            )

    def _cause(
        self, out: Finding, plan: Plan, rec: Record, prompt: Prompt, why: Candidate, usage: Usage
    ) -> None:
        read, cause = usage.cache_read, why.cause
        possible = max(why.tokens, out.expected)
        out.cause = cause
        out.lost_tokens = max(0, possible - read)
        out.status = "miss" if read <= max(48, 0.1 * possible) else "partial"
        out.lost = self._loss(out.model, plan, usage, possible, cause)
        t = rec.started
        change = plan.change
        if change is not None and cause == change.kind:
            out.message = f"{change.detail} (compared with #{plan.ancestor})"
            out.fix = change.fix
        elif cause in ("expired", "pending", "lookback", "after_breakpoint") and why.entry is not None:
            seg, entry = why.seg, why.entry
            writer = f"#{entry.rid}" if entry.rid >= 0 else "an earlier request"
            if cause == "expired":
                idle = t - entry.touched
                limit = ago(entry.ttl)
                if plan.rules.name == "openai":
                    out.message = (
                        f"the prefix {writer} cached was idle for {ago(idle)}; OpenAI keeps cached prefixes "
                        "for 5-10 minutes of inactivity (up to an hour off-peak)"
                    )
                else:
                    out.message = (
                        f"the entry {writer} cached expired: last used {ago(idle)} before this request, "
                        f"TTL {limit}"
                    )
            elif cause == "pending":
                out.message = (
                    f"sent while {writer} was still processing the same prefix: a cache entry is readable "
                    "only once its response starts streaming"
                )
            elif cause == "lookback":
                gap = min(
                    (prompt.positions[b] - prompt.positions[seg] for b in prompt.breakpoints if b >= seg),
                    default=0,
                )
                out.message = (
                    f"the nearest breakpoint is {gap} blocks after the entry {writer} cached; "
                    f"the API looks back at most {LOOKBACK}"
                )
            else:
                out.message = (
                    f"every cache breakpoint comes before the part this request shares with {writer}"
                )
            out.fix = FIX[cause]
            if change is not None and plan.lost is not None and plan.lost[1] is entry:
                out.notes.append(f"the prompt also changed: {change.detail} (compared with #{plan.ancestor})")
                out.notes.append(change.fix)
        elif cause == "after_breakpoint":
            end = prompt.segments[why.seg].path
            differs = prompt.segments[min(why.seg + 1, len(prompt) - 1)].path
            later = [b for b in prompt.breakpoints if b > why.seg]
            where = f"the next is on `{prompt.segments[min(later)].path}`, " if later else ""
            out.message = (
                f"shares ≈{possible:,} tokens with #{plan.ancestor} up to `{end}`, but no breakpoint ends "
                f"there: {where}past `{differs}`, which differs per request"
            )
            out.fix = f"Put a cache breakpoint on `{end}`, the end of the part the requests share."
            if change is not None:
                out.notes.append(f"what differs: {change.detail}")
        elif cause == "model":
            other = self.records[plan.switched_from] if plan.switched_from is not None else None
            before = other.model if other else "another model"
            out.message = (
                f"switched from {before} (#{plan.switched_from}) to {out.model}: caches belong to one model"
            )
            out.fix = FIX["model"]
        elif cause == "no_cache_control":
            out.message = (
                f"no cache_control: ≈{possible:,} tokens shared with #{plan.ancestor} were processed again"
            )
            out.fix = FIX["no_cache_control"]
        else:
            out.cause = "provider"
            promised = plan.read_entry
            if promised is not None:
                writer = f"#{promised.rid}" if promised.rid >= 0 else "an earlier request"
                age = ago(t - promised.touched)
                out.message = (
                    f"the API read {read:,} tokens where the rules allow {out.expected:,}: "
                    f"the entry {writer} cached was last used {age} ago"
                )
                other = self.records.get(promised.rid)
                if other is not None and other.key != rec.key:
                    out.notes.append(
                        "it was written with a different API key; caches are isolated per workspace"
                    )
            else:
                out.message = f"the API read {read:,} tokens; nothing cachetap saw explains the rest"
            if plan.rules.name == "openai":
                if plan.routing > 15:
                    out.notes.append(
                        f"{plan.routing} requests shared this prefix in the last minute; above ~15 a minute "
                        "OpenAI spreads them over more machines, and some miss"
                    )
                ancestor = self.prompts.get(plan.ancestor) if plan.ancestor is not None else None
                if ancestor is not None and ancestor.cache_key != prompt.cache_key:
                    out.notes.append(
                        f"prompt_cache_key changed from {ancestor.cache_key!r} to {prompt.cache_key!r}; "
                        "requests are routed by it"
                    )
            out.fix = FIX["provider"]

    def _loss(self, model: str, plan: Plan, usage: Usage, possible: int, cause: str) -> float | None:
        price = self.prices.price(model, usage.prompt, plan.fast)
        if price is None:
            return None
        read, total = usage.cache_read, usage.prompt
        if possible <= read:
            return 0.0
        if plan.rules.breakpoints:
            cached_end = read + usage.cache_write
            if cause == "no_cache_control" or cached_end == 0:
                new_read = min(possible, total)
                write, uncached = total - new_read, 0
            else:
                new_read = min(possible, cached_end)
                write, uncached = cached_end - new_read, usage.input
            share_1h = usage.write_1h / usage.cache_write if usage.cache_write else float(plan.ttl == "1h")
            other = Usage(
                input=uncached,
                cache_read=new_read,
                write_5m=round(write * (1 - share_1h)),
                write_1h=round(write * share_1h),
                output=usage.output,
            )
        else:
            new_read = min(possible, total)
            other = Usage(input=total - new_read, cache_read=new_read, output=usage.output)
        return max(0.0, cost_of(price, usage) - cost_of(price, other))

    # -- keeping the simulation honest ----------------------------------------

    def _reconcile(self, rec: Record, prompt: Prompt, plan: Plan, usage: Usage, finding: Finding) -> None:
        """Make the simulated cache agree with what the bill says happened."""
        space = self.spaces[rec.upstream]
        rules = plan.rules
        read = usage.cache_read
        tol = max(rules.step, 48, 0.04 * max(read, 1))
        if rules.breakpoints:
            read_at = plan.read_at
        elif read <= tol:
            read_at = -1
        elif abs(read - finding.expected) <= tol:
            read_at = plan.read_seg
        else:
            read_at = plan.read_at
        if read_at < plan.read_seg and plan.read_entry is not None:  # the promised entry was not there
            key = prompt.chain[plan.read_seg]
            if space.entries.get(key) is plan.read_entry:
                del space.entries[key]
        if read_at > plan.read_seg:  # read an entry cachetap did not see being written
            key = prompt.chain[read_at]
            if key not in space.entries:
                ttl = INF if rules.ttl == INF else (86400.0 if prompt.retention == "24h" else rules.ttl)
                space.entries[key] = Entry(-1, read_at, ttl, rec.started, rec.started, 1)
                self.owned.setdefault(rec.id, []).append((read_at, key))
        if not rules.breakpoints:
            return
        ready = rec.first_byte if rec.first_byte is not None else rec.finished
        written: set[int] = set()
        if usage.cache_write and plan.cut is not None:
            written = {b for b in prompt.breakpoints if read_at < b <= plan.cut}
        kept = []
        for seg, key, entry in plan.writes:
            if seg in written or entry.rid != rec.id:
                kept.append((seg, key, entry))
            elif space.entries.get(key) is entry:
                del space.entries[key]
        have = {seg for seg, _, _ in kept}
        for b in sorted(written - have):
            key = prompt.chain[b]
            entry = Entry(rec.id, b, TTL.get(prompt.breakpoints[b], 300.0), rec.started, ready)
            space.entries[key] = entry
            kept.append((b, key, entry))
        plan.writes = kept
        owned = [(s, k) for s, k in self.owned.get(rec.id, []) if k in space.entries]
        owned += [(s, k) for s, k, _ in kept if (s, k) not in owned]
        self.owned[rec.id] = owned


FIX = {
    "expired": "Keep requests that share this prefix less than the TTL apart; for 5-60 minute gaps use "
    '"ttl": "1h", or re-send the prompt with max_tokens: 0 shortly before the entry expires.',
    "pending": "Send one request first and wait for its first streamed token before fanning out the rest.",
    "lookback": "Long turns need more breakpoints: put a cache_control marker at least every ~15 blocks.",
    "after_breakpoint": "Put a cache breakpoint at the end of the part this request shares with "
    "earlier ones.",
    "no_cache_control": 'Add "cache_control": {"type": "ephemeral"} at the top level of the request '
    "(automatic caching), or mark the end of the shared prefix.",
    "below_minimum": "Nothing to fix: the prefix is too short to cache. Caching starts once it "
    "passes the minimum.",
    "model": "Caches belong to one model: switching models re-processes the whole prompt. Keep a "
    "conversation on one model; hand cheaper subtasks to a separate conversation.",
    "provider": "Nothing in the requests explains it. Provider caches are best-effort and per workspace: "
    "check that the requests share a workspace, and watch whether it repeats.",
}
