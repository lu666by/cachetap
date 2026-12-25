"""What to change so that the recorded requests would have cost less, and how much less.

The requests are taken by upstream and model.  For each group ``propose`` replays them as they were
first, to see if the rules arrive at the real bill.  Then it tries the repairs that ``repair`` finds,
together with the ways that ``placement`` knows to place breakpoints and to choose lifetimes.  Each
version is made by editing the requests, and priced by replaying them (``forecast``).  A step that
saves less than 1% is left out, and nothing is proposed that the replay says would cost more.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

from .analyze import APIS, Analyzer
from .forecast import Sent, Traffic, sent
from .placement import (
    RECORDED,
    Caching,
    describe,
    legal,
    lifetimes,
    mark,
    marked,
    options,
    places,
    remark,
)
from .pricing import anthropic_minimum
from .prompt import Prompt, claude_code, message_index, parse_prompt
from .repair import Repair, Shared, find, look, shown
from .report import Group, summarize
from .rules import LIFETIMES, LOOKBACK, SPOKEN, rules_for
from .store import Record
from .usage import Response, Usage

WORTH = 0.01  # of the bill: what a step has to save
SAME = 0.005  # of the bill: a difference that does not count
PLACES = 3  # that stay where they are, to try a breakpoint on


@dataclass
class Step:
    title: str
    todo: list[str]
    cost: float  # of all prompts, once this step and those before it are done
    saved: float  # by this step


@dataclass
class Lifetimes:
    """Does it pay to keep cache entries for longer?"""

    short: str
    long: str
    cost_short: float  # the least that is possible with the short lifetime alone
    cost_long: float  # and with the long one, for some of the prompt or all of it
    between: int  # requests that came after the short lifetime and within the long one
    requests: int


@dataclass
class Proposal:
    """The outcome for one model at one upstream. The costs are those of the prompts, not of the output."""

    model: str
    api: str
    upstream: str
    requests: int
    priced: bool  # else the costs are tokens to process
    billed: float
    forecast: float  # the same requests, by the provider's rules
    output: float  # what the output cost, which stays the same
    rules: str  # their name
    steps: list[Step] = field(default_factory=list)
    tried: int = 1  # versions of the requests
    lifetimes: Lifetimes | None = None
    left: list[Group] = field(default_factory=list)  # why the cache would still miss
    warm: int = 0  # requests that read what nothing in the recording had written
    minimum: int = 0  # tokens a prompt needs to be cached, if none of these has as many
    bodies: dict[int, Any] = field(default_factory=dict, repr=False)  # the requests, edited
    bills: dict[int, Usage] = field(default_factory=dict, repr=False)  # and what they would be billed

    @property
    def cost(self) -> float:
        return self.steps[-1].cost if self.steps else self.forecast

    @property
    def saved(self) -> float:
        return self.forecast - self.cost

    @property
    def error(self) -> float:
        """How far the rules are from the bill: 0.02 is 2% above it."""
        return self.forecast / self.billed - 1 if self.billed else 0.0

    def as_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in vars(self).items() if k not in ("bodies", "bills")}
        out["steps"] = [vars(step) for step in self.steps]
        out["left"] = [vars(group) for group in self.left]
        out["lifetimes"] = vars(self.lifetimes) if self.lifetimes else None
        return {**out, "cost": self.cost, "saved": self.saved, "error": self.error}


@dataclass
class Outcome:
    proposals: list[Proposal]  # what saves most comes first
    left_out: dict[str, int]  # requests that cannot be replayed: why, and how many


class Trials:
    """One group of requests, priced in one version after another."""

    def __init__(
        self, traffic: Traffic, bodies: Mapping[int, Any], repairs: Sequence[Repair], pool: Shared
    ) -> None:
        self.traffic, self.repairs, self.pool = traffic, repairs, pool
        self.order = [rec.id for _, _, kind, rec in traffic.events if kind == 0]
        last = traffic.sent[-1]
        self.api, self.upstream = last.rec.api, last.rec.upstream
        self.rules = rules_for(self.api, self.upstream, last.model, traffic.rules)
        self.costs: dict[tuple[tuple[int, ...], Caching], float] = {}
        self._long: dict[
            tuple[tuple[int, ...], Caching], bool
        ] = {}  # whether it writes for the long lifetime
        self._edited: dict[tuple[int, ...], dict[int, Any]] = {(): dict(bodies)}
        self._parsed: dict[tuple[int, ...], dict[int, Prompt]] = {}
        self._places: dict[tuple[int, ...], list[str]] = {}

    @cached_property
    def forecast(self) -> float:
        """What the requests cost as they were, by the rules."""
        return self.cost((), RECORDED)

    def edited(self, repairs: Collection[int]) -> dict[int, Any]:
        """The requests with some of the repairs."""
        key = tuple(sorted(repairs))
        if key not in self._edited:
            out = dict(self._edited[()])
            for edit in [self.repairs[i].start() for i in key]:
                for rid in self.order:
                    out[rid] = edit(out[rid])
            self._edited[key] = out
        return self._edited[key]

    def version(self, repairs: Collection[int], how: Caching) -> dict[int, Any]:
        """The same with breakpoints, too."""
        return {rid: mark(self.api, self.pool, body, how) for rid, body in self.edited(repairs).items()}

    def parsed(self, repairs: Collection[int]) -> dict[int, Prompt]:
        """The prompts of ``edited``."""
        key = tuple(sorted(repairs))
        if key not in self._parsed:
            out = self._parsed[key] = {}
            for rid, body in self.edited(repairs).items():
                original = self.traffic.by_id[rid]
                prompt = parse_prompt(self.api, body, original.model, self.upstream, self.pool)
                assert prompt is not None
                original.measure(prompt)
                out[rid] = prompt
        return self._parsed[key]

    def prompts(self, repairs: Collection[int], how: Caching) -> dict[int, Prompt] | None:
        """The prompts of ``version``; None if the API would refuse one."""
        out = dict(self.parsed(repairs))
        if how != RECORDED:
            for rid, body in self.version(repairs, how).items():
                out[rid] = remark(self.api, self.pool, out[rid], body)
                if not legal(self.api, self.pool, body, out[rid]):
                    return None
        return out

    def cost(self, repairs: Collection[int], how: Caching) -> float:
        key = tuple(sorted(repairs)), how
        if key not in self.costs:
            prompts = self.prompts(repairs, how)
            bills = self.traffic.bills(prompts) if prompts else {}
            self.costs[key] = self.traffic.cost(bills) if prompts else float("inf")
            self._long[key] = any(usage.write_1h or usage.write_12h for usage in bills.values())
        return self.costs[key]

    def best(self, repairs: Collection[int]) -> Caching:
        return self._least(repairs, self.options(repairs))

    def _least(self, repairs: Collection[int], ways: Iterable[Caching]) -> Caching:
        """The cheapest way to cache. Of those that cost the same, the one that takes the least to do."""
        costs = {how: self.cost(repairs, how) for how in ways}
        limit = min(costs.values()) + SAME * self.forecast
        how = min((how for how in costs if costs[how] <= limit), key=lambda how: (how.markers, costs[how]))
        for place in self.places(repairs) if how.stable else ():  # does another one pay as well?
            more = replace(how, stable=(*how.stable, place))
            if (
                place not in how.stable
                and self.cost(repairs, how) - self.cost(repairs, more) >= WORTH * self.forecast
            ):
                how = more
        return how

    def options(self, repairs: Collection[int]) -> list[Caching]:
        if not self.rules.breakpoints:
            return [RECORDED]
        ttls, bodies = lifetimes(self.api, self.rules), self.edited(repairs)
        if any(claude_code(body) for body in bodies.values()):  # it has a setting for the lifetime alone
            return [RECORDED, *(Caching("recorded", ttl, (), ttl) for ttl in ttls)]
        prompts = self.parsed(repairs)
        long_turns = self.api == "anthropic" and any(_added(p) >= LOOKBACK for p in prompts.values())
        has = any(marked(self.api, self.pool, body) for body in bodies.values())
        return options(ttls, has, self.places(repairs), long_turns)

    def has(self, repairs: Collection[int], names: Collection[str]) -> bool:
        """Whether the requests have these places."""
        found = {name for body in self.edited(repairs).values() for name in places(self.api, body)}
        return found.issuperset(names)

    def places(self, repairs: Collection[int]) -> list[str]:
        """Where a breakpoint can stay from one request to the next: the prompt repeats up to there, and
        what is longer repeats less often."""
        key = tuple(sorted(repairs))
        if key in self._places:
            return self._places[key]
        bodies = self.edited(repairs)
        found: dict[str, dict[bytes, list[float]]] = defaultdict(lambda: defaultdict(list))
        for rid, prompt in self.parsed(repairs).items():
            for name, path in places(self.api, bodies[rid]).items():
                seg = prompt.index.get(shown(path))
                if seg is not None:
                    found[name][prompt.chain[seg]].append(prompt.tokens_through(seg))
        depth = {name: sum(map(sum, by.values())) / sum(map(len, by.values())) for name, by in found.items()}
        out: list[str] = []
        most = 0
        for name in sorted(found, key=lambda name: (-depth[name], len(name))):
            again = sum(len(sizes) - 1 for sizes in found[name].values())
            if again > most:
                out.append(name)
                most = again
        self._places[key] = out[:PLACES]
        return self._places[key]

    def lifetimes(self, repairs: Collection[int]) -> Lifetimes | None:
        ttls = lifetimes(self.api, self.rules) if self.rules.breakpoints else []
        if len(ttls) < 2:
            return None
        short, long = ttls
        key = tuple(sorted(repairs))
        ways: dict[bool, list[Caching]] = {False: [], True: []}
        for how in self.options(repairs):
            if self.cost(repairs, how) < float("inf"):
                asked = long in (how.ttl, how.stable_ttl)
                if self._long[key, how] or not asked:  # else what it marks is too short to be cached
                    ways[self._long[key, how]].append(how)
        if not ways[False] or not ways[True]:
            return None
        cost_short, cost_long = (
            self.cost(repairs, self._least(repairs, ways[kind])) for kind in (False, True)
        )
        counted = [s for s in self.traffic.sent if s.rec.id in self.traffic.counted]
        between = sum(LIFETIMES[short][0] <= s.since < LIFETIMES[long][0] for s in counted)
        return Lifetimes(short, long, cost_short, cost_long, between, len(counted))

    def remaining(self, bodies: Mapping[int, Any], bills: Mapping[int, Usage]) -> list[Group]:
        """Why the cache would still miss, and what that costs."""
        verdicts = _Verdicts(self.traffic, bills, self.pool)
        for _, _, kind, rec in self.traffic.events:
            if kind == 0:
                verdicts.aliases[rec.upstream, rec.path, rec.model] = self.traffic.by_id[rec.id].model
                verdicts.begin(rec, bodies[rec.id])
            elif kind == 1:
                verdicts.first_byte(rec)
            else:
                verdicts.finish(rec)
        return summarize([verdicts.findings[rid] for rid in sorted(self.traffic.counted)])[1]


class _Verdicts(Analyzer):
    """Judges a version of the requests by the bills that are predicted for it."""

    def __init__(self, traffic: Traffic, bills: Mapping[int, Usage], pool: Shared) -> None:
        super().__init__(traffic.prices, traffic.rules)
        self.traffic, self.bills, self.pool = traffic, bills, pool

    def _response(self, rec: Record, ttl: str) -> Response:
        response, usage = self.traffic.by_id[rec.id].response, self.bills[rec.id]
        calls = [replace(c, usage=usage) if c.usage is response.first else c for c in response.calls]
        return replace(response, calls=calls, usage=usage if len(calls) < 2 else response.usage)


def _added(prompt: Prompt) -> int:
    """How many blocks the last two messages have, as the lookback counts them: what a turn adds."""
    newest = message_index(prompt.segments[-1].path) or 0
    before = [i for i, s in enumerate(prompt.segments) if (message_index(s.path) or 0) < newest - 1]
    return prompt.positions[-1] - prompt.positions[before[-1]] if before else 0


def propose(trials: Trials) -> Proposal:
    """The cheapest version found, step by step."""
    traffic = trials.traffic
    before = trials.forecast
    model = traffic.sent[-1].finding.model
    billed = traffic.billed()
    output = sum(traffic.by_id[rid].finding.cost or 0.0 for rid in traffic.counted) - billed
    out = Proposal(
        model,
        trials.api,
        trials.upstream,
        len(traffic.counted),
        traffic.priced,
        billed,
        before,
        output if traffic.priced else 0.0,
        trials.rules.name,
        warm=len(traffic.warm),
    )
    if len(traffic.sent) < 2 or not before:
        return out
    minimum = trials.rules.minimum or anthropic_minimum(traffic.sent[-1].model)[0]
    if trials.rules.breakpoints and all(s.usage.prompt < minimum for s in traffic.sent if s.usage):
        out.minimum = minimum
    kept = list(range(len(trials.repairs)))
    how = trials.best(kept)
    for i in range(len(trials.repairs)):
        without = [k for k in kept if k != i]
        if trials.cost(without, how) - trials.cost(kept, how) < WORTH * before:
            kept = without
    how = trials.best(kept)

    done: list[int] = []
    caching, cost = RECORDED, before
    waiting: list[int | Caching] = [*kept, *([how] if how != RECORDED else [])]
    step = Step("", [], cost, 0.0)
    while waiting:
        # A repair can make the place for a breakpoint: then it comes first.
        ready = [i for i in waiting if not isinstance(i, Caching) or trials.has(done, i.stable)] or waiting
        costs = {
            item: trials.cost(done, item)
            if isinstance(item, Caching)
            else trials.cost([*done, item], caching)
            for item in ready
        }
        # The cheapest; of those that cost the same, a repair: it may be what the breakpoints need.
        limit = min(costs.values()) + SAME * before
        item = min(costs, key=lambda i: (costs[i] > limit, isinstance(i, Caching), costs[i]))
        waiting.remove(item)
        if isinstance(item, Caching):
            title, todo = _in_words(trials, done, item)
            caching = item
        else:
            title, todo = trials.repairs[item].title, trials.repairs[item].todo
            done.append(item)
        # What does not save anything itself makes the next step possible.
        step = Step(
            f"{step.title}, and {title}" if step.title else title, [*step.todo, *todo], costs[item], 0.0
        )
        step.saved = cost - step.cost
        if step.saved >= WORTH * before:
            out.steps.append(step)
            step, cost = Step("", [], step.cost, 0.0), step.cost
    out.lifetimes = trials.lifetimes(done)
    out.bodies = trials.version(done, caching)
    out.bills = traffic.bills(trials.prompts(done, caching) or {})
    out.left = trials.remaining(out.bodies, out.bills)
    out.tried = len(trials.costs)
    return out


def _in_words(trials: Trials, repairs: Collection[int], how: Caching) -> tuple[str, list[str]]:
    api, bodies = trials.api, trials.edited(repairs).values()
    if any(claude_code(body) for body in bodies):
        settings = " and ".join(
            f'`"{name}": "{how.ttl}"`' for name in ("promptCacheTtl", "subagentPromptCacheTtl")
        )
        return f"keep the cache entries for {SPOKEN[how.ttl]}", [
            f"Claude Code: set {settings} in its settings"
        ]
    strings = [
        place
        for body in bodies
        for place, path in places(api, body).items()
        if isinstance(look(body, path), str)
    ]
    recorded = trials.traffic.sent if any(marked(api, trials.pool, body) for body in bodies) else []
    return describe(api, how, {ttl for s in recorded for ttl in s.prompt.breakpoints.values()}, strings)


def plan(
    analyzer: Analyzer,
    records: Mapping[int, Record],
    wanted: Collection[int],
    load: Callable[[int, str], bytes],
) -> Outcome:
    """Proposals for the requests in ``wanted``. The analyzer has replayed all of them, with those around
    them, and kept their prompts. ``load`` reads their bodies."""
    pool = Shared()
    groups: dict[tuple[str, str, str], list[Sent]] = defaultdict(list)
    left_out: Counter[str] = Counter()
    counted = set()
    for rid, finding in sorted(analyzer.findings.items()):
        if finding.api not in APIS:
            continue
        rec, why = records[rid], _why_not(analyzer, rid)
        if rid in analyzer.prompts and not analyzer.responses[rid].cleared:
            groups[rec.upstream, rec.api, rec.model].append(sent(analyzer, rec))
        if rid not in wanted:
            continue
        if why:
            left_out[why] += 1
        else:
            counted.add(rid)
    out = Outcome([], dict(left_out))
    for (upstream, api, _), requests in groups.items():
        ours = frozenset(s.rec.id for s in requests if s.rec.id in counted)
        if not ours:
            continue
        bodies = {s.rec.id: pool.body(json.loads(load(s.rec.id, "request"))) for s in requests}
        pairs = [(s.finding.ancestor, s.rec.id) for s in requests if s.finding.ancestor in bodies]
        repairs = find(api, upstream, requests[-1].model, bodies, pairs, pool)
        traffic = Traffic(requests, analyzer.prices, analyzer.override, ours)
        out.proposals.append(propose(Trials(traffic, bodies, repairs, pool)))
    out.proposals.sort(key=lambda p: (-p.priced, -p.saved, -p.billed))
    return out


def _why_not(analyzer: Analyzer, rid: int) -> str:
    """Why the cost of a request cannot be forecast; "" if it can."""
    finding, response = analyzer.findings[rid], analyzer.responses.get(rid)
    if finding.status == "error" or response is None:
        return "failed"
    if response.first is None:
        return "came back without usage"
    if rid not in analyzer.prompts:
        return "go on from a conversation the API keeps"
    if response.silent:
        return "do not say what they read from the cache"
    if response.cleared:
        return "had some of their history cleared by the API"
    if response.fallback:
        return "were refused, and answered by another model"
    return ""
