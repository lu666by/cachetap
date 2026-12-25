"""Replays the recorded requests against the providers' caching rules.

For every request cachetap works out three numbers: what the provider
reported reading from the cache, what the caching rules say it could read
given the requests before it, and what it could have read had nothing
changed.  The gaps between them are the findings (``findings``): a prefix
that changed, and how; an entry that expired; a request sent before the entry
was readable; a breakpoint out of lookback range; or, when the rules and the
bill disagree, the provider.

The simulation is event-driven: a request's cache entries are created when
it starts, become readable when its response starts streaming (the Claude
API rule), and are reconciled with what the bill says when it finishes.  The
proxy feeds it live; ``replay`` feeds it the same events from the recording,
in the same order, so the live line and the report agree.
"""

from __future__ import annotations

import json
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Collection, Iterable
from itertools import accumulate
from typing import Any

from .binding import BOUND, Mismatch, Origin, mismatch
from .diff import carried_over, compare, goes_on, related
from .findings import FIX, Finding, Plan, advice, ago, judge, left_out
from .pricing import Prices, anthropic_minimum, base_name, write_premium
from .prompt import Pool, Prompt, claude_code, common_prefix, message_index, parse_prompt
from .repair import items, look
from .rules import RULES, Entry, lifetime, reach, rules_for
from .store import Record
from .usage import Response, Usage, parse_response

__all__ = ["RULES", "Analyzer", "Finding", "ago", "rules_for"]

APIS = ("anthropic", "openai-chat", "openai-responses")
RECENT = 12  # the latest requests to an upstream, each of which the next one is compared with
ROOM = 128 * 1024**2  # bytes of older prompts to keep
THOUGHTS = 50_000  # the latest thinking blocks to know the origin of


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return None


def _overhead(prompt: Prompt) -> int:
    """Roughly the bytes a prompt takes besides its text, which it may share with others."""
    return 64 * len(prompt) + 2048


def events(records: Iterable[Record]) -> list[tuple[float, int, int, Record]]:
    """What happened, in order: a request starts (0), its response starts (1), it is done (2).

    Recordings from cachetap's proxy never tie. In one that does, the earlier request's events go
    first: an agent loop sends its next request once the last one is done.
    """
    out = []
    for r in records:
        out.append((r.started, r.id, 0, r))
        if r.first_byte is not None:
            out.append((r.first_byte, r.id, 1, r))
        out.append((max(r.finished or r.started, r.first_byte or r.started), r.id, 2, r))
    return sorted(out, key=lambda e: e[:3])


def _last_message(prompt: Prompt) -> int | None:
    indexes = (message_index(segment.path) for segment in reversed(prompt.segments))
    return next((i for i in indexes if i is not None), None)


class Space:
    """What cachetap knows of one upstream: what is in its cache, and which request had what."""

    def __init__(self) -> None:
        self.entries: dict[bytes, Entry] = {}  # by the hash of the prefix
        self.recent: deque[int] = deque()  # the latest requests, and all that are not done
        # Of the requests that are done, the latest one with a prefix or a segment, by its hash.
        self.prefixes: dict[bytes, int] = {}
        self.holders: dict[bytes, int] = {}
        self.routing: deque[tuple[float, Any]] = deque()

    def index(self, rid: int, prompt: Prompt) -> None:
        for table, names in (
            (self.prefixes, prompt.chain),
            (self.holders, [s.digest for s in prompt.segments]),
        ):
            for name in names:
                if table.get(name, -1) < rid:
                    table[name] = rid

    def forget(self, rid: int, prompt: Prompt) -> None:
        """Remove what only this request had."""
        for key, segment in zip(prompt.chain, prompt.segments, strict=True):
            if self.prefixes.get(key) == rid:
                del self.prefixes[key]
                self.entries.pop(key, None)
            if self.holders.get(segment.digest) == rid:
                del self.holders[segment.digest]


class Analyzer:
    """Takes the events of each request in the order they happened: ``begin``, ``first_byte``, ``finish``.

    It keeps the prompts that later requests may continue. The others it lets go, except those in
    ``keep`` and the last one that missed. A ``live`` analyzer, which nobody asks for its earlier
    findings, lets go of those as well. ``load(id, "request" or "response")`` reads a recorded body.
    """

    def __init__(
        self,
        prices: Prices | None = None,
        rules: str | None = None,
        keep: Collection[int] = (),
        live: bool = False,
        load: Callable[[int, str], bytes] | None = None,
    ) -> None:
        self.prices = prices or Prices()
        self.override = rules
        self.keep = set(keep)
        self.live = live
        self.pool = Pool()
        self.spaces: dict[str, Space] = defaultdict(Space)
        self.aliases: dict[tuple[str, str, str], str] = {}  # (upstream, path, model) -> the model behind it
        self.prompts: dict[int, Prompt] = {}
        self.plans: dict[int, Plan] = {}
        self.responses: dict[int, Response] = {}
        self.findings: dict[int, Finding] = {}
        self.last_time = 0.0
        self._load = load
        self._origins: OrderedDict[bytes, Origin] = OrderedDict()  # of thinking blocks, by ``thinking_id``
        self._hidden: dict[int, str] = {}  # requests without a full prompt, and the parameter that says so
        self._sizes: dict[int, int] = {}  # bytes of text that only this prompt has, or had first
        self._held = 0  # their sum, and what the prompts take besides
        self._old: deque[tuple[Space, int]] = deque()  # prompts no later one continues, oldest first
        self._last_miss: tuple[Space, int] | None = None

    # -- events -------------------------------------------------------------

    def begin(self, rec: Record, body: Any = None) -> None:
        self.last_time = max(self.last_time, rec.started)
        if rec.api in APIS:
            body = _json(self._body(rec, "request")) if body is None else body
            self._plan(rec, body, self.aliases.get((rec.upstream, rec.path, rec.model), rec.model))

    def first_byte(self, rec: Record) -> None:
        plan = self.plans.get(rec.id)
        if plan is None or (rec.status or 0) >= 400:
            return
        for _, entry in plan.writes:
            if entry.rid == rec.id and entry.ready is None:
                entry.ready = rec.first_byte if rec.first_byte is not None else rec.finished

    def finish(self, rec: Record) -> Finding:
        self.last_time = max(self.last_time, rec.finished or rec.started)
        out = Finding(rec.id, rec.started, rec.api, rec.model, "", "skipped", "")
        out.ttft, out.duration = rec.ttft, rec.duration
        self.findings[rec.id] = out
        if rec.api in APIS:
            self._judge(rec, out)
        else:
            out.message = f"{rec.method} {rec.path}: not a generation request"
        self._tidy(rec, out)
        return out

    def close(self) -> list[Finding]:
        """Mark requests whose cache writes nobody read, once their entries have expired."""
        for rid, out in self.findings.items():
            plan, response = self.plans.get(rid), self.responses.get(rid)
            if plan is None or response is None or not plan.rules.breakpoints:
                continue
            mine = [entry for _, entry in plan.writes if entry.rid == rid]
            if (
                not mine
                or out.usage is None
                or out.usage.cache_write == 0
                or any(entry.reads or entry.expires > self.last_time for entry in mine)
            ):
                continue
            out.unread = True
            price = self.prices.price(out.model, out.usage.prompt, response.mode, response.us_only)
            if price is not None:
                out.premium = write_premium(price, out.usage)
        return [self.findings[r] for r in sorted(self.findings)]

    def replay(
        self, records: Iterable[Record], load: Callable[[int, str], bytes] | None = None
    ) -> list[Finding]:
        """Findings for a recording. ``load`` reads the bodies of records that come without them."""
        listed = {r.id: r for r in records}
        self._load = load or (lambda rid, name: getattr(listed[rid], name))
        for _, _, kind, r in events(listed.values()):
            if kind == 0:
                self.begin(r)
            elif kind == 1:
                self.first_byte(r)
            else:
                self.finish(r)
        return self.close()

    def _body(self, rec: Record, name: str) -> bytes:
        body: bytes = getattr(rec, name)
        return body or (self._load(rec.id, name) if self._load is not None else b"")

    # -- when a request starts ----------------------------------------------

    def _plan(self, rec: Record, body: Any, model: str) -> None:
        created = self.pool.created
        prompt = parse_prompt(rec.api, body, model, rec.upstream, self.pool)
        if prompt is None:
            return
        if prompt.hidden_prefix:
            self._hidden[rec.id] = prompt.hidden_prefix
            return
        self.prompts[rec.id] = prompt
        self._sizes[rec.id] = self.pool.created - created
        self._held += self._sizes[rec.id] + _overhead(prompt)
        self._enter(rec, prompt, model)

    def _enter(self, rec: Record, prompt: Prompt, model: str) -> None:
        """Work out what the request finds in the cache, and what it puts there."""
        rules = rules_for(rec.api, rec.upstream, model, self.override)
        minimum, known = anthropic_minimum(model) if rules.minimum is None else (rules.minimum, True)
        ttls = set(prompt.breakpoints.values())
        ttl = ttls.pop() if len(ttls) == 1 else "5m" if rec.api == "anthropic" else "30m"
        plan = self.plans[rec.id] = Plan(model, rules, minimum, known, ttl, rec.key)
        space, t = self.spaces[rec.upstream], rec.started

        self._look_up(space, rec, prompt, plan)
        self._compare(space, rec, prompt, plan)
        if rules.name == "openai":  # from GPT-5.6 on, the key does not decide where a request goes
            first = next((i for i, tokens in enumerate(prompt.tokens) if tokens >= 256), len(prompt) - 1)
            route = (prompt.chain[first], prompt.cache_key)
            while space.routing and space.routing[0][0] < t - 60:
                space.routing.popleft()
            plan.routing = 1 + sum(1 for _, r in space.routing if r == route)
            space.routing.append((t, route))
        self._write(space, rec, prompt, plan)
        space.recent.append(rec.id)

    def _look_up(self, space: Space, rec: Record, prompt: Prompt, plan: Plan) -> None:
        """Find the cache entries that are a prefix of the prompt, and the longest one it can read."""
        blocked: list[tuple[int, Entry, str]] = []
        long = -1
        for seg, key in enumerate(prompt.chain):
            entry = space.entries.get(key)
            if entry is None or entry.rid > rec.id:
                continue
            plan.matches[seg] = entry
            state = entry.state(rec.started)
            why = reach(plan.rules, prompt, seg, entry.ttl, long) if state == "ok" else state
            if why == "ok":
                long = seg if entry.ttl == "12h" else long
                plan.read_seg, plan.read_entry = seg, entry
                blocked = []
            elif plan.rules.breakpoints:
                blocked.append((seg, entry, why))
            else:  # every segment has one: the longest is enough
                blocked = [(seg, entry, why)]
        plan.blocked = sorted(blocked, key=lambda b: (b[1].used, b[0]), reverse=True)
        if plan.read_entry is not None:
            plan.idle = rec.started - plan.read_entry.used

    def _compare(self, space: Space, rec: Record, prompt: Prompt, plan: Plan) -> None:
        """Find the earlier request most like this one, and what changed since."""
        rid, other = self._most_alike(space, prompt)
        last = max(prompt.breakpoints, default=-1) if plan.rules.breakpoints else len(prompt) - 1
        if rid is not None:
            them = self.prompts[rid]
            shared = common_prefix(them, prompt)
            prompt.chain[:shared] = them.chain[:shared]  # equal: keep one copy
            change = compare(them, prompt, shared)
            kin = change is None or related(them, prompt, change)
            # Two agents can still share the tools before their instructions.
            useful = change is not None and change.region != "tools" and not prompt.claude_code
            if not kin and (not useful or prompt.tokens_before(shared) < plan.minimum):
                rid = None
        if rid is not None:
            plan.ancestor, plan.since = rid, rec.started - self._started(rid, rec)
            plan.shared, plan.change = shared, change
            if plan.rules.name == "openai" and them.cache_key != prompt.cache_key:
                plan.rerouted = (them.cache_key, prompt.cache_key)
            if change is not None:
                index = message_index(prompt.segments[shared].path)
                plan.newest = index is not None and index == _last_message(prompt)
                entry = self._deepest(space, rid, shared)
                if entry is not None and kin:
                    state = entry[1].state(rec.started)
                    plan.lost = (entry[1], state)
                    plan.carried = carried_over(them, prompt, shared, entry[0], last)
        if other is not None:
            them = self.prompts[other]
            entry = self._deepest(space, other, 1)
            if entry is not None and goes_on(them, prompt):
                carried = carried_over(them, prompt, 1, entry[0], last)
                plan.switched = (other, self.plans[other].model, carried)

    def _most_alike(self, space: Space, prompt: Prompt) -> tuple[int | None, int | None]:
        """The earlier requests most like this one: on the same model and, if more alike, on another."""
        candidates: set[int] = set()
        for segment in reversed(prompt.segments[-400:]):
            holder = space.holders.get(segment.digest)
            if holder is not None:
                candidates.add(holder)
                if len(candidates) == 8:
                    break
        lo, hi = 0, len(prompt)
        while lo < hi:  # the longest prefix some request had
            mid = (lo + hi + 1) // 2
            if prompt.chain[mid - 1] in space.prefixes:
                lo = mid
            else:
                hi = mid - 1
        if lo:
            candidates.add(space.prefixes[prompt.chain[lo - 1]])
        candidates.update(space.recent)
        sizes = [0, *accumulate(s.size for s in prompt.segments)]
        mine = {s.digest for s in prompt.segments}
        # (this one goes on from it, bytes in common, that is all it had, request)
        best: dict[bool, tuple[bool, int, bool, int]] = {}
        for rid in candidates:
            them = self.prompts[rid]
            shared = common_prefix(them, prompt)
            rest = them.segments[shared:]
            known = {s.digest: s.size for s in rest if s.digest in mine}  # once each: a role, say, repeats
            mine_alone = not rest and space.prefixes.get(them.chain[-1]) == rid  # no other did so far
            rank = (mine_alone, sizes[shared] + sum(known.values()), not rest, rid)
            same_model = them.chain[0] == prompt.chain[0]
            best[same_model] = max(best.get(same_model, rank), rank)
        same, other = best.get(True), best.get(False)
        if other is not None and (
            other[1] < 0.5 * sizes[-1] or (same is not None and other[1] < 1.5 * same[1])
        ):
            other = None
        return same and same[-1], other and other[-1]

    def _started(self, rid: int, rec: Record) -> float:
        out = self.findings.get(rid)
        return out.started if out is not None else rec.started

    def _deepest(self, space: Space, rid: int, start: int) -> tuple[int, Entry] | None:
        """The longest cached prefix that request ``rid`` wrote or read, if it ends at ``start`` or later."""
        them, plan = self.prompts[rid], self.plans[rid]
        for seg in sorted(plan.owned, reverse=True) if plan.rules.breakpoints else [len(them) - 1]:
            entry = space.entries.get(them.chain[seg])
            if seg >= start and entry is not None:
                return seg, entry
        return None

    def _write(self, space: Space, rec: Record, prompt: Prompt, plan: Plan) -> None:
        """Read the cache and write to it, as the rules say the request will."""
        t = rec.started
        reached: Iterable[int] = ()
        if plan.read_entry is not None:
            plan.read_entry.reads += 1
            plan.owned.append(plan.read_seg)
            reached = (seg for seg in plan.matches if seg <= plan.read_seg)
            if plan.rules.breakpoints:
                reached = (s for s in reached if s in prompt.breakpoints or s == plan.read_seg)
        for seg in reached:
            entry = plan.matches[seg]
            if entry.state(t) == "ok":
                entry.touch(t)
                plan.touched.append(entry)
        if plan.rules.breakpoints:
            targets = sorted(prompt.breakpoints.items())
        else:
            ttl = lifetime(plan.rules, prompt, plan.model)
            targets = [(seg, ttl) for seg in range(plan.read_seg + 1, len(prompt))]
        for seg, ttl in targets:
            if seg <= plan.read_seg:
                continue
            key = prompt.chain[seg]
            known = space.entries.get(key)
            if known is None or known.state(t) != "pending":
                if known is not None:
                    plan.replaced[key] = known
                known = space.entries[key] = Entry(rec.id, seg, ttl, t, rec.key)
            plan.writes.append((seg, known))
            plan.owned.append(seg)

    # -- when it is done ------------------------------------------------------

    def _judge(self, rec: Record, out: Finding) -> None:
        plan = self.plans.get(rec.id)
        response = self._response(rec, plan.ttl if plan else self._ttl(rec))
        out.model = response.model or rec.model
        if rec.status is None or rec.status >= 400:
            self._undo(rec)
            out.status = "error"
            out.message = rec.error or response.error or f"HTTP {rec.status}"
            if BOUND in out.message:
                self._refused(rec, plan.ancestor if plan is not None else None, out)
            return
        self.responses[rec.id] = response
        for last, name in zip([None, *response.thinking], response.thinking, strict=False):
            self._origins[name] = Origin(rec.id, last)
        while len(self._origins) > THOUGHTS:
            self._origins.popitem(last=False)
        actual = "" if response.fallback else response.model or ""
        if plan is not None and actual and base_name(actual) != base_name(plan.model):
            # The name in the request stands for another model: judge it by the rules of that one.
            self.aliases[rec.upstream, rec.path, rec.model] = actual
            self._undo(rec)
            self._plan(rec, _json(self._body(rec, "request")), actual)
        self.first_byte(rec)
        prompt, plan = self.prompts.get(rec.id), self.plans.get(rec.id)
        hidden = self._hidden.pop(rec.id, "")
        out.rules = plan.rules.name if plan is not None else ""
        if response.usage is None or response.first is None:
            out.message = response.error or rec.error or "the response reported no usage"
            if rec.api == "openai-chat" and rec.stream and not rec.injected:
                out.message = (
                    "streamed without usage (no stream_options.include_usage, and the upstream refused it)"
                )
            return
        out.usage, out.silent = response.usage, response.silent
        out.cost = self._cost(out.model, response)
        if hidden:
            out.message = f"continues a conversation the API keeps ({hidden}): only the new input is visible"
            return
        if prompt is None or plan is None:
            out.message = "request body is not a prompt cachetap can read"
            return
        usage = response.first
        model = next((c.model for c in response.calls if c.usage is usage and c.model), out.model)
        before = self.responses.get(plan.ancestor) if plan.ancestor is not None else None
        if response.withheld:
            for i, item in enumerate(items(_json(self._body(rec, "request")), "input")):
                name, seg = look(item, ("id",)), prompt.index.get(f"input[{i}]")
                if seg is not None and name in response.withheld:
                    prompt.absent.add(seg)
                    if before is None or name not in before.withheld:
                        plan.withheld[seg] = response.withheld[name]
        self._fit(prompt, plan, usage, response.cleared - (before.cleared if before else 0))
        price = self.prices.price(model, usage.prompt, response.mode, response.us_only)
        judge(out, prompt, plan, response, before, price)
        if prompt.claude_code and out.cause:
            out.fix = advice(out.cause, plan.ttl) or out.fix
        if response.fallback:
            out.notes.append(
                f"{model} refused, and {out.model} answered, on a cache of its own: the usage is that of the "
                "answer, the verdict that of the model asked for"
            )
        if response.misplaced:
            what, path = response.misplaced[0]
            found, since = self._misplaced(rec, path, plan.ancestor), ""
            if found is not None:
                path, since = found.path, f" (since #{found.rid}: {found.change.detail})"
            out.notes.append(
                f"the API {'dropped' if what == 'thinking_dropped' else 'let pass'} "
                f"{len(response.misplaced)} thinking blocks that were sent back, from `{path}` on, because "
                f"something before them has changed{since}"
            )
        if plan.withheld and out.cause != "withheld" and {*plan.withheld.values()} != {"turn_boundary"}:
            out.notes += [text for text in left_out(prompt, plan) if text]
        self._reconcile(self.spaces[rec.upstream], rec, prompt, plan, usage, out)

    def _misplaced(self, rec: Record, said: str, ancestor: int | None) -> Mismatch | None:
        """What changed before the thinking that the API says is not where it belongs."""

        def load(rid: int) -> Any:
            return _json(self._load(rid, "request")) if self._load is not None else None

        return mismatch(said, _json(self._body(rec, "request")), self._origins, ancestor, load)

    def _refused(self, rec: Record, ancestor: int | None, out: Finding) -> None:
        """The API returned an error because of such thinking."""
        out.cause = "bound"
        out.notes.append(f"the API's words: {out.message}")
        found = self._misplaced(rec, out.message, ancestor)
        if found is None:
            out.message = (
                "the API refused thinking that is sent back: something before it has changed, and the "
                "recording does not show what"
            )
            out.fix = FIX["bound"]
        else:
            since = f"it was part of the answer to #{found.rid}, and since then"
            if not found.wrote:
                since = f"something before it has changed. Compared with #{found.rid},"
            out.ancestor, out.change, out.fix = found.rid, found.change, found.change.fix
            if found.change.kind in ("history_edited", "truncated", "removed", "structure", "edited"):
                out.fix = FIX["bound/messages"]
            out.message = f"the API refused the thinking in `{found.path}`: {since} {found.change.detail}"
        if claude_code(_json(self._body(rec, "request"))):
            out.fix = advice("bound", "")

    def _response(self, rec: Record, ttl: str) -> Response:
        return parse_response(rec.api, self._body(rec, "response"), rec.content_type, ttl)

    def _ttl(self, rec: Record) -> str:
        return "5m" if rec.api == "anthropic" else "30m"

    def _cost(self, model: str, response: Response) -> float | None:
        """What all of its calls cost; None when one ran on a model without a price."""
        total = 0.0
        for call in response.calls:
            if call.billed:
                cost = self.prices.cost(call.model or model, call.usage, response.mode, response.us_only)
                if cost is None:
                    return None
                total += cost
        return total

    def _undo(self, rec: Record) -> None:
        """Take back what ``_plan`` did: the request failed, or has to be planned again."""
        self._hidden.pop(rec.id, None)
        prompt, plan = self.prompts.pop(rec.id, None), self.plans.pop(rec.id, None)
        if prompt is None or plan is None:
            return
        self._held -= self._sizes.pop(rec.id) + _overhead(prompt)
        space = self.spaces[rec.upstream]
        space.recent.remove(rec.id)
        for entry in plan.touched:
            entry.untouch(rec.started)
        if plan.read_entry is not None:
            plan.read_entry.reads -= 1
        for seg, entry in plan.writes:
            key = prompt.chain[seg]
            if entry.rid == rec.id and space.entries.get(key) is entry:
                del space.entries[key]
                if key in plan.replaced:
                    space.entries[key] = plan.replaced[key]

    def _fit(self, prompt: Prompt, plan: Plan, usage: Usage, cleared: int) -> None:
        """Calibrate the token estimate on the bill, and find where the provider's read ended.

        On breakpoint rules a read ends on an entry and a write on a breakpoint, so both are segment
        boundaries: pin the estimate to them and compare reads segment by segment, not by tolerances.
        Entries an earlier bill gave the size of are pinned as well, and recognized by it. They still
        had the ``cleared`` tokens that context editing has taken out since.
        """
        read, end, total = usage.cache_read, usage.cache_read + usage.cache_write, usage.prompt
        if usage.write_12h and any(why == "longer_ttl" for _, _, why in plan.blocked):
            # What follows the part that is kept for longer now is billed as read, too.
            read = min(read, plan.read_entry.tokens if plan.read_entry is not None else 0)
        known = {seg: float(entry.tokens) for seg, entry in plan.matches.items() if entry.tokens}
        prompt.calibrate(total + cleared, known)
        if read > 0 and not plan.rules.breakpoints:
            plan.read_at = prompt.nearest(read, range(len(prompt)))
        elif end > 0 and prompt.breakpoints:
            exact = [seg for seg, tokens in known.items() if tokens == read]
            if usage.cache_write:
                plan.cut = prompt.nearest(end + cleared, prompt.breakpoints)
                prompt.calibrate(total + cleared, {**known, plan.cut: end + cleared})
            if read > 0:
                limit = plan.cut if plan.cut is not None else len(prompt)  # it is written after what was read
                spots = {*plan.matches, *prompt.breakpoints, *(prompt.boundaries or ())}
                among = {seg for seg in spots if seg < limit}
                if not among:  # an entry cachetap did not see being written can end with any block
                    among = {i for i, s in enumerate(prompt.segments[:limit]) if s.position}
                plan.read_at = max(exact) if exact else prompt.nearest(read, among) if among else -1
                known[plan.read_at] = read
            if cleared:
                known = {seg: tokens for seg, tokens in known.items() if seg <= plan.read_at}
            if plan.cut is not None:
                known[plan.cut] = end
            prompt.calibrate(total, known)

    def _reconcile(
        self, space: Space, rec: Record, prompt: Prompt, plan: Plan, usage: Usage, out: Finding
    ) -> None:
        """Make the simulated cache agree with what the bill says happened."""
        rules, read, t = plan.rules, out.read, rec.started
        if out.silent and rules.breakpoints:  # it says nothing of what was written, either
            return
        ready = rec.first_byte if rec.first_byte is not None else rec.finished
        read_at = plan.read_at
        if not rules.breakpoints and read >= out.expected - max(rules.slack, 48, 0.04 * read):
            read_at = max(read_at, plan.read_seg)
        promised = plan.read_entry
        if promised is not None and read_at < plan.read_seg:  # the entry was not there
            promised.reads -= 1
            promised.untouch(t)
            plan.owned.remove(plan.read_seg)
            for seg in range(read_at + 1, plan.read_seg + 1):
                key = prompt.chain[seg]
                if space.entries.get(key) is not plan.matches.get(seg, promised):
                    continue
                if rules.breakpoints:
                    if seg == plan.read_seg:
                        del space.entries[key]
                else:  # the request processed this part again, and so it is cached again
                    space.entries[key] = Entry(
                        rec.id, seg, lifetime(rules, prompt, plan.model), t, rec.key, ready
                    )
        if not rules.breakpoints:
            entry = space.entries.get(prompt.chain[-1])
            if entry is not None:
                entry.tokens = usage.prompt
            return
        if read_at > plan.read_seg:  # it read an entry that was past its time, or that cachetap did not see
            key = prompt.chain[read_at]
            entry = plan.matches.get(read_at) or Entry(-1, read_at, plan.ttl, t, rec.key, t)
            space.entries[key] = entry
            entry.touch(t)
            entry.reads += 1
            plan.owned.append(read_at)
        cut = plan.cut if plan.cut is not None else -1
        kept = []
        for seg, entry in plan.writes:
            key = prompt.chain[seg]
            if entry.rid != rec.id or read_at < seg <= cut:
                kept.append((seg, entry))
            elif space.entries.get(key) is entry:  # the bill says it was not written: too short, say
                del space.entries[key]
        have = {seg for seg, _ in kept}
        for seg, ttl in sorted(prompt.breakpoints.items()):
            if read_at < seg <= cut and seg not in have:
                entry = space.entries[prompt.chain[seg]] = Entry(rec.id, seg, ttl, t, rec.key, ready)
                kept.append((seg, entry))
        plan.writes = kept
        plan.owned = [seg for seg in {*plan.owned, *have, cut} if seg >= 0]
        for seg, tokens in ((read_at, read), (cut, read + usage.cache_write)):
            sized = space.entries.get(prompt.chain[seg]) if seg >= 0 else None
            if sized is not None:
                sized.tokens = tokens

    # -- what to keep ----------------------------------------------------------

    def _tidy(self, rec: Record, out: Finding) -> None:
        """Let go of what later requests have no use for."""
        prompt, plan = self.prompts.get(rec.id), self.plans.get(rec.id)
        if prompt is None or plan is None:
            if self.live:
                self._forget(rec.id)
            return
        plan.matches, plan.touched, plan.carried, plan.replaced = {}, [], [], {}
        if not plan.rules.breakpoints:
            plan.writes, plan.owned = [], []
        space = self.spaces[rec.upstream]
        space.index(rec.id, prompt)
        before = self._last_miss
        if out.status in ("miss", "partial") and not self.live and (before is None or before[1] < rec.id):
            self._last_miss = space, rec.id
            if before is not None and before[1] not in before[0].recent:
                self._old.append(before)
        while len(space.recent) > RECENT and space.recent[0] in self.findings:
            rid = space.recent.popleft()
            holder = space.prefixes[self.prompts[rid].chain[-1]]
            if holder != rid and not self._pinned(rid):  # a later request starts with all of it
                self._sizes[holder] += self._sizes.pop(rid)
                self._held -= _overhead(self.prompts[rid])
                self._forget(rid)
            else:
                self._old.append((space, rid))
        while self._old and self._held > ROOM:
            space, rid = self._old.popleft()
            if not self._pinned(rid):
                self._held -= self._sizes.pop(rid) + _overhead(self.prompts[rid])
                space.forget(rid, self.prompts[rid])
                self._forget(rid)

    def _pinned(self, rid: int) -> bool:
        return rid in self.keep or (self._last_miss is not None and rid == self._last_miss[1])

    def _forget(self, rid: int) -> None:
        self.prompts.pop(rid, None)
        for table in (self.plans, self.responses, self.findings) if self.live else ():
            table.pop(rid, None)
