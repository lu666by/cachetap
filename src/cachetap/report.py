"""Terminal output: the live line per request, the report, and ``explain``."""

from __future__ import annotations

import re
import shutil
import textwrap
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from .analyze import Analyzer, Finding, ago
from .prompt import Prompt
from .rules import SPOKEN
from .store import Record
from .usage import Usage

if TYPE_CHECKING:
    from .plan import Outcome, Proposal

RESET, BOLD, DIM, RED, GREEN, YELLOW, CYAN = (
    "\033[0m",
    "\033[1m",
    "\033[2m",
    "\033[31m",
    "\033[32m",
    "\033[33m",
    "\033[36m",
)

STATUS = {
    "hit": ("hit", GREEN),
    "cold": ("cold", CYAN),
    "partial": ("PARTIAL", YELLOW),
    "miss": ("MISS", RED),
    "uncached": ("uncached", DIM),
    "error": ("error", RED),
    "skipped": ("skipped", DIM),
}

LABELS = {
    "timestamp": "a timestamp changed",
    "uuid": "a UUID changed",
    "id": "an ID changed",
    "number": "a number changed",
    "whitespace": "whitespace changed",
    "key_order": "JSON key order changed",
    "reordered": "items reordered",
    "system": "the system prompt changed",
    "history_edited": "an earlier message changed",
    "edited": "content changed",
    "structure": "blocks inserted or replaced",
    "removed": "blocks removed",
    "tool_changed": "a tool definition changed",
    "tools_reordered": "tools reordered",
    "tool_added": "the tool list changed",
    "tool_removed": "the tool list changed",
    "model": "model switched mid-conversation",
    "speed": "speed changed",
    "tool_choice": "tool_choice changed",
    "images": "first image added",
    "thinking": "thinking/effort changed",
    "format": "output schema changed",
    "settings": "a setting changed",
    "cache_key": "prompt_cache_key changed",
    "message_options": "message options changed",
    "truncated": "the oldest messages dropped",
    "thinking_dropped": "earlier thinking left out by the API",
    "withheld": "reasoning left out by the API",
    "compaction": "history compacted",
    "attribution": "Claude Code's attribution line changed",
    "expired": "cache entry expired between requests",
    "pending": "sent before the cache entry was readable (parallel requests)",
    "lookback": "breakpoint beyond the 20-block lookback",
    "after_breakpoint": "no breakpoint after the shared prefix",
    "inside_block": "the shared part ends inside a block",
    "unmarked": "an earlier breakpoint left out",
    "longer_ttl": "a longer TTL asked for",
    "context_editing": "history cleared by context editing",
    "no_cache_control": "no cache_control in the request",
    "no_breakpoint": "explicit caching without a breakpoint",
    "provider": "the provider read less than the rules allow",
    "bound": "thinking bound to a different conversation",
    "thinking_gap": "thinking left out between other thinking",
}


PLAN = "`cachetap plan` calculates what to change, and what that saves."


def _wrapped(text: str, first: str, indent: int) -> list[str]:
    """The text in lines of up to 104 characters, or of what the terminal has if that is less."""
    width = max(min(104, shutil.get_terminal_size((104, 24)).columns) - indent, 40)
    lines = textwrap.wrap(text, width, break_long_words=False, break_on_hyphens=False)
    return [(first if i == 0 else " " * indent) + line for i, line in enumerate(lines)]


class Style:
    def __init__(self, color: bool) -> None:
        self.color = color

    def __call__(self, text: str, *codes: str) -> str:
        if not self.color or not codes:
            return text
        return "".join(codes) + text + RESET


def lost_text(value: float | None, tokens: int) -> str:
    """Money lost, or the tokens lost when the model has no price."""
    return money(value) if value is not None else f"{tokens:,} tok"


def money(value: float | None) -> str:
    if value is None:
        return "$?"
    if value >= 100:
        return f"${value:,.0f}"
    if value >= 1:
        return f"${value:,.2f}"
    return f"${value:.4f}"


def host(upstream: str) -> str:
    """Its address, without what a URL can hold besides."""
    return urlsplit(upstream).netloc.rpartition("@")[2]


def clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


def read_share(findings: Iterable[Finding]) -> float | None:
    """How much of the prompt tokens was read from the cache; None when no server said."""
    analyzed = [f for f in findings if f.usage is not None]
    told = [f.usage for f in analyzed if f.usage is not None and not f.silent]
    if analyzed and not told:
        return None
    return sum(u.cache_read for u in told) / (sum(u.prompt for u in told) or 1)


def share_text(value: float | None) -> str:
    return "not reported" if value is None else f"{value:.1%}"


def _reads_and_writes(f: Finding, u: Usage) -> str:
    text = "read ?" if f.silent else f"read {u.cache_read:,}"
    if f.api != "anthropic" and not u.cache_write and f.rules != "openai-5.6":
        return text  # writes are free there, and not reported
    text += f" · wrote {u.cache_write:,}"
    if len(u.written) > 1:
        return text + " (" + ", ".join(f"{ttl} {n:,}" for ttl, n in u.written.items()) + ")"
    return text + "".join(f" ({ttl})" for ttl in u.written if ttl in ("1h", "12h"))


def _usage_line(f: Finding) -> str:
    u = f.usage
    return f"{_reads_and_writes(f, u)} · new {u.input:,} · out {u.output:,}" if u is not None else ""


def live_line(rec: Record, f: Finding, style: Style, advice: bool = True) -> str:
    """The line the proxy prints as each request completes; for a miss, also why, and what helps."""
    if f.status == "skipped" and f.usage is None:
        return ""
    label, color = STATUS.get(f.status, (f.status, ""))
    parts = [
        style(f"#{rec.id:<3}", BOLD),
        clock(rec.started),
        f"{(f.model or rec.model or '?')[:28]:<17}",
        style(f"{label:<8}", color, BOLD) if f.status in ("miss", "partial") else style(f"{label:<8}", color),
    ]
    if f.usage is not None:
        parts.append(_usage_line(f))
        parts.append(money(f.cost))
    if f.ttft is not None:
        parts.append(f"ttft {f.ttft:.2f}s")
    if f.lost:
        parts.append(style(f"≈{money(f.lost)} lost", RED))
    line = "  ".join(p for p in parts if p)
    if f.status == "error" and f.cause is None:
        line += "\n     " + style(f.message[:300], DIM)
    elif f.status in ("miss", "partial", "error") and f.message:
        line += "\n     " + f.message
        if f.change is not None and f.cause in (f.change.kind, "bound") and f.change.old:
            line += "\n       " + style("- " + f.change.old, RED)
            line += "\n       " + style("+ " + f.change.new, GREEN)
        if f.fix and advice:
            line += "".join("\n" + style(part, DIM) for part in _wrapped(f.fix, "     fix: ", 10))
    return line


def label(f: Finding) -> str:
    """How the report groups a finding's cause."""
    change = f.change
    cause = change.kind if f.cause == "bound" and change is not None else f.cause or ""
    base = LABELS.get(cause, cause.replace("_", " "))
    if (
        change is not None
        and cause == change.kind
        and cause not in ("tools_reordered", "tool_added", "tool_removed")
    ):
        path = change.path
        if change.region != "system":  # a system message stays where it is; others are one group
            path = re.sub(r"(messages|input)\[\d+\]", r"\1[…]", path)
        return f"{base} in `{path}`"
    return base


@dataclass
class Group:
    label: str
    lost: float = 0.0
    tokens: int = 0
    ids: list[int] = field(default_factory=list)
    fix: str = ""


@dataclass
class ModelRow:
    """One model's totals in the report."""

    model: str
    requests: int
    prompt_tokens: int
    read_share: float | None  # None when the server never said
    cost: float | None  # None when no request of this model had a known price
    lost: float | None  # likewise
    lost_tokens: int  # prompt tokens that could have been cache reads
    unread: int  # requests whose cache writes no later request read
    premium: float  # what those unread writes cost over plain input

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def grouped(findings: Iterable[Finding]) -> list[Group]:
    """Those with the same cause together, the most expensive cause first."""
    groups: dict[str, Group] = {}
    for f in findings:
        g = groups.setdefault(label(f), Group(label(f), fix=f.fix or ""))
        g.lost += f.lost or 0.0
        g.tokens += f.lost_tokens
        g.ids.append(f.rid)
    return sorted(groups.values(), key=lambda g: (-g.lost, -g.tokens))


def refused(findings: Iterable[Finding]) -> list[Group]:
    """Requests that failed because of the thinking they sent back, by what had changed before it."""
    return grouped(f for f in findings if f.cause == "bound")


def summarize(findings: Sequence[Finding]) -> tuple[list[ModelRow], list[Group]]:
    models: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    requests: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        if f.usage is None:
            continue
        m = models[f.model or "?"]
        requests[f.model or "?"].append(f)
        m["prompt"] += f.usage.prompt
        m["cost"] += f.cost or 0.0
        m["unknown"] += f.cost is None
        m["lost"] += f.lost or 0.0
        m["lost_tokens"] += f.lost_tokens
        m["premium"] += f.premium
        m["unread"] += f.unread
    rows = [
        ModelRow(
            model=model,
            requests=len(requests[model]),
            prompt_tokens=int(m["prompt"]),
            read_share=read_share(requests[model]),
            cost=None if m["unknown"] == len(requests[model]) else m["cost"],
            lost=None if m["unknown"] == len(requests[model]) else m["lost"],
            lost_tokens=int(m["lost_tokens"]),
            unread=int(m["unread"]),
            premium=m["premium"],
        )
        for model, m in sorted(models.items(), key=lambda kv: -kv[1]["cost"])
    ]
    missed = [f for f in findings if f.usage is not None and f.cause and f.status in ("miss", "partial")]
    return rows, grouped(missed)


def _ids(g: Group) -> str:
    return " ".join(f"#{i}" for i in g.ids[:4]) + (" …" if len(g.ids) > 4 else "")


REFUSED = "Refused, because thinking that is sent back is bound to what came before it"


def _refusals(findings: Sequence[Finding], style: Style) -> list[str]:
    out = []
    for g in refused(findings)[:12]:
        out.append(f"  {len(g.ids):>9} × {g.label} {style(_ids(g), DIM)}")
        out += [style(line, DIM) for line in _wrapped(g.fix, " " * 14, 14)]
    return ["", style(REFUSED, BOLD), *out] if out else []


def failures(findings: Iterable[Finding]) -> str:
    ids = [f.rid for f in findings if f.status == "error"]
    if not ids:
        return ""
    named = ", ".join(f"#{i}" for i in ids[:8]) + (", …" if len(ids) > 8 else "")
    return f"{len(ids)} request{'s' * (len(ids) > 1)} failed upstream: {named}"


def report(findings: Sequence[Finding], records: dict[int, Record], style: Style, source: str = "") -> str:
    analyzed = [f for f in findings if f.usage is not None]
    failed = failures(findings)
    if not analyzed:
        where = f" in {source}" if source else ""
        if not failed:
            return f"cachetap: no generation requests recorded yet{where}."
        return "\n".join([f"cachetap: no answers to analyze{where}. {failed}", *_refusals(findings, style)])
    start = min(records[f.rid].started for f in analyzed)
    end = max(records[f.rid].finished or records[f.rid].started for f in analyzed)
    rows, groups = summarize(findings)
    out = [
        style("cachetap", BOLD)
        + f": {len(analyzed)} requests, {clock(start)} → {clock(end)} ({ago(end - start)})"
        + (f", {source}" if source else ""),
        "",
    ]
    header = (
        f"{'model':<28} {'requests':>8} {'prompt tokens':>14} {'read from cache':>16} "
        f"{'cost':>10} {'lost':>10}"
    )
    out.append(style(header, DIM))
    for r in rows:
        out.append(
            f"{r.model[:28]:<28} {r.requests:>8,} {r.prompt_tokens:>14,} "
            f"{share_text(r.read_share):>16} {money(r.cost):>10} {lost_text(r.lost, r.lost_tokens):>10}"
        )
    statuses: defaultdict[str, int] = defaultdict(int)
    for f in analyzed:
        statuses[f.status] += 1
    out.append("")
    out.append(
        "  ".join(
            style(f"{STATUS[s][0]} {statuses[s]}", STATUS[s][1])
            for s in ("hit", "partial", "miss", "cold", "uncached", "skipped", "error")
            if statuses.get(s)
        )
    )
    if groups:
        out.append("")
        out.append(style("Where the cache fell short", BOLD) + style(" (by money lost)", DIM))
        for g in groups[:12]:
            lost = lost_text(g.lost or None, g.tokens)
            out.append(f"  {lost:>9}  {g.label:<58} {len(g.ids):>4} × {style(_ids(g), DIM)}")
        top = groups[0]
        out.append("")
        out += _wrapped(top.fix, style("Biggest fix: ", BOLD), 13)
        out.append(style(f"`cachetap explain {top.ids[0]}` shows the change. {PLAN}", DIM))
    out += _refusals(findings, style)
    silent = [f for f in analyzed if f.silent and f.status == "skipped"]
    if silent:
        out.append("")
        out.append(f"{len(silent)} requests may have read from the cache: the server does not say.")
        out += _wrapped(silent[0].fix or "", "", 0)
    elif not groups:
        out.append("")
        out.append(style("No cache misses to explain.", GREEN))
    unread = sum(r.unread for r in rows)
    premium = sum(r.premium for r in rows)
    if unread:
        text = (
            f"{unread} requests wrote cache entries no later request read ({money(premium)} of write "
            "premium). A conversation's last turn always does; if most requests do, the breakpoint sits "
            "after content that differs per request."
        )
        out += ["", *(style(line, DIM) for line in _wrapped(text, "", 0))]
    if failed:
        out.append(style(failed, DIM))
    return "\n".join(out)


# -- plan ---------------------------------------------------------------------------

ASSUMED = (
    "Costs are what the same prompts, sent at the same times, would have cost by the provider's rules. "
    "The model's answers may change with the prompts."
)


def amount(p: Proposal, value: float) -> str:
    return money(value) if p.priced else f"{value:,.0f} tok"


def backtest(p: Proposal) -> str:
    """How close the rules come to the real bill."""
    rules, bill = amount(p, p.forecast), amount(p, p.billed)
    if p.priced:
        text = f"Replayed as it was, the rules give {rules}; the bill says {bill}."
    else:
        text = f"Replayed as it was, the rules leave {rules} to process; the server says {bill}."
    if abs(p.error) > 0.03:
        text += (
            f" That is {abs(p.error):.0%} {'less' if p.error < 0 else 'more'}: the savings hold only as far "
            "as the provider keeps to its rules."
        )
    if p.warm:
        text += f" {p.warm} of them read what nothing in the recording had written; this is taken as given."
    return text


def lifetimes_text(p: Proposal) -> str:
    """The answer to: 5 minutes, or an hour?"""
    ttl = p.lifetimes
    if p.requests < 2 or p.minimum:
        return ""
    if ttl is None:
        return {
            "anthropic": "",
            "openai": "Before GPT-5.6, OpenAI decides where to cache and for how long.",
            "openai-5.6": "Chat Completions keeps entries for 30 minutes. 12 hours take the Responses API.",
        }.get(p.rules, "This server caches every prefix it sees: there are no breakpoints to place.")
    short, long = SPOKEN[ttl.short], SPOKEN[ttl.long]
    more = ttl.cost_long - ttl.cost_short
    if abs(more) < 0.005 * p.forecast:
        verdict = "makes no difference"
    else:
        verdict = f"would cost {amount(p, more)} more" if more > 0 else f"saves {amount(p, -more)}"
    when = f"{ttl.between} of {ttl.requests} requests came {short} to {long} after the one they go on from"
    if not ttl.between:
        when = f"no request came {short} to {long} after the one it goes on from"
    return f"Keeping cache entries for {long} instead of {short} {verdict}: {when}."


def together(p: Proposal) -> str:
    share = f"{p.saved / p.forecast:.0%}"
    if not p.priced:
        return f"Together {p.saved:,.0f} fewer tokens to process, or {share}."
    text = f"Together the prompts cost {money(p.saved)} less, or {share}."
    return text + (f" The output stays at {money(p.output)}." if p.output else "")


def nothing(p: Proposal) -> str:
    """Why there is no step."""
    if p.requests < 2:
        return "One request: there is nothing it could have read from the cache."
    if p.minimum:
        return f"Nothing to change: a prompt needs {p.minimum:,} tokens to be cached, and none has as many."
    text = "Nothing to change."
    return f"{text} None of the {p.tried - 1} other versions tried is 1% cheaper." if p.tried > 1 else text


def remaining(p: Proposal) -> list[Group]:
    """The misses that no step repairs, if they matter."""
    return [g for g in p.left if (g.lost if p.priced else g.tokens) >= 0.01 * p.forecast][:5]


def unrepaired(p: Proposal) -> str:
    return f"What {'these edits do' if p.steps else 'editing does'} not repair"


def left_out(outcome: Outcome) -> str:
    return ", ".join(f"{n} that {why}" for why, n in outcome.left_out.items())


def proposals(outcome: Outcome, style: Style, source: str = "") -> str:
    """What ``cachetap plan`` prints."""
    count = sum(p.requests for p in outcome.proposals)
    out = [style("cachetap plan", BOLD) + f": {count:,} requests" + (f", {source}" if source else "")]
    for p in outcome.proposals:
        out += ["", *_proposal(p, style)]
    out.append("")
    if outcome.left_out:
        out.append(style(f"Not replayed: {left_out(outcome)}.", DIM))
    out += [style(line, DIM) for line in _wrapped(ASSUMED, "", 0)]
    return "\n".join(out)


def _proposal(p: Proposal, style: Style) -> list[str]:
    out = [style(p.model, BOLD) + f": {p.requests:,} requests to {host(p.upstream)}"]
    out += _wrapped(backtest(p), "  ", 2)
    out.append("")
    if p.steps:
        out.append(style(f"  {'prompts' if p.priced else 'to process':>10} {'saved':>16}", DIM))
        rows = [(p.forecast, "", "as it was")]
        rows += [
            (s.cost, f"{amount(p, s.saved)} {s.saved / p.forecast:>4.0%}", f"{n}. {s.title}")
            for n, s in enumerate(p.steps, 1)
        ]
        for cost, saved, title in rows:
            bar = f"{'█' * max(1, round(20 * cost / p.forecast)):<20}"
            line = f"  {amount(p, cost):>10} {style(f'{saved:>16}', GREEN)}  {style(bar, CYAN)}  "
            out += _wrapped(title, line, 53)
        out += ["", "  " + together(p)]
        for n, s in enumerate(p.steps, 1):
            out.append("")
            for k, line in enumerate(s.todo):
                out += _wrapped(line, "  " + style(f"{n}. ", BOLD) if k == 0 else "     ", 5)
    else:
        out.append("  " + style(nothing(p), GREEN))
    if lifetimes_text(p):
        out += ["", *_wrapped(lifetimes_text(p), "  ", 2)]
    if remaining(p):
        out += ["", "  " + style(unrepaired(p), BOLD)]
        for g in remaining(p):
            lost = lost_text(g.lost if p.priced else None, g.tokens)
            out.append(f"  {lost:>10}  {g.label}, {len(g.ids)} × {style(_ids(g), DIM)}")
            out += [style(line, DIM) for line in _wrapped(g.fix, " " * 14, 14)]
    return out


# -- explain ------------------------------------------------------------------------


def _rows(prompt: Prompt) -> list[tuple[str, int, int]]:
    """``(label, first, last)`` segment ranges: all tools together, each system block, each message."""
    rows: list[tuple[str, int, int]] = []
    for i, s in enumerate(prompt.segments):
        if s.kind == "param":
            continue
        if s.path.startswith(("tools", "functions")):
            key = "tools"
        else:
            m = re.match(r"((?:messages|input)\[\d+\])", s.path)
            key = m.group(1) if m else s.path
        if rows and rows[-1][0] == key:
            rows[-1] = (key, rows[-1][1], i)
        else:
            rows.append((key, i, i))
    return rows


def _role(prompt: Prompt, first: int) -> str:
    kind = prompt.segments[first].kind
    if kind == "tool":
        return ""
    return kind.split(".")[0]


def layout(prompt: Prompt, f: Finding, analyzer: Analyzer | None, style: Style) -> list[str]:
    plan = analyzer.plans.get(f.rid) if analyzer else None
    marks: dict[int, list[str]] = defaultdict(list)
    for b, ttl in prompt.breakpoints.items():
        marks[b].append(style(f"◆ breakpoint {ttl}", CYAN))
    if plan is not None and plan.read_at >= 0:
        marks[plan.read_at].append(style("◀ cache read ends here", GREEN))
    change = f.change
    diverged = plan.shared if plan is not None and change is not None else None
    rows = _rows(prompt)
    out = [style(f"prompt, in the order the cache sees it (≈{prompt.tokens[-1]:,.0f} tokens):", DIM)]
    keep = set()
    for n, (_, first, last) in enumerate(rows):
        if n < 6 or n >= len(rows) - 4 or any(marks.get(i) for i in range(first, last + 1)):
            keep.add(n)
        if diverged is not None and first <= diverged <= last:
            keep.add(n)
    skipped = 0
    for n, (key, first, last) in enumerate(rows):
        if n not in keep:
            skipped += 1
            continue
        if skipped:
            out.append(style(f"{'':>10}  … {skipped} more", DIM))
            skipped = 0
        tokens = prompt.tokens_through(last) - prompt.tokens_before(first)
        name = f"{key}[0..{last - first}]" if key == "tools" else key
        role = _role(prompt, first)
        notes = [m for i in range(first, last + 1) for m in marks.get(i, [])]
        if diverged is not None and first <= diverged <= last:
            notes.insert(0, style(f"✗ differs from #{f.ancestor} here", RED, BOLD))
        out.append(f"{tokens:>10,.0f}  {name:<24} {role:<10} {'  '.join(notes)}")
    if skipped:
        out.append(style(f"{'':>10}  … {skipped} more", DIM))
    return out


def explain(
    rec: Record,
    f: Finding,
    prompt: Prompt | None,
    analyzer: Analyzer | None,
    style: Style,
) -> str:
    label_, color = STATUS.get(f.status, (f.status, ""))
    response = analyzer.responses.get(rec.id) if analyzer else None
    out = [
        style(f"#{rec.id}", BOLD)
        + f"  {rec.method} {rec.path}  →  {rec.upstream}  "
        + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rec.started)),
    ]
    facts = [f.model or rec.model or "?", "streamed" if rec.stream else "not streamed"]
    if rec.status is not None:
        facts.append(f"HTTP {rec.status}")
    if f.ttft is not None:
        facts.append(f"first token {f.ttft:.2f}s")
    if f.duration is not None:
        facts.append(f"total {f.duration:.2f}s")
    if f.rules:
        facts.append(f"{f.rules} caching rules")
    out.append("  " + " · ".join(facts))
    if rec.injected:
        out.append(
            style("  (cachetap asked this stream for usage; the client did not see the extra chunk)", DIM)
        )
    out.append("")
    if f.usage is not None:
        u = f.usage
        out.append(
            f"usage    {_reads_and_writes(f, u)}"
            + f" · uncached {u.input:,} · output {u.output:,}"
            + (f" (reasoning {u.reasoning:,})" if u.reasoning else "")
        )
        line = f"cost     {money(f.cost)}"
        if f.lost:
            line += style(f"   ≈{money(f.lost)} lost to the cause below", RED)
        out.append(line)
        calls = len(response.calls) if response is not None else 1
        out.append(
            style(
                f"cache    expected to read ≈{f.expected:,} · could have read ≈{f.possible:,} "
                f"· read {'?' if f.silent else f'{f.read:,}'}"
                + (f" (the first of {calls} model calls)" if calls > 1 else ""),
                DIM,
            )
        )
        out.append("")
    out.append(style(f"{label_}: ", color, BOLD) + f.message)
    shown = f.change is not None and (f.cause in (f.change.kind, "bound") or f.status in ("hit", "cold"))
    if shown and f.change is not None and (f.change.old or f.change.new):
        out.append("  " + style("- " + f.change.old, RED))
        out.append("  " + style("+ " + f.change.new, GREEN))
    for note in f.notes:
        out += [style(line, DIM) for line in _wrapped(note, "  · ", 4)]
    if f.fix:
        out += _wrapped(f.fix, "  " + style("fix: ", BOLD), 7)
    if f.unread:
        out.append(
            style(f"  no later request read what this one wrote ({money(f.premium)} of write premium)", DIM)
        )
    if response is not None and response.diagnostics is not None:
        out.append("")
        out.append(style("the API's own cache diagnostics: ", BOLD) + str(response.diagnostics)[:600])
    if prompt is not None and f.usage is not None:
        out.append("")
        out.extend(layout(prompt, f, analyzer, style))
    return "\n".join(out)


def findings_table(findings: Iterable[Finding], style: Style, limit: int = 40) -> str:
    rows = [f for f in findings if f.usage is not None]
    out = []
    for f in rows[-limit:]:
        label_, color = STATUS.get(f.status, (f.status, ""))
        lost = style(f"≈{money(f.lost)}", RED) if f.lost else ""
        out.append(
            f"#{f.rid:<5} {clock(f.started)}  {style(f'{label_:<8}', color)} {_usage_line(f):<52} "
            f"{money(f.cost):>9} {lost}"
        )
    return "\n".join(out)
