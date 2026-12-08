"""Terminal output: the live line per request, the report, and ``explain``."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field

from .analyze import Analyzer, Finding, ago
from .prompt import Prompt
from .store import Record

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
    "message_options": "message options changed",
    "expired": "cache entry expired between requests",
    "pending": "sent before the cache entry was readable (parallel requests)",
    "lookback": "breakpoint beyond the 20-block lookback",
    "after_breakpoint": "no breakpoint after the shared prefix",
    "no_cache_control": "no cache_control in the request",
    "provider": "the provider read less than the rules allow",
}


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


def clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


def _usage_line(f: Finding) -> str:
    u = f.usage
    if u is None:
        return ""
    if f.api != "anthropic":  # only the Claude API bills (and reports) cache writes
        return f"read {u.cache_read:,} · new {u.input:,} · out {u.output:,}"
    wrote = f"{u.cache_write:,}" + (" (1h)" if u.write_1h and not u.write_5m else "")
    return f"read {u.cache_read:,} · wrote {wrote} · new {u.input:,} · out {u.output:,}"


def live_line(rec: Record, f: Finding, style: Style, detail: bool = True) -> str:
    """The line the proxy prints as each request completes."""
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
    if f.status == "error":
        line += "\n     " + style(f.message[:300], DIM)
    elif detail and f.status in ("miss", "partial") and f.message:
        line += "\n     " + f.message
        if f.change is not None and f.cause == f.change.kind and f.change.old:
            line += "\n       " + style("- " + f.change.old, RED)
            line += "\n       " + style("+ " + f.change.new, GREEN)
        if f.fix:
            line += "\n     " + style("fix: " + f.fix, DIM)
    return line


def label(f: Finding) -> str:
    """How the report groups a finding's cause."""
    cause = f.cause or ""
    base = LABELS.get(cause, cause.replace("_", " "))
    change = f.change
    if (
        change is not None
        and cause == change.kind
        and cause not in ("tools_reordered", "tool_added", "tool_removed")
    ):
        path = re.sub(r"(messages|input)\[\d+\]", r"\1[…]", change.path)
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
    read_share: float
    cost: float | None  # None when no request of this model had a known price
    lost: float | None  # likewise
    lost_tokens: int  # prompt tokens that could have been cache reads
    unread: int  # requests whose cache writes no later request read
    premium: float  # what those unread writes cost over plain input

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def summarize(findings: Sequence[Finding]) -> tuple[list[ModelRow], list[Group]]:
    models: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    groups: dict[str, Group] = {}
    for f in findings:
        if f.usage is None:
            continue
        m = models[f.model or "?"]
        m["requests"] += 1
        m["prompt"] += f.usage.prompt
        m["read"] += f.usage.cache_read
        m["written"] += f.usage.cache_write
        m["cost"] += f.cost or 0.0
        m["unknown"] += f.cost is None
        m["lost"] += f.lost or 0.0
        m["lost_tokens"] += f.lost_tokens
        m["premium"] += f.premium
        m["unread"] += f.unread
        if f.cause and f.status in ("miss", "partial"):
            key = label(f)
            g = groups.setdefault(key, Group(key, fix=f.fix or ""))
            g.lost += f.lost or 0.0
            g.tokens += f.lost_tokens
            g.ids.append(f.rid)
    rows = [
        ModelRow(
            model=model,
            requests=int(m["requests"]),
            prompt_tokens=int(m["prompt"]),
            read_share=m["read"] / m["prompt"] if m["prompt"] else 0.0,
            cost=None if m["unknown"] == m["requests"] else m["cost"],
            lost=None if m["unknown"] == m["requests"] else m["lost"],
            lost_tokens=int(m["lost_tokens"]),
            unread=int(m["unread"]),
            premium=m["premium"],
        )
        for model, m in sorted(models.items(), key=lambda kv: -kv[1]["cost"])
    ]
    return rows, sorted(groups.values(), key=lambda g: (-g.lost, -g.tokens))


def report(findings: Sequence[Finding], records: dict[int, Record], style: Style, source: str = "") -> str:
    analyzed = [f for f in findings if f.usage is not None]
    if not analyzed:
        return "cachetap: no generation requests recorded yet" + (f" in {source}" if source else "") + "."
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
            f"{r.read_share:>16.1%} {money(r.cost):>10} {lost_text(r.lost, r.lost_tokens):>10}"
        )
    statuses: defaultdict[str, int] = defaultdict(int)
    for f in analyzed:
        statuses[f.status] += 1
    out.append("")
    out.append(
        "  ".join(
            style(f"{STATUS[s][0]} {statuses[s]}", STATUS[s][1])
            for s in ("hit", "partial", "miss", "cold", "uncached", "error")
            if statuses.get(s)
        )
    )
    if groups:
        out.append("")
        out.append(style("Where the cache fell short", BOLD) + style(" (by money lost)", DIM))
        for g in groups[:12]:
            ids = " ".join(f"#{i}" for i in g.ids[:4]) + (" …" if len(g.ids) > 4 else "")
            lost = lost_text(g.lost or None, g.tokens)
            out.append(f"  {lost:>9}  {g.label:<58} {len(g.ids):>4} × {style(ids, DIM)}")
        top = groups[0]
        out.append("")
        out.append(style("Biggest fix: ", BOLD) + top.fix)
        out.append(style(f"Run `cachetap explain {top.ids[0]}` to see the change.", DIM))
    else:
        out.append("")
        out.append(style("No cache misses to explain.", GREEN))
    unread = sum(r.unread for r in rows)
    premium = sum(r.premium for r in rows)
    if unread:
        out.append("")
        out.append(
            style(
                f"{unread} requests wrote cache entries no later request read "
                f"({money(premium)} of write premium). "
                "A conversation's last turn always does; if most requests do, the breakpoint sits after "
                "content that differs per request.",
                DIM,
            )
        )
    errors = [f for f in findings if f.status == "error"]
    if errors:
        out.append(
            style(
                f"{len(errors)} requests failed upstream: " + ", ".join(f"#{f.rid}" for f in errors[:8]), DIM
            )
        )
    return "\n".join(out)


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
    if plan is not None and plan.read_seg >= 0 and f.usage and f.usage.cache_read:
        marks[plan.read_seg].append(style("◀ cache read ends here", GREEN))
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
        wrote = (
            f" · wrote {u.cache_write:,}"
            + (f" (5m {u.write_5m:,}, 1h {u.write_1h:,})" if u.write_5m and u.write_1h else "")
            if f.api == "anthropic"
            else ""
        )
        out.append(
            f"usage    read {u.cache_read:,}{wrote}"
            + f" · uncached {u.input:,} · output {u.output:,}"
            + (f" (reasoning {u.reasoning:,})" if u.reasoning else "")
        )
        line = f"cost     {money(f.cost)}"
        if f.lost:
            line += style(f"   ≈{money(f.lost)} lost to the cause below", RED)
        out.append(line)
        out.append(
            style(
                f"cache    expected to read ≈{f.expected:,} · could have read ≈{f.possible:,} "
                f"· read {u.cache_read:,}",
                DIM,
            )
        )
        out.append("")
    out.append(style(f"{label_}: ", color, BOLD) + f.message)
    shown = f.change is not None and (f.cause == f.change.kind or f.status in ("hit", "cold"))
    if shown and f.change is not None and (f.change.old or f.change.new):
        out.append("  " + style("- " + f.change.old, RED))
        out.append("  " + style("+ " + f.change.new, GREEN))
    for note in f.notes:
        out.append("  " + style("· " + note, DIM))
    if f.fix:
        out.append("  " + style("fix: ", BOLD) + f.fix)
    if f.unread:
        out.append(
            style(f"  no later request read what this one wrote ({money(f.premium)} of write premium)", DIM)
        )
    response = analyzer.responses.get(rec.id) if analyzer else None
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
