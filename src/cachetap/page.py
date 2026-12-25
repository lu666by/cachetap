"""A self-contained HTML report: one file, no scripts from anywhere else."""

from __future__ import annotations

import html
import re
import time
from collections.abc import Sequence

from .analyze import Finding
from .plan import Outcome, Proposal
from .report import (
    ASSUMED,
    LABELS,
    REFUSED,
    amount,
    backtest,
    failures,
    host,
    left_out,
    lifetimes_text,
    lost_text,
    money,
    nothing,
    read_share,
    refused,
    remaining,
    share_text,
    summarize,
    together,
    unrepaired,
)
from .store import Record

CSS = """
:root { color-scheme: light dark; --read: #2f9e44; --write: #e8a317; --new: #8a8f98; --miss: #e03131; --cost: #4c6ef5;
  --good: #237a35; --bad: #c92a2a; --link: #3b5bdb;
  --fg: #1b1d21; --muted: #6b7079; --line: #e3e5e8; --bg: #ffffff; --panel: #f6f7f9; }
@media (prefers-color-scheme: dark) { :root { --read: #26843a; --write: #ce8e0e;
  --good: #51cf66; --bad: #ff6b6b; --link: #91a7ff;
  --fg: #e6e7ea; --muted: #9a9fa8; --line: #2c2f35; --bg: #131417; --panel: #1b1d21; } }
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--fg);
  background: var(--bg); }
main { max-width: 1180px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 15px; margin: 32px 0 10px; }
h3 { font-size: 14px; margin: 20px 0 4px; } h3 .muted { font-weight: 400; } p { margin: 6px 0 10px; max-width: 78ch; }
code { font: 12px ui-monospace, Consolas, monospace; background: var(--panel); border-radius: 4px; padding: 1px 4px;
  overflow-wrap: anywhere; }
a { color: var(--link); }
.muted { color: var(--muted); }
.wide { overflow-x: auto; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-top: 20px; }
.tile { background: var(--panel); border-radius: 8px; padding: 12px 14px; }
.tile b { display: block; font-size: 22px; font-variant-numeric: tabular-nums; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-weight: 600; color: var(--muted); font-size: 12px; }
td.n, th.n { text-align: right; white-space: nowrap; }
.cost { width: 34%; } .cost i { display: inline-block; height: 10px; border-radius: 0 4px 4px 0; background: var(--cost);
  margin-right: 6px; min-width: 2px; }
.model { white-space: nowrap; max-width: 24ch; overflow: hidden; text-overflow: ellipsis; }
.status { font-weight: 600; font-size: 12px; text-transform: uppercase; }
.hit { color: var(--good); } .miss, .partial, .error { color: var(--bad); } .cold, .uncached, .skipped { color: var(--muted); }
pre { margin: 6px 0 0; white-space: pre-wrap; word-break: break-word; font: 12px/1.45 ui-monospace, Consolas, monospace; }
.del { color: var(--bad); } .add { color: var(--good); }
details summary { cursor: pointer; }
svg { display: block; } svg text { fill: var(--muted); font-size: 11px; }
.legend span { display: inline-block; margin-right: 14px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
@media (max-width: 760px) { main { padding: 20px 14px 48px; } table { display: block; overflow-x: auto; }
  .text { min-width: 220px; } }
"""


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def _prose(text: str) -> str:
    """Escaped, with what stands between backticks set as code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", _e(text))


def _chart(findings: Sequence[Finding], room: int = 1130, height: int = 220) -> str:
    """One bar per request. It scrolls where the bars, which stay visible, need more than the page has."""
    rows = [f for f in findings if f.usage is not None]
    if not rows:
        return ""
    peak = max(f.usage.prompt for f in rows if f.usage) or 1
    left = 16 + 6 * len(f"{peak:,}")
    bar = max(2.0, min(24.0, (room - left) / len(rows)), min(64.0, (860 - left) / len(rows)))
    gap = max(2.0, bar / 8) if bar > 8 else 1.0 if bar > 3 else 0.0
    width = left + len(rows) * bar
    named = bar >= 52  # room for a number under each bar, and for what a miss cost above it
    top, base = 28 if named else 14, height - 22
    span = base - top
    parts = [
        f'<div class="wide"><svg width="{width:.0f}" height="{height}" role="img" '
        'aria-label="prompt tokens per request">'
    ]
    parts.append(f'<line x1="{left - 4}" y1="{base}" x2="{width:.0f}" y2="{base}" stroke="var(--line)"/>')
    for level, value in ((top + 4, peak), (base, 0)):
        parts.append(f'<text x="{left - 8}" y="{level}" text-anchor="end">{value:,}</text>')
    for n, f in enumerate(rows):
        u = f.usage
        assert u is not None
        x = left + n * bar
        y = float(base)
        read = "?" if f.silent else f"{u.cache_read:,}"
        title = f"#{f.rid} {f.status}: read {read}, wrote {u.cache_write:,}, new {u.input:,}" + (
            f" — {f.message}" if f.status in ("miss", "partial") else ""
        )
        parts.append(f"<g><title>{_e(title)}</title>")
        for value, color in ((u.cache_read, "--read"), (u.cache_write, "--write"), (u.input, "--new")):
            h = value / peak * span
            if h <= 0:
                continue
            y -= h
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(bar - gap, 0.6):.1f}" height="{h:.1f}" fill="var({color})"/>'
            )
        middle = f'x="{x + (bar - gap) / 2:.1f}" text-anchor="middle"'
        if f.status in ("miss", "partial") and f.cause:
            parts.append(
                f'<circle cx="{x + (bar - gap) / 2:.1f}" cy="{y - 5:.1f}" r="2.6" fill="var(--miss)"/>'
            )
            if named:
                lost = _e(lost_text(f.lost, f.lost_tokens))
                parts.append(f'<text {middle} y="{y - 12:.1f}" style="fill:var(--fg)">{lost}</text>')
        if named:
            parts.append(f'<text {middle} y="{height - 4}">#{f.rid}</text>')
        parts.append("</g>")
    if not named:
        parts.append(f'<text x="{left}" y="{height - 4}">#{rows[0].rid}</text>')
        parts.append(f'<text x="{width:.0f}" y="{height - 4}" text-anchor="end">#{rows[-1].rid}</text>')
    parts.append("</svg></div>")
    return "".join(parts)


def _changes(outcome: Outcome) -> list[str]:
    """What ``cachetap plan`` says."""
    out = ["<h2>What to change</h2>"]
    for p in outcome.proposals:
        out.append(
            f"<h3>{_e(p.model)} <span class=muted>· {p.requests:,} requests to {_e(host(p.upstream))}</span></h3>"
            f"<p class=muted>{_prose(backtest(p))}</p>"
        )
        if p.steps:
            unit = "the prompts cost" if p.priced else "tokens to process"
            out.append(f"<table><tr><th>step</th><th>{unit}</th><th class=n>saved</th></tr>")
            out.append(f"<tr><td class=text>as it was</td>{_bar(p, p.forecast)}<td></td></tr>")
            for n, s in enumerate(p.steps, 1):
                todo = "".join(f"<div class=muted>{_prose(line)}</div>" for line in s.todo)
                out.append(
                    f"<tr><td class=text>{n}. {_prose(s.title)}{todo}</td>{_bar(p, s.cost)}"
                    f"<td class=n>{_e(amount(p, s.saved))}<div class=muted>{s.saved / p.forecast:.0%}</div></td></tr>"
                )
            out.append(f"</table><p>{_e(together(p))}</p>")
        else:
            out.append(f"<p>{_e(nothing(p))}</p>")
        if lifetimes_text(p):
            out.append(f"<p>{_e(lifetimes_text(p))}</p>")
        rest = remaining(p)
        if rest:
            out.append(f"<p>{unrepaired(p)}:</p><ul>")
            for g in rest:
                lost = _e(lost_text(g.lost if p.priced else None, g.tokens))
                out.append(
                    f'<li>{_prose(g.label)}, {len(g.ids)} ×, <span class="miss">{lost}</span>'
                    f"<br><span class=muted>{_prose(g.fix)}</span></li>"
                )
            out.append("</ul>")
    skipped = f"Not replayed: {left_out(outcome)}. " if outcome.left_out else ""
    out.append(f"<p class=muted>{_e(skipped + ASSUMED)}</p>")
    return out


def _bar(p: Proposal, cost: float) -> str:
    share = 60 * cost / p.forecast  # the number stands beside it
    return f'<td class="cost"><i style="width:{share:.1f}%"></i>{_e(amount(p, cost))}</td>'


def render(
    findings: Sequence[Finding], records: dict[int, Record], source: str = "", outcome: Outcome | None = None
) -> str:
    analyzed = [f for f in findings if f.usage is not None]
    rows, groups = summarize(findings)
    cost = sum(f.cost or 0.0 for f in analyzed)
    priced = any(f.cost is not None for f in analyzed)
    share = share_text(read_share(analyzed))
    lost = lost_text(
        sum(f.lost or 0.0 for f in analyzed) if priced else None, sum(f.lost_tokens for f in analyzed)
    )
    misses = sum(1 for f in analyzed if f.status in ("miss", "partial"))
    when = ""
    if analyzed:
        start = min(records[f.rid].started for f in analyzed)
        end = max(records[f.rid].finished or records[f.rid].started for f in analyzed)
        fmt = "%Y-%m-%d %H:%M"
        when = f"{time.strftime(fmt, time.localtime(start))} → {time.strftime(fmt, time.localtime(end))}"
    out = [
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8>",
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>cachetap report</title><style>{CSS}</style></head><body><main>",
        "<h1>cachetap report</h1>",
        f'<div class="muted">{_e(when)}{" · " + _e(source) if source else ""}</div>',
        '<div class="tiles">',
        f"<div class=tile><span class=muted>requests</span><b>{len(analyzed):,}</b></div>",
        f"<div class=tile><span class=muted>read from cache</span><b>{share}</b></div>",
        f"<div class=tile><span class=muted>cost</span><b>{_e(money(cost if priced else None))}</b></div>",
        f'<div class=tile><span class=muted>lost to misses</span><b class="miss">{_e(lost)}</b></div>',
        f"<div class=tile><span class=muted>misses explained</span><b>{misses:,}</b></div>",
        "</div>",
        "<h2>Prompt tokens per request</h2>",
        '<div class="legend muted"><span><i style="background:var(--read)"></i>read from cache</span>'
        '<span><i style="background:var(--write)"></i>written to cache</span>'
        '<span><i style="background:var(--new)"></i>not cached</span>'
        '<span><i style="background:var(--miss);border-radius:50%"></i>miss, and what it cost</span></div>',
        _chart(findings),
    ]
    if groups:
        out.append(
            "<h2>Where the cache fell short</h2><table><tr><th>cause</th>"
            "<th class=n>requests</th><th class=n>lost</th><th>fix</th></tr>"
        )
        for g in groups:
            ids = " ".join(f'<a href="#r{i}">#{i}</a>' for i in g.ids[:6])
            out.append(
                f"<tr><td>{_prose(g.label)}<div class=muted>{ids}</div></td><td class=n>{len(g.ids)}</td>"
                f'<td class="n miss">{_e(lost_text(g.lost or None, g.tokens))}</td>'
                f"<td class=text>{_prose(g.fix)}</td></tr>"
            )
        out.append("</table>")
    stopped = refused(findings)
    if stopped:
        out.append(
            f"<h2>{REFUSED}</h2><table><tr><th>what changed</th><th class=n>requests</th><th>fix</th></tr>"
        )
        for g in stopped:
            ids = " ".join(f"#{i}" for i in g.ids[:6])
            out.append(
                f"<tr><td>{_prose(g.label)}<div class=muted>{ids}</div></td><td class=n>{len(g.ids)}</td>"
                f"<td class=text>{_prose(g.fix)}</td></tr>"
            )
        out.append("</table>")
    if outcome is not None and outcome.proposals:
        out += _changes(outcome)
    out.append(
        "<h2>By model</h2><table><tr><th>model</th><th class=n>requests</th>"
        "<th class=n>prompt tokens</th><th class=n>read from cache</th><th class=n>cost</th><th class=n>lost</th></tr>"
    )
    for r in rows:
        out.append(
            f"<tr><td>{_e(r.model)}</td><td class=n>{r.requests:,}</td><td class=n>{r.prompt_tokens:,}</td>"
            f"<td class=n>{share_text(r.read_share)}</td><td class=n>{_e(money(r.cost))}</td>"
            f"<td class=n>{_e(lost_text(r.lost, r.lost_tokens))}</td></tr>"
        )
    out.append("</table>")
    out.append(
        "<h2>Requests</h2><table><tr><th>#</th><th>time</th><th>model</th><th>status</th>"
        "<th class=n>read</th><th class=n>written</th><th class=n>not cached</th><th class=n>cost</th>"
        "<th>why</th></tr>"
    )
    for f in analyzed:
        u = f.usage
        assert u is not None
        why = _prose(f.message)
        if f.status in ("miss", "partial"):
            detail = []
            if f.change is not None and f.cause == f.change.kind and (f.change.old or f.change.new):
                detail.append(
                    f'<pre><span class="del">- {_e(f.change.old)}</span>\n<span class="add">+ {_e(f.change.new)}</span></pre>'
                )
            detail.extend(f'<div class="muted">{_prose(n)}</div>' for n in f.notes)
            if f.fix:
                detail.append(f'<div class="muted">fix: {_prose(f.fix)}</div>')
            why = f"<details><summary>{why}</summary>{''.join(detail)}</details>"
            if f.lost:
                why += f'<div class="miss">≈{_e(money(f.lost))} lost · {_e(LABELS.get(f.cause or "", f.cause or ""))}</div>'
        out.append(
            f'<tr id="r{f.rid}"><td>{f.rid}</td><td>{time.strftime("%H:%M:%S", time.localtime(f.started))}</td>'
            f'<td class=model title="{_e(f.model)}">{_e(f.model)}</td><td class="status {_e(f.status)}">{_e(f.status)}</td>'
            f"<td class=n>{'?' if f.silent else f'{u.cache_read:,}'}</td><td class=n>{u.cache_write:,}</td>"
            f"<td class=n>{u.input:,}</td>"
            f"<td class=n>{_e(money(f.cost))}</td><td class=text>{why}</td></tr>"
        )
    out.append("</table>")
    failed = failures(findings)
    if failed:
        out.append(f'<p class="muted">{_e(failed)}</p>')
    out.append(
        '<p class="muted">Generated by cachetap. This page quotes your prompts: share it only where they may go.</p>'
    )
    out.append("</main></body></html>")
    return "\n".join(out)
