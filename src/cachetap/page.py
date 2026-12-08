"""A self-contained HTML report: one file, no scripts from anywhere else."""

from __future__ import annotations

import html
import time
from collections.abc import Sequence

from .analyze import Finding
from .report import LABELS, lost_text, money, summarize
from .store import Record

CSS = """
:root { color-scheme: light dark; --read: #2f9e44; --write: #e8a317; --new: #8a8f98; --miss: #e03131;
  --fg: #1b1d21; --muted: #6b7079; --line: #e3e5e8; --bg: #ffffff; --panel: #f6f7f9; }
@media (prefers-color-scheme: dark) { :root { --fg: #e6e7ea; --muted: #9a9fa8; --line: #2c2f35;
  --bg: #131417; --panel: #1b1d21; } }
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--fg);
  background: var(--bg); }
main { max-width: 1180px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 15px; margin: 32px 0 10px; }
.muted { color: var(--muted); }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-top: 20px; }
.tile { background: var(--panel); border-radius: 8px; padding: 12px 14px; }
.tile b { display: block; font-size: 22px; font-variant-numeric: tabular-nums; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-weight: 600; color: var(--muted); font-size: 12px; }
td.n, th.n { text-align: right; white-space: nowrap; }
.status { font-weight: 600; font-size: 12px; text-transform: uppercase; }
.hit { color: var(--read); } .miss, .partial, .error { color: var(--miss); } .cold, .uncached { color: var(--muted); }
pre { margin: 6px 0 0; white-space: pre-wrap; word-break: break-word; font: 12px/1.45 ui-monospace, Consolas, monospace; }
.del { color: var(--miss); } .add { color: var(--read); }
details summary { cursor: pointer; }
svg text { fill: var(--muted); font-size: 11px; }
.legend span { display: inline-block; margin-right: 14px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
"""


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def _chart(findings: Sequence[Finding], width: int = 1130, height: int = 220) -> str:
    rows = [f for f in findings if f.usage is not None]
    if not rows:
        return ""
    peak = max(f.usage.prompt for f in rows if f.usage) or 1
    bar = max(1.0, min(14.0, (width - 40) / len(rows)))
    gap = 1.0 if bar > 3 else 0.0
    top, base = 14, height - 22
    span = base - top
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="prompt tokens per request">'
    ]
    parts.append(f'<line x1="36" y1="{base}" x2="{width}" y2="{base}" stroke="var(--line)"/>')
    parts.append(f'<text x="0" y="{top + 4}">{peak:,.0f}</text><text x="0" y="{base}">0</text>')
    for n, f in enumerate(rows):
        u = f.usage
        assert u is not None
        x = 40 + n * bar
        y = float(base)
        title = f"#{f.rid} {f.status}: read {u.cache_read:,}, wrote {u.cache_write:,}, new {u.input:,}" + (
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
        if f.status in ("miss", "partial") and f.cause:
            parts.append(f'<circle cx="{x + bar / 2:.1f}" cy="{y - 5:.1f}" r="2.6" fill="var(--miss)"/>')
        parts.append("</g>")
    parts.append(f'<text x="40" y="{height - 4}">#{rows[0].rid}</text>')
    parts.append(f'<text x="{width - 4}" y="{height - 4}" text-anchor="end">#{rows[-1].rid}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render(findings: Sequence[Finding], records: dict[int, Record], source: str = "") -> str:
    analyzed = [f for f in findings if f.usage is not None]
    rows, groups = summarize(findings)
    prompt = sum(f.usage.prompt for f in analyzed if f.usage)
    read = sum(f.usage.cache_read for f in analyzed if f.usage)
    cost = sum(f.cost or 0.0 for f in analyzed)
    priced = any(f.cost is not None for f in analyzed)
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
        f"<div class=tile><span class=muted>read from cache</span><b>{(read / prompt if prompt else 0):.1%}</b></div>",
        f"<div class=tile><span class=muted>cost</span><b>{_e(money(cost))}</b></div>",
        f'<div class=tile><span class=muted>lost to misses</span><b class="miss">{_e(lost)}</b></div>',
        f"<div class=tile><span class=muted>misses explained</span><b>{misses:,}</b></div>",
        "</div>",
        "<h2>Prompt tokens per request</h2>",
        '<div class="legend muted"><span><i style="background:var(--read)"></i>read from cache</span>'
        '<span><i style="background:var(--write)"></i>written to cache</span>'
        '<span><i style="background:var(--new)"></i>not cached</span>'
        '<span><i style="background:var(--miss);border-radius:50%"></i>miss with a cause</span></div>',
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
                f"<tr><td>{_e(g.label)}<div class=muted>{ids}</div></td><td class=n>{len(g.ids)}</td>"
                f'<td class="n miss">{_e(lost_text(g.lost or None, g.tokens))}</td><td>{_e(g.fix)}</td></tr>'
            )
        out.append("</table>")
    out.append(
        "<h2>By model</h2><table><tr><th>model</th><th class=n>requests</th>"
        "<th class=n>prompt tokens</th><th class=n>read from cache</th><th class=n>cost</th><th class=n>lost</th></tr>"
    )
    for r in rows:
        out.append(
            f"<tr><td>{_e(r.model)}</td><td class=n>{r.requests:,}</td><td class=n>{r.prompt_tokens:,}</td>"
            f"<td class=n>{r.read_share:.1%}</td><td class=n>{_e(money(r.cost))}</td>"
            f"<td class=n>{_e(lost_text(r.lost, r.lost_tokens))}</td></tr>"
        )
    out.append("</table>")
    out.append(
        "<h2>Requests</h2><table><tr><th>#</th><th>time</th><th>model</th><th>status</th>"
        "<th class=n>read</th><th class=n>written</th><th class=n>new</th><th class=n>cost</th><th>why</th></tr>"
    )
    for f in analyzed:
        u = f.usage
        assert u is not None
        why = _e(f.message)
        if f.status in ("miss", "partial"):
            detail = []
            if f.change is not None and f.cause == f.change.kind and (f.change.old or f.change.new):
                detail.append(
                    f'<pre><span class="del">- {_e(f.change.old)}</span>\n<span class="add">+ {_e(f.change.new)}</span></pre>'
                )
            detail.extend(f'<div class="muted">{_e(n)}</div>' for n in f.notes)
            if f.fix:
                detail.append(f'<div class="muted">fix: {_e(f.fix)}</div>')
            why = f"<details><summary>{why}</summary>{''.join(detail)}</details>"
            if f.lost:
                why += f'<div class="miss">≈{_e(money(f.lost))} lost · {_e(LABELS.get(f.cause or "", f.cause or ""))}</div>'
        out.append(
            f'<tr id="r{f.rid}"><td>{f.rid}</td><td>{time.strftime("%H:%M:%S", time.localtime(f.started))}</td>'
            f'<td>{_e(f.model)}</td><td class="status {_e(f.status)}">{_e(f.status)}</td>'
            f"<td class=n>{u.cache_read:,}</td><td class=n>{u.cache_write:,}</td><td class=n>{u.input:,}</td>"
            f"<td class=n>{_e(money(f.cost))}</td><td>{why}</td></tr>"
        )
    out.append("</table>")
    out.append(
        '<p class="muted">Generated by cachetap. This page quotes your prompts: share it only where they may go.</p>'
    )
    out.append("</main></body></html>")
    return "\n".join(out)
