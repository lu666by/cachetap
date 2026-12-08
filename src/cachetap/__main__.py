"""cachetap: find out why your LLM prompt cache misses, and what it costs."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .analyze import Analyzer, Finding
from .page import render
from .pricing import Prices
from .proxy import ANTHROPIC, OPENAI, Proxy
from .report import Style, explain, findings_table, live_line, report, summarize
from .store import Record, Store

DEFAULT_DB = os.environ.get("CACHETAP_DB", "cachetap.db")


def _console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        if stream.isatty():
            reconfigure(errors="replace")
        else:
            reconfigure(encoding="utf-8", errors="replace")
    if os.name == "nt":
        with contextlib.suppress(Exception):
            import ctypes

            kernel32 = getattr(ctypes, "windll").kernel32  # noqa: B009 (absent off Windows)
            for handle in (-11, -12):
                h = kernel32.GetStdHandle(handle)
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(h, ctypes.byref(mode)):
                    kernel32.SetConsoleMode(h, mode.value | 0x0004)


def _style(stream: object, args: argparse.Namespace) -> Style:
    tty = getattr(stream, "isatty", lambda: False)()
    return Style(tty and not args.no_color and "NO_COLOR" not in os.environ)


def _since(text: str | None) -> float | None:
    if not text:
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd]?)", text.strip())
    if not m:
        raise SystemExit(f"cachetap: --since takes a duration like 30m, 2h or 1d, not {text!r}")
    scale = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]
    return time.time() - float(m.group(1)) * scale


def _load(
    args: argparse.Namespace, first: int | None = None
) -> tuple[list[Finding], dict[int, Record], Analyzer]:
    if not Path(args.db).exists():
        raise SystemExit(
            f"cachetap: no recording at {args.db}; start one with `cachetap proxy` or `cachetap run`"
        )
    store = Store(args.db)
    try:
        records = list(store.records())
    finally:
        store.close()
    analyzer = Analyzer(Prices.load(args.prices), args.rules)
    findings = analyzer.replay(records)
    since = _since(getattr(args, "since", None))
    keep = {
        r.id
        for r in records
        if (since is None or r.started >= since)
        and (first is None or r.id >= first)
        and (not getattr(args, "model", None) or args.model in (r.model or ""))
    }
    return [f for f in findings if f.rid in keep], {r.id: r for r in records}, analyzer


# -- commands -----------------------------------------------------------------------


def _upstreams(args: argparse.Namespace, inherit: bool) -> tuple[str, str]:
    anthropic, openai = args.anthropic_upstream, args.openai_upstream
    if inherit:
        anthropic = anthropic or os.environ.get("ANTHROPIC_BASE_URL")
        openai = openai or os.environ.get("OPENAI_BASE_URL")
    return (anthropic or ANTHROPIC).rstrip("/"), (openai or OPENAI).rstrip("/")


def _proxy(args: argparse.Namespace, store: Store, style: Style, inherit: bool) -> Proxy:
    anthropic, openai = _upstreams(args, inherit)

    def show(rec: Record, finding: Finding) -> None:
        if args.quiet:
            return
        line = live_line(rec, finding, style)
        if line:
            print(line, file=sys.stderr, flush=True)

    return Proxy(
        store,
        Analyzer(Prices.load(args.prices), args.rules),
        anthropic=anthropic,
        openai=openai,
        inject_usage=not args.no_inject,
        on_finding=show,
    )


def cmd_proxy(args: argparse.Namespace) -> int:
    style = _style(sys.stderr, args)
    store = Store(args.db)
    first = store.max_id() + 1
    proxy = _proxy(args, store, style, inherit=False)

    async def serve() -> None:
        port = await proxy.start(args.host, args.port)
        base = f"http://{args.host}:{port}"
        print(style("cachetap", "\033[1m") + f" {__version__} listening on {base}", file=sys.stderr)
        print(f"  Anthropic  ANTHROPIC_BASE_URL={base}      → {proxy.anthropic}", file=sys.stderr)
        print(f"  OpenAI     OPENAI_BASE_URL={base}/v1   → {proxy.openai}", file=sys.stderr)
        print(style(f"  recording to {args.db} · Ctrl+C to stop", "\033[2m"), file=sys.stderr, flush=True)
        try:
            await asyncio.Event().wait()
        finally:
            await proxy.stop()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve())
    store.close()
    findings, records, _ = _load(_with(args, since=None, model=None), first)
    if findings:
        print("\n" + report(findings, records, _style(sys.stdout, args), args.db))
    return 0


def _with(args: argparse.Namespace, **changes: object) -> argparse.Namespace:
    copy = argparse.Namespace(**vars(args))
    for k, v in changes.items():
        setattr(copy, k, v)
    return copy


def cmd_run(args: argparse.Namespace) -> int:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("cachetap run: give a command to run, e.g. `cachetap run -- python agent.py`")
    executable = shutil.which(command[0]) or command[0]
    style = _style(sys.stderr, args)
    store = Store(args.db)
    first = store.max_id() + 1
    proxy = _proxy(args, store, style, inherit=True)

    async def go() -> int:
        port = await proxy.start(args.host, args.port)
        base = f"http://{args.host}:{port}"
        env = dict(os.environ)
        env["ANTHROPIC_BASE_URL"] = base
        env["OPENAI_BASE_URL"] = base + "/v1"
        if not args.quiet:
            print(
                style(f"cachetap: {base} → {proxy.anthropic} | {proxy.openai}", "\033[2m"),
                file=sys.stderr,
                flush=True,
            )
        try:
            child = await asyncio.create_subprocess_exec(executable, *command[1:], env=env)
            return await child.wait()
        finally:
            await proxy.stop()

    try:
        code = asyncio.run(go())
    except KeyboardInterrupt:
        code = 130
    except FileNotFoundError:
        raise SystemExit(f"cachetap run: command not found: {command[0]}") from None
    store.close()
    if Path(args.db).exists():
        findings, records, _ = _load(_with(args, since=None, model=None), first)
        print("\n" + report(findings, records, _style(sys.stdout, args), args.db), file=sys.stderr)
    return code


def cmd_report(args: argparse.Namespace) -> int:
    findings, records, _ = _load(args)
    analyzed = [f for f in findings if f.usage is not None]
    prompt = sum(f.usage.prompt for f in analyzed if f.usage)
    share = sum(f.usage.cache_read for f in analyzed if f.usage) / prompt if prompt else 0.0
    if args.json:
        rows, groups = summarize(findings)
        doc = {
            "read_share": share,
            "models": [r.as_dict() for r in rows],
            "causes": [
                {"label": g.label, "requests": g.ids, "lost": g.lost, "lost_tokens": g.tokens, "fix": g.fix}
                for g in groups
            ],
            "requests": [f.as_dict() for f in findings],
        }
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        style = _style(sys.stdout, args)
        print(report(findings, records, style, args.db))
        if args.requests:
            print()
            print(findings_table(findings, style, args.requests))
    if args.fail_under is not None and analyzed and share * 100 < args.fail_under:
        print(
            f"cachetap: {share:.1%} of prompt tokens were read from the cache, "
            f"under --fail-under {args.fail_under:g}%",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    findings, records, analyzer = _load(_with(args, since=None, model=None))
    style = _style(sys.stdout, args)
    ids = args.ids or [f.rid for f in findings if f.status in ("miss", "partial")][-1:]
    if not ids:
        print("cachetap: no misses to explain; pass a request number")
        return 0
    by_id = {f.rid: f for f in findings}
    for n, rid in enumerate(ids):
        if rid not in by_id:
            raise SystemExit(f"cachetap: no request #{rid} in {args.db}")
        if n:
            print("\n" + "─" * 72 + "\n")
        print(explain(records[rid], by_id[rid], analyzer.prompts.get(rid), analyzer, style))
    return 0


def cmd_html(args: argparse.Namespace) -> int:
    findings, records, _ = _load(args)
    Path(args.output).write_text(render(findings, records, args.db), encoding="utf-8")
    print(f"cachetap: wrote {args.output} ({len(findings)} requests)")
    return 0


# -- arguments -------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cachetap",
        description="A local proxy that records your LLM API traffic and explains every prompt-cache miss.",
    )
    p.add_argument("--version", action="version", version=f"cachetap {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--db", default=DEFAULT_DB, help=f"the recording (default: {DEFAULT_DB}, or $CACHETAP_DB)"
        )
        sp.add_argument(
            "--prices", help="JSON file of per-model prices, $/MTok: {model: {input, output, cache_read}}"
        )
        sp.add_argument(
            "--rules",
            choices=["anthropic", "openai", "auto"],
            help="caching rules to apply (default: by upstream host and model; "
            "plain prefix caching for others)",
        )
        sp.add_argument("--no-color", action="store_true", help="plain output")

    def proxying(sp: argparse.ArgumentParser, port: int) -> None:
        sp.add_argument("--host", default="127.0.0.1", help="address to listen on (default: 127.0.0.1)")
        sp.add_argument("--port", type=int, default=port, help=f"port (default: {port or 'any free port'})")
        sp.add_argument(
            "--anthropic-upstream", help=f"where Anthropic-format requests go (default: {ANTHROPIC})"
        )
        sp.add_argument(
            "--openai-upstream", help=f"where OpenAI-format requests go, /v1 included (default: {OPENAI})"
        )
        sp.add_argument("--no-inject", action="store_true", help="never ask OpenAI streams for usage")
        sp.add_argument("--quiet", action="store_true", help="no line per request")

    sp = sub.add_parser("proxy", help="run the recording proxy")
    common(sp)
    proxying(sp, 8787)
    sp.set_defaults(func=cmd_proxy)

    sp = sub.add_parser("run", help="run a command with its API traffic going through cachetap")
    common(sp)
    proxying(sp, 0)
    sp.add_argument("command", nargs=argparse.REMAINDER, help="the command, after --")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("report", help="summarize the recording: hit rate, cost, and why the cache missed")
    common(sp)
    sp.add_argument("--since", help="only requests from the last 30m, 2h, 1d, ...")
    sp.add_argument("--model", help="only requests whose model contains this")
    sp.add_argument(
        "--requests", type=int, nargs="?", const=40, default=0, help="also list the last N requests"
    )
    sp.add_argument("--json", action="store_true", help="machine-readable output")
    sp.add_argument(
        "--fail-under",
        type=float,
        metavar="PCT",
        help="exit 1 if under PCT%% of prompt tokens were cache reads",
    )
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("explain", help="show one request in detail: what changed, where, and the fix")
    common(sp)
    sp.add_argument("ids", type=int, nargs="*", help="request numbers (default: the latest miss)")
    sp.set_defaults(func=cmd_explain)

    sp = sub.add_parser("html", help="write a self-contained HTML report")
    common(sp)
    sp.add_argument("--since", help="only requests from the last 30m, 2h, 1d, ...")
    sp.add_argument("--model", help="only requests whose model contains this")
    sp.add_argument(
        "-o", "--output", default="cachetap.html", help="where to write it (default: cachetap.html)"
    )
    sp.set_defaults(func=cmd_html)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    _console()
    args = parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
