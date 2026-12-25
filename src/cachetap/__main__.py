"""cachetap: find out why your LLM prompt cache misses, and what it costs."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from pathlib import Path
from typing import Any

from . import __version__, demo, redact
from .analyze import RULES, Analyzer, Finding
from .page import render
from .plan import Outcome, plan
from .pricing import Prices
from .proxy import ANTHROPIC, OPENAI, Proxy
from .report import (
    BOLD,
    DIM,
    Style,
    explain,
    findings_table,
    label,
    left_out,
    live_line,
    proposals,
    read_share,
    report,
    summarize,
)
from .store import Record, Store

DEFAULT_DB = os.environ.get("CACHETAP_DB", "cachetap.db")
DAY = 24 * 3600.0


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


def _prices(args: argparse.Namespace) -> Prices:
    try:
        return Prices.load(args.prices)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cachetap: --prices: {exc}") from None


def _load(
    args: argparse.Namespace, ids: Collection[int] | None = None, prompts: bool = False
) -> tuple[list[Finding], dict[int, Record], Analyzer]:
    """Replay the recording, and return the findings for ``ids`` or for what the options select. The
    analyzer keeps the prompts of ``ids``, or all of them if ``prompts``."""
    if not Path(args.db).exists():
        raise SystemExit(
            f"cachetap: no recording at {args.db}; start one with `cachetap proxy` or `cachetap run`"
        )
    prices = _prices(args)
    since = _since(getattr(args, "since", None))
    store = Store(args.db, write=False)
    try:
        records = {r.id: r for r in store.records(bodies=False)}
        for r in records.values():  # versions before 0.2 did not take the credentials out of these
            r.path, r.upstream, r.error = redact.path(r.path), redact.urls(r.upstream), redact.urls(r.error)
        wanted = {
            r.id: r.started
            for r in records.values()
            if (since is None or r.started >= since) and (ids is None or r.id in ids)
        }
        # What the cache held for them was put there in the day before, and what they put there is
        # read in the day after, if at all.
        first, last = min(wanted.values(), default=0.0), max(wanted.values(), default=0.0)
        near = [r for r in records.values() if first - DAY <= r.started <= last + DAY]
        analyzer = Analyzer(prices, args.rules, keep=[r.id for r in near] if prompts else ids or ())
        findings = [f for f in analyzer.replay(near, store.body) if f.rid in wanted]
    finally:
        store.close()
    needle = (getattr(args, "model", None) or "").lower()
    if needle:
        findings = [
            f for f in findings if needle in f.model.lower() or needle in records[f.rid].model.lower()
        ]
    return findings, records, analyzer


# -- commands -----------------------------------------------------------------------


def _upstreams(args: argparse.Namespace, inherit: bool) -> tuple[str, str]:
    anthropic, openai = args.anthropic_upstream, args.openai_upstream
    if inherit:
        anthropic = anthropic or os.environ.get("ANTHROPIC_BASE_URL")
        openai = openai or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
    return (anthropic or ANTHROPIC).rstrip("/"), (openai or OPENAI).rstrip("/")


def _live(style: Style) -> Callable[[Record, Finding], str]:
    """The line for each request as it completes. What helps is said once for each cause."""
    said = set()

    def line(rec: Record, finding: Finding) -> str:
        cause = label(finding)
        text = live_line(rec, finding, style, advice=cause not in said)
        said.add(cause)
        return text

    return line


def _proxy(args: argparse.Namespace, store: Store, style: Style, inherit: bool) -> Proxy:
    anthropic, openai = _upstreams(args, inherit)
    live = _live(style)

    def show(rec: Record, finding: Finding) -> None:
        if args.quiet:
            return
        line = live(rec, finding)
        if line:
            print(line, file=sys.stderr, flush=True)

    return Proxy(
        store,
        Analyzer(_prices(args), args.rules, live=True, load=store.body),
        anthropic=anthropic,
        openai=openai,
        inject_usage=not args.no_inject,
        on_finding=show,
    )


def _ignore_resets(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """On Windows, asyncio prints a traceback when a connection it is closing was just reset."""
    if not isinstance(context.get("exception"), ConnectionError):
        loop.default_exception_handler(context)


async def _start(proxy: Proxy, args: argparse.Namespace) -> str:
    """Start listening; returns the address clients on this machine use."""
    asyncio.get_running_loop().set_exception_handler(_ignore_resets)
    try:
        port = await proxy.start(args.host, args.port)
    except OSError as exc:
        reason = exc.strerror or exc
        raise SystemExit(f"cachetap: cannot listen on {args.host} port {args.port}: {reason}") from None
    host = {"0.0.0.0": "127.0.0.1", "": "127.0.0.1", "::": "::1"}.get(args.host, args.host)
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def cmd_proxy(args: argparse.Namespace) -> int:
    style = _style(sys.stderr, args)
    store = Store(args.db)
    proxy = _proxy(args, store, style, inherit=False)

    async def serve() -> None:
        base = await _start(proxy, args)
        print(style("cachetap", "\033[1m") + f" {__version__} listening on {base}", file=sys.stderr)
        anthropic, openai = redact.urls(proxy.anthropic), redact.urls(proxy.openai)
        print(f"  Anthropic  ANTHROPIC_BASE_URL={base}      → {anthropic}", file=sys.stderr)
        print(f"  OpenAI     OPENAI_BASE_URL={base}/v1   → {openai}", file=sys.stderr)
        print(style(f"  recording to {args.db} · Ctrl+C to stop", "\033[2m"), file=sys.stderr, flush=True)
        try:
            await asyncio.Event().wait()
        finally:
            await proxy.stop()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve())
    store.close()
    if proxy.recorded:
        findings, records, _ = _load(_with(args, since=None, model=None), proxy.recorded)
        print("\n" + report(findings, records, _style(sys.stdout, args), args.db))
    return 0


def _with(args: argparse.Namespace, **changes: object) -> argparse.Namespace:
    copy = argparse.Namespace(**vars(args))
    for k, v in changes.items():
        setattr(copy, k, v)
    return copy


def _child_env(base: str) -> dict[str, str]:
    """The command's environment: ours, with the API base URLs pointing at the proxy."""
    env = dict(os.environ)
    env["ANTHROPIC_BASE_URL"] = base
    env["OPENAI_BASE_URL"] = base + "/v1"
    if "OPENAI_API_BASE" in env:  # the older name; where it is read, it wins
        env["OPENAI_API_BASE"] = base + "/v1"
    if any(name.lower() in ("http_proxy", "https_proxy", "all_proxy") for name in env):
        # A client that sends its traffic through a proxy must not look for this machine there.
        # (NO_PROXY is only set beside a proxy variable: on its own it makes Python clients ignore
        # the system's proxy settings.)
        direct = [env.get("no_proxy") or env.get("NO_PROXY") or "", "127.0.0.1", "localhost", "::1"]
        for name in ("NO_PROXY",) if os.name == "nt" else ("NO_PROXY", "no_proxy"):
            env[name] = ",".join(filter(None, direct))
    return env


def _codex_settings(command: str, base: str) -> list[str]:
    """Codex takes the API's address from its settings and not from the environment."""
    if Path(command).stem.lower() != "codex":
        return []
    settings = {"openai_base_url": f"{base}/v1", "features.enable_request_compression": "false"}
    return [part for name, value in settings.items() for part in ("-c", f"{name}={value}")]


def _draws(command: list[str]) -> bool:
    """Whether the command is an agent that fills this terminal. Lines of ours would spoil its picture."""
    once = {"claude": {"-p", "--print"}, "codex": {"exec", "e", "review"}}.get(Path(command[0]).stem.lower())
    return once is not None and sys.stdout.isatty() and not once & set(command[1:])


@contextlib.contextmanager
def _signals_to(child: asyncio.subprocess.Process) -> Iterator[None]:
    """While the command runs, how to stop is its decision.

    The terminal sends Ctrl+C to the command too, and one that survives it (a REPL, an agent that only
    drops the current turn) still needs the proxy. SIGTERM reaches only cachetap, so it is passed on.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    before = signal.signal(signal.SIGINT, lambda *_: None)
    terminate = signal.getsignal(signal.SIGTERM)
    if os.name != "nt":
        signal.signal(signal.SIGTERM, lambda *_: child.terminate())
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)
        if os.name != "nt":
            signal.signal(signal.SIGTERM, terminate)


def cmd_run(args: argparse.Namespace) -> int:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("cachetap run: give a command to run, e.g. `cachetap run -- python agent.py`")
    executable = shutil.which(command[0]) or command[0]
    style = _style(sys.stderr, args)
    store = Store(args.db)
    proxy = _proxy(args, store, style, inherit=True)

    async def go() -> int:
        base = await _start(proxy, args)
        if not args.quiet:
            text = redact.urls(f"cachetap: {base} → {proxy.anthropic} | {proxy.openai}")
            if _draws(command):
                args.quiet = True
                text += f" · no line per request while {Path(command[0]).stem} fills the terminal"
            print(style(text, DIM), file=sys.stderr, flush=True)
        try:
            settings = _codex_settings(command[0], base)
            child = await asyncio.create_subprocess_exec(
                executable, *settings, *command[1:], env=_child_env(base)
            )
            with _signals_to(child):
                return await child.wait()
        except FileNotFoundError:
            raise SystemExit(f"cachetap run: command not found: {command[0]}") from None
        except OSError as exc:
            raise SystemExit(f"cachetap run: cannot run {command[0]}: {exc.strerror or exc}") from None
        finally:
            await proxy.stop()

    try:
        code = asyncio.run(go())
    except KeyboardInterrupt:
        code = 130
    store.close()
    findings, records, _ = _load(_with(args, since=None, model=None), proxy.recorded)
    if any(f.usage is not None for f in findings):
        print("\n" + report(findings, records, _style(sys.stdout, args), args.db), file=sys.stderr)
    elif not findings:
        print(
            "\ncachetap: no request came through. The command has to take its API address from "
            "ANTHROPIC_BASE_URL or OPENAI_BASE_URL.",
            file=sys.stderr,
        )
    else:
        errors = [f for f in findings if f.status == "error"]
        why = f"; #{errors[-1].rid} failed: {errors[-1].message}" if errors else ""
        print(f"\ncachetap: {len(findings)} requests, none with usage to analyze{why}", file=sys.stderr)
    return code if code >= 0 else 128 - code  # killed by a signal: what a shell would report


def cmd_report(args: argparse.Namespace) -> int:
    findings, records, _ = _load(args)
    share = read_share(findings)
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
    if args.fail_under is None:
        return 0
    if not any(f.usage is not None for f in findings):
        print("cachetap: --fail-under: no answered request in the recording to check", file=sys.stderr)
        return 1
    if share is None:
        print("cachetap: --fail-under: the server does not say what it read from its cache", file=sys.stderr)
        return 1
    if share * 100 < args.fail_under:
        print(
            f"cachetap: {share:.1%} of prompt tokens were read from the cache, "
            f"under --fail-under {args.fail_under:g}%",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    findings, records, analyzer = _load(_with(args, since=None, model=None), args.ids or None)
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


def _plan(args: argparse.Namespace) -> tuple[list[Finding], dict[int, Record], Outcome]:
    findings, records, analyzer = _load(args, prompts=True)
    store = Store(args.db, write=False)
    try:
        return findings, records, plan(analyzer, records, {f.rid for f in findings}, store.body)
    finally:
        store.close()


def cmd_plan(args: argparse.Namespace) -> int:
    _, _, outcome = _plan(args)
    if args.json:
        doc = {"models": [p.as_dict() for p in outcome.proposals], "left_out": outcome.left_out}
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    elif outcome.proposals:
        print(proposals(outcome, _style(sys.stdout, args), args.db))
    else:
        why = f": {left_out(outcome)}" if outcome.left_out else ""
        print(f"cachetap: no requests in {args.db} that could be replayed{why}")
    return 0


def cmd_html(args: argparse.Namespace) -> int:
    findings, records, outcome = _plan(args)
    page = render(findings, records, args.db, outcome)
    Path(args.output).write_text(page, encoding="utf-8", errors="replace")
    print(f"cachetap: wrote {args.output} ({len(findings)} requests)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    style = _style(sys.stdout, args)
    print(style("cachetap demo", BOLD) + DEMO)
    try:
        for suffix in ("", "-wal", "-shm"):
            Path(args.db + suffix).unlink(missing_ok=True)
        store = Store(args.db)
    except (OSError, sqlite3.Error) as exc:
        raise SystemExit(f"cachetap demo: cannot write {args.db} here: {exc}") from None

    live = _live(style)

    def show(rec: Record, finding: Finding) -> None:
        print(live(rec, finding), flush=True)

    def pause(seconds: float) -> None:
        print(style(f"     … {seconds / 60:.0f} minutes later", DIM), flush=True)

    asyncio.run(demo.record(store, show, pause))
    store.close()
    plain = ["--no-color"] if args.no_color else []
    for command in (["report"], ["explain", "6"], ["plan"]):
        command += ["--db", args.db]
        print("\n" + style("$ " + " ".join(["cachetap", *command]), BOLD) + "\n")
        main([*command, *plain])
    examples = {
        f"cachetap explain 12 --db {args.db}": "the request after the break",
        f"cachetap html --db {args.db}": "all of it as a page",
        "cachetap run -- claude": "your own requests: Claude Code, python agent.py, npm test, ...",
    }
    print(f"\nThe API was a stand-in, and the prices are list prices. The recording is in {args.db}.\n")
    for example, what in examples.items():
        print(f"  {example:<{max(map(len, examples))}}  # {what}")
    return 0


DEMO = f""": an agent fixes a bug in a web shop. Both are made up.

Its requests go through the real proxy to a stand-in for the Claude API on this machine, which bills
them by Claude's published caching rules, at the list prices of {demo.MODEL}. No key, no network.
"""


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
            "--prices",
            help='JSON file of prices, $/MTok: {"my-model": {"input": 3, "output": 15, "cache_read": 0.3}}',
        )
        sp.add_argument(
            "--rules",
            choices=RULES,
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

    sp = sub.add_parser("plan", help="calculate what to change in the requests, and what that saves")
    common(sp)
    sp.add_argument("--since", help="only requests from the last 30m, 2h, 1d, ...")
    sp.add_argument("--model", help="only requests whose model contains this")
    sp.add_argument("--json", action="store_true", help="machine-readable output")
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("demo", help="record a made-up session and explain it: no key, no network")
    sp.add_argument("--no-color", action="store_true", help="plain output")
    sp.set_defaults(func=cmd_demo, db="cachetap-demo.db")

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
    try:
        return int(args.func(args) or 0)
    except BrokenPipeError:  # `cachetap report | head`: nobody is reading any more
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except sqlite3.Error as exc:
        raise SystemExit(f"cachetap: {args.db} is not a recording cachetap can read ({exc})") from None


if __name__ == "__main__":
    sys.exit(main())
