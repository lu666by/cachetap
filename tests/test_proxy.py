"""The proxy itself: what it forwards, what it records, and what happens when a side goes away."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import signal
import sqlite3
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from harness import KEY, Background, Harness, claude_turns, run

from cachetap.__main__ import _child_env, _draws, _ignore_resets, main
from cachetap.analyze import Analyzer
from cachetap.proxy import CODEX, OPENAI, Proxy, outgoing_proxy
from cachetap.store import Record, Store

HEADERS = {"x-api-key": KEY, "anthropic-version": "2023-06-01"}
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")


@pytest.fixture
def no_proxies(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    return monkeypatch


async def until(condition: Any, seconds: float = 5.0) -> None:
    for _ in range(int(seconds / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


# -- the recording ----------------------------------------------------------------------


def test_two_proxies_can_share_a_recording(tmp_path: Path) -> None:
    db = tmp_path / "shared.db"
    a, b = Store(db), Store(db)
    ids = [store.next_id() for store in (a, b, b, a)]
    assert ids == [1, 2, 3, 4]
    for rid, store in zip(ids, (a, b, b, a), strict=True):
        store.save(Record(id=rid, started=float(rid)))
    a.close()
    b.close()
    again = Store(db)
    assert again.next_id() == 5
    assert [r.id for r in again.records()] == [1, 2, 3, 4]
    again.close()


def test_a_later_run_goes_on_from_the_recording(tmp_path: Path) -> None:
    """``claude --continue`` in a run of its own: its first request reads what the last run has cached."""

    async def go() -> None:
        async with Harness(tmp_path) as h:
            for n, body in enumerate(claude_turns(4, stamp=lambda turn: "10:00" if turn < 3 else "10:05")):
                live = Analyzer(rules="anthropic", live=True, load=h.store.body)
                proxy = Proxy(h.store, live, anthropic=h.upstream, on_finding=h._found, clock=h.clock)
                h.base = f"http://127.0.0.1:{await proxy.start(port=0)}"
                await h.claude(body)
                await proxy.stop()
                h.clock.advance(5)
                f = h.last()
                assert (f.rid, f.status) == (n + 1, "cold" if n == 0 else "hit" if n < 3 else "miss")
            assert f.message.endswith("(compared with #3)") and f.cause == "timestamp"
            h.clock.advance(2 * 86400)  # what is older cannot matter
            live = Analyzer(live=True)
            proxy = Proxy(h.store, live, clock=h.clock)
            await proxy.start(port=0)
            await proxy.stop()
            assert not live.findings

    run(go())


def test_a_recording_made_by_an_older_version_keeps_its_numbers(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    store = Store(db)
    store.save(Record(id=41, started=1.0))
    store.close()
    with sqlite3.connect(db) as old:
        old.execute("DROP TABLE ids")
    old.close()
    store = Store(db)
    assert store.next_id() == 42
    store.close()


def test_reading_leaves_the_file_alone(tmp_path: Path) -> None:
    db = tmp_path / "somebody-elses.db"
    with sqlite3.connect(db) as other:
        other.execute("CREATE TABLE theirs (x)")
    other.close()
    before = db.read_bytes()
    with pytest.raises(SystemExit, match="not a recording"):
        main(["report", "--db", str(db)])
    assert db.read_bytes() == before
    text = tmp_path / "notes.txt"
    text.write_text("not a database, and long enough to have a header " * 20, encoding="utf-8")
    with pytest.raises(SystemExit, match="not a recording"):
        main(["report", "--db", str(text)])


def test_requests_go_out_when_the_recording_cannot_be_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:

            def locked() -> int:
                raise sqlite3.OperationalError("database is locked")

            h.store.next_id = locked  # type: ignore[method-assign]
            status, _ = await h.claude(claude_turns(1)[0])
            assert status == 200
            assert not h.findings

    run(go())
    assert "database is locked" in capsys.readouterr().err


def test_only_what_is_analyzed_is_kept(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            url = f"{h.base}/v1/messages/count_tokens"
            async with h.session.post(url, json=claude_turns(1)[0], headers=HEADERS) as r:
                assert r.status == 404  # the fake has no such endpoint; that is the upstream's answer
            assert h.records[1].api == "other"
            assert h.records[1].request == b"" and h.records[1].response == b""

    run(go())


# -- what is forwarded --------------------------------------------------------------------


def test_compressed_requests_arrive_compressed_and_are_analyzed(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            body = gzip.compress(json.dumps(claude_turns(1)[0]).encode())
            headers = {**HEADERS, "content-type": "application/json", "content-encoding": "gzip"}
            async with h.session.post(f"{h.base}/v1/messages", data=body, headers=headers) as r:
                assert r.status == 200
            assert h.fake.seen_headers[0]["Content-Encoding"] == "gzip"
            assert int(h.fake.seen_headers[0]["Content-Length"]) == len(body)
            assert h.findings[1].status == "cold" and h.records[1].model == "claude-sonnet-4-6"

    run(go())


def test_a_compressed_stream_whose_upstream_refuses_stream_options(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path, rules="openai", reject_stream_options=True) as h:
            chat = {"model": "gpt-4.1-mini", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
            body = gzip.compress(json.dumps(chat).encode())
            headers = {"content-type": "application/json", "content-encoding": "gzip"}
            async with h.session.post(f"{h.base}/v1/chat/completions", data=body, headers=headers) as r:
                assert r.status == 200, await r.text()
            first, second = h.fake.seen_headers
            assert "Content-Encoding" not in first  # cachetap's own request, with stream_options
            assert second["Content-Encoding"] == "gzip"  # the client's, as it came
            assert h.fake.requests[1] == chat

    run(go())


def test_cookies_and_headers_are_not_mixed_between_requests(tmp_path: Path) -> None:
    seen: list[dict[str, str]] = []

    async def greet(request: web.Request) -> web.Response:
        seen.append(dict(request.headers))
        response = web.json_response({})
        response.set_cookie("session", "one-client")
        return response

    async def go() -> None:
        async with Harness(tmp_path) as h:
            app = web.Application()
            app.router.add_get("/{tail:.*}", greet)
            runner = web.AppRunner(app)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            h.proxy.openai = f"http://127.0.0.1:{runner.addresses[0][1]}"
            for _ in range(2):  # without a jar of its own, like two different clients
                async with aiohttp.ClientSession(skip_auto_headers=["User-Agent", "Accept"]) as client:  # noqa: SIM117
                    async with client.get(f"{h.base}/v1/models/org%2Fname") as r:
                        assert "session=one-client" in r.headers["Set-Cookie"]
            await runner.cleanup()

    run(go())
    assert all("Cookie" not in headers for headers in seen)
    assert all("User-Agent" not in headers and "Accept" not in headers for headers in seen)


def test_claude_codes_warm_up_goes_to_the_anthropic_upstream(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            h.proxy.openai = "http://127.0.0.1:9/v1"  # nothing listens there
            async with h.session.head(f"{h.base}/api/hello") as r:
                assert r.status == 404
            assert h.records[1].upstream == h.upstream

    run(go())


def test_codex_is_sent_from_websockets_to_http(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
                await h.session.ws_connect(f"{h.base}/v1/responses")
            assert refused.value.status == 426  # the status that makes Codex go on over HTTP
            assert not h.records

    run(go())


def test_a_chatgpt_plan_has_an_address_of_its_own() -> None:
    def target(openai: str = OPENAI, **headers: str) -> str:
        request = make_mocked_request("POST", "/v1/responses", headers=headers)
        return Proxy.route(SimpleNamespace(anthropic="", openai=openai), request)[1]  # type: ignore[arg-type]

    plan = {"chatgpt-account-id": "an-account"}
    assert target() == f"{OPENAI}/responses"
    assert target(**plan) == f"{CODEX}/responses"
    assert target("https://gateway.corp/v1", **plan) == "https://gateway.corp/v1/responses"


# -- when a side goes away ------------------------------------------------------------------


async def serve(handler: Any) -> tuple[web.AppRunner, str]:
    app = web.Application(client_max_size=64 * 1024**2)
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=0.1)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    return runner, f"http://127.0.0.1:{runner.addresses[0][1]}"


START = b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":3}}}\n\n'


def test_an_answer_that_breaks_off_breaks_off_for_the_client(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    async def breaks_off(request: web.Request) -> web.StreamResponse:
        await request.read()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(START)
        await asyncio.sleep(0.05)
        assert request.transport is not None
        request.transport.close()
        return response

    async def go() -> None:
        runner, url = await serve(breaks_off)
        async with Harness(tmp_path) as h:
            h.proxy.anthropic = url
            got = b""
            async with h.session.post(f"{h.base}/v1/messages", json=claude_turns(1)[0], headers=HEADERS) as r:
                assert r.status == 200
                with pytest.raises(aiohttp.ClientPayloadError):
                    async for chunk in r.content.iter_any():
                        got += chunk
            assert got == START  # what had arrived is passed on
            await until(lambda: 1 in h.records)
            assert h.records[1].error.startswith("upstream: ")
        await runner.cleanup()

    run(go())
    assert "Traceback" not in capsys.readouterr().err
    assert not [r for r in caplog.records if r.exc_info]


@pytest.mark.parametrize("answering", [False, True])
def test_a_client_that_goes_away_stops_its_request(tmp_path: Path, answering: bool) -> None:
    async def go() -> None:
        started, stopped = asyncio.Event(), asyncio.Event()

        async def slow(request: web.Request) -> web.StreamResponse:
            await request.read()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            if answering:
                await response.prepare(request)
                await response.write(START)
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                stopped.set()
                raise
            return response

        runner, url = await serve(slow)
        async with Harness(tmp_path) as h:
            h.proxy.anthropic = url
            call = asyncio.ensure_future(h.claude(claude_turns(1)[0], stream=True))
            await asyncio.wait_for(started.wait(), 5)
            call.cancel()
            await asyncio.wait_for(stopped.wait(), 5)  # the provider stops generating, and billing
            await until(lambda: 1 in h.records)
            assert h.records[1].error == "the client disconnected"
        await runner.cleanup()

    run(go())


# -- the way out ------------------------------------------------------------------------------


def test_the_environments_proxy_is_used_for_upstreams(tmp_path: Path, no_proxies: pytest.MonkeyPatch) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            no_proxies.setenv(
                "HTTP_PROXY", h.upstream
            )  # a proxy gets the whole URL; the fake serves its path
            h.proxy.anthropic = "http://api.provider.test"
            status, _ = await h.claude(claude_turns(1)[0])
            assert status == 200
            assert h.fake.seen_headers[0]["Host"] == "api.provider.test"

            no_proxies.setenv("ALL_PROXY", "socks5://user:secret@127.0.0.1:1080")
            h.proxy.anthropic = "https://api.provider.test"
            status, body = await h.claude(claude_turns(1)[0])
            message = json.loads(body)["error"]["message"]
            assert status == 502 and "HTTP proxy" in message and "secret" not in message

    run(go())


def test_which_proxy_an_upstream_gets(no_proxies: pytest.MonkeyPatch) -> None:
    no_proxies.setenv("HTTPS_PROXY", "proxy.corp:3128")
    no_proxies.setenv("NO_PROXY", "internal.corp")
    assert outgoing_proxy("https://api.anthropic.com") == "http://proxy.corp:3128"
    assert outgoing_proxy("https://llm.internal.corp/v1") is None
    assert outgoing_proxy("http://api.anthropic.com") is None  # nothing is set for http
    for local in ("https://127.0.0.1:8000/v1", "https://localhost:8000", "https://[::1]:8000"):
        assert outgoing_proxy(local) is None


def test_the_command_does_not_look_for_cachetap_behind_a_proxy(no_proxies: pytest.MonkeyPatch) -> None:
    assert not any(k.upper() == "NO_PROXY" for k in _child_env("http://127.0.0.1:1"))
    no_proxies.setenv("HTTPS_PROXY", "http://proxy.corp:3128")
    no_proxies.setenv("NO_PROXY", "internal.corp")
    no_proxies.setenv("OPENAI_API_BASE", "https://gateway.corp/v1")
    env = _child_env("http://127.0.0.1:1")
    assert env["NO_PROXY"] == "internal.corp,127.0.0.1,localhost,::1"
    assert env["HTTPS_PROXY"] == "http://proxy.corp:3128"
    assert env["OPENAI_API_BASE"] == env["OPENAI_BASE_URL"] == "http://127.0.0.1:1/v1"


# -- cachetap run -------------------------------------------------------------------------------


def wrapped(tmp_path: Path, *command: str) -> int:
    with Background() as fake:
        options = ["--db", str(tmp_path / "run.db"), "--anthropic-upstream", fake.url, "--quiet"]
        return main(["run", *options, "--", *command])


def test_a_command_that_never_calls_the_api_gets_a_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert wrapped(tmp_path, sys.executable, "-c", "raise SystemExit(3)") == 3
    assert "ANTHROPIC_BASE_URL" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="command not found: no-such-command"):
        wrapped(tmp_path, "no-such-command")


def test_codex_gets_its_address_as_a_setting(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "codex.py"
    script.write_text(
        """if True:
        import json, sys, urllib.request
        settings = dict(a.split("=", 1) for a in sys.argv if "=" in a)
        assert sys.argv[-2:] == ["exec", "a question"]
        assert settings["features.enable_request_compression"] == "false"
        body = {"model": "gpt-5.6-sol", "input": "word " * 2000}
        headers = {"Content-Type": "application/json"}
        url = settings["openai_base_url"] + "/responses"
        urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), headers)).read()
        """
    )
    if os.name == "nt":
        codex, start = tmp_path / "codex.cmd", f'@"{sys.executable}" "{script}" %*'
    else:
        codex, start = tmp_path / "codex", f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"'
    codex.write_text(start)
    codex.chmod(0o755)
    with Background() as fake:
        options = ["--db", str(tmp_path / "run.db"), "--openai-upstream", f"{fake.url}/v1"]
        assert main(["run", *options, "--", str(codex), "exec", "a question"]) == 0
    assert "#1 " in capsys.readouterr().err


def test_agents_that_fill_the_terminal_get_no_lines_in_it(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not _draws(["claude"])  # the output goes to a file or another program
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    assert _draws(["claude"]) and _draws(["C:/npm/codex.cmd", "resume", "--last"])
    for command in ("claude -p why", "claude --print why", "codex exec why", "python agent.py"):
        assert not _draws(command.split())


def test_ctrl_c_is_left_to_the_command(tmp_path: Path) -> None:
    ready = tmp_path / "ready"
    child = f"import pathlib, time; pathlib.Path({str(ready)!r}).touch(); time.sleep(1); raise SystemExit(7)"

    def interrupt() -> None:
        while not ready.exists():
            threading.Event().wait(0.02)
        signal.raise_signal(signal.SIGINT)  # here only: a terminal would send it to the command too

    before = signal.getsignal(signal.SIGINT)
    thread = threading.Thread(target=interrupt)
    thread.start()
    assert wrapped(tmp_path, sys.executable, "-c", child) == 7
    thread.join()
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_command_killed_by_a_signal(tmp_path: Path) -> None:
    child = "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"
    assert wrapped(tmp_path, sys.executable, "-c", child) == 128 + signal.SIGTERM


def test_a_reset_connection_is_no_news(caplog: pytest.LogCaptureFixture) -> None:
    loop = asyncio.new_event_loop()
    _ignore_resets(loop, {"message": "in callback", "exception": ConnectionResetError(10054, "reset")})
    assert not caplog.records
    _ignore_resets(loop, {"message": "in callback", "exception": ValueError("a bug")})
    assert "a bug" in caplog.text
    loop.close()


def test_a_port_in_use(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            port = h.proxy.port
            args = ["proxy", "--db", str(tmp_path / "second.db"), "--port", str(port)]
            with pytest.raises(SystemExit, match=f"cannot listen on 127.0.0.1 port {port}"):
                await asyncio.to_thread(main, args)

    run(go())
