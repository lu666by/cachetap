"""Credentials: they reach the API, and nothing that cachetap writes or prints."""

from __future__ import annotations

import base64
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from harness import KEY, Background, Harness, Ledger, ask, claude_turns, run
from test_proxy import HEADERS, PROXY_VARIABLES, serve

from cachetap.__main__ import main
from cachetap.store import Store

SECRET = "correct-horse-battery-staple"


@pytest.fixture(autouse=True)
def no_proxies(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    yield monkeypatch


def written(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """Everything that is in the recording and in what the commands print and write."""
    db, page = str(tmp_path / "cachetap.db"), str(tmp_path / "page.html")
    store = Store(db, write=False)
    records = list(store.records())
    store.close()
    for command in (["report", "--requests"], ["report", "--json"], ["plan"], ["html", "-o", page]):
        main([*command, "--db", db])
    main(["explain", "--db", db, *(str(r.id) for r in records)])
    out = capsys.readouterr()
    return "\n".join([*map(repr, records), out.out, out.err, Path(page).read_text(encoding="utf-8")])


def test_a_key_in_the_address(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            url = f"{h.base}/v1/messages?api-version=2026-12-01&key={SECRET}&beta=true"
            async with h.session.post(url, json=claude_turns(1)[0], headers=HEADERS) as r:
                assert r.status == 200
            assert SECRET in h.fake.seen_paths[0]

    run(go())
    text = written(tmp_path, capsys)
    assert SECRET not in text and KEY not in text
    assert "/v1/messages?api-version=2026-12-01&key=…&beta=true" in text


def test_a_password_in_the_upstreams_address(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    client = (
        "import os, urllib.request as r; r.urlopen(r.Request(os.environ['OPENAI_BASE_URL'] + "
        '\'/chat/completions\', b\'{"model": "gpt-4.1", "messages": []}\', '
        "{'content-type': 'application/json'}))"
    )
    with Background() as api:
        upstream = api.url.replace("://", f"://someone:{SECRET}@") + "/v1"
        db = str(tmp_path / "cachetap.db")
        assert (
            main(["run", "--db", db, "--openai-upstream", upstream, "--", sys.executable, "-c", client]) == 0
        )
        sent = api.fake.seen_headers[0]["Authorization"]
        assert base64.b64decode(sent.split()[1]).decode() == f"someone:{SECRET}"
    printed = "".join(capsys.readouterr())
    assert "#1" in printed and SECRET not in printed
    assert SECRET not in written(tmp_path, capsys)


def test_a_password_in_the_proxys_address(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], no_proxies: pytest.MonkeyPatch
) -> None:
    async def refuse(request: web.Request) -> web.Response:
        raise AssertionError("it does not answer CONNECT")

    async def go() -> str:
        runner, way_out = await serve(refuse)
        async with Harness(tmp_path) as h:
            h.proxy.anthropic = "https://api.example"
            no_proxies.setenv("HTTPS_PROXY", way_out.replace("://", f"://someone:{SECRET}@"))
            status, answer = await h.claude(claude_turns(1)[0])
            assert status == 502
        await runner.cleanup()
        return answer.decode()

    answer = run(go())
    assert "ClientHttpProxyError" in answer and SECRET not in answer
    assert SECRET not in written(tmp_path, capsys)


def test_an_api_that_repeats_the_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    async def echo(request: web.Request) -> web.Response:
        said = f"Received API Key = {request.headers['x-api-key']}"
        return web.json_response({"error": {"type": "auth_error", "message": said}}, status=401)

    async def go() -> bytes:
        runner, url = await serve(echo)
        async with Harness(tmp_path) as h:
            h.proxy.anthropic = url
            _, answer = await h.claude(claude_turns(1)[0])
        await runner.cleanup()
        return answer

    assert KEY.encode() in run(go())  # the client gets what the API said
    text = written(tmp_path, capsys)
    assert "Received API Key = [key]" in text and KEY not in text


def test_tokens_for_mcp_servers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Claude takes them in ``mcp_servers``, OpenAI in the tool, and both on every request."""
    server = {"type": "url", "url": "https://mcp.example", "name": "docs", "authorization_token": SECRET}
    tool = {
        "type": "mcp",
        "server_label": "docs",
        "server_url": "https://mcp.example",
        "authorization": SECRET,
        "headers": {"X-Team": SECRET + "-2", "Cookie": SECRET + '\\"3'},
    }

    async def go() -> None:
        async with Harness(tmp_path, rules="auto") as h:
            await h.claude({**claude_turns(1)[0], "mcp_servers": [server]})
            url = f"{h.base}/v1/responses"
            async with h.session.post(
                url, json={"model": "gpt-5.6-luna", "input": "Hi.", "tools": [tool]}
            ) as r:
                assert r.status == 200
            assert h.fake.requests[0]["mcp_servers"] == [server]
            assert h.fake.requests[1]["tools"] == [tool]

    run(go())
    text = written(tmp_path, capsys)
    assert SECRET not in text
    assert "https://mcp.example" in text


def test_a_new_token_for_an_mcp_server_is_no_change() -> None:
    def body(token: str, turn: int) -> dict[str, Any]:
        tool = {"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example"}
        return {
            "model": "gpt-5.6-luna",
            "instructions": "Answer from the documentation. " * 300,
            "input": [{"role": "user", "content": f"Question {i}."} for i in range(turn)],
            "tools": [{**tool, "authorization": token, "headers": {"X-Session": token}}],
        }

    with Ledger("openai-responses") as api:
        api.send(body("first", 1))
        assert api.send(body("second", 2)).status == "hit"


def test_short_keys_are_left_in_the_text(tmp_path: Path) -> None:
    """Local servers are often given a word like EMPTY for a key. The prompt can contain it, too."""

    async def go() -> None:
        async with Harness(tmp_path) as h:
            body = ask("Which cells are EMPTY?")
            headers = {**HEADERS, "x-api-key": "EMPTY"}
            async with h.session.post(f"{h.base}/v1/messages", json=body, headers=headers) as r:
                assert r.status == 200
            assert json.loads(h.records[1].request) == body

    run(go())


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_only_the_owner_can_read_a_new_recording(tmp_path: Path) -> None:
    db = tmp_path / "cachetap.db"
    Store(db).close()
    assert db.stat().st_mode & 0o077 == 0
