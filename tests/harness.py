"""Runs cachetap in front of the fake API, and builds realistic agent prompts."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
from fake_upstream import Clock, Fake

from cachetap.analyze import Analyzer, Finding
from cachetap.pricing import gpt_version
from cachetap.proxy import Proxy
from cachetap.store import Record, Store

KEY = "sk-ant-test-0123456789"
SYSTEM = "You are a meticulous research assistant working inside a coding agent. " + " ".join(
    f"Guideline {i}: check every claim against the repository before you answer, "
    "and say which file it came from."
    for i in range(60)
)
TOOLS = [
    {
        "name": name,
        "description": f"{name}: " + "operate on the repository. " * 12,
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["path"],
        },
    }
    for name in ("read_file", "search", "run_tests")
]


class Harness:
    def __init__(self, tmp: Path, rules: str = "anthropic", **fake: Any) -> None:
        self.clock = Clock()
        self.fake = Fake(self.clock, **fake)
        self.db = tmp / "cachetap.db"
        self.rules = rules
        self.findings: dict[int, Finding] = {}
        self.records: dict[int, Record] = {}

    async def __aenter__(self) -> Harness:
        self.runner = web.AppRunner(self.fake.app())
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.upstream = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        self.store = Store(self.db)
        self.proxy = Proxy(
            self.store,
            Analyzer(rules=self.rules, load=self.store.body),
            anthropic=self.upstream,
            openai=self.upstream + "/v1",
            on_finding=self._found,
            clock=self.clock,
        )
        port = await self.proxy.start("127.0.0.1", 0)
        self.base = f"http://127.0.0.1:{port}"
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.session.close()
        await self.proxy.stop()
        await self.runner.cleanup()
        self.store.close()

    def _found(self, rec: Record, finding: Finding) -> None:
        self.findings[rec.id] = finding
        self.records[rec.id] = rec

    async def claude(self, body: dict[str, Any], stream: bool = False) -> tuple[int, bytes]:
        headers = {"x-api-key": KEY, "anthropic-version": "2023-06-01"}
        payload = dict(body, stream=True) if stream else body
        async with self.session.post(f"{self.base}/v1/messages", json=payload, headers=headers) as r:
            return r.status, await r.read()

    async def chat(self, body: dict[str, Any]) -> tuple[int, bytes]:
        headers = {"Authorization": "Bearer sk-openai-test"}
        async with self.session.post(f"{self.base}/v1/chat/completions", json=body, headers=headers) as r:
            return r.status, await r.read()

    def last(self) -> Finding:
        return self.findings[max(self.findings)]


class Ledger:
    """Requests that the fake API bills and cachetap analyzes, without a network or a real clock."""

    def __init__(
        self,
        api: str = "anthropic",
        upstream: str | None = None,
        rules: str | None = None,
        **fake: Any,
    ) -> None:
        self.fake = Fake(Clock(), **fake)
        self.api, self.rules = api, rules
        self.upstream = upstream or {"anthropic": "https://api.anthropic.com"}.get(
            api, "https://api.openai.com/v1"
        )
        self.analyzer = Analyzer(rules=rules)
        self.findings: list[Finding] = []
        self.records: list[Record] = []
        self.now = 1_800_000_000.0

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, kind: object, *exc: object) -> None:
        if kind is None:  # whatever the test was about, the report has to say what the live lines said
            again = Analyzer(rules=self.rules).replay(self.records)
            assert [f.as_dict() for f in again] == [
                f.as_dict() for f in sorted(self.analyzer.close(), key=lambda f: f.rid)
            ]

    def send(self, body: dict[str, Any], after: float = 10.0, **response: Any) -> Finding:
        """One request, ``after`` seconds later than the last. ``response`` goes into the answer."""
        return self.finish(self.start(body, after), **response)

    def start(self, body: dict[str, Any], after: float = 10.0, key: str = "k1") -> tuple[Record, Any]:
        self.now += after
        rec = Record(len(self.records) + 1, self.now, upstream=self.upstream, api=self.api, key=key)
        rec.model, rec.status, rec.content_type = str(body.get("model")), 200, "application/json"
        rec.request = json.dumps(body).encode()
        self.records.append(rec)
        self.analyzer.begin(rec)
        if self.api == "anthropic":
            return rec, self.fake.claude_usage(body, self.now)
        if gpt_version(rec.model) >= (5, 6):
            return rec, self.fake.gpt56_usage(body, self.now)
        return rec, (self.fake.openai_usage(body, self.now), [])

    def finish(self, started: tuple[Record, Any], after: float = 1.0, **response: Any) -> Finding:
        rec, (usage, written) = started
        self.now += after
        rec.first_byte = self.now
        self.fake._ready(written, self.now)
        self.analyzer.first_byte(rec)
        self.now += after
        rec.finished = self.now
        rec.response = json.dumps({"model": rec.model, "usage": usage, **response}).encode()
        finding = self.analyzer.finish(rec)
        self.findings.append(finding)
        return finding


def claude_turns(
    n: int,
    system: str = SYSTEM,
    stamp: Any = None,
    tools: Any = TOOLS,
    model: str = "claude-sonnet-4-6",
    automatic: bool = True,
) -> list[dict[str, Any]]:
    """The requests an agent loop sends over ``n`` turns: each repeats the history and adds a turn."""
    bodies = []
    messages: list[dict[str, Any]] = []
    for turn in range(n):
        messages.append({"role": "user", "content": f"Question {turn}: what does module {turn} do?"})
        text = system if stamp is None else f"Current time: {stamp(turn)}.\n{system}"
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": 256,
            "system": [{"type": "text", "text": text}],
            "messages": copy.deepcopy(messages),
        }
        if tools:
            body["tools"] = copy.deepcopy(tools)
        if automatic:
            body["cache_control"] = {"type": "ephemeral"}
        bodies.append(body)
        messages.append({"role": "assistant", "content": f"Module {turn} parses the configuration. " * 3})
    return bodies


def ask(
    question: Any,
    system: str = SYSTEM,
    model: str = "claude-sonnet-4-6",
    mark_system: Any = None,
) -> dict[str, Any]:
    """The first request of a conversation, with automatic caching."""
    block: dict[str, Any] = {"type": "text", "text": system}
    if mark_system:
        block["cache_control"] = mark_system
    return {
        "model": model,
        "max_tokens": 256,
        "tools": copy.deepcopy(TOOLS),
        "system": [block],
        "messages": [{"role": "user", "content": question}],
        "cache_control": {"type": "ephemeral"},
    }


def tool_loop(
    turns: int, steps: int = 2, model: str = "claude-sonnet-4-6", thinking: bool = True
) -> list[dict[str, Any]]:
    """What an agent sends that calls ``steps`` tools for each of ``turns`` tasks."""
    bodies: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []

    def request() -> None:
        bodies.append({**ask("", model=model), "messages": copy.deepcopy(messages)})

    for turn in range(turns):
        messages.append({"role": "user", "content": f"Task {turn}: " + "look into it. " * 40})
        for step in range(steps):
            request()
            name = f"toolu_{turn}{step}"
            blocks: list[dict[str, Any]] = [
                {"type": "tool_use", "id": name, "name": "search", "input": {"path": str(step)}}
            ]
            if thinking:
                thought = f"Thought {turn}.{step}. " * 60
                blocks.insert(0, {"type": "thinking", "thinking": thought, "signature": "c2ln"})
            result = {"type": "tool_result", "tool_use_id": name, "content": f"Result {turn}.{step}. " * 60}
            messages.append({"role": "assistant", "content": blocks})
            messages.append({"role": "user", "content": [result]})
        request()
        messages.append({"role": "assistant", "content": [{"type": "text", "text": f"Done with {turn}."}]})
    return bodies


def run(coro: Any) -> Any:
    return asyncio.run(coro)


class Background:
    """The fake API on its own thread, for tests that run cachetap's CLI in the foreground."""

    def __init__(self, **fake: Any) -> None:
        self.fake = Fake(Clock(), **fake)
        self.ready = threading.Event()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.runner = runner = web.AppRunner(self.fake.app())
        self.loop.run_until_complete(runner.setup())
        self.loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", 0).start())
        self.url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        self.ready.set()
        self.loop.run_forever()

    def __enter__(self) -> Background:
        self.thread.start()
        self.ready.wait(10)
        return self

    def __exit__(self, *exc: object) -> None:
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
