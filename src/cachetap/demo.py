"""The session behind ``cachetap demo``: made up, but recorded like any other.

An agent with a script looks for a bug.  Its requests go through the real proxy to ``StandIn``, which
takes the place of the Claude API.  The system prompt says what time it is, to the minute.  Requests of
the same minute start alike, so all looks well, until the next minute begins.  Later the user takes a
break, longer than a cache entry lasts.

The analysis never uses the stand-in: it sees requests and bills, as always.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Callable, Iterator
from typing import Any

from aiohttp import ClientSession, web

from .analyze import Finding
from .proxy import Proxy
from .store import Record, Store

MODEL = "claude-opus-5"
BREAK = 300.0  # seconds: a pause that is worth a word

TOOLS: list[dict[str, Any]] = [
    {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": {key: {"type": "string"}}, "required": [key]},
    }
    for name, key, description in (
        ("read_file", "path", "Read a file of the repository. Returns its text with line numbers."),
        ("edit_file", "path", "Replace a passage of a file. The passage has to occur in it exactly once."),
        ("search", "pattern", "Search the repository for a regular expression. Returns the lines found."),
        ("run_tests", "path", "Run the tests under a path. Returns what they print."),
    )
]

RULES = "\n".join(
    f"{area}: {rule}"
    for area in ("Cart", "Checkout", "Discounts", "Invoices", "Payments", "Shipping", "Stock")
    for rule in (
        "amounts are kept in cents, as integers, and rounded once, at the end.",
        "read the tests of a module before you change it, and run them after every change.",
        "every call to another service has a timeout, and says in the log how long it took.",
        "names say what a thing is for; a comment says why, never what.",
        "a change that customers can see needs a line in the changelog.",
        "never write a customer's address, card or token to a log.",
    )
)

TASK = (
    "test_checkout fails since yesterday: a cart with a coupon is off by one cent. Find out why and fix it."
)
MORE = "Good. Now add a test for a cart with two coupons."

# Seconds since the start, the tool the model asks for and with what, and how many lines come back.
SCRIPT: list[tuple[float, str, str, int]] = [
    (0, "run_tests", "tests/test_checkout.py", 90),
    (9, "read_file", "shop/checkout.py", 420),
    (21, "read_file", "shop/discounts.py", 380),
    (36, "search", "round\\(", 110),
    (50, "read_file", "shop/money.py", 260),
    (64, "read_file", "tests/test_checkout.py", 510),
    (88, "edit_file", "shop/discounts.py", 12),
    (121, "run_tests", "tests/test_checkout.py", 90),
    (140, "read_file", "shop/invoices.py", 440),
    (182, "run_tests", "tests", 160),
    (205, "", "The discount was rounded before the tax was added. It is rounded once now, at the end.", 0),
    (920, "read_file", "tests/test_discounts.py", 300),
    (941, "edit_file", "tests/test_discounts.py", 12),
]


def _output(tool: str, argument: str, lines: int) -> str:
    """What a tool returns: enough of something to fill a prompt."""
    if tool == "run_tests":
        return "\n".join(f"{argument}::test_{n:03} {'FAILED' if n == 41 else 'PASSED'}" for n in range(lines))
    return "\n".join(
        f"{n:4}  {'def' if n % 5 == 1 else '    total ='} step_{n}(cart, {n * 7 % 100})  # {argument}"
        for n in range(1, lines + 1)
    )


def session(start: float) -> Iterator[tuple[float, dict[str, Any], dict[str, Any]]]:
    """The requests: when each is sent, its body, and the block it is answered with."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": TASK}]}]
    for n, (at, tool, argument, lines) in enumerate(SCRIPT):
        now = time.strftime("%Y-%m-%d %H:%M", time.localtime(start + at))
        system = (
            f"You are a coding agent. You work on the code of a web shop.\nCurrent time: {now}\n\n{RULES}"
        )
        body = {
            "model": MODEL,
            "max_tokens": 4096,
            "cache_control": {"type": "ephemeral"},
            "tools": TOOLS,
            "system": [{"type": "text", "text": system}],
            "messages": list(messages),
        }
        if tool:
            key = next(iter(next(t for t in TOOLS if t["name"] == tool)["input_schema"]["properties"]))
            answer = {"type": "tool_use", "id": f"toolu_{n:02}", "name": tool, "input": {key: argument}}
            output = _output(tool, argument, lines)
            reply = {"type": "tool_result", "tool_use_id": answer["id"], "content": output}
        else:
            answer, reply = {"type": "text", "text": argument}, {"type": "text", "text": MORE}
        yield at, body, answer
        messages += [{"role": "assistant", "content": [answer]}, {"role": "user", "content": [reply]}]


class Clock:
    """Real time within a request, and a jump to the next one."""

    def __init__(self) -> None:
        self.shift = 0.0

    def __call__(self) -> float:
        return time.time() + self.shift

    def jump(self, to: float) -> None:
        self.shift = to - time.time()


class StandIn:
    """As much of the Claude API as the session needs.

    Each prompt is cached through its last block, for 5 minutes from the start of the last request that
    used it. The next request finds it if one of its last 20 blocks ends there. A token is 4 bytes.
    """

    def __init__(self, clock: Callable[[], float]) -> None:
        self.clock = clock
        self.expires: dict[bytes, float] = {}  # by the hash of the prompt through a block
        self.answer: dict[str, Any] = {}

    def bill(self, body: dict[str, Any]) -> dict[str, int]:
        blocks: list[Any] = [*body["tools"], *body["system"]]
        blocks += [(m["role"], block) for m in body["messages"] for block in m["content"]]
        chain, total = [(hashlib.blake2b(body["model"].encode()).digest(), 0)], 0
        for block in blocks:
            raw = json.dumps(block).encode()
            total += math.ceil(len(raw) / 4)
            chain.append((hashlib.blake2b(chain[-1][0] + raw).digest(), total))
        now, read = self.clock(), 0
        for key, tokens in reversed(chain[-20:]):
            if self.expires.get(key, 0.0) > now:
                self.expires[key] = now + 300
                read = tokens
                break
        self.expires[chain[-1][0]] = now + 300
        return {
            "input_tokens": 0,
            "cache_read_input_tokens": read,
            "cache_creation_input_tokens": total - read,
            "output_tokens": math.ceil(len(json.dumps(self.answer)) / 4),
        }

    async def messages(self, request: web.Request) -> web.Response:
        body = await request.json()
        message = {
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [self.answer],
            "stop_reason": "tool_use" if self.answer["type"] == "tool_use" else "end_turn",
            "usage": self.bill(body),
        }
        await asyncio.sleep(0.15)  # so that one can watch
        return web.json_response(message)


async def record(
    store: Store, on_finding: Callable[[Record, Finding], None], on_break: Callable[[float], None]
) -> None:
    """Play the session, and record it in ``store``. It ends about now."""
    start = (time.time() - SCRIPT[-1][0]) // 60 * 60 + 5
    clock = Clock()
    clock.jump(start)
    api = StandIn(clock)
    app = web.Application(client_max_size=1024**3)
    app.router.add_post("/v1/messages", api.messages)
    runner = web.AppRunner(app, access_log=None, handle_signals=False)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    upstream = f"http://127.0.0.1:{runner.addresses[0][1]}"
    proxy = Proxy(store, anthropic=upstream, on_finding=on_finding, clock=clock)
    port = await proxy.start(port=0)
    before = 0.0
    try:
        async with ClientSession(headers={"anthropic-version": "2023-06-01", "x-api-key": "demo"}) as client:
            for at, body, api.answer in session(start):
                if at - before >= BREAK:
                    on_break(at - before)
                clock.jump(start + at)
                async with client.post(f"http://127.0.0.1:{port}/v1/messages", json=body) as response:
                    await response.read()
                before = at
    finally:
        await proxy.stop()
        await runner.cleanup()
