"""Requests that the API refuses because of the thinking they send back: what changed before it."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from harness import SYSTEM, TOOLS, Harness, run

from cachetap.analyze import Analyzer
from cachetap.findings import Finding
from cachetap.report import Style, explain, report
from cachetap.store import Store

MODEL = "claude-opus-5-6"
Body = dict[str, Any]


class Agent:
    """Runs a tool loop on a model that checks what thinking is bound to."""

    def __init__(self, api: Harness, stream: bool = False) -> None:
        self.api, self.stream = api, stream
        self.body: Body = {
            "model": MODEL,
            "max_tokens": 256,
            "cache_control": {"type": "ephemeral"},
            "tools": copy.deepcopy(TOOLS),
            "system": [{"type": "text", "text": "It is 10:01.\n" + SYSTEM}],
            "messages": [{"role": "user", "content": "Find the bug."}],
        }

    async def turn(self, reminder: str = "") -> Finding:
        """One request. If it went well, its answer and the next message go into the history."""
        if reminder:
            note = {"role": "system", "clear_at": "next_user_message", "content": reminder}
            self.body["messages"].append(note)
        status, raw = await self.api.claude(self.body, self.stream)
        if status == 200:
            content = _content(raw) if self.stream else json.loads(raw)["content"]
            n = len(self.body["messages"])
            self.body["messages"] += [
                {"role": "assistant", "content": content},
                {"role": "user", "content": [{"type": "text", "text": f"Go on, step {n}."}]},
            ]
        return self.api.last()


def _content(raw: bytes) -> list[Body]:
    """The blocks of a streamed answer, put together."""
    events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")]
    out: list[Body] = []
    for event in events:
        if event["type"] == "content_block_start":
            out.append(dict(event["content_block"]))
        elif event["type"] == "content_block_delta":
            for key, value in event["delta"].items():
                if key != "type":
                    out[-1][key] += value
    return out


def refused(tmp_path: Path, edit: Callable[[Body], object], turns: int = 3, **how: Any) -> Finding:
    """What cachetap says when ``edit`` is done to a conversation that went well for some turns."""

    async def go() -> Finding:
        async with Harness(tmp_path) as api:
            agent = Agent(api, **how)
            for _ in range(turns):
                assert (await agent.turn()).status in ("cold", "hit")
            edit(agent.body)
            return await agent.turn()

    live = run(go())
    store = Store(tmp_path / "cachetap.db", write=False)
    again = Analyzer(rules="anthropic").replay(store.records(bodies=False), store.body)[-1]
    store.close()
    assert again.as_dict() == live.as_dict()
    return live


def new_minute(body: Body) -> None:
    body["system"][0]["text"] = "It is 10:02.\n" + SYSTEM


@pytest.mark.parametrize("stream", [False, True])
def test_a_clock_in_the_system_prompt(tmp_path: Path, stream: bool) -> None:
    f = refused(tmp_path, new_minute, stream=stream)
    assert (f.status, f.cause, f.ancestor) == ("error", "bound", 1)
    assert f.change is not None and f.change.kind == "timestamp"
    assert (f.change.old[:12], f.change.new[:12]) == ("It is 10:01.", "It is 10:02.")
    assert f.message == (
        "the API refused the thinking in `messages[1].content[0]`: it was part of the answer to #1, and "
        "since then a timestamp changed in `system[0]`, character 10"
    )
    assert "leave them there" in (f.fix or "")
    assert "bound to a different conversation" in f.notes[0]


def _swap(body: Body) -> None:
    body["tools"].reverse()


def _drop_oldest(body: Body) -> None:
    del body["messages"][0]["content"], body["messages"][1:3]
    body["messages"][0]["content"] = "Go on."


def _summarize(body: Body) -> None:
    body["messages"][2]["content"] = [{"type": "text", "text": "Go on (summarized)."}]


def _insert(body: Body) -> None:
    body["messages"][3:3] = [{"role": "user", "content": [{"type": "text", "text": "By the way."}]}]


def _skip_thinking(body: Body) -> None:
    del body["messages"][3]["content"][0]


@pytest.mark.parametrize(
    ("edit", "kind", "path", "block", "rid"),
    [
        (_swap, "tools_reordered", "tools", "messages[1].content[0]", 1),
        (_drop_oldest, "history_edited", "messages[0].content", "messages[1].content[0]", 2),
        (_summarize, "history_edited", "messages[2].content[0]", "messages[3].content[0]", 2),
        (_insert, "history_edited", "messages[3].content[0]", "messages[4].content[0]", 2),
        (_skip_thinking, "thinking_gap", "messages[5].content[0]", "messages[5].content[0]", 3),
    ],
)
def test_other_changes(
    tmp_path: Path, edit: Callable[[Body], None], kind: str, path: str, block: str, rid: int
) -> None:
    f = refused(tmp_path, edit)
    assert f.change is not None
    assert (f.cause, f.change.kind, f.change.path, f.ancestor) == ("bound", kind, path, rid)
    assert f"`{block}`" in f.message
    assert ("drop_block" in (f.fix or "")) == (kind == "history_edited")  # it can be meant


def _markers(body: Body) -> None:
    body["system"][0]["cache_control"] = {"type": "ephemeral"}


def _key_order(body: Body) -> None:
    body["tools"] = [dict(reversed(tool.items())) for tool in body["tools"]]


def _effort(body: Body) -> None:
    body["output_config"] = {"effort": "low"}


def _without_oldest_thinking(body: Body) -> None:
    del body["messages"][1]["content"][0]


@pytest.mark.parametrize("edit", [_markers, _key_order, _effort, _without_oldest_thinking])
def test_what_the_api_does_not_mind(tmp_path: Path, edit: Callable[[Body], None]) -> None:
    f = refused(tmp_path, edit)
    assert f.usage is not None
    assert f.cause != "bound"


def test_a_reminder_that_was_not_sent_again(tmp_path: Path) -> None:
    """The model has not read it since, but the API compares what is sent."""

    async def go() -> list[Finding]:
        async with Harness(tmp_path) as api:
            agent = Agent(api)
            await agent.turn("Reply in one line.")
            hit = await agent.turn("Reply in one line.")
            agent.body["messages"] = [m for m in agent.body["messages"] if m["role"] != "system"]
            return [hit, await agent.turn()]

    hit, f = run(go())
    assert hit.status == "hit"
    assert f.message == (
        "the API refused the thinking in `messages[1].content[0]`: it was part of the answer to #1, and "
        "since then `messages[1].content` was left out"
    )


def test_a_recording_that_began_later(tmp_path: Path) -> None:
    """Where the block comes from is not known: the request before has to do."""

    async def go() -> tuple[Finding, Finding]:
        async with Harness(tmp_path) as api:
            agent = Agent(api)
            await agent.turn()
            await agent.turn()
            api.proxy.analyzer = Analyzer(rules="anthropic", load=api.store.body)
            await agent.turn()
            seen = copy.deepcopy(agent.body)
            new_minute(agent.body)
            f = await agent.turn()
            api.proxy.analyzer = Analyzer(rules="anthropic", load=api.store.body)
            agent.body = seen
            new_minute(agent.body)
            return f, await agent.turn()

    f, alone = run(go())
    assert f.message == (
        "the API refused the thinking in `messages[1].content[0]`: something before it has changed. "
        "Compared with #3, a timestamp changed in `system[0]`, character 10"
    )
    assert (alone.cause, alone.change) == ("bound", None)
    assert "does not show what" in alone.message
    assert "once for a conversation" in (alone.fix or "")


def test_dropped_blocks_are_a_note(tmp_path: Path) -> None:
    async def go() -> Finding:
        async with Harness(tmp_path) as api:
            agent = Agent(api)
            agent.body["thinking"] = {
                "type": "adaptive",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"},
            }
            await agent.turn()
            await agent.turn()
            new_minute(agent.body)
            return await agent.turn()

    f = run(go())
    assert (f.status, f.cause) == ("miss", "timestamp")
    assert (
        "the API dropped 2 thinking blocks that were sent back, from `messages[1].content[0]` on, because "
        "something before them has changed (since #1: a timestamp changed in `system[0]`, character 10)"
    ) in f.notes


def test_the_report_and_explain(tmp_path: Path) -> None:
    async def go() -> tuple[str, str]:
        async with Harness(tmp_path) as api:
            agent = Agent(api)
            await agent.turn()
            await agent.turn()
            new_minute(agent.body)
            await agent.turn()
            await agent.turn()
            findings = [api.findings[rid] for rid in sorted(api.findings)]
            plain = Style(False)
            text = report(findings, api.records, plain)
            return text, explain(api.records[4], findings[3], None, api.proxy.analyzer, plain)

    text, detail = run(go())
    assert "Refused, because thinking that is sent back is bound to what came before it" in text
    assert "2 × a timestamp changed in `system[0]` #3 #4" in text
    assert "- It is 10:01." in detail and "+ It is 10:02." in detail
    assert "error: the API refused the thinking" in detail
