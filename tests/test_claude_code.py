"""Claude Code holds many conversations: a session, its subagents, a new history after /compact.

The requests have the form of those that version 2.1.332 sends: tools, three system blocks with a
breakpoint on the last two, and one on the last block of the newest message.
"""

from __future__ import annotations

from typing import Any

import pytest
from harness import SYSTEM, Ledger

MAIN = ("Agent", "Edit", "Glob", "Grep", "ListAgents", "Read", "Workflow", "Write")
SUB = ("Agent", "Edit", "Glob", "Grep", "Read", "Write")
MARK = {"cache_control": {"type": "ephemeral"}}


class Session:
    """A session of Claude Code, or one of its subagents."""

    def __init__(
        self,
        question: str,
        role: str = "work with the user",
        tools: tuple[str, ...] = MAIN,
        model: str = "claude-opus-5",
    ) -> None:
        self.tools = [
            {"name": name, "description": f"{name}. {SYSTEM[:1500]}", "input_schema": {"type": "object"}}
            for name in tools
        ]
        self.system = [
            {"type": "text", "text": f"x-anthropic-billing-header: cc_version=2.1.332.{len(role):03x};"},
            {
                "type": "text",
                "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK.",
                **MARK,
            },
            {"type": "text", "text": "\n".join(f"Rule {i} to {role}." for i in range(300)), **MARK},
        ]
        self.model = model
        self.messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<system-reminder>\nCodebase and user instructions\n"},
                    {"type": "text", "text": question},
                ],
            },
            {"role": "system", "content": f"# Environment\n{SYSTEM}"},
        ]

    def body(self, **more: Any) -> dict[str, Any]:
        *earlier, newest = self.messages
        parts = newest["content"]
        parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts
        newest = {**newest, "content": [*parts[:-1], {**parts[-1], **MARK}]}
        out = {"model": self.model, "max_tokens": 32000, "system": self.system, "tools": self.tools}
        return {**out, "messages": [*earlier, newest], **more}

    def read(self, result: str) -> None:
        """The model reads a file."""
        name = f"toolu_{len(self.messages)}"
        call = {"type": "tool_use", "id": name, "name": "Read", "input": {"file_path": "shop.py"}}
        done = {"type": "tool_result", "tool_use_id": name, "content": result}
        self.messages += [{"role": "assistant", "content": [call]}, {"role": "user", "content": [done]}]


def test_subagents_have_conversations_of_their_own() -> None:
    """They share some tools with the session, and all but their task with each other: none of that is a
    conversation that went on with a change, and neither is one of them on another model."""
    with Ledger() as api:
        session = Session("Look at every file.")
        assert api.send(session.body()).status == "cold"
        agents = [Session(f"Look at file {i}.", "do a task", SUB) for i in range(2)]
        agents.append(Session("Look at file 2.", "do a task", SUB, model="claude-haiku-4-5"))
        first = [api.send(agent.body()) for agent in agents]
        assert [f.status for f in first] == ["cold", "hit", "cold"]
        for _ in range(3):
            for agent in agents:
                agent.read("def total(cart): ...")  # the same for all of them
            going = [api.start(agent.body(), after=0.1) for agent in agents]
            second = [api.finish(request) for request in going]
            assert [f.status for f in second] == ["hit"] * 3
            assert [f.ancestor for f in second] == [f.rid for f in first]
            first = second
        session.read("Three files, all fine.")
        assert api.send(session.body()).ancestor == 1


def test_subagents_that_start_at_the_same_moment() -> None:
    with Ledger() as api:
        going = [api.start(Session(f"Look at {i}.", "do a task", SUB).body(), after=0.1) for i in range(2)]
        a, b = (api.finish(request) for request in going)
        assert (a.status, b.status, b.cause) == ("cold", "miss", "pending")
        assert b.possible < b.usage.prompt  # what they share ends before the task
        assert "start one first" in (b.fix or "")


def test_a_new_history_after_compact() -> None:
    with Ledger() as api:
        session = Session("What does shop.py do?")
        for i in range(4):
            api.send(session.body())
            session.read(f"result {i} " * 200)
        again = Session("This session is being continued from a previous conversation.")
        f = api.send(again.body())
        assert (f.status, f.cause, f.notes) == ("hit", None, [])


@pytest.mark.parametrize("answered", [False, True])
def test_a_change_within_a_session_is_found(answered: bool) -> None:
    """From the second request on: the first one has no answer yet to know the conversation by."""
    with Ledger() as api:
        session = Session("What does shop.py do?")
        api.send(session.body())
        if answered:
            session.read("def total(cart): ...")
            api.send(session.body())
        session.read("Prices are in cents.")
        session.tools = Session("", tools=(*MAIN, "mcp__shop__price")).tools
        f = api.send(session.body())
        assert (f.status, f.cause, f.ancestor) == ("miss", "tool_added", 1 + answered)


def test_two_agents_of_one_program() -> None:
    """The same goes for programs that run several agents: each has instructions of its own."""

    def request(role: str, tools: tuple[str, ...] = SUB) -> dict[str, Any]:
        body = Session("Make the cart faster.", role, tools).body()
        return {**body, "system": body["system"][2:]}

    with Ledger() as api:
        for role, tools in (("plan", MAIN), ("write code", SUB)):
            f = api.send(request(role, tools))
            assert (f.status, f.cause) == ("cold", None)
        f = api.send(request("review code"))  # its tools are those of the last one
        assert (f.status, f.cause) == ("miss", "after_breakpoint")
        assert "`tools[5]`" in (f.fix or "")
        assert api.send(request("review code", SUB[1:])).cause == "tool_removed"  # the same one, changed
