"""What the analyzer keeps of the requests it has seen, and what it finds again."""

from __future__ import annotations

import copy
import random
from typing import Any

import pytest
from harness import SYSTEM, Ledger, ask, claude_turns

from cachetap import analyze
from cachetap.analyze import RECENT, Analyzer


def unrelated(seed: int) -> dict[str, Any]:
    """The request of an agent that has nothing in common with the others but its tools."""
    words = random.Random(seed).choices("abcdefghijklmnopqrstuvwxyz", k=6000)
    return ask(f"Question {seed}", system=" ".join("".join(words[i : i + 6]) for i in range(0, 6000, 6)))


def noise(api: Ledger, n: int) -> None:
    for _ in range(n):
        assert api.send(unrelated(len(api.records)), after=1).status == "cold"


def test_a_conversation_is_found_again_after_many_other_requests() -> None:
    with Ledger() as api:
        turns = claude_turns(3)
        api.send(turns[0])
        noise(api, 2 * RECENT)
        f = api.send(turns[1])
        assert (f.status, f.ancestor) == ("hit", 1)
        noise(api, 2 * RECENT)
        turns[2]["system"][0]["text"] = "It is 10:01. " + SYSTEM
        f = api.send(turns[2])
        assert (f.status, f.cause, f.ancestor) == ("miss", "system", 2 * RECENT + 2)


def test_requests_that_ran_at_the_same_time_are_compared_too() -> None:
    """The next request of an agent is compared with its last one, however many others are under way."""
    with Ledger() as api:
        turns = claude_turns(2)
        api.send(turns[0])
        going = [api.start(unrelated(i), after=1) for i in range(2 * RECENT)]
        f = api.send(turns[1])
        assert (f.status, f.ancestor) == ("hit", 1)
        assert {api.finish(request).status for request in going} == {"cold"}


def test_a_live_analyzer_lets_go_of_what_it_has_reported() -> None:
    api = Ledger()
    api.analyzer = Analyzer(live=True)
    for body in claude_turns(60):
        api.send(body)
    assert [f.status for f in api.findings] == ["cold"] + ["hit"] * 59
    kept = api.analyzer
    assert len(kept.prompts) <= RECENT + 1
    assert len(kept.findings) == len(kept.plans) == len(kept.responses) == len(kept.prompts)
    # The text of the conversation once, and a list of its parts for each of the prompts.
    newest = kept.prompts[60]
    text = sum(segment.size for segment in newest.segments)
    assert text <= kept._held <= text + len(kept.prompts) * analyze._overhead(newest) + 10_000


def test_old_conversations_make_room(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyze, "ROOM", 200_000)
    api = Ledger()
    api.analyzer = Analyzer(live=True)
    turns = claude_turns(2)
    api.send(turns[0])
    noise(api, 100)
    assert len(api.analyzer.prompts) < 60
    assert 1 not in api.analyzer.prompts
    # Without the first turn there is nothing to compare with. The bill says what happened.
    f = api.send(turns[1], after=0)
    assert (f.status, f.ancestor is None or f.ancestor > 1) == ("cold", True)


def test_a_replay_keeps_what_explain_will_show(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyze, "ROOM", 0)
    api = Ledger()
    turns = claude_turns(40)
    turns[20]["system"][0]["text"] = "Something else. " + SYSTEM
    for body in turns:
        api.send(body)
    misses = [f.rid for f in api.findings if f.status == "miss"]
    assert misses == [21]
    analyzer = Analyzer(keep={3})
    analyzer.replay(api.records)
    assert {3, 21} <= set(analyzer.prompts)
    assert len(analyzer.prompts) < 30


def test_a_failed_request_leaves_no_trace() -> None:
    with Ledger() as api:
        turns = claude_turns(3)
        api.send(turns[0])
        rec, _ = api.start(turns[1])
        api.now += 1
        rec.status, rec.finished, rec.response = 529, api.now, b'{"error": {"type": "overloaded_error"}}'
        assert api.analyzer.finish(rec).status == "error"
        f = api.send(turns[2])
        assert (f.status, f.ancestor) == ("hit", 1)
        assert api.analyzer.last_time == rec.finished + 12


def test_bodies_can_be_read_one_at_a_time() -> None:
    api = Ledger()
    for body in claude_turns(3):
        api.send(body)
    bodies = {r.id: {"request": r.request, "response": r.response} for r in api.records}
    light: list[Any] = [copy.copy(r) for r in api.records]
    for record in light:
        record.request = record.response = b""
    found = Analyzer().replay(light, lambda rid, name: bodies[rid][name])
    assert [f.status for f in found] == ["cold", "hit", "hit"]
