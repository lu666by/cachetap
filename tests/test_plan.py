"""``cachetap plan``: its proposals have to work, and to save what it says they save.

The proof is an experiment. The edited requests are sent to the fake API at the times of the originals.
It bills them by the published rules in code of its own, and knows nothing of the forecast.
"""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import pytest
from fake_upstream import Clock, Fake
from harness import SYSTEM, TOOLS, Ledger, ask, claude_turns, tool_loop

import cachetap.plan
from cachetap.analyze import Analyzer, events
from cachetap.plan import Outcome, Proposal, Trials, plan
from cachetap.pricing import Prices, cost, gpt_version
from cachetap.prompt import parse_prompt
from cachetap.report import Style, proposals
from cachetap.usage import parse_response

Body = dict[str, Any]
HOUR = {"type": "ephemeral", "ttl": "1h"}
MANUAL = " ".join(f"Rule {i} is to be read together with rule {i * 7 % 90}, twice." for i in range(400))
HANDBOOK = " ".join(f"Step {i} follows step {i * 5 % 80}, and never before noon." for i in range(400))


# -- sessions -----------------------------------------------------------------------------


def clock(turn: int) -> str:
    return f"12:{turn:02}:00"


def played(bodies: Sequence[Body], gaps: Sequence[float] = (10,), api: Ledger | None = None) -> Ledger:
    with api or Ledger() as api:
        for i, body in enumerate(bodies):
            api.send(body, gaps[i % len(gaps)])
    return api


def chat(turns: int, model: str, stamp: Callable[[int], str] | None = None) -> list[Body]:
    """The turns of ``claude_turns`` as Chat Completions requests."""
    out = []
    for body in claude_turns(turns, stamp=stamp, model=model):
        system = {"role": "system", "content": body["system"][0]["text"]}
        tools = [
            {"type": "function", "function": {**tool, "parameters": tool["input_schema"]}} for tool in TOOLS
        ]
        out.append({"model": model, "messages": [system, *body["messages"]], "tools": tools})
    return out


def responses(turns: int, model: str, stamp: Callable[[int], str] | None = None) -> list[Body]:
    """The same as Responses requests, the system prompt in ``instructions``."""
    out = []
    for body in claude_turns(turns, stamp=stamp, model=model):
        items = []
        for message in body["messages"]:
            kind = "input_text" if message["role"] == "user" else "output_text"
            items.append({**message, "content": [{"type": kind, "text": message["content"]}]})
        out.append({"model": model, "instructions": body["system"][0]["text"], "input": items})
    return out


def as_developer_message(bodies: Sequence[Body]) -> list[Body]:
    out = []
    for body in bodies:
        part = {"type": "input_text", "text": body["instructions"]}
        first = {"role": "developer", "content": [part]}
        out.append({"model": body["model"], "input": [first, *body["input"]]})
    return out


def shuffled(bodies: Sequence[Body]) -> list[Body]:
    dice = random.Random(1)
    return [{**body, "tools": dice.sample(body["tools"], len(body["tools"]))} for body in bodies]


def many_files(turns: int, blocks: int = 30) -> list[Body]:
    """Every turn adds more blocks than Anthropic's lookback goes back."""
    out: list[Body] = []
    messages: list[Any] = []
    for turn in range(turns):
        files = [{"type": "text", "text": f"File {turn}.{i}: " + "x = 1; " * 10} for i in range(blocks)]
        messages.append({"role": "user", "content": files})
        out.append({**ask(""), "messages": copy.deepcopy(messages)})
        messages.append({"role": "assistant", "content": f"Read the files of turn {turn}."})
    return out


def in_parallel(waves: int, at_once: int, **how: Any) -> Ledger:
    with Ledger() as api:
        for wave in range(waves):
            parts = [f"Wave {wave}, part {i}: " + "look closely. " * 20 for i in range(at_once)]
            started = [api.start(ask(part, **how), 0.1) for part in parts]
            for one in started:
                api.finish(one, 0.1)
    return api


def about(document: str, questions: Sequence[str]) -> list[Body]:
    return [ask(f"{document}\n\n{question}") for question in questions]


SESSIONS: dict[str, Callable[[], Ledger]] = {
    "a clock": lambda: played(claude_turns(10, stamp=clock)),
    "a clock, tools in a loop": lambda: played(
        [{**body, "system": f"Now: {clock(i)}.\n{SYSTEM}"} for i, body in enumerate(tool_loop(4, 3))]
    ),
    "a clock, 512 tokens minimum": lambda: played(
        claude_turns(10, stamp=clock, model="claude-opus-5-5"), [100]
    ),
    "tools in any order": lambda: played(shuffled(claude_turns(10))),
    "no caching": lambda: played(claude_turns(10, automatic=False)),
    "breaks of seven minutes": lambda: played(claude_turns(10), [400]),
    "a few long breaks": lambda: played(claude_turns(24), [10, 20, 400, 15, 12, 700]),
    "breaks of two hours": lambda: played(claude_turns(6), [7200]),
    "at the same time": lambda: in_parallel(2, 6),
    "at the same time, an hour for the system": lambda: in_parallel(2, 6, mark_system=HOUR),
    "many blocks in a turn": lambda: played(many_files(6)),
    "unrelated questions": lambda: played(
        [ask(f"Question {i}: " + "please. " * 40) for i in range(12)], [100]
    ),
    "one document": lambda: played(about(MANUAL, [f"What does rule {i} say?" for i in range(8)]), [30]),
    "two documents": lambda: played(
        [
            body
            for i in range(6)
            for body in about(MANUAL, [f"What of rule {i}?"]) + about(HANDBOOK, [f"What of step {i}?"])
        ],
        [30],
    ),
    "GPT-4.1, a clock": lambda: played(chat(10, "gpt-4.1", clock), api=Ledger("openai-chat")),
    "GPT-5.6, a clock": lambda: played(chat(10, "gpt-5.6-sol", clock), api=Ledger("openai-chat")),
    "GPT-5.6, breaks of 40 minutes": lambda: played(
        responses(8, "gpt-5.6-sol"), [2400], Ledger("openai-responses")
    ),
    "GPT-5.6, a clock in a developer message": lambda: played(
        as_developer_message(responses(8, "gpt-5.6-sol", clock)), api=Ledger("openai-responses")
    ),
    "GPT-6.2, instructions": lambda: played(responses(8, "gpt-6.2-sol"), api=Ledger("openai-responses")),
}

# What the first step has to be, and how much of the bill the plan has to save.
EXPECTED: dict[str, tuple[str, float]] = {
    "a clock": ("take the time out of `system[0]`", 0.75),
    "a clock, tools in a loop": ("take the time out of `system`", 0.75),
    "a clock, 512 tokens minimum": ("take the time out of `system[0]`", 0.75),
    "tools in any order": ("send the tools in one order", 0.65),
    "no caching": ("turn on automatic caching", 0.70),
    "breaks of seven minutes": ("keep the cache entries for an hour", 0.70),
    "a few long breaks": ("keep the cache entries for an hour", 0.60),
    "breaks of two hours": ("do not cache", 0.15),
    "at the same time": ("cache up to the end of the system prompt and no further", 0.40),
    "at the same time, an hour for the system": (
        "cache up to the end of the system prompt and no further",
        0.30,
    ),
    "many blocks in a turn": ("turn on automatic caching, and mark where the last turn ended", 0.65),
    "unrelated questions": ("cache up to the end of the system prompt and no further", 0.75),
    "one document": (
        "split `messages[0].content` where the repetition ends, and mark the end of `messages[0].content[0]`",
        0.75,
    ),
    "two documents": (
        "split `messages[0].content` where the repetition ends, and mark the end of "
        "`messages[0].content[0]` and of the system prompt",
        0.75,
    ),
    "GPT-4.1, a clock": ("take the time out of `messages[0].content`", 0.55),
    "GPT-5.6, a clock": ("take the time out of `messages[0].content`", 0.75),
    "GPT-5.6, breaks of 40 minutes": ("keep the cache entries for 12 hours", 0.60),
    "GPT-5.6, a clock in a developer message": ("take the time out of `input[0].content[0]`", 0.70),
    "GPT-6.2, instructions": ("send `instructions` as a developer message", 0.70),
}
TOLERANCE = 0.05  # how far the forecast may be from the bill: it guesses the tokens of text it moved


# -- the experiment -------------------------------------------------------------------------


def outcome(api: Ledger, wanted: Sequence[int] | None = None, rules: str | None = None) -> Outcome:
    records = {rec.id: rec for rec in api.records}
    analyzer = Analyzer(rules=rules or api.rules, keep=list(records))
    analyzer.replay(api.records)
    chosen = set(records) if wanted is None else set(wanted)
    return plan(analyzer, records, chosen, lambda rid, name: getattr(records[rid], name))


def planned(api: Ledger) -> Proposal:
    [proposal] = outcome(api).proposals
    return proposal


def billed(api: Ledger, bodies: Mapping[int, Body]) -> float:
    """Send these requests to a new fake API, at the times of the recorded ones. What do they cost?"""
    fake, prices, total = Fake(Clock()), Prices(), 0.0
    written: dict[int, list[str]] = {}
    for t, rid, kind, rec in events(api.records):
        body = json.loads(json.dumps(bodies[rid]))
        if kind == 0:
            if rec.api == "anthropic":
                usage, written[rid] = fake.claude_usage(body, t)
            elif gpt_version(rec.model) >= (5, 6):
                usage, written[rid] = fake.gpt56_usage(body, t)
            else:
                usage, written[rid] = fake.openai_usage(body, t), []
            raw = json.dumps({"model": rec.model, "usage": usage}).encode()
            told = parse_response(rec.api, raw, ttl="5m" if rec.api == "anthropic" else "30m").first
            price = prices.price(rec.model, told.prompt if told else 0)
            assert told is not None and price is not None
            total += cost(price, replace(told, output=0))
        elif kind == 1:
            fake._ready(written[rid], t)
    return total


@pytest.mark.parametrize("name", SESSIONS)
def test_the_api_bills_what_was_promised(name: str) -> None:
    api = SESSIONS[name]()
    p = planned(api)
    title, saved = EXPECTED[name]
    assert [step.title for step in p.steps] == [title]
    before, after = (
        billed(api, {rec.id: json.loads(rec.request) for rec in api.records}),
        billed(api, p.bodies),
    )
    assert p.billed == pytest.approx(before) and p.forecast == pytest.approx(before, rel=0.002)
    assert after < (1 - saved) * before
    assert p.cost == pytest.approx(after, rel=TOLERANCE)


@pytest.mark.parametrize("name", ["a clock", "a few long breaks", "at the same time", "two documents"])
def test_nothing_that_was_tried_is_cheaper(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """All versions go to the fake API, not only the one that was chosen."""
    trials: list[Trials] = []

    class Kept(Trials):
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            trials.append(self)

    monkeypatch.setattr(cachetap.plan, "Trials", Kept)
    api = SESSIONS[name]()
    chosen = billed(api, planned(api).bodies)
    versions = [key for key, price in trials[0].costs.items() if price < float("inf")]
    assert len(versions) >= 15
    for repairs, how in versions:
        assert chosen <= billed(api, trials[0].version(repairs, how)) * 1.005, how


@pytest.mark.parametrize("name", SESSIONS)
def test_edited_requests_only_grow(name: str) -> None:
    """Each request repeats the one that it goes on from, word for word: a cache needs that, and so do the
    Claude models that check what came before the thinking they are sent back."""
    api = SESSIONS[name]()
    p = planned(api)
    history = "input" if api.api == "openai-responses" else "messages"
    for f in api.findings:
        if f.ancestor is None:
            continue
        old, new = (unmarked(p.bodies[rid]) for rid in (f.ancestor, f.rid))
        assert (new.get("tools"), new.get("system")) == (old.get("tools"), old.get("system"))
        if len(old[history]) > 1:  # else they are first questions, which share no history
            assert new[history][: len(old[history])] == old[history]


def unmarked(value: Any) -> Any:
    if isinstance(value, list):
        return [unmarked(v) for v in value]
    if not isinstance(value, dict):
        return value
    return {k: unmarked(v) for k, v in value.items() if k not in ("cache_control", "prompt_cache_breakpoint")}


@pytest.mark.parametrize("name", SESSIONS)
def test_new_breakpoints_are_read_like_the_whole_request(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """``remark`` is a shortcut: it has to say what parsing the edited request says."""
    real = cachetap.plan.remark
    seen = 0

    def checked(api: str, pool: Any, prompt: Any, body: Any) -> Any:
        nonlocal seen
        out = real(api, pool, prompt, body)
        whole = parse_prompt(api, json.loads(json.dumps(body)), prompt.model)
        assert whole is not None and whole.chain == out.chain
        assert whole.breakpoints == out.breakpoints and whole.boundaries == out.boundaries
        seen += 1
        return out

    monkeypatch.setattr(cachetap.plan, "remark", checked)
    planned(SESSIONS[name]())
    assert seen or name == "GPT-4.1, a clock"  # which has no breakpoints


# -- when there is nothing to change ---------------------------------------------------------


@pytest.mark.parametrize(
    "api",
    [
        lambda: played(tool_loop(5, 3), [5]),
        lambda: played(chat(10, "gpt-4.1"), api=Ledger("openai-chat")),
        lambda: played(chat(10, "gpt-5.6-sol"), api=Ledger("openai-chat")),
    ],
)
def test_a_session_that_is_fine_as_it_is(api: Callable[[], Ledger]) -> None:
    p = planned(api())
    assert p.steps == [] and p.left == []
    assert p.cost == p.forecast == pytest.approx(p.billed)
    assert "Nothing to change" in text_of(p)


def test_prompts_that_are_too_short_to_be_cached() -> None:
    p = planned(played(claude_turns(6, system="Short.", tools=[])))
    assert p.steps == [] and p.minimum == 1024
    assert "1,024 tokens" in text_of(p)


def text_of(p: Proposal) -> str:
    return " ".join(proposals(Outcome([p], {}), Style(False), "x.db").split())


# -- the bill it starts from -------------------------------------------------------------------


def test_entries_that_the_provider_lost() -> None:
    """The rules know nothing of it. The backtest shows that, and the plan does not promise it back."""
    with Ledger() as api:
        for i, body in enumerate(claude_turns(10)):
            if i % 3 == 2:
                api.fake.evict_all()
            api.send(body)
    p = planned(api)
    assert p.steps == [] and p.error < -0.5
    assert "That is 60% less: the savings hold only as far as the provider keeps to its" in text_of(p)


def test_a_cache_that_was_warm_when_the_recording_began() -> None:
    """The first recorded request reads what nothing in the recording has written."""
    bodies = claude_turns(8, stamp=lambda turn: clock(turn if turn > 4 else 0))
    api = Ledger()
    for body in bodies[:3]:
        api.fake._ready(api.fake.claude_usage(body, api.now)[1], api.now)
    played(bodies[3:], api=api)
    assert api.findings[0].read > 2000
    p = planned(api)
    assert p.warm == 1 and p.forecast == pytest.approx(p.billed, rel=0.01)


def test_only_the_wanted_requests_are_counted() -> None:
    """The others still fill the cache for them."""
    api = SESSIONS["a clock"]()
    everything, [last] = planned(api), outcome(api, wanted=[9, 10]).proposals
    assert (everything.requests, last.requests) == (10, 2)
    assert last.billed == pytest.approx(sum(f.cost or 0 for f in api.findings[-2:]) - last.output)
    assert last.steps[0].title == everything.steps[0].title and last.saved < everything.saved / 2


def test_requests_that_cannot_be_replayed_are_left_out_and_counted() -> None:
    api = SESSIONS["a clock"]()
    again = claude_turns(1)[0]
    with api:
        rec, _ = api.start({**again, "model": "claude-opus-5"})
        rec.status, rec.finished = 529, api.now
        rec.response = b'{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}'
        api.findings.append(api.analyzer.finish(rec))
        rec, _ = api.start({**again, "model": "claude-opus-5"})
        rec.finished, rec.response = api.now, b"{}"
        api.findings.append(api.analyzer.finish(rec))
    out = outcome(api)
    assert out.left_out == {"failed": 1, "came back without usage": 1}
    assert [p.requests for p in out.proposals] == [10]


def test_a_model_without_a_price_is_counted_in_tokens() -> None:
    api = played(
        chat(8, "qwen3", clock),
        api=Ledger("openai-chat", upstream="http://127.0.0.1:8000/v1", rules="openai"),
    )
    p = planned(api)
    assert not p.priced and p.steps[0].title == "take the time out of `messages[0].content`"
    assert p.saved > 0.5 * p.forecast > 1000
    assert "$" not in text_of(p) and " tok" in text_of(p)


# -- what it says about lifetimes ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "short", "between"), [("a clock", True, 0), ("breaks of seven minutes", False, 9)]
)
def test_an_hour_or_five_minutes(name: str, short: bool, between: int) -> None:
    p = planned(SESSIONS[name]())
    assert p.lifetimes is not None
    assert (p.lifetimes.cost_short < p.lifetimes.cost_long) == short
    assert p.lifetimes.between == between
    assert min(p.lifetimes.cost_short, p.lifetimes.cost_long) == pytest.approx(p.cost, rel=0.01)


def test_chat_completions_has_one_lifetime() -> None:
    assert planned(SESSIONS["GPT-5.6, a clock"]()).lifetimes is None


# -- what can be edited, and what not -------------------------------------------------------------


def test_the_recording_stays_as_it_is() -> None:
    api = SESSIONS["two documents"]()
    before = [rec.request for rec in api.records]
    planned(api)
    assert [rec.request for rec in api.records] == before


def test_claude_code_has_settings_and_no_requests_to_edit() -> None:
    line = "x-anthropic-billing-header: cc_version=2.1.300.{}; cc_entrypoint=cli;"
    bodies = []
    for i, body in enumerate(claude_turns(8)):
        intro = [
            {"type": "text", "text": line.format(i)},
            {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."},
        ]
        bodies.append({**body, "system": [*intro, *body["system"]]})
    p = planned(played(bodies, [400], Ledger(upstream="https://gateway.example", first_party=False)))
    assert [todo for step in p.steps for todo in step.todo] == [
        "Claude Code: set `CLAUDE_CODE_ATTRIBUTION_HEADER=0`",
        'Claude Code: set `"promptCacheTtl": "1h"` and `"subagentPromptCacheTtl": "1h"` in its settings',
    ]
    assert p.saved > 0.7 * p.forecast


@pytest.mark.parametrize(
    "change, gap, words",
    [
        ({"output_config": {"effort": "max"}}, 5, "Choose the effort when a session starts"),
        ({"model": "claude-sonnet-5"}, 5, "Choose the model when a session starts"),
        ({"tools": claude_turns(1)[0]["tools"][:-1]}, 5, "an MCP server or a plugin came or went"),
        ({}, 400, "Set `promptCacheTtl` to `1h`"),
    ],
)
def test_advice_for_claude_code_is_about_settings(change: Any, gap: float, words: str) -> None:
    intro = {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK."}
    first, second = ({**b, "system": [intro, *b["system"]]} for b in claude_turns(2, model="claude-opus-5"))
    api = played([first, {**second, **change}], [gap])
    f = api.findings[-1]
    assert f.cause and words in (f.fix or "") and "cache_control" not in (f.fix or "")


def test_other_options_beside_the_lifetime_are_kept() -> None:
    """``prewarm`` makes a request one that only fills the cache: another plan for it must not undo that."""
    bodies = responses(6, "gpt-5.6-sol")
    bodies[0]["prompt_cache_options"] = {"prewarm": True}
    p = planned(played(bodies, [2400], Ledger("openai-responses")))
    assert p.steps[0].title == "keep the cache entries for 12 hours"
    assert p.bodies[1]["prompt_cache_options"] == {"prewarm": True, "ttl": "12h"}
    assert p.bodies[2]["prompt_cache_options"] == {"ttl": "12h"}


def test_what_the_plan_does_not_repair_is_named() -> None:
    """Which version of the history is the right one is not for a program to say."""
    bodies = claude_turns(8)
    for body, answer in zip(
        bodies[4:], ("It parses.", "The settings", "Reads a file", "See above"), strict=True
    ):
        body["messages"][1]["content"] = answer
    p = planned(played(bodies))
    assert "an earlier message changed" in p.left[0].label and p.left[0].ids == [5, 6, 7, 8]
    assert "What editing does not repair" in text_of(p)
    dropped = planned(played(tool_loop(5, 3, model="claude-haiku-4-5")))
    assert "earlier thinking left out by the API" in dropped.left[0].label
