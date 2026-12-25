"""Claude's caching rules: the fake API bills by them, and cachetap has to name what cost the cache."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from harness import SYSTEM, Ledger, ask, claude_turns, tool_loop

MARK = {"type": "ephemeral"}
HOUR = {"type": "ephemeral", "ttl": "1h"}
DOCUMENT = " ".join(f"Line {i}: revenue grew in region {i % 7}." for i in range(300))
QUESTIONS = ("What grew fastest?", "Which region lagged?", "Summarize the trend.")


def verdicts(api: Ledger) -> list[tuple[str, str | None]]:
    return [(f.status, f.cause) for f in api.findings]


def about_the_document(question: str, **options: Any) -> dict[str, Any]:
    return ask([{"type": "text", "text": DOCUMENT}, {"type": "text", "text": question}], **options)


# -- requests that share a part, but are not one conversation ------------------------------


def test_a_new_conversation_with_the_same_system_prompt() -> None:
    with Ledger() as api:
        for body in claude_turns(3):
            api.send(body)
        f = api.send(ask("Something else entirely: write a haiku."))
        assert (f.status, f.cause) == ("miss", "after_breakpoint")
        assert "up to `system[0]`" in f.message
        assert (f.fix or "").startswith("Put a cache breakpoint on `system[0]`")
        assert "earlier message" not in " ".join([f.fix or "", *f.notes])  # nothing was edited


def test_a_breakpoint_on_the_system_prompt_serves_new_conversations() -> None:
    with Ledger() as api:
        for body in claude_turns(2):
            body["system"][0]["cache_control"] = MARK
            api.send(body)
        f = api.send(ask("Something else entirely: write a haiku.", mark_system=MARK))
        assert (f.status, f.cause) == ("hit", None)
        assert f.usage and 0 < f.usage.cache_read < f.usage.prompt


def test_the_same_document_in_one_block_with_the_question() -> None:
    with Ledger() as api:
        api.send(ask(f"{DOCUMENT}\n\nQuestion: {QUESTIONS[0]}"))
        f = api.send(ask(f"{DOCUMENT}\n\nQuestion: {QUESTIONS[1]}"))
        assert (f.status, f.cause) == ("miss", "inside_block")
        assert f.lost_tokens > 4000
        assert (f.fix or "").startswith("Split `messages[0].content`")


def test_the_same_document_every_ten_minutes() -> None:
    """Two things stand in the way of a read: the lifetime, and a breakpoint where the document ends."""
    with Ledger() as api:
        api.send(about_the_document(QUESTIONS[0]))
        f = api.send(about_the_document(QUESTIONS[1]), after=600)
        assert (f.status, f.cause) == ("miss", "expired")
        assert '"ttl": "1h"' in (f.fix or "")
        assert any("breakpoint on `messages[0].content[0]` as well" in note for note in f.notes)
        # Nothing can be kept for longer than an hour.
        f = api.send(about_the_document(QUESTIONS[2]), after=3700)
        assert (f.status, f.cause, f.lost) == ("cold", None, None)
        assert "nothing cached since #2, 1h 01m before" in f.message


def test_parallel_questions_about_one_document() -> None:
    with Ledger() as api:
        going = [api.start(about_the_document(q), after=0.1) for q in QUESTIONS]
        found = [api.finish(request) for request in going]
        assert [(f.status, f.cause) for f in found] == [("cold", None), *[("miss", "after_breakpoint")] * 2]
        assert any("still being processed" in note for note in found[1].notes)

        api.now += 3600  # with the breakpoint in place, only the timing is left
        bodies = [about_the_document(q) for q in QUESTIONS]
        for body in bodies:
            body["messages"][0]["content"][0]["cache_control"] = MARK
        going = [api.start(body, after=0.1) for body in bodies]
        found = [api.finish(request) for request in going]
        assert [(f.status, f.cause) for f in found[1:]] == [("miss", "pending")] * 2
        assert api.send(bodies[2]).status == "hit"


# -- what an agent does to its history -----------------------------------------------------


def test_dropping_the_oldest_messages() -> None:
    turns = claude_turns(7)
    for body in turns:
        for message in body["messages"]:
            message["content"] += " Details matter here." * 60
    for body in turns[4:]:
        body["messages"] = body["messages"][4:]
    with Ledger() as api:
        for body in turns:
            api.send(body)
        f = api.findings[4]
        assert (f.status, f.cause) == ("miss", "truncated")
        assert "the oldest 4 messages were dropped" in f.message
        assert [g.status for g in api.findings[5:]] == ["hit", "hit"]


def test_a_changed_part_that_nothing_after_it_depends_on() -> None:
    """The newest message starts with a clock: the document after it could have been read."""
    with Ledger() as api:
        api.send(ask(f"Now: 2026-12-01 10:00. {DOCUMENT}"))
        f = api.send(ask(f"Now: 2026-12-01 10:01. {DOCUMENT}"))
        assert (f.status, f.cause) == ("miss", "timestamp")
        assert f.lost_tokens > 4000


def test_an_edit_and_an_expired_entry_at_once() -> None:
    turns = claude_turns(2)
    for body in turns:
        body["messages"][0]["content"] += " Context." * 600
    turns[1]["messages"][0]["content"] += " <reminder>be brief</reminder>"
    with Ledger() as api:
        api.send(turns[0])
        f = api.send(turns[1], after=400)
        assert (f.status, f.cause) == ("miss", "expired")
        assert any(note.startswith("the prompt also changed") for note in f.notes)


@pytest.mark.parametrize(
    ("model", "cause"), [("claude-sonnet-4-5", "thinking_dropped"), ("claude-opus-5-5", None)]
)
def test_older_models_drop_the_thinking_of_earlier_turns(model: str, cause: str | None) -> None:
    with Ledger() as api:
        for body in tool_loop(2, model=model):
            api.send(body)
        assert api.findings[3].cause == cause  # the first request of the second turn
        assert api.findings[3].status == ("partial" if cause else "hit")
        assert {f.status for f in api.findings[4:]} == {"hit"}


def test_a_compaction() -> None:
    turns = tool_loop(3, model="claude-opus-5-5")
    summary = {"type": "compaction", "content": "Summary: " + "everything so far. " * 40}
    failed = {"type": "compaction", "content": None}
    for body in turns[4:]:
        body["messages"][7]["content"].insert(0, failed)
    turns[5]["messages"][9]["content"].insert(0, summary)
    with Ledger() as api:
        for body in turns[:5]:
            api.send(body)
        assert api.findings[4].status == "hit"  # without a summary, the history stays
        f = api.send(turns[5])
        assert f.cause == "compaction"
        assert "system prompt" in (f.fix or "")


def test_context_editing_clears_tool_results() -> None:
    turns = tool_loop(1, steps=5, thinking=False)
    cleared = {"applied_edits": [{"type": "clear_tool_uses_20250919", "cleared_input_tokens": 300}]}
    with Ledger() as api:
        for body in turns[:4]:
            api.send(body)
        rec, (usage, written) = api.start(turns[4])
        kept = api.findings[0].usage.prompt  # type: ignore[union-attr]  # all before the first result
        reprocessed = usage["cache_read_input_tokens"] - kept - 300
        usage["cache_creation_input_tokens"] += reprocessed
        usage["cache_read_input_tokens"] = kept
        usage.pop("cache_creation")
        f = api.finish((rec, (usage, written)), context_management=cleared)
        assert (f.status, f.cause) == ("partial", "context_editing")
        assert "cleared 300 tokens" in f.message
        assert "clear_at_least" in (f.fix or "")
        assert f.lost_tokens == pytest.approx(reprocessed, rel=0.25)


# -- breakpoints and lifetimes -------------------------------------------------------------


@pytest.mark.parametrize(("blocks", "status"), [(19, "hit"), (20, "miss")])
def test_the_lookback_counts_the_block_of_the_breakpoint(blocks: int, status: str) -> None:
    first = claude_turns(1)[0]
    second = copy.deepcopy(first)
    files = [{"type": "text", "text": f"File {i}"} for i in range(blocks - 1)]
    second["messages"] += [{"role": "assistant", "content": "Go on."}, {"role": "user", "content": files}]
    with Ledger() as api:
        api.send(first)
        f = api.send(second)
        assert f.status == status
        if status == "miss":
            assert f.cause == "lookback" and "is 20 blocks after" in f.message


def test_an_hour_for_the_system_prompt_and_five_minutes_for_the_history() -> None:
    turns = claude_turns(3)
    for body in turns:
        body["system"][0]["cache_control"] = HOUR
        body["messages"][0]["content"] += " Details." * 600
    with Ledger() as api:
        first = api.send(turns[0])
        assert first.usage and first.usage.written.keys() == {"5m", "1h"}
        assert api.send(turns[1]).status == "hit"
        f = api.send(turns[2], after=900)
        assert (f.status, f.cause) == ("partial", "expired")
        assert f.usage and f.usage.cache_read == first.usage.write_1h  # the system prompt was kept


def test_asking_for_a_longer_lifetime_than_the_entry_has() -> None:
    body = ask("Question one. " * 100)
    longer = copy.deepcopy(body)
    longer["cache_control"] = HOUR
    longer["messages"] += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    with Ledger() as api:
        api.send(body)
        f = api.send(longer)
        assert (f.status, f.cause) == ("miss", "longer_ttl")
        assert f.usage and f.usage.write_1h == f.usage.prompt


def test_reading_an_entry_renews_it() -> None:
    with Ledger() as api:
        turns = claude_turns(5)
        assert [api.send(body, after=240).status for body in turns] == ["cold", *["hit"] * 4]


# -- parameters ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "cause", "read"),
    [
        ({"tool_choice": {"type": "any"}}, "tool_choice", "system"),
        ({"output_config": {"effort": "low"}}, "thinking", "system"),
        ({"speed": "fast"}, "speed", "nothing"),
        ({"model": "claude-opus-5-5"}, "model", "nothing"),
    ],
)
def test_a_parameter_that_costs_the_cache(change: dict[str, Any], cause: str, read: str) -> None:
    turns = claude_turns(3)
    for body in turns:
        body["system"][0]["cache_control"] = MARK
        body["messages"][0]["content"] += " Context." * 600
    turns[2].update(change)
    with Ledger() as api:
        for body in turns:
            api.send(body)
        f = api.findings[2]
        assert (f.status, f.cause) == ("miss" if read == "nothing" else "partial", cause)
        assert f.usage and (f.usage.cache_read > 1500) == (read == "system")


@pytest.mark.parametrize(
    "change",
    [
        {"output_config": {"effort": "high"}},  # the default, spelled out
        {"thinking": {"type": "disabled"}},
        {"max_tokens": 9000, "temperature": 0.5, "metadata": {"user_id": "u1"}, "stream": False},
    ],
)
def test_parameters_that_do_not(change: dict[str, Any]) -> None:
    turns = claude_turns(2)
    turns[1].update(change)
    with Ledger() as api:
        api.send(turns[0])
        f = api.send(turns[1])
        assert (f.status, f.notes) == ("hit", [])


def test_a_setting_that_may_cost_the_cache_and_did_not() -> None:
    """Where the documentation leaves it open, the bill decides."""
    turns = claude_turns(2)
    turns[1]["output_config"] = {"format": {"type": "json_schema", "schema": {}}}
    with Ledger() as api:  # the fake API keeps the cache
        api.send(turns[0])
        f = api.send(turns[1])
        assert (f.status, f.cause) == ("hit", None)
        assert any("the cache was read anyway" in note for note in f.notes)


def test_the_first_image() -> None:
    turns = claude_turns(3)
    pixel = {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    for body in turns:
        body["system"][0]["cache_control"] = MARK
        body["messages"][0]["content"] += " Context." * 600
    turns[2]["messages"][-1]["content"] = [pixel, {"type": "text", "text": "And this?"}]
    with Ledger() as api:
        for body in turns:
            api.send(body)
        assert (api.findings[2].status, api.findings[2].cause) == ("partial", "images")


# -- what sits between the client and the API ----------------------------------------------


@pytest.mark.parametrize("first_party", [True, False])
def test_the_attribution_line_of_claude_code(first_party: bool) -> None:
    """Anthropic's API takes it out of the prompt. Gateways and clouds pass it on, and it changes."""
    upstream = None if first_party else "http://gateway.internal"
    with Ledger(upstream=upstream, first_party=first_party) as api:
        for i, body in enumerate(claude_turns(3)):
            line = f"x-anthropic-billing-header: cc_version=2.1.9.a{i}b; cch={i}f3a1;"
            body["system"].insert(0, {"type": "text", "text": line})
            api.send(body)
        if first_party:
            assert verdicts(api) == [("cold", None), ("hit", None), ("hit", None)]
        else:
            assert verdicts(api) == [("cold", None), ("miss", "attribution"), ("miss", "attribution")]
            assert "CLAUDE_CODE_ATTRIBUTION_HEADER=0" in (api.findings[1].fix or "")


def test_a_gateway_that_adds_the_breakpoint() -> None:
    with Ledger(upstream="http://gateway.internal") as api:
        turns = claude_turns(3, automatic=False)
        for body in turns:
            rec, _ = api.start(body)
            bill = api.fake.claude_usage({**body, "cache_control": MARK}, api.now)
            api.finish((rec, bill))
        assert verdicts(api) == [("cold", None), ("hit", None), ("hit", None)]
        assert "something between cachetap and the API adds one" in api.findings[0].message


def test_an_alias_is_judged_by_the_model_behind_it() -> None:
    """A gateway's own name for Haiku 4.5, which caches 4,096 tokens or more."""
    with Ledger(upstream="http://gateway.internal") as api:
        for text in ("Hello", "Hello again"):
            rec, _ = api.start(ask(text, model="fast"))
            bill = api.fake.claude_usage(ask(text, model="claude-haiku-4-5"), api.now)
            f = api.finish((rec, bill), model="claude-haiku-4-5-20251001")
            assert (f.status, f.cause) == ("uncached", "below_minimum")
            assert "4,096+" in f.message and "assumed" not in f.message
            assert f.cost is not None


def test_tools_that_are_loaded_later_are_not_in_the_prefix() -> None:
    turns = claude_turns(3)
    for i, body in enumerate(turns):
        body["tools"].append({"name": f"extra_{i}", "input_schema": {}, "defer_loading": True})
    with Ledger() as api:
        for body in turns:
            api.send(body)
        assert verdicts(api) == [("cold", None), ("hit", None), ("hit", None)]


# -- several model calls in one request ----------------------------------------------------


def test_server_tools_run_the_model_again() -> None:
    """The totals add up all of its runs. What the cache held for the request is what the first one read."""
    turns = tool_loop(1, steps=3, thinking=False)
    with Ledger() as api:
        api.send(turns[0])
        rec, (usage, written) = api.start(turns[1])
        usage.pop("cache_creation")
        prompt = usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"]
        again = {
            "input_tokens": 3,
            "cache_read_input_tokens": prompt,
            "cache_creation_input_tokens": 1500,
            "output_tokens": 7,
        }
        total = {name: usage[name] + again[name] for name in usage}
        total["iterations"] = [{"type": "message", **usage}, {"type": "message", **again}]
        f = api.finish((rec, (total, written)))
        assert (f.status, f.read, f.notes) == ("hit", usage["cache_read_input_tokens"], [])
        assert f.usage and f.usage.cache_read == usage["cache_read_input_tokens"] + prompt
        assert api.send(turns[2]).status == "hit"


def test_a_fallback_model_has_a_cache_of_its_own() -> None:
    turns = tool_loop(1, steps=3, model="claude-opus-5-5", thinking=False)
    switch = {
        "type": "fallback",
        "from": {"model": "claude-opus-5-5"},
        "to": {"model": "claude-opus-4-8"},
        "trigger": {"type": "refusal", "category": "cyber"},
    }
    with Ledger() as api:
        api.send(turns[0])
        rec, (usage, written) = api.start(turns[1])
        usage.pop("cache_creation")
        refused = {**usage, "output_tokens": 0}
        prompt = sum(refused.values())
        answer = {
            "input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": prompt,
            "output_tokens": 50,
        }
        bill = {
            **answer,
            "iterations": [
                {"type": "message", "model": "claude-opus-5-5", **refused},
                {"type": "fallback_message", "model": "claude-opus-4-8", **answer},
            ],
        }
        f = api.finish((rec, (bill, written)), model="claude-opus-4-8", content=[switch])
        assert (f.status, f.read) == ("hit", refused["cache_read_input_tokens"])
        assert "claude-opus-5-5 refused, and claude-opus-4-8 answered" in f.notes[0]
        assert f.cost == pytest.approx((prompt * 5 * 1.25 + 50 * 25) / 1e6)  # the refusal is free
        assert api.send(turns[2]).status == "hit"


# -- the provider --------------------------------------------------------------------------


def test_a_read_of_an_entry_cachetap_did_not_see() -> None:
    turns = claude_turns(4)
    with Ledger() as before:
        for body in turns[:3]:
            before.send(body)
    with Ledger() as api:
        api.fake, api.now = before.fake, before.now
        f = api.send(turns[3])
        assert (f.status, f.cause) == ("hit", None)
        assert any("traffic cachetap did not see" in note for note in f.notes)


def test_a_miss_with_another_api_key() -> None:
    turns = claude_turns(2)
    with Ledger() as api:
        api.send(turns[0])
        api.fake.evict_all()
        f = api.finish(api.start(turns[1], key="k2"))
        assert (f.status, f.cause) == ("miss", "provider")
        assert any("a different API key" in note for note in f.notes)


def test_two_values_that_change_in_one_block() -> None:
    def system(turn: int) -> str:
        return f"Time: 2026-12-07 10:0{turn}:00\n{SYSTEM}\nSession req_a8f3k2m9{turn}"

    with Ledger() as api:
        for i, body in enumerate(claude_turns(2)):
            body["system"][0]["text"] = system(i)
            api.send(body)
        f = api.findings[1]
        assert (f.status, f.cause) == ("miss", "timestamp")
        assert "and more after it" in f.message


def test_the_closest_request_is_compared_not_the_longest() -> None:
    """A long conversation repeats its roles in every message; that does not make it the closest."""
    with Ledger("openai-chat") as api:
        long: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}]
        for i in range(12):
            long += [{"role": "user", "content": f"Question {i}"}, {"role": "assistant", "content": "Yes."}]
        api.send({"model": "gpt-4.1-mini", "messages": long})
        for minute in (1, 2):
            system = f"{SYSTEM[:3000]} It is 10:0{minute}. {SYSTEM[3000:]}"
            messages = [{"role": "system", "content": system}, {"role": "user", "content": "hi"}]
            f = api.send({"model": "gpt-4.1-mini", "messages": messages})
        assert (f.ancestor, f.cause) == (2, "timestamp")
