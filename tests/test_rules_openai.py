"""OpenAI's caching rules, before and from GPT-5.6 on, and those of other OpenAI-compatible servers."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from harness import Ledger

RULES = "Shared instructions. " + " ".join(f"Rule {i}: cite the file you read." for i in range(250))
QUESTIONS = ("One?", "Two is a different question.", "And three?")
HERE = {"mode": "explicit"}
KEPT_ALL_DAY = {"mode": "explicit", "ttl": "12h"}


def text(role: str, content: str, mark: Any = None) -> dict[str, Any]:
    part: dict[str, Any] = {"type": "input_text", "text": content}
    if mark is not None:
        part["prompt_cache_breakpoint"] = mark
    return {"role": role, "content": [part]}


def request(*items: dict[str, Any], model: str = "gpt-6.1-sol", **options: Any) -> dict[str, Any]:
    return {"model": model, "input": copy.deepcopy(list(items)), **options}


def tool_loop(n: int, mark: Any = None, **options: Any) -> list[dict[str, Any]]:
    bodies, items = [], [text("developer", RULES), text("user", "Fix the bug.")]
    for i in range(n):
        bodies.append(request(*items, **options))
        output: Any = f"result {i} " * 80
        if mark is not None:
            output = [{"type": "input_text", "text": output, "prompt_cache_breakpoint": mark}]
        items.append({"type": "function_call", "call_id": f"c{i}", "name": "search", "arguments": "{}"})
        items.append({"type": "function_call_output", "call_id": f"c{i}", "output": output})
    return bodies


def chat(n: int, model: str, **options: Any) -> list[dict[str, Any]]:
    bodies, messages = [], [{"role": "system", "content": RULES}]
    for i in range(n):
        messages.append({"role": "user", "content": f"Question {i}: " + "why? " * 60})
        bodies.append({"model": model, "messages": copy.deepcopy(messages), **options})
        messages.append({"role": "assistant", "content": "Because. " * 60})
    return bodies


def verdicts(api: Ledger) -> list[tuple[str, str | None]]:
    return [(f.status, f.cause) for f in api.findings]


HITS = [("cold", None), ("hit", None), ("hit", None)]


# -- GPT-5.6 and later -----------------------------------------------------------------------


def test_a_conversation_and_a_tool_loop_hit_without_breakpoints() -> None:
    with Ledger("openai-chat") as api:
        for body in chat(3, "gpt-5.6-sol"):
            api.send(body)
        assert verdicts(api) == HITS
    with Ledger("openai-responses") as api:
        for body in tool_loop(3):
            api.send(body)
        assert verdicts(api) == HITS
        assert api.findings[0].usage and api.findings[0].usage.written.keys() == {"30m"}


def test_breakpoints_inside_tool_results() -> None:
    bodies = tool_loop(3, mark=HERE, prompt_cache_options={"mode": "explicit"})
    with Ledger("openai-responses") as api:
        for body in bodies:
            api.send(body)
        # Nothing carries a breakpoint before the first tool result.
        assert verdicts(api) == [("uncached", None), ("cold", None), ("hit", None)]


def test_questions_that_share_their_instructions() -> None:
    with Ledger("openai-responses") as api:
        for question in QUESTIONS:
            api.send(request(text("developer", RULES), text("user", question)))
        assert verdicts(api) == [("cold", None), *[("miss", "after_breakpoint")] * 2]
        f = api.findings[1]
        assert "up to `input[0].content[0]`" in f.message
        assert (f.fix or "").startswith("Put a cache breakpoint on `input[0].content[0]`")
    with Ledger("openai-responses") as api:  # as the fix says
        for question in QUESTIONS:
            api.send(request(text("developer", RULES, HERE), text("user", question)))
        assert verdicts(api) == HITS


def test_instructions_cannot_carry_a_breakpoint() -> None:
    with Ledger("openai-responses") as api:
        for question in QUESTIONS[:2]:
            api.send(request(text("user", question), instructions=RULES))
        assert "as a developer message" in (api.findings[1].fix or "")


def test_explicit_mode_without_a_breakpoint() -> None:
    with Ledger("openai-responses") as api:
        for body in tool_loop(2, prompt_cache_options={"mode": "explicit"}):
            api.send(body)
        assert verdicts(api) == [("uncached", None), ("miss", "no_breakpoint")]


def test_leaving_out_where_the_last_request_ended() -> None:
    """From GPT-5.6 on a read ends at a breakpoint, or in implicit mode at the end of a message."""
    first, answer = text("user", QUESTIONS[0]), {"role": "assistant", "content": "Yes."}
    more = request(
        text("developer", RULES),
        first,
        answer,
        text("user", "More?", HERE),
        prompt_cache_options={"mode": "explicit"},
    )
    longer = text("user", QUESTIONS[0])
    longer["content"].append({"type": "input_text", "text": "In short."})
    for body in (more, request(text("developer", RULES), longer)):
        with Ledger("openai-responses") as api:
            api.send(request(text("developer", RULES), first))
            f = api.send(body)
            assert (f.status, f.cause) == ("miss", "unmarked")
            assert "`input[1].content[0]`" in f.message


@pytest.mark.parametrize(
    ("ttl", "gap", "status"),
    [("30m", 1500, "hit"), ("30m", 2400, "miss"), ("12h", 11 * 3600, "hit"), ("12h", 13 * 3600, "miss")],
)
def test_lifetimes(ttl: str, gap: float, status: str) -> None:
    options = {"mode": "explicit", "ttl": ttl}
    with Ledger("openai-responses") as api:
        api.send(request(text("developer", RULES, HERE), text("user", "One?"), prompt_cache_options=options))
        body = request(text("developer", RULES, HERE), text("user", "Two?"), prompt_cache_options=options)
        f = api.send(body, after=gap)
        assert (f.status, f.cause) == (status, "expired" if status == "miss" else None)
        assert api.findings[0].usage and api.findings[0].usage.written.keys() == {ttl}


def test_asking_for_twelve_hours_later_on() -> None:
    question = text("user", "One?")
    with Ledger("openai-responses") as api:
        api.send(request(text("developer", RULES, HERE), question))
        f = api.send(request(text("developer", RULES, KEPT_ALL_DAY), question))
        assert (f.status, f.cause) == ("miss", "longer_ttl")
        assert f.usage and f.usage.write_12h > 2000
        f = api.send(request(text("developer", RULES, KEPT_ALL_DAY), question))
        assert (f.status, f.notes) == ("hit", [])


@pytest.mark.parametrize(
    ("option", "values", "cause"),
    [
        ("prompt_cache_key", ("user-1", "user-2"), "cache_key"),
        ("reasoning", ({"effort": "low"}, {"effort": "high"}), "settings"),
        ("text", ({"verbosity": "low"}, {"verbosity": "high"}), "settings"),
        ("model", ("gpt-6.1-sol", "gpt-6-sol"), "model"),
    ],
)
def test_options_that_have_a_cache_of_their_own(option: str, values: tuple[Any, Any], cause: str) -> None:
    bodies = tool_loop(3)
    with Ledger("openai-responses") as api:
        for body, value in zip(bodies, (values[0], values[0], values[1]), strict=True):
            body[option] = value
            api.send(body)
        assert verdicts(api) == [("cold", None), ("hit", None), ("miss", cause)]


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.2-sol"])
def test_instructions_with_a_clock(model: str) -> None:
    """GPT-6.2 reads the instructions after the input, and never caches them."""
    with Ledger("openai-responses") as api:
        for i, body in enumerate(tool_loop(3, model=model)):
            api.send({**body, "instructions": f"It is 10:0{i}. Answer briefly."})
        if model == "gpt-6.2-sol":
            assert verdicts(api) == HITS
        else:
            assert verdicts(api) == [("cold", None), *[("miss", "timestamp")] * 2]
            assert api.findings[1].change and api.findings[1].change.path == "instructions"


# -- before GPT-5.6 --------------------------------------------------------------------------


def test_any_shared_prefix_is_read_before_gpt_5_6() -> None:
    with Ledger("openai-chat") as api:
        for question in QUESTIONS:
            messages = [{"role": "system", "content": RULES}, {"role": "user", "content": question}]
            api.send({"model": "gpt-4.1-mini", "messages": messages})
        assert verdicts(api) == HITS


def test_a_read_that_ends_a_little_early_is_not_a_miss() -> None:
    """GPT-5.5 caches a prefix up to a point every 2,048 tokens or so."""
    with Ledger("openai-chat") as api:
        first, second = chat(2, "gpt-5.5")
        api.send(first)
        rec, (usage, written) = api.start(second)
        expected = usage["prompt_tokens_details"]["cached_tokens"]
        usage["prompt_tokens_details"]["cached_tokens"] = 1024
        f = api.finish((rec, (usage, written)))
        assert expected > 2000 and (f.status, f.cause) == ("hit", None)


@pytest.mark.parametrize(
    ("model", "retention", "kept"),
    [
        ("gpt-4.1-mini", None, "5-10 minutes"),
        ("gpt-5.1", None, "about 30 minutes"),
        ("gpt-5.1", "in_memory", "5-10 minutes"),
    ],
)
def test_how_long_older_models_keep_a_prefix(model: str, retention: str | None, kept: str) -> None:
    first, second = chat(2, model, **({"prompt_cache_retention": retention} if retention else {}))
    with Ledger("openai-chat") as api:
        api.send(first)
        api.fake.evict_all()
        f = api.send(second, after=2400)
        assert (f.status, f.cause) == ("miss", "expired")
        assert kept in f.message


def test_a_prompt_below_the_openai_minimum() -> None:
    with Ledger("openai-chat") as api:
        body = {"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": "Hi"}]}
        api.send(body)
        f = api.send(body)
        assert (f.status, f.cause) == ("uncached", "below_minimum")


# -- vLLM, SGLang, llama.cpp and others ------------------------------------------------------


def local(cached: Any, bodies: list[dict[str, Any]] | None = None) -> Ledger:
    """Requests to a server on this machine, which reports ``cached(number)`` tokens as read."""
    api = Ledger("openai-chat", upstream="http://localhost:8000/v1")
    for n, body in enumerate(bodies or chat(3, "Qwen/Qwen3-8B")):
        rec, (usage, written) = api.start(body)
        usage["prompt_tokens_details"] = cached(n)
        api.finish((rec, (usage, written)))
    return api


def test_a_server_that_caches_in_blocks() -> None:
    with local(lambda n: {"cached_tokens": [0, 2000, 2300][n]}) as api:
        assert verdicts(api) == HITS


def test_a_server_that_lost_the_prefix() -> None:
    with local(lambda n: {"cached_tokens": 0}) as api:
        assert verdicts(api) == [("cold", None), *[("miss", "provider")] * 2]
        assert "another replica" in (api.findings[1].fix or "")


@pytest.mark.parametrize("details", [None, {}, {"cached_tokens": None}])
def test_a_server_that_does_not_report_its_cache(details: Any) -> None:
    """vLLM, unless it is started with --enable-prompt-tokens-details. That is no miss."""
    with local(lambda n: details) as api:
        assert verdicts(api) == [("cold", None), *[("skipped", None)] * 2]
        f = api.findings[1]
        assert f.silent and f.lost is None
        assert "the server does not say" in f.message
        assert "--enable-prompt-tokens-details" in (f.fix or "")


def test_a_change_is_found_without_the_servers_word() -> None:
    bodies = chat(2, "Qwen/Qwen3-8B")
    for i, body in enumerate(bodies):
        body["messages"][0]["content"] = f"It is 10:0{i}. {RULES}"
    with local(lambda n: None, bodies) as api:
        f = api.findings[1]
        assert (f.status, f.cause) == ("miss", "timestamp")
        assert f.lost_tokens > 2000


def test_a_changed_system_message_is_not_an_edited_history() -> None:
    bodies = chat(2, "Qwen/Qwen3-8B")
    bodies[1]["messages"][0]["content"] = RULES.replace("Rule 9:", "Rule nine:")
    with local(lambda n: {"cached_tokens": 60 * n}, bodies) as api:
        assert (api.findings[1].status, api.findings[1].cause) == ("miss", "system")


# -- reasoning that is sent back -------------------------------------------------------------


def agent(api: Ledger, turns: int, model: str, **options: Any) -> list[dict[str, Any]]:
    """A question, a search and an answer in each turn. Returns the history."""
    items = [text("developer", RULES)]
    for turn in range(turns):
        items.append(text("user", f"Question {turn}?"))
        items += [think(api, items, model, **options), *searched(turn)]
        items += [think(api, items, model, **options), text("assistant", f"Answer {turn}.")]
    return items


def searched(turn: int, found: str = "") -> list[dict[str, Any]]:
    call = {"type": "function_call", "call_id": f"c{turn}", "name": "search", "arguments": "{}"}
    found = found or f"line {turn} " * 1500
    return [call, {"type": "function_call_output", "call_id": f"c{turn}", "output": found}]


def think(api: Ledger, items: list[dict[str, Any]], model: str, **options: Any) -> dict[str, Any]:
    """Send the history so far, and return the reasoning in the answer."""
    body = request(*items, model=model, **options)
    api.send(body, input_transformations=api.fake.withheld(body))
    return api.fake.thought(body)


def test_models_before_gpt_5_6_read_the_reasoning_of_one_turn() -> None:
    with Ledger("openai-responses") as api:
        agent(api, 3, "gpt-5.5")
    first, second, third = api.findings[::2]
    assert first.status == "cold" and [f.status for f in api.findings[1::2]] == ["hit"] * 3
    for f, path in ((second, "input[2]"), (third, "input[8]")):
        assert (f.cause, f.change and f.change.path) == ("thinking_dropped", path)
        assert "a new turn has begun" in f.message and f.lost_tokens > 2500


@pytest.mark.parametrize("model", ["gpt-5.6-sol", "gpt-6.2-sol"])
def test_later_models_read_all_of_it(model: str) -> None:
    with Ledger("openai-responses") as api:
        agent(api, 3, model)
    assert [f.status for f in api.findings] == ["cold"] + ["hit"] * 5
    assert not any(f.notes for f in api.findings)


def test_reasoning_after_a_change() -> None:
    """GPT-6.2 and later do not read it any more, and say so."""
    with Ledger("openai-responses") as api:
        items = agent(api, 2, "gpt-6.2-sol")
        items[4]["output"] = "(shortened)"
        think(api, [*items, text("user", "And now?")], "gpt-6.2-sol")
        f = api.findings[-1]
        assert f.cause == "history_edited" and f.change is not None and f.change.path == "input[4]"
        assert f.notes[0] == (
            "the API left 3 reasoning items (from `input[5]` on) out of the prompt: something earlier has "
            "changed"
        )
        # It stays so, which is no news, and costs nothing more.
        think(
            api,
            [*items, text("user", "And now?"), text("assistant", "Well."), text("user", "Yes?")],
            "gpt-6.2-sol",
        )
        f = api.findings[-1]
    assert (f.status, f.notes) == ("hit", [])


def test_a_change_that_only_the_reasoning_shows() -> None:
    """The prompt is the same, and still the API reads less of it from the cache."""
    with Ledger("openai-responses") as api:
        items = agent(api, 2, "gpt-6.2-sol", safety_identifier="user-1")
        think(api, [*items, text("user", "And now?")], "gpt-6.2-sol", safety_identifier="user-2")
    f = api.findings[-1]
    assert (f.status, f.cause) == ("partial", "withheld")
    assert f.message == (
        "the API left 4 reasoning items (from `input[2]` on) out of the prompt: "
        "written with another `safety_identifier`"
    )
    assert f.fix is not None and "same `safety_identifier`" in f.fix
    assert f.lost_tokens > 5000 and f.lost is not None and f.lost > 0
