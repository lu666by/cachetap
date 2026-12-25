"""A recording also has requests that no API would take, and answers that something has damaged.

They may not keep cachetap from forwarding, nor from reporting on the rest.
"""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Iterator
from typing import Any

import pytest
from harness import Ledger, ask, claude_turns, tool_loop
from test_plan import chat, responses

from cachetap.analyze import Analyzer
from cachetap.page import render
from cachetap.plan import plan
from cachetap.report import Style, explain, live_line, proposals, report
from cachetap.store import Record
from cachetap.usage import StreamTap, parse_response

ODD: list[Any] = [
    *(None, 0, -1, 1.5, True, "", "x", 10**30, "\ud83d", [], {}, [None], [[]], {"0": 1}),
    *({"type": None}, {"type": "text"}, {"type": "text", "text": 5}, {"role": "user"}, {"role": None}),
    *({"type": "thinking", "signature": 3}, {"type": "thinking", "thinking": "a", "signature": "\ud83d"}),
    *({"type": "tool_result", "content": [1]}, {"type": "function_call_output", "output": {}}),
    *({"type": "compaction", "content": None}, {"type": "additional_tools", "tools": 4}),
    *({"type": "mcp", "headers": 3}, {"type": "image", "source": {"type": "base64", "data": "!!"}}),
    *({"type": "ephemeral", "ttl": 7}, {"mode": "explicit", "ttl": []}, {"defer_loading": True}),
    *({"edits": [{"type": "clear_thinking_20251015", "keep": {}}]}, {"model": []}, {"category": {}}),
]
FIELDS = [
    *("cache_control", "prompt_cache_options", "prompt_cache_key", "prompt_cache_breakpoint", "ttl"),
    *("context_management", "thinking", "reasoning", "output_config", "tool_choice", "speed", "text"),
    *(
        "model",
        "tools",
        "functions",
        "system",
        "instructions",
        "messages",
        "input",
        "role",
        "type",
        "content",
    ),
    *("previous_response_id", "clear_at", "usage", "iterations", "choices", "delta", "error", "stop_reason"),
    *("input_transformations", "service_tier"),
]


def places(value: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    parts = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for name, part in parts:
        yield (*path, name)
        yield from places(part, (*path, name))


def damaged(value: Any, dice: random.Random) -> Any:
    """``value`` with something in it replaced, left out or put in."""
    value, spots = copy.deepcopy(value), [*places(value)]
    if not spots:
        return value
    *path, name = dice.choice(spots)
    at = value
    for step in path:
        at = at[step]
    odd, how = copy.deepcopy(dice.choice(ODD)), dice.random()
    if how < 0.6:
        at[name] = odd
    elif how < 0.8:
        del at[name]
    elif isinstance(at, dict):
        at[dice.choice(FIELDS)] = odd
    else:
        at.insert(name, odd)
    return value


SOUND = {
    "anthropic": [claude_turns(5), tool_loop(3, 2), [ask(f"Question {i}?") for i in range(5)]],
    "openai-chat": [chat(5, "gpt-4.1"), chat(5, "gpt-5.6-sol")],
    "openai-responses": [responses(5, "gpt-5.6-sol"), responses(5, "gpt-6.2-sol")],
}


@pytest.mark.parametrize("seed", range(40))
def test_damaged_requests(seed: int) -> None:
    dice = random.Random(seed)
    api = dice.choice([*SOUND])
    records = {}
    for rid, body in enumerate(dice.choice(SOUND[api]), 1):
        body = damaged(body, dice) if dice.random() < 0.5 else body
        rec = records[rid] = Record(
            rid, 1.8e9 + 60 * rid, api=api, upstream="https://api.example", status=200
        )
        rec.model, rec.request = str(body.get("model")), json.dumps(body).encode()
        usage = {"input_tokens": 9, "cache_creation_input_tokens": 3000, "prompt_tokens": 3009}
        rec.response = json.dumps({"usage": usage}).encode()
        rec.first_byte = rec.finished = rec.started + 1

    def load(rid: int, name: str) -> bytes:
        body: bytes = getattr(records[rid], name)
        return body

    rules = {"anthropic": "anthropic", "openai-chat": "openai"}.get(api, "openai-5.6")
    analyzer, style = Analyzer(rules=rules, keep=list(records), load=load), Style(False)
    findings = analyzer.replay(records.values())
    assert len(findings) == len(records)
    for f in findings:
        assert live_line(records[f.rid], f, style)
        assert explain(records[f.rid], f, analyzer.prompts.get(f.rid), analyzer, style)
    outcome = plan(analyzer, records, set(records), load)
    json.dumps([p.as_dict() for p in outcome.proposals])
    assert report(findings, records, style) and proposals(outcome, style)
    assert render(findings, records, "x.db", outcome).encode("utf-8", "replace")


ANSWERS: dict[str, dict[str, Any]] = {
    "anthropic": {
        "model": "claude-opus-5-6",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "abc"},
            {"type": "fallback", "from": {"model": "claude-opus-5-6"}, "to": {"model": "claude-opus-5"}},
        ],
        "stop_reason": "refusal",
        "stop_details": {"category": "cyber"},
        "context_management": {"applied_edits": [{"cleared_input_tokens": 50}]},
        "input_transformations": [{"path": "messages[1]", "reason": "prefix_binding_mismatch"}],
        "usage": {
            "input_tokens": 3,
            "output_tokens": 4,
            "iterations": [{"type": "message", "input_tokens": 3}],
        },
    },
    "openai-chat": {
        "model": "gpt-5.6-sol",
        "choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "prompt_tokens_details": {"cached_tokens": 5}},
    },
    "openai-responses": {
        "type": "response.completed",
        "response": {
            "model": "gpt-6.2-sol",
            "status": "completed",
            "input_transformations": [{"id": "rs_1", "reason": "prefix_mismatch"}],
            "usage": {"input_tokens": 9, "input_tokens_details": {"cached_tokens": 5}},
        },
    },
}


@pytest.mark.parametrize("api", ANSWERS)
def test_damaged_answers(api: str) -> None:
    """In particular, the tap that sits in the stream to the client may not fail."""
    dice = random.Random(7)
    for _ in range(400):
        answer = damaged(damaged(ANSWERS[api], dice), dice)
        plain = json.dumps(answer.get("response", answer) if isinstance(answer, dict) else answer).encode()
        start = {"type": "message_start", "message": answer} if api == "anthropic" else answer
        stream = f"data: {json.dumps(start)}\n\ndata: {json.dumps(damaged(start, dice))}\n\n".encode()
        for raw, kind in ((plain, "application/json"), (stream, "text/event-stream")):
            parsed = parse_response(api, raw[: dice.choice([len(raw), len(raw) - 9])], kind)
            assert parsed.model is None or isinstance(parsed.model, str)
        tap = StreamTap(api, strip_usage=dice.random() < 0.5)
        sent = b"".join(tap.feed(stream[i : i + 50], 1.0) for i in range(0, len(stream), 50)) + tap.flush()
        assert sent == stream or tap.strip_usage


def test_the_requests_around_a_damaged_one() -> None:
    with Ledger() as api:
        for body in claude_turns(4):
            api.send(body)
            api.now += 1
            rec = Record(len(api.records) + 1, api.now, api="anthropic", upstream=api.upstream, status=400)
            rec.request = json.dumps({**body, "messages": {"0": body["messages"]}, "system": 5}).encode()
            api.records.append(rec)
            api.analyzer.begin(rec)
            rec.finished = api.now
            api.findings.append(api.analyzer.finish(rec))
    assert [f.status for f in api.findings] == ["cold", "error", *["hit", "error"] * 3]
