"""End to end: an agent talks to the fake API through cachetap, and cachetap explains the cache."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

from harness import KEY, SYSTEM, TOOLS, Harness, claude_turns, run

from cachetap.analyze import Analyzer
from cachetap.store import Store


def stamp(turn: int) -> str:
    return f"2026-12-07 12:{26 + turn:02d}:0{turn}"


def test_a_stable_agent_loop_hits_the_cache(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            for body in claude_turns(4):
                status, _ = await h.claude(body, stream=True)
                assert status == 200
            assert [h.findings[i].status for i in sorted(h.findings)] == ["cold", "hit", "hit", "hit"]
            assert all(f.cause is None and not f.lost for f in h.findings.values())
            assert h.findings[3].usage and h.findings[3].usage.cache_read > 1500

    run(go())


def test_a_timestamp_in_the_system_prompt_is_found_and_priced(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            for body in claude_turns(3, stamp=stamp):
                await h.claude(body)
            f = h.findings[3]
            assert f.status == "miss"
            assert f.cause == "timestamp"
            assert f.change is not None and f.change.path == "system[0]"
            assert "12:27:01" in f.change.old and "12:28:02" in f.change.new
            assert f.ancestor == 2
            assert f.lost and f.lost > 0
            assert f.lost_tokens > 1500
            assert "newest message" in (f.fix or "")

    run(go())


def test_an_entry_that_expired_between_requests(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            turns = claude_turns(3)
            await h.claude(turns[0])
            await h.claude(turns[1])
            h.clock.advance(6 * 60)
            await h.claude(turns[2])
            f = h.findings[3]
            assert (f.status, f.cause) == ("miss", "expired")
            assert "TTL 5m" in f.message and "#2" in f.message
            assert f.usage and f.usage.cache_read == 0

    run(go())


def test_parallel_requests_cannot_read_each_others_writes(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path, first_byte_delay=0.4) as h:
            body = claude_turns(1)[0]
            await asyncio.gather(*(h.claude(body, stream=True) for _ in range(3)))
            later = await h.claude(body, stream=True)
            assert later[0] == 200
            statuses = {i: (h.findings[i].status, h.findings[i].cause) for i in sorted(h.findings)}
            assert sorted(statuses[i] for i in (1, 2, 3)) == sorted(
                [("cold", None), ("miss", "pending"), ("miss", "pending")], key=str
            )
            assert statuses[4] == ("hit", None)

    run(go())


def test_reordered_tools_and_reordered_schema_keys(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            turns = claude_turns(3)
            turns[1]["tools"] = [turns[1]["tools"][i] for i in (1, 0, 2)]
            schema = turns[2]["tools"][0]["input_schema"]
            schema["properties"] = dict(reversed(list(schema["properties"].items())))
            for body in turns:
                await h.claude(body)
            assert h.findings[2].cause == "tools_reordered"
            assert h.findings[3].cause in ("key_order", "tools_reordered")
            # #3 is compared with the request most like it: #2 has the same order as #3 apart from the keys
            f = h.findings[3]
            assert f.change is not None
            assert f.cause == "key_order" or f.change.kind == "tools_reordered"

    run(go())


def test_schema_key_order_alone(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            turns = claude_turns(2)
            schema = turns[1]["tools"][2]["input_schema"]
            schema["properties"] = dict(reversed(list(schema["properties"].items())))
            for body in turns:
                await h.claude(body)
            f = h.findings[2]
            assert f.cause == "key_order"
            assert f.change is not None and "run_tests" in f.change.detail

    run(go())


def test_a_turn_longer_than_the_lookback_window(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            first = claude_turns(1)[0]
            second = copy.deepcopy(first)
            second["messages"] += [
                {"role": "assistant", "content": "I will read every file."},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": f"File {i}: def f{i}(): pass"} for i in range(25)],
                },
            ]
            await h.claude(first)
            await h.claude(second)
            f = h.findings[2]
            assert (f.status, f.cause) == ("miss", "lookback")
            assert "looks back at most 20" in f.message

    run(go())


def test_a_prompt_below_the_minimum(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            body = claude_turns(1, system="Be brief.", tools=None)[0]
            await h.claude(body)
            await h.claude(body)
            f = h.findings[2]
            assert (f.status, f.cause) == ("uncached", "below_minimum")
            assert "1,024+" in f.message

    run(go())


def test_requests_without_cache_control(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            for body in claude_turns(2, automatic=False):
                await h.claude(body)
            first, second = h.findings[1], h.findings[2]
            assert first.status == "uncached"
            assert (second.status, second.cause) == ("miss", "no_cache_control")
            assert second.lost and second.lost > 0

    run(go())


def test_one_question_after_shared_context_with_the_breakpoint_after_the_question(tmp_path: Path) -> None:
    """The shared-prefix, varying-suffix pattern with automatic caching: the breakpoint lands on the
    question, which differs every time, so each request writes the whole prompt and none reads it.
    The question is not an edited history; the breakpoint is in the wrong place."""
    document = " ".join(f"Line {i}: revenue grew in region {i % 7}." for i in range(300))
    questions = ["What grew fastest?", "Which region lagged?", "Summarize the trend."]

    async def go() -> None:
        async with Harness(tmp_path) as h:
            for question in questions:
                content = [{"type": "text", "text": document}, {"type": "text", "text": question}]
                await h.claude(
                    {
                        "model": "claude-sonnet-4-6",
                        "max_tokens": 64,
                        "system": [{"type": "text", "text": SYSTEM}],
                        "messages": [{"role": "user", "content": content}],
                        "cache_control": {"type": "ephemeral"},
                    }
                )
            for i in (2, 3):
                f = h.findings[i]
                assert (f.status, f.cause) == ("miss", "after_breakpoint")
                assert "up to `messages[0].content[0]`" in f.message
                assert f.fix is not None and f.fix.startswith(
                    "Put a cache breakpoint on `messages[0].content[0]`"
                )
                assert f.lost and f.lost > 0

            # With the breakpoint where the fix says, the same requests read the shared part.
            h.findings.clear()
            for question in questions:
                content = [
                    {"type": "text", "text": document, "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": question},
                ]
                await h.claude(
                    {
                        "model": "claude-sonnet-4-6",
                        "max_tokens": 64,
                        "system": [{"type": "text", "text": SYSTEM}],
                        "messages": [{"role": "user", "content": content}],
                    }
                )
            assert [f.status for _, f in sorted(h.findings.items())][1:] == ["hit", "hit"]

    run(go())


def test_switching_models_mid_conversation(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            turns = claude_turns(3)
            turns[2]["model"] = "claude-opus-5-5"
            for body in turns:
                await h.claude(body)
            f = h.findings[3]
            assert (f.status, f.cause) == ("miss", "model")
            assert "claude-sonnet-4-6" in f.message and "claude-opus-5-5" in f.message

    run(go())


def test_a_miss_the_rules_do_not_explain_is_put_on_the_provider(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            turns = claude_turns(4)
            await h.claude(turns[0])
            await h.claude(turns[1])
            h.fake.evict_all()
            await h.claude(turns[2])
            await h.claude(turns[3])
            assert h.findings[3].cause == "provider"
            assert h.findings[3].expected > 1000
            # cachetap forgets the entry the provider lost, so the next request is judged on its own merits
            assert h.findings[4].status == "hit"

    run(go())


def test_a_second_breakpoint_keeps_the_system_prompt_when_the_history_changes(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            turns = claude_turns(3)
            document = "Design notes. " + " ".join(
                f"Section {i} explains how the scheduler retries." for i in range(120)
            )
            for body in turns:
                body["system"][0]["cache_control"] = {"type": "ephemeral"}
                body["messages"][0]["content"] = document
            turns[2]["messages"][0]["content"] = document.replace("Section 7 ", "Section seven ")
            for body in turns:
                await h.claude(body)
            f = h.findings[3]
            assert (f.status, f.cause) == ("partial", "history_edited")
            assert f.usage and f.usage.cache_read > 1000  # the system prompt was still read
            assert f.change is not None and f.change.path.startswith("messages[0]")

    run(go())


def test_a_one_hour_ttl_survives_a_ten_minute_pause(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            turns = claude_turns(2)
            for body in turns:
                body["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
            await h.claude(turns[0])
            h.clock.advance(10 * 60)
            await h.claude(turns[1])
            assert h.findings[1].usage and h.findings[1].usage.write_1h > 0
            assert h.findings[2].status == "hit"

    run(go())


def test_the_live_analysis_matches_a_replay_of_the_recording(tmp_path: Path) -> None:
    async def go() -> dict[int, tuple[str, str | None]]:
        async with Harness(tmp_path) as h:
            turns = claude_turns(5, stamp=lambda t: "2026-12-07" if t < 3 else f"2026-12-0{t + 5}")
            for body in turns[:2]:
                await h.claude(body, stream=True)
            await asyncio.gather(h.claude(turns[2], stream=True), h.claude(turns[3], stream=True))
            h.clock.advance(400)
            await h.claude(turns[4], stream=True)
            return {i: (f.status, f.cause) for i, f in h.findings.items()}

    live = run(go())
    store = Store(tmp_path / "cachetap.db")
    replayed = {f.rid: (f.status, f.cause) for f in Analyzer(rules="anthropic").replay(store.records())}
    store.close()
    assert replayed == live


def test_a_recording_whose_timestamps_tie_replays_in_request_order(tmp_path: Path) -> None:
    """A coarse clock (15.6 ms on Windows) can give a request's start the timestamp its
    predecessor finished at. The next request was sent after the last one was done, so its
    miss is the timestamp's doing, not a parallel request's."""

    async def go() -> None:
        async with Harness(tmp_path) as h:
            for body in claude_turns(3, stamp=stamp):
                await h.claude(body)

    run(go())
    store = Store(tmp_path / "cachetap.db")
    records = list(store.records())
    store.close()
    for rec in records:
        rec.started = rec.first_byte = rec.finished = 1_800_000_000.0
    found = [(f.status, f.cause) for f in Analyzer(rules="anthropic").replay(records)]
    assert found == [("cold", None), ("miss", "timestamp"), ("miss", "timestamp")]


def test_credentials_are_never_recorded(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            await h.claude(claude_turns(1)[0])
            assert h.fake.seen_headers[0]["x-api-key"] == KEY  # forwarded
            rec = h.records[1]
            assert rec.key and rec.key != KEY and len(rec.key) == 8

    run(go())
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir() if p.is_file())
    assert KEY.encode() not in raw


def test_streams_pass_through_byte_for_byte(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            status, body = await h.claude(claude_turns(1)[0], stream=True)
            assert status == 200
            assert body == h.records[1].response
            assert body.count(b"event: content_block_delta") == 5
            assert h.records[1].ttft is not None

    run(go())


def test_paths_queries_and_other_endpoints_are_forwarded(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            url = f"{h.base}/v1/models?limit=5&beta=true"
            async with h.session.get(url, headers={"x-api-key": KEY, "anthropic-version": "2023-06-01"}) as r:
                assert r.status == 200
                assert (await r.json())["query"] == "limit=5&beta=true"
            assert h.findings[1].status == "skipped"

    run(go())


def test_an_unreachable_upstream_is_a_502(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            h.proxy.anthropic = "http://127.0.0.1:9"
            status, body = await h.claude(claude_turns(1)[0])
            assert status == 502
            assert json.loads(body)["error"]["type"] == "cachetap_upstream_error"
            assert h.findings[1].status == "error"

    run(go())


# -- OpenAI ---------------------------------------------------------------------------


def chat_turns(n: int, stamp: object = None, stream: bool = True) -> list[dict[str, object]]:
    bodies: list[dict[str, object]] = []
    messages: list[dict[str, object]] = []
    for turn in range(n):
        system = ("" if stamp is None else f"Now: {stamp(turn)}. ") + "You review pull requests. " * 300  # type: ignore[operator]
        messages.append({"role": "user", "content": f"Review change {turn}."})
        body: dict[str, object] = {
            "model": "gpt-4.1-mini",
            "messages": [{"role": "system", "content": system}, *copy.deepcopy(messages)],
            "tools": [
                {"type": "function", "function": {"name": t["name"], "parameters": t["input_schema"]}}
                for t in TOOLS
            ],
        }
        if stream:
            body["stream"] = True
        bodies.append(body)
        messages.append({"role": "assistant", "content": f"Change {turn} looks fine."})
    return bodies


def test_openai_streams_get_usage_without_the_client_seeing_it(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path, rules="openai") as h:
            for body in chat_turns(3):
                status, raw = await h.chat(body)
                assert status == 200
                assert b'"choices":[]' not in raw  # the usage chunk cachetap asked for is not passed on
                assert raw.rstrip().endswith(b"data: [DONE]")
            assert all(h.fake.requests[i]["stream_options"] == {"include_usage": True} for i in range(3))
            assert [h.findings[i].status for i in (1, 2, 3)] == ["cold", "hit", "hit"]
            assert h.findings[3].usage and h.findings[3].usage.cache_read >= 1024
            assert h.records[2].injected

    run(go())


def test_openai_clients_that_ask_for_usage_get_it(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path, rules="openai") as h:
            body = chat_turns(1)[0]
            body["stream_options"] = {"include_usage": True}
            _, raw = await h.chat(body)
            assert b'"choices":[]' in raw
            assert not h.records[1].injected

    run(go())


def test_openai_timestamp_miss(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path, rules="openai") as h:
            for body in chat_turns(2, stamp=stamp, stream=False):
                await h.chat(body)
            f = h.findings[2]
            assert (f.status, f.cause) == ("miss", "timestamp")
            assert f.change is not None and f.change.path.startswith("messages[0]")
            assert f.lost and f.lost > 0

    run(go())


def test_upstreams_that_refuse_stream_options_are_left_alone(tmp_path: Path) -> None:
    async def go() -> None:
        async with Harness(tmp_path, rules="openai", reject_stream_options=True) as h:
            for body in chat_turns(2):
                status, raw = await h.chat(body)
                assert status == 200 and raw.rstrip().endswith(b"data: [DONE]")
            assert h.upstream + "/v1" in h.proxy.no_inject
            assert "stream_options" not in h.fake.requests[-1]
            assert h.findings[2].status == "skipped"
            assert "include_usage" in h.findings[2].message

    run(go())


def test_failed_request_rolls_back_touch_reads_and_ancestor() -> None:
    from cachetap.store import Record

    body = claude_turns(1)[0]
    req_bytes = json.dumps(body).encode()
    ok_resp = json.dumps(
        {
            "id": "msg_1",
            "model": "claude-sonnet-4-6",
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 2000,
                "output_tokens": 5,
            },
        }
    ).encode()
    err_resp = json.dumps({"error": {"type": "api_error", "message": "boom"}}).encode()
    records = [
        Record(
            id=1,
            started=100.0,
            first_byte=101.0,
            finished=102.0,
            method="POST",
            path="/v1/messages",
            upstream="https://api.anthropic.com",
            api="anthropic",
            key="k1",
            model="claude-sonnet-4-6",
            status=200,
            content_type="application/json",
            request=req_bytes,
            response=ok_resp,
        ),
        Record(
            id=2,
            started=350.0,
            first_byte=351.0,
            finished=352.0,
            method="POST",
            path="/v1/messages",
            upstream="https://api.anthropic.com",
            api="anthropic",
            key="k1",
            model="claude-sonnet-4-6",
            status=500,
            content_type="application/json",
            request=req_bytes,
            response=err_resp,
        ),
        Record(
            id=3,
            started=410.0,
            first_byte=411.0,
            finished=412.0,
            method="POST",
            path="/v1/messages",
            upstream="https://api.anthropic.com",
            api="anthropic",
            key="k1",
            model="claude-sonnet-4-6",
            status=200,
            content_type="application/json",
            request=req_bytes,
            response=ok_resp,
        ),
    ]
    findings = {f.rid: f for f in Analyzer(rules="anthropic").replay(records)}
    assert findings[2].status == "error"
    assert (findings[3].status, findings[3].cause) == ("miss", "expired")
    assert findings[3].ancestor == 1
    assert findings[1].unread is True


def test_evicted_entry_still_marks_writer_as_unread() -> None:
    from cachetap.store import Record

    body = claude_turns(1)[0]
    req_bytes = json.dumps(body).encode()
    resp = json.dumps(
        {
            "id": "msg_1",
            "model": "claude-sonnet-4-6",
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 2000,
                "output_tokens": 5,
            },
        }
    ).encode()
    records = [
        Record(
            id=1,
            started=100.0,
            first_byte=101.0,
            finished=102.0,
            method="POST",
            path="/v1/messages",
            upstream="https://api.anthropic.com",
            api="anthropic",
            key="k1",
            model="claude-sonnet-4-6",
            status=200,
            content_type="application/json",
            request=req_bytes,
            response=resp,
        ),
        Record(
            id=2,
            started=150.0,
            first_byte=151.0,
            finished=152.0,
            method="POST",
            path="/v1/messages",
            upstream="https://api.anthropic.com",
            api="anthropic",
            key="k1",
            model="claude-sonnet-4-6",
            status=200,
            content_type="application/json",
            request=req_bytes,
            response=resp,
        ),
    ]
    analyzer = Analyzer(rules="anthropic")
    for r in records:
        analyzer.begin(r)
        analyzer.first_byte(r)
        analyzer.finish(r)
    analyzer.last_time = 500.0
    findings = {f.rid: f for f in analyzer.close()}
    assert findings[2].cause == "provider"
    assert findings[1].unread is True
