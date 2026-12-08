"""Reading what the provider billed, from JSON and from streams."""

from __future__ import annotations

import json

from cachetap.usage import StreamTap, anthropic_usage, openai_usage, parse_response, sse_events


def sse(*events: tuple[str | None, object]) -> bytes:
    out = b""
    for name, data in events:
        if name:
            out += f"event: {name}\n".encode()
        out += f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n".encode()
    return out


def test_anthropic_usage_fields() -> None:
    u = anthropic_usage(
        {
            "input_tokens": 12,
            "cache_read_input_tokens": 3000,
            "cache_creation_input_tokens": 500,
            "cache_creation": {"ephemeral_5m_input_tokens": 200, "ephemeral_1h_input_tokens": 300},
            "output_tokens": 40,
        }
    )
    assert (u.input, u.cache_read, u.write_5m, u.write_1h, u.output, u.prompt) == (
        12,
        3000,
        200,
        300,
        40,
        3512,
    )
    assert anthropic_usage({"cache_creation_input_tokens": 9}, ttl="1h").write_1h == 9


def test_anthropic_stream_merges_message_start_and_delta() -> None:
    body = sse(
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "model": "claude-sonnet-4-6",
                    "usage": {
                        "input_tokens": 5,
                        "cache_read_input_tokens": 100,
                        "cache_creation_input_tokens": 7,
                        "output_tokens": 1,
                    },
                },
            },
        ),
        ("ping", {"type": "ping"}),
        (
            "content_block_delta",
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
        ),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 42, "input_tokens": None},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    r = parse_response("anthropic", body, "text/event-stream")
    assert r.usage is not None
    assert (r.usage.input, r.usage.cache_read, r.usage.write_5m, r.usage.output) == (5, 100, 7, 42)
    assert (r.id, r.model, r.stop) == ("msg_1", "claude-sonnet-4-6", "end_turn")


def test_errors_are_read() -> None:
    err = json.dumps(
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    ).encode()
    assert parse_response("anthropic", err).error == "overloaded_error: Overloaded"
    streamed = sse(("error", {"type": "error", "error": {"type": "api_error", "message": "boom"}}))
    assert parse_response("anthropic", streamed, "text/event-stream").error == "api_error: boom"


def test_openai_usage_variants() -> None:
    chat = openai_usage(
        {
            "prompt_tokens": 2000,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 1792},
            "completion_tokens_details": {"reasoning_tokens": 30},
        }
    )
    assert (chat.input, chat.cache_read, chat.output, chat.reasoning) == (208, 1792, 50, 30)
    responses = openai_usage(
        {"input_tokens": 1500, "output_tokens": 9, "input_tokens_details": {"cached_tokens": 1024}}
    )
    assert (responses.input, responses.cache_read) == (476, 1024)
    deepseek = openai_usage(
        {
            "prompt_tokens": 900,
            "completion_tokens": 1,
            "prompt_cache_hit_tokens": 640,
            "prompt_cache_miss_tokens": 260,
        }
    )
    assert deepseek.cache_read == 640
    assert (
        openai_usage({"prompt_tokens": 10, "cached_tokens": 99}).cache_read == 10
    )  # never more than the prompt


def test_openai_streams() -> None:
    chunk = {
        "id": "c",
        "model": "gpt-4.1-mini",
        "choices": [{"delta": {"content": "hi"}, "finish_reason": None}],
    }
    done = {"id": "c", "model": "gpt-4.1-mini", "choices": [{"delta": {}, "finish_reason": "stop"}]}
    usage = {
        "id": "c",
        "choices": [],
        "usage": {
            "prompt_tokens": 1100,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 1024},
        },
    }
    r = parse_response("openai-chat", sse((None, chunk), (None, done), (None, usage), (None, "[DONE]")))
    assert r.usage is not None and r.usage.cache_read == 1024 and r.stop == "stop"
    completed = {
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "model": "gpt-5",
            "status": "completed",
            "usage": {
                "input_tokens": 2048,
                "output_tokens": 3,
                "input_tokens_details": {"cached_tokens": 1920},
            },
        },
    }
    r = parse_response("openai-responses", sse(("response.completed", completed)), "text/event-stream")
    assert r.usage is not None and r.usage.cache_read == 1920 and r.id == "resp_1"


def test_sse_parsing_handles_crlf_and_multiline_data() -> None:
    raw = b"event: a\r\ndata: one\r\ndata: two\r\n\r\ndata:three\n\n"
    assert list(sse_events(raw)) == [("a", "one\ntwo"), (None, "three")]


def test_the_tap_forwards_untouched_and_times_the_first_token() -> None:
    body = sse(
        ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 1}}}),
        (
            "content_block_delta",
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "x"}},
        ),
    )
    tap = StreamTap("anthropic")
    out = tap.feed(body[:30], 1.0) + tap.feed(body[30:60], 2.0) + tap.feed(body[60:], 3.0) + tap.flush()
    assert out == body and bytes(tap.raw) == body
    assert tap.first_token == 3.0


def test_the_tap_removes_only_the_usage_chunk_it_asked_for() -> None:
    chunk = {"choices": [{"delta": {"content": "hi"}}], "usage": None}
    usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    body = sse((None, chunk), (None, usage), (None, "[DONE]"))
    tap = StreamTap("openai-chat", strip_usage=True)
    out = b"".join(tap.feed(body[i : i + 7], float(i)) for i in range(0, len(body), 7)) + tap.flush()
    assert b'"choices": []' not in out and out.count(b"data:") == 2 and out.endswith(b"data: [DONE]\n\n")
    assert bytes(tap.raw) == body
    assert parse_response("openai-chat", bytes(tap.raw)).usage is not None
    plain = StreamTap("openai-chat", streaming=False)
    assert plain.feed(b'{"x": 1}', 0.0) == b'{"x": 1}' and plain.first_token is None
