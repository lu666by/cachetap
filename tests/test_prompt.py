"""Prompts as the cache sees them: render order, breakpoints, positions, sizes."""

from __future__ import annotations

import base64
import copy
import struct

from cachetap.prompt import (
    anthropic_image_tokens,
    block_positions,
    common_prefix,
    image_size,
    openai_image_tokens,
    parse_prompt,
)


def claude(**extra: object) -> dict[str, object]:
    body: dict[str, object] = {
        "model": "claude-sonnet-4-6",
        "tools": [{"name": "a", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}],
        "system": [{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "messages": [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hm", "signature": "s"},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "a",
                        "input": {"cache_control": "kept: user data"},
                    },
                    {"type": "tool_use", "id": "t2", "name": "a", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "one"},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "two"},
                    {"type": "text", "text": "go on"},
                ],
            },
        ],
    }
    body.update(extra)
    return body


def test_claude_prompts_render_tools_then_system_then_messages() -> None:
    p = parse_prompt("anthropic", claude())
    assert p is not None
    assert [s.path for s in p.segments] == [
        "model",
        "tools[0]",
        "speed",
        "system[0]",
        "tool_choice",
        "images",
        "thinking",
        "messages[0].content",
        "messages[1].content[0]",
        "messages[1].content[1]",
        "messages[1].content[2]",
        "messages[2].content[0]",
        "messages[2].content[1]",
        "messages[2].content[2]",
    ]
    assert p.breakpoints == {1: "5m", 3: "1h"}
    assert all("cache_control" not in s.data for s in p.segments if s.path != "messages[1].content[1]")
    assert '"kept: user data"' in p.segments[9].data  # tool inputs are the user's data


def test_runs_of_tool_use_and_tool_result_are_one_lookback_position() -> None:
    p = parse_prompt("anthropic", claude())
    assert p is not None
    positions = dict(zip((s.path for s in p.segments), p.positions, strict=True))
    assert positions["messages[1].content[1]"] == positions["messages[1].content[2]"]
    assert positions["messages[2].content[0]"] == positions["messages[2].content[1]"]
    assert positions["messages[2].content[2]"] == positions["messages[2].content[1]"] + 1
    assert block_positions([]) == []


def test_automatic_caching_marks_the_last_block() -> None:
    body = claude(cache_control={"type": "ephemeral"})
    p = parse_prompt("anthropic", body)
    assert p is not None
    assert p.breakpoints[len(p) - 1] == "5m"
    # the last block is never a thinking block: walk back past it
    body2 = copy.deepcopy(body)
    body2["messages"] = body2["messages"][:2]  # type: ignore[index]
    body2["messages"][1]["content"] = [{"type": "thinking", "thinking": "x", "signature": "s"}]  # type: ignore[index]
    p2 = parse_prompt("anthropic", body2)
    assert p2 is not None and p2.segments[max(p2.breakpoints)].path == "messages[0].content"


def test_moving_the_marker_does_not_change_the_prefix() -> None:
    a = parse_prompt("anthropic", claude())
    moved = claude()
    moved["system"] = [{"type": "text", "text": "rules"}]  # marker removed
    moved["messages"][2]["content"][2]["cache_control"] = {"type": "ephemeral"}  # type: ignore[index]
    b = parse_prompt("anthropic", moved)
    assert a is not None and b is not None
    assert common_prefix(a, b) == len(a)
    assert a.breakpoints != b.breakpoints


def test_common_prefix_finds_the_first_difference() -> None:
    a = parse_prompt("anthropic", claude())
    for k in range(7, 14):
        body = claude()
        path = a.segments[k].path if a else ""
        changed = parse_prompt("anthropic", _edit(body, path))
        assert a is not None and changed is not None
        assert common_prefix(a, changed) == k


def _edit(body: dict[str, object], path: str) -> dict[str, object]:
    body = copy.deepcopy(body)
    messages = body["messages"]
    i = int(path.split("[")[1].split("]")[0])
    if path.endswith(".content"):
        messages[i]["content"] += "!"  # type: ignore[index]
    else:
        j = int(path.rsplit("[", 1)[1].rstrip("]"))
        messages[i]["content"][j]["edited"] = True  # type: ignore[index]
    return body


def test_calibration_pins_the_reported_boundaries() -> None:
    p = parse_prompt("anthropic", claude())
    assert p is not None
    p.calibrate(5000, {3: 1200.0, 9: 3000.0})
    assert round(p.tokens_through(3)) == 1200
    assert round(p.tokens_through(9)) == 3000
    assert round(p.tokens[-1]) == 5000
    assert all(b >= a for a, b in zip(p.tokens, p.tokens[1:], strict=False))
    assert p.nearest(2900, [3, 9]) == 9


def png(w: int, h: int) -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", w, h)
        + b"\x08\x02\x00\x00\x00"
    )


def jpeg(w: int, h: int) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
    sof = b"\xff\xc0" + struct.pack(">HBHH", 17, 8, h, w) + b"\x03" + b"\x00" * 9
    return b"\xff\xd8" + app0 + sof + b"\x00" * 16


def test_image_sizes_from_headers() -> None:
    assert image_size(png(1024, 768)) == (1024, 768)
    assert image_size(jpeg(640, 480)) == (640, 480)
    assert image_size(b"GIF89a" + struct.pack("<HH", 32, 16)) == (32, 16)
    webp = (
        b"RIFF"
        + b"\x00" * 4
        + b"WEBPVP8X"
        + b"\x00" * 8
        + (299).to_bytes(3, "little")
        + (199).to_bytes(3, "little")
    )
    assert image_size(webp) == (300, 200)
    assert image_size(b"not an image") is None


def test_image_token_estimates() -> None:
    assert anthropic_image_tokens((1000, 1000)) == 1334
    assert anthropic_image_tokens((4000, 3000)) <= 1600  # resized to fit 1.15 MP first
    assert openai_image_tokens((1024, 1024), "high") == 765
    assert openai_image_tokens((4096, 4096), None) == 765
    assert openai_image_tokens((1024, 1024), "low") == 85


def test_images_are_weighed_by_size_not_base64_length() -> None:
    data = base64.b64encode(png(1000, 1000) + b"\x00" * 50_000).decode()
    body = claude()
    body["messages"][0]["content"] = [  # type: ignore[index]
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}
    ]
    p = parse_prompt("anthropic", body)
    assert p is not None
    image = next(s for s in p.segments if s.image_tokens is not None)
    assert image.image_tokens == 1334
    assert p.segments[5].data == "true"  # the images flag


def test_openai_chat_and_responses_prompts() -> None:
    chat = parse_prompt(
        "openai-chat",
        {
            "model": "gpt-4.1",
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            "response_format": {"type": "json_object"},
            "prompt_cache_key": "user-7",
            "messages": [
                {"role": "system", "content": "be brief"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c", "function": {"name": "f"}}],
                },
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ],
        },
    )
    assert chat is not None
    assert [s.path for s in chat.segments] == [
        "model",
        "tools[0]",
        "response_format",
        "messages[0]",
        "messages[0].content",
        "messages[1]",
        "messages[1].tool_calls[0]",
        "messages[2]",
        "messages[2].content[0]",
    ]
    assert chat.cache_key == "user-7" and not chat.breakpoints
    responses = parse_prompt(
        "openai-responses",
        {"model": "gpt-5", "instructions": "be brief", "input": "hi", "previous_response_id": "resp_1"},
    )
    assert responses is not None and responses.hidden_prefix
    assert [s.path for s in responses.segments] == ["model", "instructions", "input"]
    assert parse_prompt("anthropic", ["not", "a", "body"]) is None
