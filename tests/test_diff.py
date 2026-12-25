"""What kind of change broke the prefix."""

from __future__ import annotations

import copy
import random

import pytest

from cachetap.diff import alike, classify_text, compare, first_difference, snippet
from cachetap.prompt import common_prefix, parse_prompt


@pytest.mark.parametrize(
    ("old", "new", "kind"),
    [
        ("Today is 2026-12-07 12:26:00. Be nice.", "Today is 2026-12-07 12:31:04. Be nice.", "timestamp"),
        ("at 2026-12-07T12:26:00Z sharp", "at 2026-12-07T12:31:04Z sharp", "timestamp"),
        ("Local time 9:41 AM, Monday", "Local time 9:47 AM, Monday", "timestamp"),
        ("Date: December 7, 2026.", "Date: December 8, 2026.", "timestamp"),
        ("epoch 1765110360 now", "epoch 1765110421 now", "timestamp"),
        (
            "session 3f2b8c1e-9a4d-4e6b-8f2a-1c3d5e7f9a0b here",
            "session 9c1d2e3f-4a5b-4c6d-8e7f-0a1b2c3d4e5f here",
            "uuid",
        ),
        ("request req_01HZX8KQ2M ok", "request req_01HZY3MV7P ok", "id"),
        ("trace 9f86d081884c7d659a2feaa0c55ad015 end", "trace 1b4f0e9851971998e732078544c96b36 end", "id"),
        ("You have 12 credits left.", "You have 11 credits left.", "number"),
        ("Hello  world\n", "Hello world\n\n", "whitespace"),
        ("Be concise.", "Be thorough.", "edited"),
        # What changes first counts, also when more changes after it.
        ("It is 10:05. You have 5 files open.", "It is 10:06. You have 6 files open.", "timestamp"),
        ("request req_01HZX8KQ2M at 10:05", "request req_01HZY3MV7P at 10:06", "id"),
        # Not a number that changed, but another text that has one in the same place.
        ("Module 3 parses the arguments.", "Module 4 writes the report, slowly.", "edited"),
    ],
)
def test_classify_text(old: str, new: str, kind: str) -> None:
    assert classify_text(old, new)[0] == kind


def test_first_difference_and_snippet() -> None:
    a, b = "the cat sat on the mat", "the cat sat on a mat"
    start, end_a, end_b = first_difference(a, b)
    assert (a[start:end_a], b[start:end_b]) == ("the", "a")
    assert first_difference("abc", "abc") == (3, 3, 3)
    assert first_difference("", "x") == (0, 0, 1)
    assert first_difference("aXa", "aa") == (1, 2, 1)  # the suffix never overlaps the prefix
    rng = random.Random(7)
    for _ in range(500):
        a = "".join(rng.choice("ab") for _ in range(rng.randrange(12)))
        b = "".join(rng.choice("ab") for _ in range(rng.randrange(12)))
        start, end_a, end_b = first_difference(a, b)
        assert a[:start] == b[:start] and a[end_a:] == b[end_b:]
        assert start <= end_a and start <= end_b
        if start < min(len(a), len(b)):
            assert a[start] != b[start]
    text = "x" * 200 + "\nchange\n" + "y" * 200
    s = snippet(text, 201, 207, width=10)
    assert s.startswith("…") and s.endswith("…") and "⏎change⏎" in s


def body(**extra: object) -> dict[str, object]:
    out: dict[str, object] = {
        "model": "claude-sonnet-4-6",
        "tools": [
            {
                "name": n,
                "description": f"tool {n}",
                "input_schema": {"type": "object", "properties": {"a": {}, "b": {}}},
            }
            for n in ("read", "write", "grep")
        ],
        "system": [{"type": "text", "text": "You are terse."}],
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second"},
        ],
    }
    out.update(extra)
    return out


def change(old: dict[str, object], new: dict[str, object]):  # type: ignore[no-untyped-def]
    a, b = parse_prompt("anthropic", old), parse_prompt("anthropic", new)
    assert a is not None and b is not None
    return compare(a, b, common_prefix(a, b))


def test_tool_list_changes() -> None:
    old = body()
    tools = old["tools"]
    assert isinstance(tools, list)
    assert change(old, body(tools=[tools[1], tools[0], tools[2]])).kind == "tools_reordered"
    added = change(old, body(tools=[*tools, {"name": "new_tool", "input_schema": {}}]))
    assert added.kind == "tool_added" and "new_tool" in added.detail
    removed = change(old, body(tools=tools[:2]))
    assert removed.kind == "tool_removed" and "grep" in removed.detail
    edited = copy.deepcopy(tools)
    edited[1]["description"] = "tool write, now with caveats"
    assert change(old, body(tools=edited)).kind == "tool_changed"
    stamped = copy.deepcopy(tools)
    stamped[1]["description"] += ", as of 2026-12-07 12:26"
    again = copy.deepcopy(tools)
    again[1]["description"] += ", as of 2026-12-07 12:31"
    clock = change(body(tools=stamped), body(tools=again))
    assert (clock.kind, clock.detail) == ("tool_changed", "a timestamp changed in the definition of `write`")


def test_same_json_in_another_order() -> None:
    old = body()
    tools = copy.deepcopy(old["tools"])
    assert isinstance(tools, list)
    tools[0]["input_schema"]["properties"] = {"b": {}, "a": {}}
    c = change(old, body(tools=tools))
    assert c.kind == "key_order" and "read" in c.detail
    listed = body(tools=[dict(tools[0], input_schema={"type": "object", "enum": ["x", "y"]})])
    reordered = body(tools=[dict(tools[0], input_schema={"type": "object", "enum": ["y", "x"]})])
    assert change(listed, reordered).kind == "reordered"


def test_parameters_between_the_tiers() -> None:
    old = body()
    assert change(old, body(tool_choice={"type": "any"})).kind == "tool_choice"
    assert change(old, body(thinking={"type": "adaptive"})).kind == "thinking"
    assert change(old, body(output_config={"effort": "low"})).kind == "thinking"
    assert change(old, body(speed="fast")).kind == "speed"
    assert change(old, body(model="claude-opus-5-5")).kind == "model"
    both = change(old, body(thinking={"type": "adaptive"}, output_config={"effort": "low"}))
    assert "`thinking` changed from the default to" in both.detail
    assert '`effort` changed from the default to "low"' in both.detail
    assert "from unset to" in change(old, body(tool_choice={"type": "any"})).detail


def test_system_and_history_edits() -> None:
    old = body()
    assert change(old, body(system=[{"type": "text", "text": "You are verbose."}])).kind == "system"
    messages = copy.deepcopy(old["messages"])
    assert isinstance(messages, list)
    messages[0]["content"] = "first, edited"
    edited = change(old, body(messages=messages))
    assert edited.kind == "history_edited" and edited.path == "messages[0].content"
    inserted = change(
        old, body(system=[{"type": "text", "text": "You are terse."}, {"type": "text", "text": "more"}])
    )
    assert inserted.kind == "structure"
    assert inserted.fix


def test_blocks_that_are_gone() -> None:
    def history(*texts: str) -> dict[str, object]:
        roles = ("user", "assistant")
        return body(messages=[{"role": roles[i % 2], "content": t} for i, t in enumerate(texts)])

    dropped = change(history("a", "b", "c", "d", "e"), history("c", "d", "e", "f", "g"))
    assert (dropped.kind, dropped.detail) == (
        "truncated",
        "the oldest 2 messages were dropped from the history",
    )
    removed = change(history("a", "b", "c", "d", "e"), history("a", "d", "e"))
    assert removed.kind == "removed" and "`messages[1].content` and 1 more" in removed.detail


def test_whether_a_text_is_a_version_of_another() -> None:
    rules = "Read the whole diff. Point at the line. Bugs first, then style. Ask before adding a dependency."
    assert alike(rules, rules.replace("Bugs first", "Style last"))
    assert alike(rules, "Today is Monday. " + rules)
    assert alike(rules, "Bugs first, then style. Read the whole diff. Point at the line.")
    assert not alike(rules, "Translate the text below into French, and keep the names as they are.")
