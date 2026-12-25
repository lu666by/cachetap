"""``cachetap demo``, and the other commands on the recording that it leaves behind."""

from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import pytest
from fake_upstream import Clock, Fake

from cachetap.__main__ import main, parser
from cachetap.demo import StandIn, session


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """What it prints, and its recording."""
    folder = tmp_path_factory.mktemp("demo")
    db = folder / "cachetap-demo.db"
    db.write_text("the recording of an earlier demo", encoding="utf-8")
    out = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(out):
        patch.chdir(folder)
        assert main(["demo", "--no-color"]) == 0
    return out.getvalue(), str(db)


def test_the_demo_tells_its_story(demo: tuple[str, str]) -> None:
    text, _ = demo
    verdicts = re.findall(r"^#\d+ +[\d:]+ +claude-opus-5 +(\w+)", text, re.MULTILINE)
    assert " ".join(verdicts) == "cold hit hit hit hit MISS hit MISS hit MISS hit MISS hit"
    assert "a timestamp changed in `system[0]`" in text
    live = text[: text.index("cachetap report")]
    assert live.count("a timestamp changed") == 3 and live.count("fix: Keep dates and times out") == 1
    assert "the entry #11 cached expired: last used 11m 5" in text  # and some seconds
    assert "1. take the time out of `system[0]`" in text
    assert "2. keep the cache entries for an hour" in text
    assert re.search(r"Together the prompts cost \$0\.4\d+ less, or 46%", text)


def test_the_commands_it_names_can_be_run(demo: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    text, db = demo
    commands = re.findall(
        r"^(?:\$|) *cachetap ((?:report|explain|plan|html|run) [^#\n]*)", text, re.MULTILINE
    )
    assert len(commands) == 6
    for command in commands:
        parser().parse_args(command.split())
    assert main(["explain", "12", "--db", db]) == 0
    assert "expired" in capsys.readouterr().out


def test_its_stand_in_bills_like_the_fake_api() -> None:
    """Two implementations of the same rules. They count tokens differently, so shares are compared."""
    now = [0.0]
    fake, stand_in = Fake(Clock()), StandIn(lambda: now[0])
    for at, body, stand_in.answer in session(1_800_000_000.0):
        now[0] = at
        theirs, written = fake.claude_usage(body, at)
        fake._ready(written, at)
        read, ours = [], stand_in.bill(body)
        for usage in (theirs, ours):
            assert usage["input_tokens"] == 0
            total = usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"]
            read.append(usage["cache_read_input_tokens"] / total)
        assert read[0] == pytest.approx(read[1], abs=0.02)


def test_plan_as_json(demo: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "--db", demo[1], "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    [model] = doc["models"]
    assert doc["left_out"] == {} and model["requests"] == 13
    assert model["saved"] == pytest.approx(sum(step["saved"] for step in model["steps"]))
    assert model["forecast"] == pytest.approx(model["billed"], rel=0.001)
    assert model["lifetimes"]["between"] == 1


def test_plan_for_some_of_the_requests(demo: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "--db", demo[1], "--since", "5m"]) == 0  # after the break
    assert "2 requests to" in capsys.readouterr().out
    assert main(["plan", "--db", demo[1], "--model", "gpt"]) == 0
    assert "no requests" in capsys.readouterr().out


def test_the_page(demo: tuple[str, str], tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    assert main(["html", "--db", demo[1], "-o", str(page)]) == 0
    html = page.read_text(encoding="utf-8")
    assert "<h2>What to change</h2>" in html
    assert "1. take the time out of <code>system[0]</code>" in html
    assert html.count("<tr") == html.count("</tr>") and html.count("<table") == html.count("</table>")
    assert not re.search(r"<script|src=|href=\"(?!#)", html)  # one file that loads nothing
