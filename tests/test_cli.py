"""The command line, on a real recording."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest
from harness import Background, Harness, claude_turns, run

from cachetap.__main__ import main


def record(tmp_path: Path) -> Path:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            stamps = ["<now>12:26:00</now>", "<now>12:27:01</now>", "<now>12:28:02</now>"]
            for body in claude_turns(3, stamp=lambda t: stamps[t]):
                await h.claude(body, stream=True)

    run(go())
    return tmp_path / "cachetap.db"


def test_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = record(tmp_path)
    assert main(["report", "--db", str(db), "--rules", "anthropic", "--no-color", "--requests"]) == 0
    out = capsys.readouterr().out
    assert "3 requests" in out
    assert "a timestamp changed in `system[0]`" in out
    assert "Biggest fix:" in out and "cachetap explain 2" in out
    assert "#3" in out


def test_report_json_and_the_ci_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = record(tmp_path)
    assert main(["report", "--db", str(db), "--rules", "anthropic", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["read_share"] == 0
    assert doc["causes"][0]["requests"] == [2, 3]
    assert [r["status"] for r in doc["requests"]] == ["cold", "miss", "miss"]
    assert doc["requests"][2]["change"]["kind"] == "timestamp"
    assert main(["report", "--db", str(db), "--rules", "anthropic", "--fail-under", "50"]) == 1
    assert "under --fail-under 50%" in capsys.readouterr().err


def test_explain(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = record(tmp_path)
    assert main(["explain", "--db", str(db), "--rules", "anthropic", "--no-color"]) == 0  # the latest miss
    out = capsys.readouterr().out
    assert out.startswith("#3")
    assert "- …" not in out or "12:27:01" in out
    assert "12:27:01" in out and "12:28:02" in out
    assert "✗ differs from #2 here" in out
    assert "◆ breakpoint 5m" in out
    assert "fix:" in out
    with pytest.raises(SystemExit):
        main(["explain", "--db", str(db), "99"])


def test_html_escapes_what_it_quotes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = record(tmp_path)
    page = tmp_path / "report.html"
    assert main(["html", "--db", str(db), "--rules", "anthropic", "-o", str(page)]) == 0
    html = page.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "<svg" in html
    assert "&lt;now&gt;" in html and "<now>" not in html
    assert "a timestamp changed" in html


def test_missing_recording(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no recording"):
        main(["report", "--db", str(tmp_path / "nothing.db")])


CHILD = textwrap.dedent(
    """
    import json, os, urllib.request
    base = os.environ["ANTHROPIC_BASE_URL"]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    system = "You review code and answer tersely. " * 200
    for turn in range(3):
        body = {
            "model": "claude-sonnet-4-6",
            "max_tokens": 16,
            "system": [{"type": "text", "text": f"Request id: req_{turn:08d}abc. " + system}],
            "messages": [{"role": "user", "content": "hi"}],
            "cache_control": {"type": "ephemeral"},
        }
        request = urllib.request.Request(
            base + "/v1/messages",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json", "x-api-key": "k", "anthropic-version": "2023-06-01"},
        )
        with opener.open(request) as response:
            assert response.status == 200
    """
)


def test_run_wraps_a_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "agent.py"
    script.write_text(CHILD, encoding="utf-8")
    db = tmp_path / "run.db"
    with Background() as fake:
        code = main(
            [
                "run",
                "--db",
                str(db),
                "--rules",
                "anthropic",
                "--anthropic-upstream",
                fake.url,
                "--quiet",
                "--no-color",
                "--",
                sys.executable,
                str(script),
            ]
        )
    assert code == 0
    err = capsys.readouterr().err
    assert "3 requests" in err
    assert "an ID changed in `system[0]`" in err
    assert len(fake.fake.requests) == 3


def test_models_without_a_price_report_tokens_lost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    async def go() -> None:
        async with Harness(tmp_path) as h:
            stamps = ["12:26:00", "12:27:01", "12:28:02"]
            for body in claude_turns(3, stamp=lambda t: stamps[t], model="claude-sonnet-4-6"):
                body["model"] = "my-own-model"
                await h.claude(body)

    run(go())
    db = str(tmp_path / "cachetap.db")
    assert main(["report", "--db", db, "--rules", "anthropic", "--no-color"]) == 0
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if line.startswith("my-own-model"))
    assert "$?" in row and " tok" in row and "$0.0000" not in row
    assert main(["report", "--db", db, "--rules", "anthropic", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["models"][0]["lost"] is None and doc["models"][0]["lost_tokens"] > 0
