"""The command line, on a real recording."""

from __future__ import annotations

import json
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest
from harness import Background, Harness, Ledger, ask, claude_turns, run

from cachetap.__main__ import main
from cachetap.store import Record, Store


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


def saved(tmp_path: Path, api: Ledger) -> str:
    """The recording of what went through ``api``."""
    path = tmp_path / "saved.db"
    store = Store(path)
    for record in api.records:
        record.path = {"anthropic": "/v1/messages"}.get(record.api, "/v1/chat/completions")
        store.save(record)
    store.close()
    return str(path)


def test_the_html_report_of_models_without_a_price(tmp_path: Path) -> None:
    api = Ledger(rules="anthropic")
    for turn, body in enumerate(claude_turns(3, model="my-own-model", stamp=lambda t: f"10:0{t}")):
        api.send(body, after=60 * turn)
    page = tmp_path / "report.html"
    assert main(["html", "--db", saved(tmp_path, api), "--rules", "anthropic", "-o", str(page)]) == 0
    html = page.read_text(encoding="utf-8")
    assert "$?" in html and " tok" in html and "$0.0000" not in html


def test_a_server_that_does_not_report_its_cache(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    api = Ledger("openai-chat", upstream="http://localhost:8000/v1")
    messages: list[dict[str, Any]] = [{"role": "system", "content": "Be brief. " * 900}]
    for i in range(3):
        messages.append({"role": "user", "content": f"Question {i}"})
        rec, (usage, written) = api.start({"model": "qwen3", "messages": list(messages)})
        usage["prompt_tokens_details"] = None
        api.finish((rec, (usage, written)))
        messages.append({"role": "assistant", "content": "Yes."})
    db = saved(tmp_path, api)

    assert main(["report", "--db", db, "--no-color", "--requests"]) == 0
    out = capsys.readouterr().out
    assert "not reported" in out and "0.0%" not in out
    assert "2 requests may have read from the cache: the server does not say." in out
    assert "--enable-prompt-tokens-details" in out
    assert "No cache misses" not in out and "read ?" in out and "read 0" not in out

    assert main(["report", "--db", db, "--json", "--fail-under", "10"]) == 1
    printed = capsys.readouterr()
    doc = json.loads(printed.out)
    assert doc["read_share"] is None and doc["models"][0]["read_share"] is None
    assert [r["status"] for r in doc["requests"]] == ["cold", "skipped", "skipped"]
    assert "does not say" in printed.err

    assert main(["explain", "--db", db, "--no-color", "3"]) == 0
    out = capsys.readouterr().out
    assert "· read ?" in out and "cache read ends here" not in out

    page = tmp_path / "report.html"
    assert main(["html", "--db", db, "-o", str(page)]) == 0
    html = page.read_text(encoding="utf-8")
    assert "<b>not reported</b>" in html and "<td class=n>?</td>" in html


def test_a_part_of_a_recording(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """What came before the part that --since asks for still explains it."""
    api = Ledger()
    turns = claude_turns(4)
    api.now = time.time() - 7200
    api.send(turns[0])
    api.send(turns[1])
    api.now = time.time() - 60
    api.send(turns[2])
    api.send(turns[3])
    db = saved(tmp_path, api)
    assert main(["report", "--db", db, "--since", "30m", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [(r["rid"], r["status"], r["cause"]) for r in doc["requests"]] == [
        (3, "miss", "expired"),
        (4, "hit", None),
    ]
    with pytest.raises(SystemExit, match="--since takes a duration"):
        main(["report", "--db", db, "--since", "yesterday"])


def test_explain_shows_prompts_of_long_recordings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cachetap.analyze.ROOM", 0)
    api = Ledger()
    turns = claude_turns(40)
    turns[10]["system"][0]["text"] += " And be brief."
    for body in turns:
        api.send(body, after=1)
    db = saved(tmp_path, api)
    for args, first in (([], "#11 "), (["3"], "#3 ")):  # the latest miss, and one that is asked for
        assert main(["explain", "--db", db, "--no-color", *args]) == 0
        out = capsys.readouterr().out
        assert out.startswith(first) and "prompt, in the order the cache sees it" in out


def test_explain_marks_where_the_read_ended(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    here = {"type": "ephemeral"}
    api = Ledger()
    api.send(ask("One?", mark_system=here))
    api.send(ask("Two?", mark_system=here))
    assert main(["explain", "--db", saved(tmp_path, api), "--no-color", "2"]) == 0
    out = capsys.readouterr().out
    assert next(line for line in out.splitlines() if "cache read ends here" in line).split()[1] == "system[0]"


def test_report_model_filter_is_case_insensitive_and_checks_response_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from cachetap.store import Record

    db = tmp_path / "filter.db"
    store = Store(db)
    req_body = json.dumps(claude_turns(1, model="alias-model")[0]).encode()
    resp_body = json.dumps(
        {
            "id": "msg_1",
            "model": "Claude-Sonnet-4-6",
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 1200,
                "output_tokens": 5,
            },
        }
    ).encode()
    store.save(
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
            model="alias-model",
            status=200,
            content_type="application/json",
            request=req_body,
            response=resp_body,
        )
    )
    store.close()
    assert main(["report", "--db", str(db), "--model", "SONNET", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert len(doc["requests"]) == 1
    assert doc["requests"][0]["model"] == "Claude-Sonnet-4-6"


def made(tmp_path: Path, *bodies: tuple[dict[str, Any], int, dict[str, Any]], **fields: Any) -> str:
    """A recording of requests to the Claude API: body, status and answer of each."""
    db = str(tmp_path / "made.db")
    store = Store(db)
    for n, (body, status, answer) in enumerate(bodies):
        rec = Record(store.next_id(), 1.8e9 + 10 * n, "POST", "/v1/messages", "https://api.anthropic.com")
        rec.api, rec.model, rec.status = "anthropic", str(body.get("model")), status
        rec.first_byte, rec.finished = rec.started + 1, rec.started + 2
        rec.request, rec.response = json.dumps(body).encode(), json.dumps(answer).encode()
        for name, value in fields.items():
            setattr(rec, name, value)
        store.save(rec)
    store.close()
    return db


OVERLOADED = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
USAGE = {"input_tokens": 0, "cache_creation_input_tokens": 3000, "output_tokens": 5}


def test_when_every_request_failed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = made(tmp_path, (ask("One?"), 529, OVERLOADED), (ask("Two?"), 529, OVERLOADED))
    assert main(["report", "--db", db, "--no-color"]) == 0
    assert "2 requests failed upstream: #1, #2" in capsys.readouterr().out
    # A check in CI may not pass because nothing was checked.
    assert main(["report", "--db", db, "--fail-under", "50"]) == 1
    assert "no answered request" in capsys.readouterr().err
    assert main(["plan", "--db", db]) == 0
    assert "2 that failed" in capsys.readouterr().out
    assert main(["html", "--db", db, "-o", str(tmp_path / "page.html")]) == 0


def test_text_cut_in_the_middle_of_a_character(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """JavaScript cuts strings between the halves of an emoji, and JSON can carry one half."""
    half = ask("One?", system="Be kind \ud83d" + "Rule. " * 900)
    other = ask("Two?", system="Be brief \ud83d" + "Rule. " * 900)
    db = made(tmp_path, (half, 200, {"usage": USAGE}), (other, 200, {"usage": USAGE}))
    page = tmp_path / "page.html"
    for command in (["report"], ["explain", "2"], ["plan"], ["html", "-o", str(page)]):
        assert main([*command, "--db", db]) == 0
    assert "Be brief" in page.read_text(encoding="utf-8")


def test_old_recordings_can_hold_credentials(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key = "sk-test-0123456789abcdef"
    db = made(
        tmp_path,
        (ask("One?"), 200, {"usage": USAGE}),
        path=f"/v1/messages?key={key}&beta=true",
        upstream=f"https://user:{key}@gateway.example",
        error=f"Cannot connect to https://user:{key}@gateway.example",
    )
    page = tmp_path / "page.html"
    for command in (["report"], ["report", "--json"], ["explain", "1"], ["plan", "--json"]):
        assert main([*command, "--db", db]) == 0
    assert main(["html", "--db", db, "-o", str(page)]) == 0
    out = capsys.readouterr().out
    assert "/v1/messages?key=…&beta=true" in out and "gateway.example" in out
    assert key not in out + page.read_text(encoding="utf-8")
