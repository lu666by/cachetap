"""A small agent loop that talks to any OpenAI-compatible chat API, written two ways.

``--mode bad`` does what many agents do: it puts the current time in the system prompt. Every
request then starts with different text, and no request can reuse the previous one's cache.
``--mode good`` keeps the system prompt fixed and sends the time in the newest message.

Run it through cachetap to see the difference:

    cachetap run --db bad.db -- python examples/agent_loop.py --mode bad
    cachetap run --db good.db -- python examples/agent_loop.py --mode good

It reads OPENAI_BASE_URL (cachetap run sets it) and OPENAI_API_KEY, and needs only the
standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any

PREAMBLE = "You are the code review assistant for the Larch monorepo, a payments platform.\n"

RULES = "\n".join(
    f"Rule {i}: " + text
    for i, text in enumerate(
        [
            "Read the whole diff before you comment on any line of it.",
            "Point at the file and line for every finding, and quote the code you mean.",
            "Separate bugs from style. Bugs first, then anything that will hurt the next reader.",
            "Money is stored in integer minor units. Flag any float that touches an amount.",
            "Every external call needs a timeout and a retry policy with jitter.",
            "Database migrations must be reversible and must not lock a large table.",
            "Logs must never contain card numbers, tokens, or personal data.",
            "Public functions need type hints and a docstring that says what can go wrong.",
            "Tests must cover the failure path, not only the happy path.",
            "Feature flags are removed within two releases of reaching one hundred percent.",
            "Prefer deleting code to adding configuration.",
            "Ask before suggesting a new dependency, and say what it replaces.",
        ]
        * 6,
        1,
    )
)

QUESTIONS = [
    "Review this change: `amount = float(request.json['amount'])` in billing/charge.py.",
    "The retry loop in clients/bank.py sleeps exactly one second between attempts. Thoughts?",
    "A migration adds a NOT NULL column with a default to the 80M-row ledger table. OK to ship?",
    "We log `request.headers` at debug level in the API gateway. Is that a problem?",
    "This test only checks that refund() returns 200. What is missing?",
    "Someone added a YAML switch for the rounding mode. Keep it?",
    "The new webhook handler has no timeout on its call to the fraud service. Severity?",
    "Is it fine to keep the `legacy_checkout` flag now that it has been at 100% for a year?",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def system_prompt(mode: str) -> str:
    if mode == "bad":
        return PREAMBLE + f"Current time: {now()}.\n" + RULES
    return PREAMBLE + RULES


def chat(base: str, key: str, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    request = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        json.dumps(body).encode(),
        {"content-type": "application/json", "authorization": f"Bearer {key}"},
    )
    text: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(request, timeout=600) as response:
        if not body.get("stream"):
            doc = json.load(response)
            return doc["choices"][0]["message"]["content"] or "", doc.get("usage") or {}
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            for choice in chunk.get("choices") or []:
                text.append((choice.get("delta") or {}).get("content") or "")
            usage = chunk.get("usage") or usage
    return "".join(text), usage


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mode", choices=["bad", "good"], default="bad")
    p.add_argument("--model", default=os.environ.get("MODEL", "gpt-4.1-mini"))
    p.add_argument("--turns", type=int, default=6)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--no-stream", action="store_true", help="ask for whole responses")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between turns")
    args = p.parse_args()
    base = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8787/v1")
    key = os.environ.get("OPENAI_API_KEY", "unused")

    messages: list[dict[str, str]] = []
    for turn in range(args.turns):
        question = QUESTIONS[turn % len(QUESTIONS)]
        if args.mode == "good":
            question = f"(It is {now()}.) {question}"
        messages.append({"role": "user", "content": question})
        body: dict[str, Any] = {
            "model": args.model,
            "messages": [{"role": "system", "content": system_prompt(args.mode)}, *messages],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": not args.no_stream,
        }
        if body["stream"]:
            body["stream_options"] = {"include_usage": True}
        answer, usage = chat(base, key, body)
        messages.append({"role": "assistant", "content": answer})
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
        print(f"turn {turn + 1}: {usage.get('prompt_tokens', '?')} prompt tokens, {cached} from the cache")
        time.sleep(args.pause)  # the timestamp has second resolution: let it change


if __name__ == "__main__":
    main()
