"""Does a real server read from its cache what ``cachetap plan`` says it will? Send it the edited requests.

Record an agent, and then use a server that has just started, so that its cache is empty:

    cachetap run --db bad.db --openai-upstream http://127.0.0.1:8000/v1 -- \\
        python examples/agent_loop.py --mode bad
    python benchmarks/live_server.py bad.db http://127.0.0.1:8001/v1

The server has to speak Chat Completions and to report cached tokens. The exit status is 1 if more
than a tenth of what it had to process was not foreseen.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cachetap.analyze import Analyzer
from cachetap.plan import Proposal, plan
from cachetap.store import Store


def planned(db: str) -> list[Proposal]:
    store = Store(db, write=False)
    try:
        records = {rec.id: rec for rec in store.records()}
    finally:
        store.close()
    analyzer = Analyzer(keep=list(records))
    analyzer.replay(list(records.values()))
    return plan(analyzer, records, set(records), lambda rid, name: getattr(records[rid], name)).proposals


def send(base_url: str, body: dict[str, Any]) -> tuple[int, int]:
    """The size of the prompt and how much of it the server read from its cache."""
    data = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        json.dumps(data).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer none"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        usage = json.load(response)["usage"]
    return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]


def main() -> int:
    p = argparse.ArgumentParser(description="Compare the plan for a recording with a real server.")
    p.add_argument("db", help="the recording")
    p.add_argument("base_url", help="an OpenAI-compatible server with an empty cache")
    args = p.parse_args()

    recorded = foreseen = processed = 0
    print("| request | prompt tokens | read from the cache | the plan said |")
    print("|---:|---:|---:|---:|")
    for proposal in planned(args.db):
        recorded += round(proposal.billed)
        for rid, body in sorted(proposal.bodies.items()):
            size, read = send(args.base_url, body)
            said = proposal.bills[rid]
            print(f"| {rid} | {size:,} | {read:,} | {said.cache_read:,} |")
            processed += size - read
            foreseen += said.prompt - said.cache_read
    off = foreseen / processed - 1
    print(
        f"\nTokens to process: {recorded:,} as recorded, {foreseen:,} planned, {processed:,} measured "
        f"(the plan is off by {off:+.1%})"
    )
    return int(abs(off) > 0.1)


if __name__ == "__main__":
    raise SystemExit(main())
