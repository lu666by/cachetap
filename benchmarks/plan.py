"""Does ``cachetap plan`` save what it promises? An experiment with every session of ``tests/test_plan.py``.

``plan`` chooses the changes. Then the edited requests are sent, at the times of the recorded ones, to
the fake API of the tests, which bills them by the published rules in code of its own.

    python benchmarks/plan.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from test_plan import SESSIONS, billed, planned


def percent(x: float) -> str:
    return f"{x:+.1%}".replace("-", "−") if abs(x) >= 0.0005 else "0.0%"


def main() -> None:
    print("| session | requests | bill | what `cachetap plan` changes | promised | billed | off by |")
    print("|---|---:|---:|---|---:|---:|---:|")
    off = []
    for name, record in SESSIONS.items():
        api = record()
        plan = planned(api)
        before = billed(api, {rec.id: json.loads(rec.request) for rec in api.records})
        after = billed(api, plan.bodies)
        off.append(plan.cost / after - 1)
        print(
            f"| {name} | {len(api.records)} | ${before:.4f} | {'; '.join(step.title for step in plan.steps)} "
            f"| ${plan.cost:.4f} | ${after:.4f} (−{1 - after / before:.0%}) | {percent(off[-1])} |"
        )
    print(f"\n{len(off)} sessions, the promise is off by {percent(min(off))} to {percent(max(off))}")


if __name__ == "__main__":
    main()
