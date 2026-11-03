#!/usr/bin/env python3
"""Warn when cumulative OpenCode spend crosses each successive multiple of $10.

OpenCode records a `cost` and token counts per assistant message in its own
database, so the total is readable without any provider API. Verified working
where the LithosAI balance endpoint is not: the DB holds a real figure.

State is kept in ~/.local/state/openbot-spend.json so each milestone is
announced once, not every run.

    python3 scripts/spend_watch.py             # report only when a milestone is crossed
    python3 scripts/spend_watch.py --status    # always print the current total
    python3 scripts/spend_watch.py --json
    python3 scripts/spend_watch.py --step 5    # milestones every $5

Exit codes: 0 nothing to report, 1 a milestone was crossed, 2 cannot read the DB.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

DB = Path.home() / ".local/share/opencode/opencode.db"
STATE = Path.home() / ".local/state/openbot-spend.json"


def total_spend() -> tuple[float, int, dict]:
    """Sum the cost of every assistant message. Returns (cost, messages, tokens)."""
    if not DB.is_file():
        raise FileNotFoundError(DB)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=10)
    try:
        cost = 0.0
        n = 0
        toks = {"input": 0, "output": 0, "reasoning": 0}
        for (data,) in con.execute(
            "select data from session_message where type like '%assistant%'"
        ):
            try:
                j = json.loads(data)
            except Exception:
                continue
            n += 1
            try:
                cost += float(j.get("cost") or 0.0)
            except (TypeError, ValueError):
                pass
            t = j.get("tokens") or {}
            for k in toks:
                v = t.get(k)
                if isinstance(v, (int, float)):
                    toks[k] += int(v)
        return cost, n, toks
    finally:
        con.close()


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", type=float, default=10.0, help="milestone size in USD [10]")
    ap.add_argument("--status", action="store_true", help="always print the total")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        cost, n, toks = total_spend()
    except Exception as e:  # noqa: BLE001
        if args.json:
            print(json.dumps({"ok": False, "error": f"cannot read {DB}: {e}"}))
        else:
            print(f"UNKNOWN: cannot read {DB}: {e}", file=sys.stderr)
        return 2

    state = load_state()
    announced = float(state.get("announced", 0.0))
    milestone = int(cost // args.step) * args.step if args.step > 0 else 0.0

    crossed = milestone > announced
    if crossed:
        state["announced"] = milestone
        state["last_total"] = round(cost, 4)
        state["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save_state(state)

    if args.json:
        print(json.dumps({
            "ok": True, "total_usd": round(cost, 4), "messages": n,
            "tokens": toks, "step": args.step, "milestone": milestone,
            "crossed": crossed, "previously_announced": announced,
        }))
        return 1 if crossed else 0

    if crossed:
        print(f"SPEND MILESTONE: cumulative OpenCode spend has passed ${milestone:.0f} "
              f"(now ${cost:.2f} across {n} assistant messages).")
    if crossed or args.status:
        print(f"total ${cost:.2f}   messages {n}   "
              f"in {toks['input']:,} / out {toks['output']:,} / reasoning {toks['reasoning']:,} tokens")
    return 1 if crossed else 0


if __name__ == "__main__":
    raise SystemExit(main())
