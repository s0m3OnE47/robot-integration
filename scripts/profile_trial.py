#!/usr/bin/env python3
"""Per-stage profile of pick/place dry-run trials (DRY RUN: nothing is sent to the arm).

Wraps the pipeline's stage functions with timers and runs ``pick_place_trials.run_trial`` on
recorded captures. Every wrapped call is timed (count, total, first call, later calls), so a
cold first trial and warm later trials can be read separately.

    python3 scripts/profile_trial.py --captures 20261112_130235 --repeat 2 \\
        --perception-api tara --box-spec 0.214,0.06,90,0.14,0.096,0.05,0.005 [--warm]

Nested stages are timed both by themselves and inside their parent (``select_candidate`` contains
``reach``, ``plan_grasp`` ...), so the columns do not add up; ``self`` time is not computed.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

STATS: Dict[str, List[float]] = defaultdict(list)
TRIAL_MARK: List[int] = []           # index into each STATS list where every trial starts


def _wrap(owner: Any, attr: str, name: str) -> None:
    fn = getattr(owner, attr, None)
    if fn is None or getattr(fn, "_profiled", False):
        return

    @functools.wraps(fn)
    def timed(*a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            STATS[name].append((time.perf_counter() - t) * 1e3)

    timed._profiled = True  # type: ignore[attr-defined]
    setattr(owner, attr, timed)


def instrument() -> None:
    import pick_place_trials as PT
    import run_instruction as RI
    from pipeline import curobo_pick as CP
    from pipeline import curobo_reach as CR
    from pipeline import droop as D
    from pipeline import perceive as PC
    from pipeline import pickplace_perception as PP
    from pipeline import place_box as PB
    from pipeline import reach_aware_sampler as RA
    from pipeline import skills as S
    from pipeline import table_guard as TG

    for owner, attrs in (
        (PP, ("table_init", "table_watch", "box_geometry")),
        (RI, ("world_from_capture", "build_dry_backend")),
        (S.RealBackend, ("scan", "grasp", "place_in", "verify_hold", "verify_placed", "home")),
        (PC, ("perception_from_run",)),
        (CR.CuroboReach, ("__init__", "set_world", "reach", "plan_grasp", "ik", "collide", "fk", "attach",
                          "detach", "plan_pose", "plan_cspace")),
        (CR.BranchFirstReach, ("__init__",)),
        (CP.CuroboPickExecutor, ("select_candidate", "plan_place", "_reach_aware", "_guard_legs", "_world_for")),
        (D.GravityModel, ("compensate",)),
        (TG.TrajectoryGuard, ("__call__",)),
        (PB, ("check_held_object",)),
        (CP.pb if hasattr(CP, "pb") else PB, ()),
        (RA, ("sample_reachable_long",)),
        (PT, ("predicted_placement",)),
    ):
        for a in attrs:
            _wrap(owner, a, f"{getattr(owner, '__name__', type(owner).__name__)}.{a}")
    # place_box functions are imported by name inside curobo_pick at call time (``pb.check_held_object``),
    # so patching the module attribute is enough.


def table(trials: int) -> List[Dict[str, Any]]:
    rows = []
    for name, v in sorted(STATS.items(), key=lambda kv: -sum(kv[1])):
        rows.append({"stage": name, "calls": len(v), "total_ms": round(sum(v), 1), "first_ms": round(v[0], 1),
                     "later_median_ms": round(sorted(v[1:])[len(v[1:]) // 2], 1) if len(v) > 1 else None,
                     "per_trial_ms": round(sum(v) / max(1, trials), 1)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", required=True)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--n", type=int, default=None, help="run only the first N trials (the other captures still feed table init)")
    ap.add_argument("--perception-api", default="tara")
    ap.add_argument("--box-spec", default=None)
    ap.add_argument("--warm", action="store_true", help="one warm planner session for all trials")
    ap.add_argument("--speed", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import pick_place_trials as PT

    instrument()
    api = PT.load_api(args.perception_api, args.box_spec)
    runs = [Path(c) if Path(c).is_absolute() else ROOT / "outputs" / "grasp_runs" / c for c in args.captures.split(",")]
    uniq = list(dict.fromkeys(runs))
    runs = [r for r in runs for _ in range(args.repeat)][: args.n]
    targs = argparse.Namespace(instruction=PT.DEFAULT_INSTRUCTION, prompt=PT.DEFAULT_PROMPT, speed=args.speed,
                               table_advisory=False)
    session = None
    cold_ms = None
    if args.warm:
        t = time.perf_counter()
        session = PT.WarmSession(log=print)
        cold_ms = round((time.perf_counter() - t) * 1e3, 1)
        print(f"warm session ready in {cold_ms} ms")
    per_trial = []
    out = Path(args.out) if args.out else ROOT / "docs" / "pick_place_trials" / ("profile_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    marks = []
    for i, run_dir in enumerate(runs):
        marks.append({k: len(v) for k, v in STATS.items()})
        init_dirs = [run_dir] + [r for r in uniq if r != run_dir][:2]
        t = time.perf_counter()
        rec = PT.run_trial(f"P{i + 1:02d}", run_dir, api, targs, out, lambda *_a: None, init_dirs=init_dirs,
                           session=session)
        ms = round((time.perf_counter() - t) * 1e3, 1)
        per_trial.append({"trial": rec["trial"], "ok": rec["ok"], "stage": rec["stage"], "reason": rec.get("reason", "")[:200],
                          "trial_ms": ms, "timing_ms": rec.get("timing_ms")})
        print(f"{rec['trial']}: {'PASS' if rec['ok'] else 'FAIL ' + str(rec['stage'])} {ms} ms")
    # per-trial stage times
    stage_by_trial: Dict[str, List[float]] = {}
    for name, v in STATS.items():
        cols = []
        for i in range(len(runs)):
            a = marks[i].get(name, 0)
            b = marks[i + 1].get(name, 0) if i + 1 < len(runs) else len(v)
            cols.append(round(sum(v[a:b]), 1))
        stage_by_trial[name] = cols
    res = {"cold_session_ms": cold_ms, "trials": per_trial, "stages": table(len(runs)), "stage_by_trial_ms": stage_by_trial,
           "warm": args.warm}
    (out / "profile.json").write_text(json.dumps(res, indent=1, default=str))
    w = max(len(k) for k in stage_by_trial) if stage_by_trial else 10
    print(f"\n{'stage':<{w}}  " + "  ".join(f"{t['trial']:>9}" for t in per_trial))
    for name, cols in sorted(stage_by_trial.items(), key=lambda kv: -kv[1][0]):
        print(f"{name:<{w}}  " + "  ".join(f"{c:>9.1f}" for c in cols))
    print(f"wrote {out / 'profile.json'}")
    if session is not None:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
