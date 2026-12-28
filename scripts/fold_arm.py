#!/usr/bin/env python3
"""Bring the left arm down: from any pose above the table, back to hanging.

The way out after `auto_session.py --stop-at pregrasp`, and before stopping bring-up.
Stopping bring-up with the arm raised makes the motors go limp and it falls.

    python3 scripts/fold_arm.py              # plan, show it, type GO, move
    python3 scripts/fold_arm.py --dry-run    # plan and show only

Needs bring-up running. Every leg goes through MoveIt and the same TrajectoryGuard
as every other motion, droop included, at speed 0.05, and is re-checked just before
it moves. It refuses when /joint_states or the static table is missing, or when no
route clears. A refusal moves nothing, and a failure mid-way stops there: in both
cases the arm holds where it is, so leave bring-up running.

The space used is the back route's: hand to about x -0.23, y 0.45 m.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# exit codes
OK, NO_STATE, REFUSED, DECLINED, FAILED = 0, 2, 3, 4, 5
HOLDING = "Check for standstill. Do not stop bring-up while it is raised: it goes limp and falls."


def run_fold(executor: Any, guard: Any, *, top_z: float, scene_ok: Callable[[], bool], model: Any = None,
             ask: Callable[[str], str] = input, log: Callable[[str], None] = print, dry_run: bool = False,
             allow_side_swing: bool = False, plan_fn: Optional[Callable[..., Any]] = None) -> int:
    """The whole decision, separate from ROS. Sends motion only after a typed GO."""
    from pipeline.autonomy import ExecutionError
    from pipeline.unfold import plan_fold_from

    q = executor.current_joints()
    if q is None:
        log("REFUSING: no /joint_states. Is bring-up running? Nothing was sent.")
        return NO_STATE
    if not scene_ok():
        log("REFUSING: static_table is not in the planning scene (scripts/publish_static_scene.py). "
            "Nothing was sent.")
        log(HOLDING)
        return REFUSED

    held = getattr(executor, "held_joints", None)
    plan = (plan_fn or plan_fold_from)(executor.client, guard, q, top_z=top_z, model=model,
                                       allow_side_swing=allow_side_swing,
                                       q_held=held() if callable(held) else None)
    if plan.skipped:
        log(f"{plan.reason}. Nothing was sent.")
        return OK
    for leg in plan.legs:
        clearance = "-" if leg.clearance_mm is None else f"{leg.clearance_mm:+.1f} mm"
        log(f"  {leg.name:18s} {'ok' if leg.planned else 'REFUSED'}  clearance {clearance}  {leg.reason}")
    if not plan.ok:
        log(f"REFUSING: {plan.reason}. Nothing was sent.")
        log(HOLDING)
        return REFUSED
    log(f"plan: {plan.reason}, hand out to {plan.outermost_xyz} at the far via")
    if dry_run:
        log("dry run: nothing was sent.")
        return OK

    log("The LEFT arm will move down to hanging, slowly. E-stop in hand. Type GO and press Enter to start.")
    try:
        answer = ask("> ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().upper() != "GO":
        log("Not GO: nothing was sent.")
        log(HOLDING)
        return DECLINED

    done: List[str] = []
    try:
        for leg in plan.legs:
            executor.move_joints(leg.name, leg.q_to)
            done.append(leg.name)
    except (ExecutionError, KeyboardInterrupt) as exc:
        log(f"STOPPED after {done or 'no legs'}: {exc}")
        abort = getattr(executor, "abort", None)
        if callable(abort):
            abort()
        log(HOLDING)
        return FAILED
    log("Fold sequence complete. Verify both arms hang before stopping bring-up.")
    return OK


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="plan and show the fold, send nothing")
    ap.add_argument("--speed", type=float, default=0.05, help="velocity/acceleration scale [0.05]")
    ap.add_argument("--allow-side-swing", action="store_true",
                    help="also try the side-swing if the back route fails; it reaches y 0.65 m toward the "
                         "door and wall on the robot's left, which are not modelled")
    args = ap.parse_args(argv)

    from pipeline.autonomy import ExecutionError, MoveItExecutor, check_scales
    from pipeline.safe_executor import live_scene_checker
    from pipeline.table_guard import LiveScene, TrajectoryGuard, unmeasured_desk

    check_scales(args.speed, args.speed)
    scene = LiveScene()
    print(unmeasured_desk(scene), flush=True)
    guard = TrajectoryGuard(scene, "left", droop=True, log=lambda *_: None)
    try:
        executor = MoveItExecutor(arm="left", velocity_scale=args.speed, acceleration_scale=args.speed,
                                  validator=guard, log=print)
    except ExecutionError as exc:
        print(f"REFUSING: {exc}. Is bring-up running? Nothing was sent.")
        return NO_STATE
    return run_fold(executor, guard, top_z=scene.get().table_top_z, scene_ok=live_scene_checker(executor.client),
                    dry_run=args.dry_run, allow_side_swing=args.allow_side_swing)


if __name__ == "__main__":
    raise SystemExit(main())
