#!/usr/bin/env python3
"""Put the measured table (and other static boxes) into MoveIt, permanently.

Uses the ``/apply_planning_scene`` service, so the objects live in move_group's
world until removed -- no TTL, no dependency on the perception layer running.
Then reads the scene back and refuses (exit 1) unless every static object is
really there.

    python3 scripts/publish_static_scene.py                 # add + verify, exit
    python3 scripts/publish_static_scene.py --watch         # re-add if move_group restarts
    python3 scripts/publish_static_scene.py --check         # verify only
    python3 scripts/publish_static_scene.py --remove        # take them out
    python3 scripts/publish_static_scene.py --report        # offline: print geometry + unfold check
    python3 scripts/publish_static_scene.py --watch --dynamic   # table height follows perception
    python3 scripts/publish_static_scene.py --fit-run outputs/grasp_runs/<ts>   # offline: what would it fit?

--dynamic: every new perception run (outputs/grasp_runs/<ts>) is fitted for the
table plane. Only planes within +/-3 cm of the CONFIGURED height are accepted
(floor and box lids are rejected), the published top is the median of the last
5 accepted fits, far/side edges may only grow, the near edge stays configured
(the camera cannot see it), and a bad or missing fit keeps the last good table.
The result is written to outputs/table_live.json, which the guards in
run_instruction.py read, so MoveIt and the guards use the same table.
openarm_pick.zsh does not use it: a camera run then moves the table by a few
tenths of a millimetre or more, and preflight refuses the next start. --watch
without --dynamic removes a table_live.json left over from such a session.

Edit config/static_scene.yaml first (measure the table; see the comments there).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.table_guard import (  # noqa: E402
    DEFAULT_SCENE, LIVE_TABLE, DynamicTable, StaticScene, fit_table_from_run, unfold_report,
)

RUNS = ROOT / "outputs" / "grasp_runs"


def newest_run(root: Path):
    runs = [d for d in root.glob("2*") if (d / "depth.npy").is_file() and (d / "params.json").is_file()]
    return max(runs, key=lambda d: d.stat().st_mtime) if runs else None


def live_ids(node, timeout: float = 10.0):
    import rclpy
    from moveit_msgs.msg import PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene

    cli = node.create_client(GetPlanningScene, "/get_planning_scene")
    if not cli.wait_for_service(timeout_sec=timeout):
        return None
    req = GetPlanningScene.Request()
    req.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout)
    if not fut.done() or fut.result() is None:
        return None
    return {co.id for co in fut.result().scene.world.collision_objects}


def apply(node, objects, timeout: float = 10.0) -> bool:
    import rclpy
    from moveit_msgs.msg import PlanningScene
    from moveit_msgs.srv import ApplyPlanningScene

    cli = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    if not cli.wait_for_service(timeout_sec=timeout):
        print("  /apply_planning_scene not available (is move_group running?)")
        return False
    scene = PlanningScene()
    scene.is_diff = True
    scene.world.collision_objects = list(objects)
    req = ApplyPlanningScene.Request()
    req.scene = scene
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout)
    return bool(fut.done() and fut.result() is not None and fut.result().success)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--watch", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--remove", action="store_true")
    g.add_argument("--report", action="store_true")
    g.add_argument("--fit-run", type=Path, default=None, help="offline: fit the table in one run dir")
    ap.add_argument("--dynamic", action="store_true", help="with --watch: follow perception runs (NOT with "
                    "--run-table; the +/-3 cm fit can take a box lid for the table)")
    ap.add_argument("--run-table", type=Path, default=None,
                    help="publish this run's measured table (table_monitor.init_run record) instead of the "
                         "config's top; the config is not written")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--period", type=float, default=2.0)
    args = ap.parse_args(argv)

    scene = StaticScene.load(args.scene)
    if args.run_table is not None:
        if args.dynamic:
            ap.error("--run-table and --dynamic exclude each other: the run's table is fixed for the run")
        from pipeline.table_monitor import load_run_table, scene_for_run

        scene = scene_for_run(scene, load_run_table(args.run_table))
        print(f"run table from {args.run_table}: top {scene.table_top_z:.4f} m (config not written)")
    print(f"static scene from {args.scene}:")
    for b in scene.boxes:
        print(f"  {b.id}: centre {tuple(round(v, 3) for v in b.center)} size {tuple(round(v, 3) for v in b.size)}")
    print(f"  table top z = {scene.table_top_z:.4f} m, measured: {scene.measured}")
    if not scene.measured:
        print("  WARNING: table extents are NOT measured (config/static_scene.yaml: measured: false).")
        print("           The near edge decides whether the arm can unfold without striking it.")

    if args.fit_run:
        dt = DynamicTable(scene)
        st = dt.update(fit_table_from_run(args.fit_run, scene.table_top_z))
        print(json.dumps(st, indent=1))
        return 0 if st["accepted"] else 1

    if args.report:
        for arm in ("left", "right"):
            r = unfold_report(scene, arm)
            print(json.dumps(r, indent=1))
        return 0

    import rclpy
    from moveit_msgs.msg import CollisionObject
    from rclpy.node import Node

    rclpy.init()
    node = Node("openarm_static_scene")
    want = {b.id for b in scene.boxes}
    try:
        if args.check:
            ids = live_ids(node)
            missing = want - (ids or set())
            print(f"planning scene: {sorted(ids) if ids is not None else 'unreachable'}")
            print("OK: static scene present" if not missing and ids is not None
                  else f"MISSING: {sorted(missing)}")
            return 0 if ids is not None and not missing else 1
        if args.remove:
            ok = apply(node, scene.collision_objects(CollisionObject.REMOVE))
            print("removed" if ok else "remove failed")
            return 0 if ok else 1

        def ensure() -> bool:
            ids = live_ids(node)
            if ids is not None and want <= ids:
                return True
            if not apply(node, scene.collision_objects()):
                return False
            time.sleep(0.3)
            ids = live_ids(node)
            return ids is not None and want <= ids

        # ADD replaces the same id. ensure() alone checks ids only, so a table that
        # was already there kept its old geometry while this printed OK, and MoveIt
        # and the guards disagreed about where the edge is (2026-11-05: 0.381 vs 0.261).
        if not apply(node, scene.collision_objects()) and not args.watch:
            print("FAILED: could not update the static objects in the planning scene")
            return 1
        if not ensure():
            print("FAILED: static objects are not in the planning scene")
            return 1
        print(f"OK: {sorted(want)} in the planning scene")
        if not args.watch:
            return 0
        if not args.dynamic and args.run_table is None:
            LIVE_TABLE.unlink(missing_ok=True)      # the guards must use the table that MoveIt has now
        dyn = DynamicTable(scene) if args.dynamic else None
        last_run = newest_run(args.runs) if dyn else None   # only runs from now on
        print(f"watching every {args.period:.1f} s{' + following perception runs' if dyn else ''} "
              "(Ctrl-C to stop)...")
        while True:
            time.sleep(args.period)
            if dyn is not None:
                run = newest_run(args.runs)
                if run is not None and run != last_run:
                    last_run = run
                    try:
                        fit = fit_table_from_run(run, dyn.cfg_top)
                    except Exception as exc:  # noqa: BLE001 - keep the last good table
                        fit = None
                        print(f"  {run.name}: fit failed ({exc})")
                    st = dyn.update(fit)
                    t = st["table"]
                    print(f"  {run.name}: {'accepted' if st['accepted'] else 'kept last table: ' + str(st['reason'])}"
                          f" -> top {t['top_z']:.4f} m, x {t['x_near']:.2f}..{t['x_far']:.2f}, "
                          f"y {t['y_min']:.2f}..{t['y_max']:.2f}")
                    if st["accepted"]:
                        dyn.save(LIVE_TABLE, args.scene)
                        if not apply(node, scene.collision_objects()):   # ADD replaces same id
                            print("  WARNING: could not update the table in move_group")
            ids = live_ids(node, timeout=3.0)
            if ids is None or not want <= ids:
                print("  static scene missing (move_group restarted?) -> re-adding")
                ensure()
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001
        # teardown.sh SIGINTs the whole launch group; rclpy's context then dies
        # under us mid-call. That is a normal shutdown, not an error.
        if not rclpy.ok() or "context is invalid" in str(exc):
            print("static scene publisher: ROS shut down, exiting")
            return 0
        raise
    finally:
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
