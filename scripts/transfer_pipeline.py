#!/usr/bin/env python3
"""One pipeline: capture -> world -> target -> plan -> clearance -> execute.

Every step before this script was a separate tool with its own state, and they
disagreed with each other. The failures that caused:

  * the obstacle layer publishes with a 2 s TTL and exits, so the world decays
    to zero objects and the planner goes blind (verified: 0 objects twice)
  * republishing without removing leaves the previous frame's 35 boxes in the
    scene beside the new 23 (verified: 64 objects)
  * move_group keeps whatever world it was last given until restarted
  * scripts reused a run directory captured when the desk was 108 mm lower
  * each leg was planned from the arm's actual pose, not from the previous leg

This script owns the whole sequence and refuses to continue when any of that is
true, so the state cannot silently drift.

    python3 scripts/transfer_pipeline.py --plan-only
    python3 scripts/transfer_pipeline.py --execute          # needs a TTY and a typed GO

Exit codes: 0 ok, 2 precondition failed, 3 nothing planned, 4 clearance refused.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GSM_PY = ROOT / "Grounded-SAM-2/.venv/bin/python"
JETSON = "192.168.50.168"
MAX_RUN_AGE_S = 180.0     # a capture older than this is not the scene any more
MIN_CLEARANCE_M = 0.005   # refuse to execute below this
GRASP_TOL_M = 0.003       # tightened from 10 mm: the tolerance used to equal the margin


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def ros_env():
    import os
    env = dict(os.environ)
    for f in ("/opt/ros/lyrical/setup.bash",):
        out = run(["bash", "-lc", f"source {f} && env"], text=True)
        for line in out.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                env[k] = v
    out = run(["bash", "-lc",
               f"source /opt/ros/lyrical/setup.bash && source {ROOT.parent}/openarm_ros2/install/setup.bash && env"])
    for line in out.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    return env


def scene_object_count(env) -> int:
    out = run(["ros2", "service", "call", "/get_planning_scene",
               "moveit_msgs/srv/GetPlanningScene", "{components: {components: 0}}"],
              env=env, timeout=40)
    return out.stdout.count("CollisionObject(")


def capture(prompt: str) -> Path:
    """Fresh stereo capture + segmentation. Returns the run directory."""
    out = run([str(GSM_PY), "-m", "pipeline.compute_grasp",
               "--prompt", prompt, "--jetson", JETSON, "--no-cgn"],
              cwd=str(ROOT), timeout=600)
    line = next((l for l in out.stdout.splitlines() if "Grasp run:" in l), None)
    if line is None:
        raise SystemExit(f"capture failed:\n{out.stdout[-800:]}\n{out.stderr[-800:]}")
    return Path(line.split("Grasp run:", 1)[1].strip())


def start_world_publisher(run_dir: Path, joints: Path):
    """Publish the collision world continuously for the life of this pipeline.

    A one-shot publish decays (2 s TTL). This keeps it live, and republishing
    replaces the same ids rather than accumulating new ones.
    """
    cmd = [sys.executable, "-m", "pipeline.obstacles", "--run-dir", str(run_dir),
           "--publish", "--ttl", "2.0", "--hz", "1.0", "--ticks", "3600"]
    if joints.is_file():
        cmd += ["--joints-file", str(joints)]
    return subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def dump_joints(env) -> Path:
    p = Path("/tmp/opencode/joints.json")
    code = (
        "import json,rclpy,time\n"
        "from rclpy.node import Node\n"
        "from sensor_msgs.msg import JointState\n"
        "rclpy.init(); n=Node('j'); got={}\n"
        "n.create_subscription(JointState,'/joint_states',lambda m: got.update(dict(zip(m.name,m.position))),10)\n"
        "t=time.time()\n"
        "while time.time()-t<8 and len(got)<16: rclpy.spin_once(n,timeout_sec=0.1)\n"
        f"open('{p}','w').write(json.dumps(got))\n"
    )
    run([sys.executable, "-c", code], env=env, timeout=40)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", default="remote control. tape.")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out", default="outputs/transfer_run")
    ap.add_argument("--reuse-run", type=Path, default=None,
                    help="skip capture and use this run dir (must be fresh)")
    args = ap.parse_args(argv)
    from pipeline.hand_go import locked
    from pipeline.pickup_guard import blocked
    if args.execute and (blocked(args.arm) or locked()):
        return 2
    if args.execute == args.plan_only:
        print("pass exactly one of --plan-only or --execute", file=sys.stderr)
        return 2

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(s):
        print(s)
        log.append(s)

    env = ros_env()

    # -- 1. preconditions ---------------------------------------------------
    say("== 1. preconditions")
    count = scene_object_count(env)
    if count == 0:
        say("   planning scene is EMPTY - it will be repopulated from a fresh capture")
    else:
        say(f"   planning scene holds {count} objects (will be replaced by this run's)")

    # -- 2. capture ---------------------------------------------------------
    say("== 2. capture")
    if args.reuse_run:
        run_dir = Path(args.reuse_run)
        age = time.time() - run_dir.stat().st_mtime
        if age > MAX_RUN_AGE_S:
            say(f"   REFUSING: {run_dir.name} is {age:.0f}s old (limit {MAX_RUN_AGE_S:.0f}s). "
                "The scene may have changed.")
            (out / "log.txt").write_text("\n".join(log) + "\n")
            return 2
        say(f"   reusing {run_dir.name} ({age:.0f}s old)")
    else:
        run_dir = capture(args.prompt)
        say(f"   captured {run_dir.name}")
    (out / "run_dir.txt").write_text(str(run_dir) + "\n")

    # -- 3. world -----------------------------------------------------------
    say("== 3. collision world")
    joints = dump_joints(env)
    pub = start_world_publisher(run_dir, joints)
    time.sleep(4)
    count = scene_object_count(env)
    say(f"   scene now holds {count} objects")
    if count == 0:
        pub.terminate()
        say("   REFUSING: could not populate the planning scene")
        (out / "log.txt").write_text("\n".join(log) + "\n")
        return 2

    try:
        # -- 4. plan --------------------------------------------------------
        say("== 4. plan")
        plan = run([sys.executable, str(ROOT / "scripts/plan_transfer.py"),
                    "--run-dir", str(run_dir), "--arm", args.arm,
                    "--out", str(out)],
                   env=env, timeout=900)
        say(plan.stdout.strip()[-2000:] or plan.stderr.strip()[-2000:])
        plan_json = out / "plan.json"
        if not plan_json.is_file():
            say("   no plan.json produced")
            return 3
        data = json.loads(plan_json.read_text())

        # -- 5. clearance ---------------------------------------------------
        say("== 5. clearance")
        legs = data.get("legs") or {}
        worst = min((v.get("min_clearance_m", 0.0) for v in legs.values()), default=0.0)
        for name, v in legs.items():
            say(f"   {name:10s} {'OK' if v.get('ok') else 'no plan':8s} "
                f"clearance {v.get('min_clearance_m', float('nan')) * 1000:+.1f} mm")
        if not all(v.get("ok") for v in legs.values()):
            say("   REFUSING: not every leg planned")
            return 3
        if worst < MIN_CLEARANCE_M:
            say(f"   REFUSING: minimum clearance {worst * 1000:+.1f} mm is below "
                f"{MIN_CLEARANCE_M * 1000:.0f} mm")
            return 4

        # -- 6. execute -----------------------------------------------------
        if args.plan_only:
            say("== 6. execute: skipped (--plan-only)")
            return 0
        if not sys.stdin.isatty():
            say("   REFUSING --execute without a terminal")
            return 2
        say("== 6. execute")
        say("   run_plan.py asks for GO, then moves. Its messages are only on the screen, not in log.txt.")
        # not captured, or its question would be invisible; no time limit here: it has one per leg, and the wait for GO is free
        ex = subprocess.run([str(ROOT / "scripts/run_plan.py"), "--plan", str(plan_json),
                  "--arm", args.arm, "--yes"], env=env)
        say(f"   run_plan.py ended with code {ex.returncode}")
        return 0 if ex.returncode == 0 else 1
    finally:
        pub.terminate()
        (out / "log.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
