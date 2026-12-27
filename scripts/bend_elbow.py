#!/usr/bin/env python3
"""Bend the hanging left elbow a few degrees, so a move can be planned.

A relaxed arm hangs with its elbow nearly on the stop (0.7 deg on 2026-12-27). The usable range starts
at 2.3 deg, and MoveIt plans nothing from a pose outside it. This turns that one joint to 4.6 deg. The limit
stays as it is.

    python3 scripts/bend_elbow.py              # check, show it, type GO, move
    python3 scripts/bend_elbow.py --dry-run    # check and show only

Needs bring-up running. It does nothing when the elbow is already in range. It refuses unless the arm hangs,
inside the region that scripts/check_zero_clearance.py checked for this same movement, and the path is clear
of the table. MoveIt cannot plan it, so it goes straight to the arm's controller, which can cancel it.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARM, J4 = "left", 3
NAMES = [f"openarm_{ARM}_joint{i}" for i in range(1, 8)]
ACTION = f"/{ARM}_joint_trajectory_controller/follow_joint_trajectory"
STATE = f"/{ARM}_joint_trajectory_controller/controller_state"
D = math.pi / 180
TARGET = 0.08                # rad, 4.6 deg: sagged it still rests well inside the range
MARGIN = 0.2 * D             # this far inside the limit counts as in range
MAX_TURN = 7 * D             # the clearance check covers 5 deg plus 2 deg
SPEED = 1.5 * D              # rad/s on average
LAG = 3 * D                  # measured and commanded angle may differ this much
OTHERS = 3 * D               # another joint moved this much: the arm touches something
OK, NO_STATE, REFUSED, DECLINED, FAILED = 0, 2, 3, 4, 5


def problem(q: Sequence[float], limits: Dict[str, Any], box: Sequence[Sequence[float]]) -> Optional[str]:
    """None: elbow in range. "": bend it. Text: why it may not be bent."""
    lim = limits[NAMES[J4]]
    if q[J4] >= lim[0] + MARGIN:
        return None
    lo, hi = box
    for i in range(7):
        if not lo[i] <= q[i] <= hi[i]:
            return (f"the arm does not hang freely: joint {i + 1} is at {q[i] / D:.1f} deg, expected "
                    f"{lo[i] / D:.0f} to {hi[i] / D:.0f} deg")
    return "" if 0 < TARGET - q[J4] <= MAX_TURN else "the elbow is too far from its usable range"


def path(ref: Sequence[float]) -> List[tuple]:
    """(time, angles, speeds): only the elbow moves, starting and ending at rest."""
    start = np.asarray(ref, float)
    turn = TARGET - start[J4]
    T = max(2.0, turn / SPEED)
    out = []
    for s in np.linspace(0, 1, 21)[1:]:
        q, v = start.copy(), np.zeros(7)
        q[J4] += turn * (10 * s**3 - 15 * s**4 + 6 * s**5)
        v[J4] = turn * 30 * s**2 * (1 - s)**2 / T
        out.append((T * s, q, v))
    return out


def run(arm: Any, limits: Dict[str, Any], box: Any, clear: Callable[[Any], Any], *, dry_run: bool = False,
        ask: Callable[[str], str] = input, log: Callable[[str], None] = print) -> int:
    """The whole decision, separate from ROS. Sends motion only after a typed GO."""
    def look() -> tuple:
        got = arm.read()
        if got is None:
            return None, NO_STATE, "no joint positions from the arm controller. Is the robot software running?"
        q, ref = got
        why = problem(q, limits, box)
        if why is None:
            return got, OK, ""
        if not why and max(abs(np.subtract(q, ref))) > LAG:
            why = "the arm is not where its controller holds it"
        if not why:
            report = clear([ref, path(ref)[-1][1]])
            why = "" if report.ok else report.reason
        return got, REFUSED if why else None, why

    got, code, why = look()
    if code == OK:
        log(f"The {ARM} elbow is at {got[0][J4] / D:.1f} deg, inside its usable range. Nothing to do.")
        return OK
    if code is not None:
        log(f"REFUSING to bend the elbow: {why}. Nothing was sent.")
        return code
    now = got[0][J4] / D
    log(f"The {ARM} elbow is at {now:.1f} deg. Its usable range starts at {limits[NAMES[J4]][0] / D:.1f} deg.")
    log(f"It will bend to {TARGET / D:.1f} deg in {path(got[1])[-1][0]:.0f} s. No other joint moves.")
    if dry_run:
        log("dry run: nothing was sent.")
        return OK
    log("The LEFT elbow will bend a little. E-stop in hand. Type GO and press Enter to start.")
    try:
        answer = ask("> ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().upper() != "GO":
        log("Not GO: nothing was sent.")
        return DECLINED
    got, code, why = look()                                  # the wait for GO can be long
    if code == OK:
        log("The elbow is inside its usable range now. Nothing was sent.")
        return OK
    if code is not None:
        log(f"REFUSING to bend the elbow: {why}. Nothing was sent.")
        return code
    start = np.asarray(got[0])

    def watch(q: Sequence[float]) -> str:
        moved = np.abs(np.asarray(q) - start)
        moved[J4] = 0
        if moved.max() > OTHERS:
            return f"joint {int(moved.argmax()) + 1} moved too. The arm may touch something"
        return "the elbow went too far" if q[J4] > TARGET + 2 * D else ""

    try:
        why = arm.move(path(got[1]), watch)
    except KeyboardInterrupt:
        arm.cancel()
        why = "interrupted"
    if why:
        log(f"STOPPED: {why}. The arm holds where it is.")
        return FAILED
    end = arm.read()
    if end is None or problem(end[0], limits, box) is not None:
        at = "unknown" if end is None else f"{end[0][J4] / D:.1f} deg"
        log(f"FAILED: the elbow did not reach its usable range (now {at}). The arm holds where it is.")
        return FAILED
    log(f"Done: the {ARM} elbow is at {end[0][J4] / D:.1f} deg.")
    return OK


class Arm:
    """The arm's trajectory controller."""

    def __init__(self) -> None:
        import rclpy
        from control_msgs.action import FollowJointTrajectory
        from control_msgs.msg import JointTrajectoryControllerState
        from rclpy.action import ActionClient

        self.rclpy, self.Action = rclpy, FollowJointTrajectory
        rclpy.init()
        self.node, self.msg, self.goal = rclpy.create_node("openarm_bend_elbow"), None, None
        self.node.create_subscription(JointTrajectoryControllerState, STATE, self._state, 10)
        self.client = ActionClient(self.node, FollowJointTrajectory, ACTION)

    def _state(self, m: Any) -> None:
        i = [list(m.joint_names).index(n) for n in NAMES]
        self.msg = ([m.feedback.positions[k] for k in i], [m.reference.positions[k] for k in i])

    def _spin(self, done: Callable[[], bool], timeout: float) -> bool:
        end = time.monotonic() + timeout
        while not done() and time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
        return done()

    def read(self) -> Optional[tuple]:
        """Newest measured and commanded angles."""
        self._spin(lambda: False, 0.3)                       # empty the queue first
        self.msg = None
        self._spin(lambda: self.msg is not None, 8.0)
        return self.msg

    def cancel(self) -> None:
        if self.goal is not None:
            f = self.goal.cancel_goal_async()
            self._spin(f.done, 2.0)

    def move(self, points: List[tuple], watch: Callable[[Sequence[float]], str]) -> str:
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint

        if not self._spin(self.client.server_is_ready, 8.0):
            return "the arm controller does not answer"
        g = self.Action.Goal()
        g.trajectory.joint_names = NAMES
        for t, q, v in points:
            g.trajectory.points.append(JointTrajectoryPoint(
                positions=[float(x) for x in q], velocities=[float(x) for x in v],
                time_from_start=Duration(sec=int(t), nanosec=int(t % 1 * 1e9))))
        f = self.client.send_goal_async(g)
        if not self._spin(f.done, 5.0):
            f.add_done_callback(lambda x: x.result().accepted and x.result().cancel_goal_async())
            self._spin(f.done, 2.0)
            return "the arm controller did not confirm the movement"
        self.goal = f.result()
        if not self.goal.accepted:
            return "the arm controller refused the movement"
        res = self.goal.get_result_async()
        end = time.monotonic() + points[-1][0] + 5
        while not res.done():
            self.msg = None
            fresh = self._spin(lambda: self.msg is not None or res.done(), 0.5)
            why = "no joint positions during the movement" if not fresh else watch(self.msg[0]) if self.msg else ""
            if not why and time.monotonic() > end:
                why = "the movement took too long"
            if why:
                self.cancel()
                return why
        r = res.result()
        if r.status != 4 or r.result.error_code != 0:        # 4 = succeeded
            return f"the arm controller ended the movement early ({r.result.error_string or r.status})"
        self._spin(lambda: False, 1.0)                       # settle
        return ""


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="check and show only, send nothing")
    a = ap.parse_args(argv)

    from pipeline import zero_guide
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.table_guard import LiveScene, check_trajectory

    scene, model = LiveScene().get(), ChainModel(BIMANUAL_URDF, arm=ARM)
    gravity = GravityModel(model=model)
    return run(Arm(), scene.joint_limits, zero_guide.start_box(zero_guide.load_model(ARM)),
               lambda qs: check_trajectory(scene, model, qs, gravity=gravity, name="elbow bend"), dry_run=a.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
