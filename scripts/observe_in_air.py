#!/usr/bin/env python3
"""Studio worker for one supervised measurement. No standalone GO, stored plans, gripper or pickup actions."""
from __future__ import annotations

import json
import os
import secrets
import select
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import air_observation as obs, air_path as air, air_visibility, desk_verification, scene_guard
from pipeline.air_collision import packages, paired
from pipeline.arm_release import raised
from pipeline.supervised_goal import FD
from pipeline.table_guard import GuardError, StaticScene
from scripts import preflight, verify_desk

CHECKER = ROOT / "build/air/guide_check"
LIVE = Path(os.environ.get("OPENARM_STUDIO_LIVE", "/dev/shm/openarm_studio"))


def say_raised():
    """Tell Studio what the live joints say. It may have been restarted since the arm went up."""
    print("AIR_RAISED", flush=True)


def trajectory(leg):
    """Sample the checked quintic exactly, including velocities and accelerations for controller interpolation."""
    from builtin_interfaces.msg import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    traj = JointTrajectory(joint_names=list(air.LEFT_JOINTS))
    n = len(leg.q)-1
    delta, period = leg.q[-1]-leg.q[0], n*leg.dt
    for i, q in enumerate(leg.q):
        t = i/n
        v = delta * (30*t**2*(1-t)**2/period)
        a = delta * (60*t*(1-t)*(1-2*t)/period**2)
        sec, ns = divmod(round(i * leg.dt * 1e9), 10**9)
        traj.points.append(JointTrajectoryPoint(positions=q.tolist(), velocities=v.tolist(),
                                                accelerations=a.tolist(), time_from_start=Duration(sec=sec, nanosec=ns)))
    return traj


def pair(controllers, js, names):
    """Extract simultaneous references, output, feedback and per-jaw travel. Reject partial data."""
    positions = dict(zip(js.name, js.position))
    arms = []
    for side in ("left", "right"):
        msg = controllers[side]
        def vector(field):
            p = dict(zip(msg.joint_names, getattr(msg, field).positions))
            return np.array([p[j] for j in names[side]["joints"]])
        held, measured = vector("reference"), vector("feedback")
        if not np.allclose(held, vector("output"), rtol=0, atol=1e-7):
            raise GuardError("Controller output and reference disagree")
        if not np.allclose(measured, [positions[j] for j in names[side]["joints"]], rtol=0, atol=obs.STILL_RAD):
            raise GuardError("Feedback and joint states disagree")
        arms.extend((measured, held))
    return air.Posture(*arms, *(2000*positions[names[a]["gripper_joint"]] for a in ("left", "right")))


def saved_desk(expected):
    """The one-time desk setup, checked again here. The height reference of the run: every live desk check still runs."""
    from studio.desk_session import DeskSession
    try:
        session = DeskSession()
        session.verified_profile()               # the file first: a missing setup needs no camera to say so
        try:
            now = verify_desk.controls()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise GuardError(f"Camera settings cannot be checked against the desk setup: {exc}") from exc
        profile = session.verified_profile(now)
    except desk_verification.DeskError as exc:
        raise GuardError(f"Desk setup: {exc}. Press Initialize desk in Studio once") from exc
    if (profile["calibration_sha256"], profile["model_sha256"]) != (expected.calib_sha256, expected.model_sha256):
        raise GuardError("Desk setup belongs to another camera calibration. Press Reinitialize desk in Studio")
    return profile


class StudioStation:
    def __init__(self, executor):
        from control_msgs.msg import JointTrajectoryControllerState
        from sensor_msgs.msg import JointState
        from pipeline.moveit_client import ARM_GROUPS

        self.names = ARM_GROUPS
        self.scene_watch = scene_guard.SceneWatch()
        self.low_desk = None
        self._low_seq = None
        self.saved_desk = saved_desk(self.scene_watch.expected)
        self.executor = executor
        self.session = desk_verification.Session(expected=self.scene_watch.expected)
        self.parent = os.getppid()
        self.out = ROOT / "outputs/air_observations" / str(time.time_ns())
        self.out.mkdir(parents=True)
        print(f"Measurement record {self.out.name}", flush=True)
        self.controllers, self.js, self.last = {}, None, None
        for side in ("left", "right"):
            executor.client.create_subscription(JointTrajectoryControllerState,
                f"/{side}_joint_trajectory_controller/controller_state",
                lambda m, s=side: self.controllers.update({s: m}), 1)
        executor.client.create_subscription(JointState, "/joint_states", lambda m: setattr(self, "js", m), 1)
        self.done = threading.Event()
        threading.Thread(target=self.depth, daemon=True).start()

    def depth(self):
        while not self.done.is_set():
            (LIVE / "want_depth").touch()
            self.done.wait(.5)

    def stopped(self):
        return self.done.is_set() or self.parent == 1 or os.getppid() != self.parent

    def record(self, data):
        temp = self.out / "observation.tmp"
        temp.write_text(json.dumps(dict(data, saved_ns=time.time_ns()), allow_nan=False, indent=2))
        temp.replace(self.out / "observation.json")

    def watched(self, work, paused=False):
        """Run something slow and keep looking for Stop and at the low desk meanwhile, about five times a second.

        ``paused``: the camera worker sends no live picture while it takes the remote capture. Every picture that does
        arrive is checked, and afterwards a new one must confirm the desk before anything continues.
        """
        box = {}

        def run():
            try:
                box["value"] = work()
            except BaseException as exc:  # noqa: BLE001 - raised again below, in the thread that runs the check
                box["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            while True:
                thread.join(.2)
                over = not thread.is_alive()
                if self.stopped():
                    raise GuardError("Stopped")
                if getattr(self, "low_desk", None) is not None:
                    if paused:
                        self.look()
                    else:
                        self.check_scene()
                if over:
                    break
            if "error" in box:
                raise box["error"]
            if paused and self.low_desk is not None:
                since, deadline = time.time_ns(), time.monotonic() + 10
                while not self.look(since):
                    if self.stopped():
                        raise GuardError("Stopped")
                    if time.monotonic() > deadline:
                        raise GuardError("No live camera picture after the remote capture")
                    time.sleep(.1)
        except BaseException:
            self.done.set()                     # the run is over, so the work left behind ends as well
            raise
        return box["value"]

    def look(self, after_ns=0):
        """Check a new live picture if there is one. False when there is none."""
        item = self.scene_watch.read(LIVE / "scene.npz", after_ns)
        if item is None:
            return False
        self.check_low(item[2])
        return True

    def view(self):
        """The head camera and the shape of the arm the robot software runs with."""
        return self.scene_watch.expected, air_visibility.arm_shape(packages(installed=True))

    def frames(self):
        return self.watched(self._frames)

    def _frames(self):
        return [dict(row["B"], **{k: v for k, v in row.items() if k != "B"})
                for row in verify_desk.capture(self.session, {"B": self.scene_watch.expected.T_body_cam}, (450, 0))]

    def target(self, desk_mm):
        return self.watched(lambda: self._target(desk_mm), paused=True)

    def _target(self, desk_mm):
        from pipeline.perception_client import warm_capture_detail
        from pipeline.calib import load_capture_depth
        start = time.time()
        payload = warm_capture_detail("remote control.", n=1, seg_once=True)
        if not start < payload["frame_ts"] <= time.time():
            raise GuardError("Stale remote capture")
        run, = map(Path, payload["run_dirs"])
        depth, params = load_capture_depth(run)
        scene_guard.verify_capture_params(params, self.scene_watch.expected)
        p = np.asarray(params["P1"]).reshape(3, 4)
        plane = desk_verification.measure(depth, p, self.scene_watch.expected.T_body_cam)
        if abs(plane["table_mm"]-desk_mm) > obs.DESK_DRIFT_MM or not np.allclose(p, self.session.settings[2]):
            raise GuardError("Target and desk captures disagree")
        if getattr(self, "low_desk", None) is not None:
            desk_verification.check_low_frame(plane, self.low_desk)
        return air.from_capture(run, desk_mm)

    def collisions(self, scene, rows):
        return paired(scene, rows, workspace=None, installed=True, checker=CHECKER, stopped=self.stopped)

    def require_low_desk(self, low):
        """Arm the confirmed low-desk window for every later live camera check."""
        self.low_desk = low
        self._low_seq = None

    def check_scene(self):
        """Scene freshness/identity, plus measured low-desk height when armed."""
        meta = self.scene_watch.check(LIVE / "scene.npz")
        self.check_low(meta)
        return meta

    def check_low(self, meta):
        low = getattr(self, "low_desk", None)
        if low is not None and meta.get("frame_seq") != getattr(self, "_low_seq", None):
            try:
                measured = desk_verification.measure(
                    self.scene_watch.last_depth, self.scene_watch.last_p1,
                    self.scene_watch.expected.T_body_cam)
            except (TypeError, ValueError) as exc:
                raise GuardError(f"Desk height check failed: {exc}") from exc
            desk_verification.check_low_frame(measured, low)
            self._low_seq = meta.get("frame_seq")

    def raised(self):
        say_raised()

    def ask(self, stage, text, details):
        token = secrets.token_hex(16)
        print("AIR " + json.dumps(dict(stage=stage, text=text, token=token, **details), allow_nan=False), flush=True)
        deadline = time.monotonic() + 120
        while True:
            if self.stopped():
                raise GuardError("Studio disconnected")
            # Keep checking the live camera while waiting for the operator, not only
            # during a leg; the 120 s answer limit is unchanged.
            self.check_scene()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GuardError("Observation timed out")
            if select.select([sys.stdin], [], [], min(0.2, remaining))[0]:
                break
        answer = json.loads(sys.stdin.readline())
        if answer.get("token") != token or self.stopped():
            raise GuardError("Expired observation prompt")
        return answer["data"]

    def posture(self, any_width=False):
        """A half-second stationary window, after settling. No reuse of a cached reading."""
        def stamp(msg):
            return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        start, samples, last = time.time(), [], 0
        while time.time() - start < 4:
            self.executor._rclpy.spin_once(self.executor.client, timeout_sec=.05)
            if self.stopped():
                raise GuardError("Studio disconnected")
            self.check_scene()
            if len(self.controllers) != 2 or self.js is None:
                continue
            stamps = [stamp(m) for m in [*self.controllers.values(), self.js]]
            if min(stamps) < max(start+.6, last+.03) or max(stamps)-min(stamps) > .05:
                continue
            if not 0 <= time.time()-min(stamps) <= .15:
                raise GuardError("Stale joint feedback")
            last = max(stamps)
            p = pair(self.controllers, self.js, self.names)
            p.validate(StaticScene.load(), **({"any_width": True} if any_width else {}))
            samples.append((last, p))
            if len(samples) >= 5 and last-samples[0][0] >= .5:
                for _, previous in samples:
                    obs.unchanged(previous, p, previous.held, previous.left)
                self.last = p
                return p
        raise GuardError("No simultaneous resting feedback from both arms")

    def fresh(self):
        """All joint positions now. Refuses missing or old messages from the joints and both arm controllers."""
        if set(self.controllers) != {"left", "right"} or self.js is None:
            raise GuardError("Missing joint feedback")
        # These subscriptions run on the executor's spin loop during the leg.
        for msg in [self.js, *self.controllers.values()]:
            if not 0 <= time.time() - (msg.header.stamp.sec + msg.header.stamp.nanosec/1e9) <= .5:
                raise GuardError("Lost joint updates")
        return dict(zip(self.js.name, self.js.position))

    def arm_still(self, side, pos, q, held):
        """An arm that nobody commands: measured where it was, and its controller still holds the same point."""
        joints, msg = self.names[side]["joints"], self.controllers[side]
        values = [dict(zip(msg.joint_names, x.positions)) for x in (msg.feedback, msg.reference, msg.output)]
        measured, ref, output = ([v[j] for j in joints] for v in values)
        if (not np.allclose(q, [pos[j] for j in joints], atol=obs.STILL_RAD, rtol=0) or
                not np.allclose(q, measured, atol=obs.STILL_RAD, rtol=0) or
                not np.allclose(held, ref, atol=1e-7, rtol=0) or
                not np.allclose(held, output, atol=1e-7, rtol=0)):
            raise GuardError(f"{side.capitalize()} arm moved")

    def monitor(self):
        if self.stopped():
            raise GuardError("Studio disconnected")
        self.check_scene()
        pos = self.fresh()
        self.arm_still("right", pos, self.last.right, self.last.right_held)
        for side, width in (("left", self.last.jaw_mm), ("right", self.last.right_jaw_mm)):
            if not abs(2000 * pos[self.names[side]["gripper_joint"]] - width) <= 1:
                raise GuardError("Jaw opening changed")
        q = np.array([pos[j] for j in self.names["left"]["joints"]])
        if not np.all((q >= self.lo) & (q <= self.hi)):
            raise GuardError("Feedback outside usable range")

    def follow(self, leg):
        from pipeline.curobo_reach import CUROBO_HOME
        from pipeline.hand_correction import CORRECTED, require_whole

        if os.environ.get("OPENARM_NO_MOTION") or require_whole(curobo=CUROBO_HOME) != CORRECTED:
            raise GuardError("No motion or mismatched models")
        self.lo, self.hi = air.unfold.arm_model().joint_limits()
        limits = StaticScene.load().joint_limits
        for i, j in enumerate(air.LEFT_JOINTS):
            lo, hi = limits.get(j, (None, None))
            if lo is not None:
                self.lo[i] = max(lo, self.lo[i])
            if hi is not None:
                self.hi[i] = min(hi, self.hi[i])

        def identical(name, joined):
            if (name != leg.name or list(joined.joint_names) != list(air.LEFT_JOINTS) or
                    len(joined.points) != len(leg.q) or
                    not np.allclose([p.positions for p in joined.points], leg.q, rtol=0, atol=1e-9)):
                raise GuardError("Held-command join differs from checked path")

        def ready():
            initial = self.last
            obs.unchanged(initial, self.posture(), leg.q[0], initial.left)
            self.monitor()

        self.executor.validator = identical
        self.executor._execute(leg.name, True, trajectory(leg), "", timeout_s=60, before_send=ready, monitor=self.monitor)


def main():
    supervised(obs.observe)


def supervised(job, station=None):
    """Run one job behind every start check. The other Studio workers with this protocol come through here as well."""
    if (os.environ.get("OPENARM_NO_MOTION") or FD not in os.environ or len(sys.argv) != 1 or
            not stat.S_ISFIFO(os.fstat(sys.stdin.fileno()).st_mode) or
            not stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode)):
        raise GuardError("Only available in supervised Studio")
    parent = Path("/proc") / str(os.getppid())
    args = (parent / "cmdline").read_bytes().split(b"\0")
    if b"studio.app" not in args and not any(x.endswith(b"studio/app.py") for x in args):
        raise GuardError("Studio must own the Stop connection")
    if not CHECKER.is_file() or CHECKER.stat().st_mtime < (ROOT / "scripts/zero_clearance/check.cpp").stat().st_mtime:
        raise GuardError("Need a current two-arm collision checker")
    preflight.check_can()
    pos = preflight.check_joint_states()
    if "left" in raised(pos):                    # Studio may have been restarted since: a refusal below must know it
        say_raised()
    for side in ("left", "right"):
        preflight.check_joint_limits(pos, side)
    preflight.check_robot_model()
    preflight.check_hand_correction()
    preflight.check_ros_nodes(True)
    preflight.check_hand_eye()
    preflight.check_collision_world()
    if preflight.FAIL:
        raise GuardError("Preflight refused. " + preflight.FAIL[0])
    from pipeline.autonomy import MoveItExecutor
    executor = MoveItExecutor(arm="left", velocity_scale=air.SPEED, acceleration_scale=air.SPEED)
    try:
        station = (station or StudioStation)(executor)
        result = job(station)
        station.done.set()
        print("AIR_END " + result["result"], flush=True)
    finally:
        executor.shutdown()


def run(entry):
    try:
        entry()
    except Exception as exc:
        print(f"STOP: {exc}. Do not move the desk while the motors are on. Pickup remains locked.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    run(main)
