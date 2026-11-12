#!/usr/bin/env python3
"""OpenArm joint-zero audit: read-only, motors never enabled.

Sub-commands
------------
passive   Bring-up RUNNING. Listens to the CAN bus (no writes) and compares the
          raw Damiao motor positions with /joint_states. Answers "does the
          hardware interface add an offset or flip a sign?" and shows every
          motor's status (fault nibble, temperatures).

              python3 scripts/joint_audit.py passive --iface can0 --arm left --ros

limp      Bring-up STOPPED. Motors stay DISABLED (arm is limp, you move it by
          hand). Guided procedure: gravity settles for J1/J2, hand sweeps to the
          end-stops for J3-J7, directed moves for the sign check. Writes raw
          data + a report + a corrected URDF to outputs/joint_audit/<ts>/.
          With --publish it also publishes /joint_states so RViz mirrors the
          limp arm live (see --help for the RViz command).

              python3 scripts/joint_audit.py limp --iface can0 --arm left --publish

analyse   Re-run the analysis on a saved session (no hardware).

              python3 scripts/joint_audit.py analyse outputs/joint_audit/<ts>/session_left.json

mirror    Bring-up STOPPED. Only publish the limp arm(s) to /joint_states, so you
          can move a joint by hand and watch RViz follow. Ctrl-C to stop.

              python3 scripts/joint_audit.py mirror --arm both --urdf-note corrected

Safety
------
* limp/mirror refuse to start while a ros2_control_node is running: two
  masters on one bus is how motors get conflicting commands.
* The motors are never enabled. "Refresh" status requests are the only frames
  sent; they make a disabled Damiao motor report its state and do not move it.
* A limp arm FALLS. Start with the arm hanging, keep a hand on it when it is
  raised, and keep the table clear of the swing.

RViz for the live mirror (separate terminals, ROS sourced)::

    xacro $OPENARM_ROS2/openarm_description/assets/robot/openarm_v1.0/urdf/openarm_v10.urdf.xacro \\
        bimanual:=true ros2_control:=false > /tmp/openarm.urdf
    ros2 run robot_state_publisher robot_state_publisher \\
        --ros-args -p robot_description:="$(cat /tmp/openarm.urdf)"
    rviz2     # Fixed frame openarm_body_link0, add RobotModel + TF

To preview a correction before editing openarm_description, point
robot_state_publisher at ``outputs/joint_audit/<ts>/openarm_v10_bimanual.corrected.urdf``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import dm_can  # noqa: E402
from pipeline import joint_calib as jc  # noqa: E402
from pipeline.droop import BIMANUAL_URDF, ChainModel  # noqa: E402

OUT_ROOT = ROOT / "outputs" / "joint_audit"
DEFAULT_IFACE = {"left": "can0", "right": "can1"}   # verified 2026-11-01, see RECREATE.md


# ------------------------------------------------------------------ readers


class LimpReader:
    """Encoder positions of one arm with the motors DISABLED.

    Uses the vendor ``openarm_can`` binding when importable (same calls as the
    vendor calibration does before it enables anything), else a raw SocketCAN
    fallback that sends the Damiao refresh request (id 0x7FF, cmd 0xCC).
    """

    def __init__(self, iface: str) -> None:
        self.iface = iface
        self._oa = None
        self._sock = None
        try:
            import openarm_can as oa  # type: ignore

            arm = oa.OpenArm(iface, False)
            arm.init_arm_motors(
                [getattr(oa.MotorType, t) for t, _s, _r in dm_can.OPENARM_MOTORS[:7]],
                [s for _t, s, _r in dm_can.OPENARM_MOTORS[:7]],
                [r for _t, _s, r in dm_can.OPENARM_MOTORS[:7]],
            )
            arm.init_gripper_motor(oa.MotorType.DM4310, 0x08, 0x18)
            arm.set_callback_mode_all(oa.CallbackMode.STATE)
            self._oa = arm
            self.backend = "openarm_can"
        except ImportError:
            self._open_raw()
            self.backend = "raw-socketcan"

    def _open_raw(self) -> None:
        import socket

        s = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        s.bind((self.iface,))
        s.settimeout(0.01)
        self._sock = s
        self._latest: Dict[int, dm_can.Feedback] = {}

    def read(self) -> List[float]:
        """Seven joint positions (rad). Raises if any motor is silent."""
        if self._oa is not None:
            for _ in range(2):
                self._oa.refresh_all()
                time.sleep(0.004)
                self._oa.recv_all()
            return [float(m.get_position()) for m in self._oa.get_arm().get_motors()]
        import socket
        import struct

        table = dm_can.master_id_table()
        for _t, send, _r in dm_can.OPENARM_MOTORS[:7]:
            data = bytes([send & 0xFF, (send >> 8) & 0xFF, 0xCC, 0, 0, 0, 0, 0])
            self._sock.send(struct.pack("=IB3x8s", 0x7FF, 8, data))
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.02:
            try:
                frame = self._sock.recv(16)
            except socket.timeout:
                continue
            can_id, dlc, data = struct.unpack("=IB3x8s", frame)
            if can_id in table and dlc == 8:
                idx, mtype = table[can_id]
                fb = dm_can.decode_feedback(can_id, data, mtype)
                if fb is not None:
                    self._latest[idx] = fb
        missing = [i + 1 for i in range(7) if i not in self._latest]
        if missing:
            raise RuntimeError(f"{self.iface}: no reply from joints {missing}")
        return [self._latest[i].position for i in range(7)]

    def read_avg(self, seconds: float = 1.0, hz: float = 50.0) -> np.ndarray:
        rows = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            rows.append(self.read())
            time.sleep(1.0 / hz)
        return np.median(np.asarray(rows), axis=0)

    def close(self) -> None:
        try:
            if self._oa is not None:
                self._oa.disable_all()   # they are already disabled; belt and braces
                self._oa.recv_all()
        except Exception:  # noqa: BLE001
            pass
        if self._sock is not None:
            self._sock.close()


class JointStatePublisher:
    """Publishes the limp readings as /joint_states for RViz (optional)."""

    def __init__(self) -> None:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState

        if not rclpy.ok():
            rclpy.init()
        self._rclpy = rclpy
        self._JS = JointState
        self.node = Node("openarm_limp_mirror")
        self.pub = self.node.create_publisher(JointState, "/joint_states", 10)

    def publish(self, q_by_arm: Dict[str, Sequence[float]]) -> None:
        msg = self._JS()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        for arm, q in q_by_arm.items():
            for i, v in enumerate(q, start=1):
                msg.name.append(f"openarm_{arm}_joint{i}")
                msg.position.append(float(v))
            for fj in ("finger_joint1", "finger_joint2"):
                msg.name.append(f"openarm_{arm}_{fj}")
                msg.position.append(0.02)
        self.pub.publish(msg)

    def close(self) -> None:
        self.node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()


def bus_is_owned() -> bool:
    try:
        r = subprocess.run(["pgrep", "-f", "ros2_control_node"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def model_for(arm: str) -> ChainModel:
    return ChainModel(BIMANUAL_URDF, arm=arm)


# ------------------------------------------------------------------ passive


def cmd_passive(args) -> int:
    print(f"Listening on {args.iface} for {args.seconds:.1f} s (no frames are sent)...")
    snap = dm_can.sniff(args.iface, args.seconds)
    for line in snap.summary_lines():
        print(line)
    if snap.error:
        return 2
    if snap.frames == 0:
        print("\nBus is silent: nothing is polling the motors (bring-up not running?).")
        return 1
    if snap.faults():
        print("\nFAULTS: " + ", ".join(f"J{i + 1}: {n}" for i, n in snap.faults()))
    if not args.ros:
        return 0
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
    except ImportError:
        print("rclpy not importable: source ROS to compare with /joint_states")
        return 2
    rclpy.init()
    node = Node("openarm_joint_audit_passive")
    latest: Dict[str, float] = {}
    node.create_subscription(JointState, "/joint_states",
                             lambda m: latest.update(zip(m.name, m.position)), 10)
    t0 = time.time()
    names = [f"openarm_{args.arm}_joint{i}" for i in range(1, 8)]
    while time.time() - t0 < 5.0 and not all(n in latest for n in names):
        rclpy.spin_once(node, timeout_sec=0.1)
    snap2 = dm_can.sniff(args.iface, 0.5)
    node.destroy_node()
    rclpy.shutdown()
    js = [latest.get(n) for n in names]
    rows = dm_can.compare_with_joint_states(snap2.positions(), js)
    print(f"\nraw motor vs /joint_states ({args.arm} arm on {args.iface}):")
    bad = 0
    for r in rows:
        if "delta" not in r:
            print(f"  J{r['joint']}: missing (raw={r['raw']}, js={r['joint_state']})")
            bad += 1
            continue
        tag = "ok" if r["match"] else ("SIGN FLIP?" if r["sign_flip_suspect"] else "OFFSET")
        if not r["match"]:
            bad += 1
        print(f"  J{r['joint']}: raw {r['raw']:+.4f}  js {r['joint_state']:+.4f}  "
              f"delta {r['delta']:+.4f} rad ({math.degrees(r['delta']):+.2f} deg)  {tag}")
    if bad:
        print("\nThe hardware interface does not pass motor positions straight through, or the "
              "iface/arm pairing is wrong (can0 must be the LEFT arm).")
    else:
        print("\n/joint_states == raw motor position on every joint: any RViz mismatch is in the "
              "URDF / motor zeros, not in the hardware interface.")
    return 0 if not bad else 1


# ------------------------------------------------------------------ limp


def _ask(msg: str) -> str:
    try:
        return input(msg)
    except EOFError:
        return "q"


def _record_until_enter(reader: LimpReader, pub: Optional[JointStatePublisher], arm: str,
                        prompt: str, hz: float = 50.0) -> np.ndarray:
    rows: List[List[float]] = []
    stop = threading.Event()

    def wait():
        _ask(prompt)
        stop.set()

    th = threading.Thread(target=wait, daemon=True)
    th.start()
    while not stop.is_set():
        try:
            q = reader.read()
        except RuntimeError as exc:
            print(f"  read error: {exc}")
            time.sleep(0.2)
            continue
        rows.append(q)
        if pub is not None:
            pub.publish({arm: q})
        time.sleep(1.0 / hz)
    return np.asarray(rows)


ELBOW_STRAIGHT_DEG = 5.0   # gravity settles are only valid with a straight elbow

BANNER_GRAVITY = """
[1/3] GRAVITY CHECK (shoulder J1, J2) - about 1 minute
  What you do: four times, push the hanging arm a little in one direction and
  let go. The script watches the encoders: it notices the push, waits until the
  arm has stopped swinging on its own, records, and moves to the next direction.
  You never press Enter during this part.
  Before starting: let the arm hang, push the forearm so the ELBOW IS STRAIGHT,
  wrist roughly neutral. Keep the table out of the swing.
  PUSH AT THE ELBOW / UPPER ARM, NOT AT THE HAND: pushing the hand bends the
  elbow, and the geared elbow then stays bent, which ruins the measurement.
  A reading taken with the elbow bent more than 5 deg is refused and repeated.
"""

BANNER_STOPS = """
[2/3] END-STOPS (J3..J7, J2, J1) - about 5 minutes
  What you do: for each joint, press Enter, then move ONLY that joint by hand,
  slowly, until it stops by itself against its hard stop (do not force it). The
  script shows the live angle and finishes by itself once you have returned to
  the start and held still for ~1.5 s.
"""

BANNER_SIGNS = """
[3/3] DIRECTION CHECK - about 1 minute
  What you do: three short moves from hanging, each held still for a second.
  The script checks the encoder moves the way the robot model says it should.
"""


def _live(msg: str) -> None:
    sys.stdout.write("\r" + msg + " " * 6)
    sys.stdout.flush()


def wait_move_then_settle(reader, pub, arm, ref, *, idx=(0, 1), min_move_deg=5.0, still_deg=0.15,
                          settle_s=2.0, return_deg=8.0, timeout_s=90.0, hz=50.0, label=""):
    """Wait for a push (any joint in idx moves >= min_move_deg from ref), then for the arm
    to come to rest on its own near ref. Returns (median pose, peak displacement deg) or None.

    'Near ref' (within return_deg) rejects a recording taken while the arm is still
    being held out; 'still' means every joint in idx varied < still_deg over settle_s.
    """
    from collections import deque

    idx = list(idx)
    ref = np.asarray(ref, dtype=np.float64)
    buf: "deque[np.ndarray]" = deque(maxlen=max(5, int(settle_s * hz)))
    moved = False
    peak = np.zeros(len(idx))
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            q = np.asarray(reader.read(), dtype=np.float64)
        except RuntimeError as exc:
            _live(f"     {label} read error: {exc}")
            time.sleep(0.2)
            continue
        if pub is not None:
            pub.publish({arm: q})
        d = np.degrees(q[idx] - ref[idx])
        ang = "  ".join(f"J{k + 1} {math.degrees(q[k]):+7.2f}" for k in idx)
        if not moved:
            _live(f"     {label} waiting for the push ... {np.max(np.abs(d)):4.1f}/{min_move_deg:.0f} deg   {ang}")
            if np.max(np.abs(d)) >= min_move_deg:
                moved = True
                buf.clear()
            time.sleep(1.0 / hz)
            continue
        if np.max(np.abs(d)) > np.max(np.abs(peak)):
            peak = d.copy()
        buf.append(q)
        if len(buf) == buf.maxlen:
            arr = np.asarray(buf)
            span = float(np.max(np.degrees(np.ptp(arr[:, idx], axis=0))))
            away = float(np.max(np.abs(d)))
            # released means it swung back at least halfway on its own; a pose held
            # still while pushed out must never be recorded as the rest pose
            if away > min(return_deg, max(1.5, 0.5 * float(np.max(np.abs(peak))))):
                _live(f"     {label} let go of the arm ...  {ang}")
            else:
                _live(f"     {label} settling ... motion {span:4.2f} deg (need < {still_deg})   {ang}")
                if span < still_deg:
                    print()
                    return np.median(arr, axis=0), peak
        else:
            _live(f"     {label} moving ...  {ang}")
        time.sleep(1.0 / hz)
    print()
    return None


def record_sweep(reader, pub, arm, joint, *, both_sides=True, min_range_deg=30.0, min_one_side_deg=8.0,
                 return_deg=6.0, still_deg=0.3, still_s=1.5, timeout_s=120.0, hz=50.0, label=""):
    """Record a hand sweep of one joint; finishes by itself when the operator is back
    near the start and holding still after a sufficient excursion (or on timeout)."""
    k = joint - 1
    rows: List[List[float]] = []
    q0 = None
    t0 = time.monotonic()
    still_since = None
    while time.monotonic() - t0 < timeout_s:
        try:
            q = reader.read()
        except RuntimeError as exc:
            _live(f"     {label} read error: {exc}")
            time.sleep(0.2)
            continue
        rows.append(q)
        if pub is not None:
            pub.publish({arm: q})
        if q0 is None:
            q0 = q[k]
        S = np.asarray(rows)
        lo, hi = math.degrees(S[:, k].min()), math.degrees(S[:, k].max())
        cur = math.degrees(q[k])
        rng = hi - lo
        enough = rng >= (min_range_deg if both_sides else min_one_side_deg)
        back = abs(cur - math.degrees(q0)) <= return_deg
        recent = S[-int(still_s * hz):, k] if len(S) >= int(still_s * hz) else S[:, k]
        still = len(S) >= int(still_s * hz) and math.degrees(np.ptp(recent)) < still_deg
        state = ("done" if (enough and back and still) else "return to start and hold still" if enough
                 else "keep going to the stop" + (" (both sides)" if both_sides else ""))
        _live(f"     {label} now {cur:+7.1f} deg   range {lo:+7.1f} .. {hi:+7.1f}   -> {state}")
        if enough and back and still:
            print()
            return S
        time.sleep(1.0 / hz)
    print("\n     (timed out; keeping what was recorded)")
    return np.asarray(rows)


def wait_move_and_hold(reader, pub, arm, ref, k, *, min_move_deg=10.0, still_deg=0.3, hold_s=1.0,
                       timeout_s=60.0, hz=50.0, label=""):
    """Wait until joint k moved >= min_move_deg from ref and is held still for hold_s."""
    rows: List[np.ndarray] = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            q = np.asarray(reader.read(), dtype=np.float64)
        except RuntimeError:
            time.sleep(0.2)
            continue
        if pub is not None:
            pub.publish({arm: q})
        d = math.degrees(q[k] - ref[k])
        rows.append(q)
        n = int(hold_s * hz)
        if abs(d) >= min_move_deg and len(rows) >= n:
            win = np.asarray(rows[-n:])
            if math.degrees(np.ptp(win[:, k])) < still_deg:
                print()
                return np.median(win, axis=0)
            _live(f"     {label} moved {d:+6.1f} deg - hold it still ...")
        else:
            _live(f"     {label} moved {d:+6.1f} deg (need ~20-30)")
        time.sleep(1.0 / hz)
    print()
    return None


def cmd_limp(args) -> int:
    if bus_is_owned() and not args.force_bus:
        print("REFUSING: ros2_control_node is running and owns the CAN bus.\n"
              "Stop the bring-up first:  zsh scripts/teardown.sh")
        return 2
    arm = args.arm
    iface = args.iface or DEFAULT_IFACE[arm]
    model = model_for(arm)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out or OUT_ROOT / ts)
    out.mkdir(parents=True, exist_ok=True)

    print(f"=== limp joint audit: {arm} arm on {iface} ===")
    print("Motors stay DISABLED. The arm is limp: support it whenever it is not hanging.")
    reader = LimpReader(iface)
    print(f"reader: {reader.backend}")
    pub = JointStatePublisher() if args.publish else None
    session: Dict[str, object] = {"arm": arm, "iface": iface, "started": ts,
                                  "reader": reader.backend, "urdf": str(BIMANUAL_URDF)}
    try:
        q0 = reader.read_avg(0.5)
        print("current encoder (deg): " + "  ".join(f"J{i + 1} {math.degrees(v):+7.2f}"
                                               for i, v in enumerate(q0)))
        rest = jc.rest_pose(model)
        print("URDF rest pose  (deg): " + "  ".join(f"J{i + 1} {math.degrees(v):+7.2f}"
                                               for i, v in enumerate(rest)))

        session["initial"] = q0.tolist()
        # 1) gravity settles -------------------------------------------------
        if "gravity" in args.steps:
            fwd = jc.expected_sign(model, 1, rest)     # sign of dJ1 for "forward"
            out_s = jc.expected_sign(model, 2, rest)   # sign of dJ2 for "outward"
            steps = [("FRONT", 0, -fwd), ("BEHIND", 0, fwd), ("OUTSIDE", 1, -out_s), ("INSIDE", 1, out_s)]
            print(BANNER_GRAVITY)
            _ask("  Arm hanging, elbow pushed straight? Press Enter to begin. ")
            settles, pushes = [], []
            ref = reader.read_avg(0.5)
            for name, k, release_sign in steps:
                print(f"\n  >> Push the arm at the ELBOW towards the {name} (~10 cm), then LET GO completely.")
                res = None
                for _attempt in range(4):
                    res = wait_move_then_settle(reader, pub, arm, ref, idx=(0, 1), min_move_deg=5.0,
                                                label=f"[{name:7s}]")
                    if res is None:
                        break
                    if abs(math.degrees(res[0][3])) <= ELBOW_STRAIGHT_DEG:
                        break
                    print(f"     NOT recorded: elbow is bent {math.degrees(res[0][3]):+.0f} deg. Push the forearm "
                          "down until the elbow is straight, then push again at the ELBOW.")
                    ref = res[0]
                    res = None
                if res is None:
                    print("     (skipped; press Ctrl-C to stop the audit)")
                    continue
                q, peak = res
                settles.append(q.tolist())
                pushes.append({"step": name, "peak_deg": [round(float(v), 2) for v in peak]})
                print(f"     recorded: J1 {math.degrees(q[0]):+.2f} deg  J2 {math.degrees(q[1]):+.2f} deg  "
                      f"(J4 elbow {math.degrees(q[3]):+.1f} deg)")
                # the push direction tells us the sign too: released FROM the front means it
                # swung back from a forward displacement
                if abs(peak[k]) > 3.0 and math.copysign(1.0, peak[k]) != -release_sign:
                    print(f"     NOTE: the push moved J{k + 1} by {peak[k]:+.1f} deg, the opposite of what the URDF "
                          f"predicts for '{name}'. Either the push was in another direction or J{k + 1}'s sign is wrong.")
                ref = q
            session["gravity_settles"] = settles
            session["gravity_pushes"] = pushes

        # 2) sweeps --------------------------------------------------------------
        if "stops" in args.steps:
            sweeps: Dict[str, list] = {}
            print(BANNER_STOPS)
            plan = {
                3: ("J3 upper-arm TWIST", "hold the upper arm, rotate it about its own long axis to one stop, "
                    "then the other stop, then back to the middle", True),
                5: ("J5 forearm TWIST", "rotate the forearm about its own long axis to both stops, back to middle", True),
                6: ("J6 wrist TILT", "tilt the hand to both stops, back to middle", True),
                7: ("J7 wrist TURN", "turn the hand to both stops, back to middle", True),
                4: ("J4 ELBOW", "straighten the elbow hard against its stop, bend to ~90 deg, straighten again", False),
                2: ("J2 shoulder ROLL", "press the arm INWARD against the body-side stop, then let it hang", False),
                1: ("J1 shoulder PITCH", "swing the arm BACKWARD until it stops, then let it hang", False),
            }
            for j in args.joints:
                if j not in plan:
                    continue
                title, how, both = plan[j]
                print(f"\n  >> {title}: {how}.")
                if _ask("     Enter when ready (s = skip this joint): ").strip().lower() == "s":
                    continue
                S = record_sweep(reader, pub, arm, j, both_sides=both, label=f"[J{j}]")
                if len(S) < 5:
                    print("     too few samples, skipped")
                    continue
                sweeps[str(j)] = S.tolist()
                k = j - 1
                print(f"     recorded J{j}: {math.degrees(S[:, k].min()):+.1f} .. {math.degrees(S[:, k].max()):+.1f} deg")
            session["sweeps"] = sweeps

        # 3) directed moves (sign) ---------------------------------------------------
        if "signs" in args.steps:
            directed: Dict[str, dict] = {}
            print(BANNER_SIGNS)
            for j in (1, 2, 4):
                print(f"\n  >> From hanging: {jc.directed_label(model, j)} by ~20-30 deg and HOLD it still there.")
                if _ask("     Enter when the arm is hanging still (s = skip): ").strip().lower() == "s":
                    continue
                a = reader.read_avg(0.5)
                b = wait_move_and_hold(reader, pub, arm, a, j - 1, label=f"[J{j}]")
                if b is None:
                    print("     (timed out - skipped)")
                    continue
                directed[str(j)] = {"start": a.tolist(), "end": b.tolist(), "q_ref": a.tolist()}
                print(f"     J{j} changed {math.degrees(b[j - 1] - a[j - 1]):+.1f} deg. Lower the arm gently.")
                time.sleep(2.0)
            session["directed"] = directed
    except KeyboardInterrupt:
        print("\nstopped by operator; analysing what was recorded")
    finally:
        reader.close()
        if pub is not None:
            pub.close()

    if args.merge:
        prev = json.loads(Path(args.merge).read_text())
        for key in ("gravity_settles", "gravity_pushes", "sweeps", "directed"):
            if not session.get(key) and prev.get(key):
                session[key] = prev[key]
        session["merged_from"] = str(args.merge)
    path = out / f"session_{arm}.json"
    path.write_text(json.dumps(session, indent=1))
    print(f"\nraw data: {path}")
    return _analyse_and_write(session, out)


def _analyse_and_write(session: Dict, out: Path) -> int:
    arm = session["arm"]
    model = model_for(arm)
    result = jc.analyse(model, session)
    (out / f"report_{arm}.json").write_text(json.dumps(result, indent=1))
    md = jc.render_report(result)
    (out / f"report_{arm}.md").write_text(md)
    if result["urdf_corrections"]:
        src = Path(session.get("urdf") or BIMANUAL_URDF)
        if not src.is_file():
            src = BIMANUAL_URDF
        corrected = out / "openarm_v10_bimanual.corrected.urdf"
        base = corrected.read_text() if corrected.is_file() else src.read_text()
        corrected.write_text(jc.patch_urdf_text(base, result["urdf_corrections"]))
        print(f"corrected URDF (preview in RViz before editing openarm_description): {corrected}")
    print()
    print(md)
    return 0 if result["overall"] in ("OK",) else 1


def cmd_analyse(args) -> int:
    session = json.loads(Path(args.session).read_text())
    return _analyse_and_write(session, Path(args.session).parent)


def cmd_mirror(args) -> int:
    if bus_is_owned() and not args.force_bus:
        print("REFUSING: ros2_control_node is running and owns the CAN bus.")
        return 2
    arms = ["left", "right"] if args.arm == "both" else [args.arm]
    readers = {a: LimpReader(DEFAULT_IFACE[a]) for a in arms}
    pub = JointStatePublisher()
    print("Publishing limp arm(s) to /joint_states. Move a joint by hand; RViz must follow "
          "in the same direction by the same amount. Ctrl-C to stop.")
    try:
        t_print = 0.0
        while True:
            q = {}
            for a, r in readers.items():
                try:
                    q[a] = r.read()
                except RuntimeError as exc:
                    print(f"  {a}: {exc}")
            if q:
                pub.publish(q)
            if time.monotonic() - t_print > 1.0:
                t_print = time.monotonic()
                for a, v in q.items():
                    print(f"  {a}: " + " ".join(f"{math.degrees(x):+7.1f}" for x in v), flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        for r in readers.values():
            r.close()
        pub.close()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("passive", help="listen-only motor status + raw vs /joint_states")
    p.add_argument("--iface", default="can0")
    p.add_argument("--arm", choices=["left", "right"], default="left")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--ros", action="store_true", help="also compare with /joint_states")
    p.set_defaults(fn=cmd_passive)

    p = sub.add_parser("limp", help="guided limp-arm audit (bring-up stopped)")
    p.add_argument("--arm", choices=["left", "right"], default="left")
    p.add_argument("--iface", default=None, help="default: can0 for left, can1 for right")
    p.add_argument("--joints", type=int, nargs="+", default=[3, 5, 6, 7, 4, 2, 1])
    p.add_argument("--steps", nargs="+", choices=["gravity", "stops", "signs"],
                   default=["gravity", "stops", "signs"], help="which parts to run [all]")
    p.add_argument("--merge", default=None,
                   help="earlier session_<arm>.json: keep its parts that this run does not redo")
    p.add_argument("--publish", action="store_true", help="mirror to /joint_states for RViz")
    p.add_argument("--out", default=None)
    p.add_argument("--force-bus", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_limp)

    p = sub.add_parser("analyse", help="re-analyse a saved session")
    p.add_argument("session")
    p.set_defaults(fn=cmd_analyse)

    p = sub.add_parser("mirror", help="publish limp arm(s) for RViz only")
    p.add_argument("--arm", choices=["left", "right", "both"], default="both")
    p.add_argument("--force-bus", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_mirror)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
