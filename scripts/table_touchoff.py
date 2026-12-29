#!/usr/bin/env python3
"""Supervised table touch-off: the table plane in the ROBOT frame from 4 slow closed-fingertip touches.

    # offline: plan + check the 4 points (IK, normal branch, guard on the path to each hover, zone, force/mm)
    python3 scripts/table_touchoff.py --plan --camera-session docs/pick_place_trials/<batch>
    # offline dry run of the whole session on a simulated arm (true table offset, noise, faults)
    python3 scripts/table_touchoff.py --simulate --camera-session docs/pick_place_trials/<batch> --sim-offset-mm 2.0
    # LIVE (user present at the e-stop, bringup running): touches only, left arm, stock zone, 1 mm/s
    python3 scripts/table_touchoff.py --execute --user-present --camera-session <batch> --plan-file <plan.json>

Touch-off motions only: no grasp, pick, push or nudge. Outputs (``outputs/touchoff/<ts>/``): plan.json,
touches.json, result.json; on a valid result ``config/table_touchoff.json`` (the fixed plane, used by
``pipeline.touchoff.session_check``). See ``pipeline/touchoff.py`` for the loop and abort rules.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import touchoff as TO  # noqa: E402


def camera_table(batch: Path) -> Dict[str, Any]:
    """The camera's table for the session: the batch's session table init (median of 5 frames)."""
    s = json.loads((Path(batch) / "session.json").read_text())
    rec = json.loads(next(Path(batch).glob("T01.json")).read_text()) if list(Path(batch).glob("T01.json")) else {}
    ti = ((rec.get("table") or {}).get("init")) or {}
    top = ti.get("top_z") or s.get("server_init", {}).get("top_z")
    if top is None:
        raise SystemExit(f"no camera table in {batch}")
    return {"top_z": float(top), "plane": ti.get("plane"), "tilt_deg": ti.get("tilt_deg"),
            "spread_mm": ti.get("spread_mm"), "source": str(batch), "captures": s.get("init_captures")}


def models(top_z: float):
    from dataclasses import replace

    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.table_guard import Box, LiveScene, resolve_scene
    from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

    gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm="left"))
    base = resolve_scene(LiveScene().get())
    tb = base.table
    scene = replace(base, table=Box(tb.id, (tb.center[0], tb.center[1], tb.center[2] + top_z - tb.top_z), tb.size))
    q_home = home_joints(ChainModel(BIMANUAL_URDF, arm="left"), DEFAULT_HOME_XYZ)
    return gm, scene, np.asarray(q_home, dtype=np.float64)


def surface_check(batch: Path, points_xy) -> List[Dict[str, Any]]:
    """Each point in the session's last init image: grey level (white desk vs black mat) and the segment under it."""
    import cv2

    from pipeline import calib as calib_mod
    from pipeline.obstacles import load_T_body_cam

    s = json.loads((Path(batch) / "session.json").read_text())
    r = ROOT / "outputs" / "grasp_runs" / s["init_captures"][-1]
    L = cv2.imread(str(r / "left.png"), 0)
    seg = np.load(r / "sam2" / "segmap.npy")
    labels = json.loads((r / "meta.json").read_text()).get("labels", [])
    K = calib_mod.get_rectified_K(json.loads((r / "params.json").read_text()))
    T = load_T_body_cam(None)
    Tci = np.linalg.inv(T)
    top = camera_table(batch)["top_z"]
    out = []
    for x, y in points_xy:
        pc = Tci[:3, :3] @ np.array([x, y, top]) + Tci[:3, 3]
        u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        ui, vi = int(round(u)), int(round(v))
        inside = 0 <= ui < L.shape[1] and 0 <= vi < L.shape[0]
        patch = L[max(0, vi - 6):vi + 7, max(0, ui - 6):ui + 7] if inside else None
        sid = int(seg[vi, ui]) if inside else 0
        # anything segmented within 60 mm of the point (hand body clearance)
        near = []
        if inside:
            rr = 0.06 * K[0, 0] / pc[2]
            win = seg[max(0, int(vi - rr)):int(vi + rr) + 1, max(0, int(ui - rr)):int(ui + rr) + 1]
            near = sorted({labels[i - 1] for i in np.unique(win) if 0 < i <= len(labels)})
        out.append({"xy": [x, y], "pixel": [round(u, 1), round(v, 1)], "in_image": inside,
                    "grey": None if patch is None else round(float(patch.mean()), 1),
                    "on": labels[sid - 1] if 0 < sid <= len(labels) else "desk",
                    "objects_within_60mm": near})
    return out


def do_plan(args, out: Path) -> Dict[str, Any]:
    cam = camera_table(Path(args.camera_session))
    gm, scene, q_home = models(cam["top_z"])
    pts = [tuple(map(float, p.split(","))) for p in args.points.split(";")] if args.points else TO.DEFAULT_POINTS_XY
    plans = TO.plan_points(gm, scene, cam["top_z"], q_home, pts)
    surf = surface_check(Path(args.camera_session), pts)
    rec = {"camera_table": cam, "points": [p.to_dict() for p in plans], "surface": surf,
           "params": {k: getattr(TO, k) for k in ("HOVER_ABOVE_M", "SEARCH_BELOW_M", "STEP_M", "STEP_S", "CONTACT_MM",
                                                  "ABORT_PRESS_MM", "ABORT_HIGH_MM", "ABORT_LATERAL_MM",
                                                  "ABORT_BASELINE_MM", "MAX_PLANE_RESIDUAL_MM", "SESSION_CHECK_MM")},
           "ok": all(p.ok for p in plans)}
    (out / "plan.json").write_text(json.dumps(rec, indent=1, default=str))
    (out / "plan_q.json").write_text(json.dumps([{"xy": p.xy, "q_high_hover": p.q_high_hover, "q_hover": p.q_hover,
                                                  "steps_q": p.steps_q,
                                                  "steps_tip_z": p.steps_tip_z, "yaw_deg": p.yaw_deg} for p in plans]))
    return {"rec": rec, "plans": plans, "cam": cam, "gm": gm}


def finish(results, cam, out: Path, write_fixed: bool) -> Dict[str, Any]:
    good = [r for r in results if r.ok]
    res: Dict[str, Any] = {"touches": [r.to_dict() for r in results], "camera_table": cam}
    if len(good) < 4:
        res.update(ok=False, reason=f"{len(good)}/4 touches succeeded: no plane saved")
    else:
        plane = TO.fit_plane([(r.xy[0], r.xy[1], r.table_z) for r in good])
        pts = [r.xy for r in good]
        res.update(plane=plane, camera_vs_robot=TO.camera_vs_robot(cam, plane, pts))
        if plane["max_residual_mm"] > TO.MAX_PLANE_RESIDUAL_MM:
            res.update(ok=False, reason=f"touches not on one plane ({plane['max_residual_mm']} mm > "
                                        f"{TO.MAX_PLANE_RESIDUAL_MM}): not saved")
        else:
            res["ok"] = True
            fixed = {"plane": plane, "points_xy": pts, "measured_at": datetime.now().isoformat(timespec="seconds"),
                     "method": "closed-fingertip touch-off, left arm, 1 mm steps", "camera_table_then": cam}
            res["session_check_now"] = TO.session_check(cam, fixed)
            if write_fixed:
                TO.FIXED_PLANE_PATH.parent.mkdir(parents=True, exist_ok=True)
                TO.FIXED_PLANE_PATH.write_text(json.dumps(fixed, indent=1))
                res["saved"] = str(TO.FIXED_PLANE_PATH)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return res


class LiveArm:
    """The real left arm: hovers through MoveIt + the trajectory guard, 1 mm steps as direct, slow
    FollowJointTrajectory goals; reads settled joint states (median) and, passively, joint torques on CAN."""

    def __init__(self, gm: Any, scene: Any, log=print) -> None:
        import rclpy
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from sensor_msgs.msg import JointState

        from pipeline.autonomy import MoveItExecutor
        from pipeline.table_guard import TrajectoryGuard

        self.gm, self.log = gm, log
        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.node = Node("table_touchoff")
        self.names = [f"openarm_left_joint{i}" for i in range(1, 8)]
        self.q: Dict[str, float] = {}
        self.stamp = 0.0
        self.node.create_subscription(JointState, "/joint_states", self._js, 10)
        self.fjt = ActionClient(self.node, FollowJointTrajectory, "/left_joint_trajectory_controller/follow_joint_trajectory")
        if not self.fjt.wait_for_server(timeout_sec=10.0):
            raise SystemExit("REFUSING: left joint trajectory controller not available (bringup not running?)")
        self.moveit = MoveItExecutor(arm="left", velocity_scale=0.05, acceleration_scale=0.05,
                                     validator=TrajectoryGuard(scene, "left", droop=True, log=log), log=log)
        self.q_cmd: Optional[np.ndarray] = None
        self.tau0: Optional[np.ndarray] = None
        self.hover_mode = True

    def _js(self, m) -> None:
        for k, v in zip(m.name, m.position):
            self.q[k] = v
        self.stamp = time.monotonic()

    def measured(self, window_s: float = 0.3) -> np.ndarray:
        end = time.monotonic() + TO.SETTLE_S
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
        samples, end = [], time.monotonic() + window_s
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
            if all(n in self.q for n in self.names):
                samples.append([self.q[n] for n in self.names])
        if not samples or time.monotonic() - self.stamp > 0.5:
            raise TO.TouchAbort("joint states stale")
        return np.median(np.asarray(samples), axis=0)

    def goto(self, q, seconds: float) -> None:
        q = np.asarray(q, dtype=np.float64)
        far = self.q_cmd is None or float(np.max(np.abs(q - self.measured(0.1)))) > 0.03
        if far:                                    # hover moves: planned + guarded
            self.moveit.move_joints("touchoff_hover", list(q))
        else:                                      # 1 mm steps: one slow direct point
            self._fjt(q, seconds)
        self.q_cmd = q

    def _fjt(self, q, seconds: float) -> None:
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        g = FollowJointTrajectory.Goal()
        g.trajectory = JointTrajectory(joint_names=self.names)
        s = int(seconds)
        g.trajectory.points = [JointTrajectoryPoint(positions=[float(v) for v in q],
                                                    time_from_start=Duration(sec=s, nanosec=int((seconds - s) * 1e9)))]
        f = self.fjt.send_goal_async(g)
        self.rclpy.spin_until_future_complete(self.node, f, timeout_sec=5.0)
        h = f.result() if f.done() else None
        if h is None or not h.accepted:
            raise TO.TouchAbort("step goal rejected")
        r = h.get_result_async()
        self.rclpy.spin_until_future_complete(self.node, r, timeout_sec=seconds + 5.0)
        if not r.done() or r.result().result.error_code != 0:
            h.cancel_goal_async()
            raise TO.TouchAbort("step goal failed or timed out")

    def _torques(self) -> Optional[np.ndarray]:
        import socket
        import struct

        from pipeline.dm_can import decode_feedback
        from pipeline.gripper_check import LEFT_ARM_CAN

        types = {0x11: "DM8009", 0x12: "DM8009", 0x13: "DM4340", 0x14: "DM4340"}
        got: Dict[int, List[float]] = {k: [] for k in types}
        try:
            sk = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            sk.bind((LEFT_ARM_CAN,))
            sk.settimeout(0.05)
        except OSError:
            return None
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.2:
                try:
                    fr = sk.recv(16)
                except socket.timeout:
                    continue
                cid, dlc, data = struct.unpack("=IB3x8s", fr)
                cid &= socket.CAN_SFF_MASK
                if cid in types and dlc == 8:
                    fb = decode_feedback(cid, data, types[cid])
                    if fb is not None:
                        got[cid].append(float(fb.torque))
        finally:
            sk.close()
        if not all(got.values()):
            return None
        return np.array([np.median(v) for v in got.values()])

    def read(self) -> Dict[str, Any]:
        qm = self.measured()
        Tm = self.gm.model.tcp_pose(qm)
        qc = self.q_cmd
        Tp = self.gm.model.tcp_pose(qc - self.gm.predict(qc).dq)
        tau = self._torques()
        jump = False
        if tau is not None:
            if self.tau0 is None:
                self.tau0 = tau
            jump = bool(np.max(np.abs(tau - self.tau0)) > 2.0)      # Nm, any of joints 1-4
        return {"tip_z_meas": TO.tip_z(Tm), "tip_z_pred": TO.tip_z(Tp),
                "lateral_mm": float(np.linalg.norm(Tm[:2, 3] - Tp[:2, 3]) * 1e3), "torque_jump": jump,
                "torque": None if tau is None else [round(float(v), 2) for v in tau]}

    def close(self) -> None:
        self.node.destroy_node()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--simulate", action="store_true")
    mode.add_argument("--execute", action="store_true")
    ap.add_argument("--camera-session", required=True, help="trial batch whose session table init is the camera's table")
    ap.add_argument("--points", default=None, help="x,y;x,y;x,y;x,y (m, body frame); default: pipeline.touchoff")
    ap.add_argument("--sim-offset-mm", type=float, default=2.0, help="simulate: true table minus camera estimate")
    ap.add_argument("--sim-fault", default=None, choices=(None, "obstacle", "slip", "torque", "no_table", "baseline"))
    ap.add_argument("--user-present", action="store_true", help="execute: the user is at the e-stop (relayed)")
    ap.add_argument("--plan-file", default=None, help="execute: plan.json from --plan in the last 2 h")
    a = ap.parse_args(argv)

    from pipeline.hand_go import go, locked
    if a.execute:                                   # refusals first: a refused run writes nothing
        if locked():
            return 2
        if not a.user_present:
            print("REFUSING: --user-present not given (the user must be at the e-stop)")
            return 2
        if not a.plan_file or not Path(a.plan_file).exists() or time.time() - Path(a.plan_file).stat().st_mtime > 2 * 3600:
            print("REFUSING: no plan file from the last 2 h (run --plan first)")
            return 2
    out = ROOT / "outputs" / "touchoff" / (datetime.now().strftime("%Y%m%d_%H%M%S") +
                                           ("_plan" if a.plan else "_sim" if a.simulate else "_live"))
    out.mkdir(parents=True, exist_ok=True)
    log_f = (out / "log.txt").open("w")

    def log(m: str) -> None:
        print(m, flush=True)
        log_f.write(m + "\n")
        log_f.flush()

    P = do_plan(a, out)
    for p, s in zip(P["plans"], P["rec"]["surface"]):
        log(f"point {p.xy}: {'ok' if p.ok else 'REFUSED ' + p.reason} | yaw {p.yaw_deg} | hover tip z "
            f"{p.hover_tip_z:.4f} | {len(p.steps_q)} steps | guard {p.hover_guard_mm} mm | margin {p.joint_margin_rad} rad"
            f" | {p.force_n_per_mm} N/mm | on {s['on']} grey {s['grey']} | near {s['objects_within_60mm']}")
    if not P["rec"]["ok"]:
        log("PLAN REFUSED: not every point is plannable")
        return 3
    if a.plan:
        log(f"plan written: {out / 'plan.json'}")
        return 0
    cam = P["cam"]
    if a.simulate:
        results = []
        for i, p in enumerate(P["plans"]):
            fault = a.sim_fault if i == 1 else None             # inject the fault at the second point
            arm = TO.SimArm(P["gm"], cam["top_z"] + a.sim_offset_mm * 1e-3 + 0.0002 * i, seed=i,
                            obstacle_z=cam["top_z"] + 0.012 if fault == "obstacle" else None,
                            lateral_mm=3.0 if fault == "slip" else 0.0, torque_jump_at=5 if fault == "torque" else None,
                            model_error_mm=4.0 if fault == "baseline" else 0.0)
            if fault == "no_table":
                arm.table = cam["top_z"] - 0.05
            r = TO.touch(arm, p, cam["top_z"], log=log)
            log(f"  sim touch {p.xy}: {r.reason} (baseline {r.baseline_mm} mm, max residual {r.max_residual_mm} mm, "
                f"{len(r.trace)} steps); arm back at the high hover: {arm.history[-1][1] == list(p.q_high_hover)}")
            results.append(r)
            if not r.ok:
                log("  STOP: a touch aborted; the session stops here")
                break
        res = finish(results, cam, out, write_fixed=False)
    else:
        from pipeline.table_guard import unmeasured_desk
        scene = models(cam["top_z"])[1]
        log(unmeasured_desk(scene))                         # the height is from the camera session, not from now
        if not go("The left gripper will close, then the left arm will touch the desk at "
                  f"{len(P['plans'])} points."):
            log("no GO: nothing moved")
            return 2
        arm = LiveArm(P["gm"], scene, log=log)
        results = []
        try:
            from pipeline.autonomy import FINGER_MIN_M

            g = arm.moveit.close_gripper(FINGER_MIN_M)       # closed fingertip, before any arm motion
            if not g:
                log(f"ABORT: the gripper did not confirm closing ({getattr(g, 'detail', g)}); nothing else moved")
                return 4
            for p in P["plans"]:
                r = TO.touch(arm, p, cam["top_z"], log=log)
                log(f"  touch {p.xy}: {r.reason}")
                results.append(r)
                if not r.ok:
                    log("  STOP: a touch aborted; the session stops here")
                    break
        finally:
            arm.close()
        res = finish(results, cam, out, write_fixed=True)
    log(json.dumps({k: v for k, v in res.items() if k != "touches"}, indent=1, default=str))
    return 0 if res.get("ok") else 4


if __name__ == "__main__":
    raise SystemExit(main())
