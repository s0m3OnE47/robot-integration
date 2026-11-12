#!/usr/bin/env python3
"""Stage-2 joint calibration: ArUco tag on the hand, head camera, least squares.

Run the limp audit first (scripts/joint_audit.py limp). This stage moves the
arm, so every pose is checked against the static table (droop included) and
every move asks for confirmation unless --no-confirm.

    # 1. plan poses (offline, no ROS): writes poses.json + a summary
    python3 scripts/fiducial_calib.py plan --arm left --n 30

    # 2. collect (bring-up + Jetson stream running; tag taped flat on the BACK of the hand,
    #    facing the head camera; print it at exactly --tag-size metres)
    python3 scripts/fiducial_calib.py collect --arm left --poses outputs/fiducial_calib/<ts>/poses.json \\
        --tag-size 0.04 --execute

    # 3. solve (offline): offsets J1..J5 + tag mount; J6/J7 taken from the audit report
    python3 scripts/fiducial_calib.py solve outputs/fiducial_calib/<ts>/observations.json \\
        --audit outputs/joint_audit/<ts>/report_left.json

Tag: OpenCV ArUco DICT_4X4_50 id 0 (``python3 -c "import cv2; cv2.imwrite('tag0.png',
cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),0,600))"``).
Pose uses the RECTIFIED intrinsics (P1) -- the stream is rectified.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import joint_calib as jc  # noqa: E402
from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel  # noqa: E402
from pipeline.kinematic_calib import FiducialCalibrator, Observation, sample_calibration_poses  # noqa: E402
from pipeline.table_guard import StaticScene, arm_points, check_trajectory  # noqa: E402

OUT_ROOT = ROOT / "outputs" / "fiducial_calib"


def load_T_body_cam():
    from pipeline.obstacles import load_T_body_cam as f

    return f(None)


def visible(model: ChainModel, q: np.ndarray, T_body_cam: np.ndarray, K: np.ndarray,
            wh=(640, 400), margin: int = 60) -> bool:
    hand = model.fk(q)[f"openarm_{model.arm}_hand"][:3, 3]
    p = np.linalg.inv(T_body_cam) @ np.append(hand, 1.0)
    if p[2] < 0.25:
        return False
    u = K[0, 0] * p[0] / p[2] + K[0, 2]
    v = K[1, 1] * p[1] / p[2] + K[1, 2]
    return margin <= u <= wh[0] - margin and margin <= v <= wh[1] - margin


def default_K() -> np.ndarray:
    from pipeline import calib as calib_mod

    p = ROOT / "pipeline" / "calib" / "stereo_params.yaml"
    try:
        params = calib_mod.scale_stereo_params(calib_mod.load_yaml(p), 640, 400)
        return calib_mod.get_rectified_K(params)
    except Exception:  # noqa: BLE001
        return np.array([[301.0, 0, 320.0], [0, 301.0, 200.0], [0, 0, 1.0]])


def cmd_plan(args) -> int:
    model = ChainModel(BIMANUAL_URDF, arm=args.arm)
    scene = StaticScene.load()
    gm = GravityModel(model=model)
    Tbc = load_T_body_cam()
    K = default_K()
    rest = jc.rest_pose(model)

    def accept(q):
        # calibration poses stay well clear of the table (settled, droop included)
        if not visible(model, q, Tbc, K):
            return False
        pts, radii, _c, _l = arm_points(model, q - gm.predict(q).dq)
        d, _ids = scene.min_sdf(pts)
        return float(np.min(d - radii)) >= args.min_clearance

    qs = sample_calibration_poses(model, args.n, spread_deg=args.spread, seed=args.seed, accept=accept)
    # order greedily (shortest joint-space hop) and verify each hop
    order, left = [], list(range(len(qs)))
    cur = jc.reference_work_pose(model)
    while left:
        k = min(left, key=lambda i: float(np.max(np.abs(qs[i] - cur))))
        order.append(k)
        cur = qs[k]
        left.remove(k)
    qs = [qs[k] for k in order]
    # keep only poses reachable by a table-safe straight hop from the previous
    # kept pose; if the direct hop fails, try via the start pose (collect does
    # the same detour), else drop the pose
    start = jc.reference_work_pose(model)
    kept, hops, prev = [], [], start

    def safe(a, b):
        return check_trajectory(scene, model, [a, b], gravity=gm, relax_at_start=True).ok

    for q in qs:
        if safe(prev, q):
            kept.append(q)
            hops.append("direct")
            prev = q
        elif safe(prev, start) and safe(start, q):
            kept.append(q)
            hops.append("via_start")
            prev = q
    qs = kept
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out or OUT_ROOT / ts)
    out.mkdir(parents=True, exist_ok=True)
    spans = np.degrees(np.ptp(np.asarray(qs), axis=0)) if qs else np.zeros(7)
    payload = {"arm": args.arm, "poses": [q.tolist() for q in qs], "hop_ok": hops,
               "start": jc.reference_work_pose(model).tolist(), "rest": rest.tolist(),
               "joint_span_deg": [round(float(v), 1) for v in spans]}
    (out / "poses.json").write_text(json.dumps(payload, indent=1))
    print(f"{len(qs)} table-safe poses (asked {args.n}); hops via start: {hops.count('via_start')}")
    print("joint span (deg): " + "  ".join(f"J{i + 1} {v:.0f}" for i, v in enumerate(spans)))
    print(f"-> {out / 'poses.json'}")
    if not scene.measured:
        print("WARNING: table extents not measured; the hop checks use the unmeasured table.")
    return 0


def detect_tag(img_bgr, K, tag_size: float, tag_id: int = 0):
    import cv2

    dct = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners, ids, _ = cv2.aruco.ArucoDetector(dct, cv2.aruco.DetectorParameters()).detectMarkers(gray)
    else:  # OpenCV < 4.7
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dct)
    if ids is None or tag_id not in ids.flatten():
        return None
    c = corners[list(ids.flatten()).index(tag_id)].reshape(4, 2).astype(np.float64)
    h = tag_size / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, c, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    side_px = float(np.mean(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)))
    return T, side_px


def cmd_collect(args) -> int:
    import rclpy
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from builtin_interfaces.msg import Duration

    from pipeline import calib as calib_mod
    from pipeline.stereo_source import StereoSource

    plan = json.loads(Path(args.poses).read_text())
    arm = plan["arm"]
    names = [f"openarm_{arm}_joint{i}" for i in range(1, 8)]
    model = ChainModel(BIMANUAL_URDF, arm=arm)
    scene = StaticScene.load()
    gm = GravityModel(model=model)
    out = Path(args.poses).parent
    rclpy.init()
    node = Node("openarm_fiducial_calib")
    q_now: dict = {}
    node.create_subscription(JointState, "/joint_states", lambda m: q_now.update(zip(m.name, m.position)), 10)
    act = ActionClient(node, FollowJointTrajectory, f"/{arm}_joint_trajectory_controller/follow_joint_trajectory")
    src = StereoSource(jetson=args.jetson)
    src.start()
    obs = []

    def spin(t=0.3):
        t0 = time.time()
        while time.time() - t0 < t:
            rclpy.spin_once(node, timeout_sec=0.02)

    def current():
        spin(0.3)
        return np.asarray([q_now[n] for n in names])

    def goto(target, seconds):
        start = current()
        rep = check_trajectory(scene, model, [start, target], gravity=gm, relax_at_start=True)
        if not rep.ok:
            print(f"  REFUSED by table guard: {rep.reason}")
            return False
        traj = JointTrajectory()
        traj.joint_names = names
        for i in range(1, 21):
            a = i / 20
            pt = JointTrajectoryPoint()
            pt.positions = [float(s + (t - s) * a) for s, t in zip(start, target)]
            pt.velocities = [0.0] * 7
            sec = seconds * a
            pt.time_from_start = Duration(sec=int(sec), nanosec=int((sec % 1) * 1e9))
            traj.points.append(pt)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        f = act.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, f)
        h = f.result()
        if h is None or not h.accepted:
            return False
        r = h.get_result_async()
        rclpy.spin_until_future_complete(node, r)
        return r.result().result.error_code == 0

    try:
        if not act.wait_for_server(timeout_sec=10):
            print("trajectory controller not available")
            return 2
        for i, q in enumerate(plan["poses"]):
            q = np.asarray(q)
            if args.execute and not args.no_confirm:
                if input(f"pose {i + 1}/{len(plan['poses'])}: move? [y/N/q] ").strip().lower() != "y":
                    break
            if not args.execute:
                print(f"pose {i + 1}: (dry run) would move to {np.round(q, 3).tolist()}")
                continue
            hop = plan.get("hop_ok", ["direct"] * len(plan["poses"]))[i]
            if hop == "via_start" and not goto(np.asarray(plan["start"]), args.seconds):
                print("  detour via start failed; stopping")
                break
            if not goto(q, args.seconds):
                print("  move failed; stopping")
                break
            spin(args.settle)
            q_meas = current()
            frame = src.get_latest(timeout=5.0)
            K = calib_mod.get_rectified_K(src.params)
            det = detect_tag(frame.left_bgr, K, args.tag_size)
            if det is None:
                print("  tag not detected; skipped")
                continue
            T, px = det
            obs.append({"q": q_meas.tolist(), "q_cmd": q.tolist(), "T_cam_tag": T.tolist(), "side_px": px})
            print(f"  tag at {np.round(T[:3, 3], 3).tolist()} m, {px:.0f} px; {len(obs)} observations")
            (out / "observations.json").write_text(json.dumps({"arm": arm, "observations": obs}, indent=1))
        if args.execute:
            print("returning to the start pose")
            goto(np.asarray(plan["start"]), args.seconds)
    finally:
        src.stop()
        node.destroy_node()
        rclpy.shutdown()
    print(f"{len(obs)} observations -> {out / 'observations.json'}")
    return 0


def cmd_solve(args) -> int:
    data = json.loads(Path(args.observations).read_text())
    arm = data["arm"]
    model = ChainModel(BIMANUAL_URDF, arm=arm)
    fixed = np.zeros(7)
    if args.audit:
        rep = json.loads(Path(args.audit).read_text())
        for j in (6, 7):
            f = rep.get("joints", {}).get(str(j))
            if f and f.get("delta_rad") is not None:
                fixed[j - 1] = float(f["delta_rad"])
    obs = [Observation(q=np.asarray(o["q"]), T_cam_tag=np.asarray(o["T_cam_tag"])) for o in data["observations"]]
    cal = FiducialCalibrator(model, load_T_body_cam(), fixed_delta=fixed)
    res = cal.solve(obs)
    d = res.to_dict()
    out = Path(args.observations).parent
    (out / "solution.json").write_text(json.dumps(d, indent=1))
    print(json.dumps({k: d[k] for k in ("delta_deg", "std_delta_deg", "rms_pos_mm", "rms_rot_deg",
                                         "weak_directions")}, indent=1))
    corrections = {}
    for j in range(1, 8):
        delta = float(res.delta[j - 1])
        if abs(math.degrees(delta)) < jc.OK_DEG:
            continue
        corrections[f"openarm_{arm}_joint{j}"] = {
            "delta_rad": round(delta, 5),
            "origin_rpy_old": list(jc.rpy_from_R(model.joint_origin(j - 1)[:3, :3])),
            "origin_rpy_new": list(jc.origin_rpy_correction(model, j, delta)),
        }
    if corrections:
        p = out / "openarm_v10_bimanual.corrected.urdf"
        p.write_text(jc.patch_urdf_text(BIMANUAL_URDF.read_text(), corrections))
        print(f"corrected URDF: {p}")
        for n, c in corrections.items():
            print(f"  {n}: origin rpy {np.round(c['origin_rpy_old'], 6).tolist()} -> "
                  f"{np.round(c['origin_rpy_new'], 6).tolist()}")
    else:
        print("all fitted offsets below 1 deg: no URDF change needed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--arm", choices=["left", "right"], default="left")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--spread", type=float, default=35.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--min-clearance", type=float, default=0.06, help="hand/forearm vs table, m [0.06]")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("collect")
    p.add_argument("--poses", required=True)
    p.add_argument("--tag-size", type=float, required=True, help="printed black-square side, metres")
    p.add_argument("--jetson", default="192.168.50.168")
    p.add_argument("--seconds", type=float, default=6.0, help="per move")
    p.add_argument("--settle", type=float, default=2.0)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--no-confirm", action="store_true")
    p.set_defaults(fn=cmd_collect)
    p = sub.add_parser("solve")
    p.add_argument("observations")
    p.add_argument("--audit", default=None, help="report_<arm>.json from the limp audit (J6/J7 offsets)")
    p.set_defaults(fn=cmd_solve)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
