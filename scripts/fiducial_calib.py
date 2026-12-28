#!/usr/bin/env python3
"""Measure the left arm's joint offsets and bending with a marker block in the gripper.

    python3 scripts/fiducial_calib.py block                 # writes the files to print (no robot)
    python3 scripts/fiducial_calib.py plan                  # shows the poses (no robot)
    python3 scripts/fiducial_calib.py collect               # moves the arm, every part after its own GO
    python3 scripts/fiducial_calib.py solve <series.json>   # the result again, from a saved series

``collect`` needs the robot software and the camera stream. Every move is planned by MoveIt, checked by the
trajectory guard and sent at speed 0.05. While the block is held the hand also keeps 80 mm from the table,
because the arm was found 34 mm lower than its joints say. The result is written next to the series. Nothing
is applied to the robot. The method is in pipeline/marker_calib.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import struct
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "scripts")) if p not in sys.path]

from pipeline import marker_calib as mc  # noqa: E402
from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel  # noqa: E402
from pipeline.hand_correction import NOMINAL_URDF  # noqa: E402

OUT = ROOT / "outputs" / "fiducial_calib"
ARM = "left"
SPEED = 0.05
ATTACH_PAD_M = 0.02          # the block is this much bigger for the planner: the joints are not exact yet


# --- files to print --------------------------------------------------------------------------------------


def block_mesh() -> np.ndarray:
    """Closed mesh of the block, mm, (N,3,3), as printed: marker face on the bed, peg up."""
    # printed z = depth behind the marker face, so every step up is inside the one below: no supports
    top, back = mc.FACE_X * 1e3, mc.BOSS_X[0] * 1e3
    boxes = [((-mc.PLATE_Y / 2, mc.PLATE_Z[0], 0.0), (mc.PLATE_Y / 2, mc.PLATE_Z[1], mc.PLATE_T)),
             ((-mc.BOSS_Y / 2, mc.BOSS_Z[0], 0.0), (mc.BOSS_Y / 2, mc.BOSS_Z[1], (top - back) / 1e3))]
    boxes = [(np.round(np.array(a) * 1e3, 3), np.round(np.array(b) * 1e3, 3)) for a, b in boxes]
    grid = [sorted({float(v) for a, b in boxes for v in (a[k], b[k])}) for k in range(3)]
    n = [len(g) - 1 for g in grid]
    full = np.zeros([v + 2 for v in n], dtype=bool)
    for i in np.ndindex(*n):
        c = np.array([(grid[k][i[k]] + grid[k][i[k] + 1]) / 2 for k in range(3)])
        full[i[0] + 1, i[1] + 1, i[2] + 1] = any(np.all(c > a) and np.all(c < b) for a, b in boxes)
    tris = []
    for i in np.ndindex(*n):
        I = np.array(i) + 1
        if not full[tuple(I)]:
            continue
        for k in range(3):
            for side in (0, 1):
                nb = I.copy()
                nb[k] += 2 * side - 1
                if full[tuple(nb)]:
                    continue
                a, b = (k + 1) % 3, (k + 2) % 3
                def P(da: int, db: int) -> List[float]:
                    p = [0.0] * 3
                    p[k], p[a], p[b] = grid[k][i[k] + side], grid[a][i[a] + da], grid[b][i[b] + db]
                    return p
                quad = [P(0, 0), P(1, 0), P(1, 1), P(0, 1)]
                quad = quad if side else quad[::-1]
                tris += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    return np.array(tris)


def write_stl(path: Path, tris: np.ndarray) -> None:
    T = tris - [0, tris[..., 1].min(), 0]
    with path.open("wb") as f:
        f.write(b"marker block".ljust(80, b"\0") + struct.pack("<I", len(T)))
        for t in T:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            f.write(struct.pack("<12fH", *(n / np.linalg.norm(n)), *t.ravel(), 0))


def write_pdf(path: Path) -> None:
    """A4 page with the marker at its exact size, a cut line of the plate and a ruler. Vector, no scaling."""
    import cv2

    from pipeline.tag_check import DICT

    bits = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT)), mc.MARKER_ID, 6)
    mm, W, H = 72 / 25.4, 210.0, 297.0
    s, p = mc.MARKER_M * 1e3, mc.PLATE_Y * 1e3
    x0, y0, cell = (W - s) / 2, 170.0, s / 6
    ops = ["0 g"]

    def rect(x: float, y: float, w: float, h: float) -> str:
        return f"{x * mm:.4f} {y * mm:.4f} {w * mm:.4f} {h * mm:.4f} re"

    ops.append(rect(x0, y0, s, s) + " f 1 g")                       # one black square, then its white cells on top
    ops += [rect(x0 + c * cell, y0 + (5 - r) * cell, cell, cell) + " f" for r in range(6) for c in range(6)
            if bits[r, c] > 127]
    ops += ["0 g 0.6 G 0.3 w", rect((W - p) / 2, y0 - (p - s) / 2, p, p) + " S", "0 G 0.5 w"]
    rx, ry = (W - 100) / 2, 135.0
    for i in range(101):
        ops.append(f"{(rx + i) * mm:.4f} {ry * mm:.4f} m {(rx + i) * mm:.4f} {(ry + (5 if i % 10 == 0 else 2.5)) * mm:.4f} l S")

    def text(y: float, t: str, size: int = 11) -> str:
        return f"BT /F1 {size} Tf {30 * mm:.2f} {y * mm:.2f} Td ({t}) Tj ET"

    ops += [text(270, "Marker for the left arm calibration", 15),
            text(262, "Print at 100 %, not 'fit to page', on plain matte paper."),
            text(126, "Check with a ruler: this scale is 100 mm long, and the black square is 56 mm wide."),
            text(119, "If either is off by more than 0.3 mm, print again. A wrong size spoils the result."),
            text(108, "1. Cut along the grey line, 76 x 76 mm. Keep the white edge around the black square."),
            text(101, "2. Glue it flat on the flat face of the printed block, no bubbles. Glue stick is best."),
            text(94, "3. Any of the four directions is fine. No glossy tape or lamination over it.")]
    body = "\n".join(ops).encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W * mm:.3f} {H * mm:.3f}] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>".encode(),
            b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, at = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        at.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at)
    out += b"trailer << /Size %d /Root 1 0 R /ViewerPreferences << /PrintScaling /None >> >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1, xref)
    path.write_bytes(out)


def cmd_block(a: argparse.Namespace) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    write_stl(a.out / "marker_block.stl", block_mesh())
    write_pdf(a.out / "marker_56mm_A4.pdf")
    print(f"wrote marker_block.stl and marker_56mm_A4.pdf to {a.out}")
    return 0


# --- poses and result ------------------------------------------------------------------------------------


def named_poses(model: Any, cam: mc.StereoCamera, scene: Any, gravity: Any, q_load: np.ndarray, accept: Any = None
                ) -> List[Tuple[str, np.ndarray]]:
    fit, check = mc.plan_poses(model, cam, scene, gravity, accept=accept)
    return mc.order_poses(q_load, [(f"pose {i}", q) for i, q in enumerate(fit, 1)]
                          + [(f"check {i}", q) for i, q in enumerate(check, 1)])


def before_correction(cam: mc.StereoCamera) -> Tuple[ChainModel, mc.StereoCamera]:
    """The arm and the camera place before the left-hand correction.

    The poses are chosen on them, so the correction does not change their joint values. How far the hand and the block
    really are from the table is judged with the corrected arm: in ``plan`` below and by SeriesGuard in ``collect``."""
    model = ChainModel(NOMINAL_URDF, arm=ARM)
    return model, dataclasses.replace(cam, T_body_cam=model.fk(np.zeros(7))["left_camera"])


def loading_pose(model: Any) -> np.ndarray:
    """Hand level in front of the robot, marker side up."""
    from pipeline.joint_calib import reference_work_pose

    return reference_work_pose(model)


def default_camera() -> mc.StereoCamera:
    """The camera values of the newest capture, for looking at the plan without the robot."""
    from pipeline.obstacles import load_T_body_cam

    runs = sorted((ROOT / "outputs" / "grasp_runs").glob("2*/params.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("no capture in outputs/grasp_runs to take the camera values from")
    return mc.StereoCamera.from_params(json.loads(runs[-1].read_text()), load_T_body_cam(None))


def cmd_plan(_a: argparse.Namespace) -> int:
    from pipeline.table_guard import StaticScene

    model = ChainModel(BIMANUAL_URDF, arm=ARM)
    gravity, scene, cam, q0 = GravityModel(model=model), StaticScene.load(), default_camera(), loading_pose(model)
    print("loading pose: marker " + ("seen" if mc.visible(cam, model, mc.settled(gravity, q0), max_deg=60) else "NOT seen"))
    for name, q in named_poses(*before_correction(cam), scene, gravity, q0):
        s = mc.settled(gravity, q)
        print(f"{name:9s} {np.degrees(q).round().astype(int).tolist()}  table {mc.clearance(scene, model, s) * 1000:.0f} mm")
    return 0


def stop_values(readings: Optional[Path]) -> Dict[int, float]:
    """J6 and J7 offsets from the last hand-guided calibration, rad."""
    if readings is None:
        files = sorted((ROOT / "outputs" / "zero_guide").glob(f"*_{ARM}_readings.json"))
        files = [f for f in files if not json.loads(f.read_text()).get("practice", True)]
        if not files:
            return {}
        readings = files[-1]
    est = json.loads(readings.read_text()).get("estimates_deg") or {}
    return {j: math.radians(est[f"J{j}"]) for j in (6, 7) if est.get(f"J{j}") is not None}


def table_seen(started: str) -> Optional[List[float]]:
    """The table as the head camera measured it within a day of the series: middle of the seen part, body frame."""
    path = ROOT / "outputs" / "table_live.json"
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    if not d.get("fits") or abs(d["stamp"] - datetime.strptime(started, "%Y-%m-%d %H:%M:%S").timestamp()) > 86400:
        return None
    return np.median([[(a["xy_lo"][0] + a["xy_hi"][0]) / 2, (a["xy_lo"][1] + a["xy_hi"][1]) / 2, a["top_z"]]
                      for a in d["fits"]], axis=0).tolist()


def show(rep: Dict[str, Any], log: Any = print) -> None:
    f = rep["fit"]
    log("joint   offset (deg)   +/-     bending (deg per Nm)")
    for j in range(1, 8):
        sd, b = f["sd_delta_deg"][f"J{j}"], f["bend_deg_per_nm"][f"J{j}"]
        log(f"  J{j}    {f['delta_deg'][f'J{j}']:+7.2f}      {'stops' if sd is None else f'{sd:.2f}'}    {b if b else '-'}")
    x, y, z = rep["tip_shift_mm"]
    log(f"At a work pose the real gripper is {abs(z):.0f} mm {'lower' if z < 0 else 'higher'}, {abs(x):.0f} mm "
        f"{'further out' if x > 0 else 'closer in'} and {abs(y):.0f} mm more to the {'left' if y > 0 else 'right'} "
        "than the joints say.")
    log(f"Of the height, {rep['tip_shift_from_offsets_mm'][2]:+.0f} mm is fixed angle error and "
        f"{rep['tip_shift_from_bending_mm'][2]:+.0f} mm is bending under load.")
    c, (x, y, z) = rep["camera"], rep["camera"]["moved_mm"]
    log(f"Camera: {math.hypot(x, y, z):.0f} mm from its stored place ({x:+.0f} forward, {y:+.0f} left, {z:+.0f} up), looks "
        f"{c['down_deg']:.1f} deg down, stored {c['down_deg_stored']:.1f}.")
    log(f"With the stored camera place a pickup sees the gripper {-rep['camera_sees_mm'][2]:.0f} mm lower than the joints say.")
    if rep["table"]:
        log(f"Table top: camera as stored {rep['table']['seen'][2] * 1000:.0f} mm, tape {rep['table']['tape_z'] * 1000:.0f} mm, "
            f"camera as fitted {rep['table']['fitted_z'] * 1000:.0f} mm.")
    log(f"Test poses that the fit never saw: {rep['test_miss_mm']:.1f} mm off after the correction.")
    if rep["slip_mm"] is not None:
        log(f"Block in the gripper: moved {rep['slip_mm']:.1f} mm, from {rep['repeated']} poses measured twice.")
    log("RESULT: good. Nothing has been applied to the robot." if rep["ok"]
        else "RESULT: not good enough to use: " + "; ".join(rep["problems"]) + ".")


def solve_file(path: Path, readings: Optional[Path] = None, log: Any = print,
               table_drop: float = mc.TABLE_DROP_M) -> int:
    d = json.loads(path.read_text())
    model = ChainModel(NOMINAL_URDF, arm=d["arm"])         # the result replaces the correction, it does not add to it
    fit, check, rep = mc.split(d)
    if len(fit) < 6:
        log(f"RESULT: only {len(fit)} usable poses, too few to calculate anything.")
        return 1
    r = mc.analyse(model, mc.StereoCamera.from_dict(d["camera"]), fit, check, repeat=rep, stops=stop_values(readings),
                   table_seen=d.get("table_seen") or table_seen(d["started"]), table_z=mc.SHOULDER_Z - table_drop)
    path.with_name("result.json").write_text(json.dumps(r, indent=1))
    show(r, log)
    return 0 if r["ok"] else 1


# --- the real series -------------------------------------------------------------------------------------


def attacher(client: Any, model: Any) -> Any:
    """Callable that puts the block into MoveIt's hand (True) or takes it out (False)."""
    def attach(on: bool) -> bool:
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
        from moveit_msgs.srv import ApplyPlanningScene
        from shape_msgs.msg import SolidPrimitive

        hand = f"openarm_{model.arm}_hand"
        ob = AttachedCollisionObject()
        ob.link_name, ob.object.id, ob.object.header.frame_id = hand, "marker_block", hand
        ob.object.operation = CollisionObject.ADD if on else CollisionObject.REMOVE
        ob.touch_links = [hand, f"openarm_{model.arm}_left_finger", f"openarm_{model.arm}_right_finger",
                          f"openarm_{model.arm}_hand_tcp", f"openarm_{model.arm}_link7"]
        P = mc.block_points()
        for part in ((P[:8], P[8:]) if on else ()):
            lo, hi = part.min(0) - ATTACH_PAD_M, part.max(0) + ATTACH_PAD_M
            box, pose = SolidPrimitive(), Pose()
            box.type, box.dimensions = SolidPrimitive.BOX, [float(v) for v in hi - lo]
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in (lo + hi) / 2)
            pose.orientation.w = 1.0
            ob.object.primitives.append(box)
            ob.object.primitive_poses.append(pose)
        steps = [ob]
        if not on:                                         # detaching leaves it floating in the world: remove it there too
            gone = CollisionObject()
            gone.id, gone.header.frame_id, gone.operation = "marker_block", hand, CollisionObject.REMOVE
            steps.append(gone)
        for step in steps:
            scene = PlanningScene()
            scene.is_diff = scene.robot_state.is_diff = True
            if step is ob:
                scene.robot_state.attached_collision_objects = [ob]
            else:
                scene.world.collision_objects = [step]
            req = ApplyPlanningScene.Request()
            req.scene = scene
            res = client._call("apply_scene", ApplyPlanningScene, "/apply_planning_scene", req, 5.0)
            if res is None or not res.success:
                return False
        return True

    return attach


def looker(source: Any, n: int = 10) -> Any:
    """Two callables: marker corners over ``n`` pictures taken from now on, and what one camera saw in those."""
    frames: List[Tuple[np.ndarray, np.ndarray]] = []

    def look() -> Tuple[Optional[np.ndarray], float]:
        frames.clear()
        t = time.time() + 0.3                              # the stream runs a little behind
        for _ in range(n):
            f = source.wait_for_fresh(t, timeout=3.0)
            if f.timestamp <= t:
                break
            t = f.timestamp
            frames.append((f.left_bgr, f.right_bgr))
        return mc.detect_many(frames)

    return look, lambda: mc.detect_side(frames)


def cmd_collect(a: argparse.Namespace) -> int:
    from auto_session import Session, ensure_stream

    from pipeline.autonomy import ExecutionError, MoveItExecutor
    from pipeline.obstacles import load_T_body_cam
    from pipeline.safe_executor import SafeExecutor, live_scene_checker
    from pipeline.stereo_source import StereoSource
    from pipeline.table_guard import LiveScene, TrajectoryGuard, unmeasured_desk

    out = OUT / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    s = Session(out)
    if not ensure_stream(s, a.jetson):
        return mc.NO_STATE
    scene = LiveScene()
    s.log(unmeasured_desk(scene))
    guard = mc.SeriesGuard(TrajectoryGuard(scene, ARM, droop=True, log=lambda *_: None))
    try:
        inner = MoveItExecutor(arm=ARM, velocity_scale=SPEED, acceleration_scale=SPEED, validator=guard, log=s.log)
    except ExecutionError as exc:
        s.log(f"REFUSING: {exc}. Is the robot software running? Nothing was sent.")
        return mc.NO_STATE
    ex = SafeExecutor(inner, scene, arm=ARM, scene_check=live_scene_checker(inner.client), log=s.log)
    model, gravity = guard.guard.model, guard.guard.gravity
    q_load = loading_pose(model)
    with StereoSource(jetson=a.jetson) as source:
        source.wait_for_fresh(0.0, timeout=10.0)
        cam = mc.StereoCamera.from_params(source.params, load_T_body_cam(None))
        poses = named_poses(*before_correction(cam), scene.get(), gravity, q_load,
                            accept=lambda q: inner.client.state_valid(ARM, q))
        s.log(f"{len(poses)} poses chosen")
        look, look_side = looker(source)
        code = mc.run_collect(ex, guard, look, cam, poses, q_load, out / "series.json",
                              scene_ok=live_scene_checker(inner.client), attach=attacher(inner.client, model), log=s.log,
                              look_side=look_side, table_seen=table_seen(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    if (out / "series.json").is_file():
        solve_file(out / "series.json", log=s.log)
    return code


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("block", help="write the block (STL) and the marker page (PDF)")
    p.add_argument("--out", type=Path, default=OUT / "print")
    p.set_defaults(fn=cmd_block)
    sub.add_parser("plan", help="show the poses, no robot").set_defaults(fn=cmd_plan)
    p = sub.add_parser("collect", help="move the arm and measure")
    p.add_argument("--jetson", default="192.168.50.168")
    p.set_defaults(fn=cmd_collect)
    p = sub.add_parser("solve", help="calculate from a saved series")
    p.add_argument("series", type=Path)
    p.add_argument("--readings", type=Path, default=None, help="hand-guided calibration file for J6 and J7")
    p.add_argument("--table-drop", type=float, default=mc.TABLE_DROP_M,
                   help="shoulder motor centre down to the table top, by tape, metres")
    p.set_defaults(fn=lambda a: solve_file(a.series, a.readings, table_drop=a.table_drop))
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
