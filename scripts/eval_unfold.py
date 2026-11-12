#!/usr/bin/env python3
"""Evaluate the guarded unfold and the full pick chain against the live move_group.

PLAN ONLY. Nothing is executed: every leg goes through the executor's own logic
(table check, droop compensation, IK selection) down to ``plan_joints`` with
``plan_only=True``, chained through start_state, then the same ``TrajectoryGuard``
the executor uses. The grasp comes from a recorded capture through the real
perception and ``reachable_candidate``.

    python3 scripts/eval_unfold.py --runs 5 --out outputs/unfold_eval

Reports per leg and over all runs: plan success, guard result, worst clearance,
joint margin and J1/J2 range; the outermost arm point of the swing; the predicted
settled TCP at the grasp against the object; and the release pose over the support.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HANGING = [0.842, -0.008, -0.074, 0.021, 0.063, 0.003, -0.012]
HOME_XYZ = (0.30, 0.30, 0.30)
DEFAULT_RUN = "outputs/grasp_runs/20261105_020554"
CARRY_DZ = 0.06             # the "lift" skill of the pick plan, auto_session.fallback_plans
ROUTES = ("back_two_via", "back_one_via", "side_0", "side_1")
LEGS = ("home", "pregrasp", "grasp", "lift_short", "lift", "carry", "place_above",
        "place", "retreat_up", "home_back")


def _top_down(xyz, yaw: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = xyz
    return T


class PlanOnlyInner:
    """Stands where MoveItExecutor stands in SafeExecutor, and only ever plans.

    A leg the guard refuses is recorded and the chain carries on from its target,
    so one run gives a number for every leg.
    """

    def __init__(self, client: Any, guard: Any, arm: str, model: Any, gm: Any, q_start: Any,
                 start: str = "measured") -> None:
        self.client, self.guard, self.arm, self.model, self.gm = client, guard, arm, model, gm
        self.q = np.asarray(q_start, dtype=float)
        self.start = start
        self.legs: List[Dict[str, Any]] = []

    def move_to_config(self, name: str, T: np.ndarray, q: Any) -> None:
        from pipeline.table_guard import GuardError, joint_trajectory_positions
        from pipeline.unfold import _robot_state

        entry: Dict[str, Any] = {"name": name, "plan": False, "guard_ok": False,
                                 "joint_travel_rad": round(float(np.linalg.norm(np.asarray(q) - self.q)), 3)}
        # "measured" is what happens on the robot: the leg starts from the sagged pose
        q_from = self.q - self.gm.predict(self.q).dq if self.start == "measured" else self.q
        ok, traj, msg = self.client.plan_joints(self.arm, [float(v) for v in q],
                                                start_state=_robot_state(self.arm, q_from))
        entry["plan"] = bool(ok and traj is not None)
        if not entry["plan"]:
            entry["reason"] = str(msg)
        else:
            qs = joint_trajectory_positions(traj, self.arm)
            entry["waypoints"] = len(traj.points)
            entry["j1_range"] = [round(float(qs[:, 0].min()), 3), round(float(qs[:, 0].max()), 3)]
            entry["j2_range"] = [round(float(qs[:, 1].min()), 3), round(float(qs[:, 1].max()), 3)]
            entry["hand_path_deviation_mm"] = _path_deviation_mm(self.model, self.gm, qs)
            try:
                rep = self.guard(name, traj)
                entry["guard_ok"] = bool(rep.ok)
                entry["clearance_mm"] = round(float(rep.min_clearance_m) * 1000.0, 1)
                entry["required_mm"] = round(float(rep.required_m) * 1000.0, 1)
                entry["worst_point"] = rep.worst_point
            except GuardError as exc:
                entry["reason"] = str(exc)
                last = self.guard.reports[-1] if self.guard.reports else {}
                if last.get("min_clearance_mm") is not None:
                    entry["clearance_mm"] = last["min_clearance_mm"]
                elif last.get("min_clearance_m") is not None:
                    entry["clearance_mm"] = round(float(last["min_clearance_m"]) * 1000.0, 1)
        self.legs.append(entry)
        self.q = np.asarray(q, dtype=float)

    def measured_joints(self) -> Any:
        """Nothing is measured in a plan-only run: stands in the model's own settled state."""
        return (self.q - self.gm.predict(self.q).dq).tolist()

    def move(self, name: str, T: np.ndarray) -> None:   # pragma: no cover - never reached with droop on
        raise RuntimeError(f"{name}: a pose goal would not hold the IK branch")


def _path_deviation_mm(model: Any, gm: Any, qs: np.ndarray) -> float:
    """Largest distance of the settled TCP from the straight line between the leg's ends."""
    pts = np.asarray([model.tcp_pose(q - gm.predict(q).dq)[:3, 3] for q in qs[:: max(1, len(qs) // 12)]] +
                     [model.tcp_pose(qs[-1] - gm.predict(qs[-1]).dq)[:3, 3]])
    a, b = pts[0], pts[-1]
    chord = b - a
    n = float(np.linalg.norm(chord))
    if n < 1e-6:
        return round(float(np.max(np.linalg.norm(pts - a, axis=1))) * 1000.0, 1)
    u = chord / n
    rel = pts - a
    return round(float(np.max(np.linalg.norm(rel - np.outer(rel @ u, u), axis=1))) * 1000.0, 1)


def _load_stl(path: Path) -> np.ndarray:
    """Vertices of an STL, ascii or binary."""
    import re

    raw = path.read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:400]:
        return np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw), dtype=float).reshape(-1, 3)
    n = int(np.frombuffer(raw, dtype="<u4", count=1, offset=80)[0])
    rec = np.frombuffer(raw, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].reshape(-1, 3).astype(float)


def _arm_meshes(arm: str) -> Dict[str, np.ndarray]:
    """Link name -> collision vertices in the link frame (deduplicated, thinned)."""
    import xml.etree.ElementTree as ET

    from ament_index_python.packages import get_package_share_directory

    from pipeline.droop import BIMANUAL_URDF, _origin

    share = Path(get_package_share_directory("openarm_description"))
    out: Dict[str, np.ndarray] = {}
    for link in ET.parse(str(BIMANUAL_URDF)).getroot().findall("link"):
        name = link.get("name")
        col = link.find("collision")
        if col is None or not name.startswith(f"openarm_{arm}_"):
            continue
        mesh = col.find("geometry/mesh")
        rel = mesh.get("filename").replace("package://openarm_description/", "")
        scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
        verts = np.unique(np.round(_load_stl(share / rel) * scale, 3), axis=0)
        T = _origin(col.find("origin"))
        out[name] = (T[:3, :3] @ verts.T).T + T[:3, 3]
    return out


def _swing_extent(model: Any, gm: Any, meshes: Dict[str, np.ndarray], trajectories: List[Any],
                  arm: str) -> Dict[str, Any]:
    """Where the settled collision meshes reach over a route: the space the user must check."""
    from pipeline.table_guard import joint_trajectory_positions

    ext: Dict[str, Any] = {k: None for k in ("rearmost_x", "outermost_y", "highest_z", "foremost_x")}
    elbow = f"openarm_{arm}_link4"
    tcp = f"openarm_{arm}_hand_tcp"
    tracks: Dict[str, List[np.ndarray]] = {"elbow": [], "hand": []}
    for traj in trajectories:
        qs = joint_trajectory_positions(traj, arm)
        for q in qs[:: max(1, len(qs) // 40)]:
            frames = model.fk(q - gm.predict(q).dq)
            tracks["elbow"].append(frames[elbow][:3, 3])
            tracks["hand"].append(frames[tcp][:3, 3])
            for link, verts in meshes.items():
                T = frames.get(link)
                if T is None:
                    continue
                pts = (T[:3, :3] @ verts.T).T + T[:3, 3]
                for key, idx, sign in (("rearmost_x", 0, -1), ("foremost_x", 0, 1),
                                       ("outermost_y", 1, 1), ("highest_z", 2, 1)):
                    v = float(np.max(sign * pts[:, idx]))
                    if ext[key] is None or v > sign * ext[key]["value"]:
                        ext[key] = {"value": round(sign * v, 3), "link": link.replace(f"openarm_{arm}_", "")}
    for name, track in tracks.items():
        if track:
            arr = np.asarray(track)
            ext[name] = {"min_x": round(float(arr[:, 0].min()), 3), "max_x": round(float(arr[:, 0].max()), 3),
                         "max_y": round(float(arr[:, 1].max()), 3), "max_z": round(float(arr[:, 2].max()), 3)}
    return ext


def _settled_report(model: Any, gm: Any, q_cmd: Any, T_target: np.ndarray, segment: Dict[str, Any],
                    table_top: float) -> Dict[str, Any]:
    """Where the model says the hand comes to rest, against the object it is meant to take."""
    from pipeline.droop import _rotvec
    from pipeline.table_guard import target_points

    q = np.asarray(q_cmd, dtype=float)
    pred = gm.predict(q)
    T = model.tcp_pose(q - pred.dq)
    long_yaw = float(segment["yaw_rad"])
    across = np.array([-math.sin(long_yaw), math.cos(long_yaw), 0.0])
    jaw = T[:3, 1]
    pts, radii, cats = target_points(T)
    tips = [float(p[2] - r) for p, r, c in zip(pts, radii, cats) if c == "tip"]
    return {
        "q_cmd": [round(float(v), 3) for v in q],
        "tcp_commanded": [round(float(v), 4) for v in model.tcp_pose(q)[:3, 3]],
        "tcp_settled": [round(float(v), 4) for v in T[:3, 3]],
        "tcp_target": [round(float(v), 4) for v in T_target[:3, 3]],
        "object_centre": [round(float(v), 4) for v in segment["xyz"]],
        "object_top_z": segment["top_z"],
        "object_extent_m": segment["extent_m"],
        "settled_minus_object_xy_mm": [round(float(T[i, 3] - segment["xyz"][i]) * 1000.0, 1) for i in (0, 1)],
        "sag_mm": round(pred.tcp_error_mm, 1),
        "tilt_error_deg": round(math.degrees(float(np.linalg.norm(_rotvec(T_target[:3, :3] @ T[:3, :3].T)))), 2),
        "jaw_axis_settled": [round(float(v), 3) for v in jaw],
        "jaw_off_across_object_deg": round(math.degrees(math.acos(min(1.0, abs(float(jaw @ across))))), 1),
        "tip_lowest_above_table_mm": round((min(tips) - table_top) * 1000.0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--arm", default="left")
    ap.add_argument("--out", default="outputs/unfold_eval")
    ap.add_argument("--speed", type=float, default=0.05)
    ap.add_argument("--capture", default=DEFAULT_RUN, help="recorded capture to take the grasp and support from")
    ap.add_argument("--start", choices=["measured", "commanded"], default="measured",
                    help="where each leg starts: 'measured' (default) is the sagged pose, as on the robot; "
                         "'commanded' is the previous leg's command, which the robot cannot start from")
    ap.add_argument("--fold-only", action="store_true", help="evaluate only scripts/fold_arm.py's fold")
    ap.add_argument("--object", default="remote", help="label of the object to pick")
    ap.add_argument("--support", default="tape", help="label of the object to place it on")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    import rclpy

    from pipeline import obstacles as ob
    from pipeline.autonomy import WorkspaceBox, plan_candidate, reachable_candidate
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.moveit_client import MoveItPickClient
    from pipeline.perceive import perception_from_run
    from pipeline.safe_executor import SafeExecutor, live_scene_checker
    from pipeline.skills import release_poses
    from pipeline.table_guard import StaticScene, TrajectoryGuard, workspace_zmin
    from pipeline.unfold import _hanging, plan_unfold

    scene = StaticScene.load()
    model = ChainModel(BIMANUAL_URDF, arm=args.arm)
    guard = TrajectoryGuard(scene, args.arm, droop=True, log=lambda *_: None)
    gm = GravityModel(model=model)
    box = WorkspaceBox(zmin=max(WorkspaceBox().zmin, workspace_zmin(scene)))

    perc = perception_from_run(ROOT / args.capture, ob.load_T_body_cam(None), box=box,
                               table_top_z=scene.table_top_z, scene=scene)
    seg_of = {str(v.get("label", "")): (k, v) for k, v in perc.segments.items()}
    obj_key = next((k for k in seg_of if args.object in k), None)
    sup_key = next((k for k in seg_of if args.support in k), None)
    if obj_key is None or sup_key is None:
        print(f"capture {args.capture} lacks {args.object!r} or {args.support!r}: {sorted(seg_of)}")
        return 2
    obj_id, obj_seg = seg_of[obj_key]
    _sup_id, sup_seg = seg_of[sup_key]
    cands = [c for c in perc.candidates if str(c.seg_id) == str(obj_id)]
    print(f"table top {scene.table_top_z:.4f}; {len(cands)} candidate(s) for {obj_key}, "
          f"rejected {[r.get('reason') for r in perc.rejections]}")
    if not cands:
        print("no grasp candidate survives perception")
        return 2

    rclpy.init()
    client = MoveItPickClient(planning_frame="openarm_body_link0",
                              velocity_scale=args.speed, acceleration_scale=args.speed)
    if not client.wait_for_servers(timeout_sec=20.0):
        print("move_group not reachable")
        return 2
    scene_ok = live_scene_checker(client)

    if args.fold_only:
        rc = _eval_fold(client, guard, model, gm, scene, cands[0], sup_seg, box, args, out)
        client.destroy_node()
        rclpy.shutdown()
        return rc

    meshes = _arm_meshes(args.arm)
    q_hang = _hanging(model)
    runs: List[Dict[str, Any]] = []
    for r in range(args.runs):
        row: Dict[str, Any] = {"run": r}
        guard.reports.clear()
        # each route on its own, side by side, then the one the executor would pick
        row["routes"] = {}
        for route in ROUTES:
            alone = plan_unfold(client, guard, arm=args.arm, q_start=q_hang, home_xyz=HOME_XYZ,
                                top_z=scene.table_top_z, model=model, force=True, only=(route,))
            row["routes"][route] = {**alone.to_dict(), "extent": _swing_extent(
                model, gm, meshes, [l.trajectory for l in alone.legs if l.trajectory], args.arm)}
        plan = plan_unfold(client, guard, arm=args.arm, q_start=q_hang, home_xyz=HOME_XYZ,
                           top_z=scene.table_top_z, model=model, force=True)
        row["unfold"] = plan.to_dict()

        q_start = plan.q_home if plan.q_home is not None else HANGING
        inner = PlanOnlyInner(client, guard, args.arm, model, gm, q_start, start=args.start)
        ex = SafeExecutor(inner, scene, arm=args.arm, gravity=gm, scene_check=scene_ok, log=lambda *_: None)
        ex._q_seed = np.asarray(q_start, dtype=float)

        plan_fn = lambda c: plan_candidate(c, box=box)  # noqa: E731
        ex.move("home", _top_down(HOME_XYZ))
        resolved, how = reachable_candidate(cands[0], plan_fn, ex.pose_margin, log=lambda *_: None)
        row["grasp_choice"] = how
        if resolved is None:
            row["chain"] = inner.legs
            row["stopped"] = how["reason"]
            runs.append(row)
            print(f"run {r}: no reachable grasp: {how['reason']}")
            continue
        pick = plan_candidate(resolved, box=box)
        T_carry = pick.lift.copy()
        T_carry[2, 3] += CARRY_DZ
        held = float(pick.grasp[2, 3]) - float(scene.table_top_z)
        T_release, T_above = release_poses(T_carry, sup_seg["xyz"], sup_seg["top_z"], held)
        row["release"] = {"tcp": [round(float(v), 4) for v in T_release[:3, 3]],
                          "above": [round(float(v), 4) for v in T_above[:3, 3]],
                          "tool_z": [round(float(v), 3) for v in T_release[:3, 2]],
                          "yaw_deg": round(math.degrees(math.atan2(T_release[1, 0], T_release[0, 0])), 1),
                          "object_bottom_z": round(float(T_release[2, 3]) - held, 4),
                          "support_top_z": sup_seg["top_z"]}
        stages = [("pregrasp", pick.pregrasp), ("grasp", pick.grasp), ("lift_short", pick.lift_short),
                  ("lift", pick.lift), ("carry", T_carry), ("place_above", T_above), ("place", T_release),
                  ("retreat_up", T_above), ("home_back", _top_down(HOME_XYZ))]
        for name, T in stages:
            try:
                ex.move(name, T)
                if name == "pregrasp":
                    row["pad_check_at_model_sag"] = ex.sag_report(pick.grasp, object_top_z=obj_seg["top_z"])
            except Exception as exc:  # noqa: BLE001 - refusal is a result here
                inner.legs.append({"name": name, "plan": False, "guard_ok": False,
                                   "reason": f"executor refused: {exc}"})
                break
        hist = {h["name"]: h for h in ex.history}
        for leg in inner.legs:
            h = hist.get(leg["name"], {})
            leg.update({k: h.get(k) for k in ("margin_rad", "sag_mm", "solver", "q_cmd", "command_xyz",
                                              "target_xyz", "droop_mm", "target_clearance_mm", "refused") if k in h})
        row["chain"] = inner.legs
        if "grasp" in hist and hist["grasp"].get("q_cmd"):
            row["settled_at_grasp"] = _settled_report(model, gm, hist["grasp"]["q_cmd"], pick.grasp, obj_seg,
                                                      scene.table_top_z)
        if "place" in hist and hist["place"].get("q_cmd"):
            row["settled_at_release"] = _settled_report(model, gm, hist["place"]["q_cmd"], T_release, sup_seg,
                                                        scene.table_top_z)
        runs.append(row)
        good = sum(1 for c in inner.legs if c["plan"] and c["guard_ok"])
        worst = min((c["clearance_mm"] for c in inner.legs if "clearance_mm" in c), default=None)
        print(f"run {r}: unfold {plan.route} {'OK' if plan.ok else 'FAIL: ' + plan.reason} worst {plan.worst_clearance_mm} mm; "
              f"grasp {how.get('variant')}, chain {good}/{len(LEGS)} planned and guarded, "
              f"min clearance {worst}", flush=True)

    summary = _summarise(runs, scene.table_top_z)
    (out / "eval.json").write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
    print("\n== summary")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out / 'eval.json'}")
    client.destroy_node()
    rclpy.shutdown()
    complete = all(r["unfold"]["ok"] and sum(c["plan"] and c["guard_ok"] for c in r.get("chain", [])) == len(LEGS)
                   for r in runs)
    return 0 if complete else 1


def _eval_fold(client: Any, guard: Any, model: Any, gm: Any, scene: Any, candidate: Any, seg_sup: Dict[str, Any],
               box: Any, args: Any, out: Path) -> int:
    """fold_arm.py's plan from sagged starts: the pregrasp, and poses all over the table."""
    from pipeline.autonomy import plan_candidate, reachable_candidate
    from pipeline.safe_executor import SafeExecutor
    from pipeline.skills import release_poses
    from pipeline.unfold import plan_fold_from, settled

    inner = PlanOnlyInner(client, guard, args.arm, model, gm, HANGING, start=args.start)
    ex = SafeExecutor(inner, scene, arm=args.arm, gravity=gm, log=lambda *_: None)
    resolved, _how = reachable_candidate(candidate, lambda c: plan_candidate(c, box=box), ex.pose_margin,
                                         log=lambda *_: None)
    pick = plan_candidate(resolved, box=box)
    T_carry = pick.lift.copy()
    T_carry[2, 3] += CARRY_DZ
    poses: Dict[str, np.ndarray] = {"home": _top_down(HOME_XYZ), "pregrasp": pick.pregrasp, "lift": pick.lift,
                                    "carry": T_carry}
    # over the support, in the tool orientation the pick carries there
    T_release, T_above = release_poses(T_carry, seg_sup["xyz"], seg_sup["top_z"],
                                       float(pick.grasp[2, 3]) - float(scene.table_top_z))
    poses.update({"place": T_release, "place_above": T_above})
    for xyz in ((0.25, 0.10, 0.30), (0.35, 0.20, 0.35), (0.30, 0.00, 0.33), (0.25, 0.25, 0.30)):
        poses[f"top_down_{xyz[0]}_{xyz[1]}_{xyz[2]}"] = _top_down(xyz)
    rows: Dict[str, Any] = {}
    for name, T in poses.items():
        q_cmd, info = ex._solve(T)
        if q_cmd is None:
            rows[name] = {"skipped": info.get("reason")}
            continue
        q_m = settled(model, q_cmd)
        runs_ = [plan_fold_from(client, guard, q_m, arm=args.arm, top_z=scene.table_top_z, model=model)
                 for _ in range(args.runs)]
        legs: Dict[str, Any] = {}
        for p in runs_:
            for l in p.legs:
                row = legs.setdefault(l.name, {"passed": 0, "worst_clearance_mm": None})
                row["passed"] += int(l.planned)
                if l.clearance_mm is not None and (row["worst_clearance_mm"] is None
                                                   or l.clearance_mm < row["worst_clearance_mm"]):
                    row["worst_clearance_mm"] = l.clearance_mm
        rows[name] = {"success": f"{sum(int(p.ok) for p in runs_)}/{len(runs_)}",
                      "settled_tcp": [round(float(v), 3) for v in model.tcp_pose(q_m)[:3, 3]],
                      "how": sorted({p.reason for p in runs_}), "legs": legs}
        print(name, rows[name], flush=True)
    (out / "fold_eval.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {out / 'fold_eval.json'}")
    return 0 if all(r.get("success", "").split("/")[0] == str(args.runs) for r in rows.values()) else 1


def _summarise(runs: List[Dict[str, Any]], top_z: float) -> Dict[str, Any]:
    n = len(runs)
    legs: Dict[str, Any] = {}
    routes: Dict[str, Any] = {}
    for name in ROUTES:
        items = [r["routes"][name] for r in runs if name in r.get("routes", {})]
        if not items:
            continue
        cls = [l["clearance_mm"] for it in items for l in it["legs"] if l.get("clearance_mm") is not None]
        per_leg: Dict[str, Any] = {}
        for it in items:
            for l in it["legs"]:
                row = per_leg.setdefault(l["name"], {"passed": 0, "worst_clearance_mm": None})
                row["passed"] += int(l["planned"])
                c = l.get("clearance_mm")
                if c is not None and (row["worst_clearance_mm"] is None or c < row["worst_clearance_mm"]):
                    row["worst_clearance_mm"] = c
        extents = [it["extent"] for it in items]

        def far(key: str, sign: int) -> Any:
            vals = [e[key] for e in extents if e.get(key)]
            return max(vals, key=lambda v: sign * v["value"]) if vals else None

        def worst(track: str, key: str, sign: int) -> Optional[float]:
            vals = [e[track][key] for e in extents if e.get(track)]
            return (max(vals) if sign > 0 else min(vals)) if vals else None

        routes[name] = {
            "success": f"{sum(int(it['ok']) for it in items)}/{n}",
            "worst_clearance_mm": min(cls) if cls else None,
            "legs": per_leg,
            "rearmost_x": far("rearmost_x", -1), "outermost_y": far("outermost_y", 1),
            "highest_z": far("highest_z", 1), "foremost_x": far("foremost_x", 1),
            "hand": {"min_x": worst("hand", "min_x", -1), "max_x": worst("hand", "max_x", 1),
                     "max_y": worst("hand", "max_y", 1), "max_z": worst("hand", "max_z", 1)},
            "elbow": {"min_x": worst("elbow", "min_x", -1), "max_y": worst("elbow", "max_y", 1),
                      "max_z": worst("elbow", "max_z", 1)},
            "j1_range": [min(it["j1_range"][0] for it in items if it.get("j1_range")),
                         max(it["j1_range"][1] for it in items if it.get("j1_range"))],
            "j2_range": [min(it["j2_range"][0] for it in items if it.get("j2_range")),
                         max(it["j2_range"][1] for it in items if it.get("j2_range"))],
            "reasons": sorted({it["reason"] for it in items if not it["ok"]}),
        }
    all_chain = [c for r in runs for c in r.get("chain", [])]
    for leg in LEGS:
        items = [c for c in all_chain if c["name"] == leg]
        cls = [c["clearance_mm"] for c in items if c.get("clearance_mm") is not None]
        mar = [c["margin_rad"] for c in items if c.get("margin_rad") is not None]
        sag = [c["sag_mm"] for c in items if c.get("sag_mm") is not None]
        dev = [c["hand_path_deviation_mm"] for c in items if c.get("hand_path_deviation_mm") is not None]
        trv = [c["joint_travel_rad"] for c in items if c.get("joint_travel_rad") is not None]
        legs[leg] = {"planned": f"{sum(int(c['plan']) for c in items)}/{n}",
                     "guard_ok": f"{sum(int(c['guard_ok']) for c in items)}/{n}",
                     "worst_clearance_mm": min(cls) if cls else None,
                     "min_joint_margin_rad": min(mar) if mar else None,
                     "sag_mm": [min(sag), max(sag)] if sag else None,
                     "max_hand_path_deviation_mm": max(dev) if dev else None,
                     "max_joint_travel_rad": max(trv) if trv else None,
                     "reasons": sorted({c["reason"] for c in items if c.get("reason")})}
    summary: Dict[str, Any] = {"runs": n, "table_top_m": top_z, "routes": routes,
                               "unfold_route_chosen": sorted({str(r["unfold"].get("route")) for r in runs}),
                               "legs": legs}
    j1 = [c["j1_range"] for c in all_chain if c.get("j1_range")]
    j2 = [c["j2_range"] for c in all_chain if c.get("j2_range")]
    if j1:
        summary["chain_j1_range"] = [min(v[0] for v in j1), max(v[1] for v in j1)]
        summary["chain_j2_range"] = [min(v[0] for v in j2), max(v[1] for v in j2)]
    summary["grasp_variants"] = sorted({str(r.get("grasp_choice", {}).get("variant")) for r in runs})
    for key in ("settled_at_grasp", "settled_at_release", "release", "pad_check_at_model_sag"):
        vals = [r[key] for r in runs if key in r]
        if vals:
            summary[key + "_run0"] = vals[0]
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
