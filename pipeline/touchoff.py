"""Table touch-off: measure the table plane in the ROBOT frame with the closed fingertip (supervised, slow).

Why: the camera's table estimate can be off by up to ~4 mm (white desk, exposure) and carries any hand-eye z error;
the 4 mm fingertip clearance needs the real table. Four touches give a fixed plane; each session's camera
estimate is then only CHECKED against it (refuse if it differs by more than ``SESSION_CHECK_MM`` at the work area).

Per point (left arm, closed gripper, tool Z straight down):
  1. hover: TCP over the point, closed fingertip ``HOVER_ABOVE_M`` over the camera's table estimate. The joint goal is
     planned and guarded offline (``plan_points``) and again by MoveIt + the trajectory guard live;
  2. baseline: at the hover, measured-vs-predicted fingertip height (``r0``) from the joint encoders and the droop
     model, over ``BASELINE_READS`` settled reads; |r0| must be small or the touch is not attempted;
  3. descend in ``STEP_M`` steps, each a slow joint move (``STEP_S``), then a settled read. In free air the measured
     height follows the prediction; on contact it stops while the command keeps going, so the residual
     ``r - r0`` rises by about one step per step. Contact = ``r - r0 >= CONTACT_MM`` on two consecutive reads;
  4. the table height = measured fingertip height at the first of those two reads; then straight back up to the hover.

Abort (stop, back to the hover, report) on: residual > ``ABORT_PRESS_MM`` (pressing harder than planned), contact
more than ``ABORT_HIGH_MM`` above the camera's estimate (something in the way), no contact by ``SEARCH_BELOW_M``
under the estimate, sideways residual > ``ABORT_LATERAL_MM``, a large hover baseline, stale joint states, a rejected
or failed goal, or a joint torque jump (if the passive CAN read works). The pushing force is bounded by the joint
stiffness: ``force_per_mm`` reports it per point (droop model kp).

Pure logic + a simulated arm for offline dry runs; the live arm adapter is in ``scripts/table_touchoff.py``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

PAD_BOTTOM_Z = 0.0055            # closed fingertip bottom below the TCP along tool Z (table_guard.FINGERTIP_Z)
HOVER_ABOVE_M = 0.030            # fingertip over the camera's table estimate at the hover
HIGH_HOVER_ABOVE_M = 0.150       # first stop over the point; then straight down to the hover
SEARCH_BELOW_M = 0.010           # search down to this far under the estimate, then abort
STEP_M = 0.001
STEP_S = 1.0                     # one 1 mm step per second (1 mm/s)
SETTLE_S = 0.4
BASELINE_READS = 3
CONTACT_MM = 0.6                 # residual rise that counts as blocked (half a step)
ABORT_PRESS_MM = 3.0
ABORT_HIGH_MM = 8.0
ABORT_LATERAL_MM = 2.0
ABORT_BASELINE_MM = 3.0
MAX_PLANE_RESIDUAL_MM = 1.0      # 4 touches must lie on one plane within this, or the result is not saved
SESSION_CHECK_MM = 2.0           # per-session camera table vs the fixed plane, at the work-area points
DEFAULT_POINTS_XY = ((0.20, 0.04), (0.29, 0.07), (0.29, 0.16), (0.20, 0.13))   # white desk, reachable straight down; remote + box removed
FIXED_PLANE_PATH = Path(__file__).resolve().parents[1] / "config" / "table_touchoff.json"


# --------------------------------------------------------------------------- geometry
def tool_down(xy: Sequence[float], tcp_z: float, yaw: float = 0.0) -> np.ndarray:
    from .place_box import top_down

    return top_down((float(xy[0]), float(xy[1]), float(tcp_z)), yaw)


def tip_z(T_tcp: np.ndarray) -> float:
    """Closed fingertip bottom height for a TCP pose (tool Z along the approach)."""
    T = np.asarray(T_tcp, dtype=np.float64)
    return float((T[:3, :3] @ np.array([0.0, 0.0, PAD_BOTTOM_Z]) + T[:3, 3])[2])


def force_per_mm(gm: Any, q: Sequence[float]) -> float:
    """Vertical force (N) per mm of commanded overshoot at configuration q: joint stiffness kp (droop model) mapped
    to the TCP, K_z = 1 / (J Kp^-1 J^T)_zz, with a numerical position Jacobian."""
    q = np.asarray(q, dtype=np.float64)
    p0 = gm.model.tcp_pose(q)[:3, 3]
    J = np.zeros((3, len(q)))
    for i in range(len(q)):
        d = np.zeros_like(q)
        d[i] = 1e-6
        J[:, i] = (gm.model.tcp_pose(q + d)[:3, 3] - p0) / 1e-6
    C = J @ np.diag(1.0 / np.asarray(gm.kp, dtype=np.float64)) @ J.T
    return float(1.0 / C[2, 2]) * 1e-3


# --------------------------------------------------------------------------- planning (offline)
@dataclass
class PointPlan:
    xy: Tuple[float, float]
    yaw_deg: float
    q_hover: List[float]
    steps_q: List[List[float]]
    steps_tip_z: List[float]
    hover_tip_z: float
    hover_guard_mm: float
    force_n_per_mm: float
    joint_margin_rad: float
    ok: bool = True
    reason: str = ""
    q_high_hover: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["steps"] = len(self.steps_q)
        d.pop("steps_q")
        d["steps_tip_z"] = [round(z, 4) for z in (self.steps_tip_z[0], self.steps_tip_z[-1])] if self.steps_tip_z else []
        d["q_hover"] = [round(v, 4) for v in self.q_hover]
        d["q_high_hover"] = [round(v, 4) for v in self.q_high_hover]
        return d


def plan_points(gm: Any, scene: Any, table_est_z: float, q_start: Sequence[float],
                points_xy: Sequence[Sequence[float]] = DEFAULT_POINTS_XY, zone: Any = None,
                yaws_deg: Sequence[float] = (0.0, 90.0, -90.0, 180.0)) -> List[PointPlan]:
    """For each point: droop-compensated joint goals for the hover and every 1 mm step down to the search bottom
    (normal branch, continuity, no branch jump), the joint path from ``q_start`` to the hover checked by the trajectory
    guard, every TCP inside ``zone`` with 5 mm, and the force per mm of overshoot."""
    from .autonomy import DEFAULT_WORKSPACE
    from .table_guard import check_joint_limits, check_trajectory

    zone = zone or DEFAULT_WORKSPACE
    out: List[PointPlan] = []
    q_prev = np.asarray(q_start, dtype=np.float64)
    for xy in points_xy:
        best: Optional[PointPlan] = None
        why = []
        for yaw in yaws_deg:
            hover_tcp_z = table_est_z + HOVER_ABOVE_M + PAD_BOTTOM_Z
            Th = tool_down(xy, hover_tcp_z, math.radians(yaw))
            if zone.reject_reason([xy[0], xy[1], max(zone.zmin, Th[2, 3])]) is not None:
                why.append(f"yaw {yaw}: hover outside the zone")
                continue
            m = 0.005
            if not (zone.xmin + m <= xy[0] <= zone.xmax - m and zone.ymin + m <= xy[1] <= zone.ymax - m):
                why.append("point closer than 5 mm to the zone's x/y limits")
                continue
            # the path start -> HIGH hover (joint line, transit rules), then straight down to the hover; both guarded
            Thh = tool_down(xy, table_est_z + HIGH_HOVER_ABOVE_M + PAD_BOTTOM_Z, math.radians(yaw))
            qhh, ihh = gm.compensate(Thh, q0=q_prev, orient=True)
            if qhh is None:
                why.append(f"yaw {yaw}: high hover {ihh.get('reason')}")
                continue
            qh, ih = gm.compensate(Th, q0=qhh, orient=True, continuity=True)
            if qh is None:
                why.append(f"yaw {yaw}: hover {ih.get('reason')}")
                continue
            reps, refused = [], None
            for nm, qa, qb in (("touchoff_to_high_hover", q_prev, qhh), ("touchoff_down_to_hover", qhh, qh)):
                n = max(2, int(np.ceil(np.max(np.abs(qb - qa)) / 0.01)))
                path = np.array([qa + (qb - qa) * k / n for k in range(n + 1)])
                bad = check_joint_limits(scene, "left", path)
                rep = None if bad else check_trajectory(scene, gm.model, list(path), gravity=gm, name=nm)
                if bad or not rep.ok:
                    refused = f"{nm}: {bad or rep.reason[:120]}"
                    break
                reps.append(rep)
            if refused:
                why.append(f"yaw {yaw}: {refused}")
                continue
            rep = min(reps, key=lambda r: r.min_clearance_m)
            steps_q, steps_z, q = [], [], qh
            z = hover_tcp_z
            ok = True
            while z > table_est_z + PAD_BOTTOM_Z - SEARCH_BELOW_M - 1e-9:
                z -= STEP_M
                qs, info = gm.compensate(tool_down(xy, z, math.radians(yaw)), q0=q, orient=True, continuity=True)
                if qs is None or float(np.max(np.abs(qs - q))) > 0.05:
                    ok = False
                    why.append(f"yaw {yaw}: step to tcp z {z:.4f}: {None if qs is None else 'branch jump'}")
                    break
                steps_q.append([float(v) for v in qs])
                steps_z.append(z - PAD_BOTTOM_Z)
                q = qs
            if not ok:
                continue
            pp = PointPlan(xy=(float(xy[0]), float(xy[1])), yaw_deg=float(yaw), q_hover=[float(v) for v in qh],
                           steps_q=steps_q, steps_tip_z=steps_z, hover_tip_z=hover_tcp_z - PAD_BOTTOM_Z,
                           hover_guard_mm=round(rep.min_clearance_m * 1e3, 1),
                           force_n_per_mm=round(force_per_mm(gm, steps_q[len(steps_q) // 2] if steps_q else qh), 3),
                           joint_margin_rad=round(float(ih.get("margin_rad") or 0.0), 3),
                           q_high_hover=[float(v) for v in qhh])
            if best is None or pp.joint_margin_rad > best.joint_margin_rad:
                best = pp
        if best is None:
            out.append(PointPlan(xy=(float(xy[0]), float(xy[1])), yaw_deg=float("nan"), q_hover=[], steps_q=[],
                                 steps_tip_z=[], hover_tip_z=float("nan"), hover_guard_mm=float("nan"),
                                 force_n_per_mm=float("nan"), joint_margin_rad=float("nan"), ok=False,
                                 reason="; ".join(why[-4:])))
        else:
            out.append(best)
            q_prev = np.asarray(best.q_high_hover or best.q_hover)
    return out


# --------------------------------------------------------------------------- the touch loop (sim and live)
class TouchAbort(Exception):
    pass


@dataclass
class TouchResult:
    xy: Tuple[float, float]
    ok: bool
    table_z: Optional[float] = None
    contact_step: Optional[int] = None
    baseline_mm: Optional[float] = None
    max_residual_mm: Optional[float] = None
    reason: str = ""
    trace: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["table_z"] = None if self.table_z is None else round(self.table_z, 5)
        return d


def touch(arm: Any, plan: PointPlan, table_est_z: float, log: Callable[[str], None] = print) -> TouchResult:
    """One touch. ``arm``: goto(q, seconds) -> None (raises on failure), read() -> dict with tip_z_meas, tip_z_pred,
    lateral_mm (measured vs predicted TCP xy), torque_jump (bool) — settled. Always ends at the hover."""
    res = TouchResult(xy=plan.xy, ok=False)
    try:
        if plan.q_high_hover:
            arm.goto(plan.q_high_hover, 6.0)        # first stop high over the point
        arm.goto(plan.q_hover, 4.0)                 # then straight down to the pre-touch hover
        base = []
        for _ in range(BASELINE_READS):
            r = arm.read()
            base.append((r["tip_z_meas"] - r["tip_z_pred"]) * 1e3)
        r0 = float(np.median(base))
        res.baseline_mm = round(r0, 2)
        if abs(r0) > ABORT_BASELINE_MM:
            raise TouchAbort(f"hover baseline {r0:.1f} mm (model or encoder off; limit {ABORT_BASELINE_MM})")
        over = 0
        for k, q in enumerate(plan.steps_q):
            arm.goto(q, STEP_S)
            r = arm.read()
            dr = (r["tip_z_meas"] - r["tip_z_pred"]) * 1e3 - r0
            res.trace.append({"step": k, "tip_z_cmd": round(plan.steps_tip_z[k], 4),
                              "tip_z_meas": round(r["tip_z_meas"], 5), "residual_mm": round(dr, 2)})
            res.max_residual_mm = round(max(res.max_residual_mm or 0.0, dr), 2)
            if r.get("torque_jump"):
                raise TouchAbort(f"joint torque jump at step {k}")
            if abs(r.get("lateral_mm", 0.0)) > ABORT_LATERAL_MM:
                raise TouchAbort(f"sideways residual {r['lateral_mm']:.1f} mm at step {k} (limit {ABORT_LATERAL_MM})")
            if dr > ABORT_PRESS_MM:
                raise TouchAbort(f"residual {dr:.1f} mm at step {k}: pressing harder than planned")
            if dr >= CONTACT_MM:
                over += 1
                if over == 1:
                    first = (k, r["tip_z_meas"])
                if over >= 2:
                    k0, z0 = first
                    if z0 > table_est_z + ABORT_HIGH_MM * 1e-3:
                        raise TouchAbort(f"contact {(z0 - table_est_z) * 1e3:.1f} mm above the camera's table: "
                                         f"something is in the way")
                    res.ok, res.table_z, res.contact_step = True, float(z0), k0
                    res.reason = f"contact at step {k0}, tip z {z0:.4f} m"
                    break
            else:
                over = 0
        else:
            raise TouchAbort(f"no contact down to {SEARCH_BELOW_M * 1e3:.0f} mm under the camera's table estimate")
    except TouchAbort as exc:
        res.reason = f"ABORT: {exc}"
        log(f"  touch {plan.xy}: {res.reason}")
    finally:
        try:
            arm.goto(plan.q_hover, 3.0)            # straight back up
            if plan.q_high_hover:
                arm.goto(plan.q_high_hover, 4.0)
        except Exception as exc:  # noqa: BLE001
            res.ok = False
            res.reason += f"; return to hover failed: {exc}"
    return res


# --------------------------------------------------------------------------- results
def fit_plane(points: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """z = a x + b y + c through the touches (least squares); residuals and tilt."""
    P = np.asarray(points, dtype=np.float64)
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    res = P[:, 2] - A @ coef
    tilt = math.degrees(math.atan(math.hypot(coef[0], coef[1])))
    return {"a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2]),
            "residual_mm": [round(float(v) * 1e3, 2) for v in res], "max_residual_mm": round(float(np.max(np.abs(res))) * 1e3, 2),
            "tilt_deg": round(tilt, 3)}


def plane_z(plane: Dict[str, Any], x: float, y: float) -> float:
    return float(plane["a"] * x + plane["b"] * y + plane["c"])


def camera_plane_z(cam: Dict[str, Any], x: float, y: float) -> float:
    """The camera session table: a plane [nx, ny, d] meaning z = nx x + ny y + d if given, else the flat top_z."""
    pl = cam.get("plane")
    if pl and len(pl) == 3:
        return float(pl[0] * x + pl[1] * y + pl[2])
    return float(cam["top_z"])


def camera_vs_robot(cam: Dict[str, Any], plane: Dict[str, Any], points_xy: Sequence[Sequence[float]]) -> Dict[str, Any]:
    d = [(camera_plane_z(cam, x, y) - plane_z(plane, x, y)) * 1e3 for x, y in points_xy]
    return {"camera_minus_robot_mm": [round(v, 2) for v in d], "mean_mm": round(float(np.mean(d)), 2),
            "max_abs_mm": round(float(np.max(np.abs(d))), 2)}


def session_check(cam: Dict[str, Any], fixed: Optional[Dict[str, Any]] = None,
                  points_xy: Optional[Sequence[Sequence[float]]] = None, limit_mm: float = SESSION_CHECK_MM,
                  path: Path = FIXED_PLANE_PATH) -> Dict[str, Any]:
    """Per session: the camera's table vs the fixed (touched) plane at the work-area points. Refuse if any differs by
    more than ``limit_mm``. Without a fixed plane: ok None (the old camera-only rule applies)."""
    if fixed is None:
        if not path.exists():
            return {"ok": None, "reason": "no fixed table plane yet (touch-off not done)"}
        fixed = json.loads(path.read_text())
    plane = fixed["plane"]
    pts = points_xy or fixed.get("points_xy") or DEFAULT_POINTS_XY
    cv = camera_vs_robot(cam, plane, pts)
    ok = cv["max_abs_mm"] <= limit_mm
    return {"ok": ok, **cv, "limit_mm": limit_mm,
            "reason": ("camera table within %.1f mm of the touched plane" % cv["max_abs_mm"]) if ok else
                      ("camera table %.1f mm from the touched plane (limit %.1f): refuse; re-check the camera or "
                       "re-touch" % (cv["max_abs_mm"], limit_mm))}


# --------------------------------------------------------------------------- simulated arm (offline dry run)
class SimArm:
    """Planning-only stand-in: the droop model predicts the free-air fingertip; a rigid table at ``true_table_z``
    stops it. Encoder noise ``noise_mm``. Optional obstacle height at a point, sideways slip or a torque jump."""

    def __init__(self, gm: Any, true_table_z: float, *, noise_mm: float = 0.1, seed: int = 0,
                 obstacle_z: Optional[float] = None, lateral_mm: float = 0.0, torque_jump_at: Optional[int] = None,
                 model_error_mm: float = 0.0) -> None:
        self.gm, self.table = gm, float(true_table_z)
        self.rng = np.random.default_rng(seed)
        self.noise = noise_mm * 1e-3
        self.obstacle = obstacle_z
        self.lateral, self.jump_at, self.err = lateral_mm, torque_jump_at, model_error_mm * 1e-3
        self.q = None
        self.n = 0
        self.history: List[Tuple[str, List[float]]] = []

    def goto(self, q: Sequence[float], seconds: float) -> None:
        self.q = np.asarray(q, dtype=np.float64)
        self.n += 1
        self.history.append(("goto", [float(v) for v in q]))

    def read(self) -> Dict[str, Any]:
        q = self.q
        T = self.gm.model.tcp_pose(q - self.gm.predict(q).dq)
        z_pred = tip_z(T)
        floor = self.table if self.obstacle is None else max(self.table, self.obstacle)
        z_meas = max(z_pred + self.err, floor) + float(self.rng.normal(0.0, self.noise))
        return {"tip_z_meas": z_meas, "tip_z_pred": z_pred, "lateral_mm": self.lateral,
                "torque_jump": self.jump_at is not None and self.n >= self.jump_at}


__all__ = ["plan_points", "touch", "fit_plane", "camera_vs_robot", "session_check", "SimArm", "PointPlan",
           "TouchResult", "force_per_mm", "DEFAULT_POINTS_XY", "FIXED_PLANE_PATH"]
