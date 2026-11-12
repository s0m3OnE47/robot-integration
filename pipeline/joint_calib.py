#!/usr/bin/env python3
"""Joint-zero audit for OpenArm v10: gravity, end-stops, signs, mapping.

The problem this solves
-----------------------
"The RViz model and the real arm do not match." RViz draws
``FK_urdf(q_encoder)``. The real arm sits at ``FK_true(q_encoder)``. They agree
only if, for every joint, the encoder reads 0 exactly where the URDF says the
joint is at 0, the sign convention matches, and the CAN id -> joint mapping is
right. On this robot the J1 zero was found to be ~50 deg away from the URDF
zero (fixed with a hand-set origin yaw of +/-0.878 rad); J2-J7 were only ever
"verified by observation".

Method (no motor torque at any point)
-------------------------------------
With the motors **disabled** the arm is limp and the encoders still report.
Two physical references need no fixtures and no trust in any previous
calibration:

1. **Gravity (J1, J2).** A limp arm hanging freely settles where its centre of
   mass is directly below the shoulder axes. The URDF inertials predict that
   equilibrium exactly (:func:`gravity_equilibrium`). The two shoulder motors
   are DM8009s with a 9:1 gearbox, so they back-drive easily; friction leaves a
   small dead band, which is cancelled by letting the arm settle from opposite
   sides (front/back/in/out) and averaging. Measured offset =
   mean(encoder) - predicted(equilibrium).

2. **Mechanical stops (J3-J7, and the near stop of J1, J2, J4).** Turning a
   joint by hand to both of its stops gives a range and a midpoint that do not
   depend on gravity or on how hard the joint was pushed. For symmetric joints
   (J3, J5, J6, J7: +/-90, +/-45 deg) the URDF zero is the midpoint.

Plus two cheap integrity checks: during a sweep only the swept channel may
move (CAN mapping), and a "swing forward" / "swing outward" / "bend the elbow"
move must change the encoder in the direction the URDF predicts (sign).

Why not the vendor zero tool alone: it drives each joint into ONE stop and
assumes a nominal travel from there. On this build the J1 back-stop is ~31 deg
behind vertical instead of the assumed 80 deg, which is exactly the ~49-50 deg
J1 error that was later patched in the URDF. Single-stop + nominal-travel is
only as good as the assumption that this robot's stops are where the CAD says.

Applying the result
-------------------
An offset ``delta`` (encoder reads ``delta`` at the true zero) is absorbed in
the URDF joint origin: ``R_origin' = R_origin @ Rot(axis, -delta)``. That is
how the J1 offset is already applied; :func:`origin_rpy_correction` produces
the new ``rpy`` for any joint. Joint limits stay as they are: they are in
encoder space and the vendor calibration makes them stop-referenced. The limit
check below says whether that assumption actually holds on this robot.

No ROS, no CAN in this module. ``scripts/joint_audit.py`` collects the data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .droop import ChainModel

# Verdict thresholds on a per-joint zero error.
OK_DEG = 1.0          # below: leave it alone
FIX_DEG = 3.0         # above: do not run motion until fixed

# Which physical reference applies to each joint (1-based).
#   "gravity": limp hanging equilibrium
#   "both":    two hand-reachable stops, zero = midpoint
#   "near":    only the stop nearest the rest pose is reachable by hand
STOP_KIND = {1: "near", 2: "near", 3: "both", 4: "near", 5: "both", 6: "both", 7: "both"}
GRAVITY_JOINTS = (1, 2)

# Directed moves used for the sign check: (joint, body-frame direction label,
# body axis index, sign of that axis that the label means for the LEFT arm).
# For the right arm "outward" is -y; the code mirrors it.
DIRECTED_MOVES = {
    1: ("swing the whole arm FORWARD (towards the table)", 0, +1.0),
    2: ("swing the whole arm OUTWARD (away from the body, sideways)", 1, +1.0),
    4: ("BEND the elbow (forearm comes forward/up)", 0, +1.0),
}


# --------------------------------------------------------------- rotations


def rot_axis(axis: Sequence[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def rpy_from_R(R: np.ndarray) -> Tuple[float, float, float]:
    """URDF rpy (R = Rz(yaw) Ry(pitch) Rx(roll)) from a rotation matrix."""
    R = np.asarray(R, dtype=np.float64)
    sp = -R[2, 0]
    sp = max(-1.0, min(1.0, sp))
    pitch = math.asin(sp)
    if abs(sp) < 1.0 - 1e-9:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything in yaw
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw


def origin_rpy_correction(model: ChainModel, joint: int, delta: float) -> Tuple[float, float, float]:
    """New URDF origin rpy for 1-based ``joint`` that absorbs an encoder offset.

    ``delta`` = encoder reading at the joint's true zero. The model then draws
    ``R_origin @ Rot(axis, q - delta)`` which is the physical rotation.
    """
    j = joint - 1
    T = model.joint_origin(j)
    R_new = T[:3, :3] @ rot_axis(model.joint_axis(j), -float(delta))
    return rpy_from_R(R_new)


# ----------------------------------------------------------------- gravity


def _hessian(model: ChainModel, q: np.ndarray, free: Sequence[int], eps: float = 1e-4) -> np.ndarray:
    n = len(free)
    H = np.zeros((n, n))
    for a, ja in enumerate(free):
        dq = np.zeros(7)
        dq[ja] = eps
        tp = model.gravity_torques(q + dq)
        tm = model.gravity_torques(q - dq)
        for b, jb in enumerate(free):
            H[b, a] = (tp[jb] - tm[jb]) / (2 * eps)
    return 0.5 * (H + H.T)


def gravity_equilibrium(
    model: ChainModel,
    q_fixed: Sequence[float],
    *,
    free: Sequence[int] = (0, 1),
    q_init: Optional[Sequence[float]] = None,
    iters: int = 30,
) -> np.ndarray:
    """Joint state where a limp arm comes to rest (potential minimum).

    ``q_fixed`` supplies every joint not in ``free`` (0-based indices). The
    initial guess comes from a coarse grid over the free joints unless given.
    """
    q = np.asarray(q_fixed, dtype=np.float64).reshape(7).copy()
    free = list(free)
    if q_init is not None:
        q[free] = np.asarray(q_init, dtype=np.float64).reshape(7)[free]
    else:
        best, best_u = None, float("inf")
        grids = [np.radians(np.arange(-180, 181, 10)) if k == 0 else np.radians(np.arange(-90, 91, 10))
                 for k in range(len(free))]
        for vals in np.array(np.meshgrid(*grids, indexing="ij")).reshape(len(free), -1).T:
            qq = q.copy()
            qq[free] = vals
            u, _ = model._potential(qq)
            if u < best_u:
                best, best_u = qq, u
        q = best
    for _ in range(iters):
        g = model.gravity_torques(q)[free]
        H = _hessian(model, q, free)
        # Levenberg damping keeps the step a descent step if H is not PD yet.
        lam = max(0.0, -float(np.min(np.linalg.eigvalsh(H)))) + 1e-3
        step = -np.linalg.solve(H + lam * np.eye(len(free)), g)
        n = float(np.linalg.norm(step))
        if n > 0.2:
            step *= 0.2 / n
        q[free] += step
        if n < 1e-7:
            break
    return q


def rest_pose(model: ChainModel) -> np.ndarray:
    """The pose a limp arm hangs in according to the current URDF (J3..J7 = 0)."""
    return gravity_equilibrium(model, np.zeros(7))


# --------------------------------------------------------------- analysis


@dataclass
class JointFinding:
    joint: int
    method: str
    delta_rad: Optional[float] = None          # encoder value at the true zero
    uncertainty_rad: Optional[float] = None
    measured: Dict[str, Any] = field(default_factory=dict)
    expected: Dict[str, Any] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)

    @property
    def delta_deg(self) -> Optional[float]:
        return None if self.delta_rad is None else math.degrees(self.delta_rad)

    @property
    def verdict(self) -> str:
        if any(f.startswith("INVALID") for f in self.flags):
            return "INVALID"
        if any(f.startswith(("SIGN", "MAPPING")) for f in self.flags):
            return "WIRING"
        if self.delta_rad is None:
            return "NO-DATA"
        d = abs(self.delta_deg)
        if d < OK_DEG:
            return "OK"
        if d < FIX_DEG:
            return "CORRECT"
        return "WRONG"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "joint": self.joint,
            "method": self.method,
            "delta_rad": None if self.delta_rad is None else round(self.delta_rad, 5),
            "delta_deg": None if self.delta_rad is None else round(self.delta_deg, 3),
            "uncertainty_deg": None if self.uncertainty_rad is None
            else round(math.degrees(self.uncertainty_rad), 3),
            "verdict": self.verdict,
            "measured": self.measured,
            "expected": self.expected,
            "flags": list(self.flags),
        }


def expected_sign(model: ChainModel, joint: int, q_ref: Sequence[float]) -> Optional[float]:
    """+1/-1: sign of dq that produces the labelled directed move at ``q_ref``."""
    spec = DIRECTED_MOVES.get(joint)
    if spec is None:
        return None
    _label, axis, sgn = spec
    if model.arm == "right" and axis == 1:
        sgn = -sgn
    J = model.tcp_jacobian(q_ref)
    d = float(J[axis, joint - 1]) * sgn
    if abs(d) < 1e-4:
        return None
    return 1.0 if d > 0 else -1.0


def directed_label(model: ChainModel, joint: int) -> str:
    return DIRECTED_MOVES[joint][0]


def analyse_gravity(model: ChainModel, settles: Sequence[Sequence[float]]) -> List[JointFinding]:
    """J1/J2 offsets from limp hanging settles (encoder readings, 7 values each)."""
    S = np.asarray(settles, dtype=np.float64).reshape(-1, 7)
    mean = S.mean(axis=0)
    spread = (S.max(axis=0) - S.min(axis=0)) / 2.0 if len(S) > 1 else np.full(7, np.nan)
    # Equilibrium of the MODEL, in model joint space, with the other joints at
    # what the encoders read (their own zero errors only shift the CoM by mm).
    q_eq = gravity_equilibrium(model, mean, q_init=mean)
    out = []
    for j in GRAVITY_JOINTS:
        k = j - 1
        f = JointFinding(
            joint=j, method="gravity",
            delta_rad=float(mean[k] - q_eq[k]),
            uncertainty_rad=None if not np.isfinite(spread[k]) else float(spread[k]),
            measured={"mean_rad": round(float(mean[k]), 5), "n_settles": int(len(S)),
                      "half_spread_deg": None if not np.isfinite(spread[k])
                      else round(math.degrees(float(spread[k])), 3)},
            expected={"equilibrium_rad": round(float(q_eq[k]), 5)},
        )
        bent = float(np.max(np.abs(S[:, 3])))
        if bent > math.radians(5.0):
            # 2026-11-04 field run: elbow stuck at ~80 deg (geared DM4340 holds the
            # forearm), model needed 5 Nm at J1 to stay put -> not a free pendulum
            f.flags.append(f"INVALID: elbow bent {math.degrees(bent):.0f} deg during the settles - "
                           "the arm is not a free pendulum; redo with the elbow straight")
            f.delta_rad = None
            f.uncertainty_rad = None
        elif len(S) < 2:
            f.flags.append("single settle: friction dead band not cancelled")
        elif float(np.max(spread[:2])) < math.radians(0.02):
            # four bit-identical readings mean the arm never moved between them:
            # it was not released from different sides, so this is not a measurement
            f.flags.append("INVALID: settles are identical - the arm was not swung between readings")
            f.delta_rad = None
            f.uncertainty_rad = None
        elif math.degrees(float(spread[k])) > 2.0:
            f.flags.append("settles disagree by > 2 deg: high friction or the arm was held")
        out.append(f)
    return out


def analyse_sweep(
    model: ChainModel,
    joint: int,
    samples: Sequence[Sequence[float]],
    *,
    rest: Optional[Sequence[float]] = None,
    stop_tol_deg: float = 2.0,
) -> JointFinding:
    """One hand sweep of ``joint`` to its stop(s): range, zero, limits, mapping."""
    S = np.asarray(samples, dtype=np.float64).reshape(-1, 7)
    k = joint - 1
    lo_u, hi_u = (float(v[k]) for v in model.joint_limits())
    excursion = S.max(axis=0) - S.min(axis=0)
    mn, mx = float(S[:, k].min()), float(S[:, k].max())
    kind = STOP_KIND[joint]
    f = JointFinding(joint=joint, method=f"stops:{kind}",
                     measured={"min_rad": round(mn, 5), "max_rad": round(mx, 5),
                               "range_deg": round(math.degrees(mx - mn), 2)},
                     expected={"lower_rad": round(lo_u, 5), "upper_rad": round(hi_u, 5),
                               "range_deg": round(math.degrees(hi_u - lo_u), 2)})

    # mapping: the swept channel must be the one that moved most
    biggest = int(np.argmax(excursion))
    if biggest != k and excursion[biggest] > math.radians(5.0):
        f.flags.append(
            f"MAPPING: sweeping J{joint} moved channel J{biggest + 1} most "
            f"({math.degrees(excursion[biggest]):.1f} deg vs {math.degrees(excursion[k]):.1f})")
    if excursion[k] < math.radians(5.0):
        f.flags.append("joint barely moved during its sweep (< 5 deg); no stop data")
        return f

    tol = math.radians(stop_tol_deg)
    if kind == "both":
        mid_meas, mid_urdf = 0.5 * (mn + mx), 0.5 * (lo_u + hi_u)
        f.delta_rad = mid_meas - mid_urdf
        f.uncertainty_rad = math.radians(0.5)
        f.measured["mid_rad"] = round(mid_meas, 5)
        f.expected["mid_rad"] = round(mid_urdf, 5)
        # the vendor tool references the +stop and a nominal travel; report it
        f.measured["delta_from_upper_stop_deg"] = round(math.degrees(mx - hi_u), 2)
        rng_err = math.degrees((mx - mn) - (hi_u - lo_u))
        f.measured["range_error_deg"] = round(rng_err, 2)
        if abs(rng_err) > 10.0:
            f.flags.append(f"range differs from URDF by {rng_err:+.1f} deg: "
                           "midpoint zero is suspect, check for an obstruction or a wrong joint")
        if hi_u > mx + tol + abs(f.delta_rad):
            f.flags.append(f"LIMIT: URDF upper {math.degrees(hi_u):.1f} deg is beyond the measured stop "
                           f"{math.degrees(mx):.1f} deg; MoveIt may drive into the stop")
        if lo_u < mn - tol - abs(f.delta_rad):
            f.flags.append(f"LIMIT: URDF lower {math.degrees(lo_u):.1f} deg is beyond the measured stop "
                           f"{math.degrees(mn):.1f} deg; MoveIt may drive into the stop")
        return f

    # "near": only the stop closest to the rest pose
    r = float(np.asarray(rest if rest is not None else rest_pose(model))[k])
    near_upper = abs(hi_u - r) < abs(r - lo_u)
    stop = mx if near_upper else mn
    limit = hi_u if near_upper else lo_u
    f.measured["near_stop_rad"] = round(stop, 5)
    f.expected["near_limit_rad"] = round(limit, 5)
    f.expected["near_side"] = "upper" if near_upper else "lower"
    beyond = (limit - stop) if near_upper else (stop - limit)
    f.measured["limit_minus_stop_deg"] = round(math.degrees(beyond), 2)
    if joint == 4:
        # J4's 0 is the straight-elbow stop: that IS the zero reference.
        f.delta_rad = stop - limit
        f.uncertainty_rad = math.radians(0.5)
    if beyond > tol:
        f.flags.append(f"LIMIT: URDF {f.expected['near_side']} limit {math.degrees(limit):.1f} deg is "
                       f"{math.degrees(beyond):.1f} deg beyond the measured stop; MoveIt may drive into it")
    return f


def analyse_directed(model: ChainModel, joint: int, start: Sequence[float], end: Sequence[float],
                     *, q_ref: Optional[Sequence[float]] = None) -> JointFinding:
    """Sign check: the operator made the labelled move; did q change as predicted?"""
    s = np.asarray(start, dtype=np.float64).reshape(7)
    e = np.asarray(end, dtype=np.float64).reshape(7)
    d = float(e[joint - 1] - s[joint - 1])
    f = JointFinding(joint=joint, method="directed",
                     measured={"dq_deg": round(math.degrees(d), 2)})
    exp = expected_sign(model, joint, q_ref if q_ref is not None else s)
    f.expected["sign"] = exp
    if abs(d) < math.radians(3.0):
        f.flags.append("moved < 3 deg: sign not observable")
    elif exp is not None and (1.0 if d > 0 else -1.0) != exp:
        f.flags.append(f"SIGN: '{directed_label(model, joint)}' changed J{joint} by "
                       f"{math.degrees(d):+.1f} deg, URDF expects the opposite sign")
    return f


def tcp_effect_mm(model: ChainModel, q_ref: Sequence[float], deltas: Dict[int, float]) -> Dict[str, float]:
    """TCP error at ``q_ref`` caused by each offset, and by all together (mm).

    RViz draws FK(q); the arm is at FK(q - delta).
    """
    q = np.asarray(q_ref, dtype=np.float64).reshape(7)
    p0 = model.tcp_pose(q)[:3, 3]
    out: Dict[str, float] = {}
    qall = q.copy()
    for j, d in sorted(deltas.items()):
        qq = q.copy()
        qq[j - 1] -= d
        qall[j - 1] -= d
        out[f"J{j}"] = round(float(np.linalg.norm(model.tcp_pose(qq)[:3, 3] - p0)) * 1000.0, 1)
    out["all"] = round(float(np.linalg.norm(model.tcp_pose(qall)[:3, 3] - p0)) * 1000.0, 1)
    return out


def reference_work_pose(model: ChainModel) -> np.ndarray:
    """A representative pick pose: upper arm hanging, elbow at 90 deg, wrist neutral."""
    q = rest_pose(model)
    q[3] = math.radians(90.0)
    return q


def combine(findings: Sequence[JointFinding]) -> Dict[int, JointFinding]:
    """One decisive finding per joint: gravity beats stops for J1/J2."""
    best: Dict[int, JointFinding] = {}
    flags: Dict[int, List[str]] = {}
    for f in findings:
        flags.setdefault(f.joint, []).extend(x for x in f.flags if x not in flags.get(f.joint, []))
        cur = best.get(f.joint)
        rank = {"gravity": 0, "stops:both": 1, "stops:near": 2, "directed": 3}
        if f.delta_rad is None and cur is not None:
            continue
        if cur is None or cur.delta_rad is None or rank.get(f.method, 9) < rank.get(cur.method, 9):
            best[f.joint] = f
    for j, f in best.items():
        for x in flags.get(j, []):
            if x not in f.flags:
                f.flags.append(x)
    return best


def analyse(model: ChainModel, data: Dict[str, Any]) -> Dict[str, Any]:
    """Full audit from one recorded session (see ``scripts/joint_audit.py``).

    ``data`` keys (all optional): ``gravity_settles`` (list of 7-vectors),
    ``sweeps`` ({joint: list of 7-vectors}), ``directed`` ({joint: {start, end}}).
    """
    findings: List[JointFinding] = []
    rest = rest_pose(model)
    if data.get("gravity_settles"):
        findings += analyse_gravity(model, data["gravity_settles"])
    for j, samples in (data.get("sweeps") or {}).items():
        findings.append(analyse_sweep(model, int(j), samples, rest=rest))
    for j, se in (data.get("directed") or {}).items():
        findings.append(analyse_directed(model, int(j), se["start"], se["end"], q_ref=se.get("q_ref")))
    best = combine(findings)
    deltas = {j: f.delta_rad for j, f in best.items() if f.delta_rad is not None}
    q_work = reference_work_pose(model)
    corrections = {}
    for j, f in sorted(best.items()):
        if f.delta_rad is None or f.verdict == "OK":
            continue
        rpy = origin_rpy_correction(model, j, f.delta_rad)
        corrections[f"openarm_{model.arm}_joint{j}"] = {
            "delta_rad": round(f.delta_rad, 5),
            "origin_rpy_old": [round(v, 6) for v in rpy_from_R(model.joint_origin(j - 1)[:3, :3])],
            "origin_rpy_new": [round(v, 6) for v in rpy],
        }
    verdicts = [f.verdict for f in best.values()]
    overall = ("INVALID" if "INVALID" in verdicts else
               "WIRING" if "WIRING" in verdicts else "WRONG" if "WRONG" in verdicts
               else "CORRECT" if "CORRECT" in verdicts else "OK" if verdicts else "NO-DATA")
    limit_flags = [x for f in best.values() for x in f.flags if x.startswith("LIMIT")]
    return {
        "arm": model.arm,
        "overall": overall,
        "rest_pose_model_rad": [round(float(v), 5) for v in rest],
        "joints": {str(j): f.to_dict() for j, f in sorted(best.items())},
        "all_findings": [f.to_dict() for f in findings],
        "tcp_error_mm_at_work_pose": tcp_effect_mm(model, q_work, deltas) if deltas else {},
        "work_pose_rad": [round(float(v), 4) for v in q_work],
        "urdf_corrections": corrections,
        "limit_warnings": limit_flags,
    }


def patch_urdf_text(urdf_text: str, corrections: Dict[str, Dict[str, Any]]) -> str:
    """Return URDF text with corrected joint-origin rpy for the listed joints."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(urdf_text)
    for j in root.findall("joint"):
        c = corrections.get(j.get("name"))
        if c is None:
            continue
        o = j.find("origin")
        if o is None:
            o = ET.SubElement(j, "origin", {"xyz": "0 0 0"})
        o.set("rpy", " ".join(f"{v:.6f}" for v in c["origin_rpy_new"]))
    return ET.tostring(root, encoding="unicode")


def render_report(result: Dict[str, Any]) -> str:
    """Human-readable markdown for one arm's audit."""
    lines = [f"## {result['arm']} arm: overall **{result['overall']}**", ""]
    lines.append("| joint | method | offset (deg) | +/- (deg) | verdict | flags |")
    lines.append("|---|---|---|---|---|---|")
    for j, f in result["joints"].items():
        d = "-" if f["delta_deg"] is None else f"{f['delta_deg']:+.2f}"
        u = "-" if f["uncertainty_deg"] is None else f"{f['uncertainty_deg']:.2f}"
        fl = "; ".join(f["flags"]) or ""
        lines.append(f"| J{j} | {f['method']} | {d} | {u} | {f['verdict']} | {fl} |")
    if result.get("tcp_error_mm_at_work_pose"):
        lines += ["", "TCP error these offsets cause at the reference work pose "
                      "(elbow 90 deg), mm: " +
                  ", ".join(f"{k} {v}" for k, v in result["tcp_error_mm_at_work_pose"].items())]
    if result.get("urdf_corrections"):
        lines += ["", "URDF joint-origin corrections (openarm_description):", ""]
        for name, c in result["urdf_corrections"].items():
            lines.append(f"- `{name}` origin rpy {c['origin_rpy_old']} -> **{c['origin_rpy_new']}** "
                         f"(offset {math.degrees(c['delta_rad']):+.2f} deg)")
    if result.get("limit_warnings"):
        lines += ["", "Limit warnings:"] + [f"- {w}" for w in result["limit_warnings"]]
    return "\n".join(lines) + "\n"


__all__ = [
    "OK_DEG", "FIX_DEG", "STOP_KIND", "DIRECTED_MOVES", "rot_axis", "rpy_from_R",
    "origin_rpy_correction", "gravity_equilibrium", "rest_pose", "JointFinding",
    "expected_sign", "directed_label", "analyse_gravity", "analyse_sweep",
    "analyse_directed", "tcp_effect_mm", "reference_work_pose", "combine", "analyse",
    "patch_urdf_text", "render_report",
]
