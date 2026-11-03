#!/usr/bin/env python3
"""Gravity droop: predict it, measure it, compensate for it.

Why
---
The v10 hardware interface commands each arm motor with MIT control and a
**torque feed-forward that is hard-coded to 0.0** (``v10_simple_hardware.cpp``
around line 437). At rest the only torque opposing gravity is the stiffness
term, so the arm settles where

    kp * (q_cmd - q_actual) = tau_gravity(q_actual)

with ``kp`` from ``openarm_description/.../control_gains.yaml``
(joints 1-7: 70, 70, 70, 60, 10, 10, 10). That is a *predictable* offset, not
noise: measured on 2026-11-03, a real move landed 65 mm below the commanded
pose (-54 mm x, -38 mm z), i.e. 6.5 deg at the shoulder, which is
``tau_shoulder / kp2 = 7.9 Nm / 70 = 0.113 rad`` for this arm's ~2.5 kg distal
mass at ~0.32 m.

So the model in this module is::

    dq_j        = tau_gravity_j(q) / kp_j          # per joint, at rest
    tcp_error   = J_tcp(q) @ dq                    # ~50-70 mm at the table

and it is used in both directions: to predict the droop at a pose, and to
pre-compensate the command so the *actual* pose lands on the target.

Three ways to fix it, and why this one
--------------------------------------
1. **Torque feed-forward in C++** (``tau = kp*e + kd*e_dot + tau_g(q)``) is the
   physically correct fix and removes the droop instead of hiding it. It needs
   a rebuild of ``openarm_hardware``, a dynamics model on the control loop at
   100 Hz, and a re-verification of every gain. Right answer, wrong week.
2. **Closed-loop correction from perception** (measure the TCP, move by the
   error, repeat) is robust to model error but slow (a re-perceive plus a
   re-plan per iteration) and needs the target in view, which it is not during
   a place.
3. **Command-side compensation from a gravity model** (this module) costs
   nothing at runtime, needs no hardware change, and is testable offline. Its
   accuracy is bounded by the URDF inertials and the kp values, both of which
   are known -- and every measurement the sweep tool takes tightens ``kp``.

Recommended: (3) now, (1) when the hardware interface is next touched, and keep
:func:`fit_kp` so the measured gains replace the nominal ones as soon as the
first sweep lands. ``kp`` is the only free parameter and it is one number per
joint, so a single 8-12 pose sweep identifies it with margin.

What the model cannot see: friction, belt stretch, CAN quantisation, and the
fact that ``kp`` in the Damiao MIT frame is in motor radians. Those show up as
a pose-independent scale error, which is exactly what ``fit_kp`` absorbs.

No ROS is imported here. The model runs anywhere; only the sweep tool needs ROS.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = Path(__file__).resolve().parent / "model" / "openarm_left_arm.urdf"

G = 9.81
LEFT_JOINTS = [f"openarm_left_joint{i}" for i in range(1, 8)]
TCP_LINK = "openarm_left_hand_tcp"

# openarm_description/assets/robot/openarm_v1.0/config/arm/control_gains.yaml
NOMINAL_KP = np.array([70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0])
NOMINAL_KD = np.array([2.75, 2.5, 2.0, 2.0, 0.7, 0.6, 0.5])


# --------------------------------------------------------------------- URDF


def _rpy_to_R(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _origin(el: Optional[ET.Element]) -> np.ndarray:
    T = np.eye(4)
    if el is None:
        return T
    xyz = el.get("xyz")
    rpy = el.get("rpy")
    if xyz:
        T[:3, 3] = [float(v) for v in xyz.split()]
    if rpy:
        T[:3, :3] = _rpy_to_R([float(v) for v in rpy.split()])
    return T


@dataclass
class Link:
    name: str
    parent: Optional[str]
    origin: np.ndarray            # joint origin, parent->child frame
    axis: Optional[np.ndarray]    # rotation axis, None for fixed
    kind: str                     # "revolute" | "prismatic" | "fixed"
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))  # in link frame
    joint_name: str = ""


class ChainModel:
    """Kinematics + inertials of one arm chain, straight from the URDF."""

    def __init__(self, urdf: Optional[Path] = None) -> None:
        path = Path(urdf or DEFAULT_URDF)
        if not path.is_file():
            raise FileNotFoundError(
                f"no URDF at {path}; regenerate with "
                "`python3 tools/curobo_spike/render_urdf.py`"
            )
        root = ET.parse(str(path)).getroot()
        self.links: Dict[str, Link] = {}
        self.root_link = "openarm_body_link0"
        joints = {j.find("child").get("link"): j for j in root.findall("joint")}

        for link_el in root.findall("link"):
            name = link_el.get("name")
            j = joints.get(name)
            parent = j.find("parent").get("link") if j is not None else None
            origin = _origin(j.find("origin")) if j is not None else np.eye(4)
            axis = None
            kind = "fixed"
            if j is not None and j.get("type") in ("revolute", "prismatic"):
                kind = j.get("type")
                a = j.find("axis")
                axis = np.array([float(v) for v in (a.get("xyz") if a is not None else "0 0 1").split()])
                axis = axis / np.linalg.norm(axis)
            inert = link_el.find("inertial")
            mass, com = 0.0, np.zeros(3)
            if inert is not None:
                m = inert.find("mass")
                mass = float(m.get("value")) if m is not None else 0.0
                o = inert.find("origin")
                if o is not None and o.get("xyz"):
                    com = np.array([float(v) for v in o.get("xyz").split()])
            self.links[name] = Link(
                name, parent, origin, axis, kind, mass, com,
                j.get("name") if j is not None else "",
            )

        self.joint_names = [LEFT_JOINTS[i] for i in range(7)]
        self._joint_to_link = {
            ln.joint_name: name for name, ln in self.links.items()
            if ln.joint_name in self.joint_names
        }
        if len(self._joint_to_link) != 7:
            raise RuntimeError(f"expected 7 arm joints, found {self._joint_to_link}")
        # chain order, root -> tip, for FK
        self.chain: List[str] = []
        cur = TCP_LINK
        while cur in self.links and self.links[cur].parent is not None:
            self.chain.append(cur)
            cur = self.links[cur].parent
        self.chain.reverse()

    # -- kinematics ----------------------------------------------------

    def fk(self, q: Sequence[float]) -> Dict[str, np.ndarray]:
        """Link name -> 4x4 pose in openarm_body_link0, for 7 joint values."""
        qv = {n: float(v) for n, v in zip(self.joint_names, np.asarray(q).reshape(7))}
        frames: Dict[str, np.ndarray] = {self.root_link: np.eye(4)}
        todo = [self.root_link]
        while todo:
            parent = todo.pop()
            for name, link in self.links.items():
                if link.parent != parent:
                    continue
                T = frames[parent] @ link.origin
                if link.kind in ("revolute", "prismatic"):
                    v = qv.get(link.joint_name, 0.0)
                    if link.kind == "revolute":
                        a = link.axis
                        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                        M = np.eye(4)
                        M[:3, :3] = np.eye(3) + math.sin(v) * K + (1 - math.cos(v)) * (K @ K)
                        T = T @ M
                    else:
                        M = np.eye(4)
                        M[:3, 3] = link.axis * v
                        T = T @ M
                frames[name] = T
                todo.append(name)
        return frames

    def tcp_pose(self, q: Sequence[float]) -> np.ndarray:
        return self.fk(q)[TCP_LINK]

    def com_points(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """World-frame CoM per link and the matching masses."""
        frames = self.fk(q)
        pts, masses = [], []
        for name, link in self.links.items():
            if link.mass <= 0.0 or name not in frames:
                continue
            T = frames[name]
            p = T[:3, :3] @ link.com + T[:3, 3]
            pts.append(p)
            masses.append(link.mass)
        return np.asarray(pts), np.asarray(masses)

    # -- gravity -------------------------------------------------------

    def gravity_torques(self, q: Sequence[float], *, eps: float = 1e-4) -> np.ndarray:
        """tau_g = dU/dq per joint, by central differences on the CoM heights.

        Seven joints, two FK evaluations each: ~0.2 ms, and no analytic
        Jacobian to get wrong. ``U = sum m_i * G * z_i``.
        """
        q0 = np.asarray(q, dtype=np.float64).reshape(7)
        tau = np.zeros(7)
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = eps
            zp, _ = self._potential(q0 + dq)
            zm, _ = self._potential(q0 - dq)
            tau[j] = (zp - zm) / (2.0 * eps)
        return tau

    def _potential(self, q: np.ndarray) -> Tuple[float, np.ndarray]:
        pts, masses = self.com_points(q)
        return float(np.sum(masses * G * pts[:, 2])), pts

    def tcp_jacobian(self, q: Sequence[float], *, eps: float = 1e-5) -> np.ndarray:
        """3x7 positional Jacobian of the TCP in openarm_body_link0."""
        q0 = np.asarray(q, dtype=np.float64).reshape(7)
        J = np.zeros((3, 7))
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = eps
            pp = self.tcp_pose(q0 + dq)[:3, 3]
            pm = self.tcp_pose(q0 - dq)[:3, 3]
            J[:, j] = (pp - pm) / (2.0 * eps)
        return J


# ------------------------------------------------------------------ droop


@dataclass
class DroopPrediction:
    """Predicted steady-state error for one commanded joint state."""

    q_cmd: np.ndarray
    dq: np.ndarray                 # q_cmd - q_actual (positive = lagging up)
    tcp_error: np.ndarray          # actual - commanded, metres, body frame
    gravity_torque: np.ndarray     # Nm per joint
    kp: np.ndarray

    @property
    def tcp_error_mm(self) -> float:
        return float(np.linalg.norm(self.tcp_error) * 1000.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            "dq_deg": [round(float(math.degrees(v)), 3) for v in self.dq],
            "tcp_error_mm": [round(float(v) * 1000.0, 2) for v in self.tcp_error],
            "tcp_error_norm_mm": round(self.tcp_error_mm, 2),
            "gravity_torque_Nm": [round(float(v), 3) for v in self.gravity_torque],
        }


class GravityModel:
    """Steady-state droop model for one arm, plus its inverse."""

    def __init__(
        self,
        urdf: Optional[Path] = None,
        *,
        kp: Optional[Sequence[float]] = None,
        model: Optional[ChainModel] = None,
    ) -> None:
        self.model = model or ChainModel(urdf)
        self.kp = np.asarray(kp if kp is not None else NOMINAL_KP, dtype=np.float64).reshape(7)
        if np.any(self.kp <= 0):
            raise ValueError("kp must be positive")
        self._cache: Dict[Tuple[float, ...], Tuple[np.ndarray, np.ndarray]] = {}

    # -- forward model -------------------------------------------------

    def predict(self, q_cmd: Sequence[float]) -> DroopPrediction:
        """Where the arm will actually settle when commanded to ``q_cmd``."""
        q = np.asarray(q_cmd, dtype=np.float64).reshape(7)
        tau = self.model.gravity_torques(q)
        dq = tau / self.kp
        # By convention dq = q_cmd - q_actual, so the arm hangs *below* the
        # command: q_actual = q_cmd - dq.
        q_actual = q - dq
        tcp_err = self.model.tcp_pose(q_actual)[:3, 3] - self.model.tcp_pose(q)[:3, 3]
        return DroopPrediction(q_cmd=q, dq=dq, tcp_error=tcp_err, gravity_torque=tau, kp=self.kp)

    def compensate(
        self,
        target_tcp: np.ndarray,
        ik: Optional[Callable[[np.ndarray], Optional[Sequence[float]]]] = None,
        *,
        max_iters: int = 6,
        tol_m: float = 5e-4,
        q0: Optional[Sequence[float]] = None,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Joint command whose *settled* pose matches ``target_tcp``.

        The arm settles at ``p_settled(q) = p_cmd(q) + e(q)``, where
        ``e(q) = p_actual(q) - p_cmd(q)`` is the droop from :meth:`predict`.
        Aim the command at ``T_des - e(q)`` and re-solve IK; ``e`` changes
        slowly with q, so this contracts in 2-3 passes.

        ``ik`` is any callable mapping a 4x4 pose to 7 joint values (None when
        unreachable); the default is the numpy DLS solver in this module.
        Returns ``(q_cmd or None, info)``.
        """
        T_des = np.asarray(target_tcp, dtype=np.float64).reshape(4, 4)
        if ik is None:
            def ik(T):  # noqa: E306 - local solver
                return solve_ik(self.model, T, q0=q0)

        q = ik(T_des)
        info: Dict[str, Any] = {"iters": 0, "residual_mm": None}
        if q is None:
            info["reason"] = "target unreachable before compensation"
            return None, info
        q = np.asarray(q, dtype=np.float64).reshape(7)

        best_q = q
        best_res = float("inf")
        for k in range(max_iters):
            pred = self.predict(q)
            settled = self.model.tcp_pose(q)[:3, 3] + pred.tcp_error
            residual = float(np.linalg.norm(settled - T_des[:3, 3]) * 1000.0)
            info["iters"] = k + 1
            info["residual_mm"] = round(residual, 2)
            if residual < best_res:
                best_q, best_res = q, residual
            if residual <= tol_m * 1000.0:
                break
            T_aim = T_des.copy()
            T_aim[:3, 3] = T_des[:3, 3] - pred.tcp_error
            q_next = ik(T_aim)
            if q_next is None:
                info["reason"] = f"compensated aim unreachable at iter {k}"
                break
            q = np.asarray(q_next, dtype=np.float64).reshape(7)

        pred = self.predict(best_q)
        info["residual_mm"] = round(best_res, 2)
        info["predicted_droop_mm"] = [
            round(float(v) * 1000.0, 2) for v in pred.tcp_error
        ]
        info["dq_deg"] = [round(float(math.degrees(v)), 2) for v in pred.dq]
        return best_q, info

    # -- fitting -------------------------------------------------------

    def fit_kp(
        self,
        records: Sequence["DroopRecord"],
        *,
        kp0: Optional[Sequence[float]] = None,
        iters: int = 3,
    ) -> np.ndarray:
        """Identify kp from measured (commanded, actual) joint states.

        ``tau_g`` depends on the *actual* pose, which is known from the
        measurement, so no iteration over the model is needed for tau. But the
        pose the torque is evaluated at shifts slightly as kp changes, so a few
        passes are cheap and harmless.

        Each record contributes one linear equation per joint:
        ``tau_j(q_actual) = kp_j * dq_j`` with ``dq = q_cmd - q_actual``.
        Least squares with a floor: joints that barely move carry no
        information, so they keep the previous value.
        """
        if not records:
            raise ValueError("no droop records")
        kp = np.asarray(kp0 if kp0 is not None else self.kp, dtype=np.float64).reshape(7)
        for _ in range(max(1, iters)):
            num = np.zeros(7)
            den = np.zeros(7)
            for rec in records:
                q_act = np.asarray(rec.q_actual, dtype=np.float64).reshape(7)
                dq = np.asarray(rec.q_cmd, dtype=np.float64).reshape(7) - q_act
                tau = self.model.gravity_torques(q_act)
                num += tau * dq
                den += dq * dq
            updated = kp.copy()
            # ~4 mrad of total |dq|^2 is the floor for a usable estimate. Joints
            # 5-7 barely move under gravity (the hand is light and close to their
            # axes), so their kp is not identifiable from a droop sweep at all;
            # they keep the previous value instead of fitting noise.
            moved = den > 1e-5
            updated[moved] = num[moved] / den[moved]
            updated = np.clip(updated, 1.0, 2000.0)
            kp = updated
        self.kp = kp
        return kp

    def fit_report(self, records: Sequence["DroopRecord"]) -> Dict[str, Any]:
        """Model vs measurement, per record and overall."""
        rows = []
        errs = []
        for i, rec in enumerate(records):
            pred = self.predict(rec.q_cmd)
            meas = np.asarray(rec.tcp_error, dtype=np.float64).reshape(3) \
                if rec.tcp_error is not None else None
            row = {
                "index": i,
                "q_cmd": [round(float(v), 4) for v in np.asarray(rec.q_cmd).reshape(7)],
                "predicted_mm": [round(float(v) * 1000.0, 1) for v in pred.tcp_error],
                "measured_mm": None if meas is None else [round(float(v) * 1000.0, 1) for v in meas],
            }
            if meas is not None:
                row["residual_mm"] = round(float(np.linalg.norm(pred.tcp_error - meas) * 1000.0), 1)
                errs.append(float(np.linalg.norm(pred.tcp_error - meas)))
            rows.append(row)
        return {
            "kp": [round(float(v), 2) for v in self.kp],
            "records": rows,
            "rms_residual_mm": round(float(np.sqrt(np.mean(np.square(errs)))) * 1000.0, 1) if errs else None,
            "max_residual_mm": round(max(errs) * 1000.0, 1) if errs else None,
        }


@dataclass
class DroopRecord:
    """One measured settle: what we asked for and what the arm did."""

    q_cmd: Sequence[float]
    q_actual: Sequence[float]
    tcp_cmd: Optional[Sequence[float]] = None      # body frame, metres
    tcp_actual: Optional[Sequence[float]] = None

    @property
    def tcp_error(self) -> Optional[np.ndarray]:
        if self.tcp_cmd is None or self.tcp_actual is None:
            return None
        return np.asarray(self.tcp_actual, dtype=np.float64).reshape(3) - np.asarray(
            self.tcp_cmd, dtype=np.float64
        ).reshape(3)

    @property
    def dq(self) -> np.ndarray:
        return np.asarray(self.q_cmd, dtype=np.float64).reshape(7) - np.asarray(
            self.q_actual, dtype=np.float64
        ).reshape(7)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "q_cmd": [round(float(v), 5) for v in np.asarray(self.q_cmd).reshape(7)],
            "q_actual": [round(float(v), 5) for v in np.asarray(self.q_actual).reshape(7)],
            "dq_deg": [round(float(math.degrees(v)), 3) for v in self.dq],
            "tcp_cmd": None if self.tcp_cmd is None else [round(float(v), 5) for v in self.tcp_cmd],
            "tcp_actual": None if self.tcp_actual is None else [round(float(v), 5) for v in self.tcp_actual],
            "tcp_error_mm": None if self.tcp_error is None else
                [round(float(v) * 1000.0, 2) for v in self.tcp_error],
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "DroopRecord":
        return DroopRecord(
            q_cmd=d["q_cmd"],
            q_actual=d["q_actual"],
            tcp_cmd=d.get("tcp_cmd"),
            tcp_actual=d.get("tcp_actual"),
        )


# --------------------------------------------------------------------- IK


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (Rodrigues inverse)."""
    c = (np.trace(R) - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if abs(math.pi - ang) < 1e-6:
        # 180 deg: take the axis from the symmetric part
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        return axis / (np.linalg.norm(axis) + 1e-12) * ang
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (ang / (2.0 * math.sin(ang)))


def solve_ik(
    model: ChainModel,
    target: np.ndarray,
    *,
    q0: Optional[Sequence[float]] = None,
    iters: int = 120,
    tol: float = 1e-4,
    damping: float = 0.02,
    max_step_rad: float = 0.4,
) -> Optional[np.ndarray]:
    """Damped-least-squares IK for the arm, numpy only (no scipy, no ROS).

    Used by :meth:`GravityModel.compensate` and by the offline tooling. It is
    not a substitute for MoveIt's planner - it is a local solver - but a pick
    loop needs "is this pose reachable from here", and this answers that in
    ~1 ms without a ROS graph.
    """
    T_des = np.asarray(target, dtype=np.float64).reshape(4, 4)
    q = np.zeros(7) if q0 is None else np.asarray(q0, dtype=np.float64).reshape(7).copy()
    eps = 1e-5
    for _ in range(iters):
        T = model.tcp_pose(q)
        e = np.concatenate([
            T_des[:3, 3] - T[:3, 3],
            _rotvec(T_des[:3, :3] @ T[:3, :3].T),
        ])
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < tol * 10:
            return q
        J = np.zeros((6, 7))
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = eps
            Tp = model.tcp_pose(q + dq)
            Tm = model.tcp_pose(q - dq)
            J[:3, j] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps)
            J[3:, j] = _rotvec(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * eps)
        A = J @ J.T + damping * np.eye(6)
        try:
            step = J.T @ np.linalg.solve(A, e)
        except np.linalg.LinAlgError:
            return None
        n = float(np.linalg.norm(step))
        if n > max_step_rad:
            step *= max_step_rad / n
        q = q + step
    T = model.tcp_pose(q)
    ok = np.linalg.norm(T_des[:3, 3] - T[:3, 3]) < 1e-3
    return q if ok else None


# ------------------------------------------------------------------ helpers


def table_pose_now(q: Sequence[float]) -> np.ndarray:
    """Convenience for tests/diagnostics: TCP pose at a joint state."""
    return ChainModel().tcp_pose(q)


def summarise(pred: DroopPrediction) -> str:
    return (
        f"dq {np.round(np.degrees(pred.dq), 2).tolist()} deg, "
        f"TCP error {np.round(pred.tcp_error * 1000.0, 1).tolist()} mm "
        f"({pred.tcp_error_mm:.1f} mm)"
    )
