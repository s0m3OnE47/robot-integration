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

import copy
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline import hand_correction

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = Path(__file__).resolve().parent / "model" / "openarm_left_arm.urdf"
# Both arms; needed for the right arm (the single-arm file only has the left).
BIMANUAL_URDF = Path(__file__).resolve().parent / "model" / "openarm_v10_bimanual.urdf"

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
    """Kinematics + inertials of one arm chain, straight from the URDF.

    ``q`` is always in encoder angles. When the URDF carries the left-hand correction (``pipeline.hand_correction``),
    :meth:`fk` returns where the links really are, load-dependent bend included, and :attr:`rigid` is the same arm
    without the bend: what MoveIt and cuRobo see. Without the correction both are the plain model."""

    def __init__(self, urdf: Optional[Path] = None, *, arm: str = "left") -> None:
        if arm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        self.arm = arm
        if urdf is None:
            urdf = DEFAULT_URDF if arm == "left" else BIMANUAL_URDF
        path = Path(urdf)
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

        self._fk_static: Optional[Dict[str, np.ndarray]] = None
        self._fk_moving: List[Any] = []
        self.joint_names = [f"openarm_{arm}_joint{i}" for i in range(1, 8)]
        self.tcp_link = f"openarm_{arm}_hand_tcp"
        self._joint_to_link = {
            ln.joint_name: name for name, ln in self.links.items()
            if ln.joint_name in self.joint_names
        }
        if len(self._joint_to_link) != 7:
            raise RuntimeError(f"expected 7 arm joints, found {self._joint_to_link}")
        # chain order, root -> tip, for FK
        self.chain: List[str] = []
        cur = self.tcp_link
        while cur in self.links and self.links[cur].parent is not None:
            self.chain.append(cur)
            cur = self.links[cur].parent
        self.chain.reverse()
        lo, hi = np.full(7, -np.pi), np.full(7, np.pi)
        for k, jn in enumerate(self.joint_names):
            for j in root.findall("joint"):
                if j.get("name") == jn:
                    lim = j.find("limit")
                    if lim is not None:
                        lo[k] = float(lim.get("lower", -np.pi))
                        hi[k] = float(lim.get("upper", np.pi))
        self._limits = (lo, hi)
        self.correction = (hand_correction.of_model([self.joint_origin(j)[:3, :3] for j in range(7)])
                           if arm == "left" else None)
        # The motor sag and the bend were both fitted with the torques of the arm before the correction.
        self._torque_shift = None if self.correction is None else self.correction.aim.delta
        self._rigid: Optional["ChainModel"] = None

    # -- kinematics ----------------------------------------------------

    @property
    def rigid(self) -> "ChainModel":
        """This arm as MoveIt and cuRobo see it: the URDF alone, without the bend under load."""
        if self.correction is None:
            return self
        if self._rigid is None:
            self._rigid = copy.copy(self)
            self._rigid.correction = None
        return self._rigid

    def link_joints(self, q: Sequence[float], fit: Optional[hand_correction.Fit] = None) -> np.ndarray:
        """Joint values at which the URDF alone puts the links where they really are at encoder angles ``q``.

        Hand these to a checker that knows only the URDF. ``fit`` picks another fit than the one the arm aims with."""
        qv = np.asarray(q, dtype=np.float64).reshape(7)
        if self.correction is None:
            return qv
        return self._link_joints(qv, fit or self.correction.aim, self.gravity_torques(qv))

    def _link_joints(self, q: np.ndarray, fit: hand_correction.Fit, tau: np.ndarray) -> np.ndarray:
        return q + (self.correction.aim.delta - fit.delta) - fit.bend * tau

    def fk(self, q: Sequence[float]) -> Dict[str, np.ndarray]:
        """Link name -> 4x4 pose in openarm_body_link0, for 7 encoder angles."""
        return self._fk(q if self.correction is None else self.link_joints(q))

    def link_fits(self, q: Sequence[float], load: Optional[Sequence[float]] = None) -> Dict[str, np.ndarray]:
        """{fit name: :meth:`link_joints` of that fit}, or {"": q} without a correction.

        ``load`` is the torque that a held object adds to each joint (N m). The arm bends under it as under its
        own weight, so the hand sits lower than the joint readings say."""
        qv = np.asarray(q, dtype=np.float64).reshape(7)
        if self.correction is None:
            return {"": qv}
        tau = self.gravity_torques(qv)
        if load is not None:
            tau = tau + np.asarray(load, dtype=np.float64).reshape(7)
        return {f.name: self._link_joints(qv, f, tau) for f in self.correction.fits}

    def fk_fits(self, q: Sequence[float], load: Optional[Sequence[float]] = None) -> Dict[str, Dict[str, np.ndarray]]:
        """{fit name: link poses} for every fit of the correction, or {"": poses} without one. For clearances.

        ``load`` as in :meth:`link_fits`."""
        return {name: self._fk(joints) for name, joints in self.link_fits(q, load).items()}

    def _fk(self, q: Sequence[float]) -> Dict[str, np.ndarray]:
        if self._fk_static is None:
            self._build_fk_plan()
        qv = np.asarray(q, dtype=np.float64).reshape(7)
        frames = dict(self._fk_static)
        # Compensation calls this tens of thousands of times per pose, so only
        # the links this arm's joints actually move are recomputed.
        for name, parent, origin, kind, j, axis, K, K2 in self._fk_moving:
            T = frames[parent] @ origin
            if kind == "revolute" and j >= 0:
                M = np.eye(4)
                M[:3, :3] += math.sin(qv[j]) * K + (1.0 - math.cos(qv[j])) * K2
                T = T @ M
            elif kind == "prismatic" and j >= 0:
                M = np.eye(4)
                M[:3, 3] = axis * qv[j]
                T = T @ M
            frames[name] = T
        return frames

    def _build_fk_plan(self) -> None:
        """Split the tree once into links fixed relative to the root and links q moves."""
        children: Dict[str, List[str]] = {}
        for name, link in self.links.items():
            if link.parent is not None:
                children.setdefault(link.parent, []).append(name)
        index = {n: i for i, n in enumerate(self.joint_names)}
        static: Dict[str, np.ndarray] = {self.root_link: np.eye(4)}
        moving = []
        todo = [(self.root_link, False)]
        while todo:
            parent, parent_moves = todo.pop()
            for name in children.get(parent, []):
                link = self.links[name]
                j = index.get(link.joint_name, -1)
                moves = parent_moves or j >= 0
                if moves:
                    K = K2 = None
                    if link.kind == "revolute" and j >= 0:
                        a = link.axis
                        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                        K2 = K @ K
                    moving.append((name, parent, link.origin, link.kind, j, link.axis, K, K2))
                else:
                    # the other arm's joints stay at zero in this model
                    static[name] = static[parent] @ link.origin
                todo.append((name, moves))
        self._fk_static = static
        self._fk_moving = moving

    def tcp_pose(self, q: Sequence[float]) -> np.ndarray:
        return self.fk(q)[self.tcp_link]

    def joint_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        """(lower, upper) per arm joint, from the URDF the model was built from."""
        return self._limits

    def joint_origin(self, j: int) -> np.ndarray:
        """4x4 origin of arm joint ``j`` (0-based), parent -> child at q = 0."""
        return self.links[self._joint_to_link[self.joint_names[j]]].origin.copy()

    def joint_axis(self, j: int) -> np.ndarray:
        return self.links[self._joint_to_link[self.joint_names[j]]].axis.copy()

    def com_points(self, q: Sequence[float], frames: Optional[Dict[str, np.ndarray]] = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """World-frame CoM per link and the matching masses."""
        frames = self.fk(q) if frames is None else frames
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

    def _gravity_plan(self) -> List[Tuple[str, np.ndarray, float, np.ndarray]]:
        """Massive links this arm's joints move: (name, CoM in the link frame, mass, joints above it)."""
        plan = getattr(self, "_grav_plan", None)
        if plan is not None:
            return plan
        index = {n: i for i, n in enumerate(self.joint_names)}
        plan = []
        for name, link in self.links.items():
            if link.mass <= 0.0:
                continue
            above = np.zeros(7, bool)
            cur: Optional[str] = name
            while cur is not None and cur in self.links:
                j = index.get(self.links[cur].joint_name, -1)
                if j >= 0:
                    above[j] = True
                cur = self.links[cur].parent
            if above.any():
                plan.append((name, link.com, float(link.mass), above))
        self._grav_plan = plan
        return plan

    def joint_axes_world(self, q: Sequence[float], frames: Optional[Dict[str, np.ndarray]] = None
                         ) -> Tuple[np.ndarray, np.ndarray]:
        """(7 x 3 joint axes, 7 x 3 joint origins) in openarm_body_link0 at ``q``."""
        frames = self.fk(q) if frames is None else frames
        A, O = np.zeros((7, 3)), np.zeros((7, 3))
        for j, jn in enumerate(self.joint_names):
            T = frames[self._joint_to_link[jn]]
            A[j] = T[:3, :3] @ self.links[self._joint_to_link[jn]].axis
            O[j] = T[:3, 3]
        return A, O

    def gravity_torques(self, q: Sequence[float], *, eps: float = 1e-4) -> np.ndarray:
        """tau_g = dU/dq per joint, ``U = sum m_i * G * z_i``, from one FK (analytic).

        For a revolute joint j with world axis a_j through o_j, a CoM c_i it moves rises at
        (a_j x (c_i - o_j))_z per radian. Equal to :meth:`gravity_torques_fd` (the central
        difference this replaced, 14 FK evaluations) to ~1e-7 N m, about 20x faster."""
        if any(self.links[self._joint_to_link[jn]].kind != "revolute" for jn in self.joint_names):
            return self.gravity_torques_fd(q, eps=eps)
        frames = self._fk_torque(q)
        A, O = self.joint_axes_world(q, frames)
        tau = np.zeros(7)
        for name, com, mass, above in self._gravity_plan():
            T = frames[name]
            c = T[:3, :3] @ com + T[:3, 3]
            d = c[None, :] - O
            rise = A[:, 0] * d[:, 1] - A[:, 1] * d[:, 0]          # z of a_j x (c - o_j)
            tau += np.where(above, mass * G * rise, 0.0)
        return tau

    def _fk_torque(self, q: Sequence[float]) -> Dict[str, np.ndarray]:
        """Link poses the torques are taken at: the arm before the correction, at the same encoder angles."""
        return self._fk(q if self._torque_shift is None else np.asarray(q, dtype=np.float64) + self._torque_shift)

    def gravity_torques_fd(self, q: Sequence[float], *, eps: float = 1e-4) -> np.ndarray:
        """tau_g = dU/dq per joint, by central differences on the CoM heights (reference).

        Seven joints, two FK evaluations each, and no analytic Jacobian to get wrong.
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
        pts, masses = self.com_points(q, self._fk_torque(q))
        return float(np.sum(masses * G * pts[:, 2])), pts

    def tcp_jacobian6(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """(TCP pose, 6x7 geometric Jacobian [linear; angular], world frame) from one FK."""
        if self.correction is not None:   # the bend changes with the joints too, so no single FK holds the answer
            return self.tcp_pose(q), _fd_jacobian6(self, np.asarray(q, dtype=np.float64))
        frames = self.fk(q)
        A, O = self.joint_axes_world(q, frames)
        T = frames[self.tcp_link]
        J = np.zeros((6, 7))
        J[:3] = np.cross(A, T[:3, 3][None, :] - O).T
        J[3:] = A.T
        return T, J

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


# Compensation picks between IK solutions by how far each is from a stop.
MIN_JOINT_MARGIN_RAD = 0.03      # closer than this and the arm cannot hold it: droop and backlash reach the stop
MARGIN_ENOUGH_RAD = 0.15         # beyond this more margin buys nothing, so sag decides


def is_normal_branch(q: Sequence[float], arm: str = "left") -> bool:
    """False for the folded branch (left J1 ~ -3.3, J2 ~ -2.5): arm behind the robot.

    Left J1 uses the same 1.20 rad cap as the V1 URDF and config/static_scene.yaml.
    Only the left arm is characterised; the right is not filtered.
    """
    if arm != "left":
        return True
    v = np.asarray(q, dtype=np.float64).reshape(7)
    return bool(-1.0 < v[0] < 1.20 and v[1] > -1.6)


def normal_seeds(arm: str = "left") -> List[np.ndarray]:
    """IK seeds in the normal branch, spread over elbow and wrist roll."""
    if arm != "left":
        return [np.zeros(7)]
    bases = ((0.0, -0.3, 0.0, 1.0, 0.0, 0.0),
             (0.2, -0.6, 0.6, 1.2, -0.6, 0.2),
             (0.0, 0.0, -0.6, 0.7, 0.6, -0.3),
             # J3 high with the wrist turned: the only family that reaches a top-down
             # yaw near -80 deg at the table (offline sweep 2026-11-05)
             (0.15, -0.55, 1.2, 1.05, -0.6, -0.45))
    # J7 is the tool roll: a yaw +-90 deg away is out of reach of a local solver
    # seeded on the wrong side of it
    return [np.array([*b, j7]) for b in bases for j7 in (1.2, 0.0, -1.2)]


# ------------------------------------------------------------------ droop


@dataclass
class DroopPrediction:
    """Predicted steady-state error for one commanded joint state."""

    q_cmd: np.ndarray
    dq: np.ndarray                 # q_cmd - q_actual (positive = lagging up)
    tcp_error: np.ndarray          # actual - commanded (as the planners see the command), metres, body frame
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
        # The command is the pose the planners aim (no bend), the actual one is the real hand.
        tcp_err = self.model.tcp_pose(q_actual)[:3, 3] - self.model.rigid.tcp_pose(q)[:3, 3]
        return DroopPrediction(q_cmd=q, dq=dq, tcp_error=tcp_err, gravity_torque=tau, kp=self.kp)

    def resting_links(self, q_cmd: Sequence[float]) -> np.ndarray:
        """The arm at rest under command ``q_cmd``, as joint values for a checker that knows only the URDF."""
        q = np.asarray(q_cmd, dtype=np.float64).reshape(7)
        return self.model.link_joints(q - self.predict(q).dq)

    def joint_margin(self, q_cmd: Sequence[float]) -> float:
        """Smallest distance to a joint limit, radians. With the correction the resting arm counts too, not only the
        command: the sag can carry a joint onto a stop that the command keeps clear of."""
        lo, hi = self.model.joint_limits()
        q = np.asarray(q_cmd, dtype=np.float64).reshape(7)
        margin = float(np.min(np.minimum(q - lo, hi - q)))
        if self.model.correction is not None:
            rest = q - self.predict(q).dq
            margin = min(margin, float(np.min(np.minimum(rest - lo, hi - rest))))
        return margin

    def compensate(
        self,
        target_tcp: np.ndarray,
        ik: Optional[Callable[[np.ndarray], Optional[Sequence[float]]]] = None,
        *,
        max_iters: int = 6,
        tol_m: float = 5e-4,
        q0: Optional[Sequence[float]] = None,
        seeded_ik: Optional[Dict[str, Callable[..., Optional[Sequence[float]]]]] = None,
        accept: Optional[Callable[[np.ndarray], bool]] = None,
        min_margin_rad: float = MIN_JOINT_MARGIN_RAD,
        continuity: bool = False,
        orient: bool = False,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Joint command whose *settled* pose matches ``target_tcp``.

        The arm settles at ``p_settled(q) = p_cmd(q) + e(q)``, where
        ``e(q) = p_actual(q) - p_cmd(q)`` is the droop from :meth:`predict`.
        Aim the command at ``T_des - e(q)`` and re-solve IK; ``e`` changes
        slowly with q, so this contracts in 2-3 passes.

        One pose has many solutions and only some can be compensated, so the
        fixed point runs from every seed of every solver and the results compete:
        solutions outside the normal branch or within ``min_margin_rad`` of a stop
        are rejected, then the most joint margin wins (margin above
        ``MARGIN_ENOUGH_RAD`` counts the same), then the least sag. With
        ``continuity`` the least joint travel from ``q0`` decides instead of sag,
        for short approach legs that must not swing the elbow.

        Solvers: the local DLS always; ``ik`` is a legacy unseeded ``ik(T)``;
        ``seeded_ik`` maps a name to ``ik(T, seed)``, e.g. MoveIt's ``/compute_ik``.
        ``accept`` is a final check on a solution, e.g. collision validity.

        ``orient`` compensates the tool orientation too. Droop tilts the settled
        tool about 8 deg; with it off the command keeps the target orientation and
        the hand settles tilted. It also matters for reach: the J7 stop is what
        limits top-down yaw, and aiming off-vertical moves J7 away from it.
        Returns ``(q_cmd or None, info)``; on failure ``info["reason"]`` says which
        solvers and seeds ran and why each result was thrown away.
        """
        T_des = np.asarray(target_tcp, dtype=np.float64).reshape(4, 4)
        q_near = None if q0 is None else np.asarray(q0, dtype=np.float64).reshape(7)
        seeds = normal_seeds(self.model.arm)
        if q_near is not None:
            seeds = [q_near] + seeds

        def dls(T: np.ndarray, seed: np.ndarray) -> Optional[np.ndarray]:
            return solve_ik(self.model.rigid, T, q0=seed)

        solvers: Dict[str, Callable[..., Optional[Sequence[float]]]] = {}
        if ik is None:
            solvers["dls"] = dls
        else:
            solvers["ik"] = lambda T, _seed: ik(T)
        solvers.update(seeded_ik or {})

        tally: Dict[str, Dict[str, Any]] = {}
        found: List[Dict[str, Any]] = []
        for solver_name, solve in solvers.items():
            row = tally.setdefault(solver_name, {
                "seeds": 0, "unreachable": 0, "not_converged": 0, "off_branch": 0,
                "stop_riding": 0, "rejected": 0, "ok": 0, "best_residual_mm": None})
            # an external solver is a service call per iteration: a few seeds only
            use = seeds if solver_name == "dls" else seeds[:1] if solver_name == "ik" else seeds[:4]
            pool = getattr(self, "seed_pool", None)
            # the local DLS fixed points are independent per seed: a SeedPool runs them in parallel processes
            # (the same deterministic computation, so the same results in the same order)
            pre = (pool.fixed_points(T_des, use, max_iters, tol_m, orient)
                   if (pool is not None and solver_name == "dls") else None)
            for k_seed, seed in enumerate(use):
                row["seeds"] += 1
                q_s, residual = (pre[k_seed] if pre is not None
                                 else self._fixed_point(T_des, solve, seed, max_iters, tol_m, orient=orient))
                if q_s is None:
                    row["unreachable"] += 1
                    continue
                if row["best_residual_mm"] is None or residual < row["best_residual_mm"]:
                    row["best_residual_mm"] = round(residual, 1)
                if residual > max(5.0, tol_m * 1000.0):
                    row["not_converged"] += 1
                    continue
                if not is_normal_branch(q_s, self.model.arm):
                    row["off_branch"] += 1
                    continue
                margin = self.joint_margin(q_s)
                if margin < min_margin_rad:
                    row["stop_riding"] += 1
                    continue
                if accept is not None and not accept(q_s):
                    row["rejected"] += 1
                    continue
                row["ok"] += 1
                sag = float(np.linalg.norm(self.predict(q_s).tcp_error))
                travel = 0.0 if q_near is None else float(np.linalg.norm(q_s - q_near))
                found.append({"q": q_s, "residual_mm": residual, "margin": margin, "sag": sag,
                              "travel": travel, "solver": solver_name})

        info: Dict[str, Any] = {"iters": 0, "residual_mm": None, "sag_at_solution_mm": None,
                                "solvers": tally}
        if not found:
            info["reason"] = "cannot compensate: " + "; ".join(
                f"{name}: {r['seeds']} seeds, {r['unreachable']} unreachable, "
                f"{r['not_converged']} not converged (best residual {r['best_residual_mm']} mm), "
                f"{r['off_branch']} off the normal branch, {r['stop_riding']} within "
                f"{min_margin_rad:.2f} rad of a stop, {r['rejected']} rejected"
                for name, r in tally.items())
            return None, info

        def rank(c: Dict[str, Any]) -> Tuple[float, ...]:
            # 5 cm of arm-wide margin steps and 5 mm of sag are below what these
            # numbers can resolve, so they should not decide between solutions
            m = round(min(c["margin"], MARGIN_ENOUGH_RAD) / 0.05)
            if continuity:
                return (-m, c["travel"], c["sag"])
            return (-m, round(c["sag"] / 0.005), c["travel"])

        best = min(found, key=rank)
        q = best["q"]
        pred = self.predict(q)
        info.update({
            "iters": len(found),
            "residual_mm": round(best["residual_mm"], 2),
            "sag_at_solution_mm": round(best["sag"] * 1000.0, 1),
            "margin_rad": round(best["margin"], 3),
            "solver": best["solver"],
            "predicted_droop_mm": [round(float(v) * 1000.0, 2) for v in pred.tcp_error],
            "dq_deg": [round(float(math.degrees(v)), 2) for v in pred.dq],
        })
        return q, info

    def _fixed_point(
        self,
        T_des: np.ndarray,
        solve: Callable[..., Optional[Sequence[float]]],
        seed: np.ndarray,
        max_iters: int,
        tol_m: float,
        orient: bool = False,
    ) -> Tuple[Optional[np.ndarray], float]:
        """``FK(q) + droop(q) = target`` from one seed: (best q, its residual in mm)."""
        q = solve(T_des, seed)
        if q is None:
            return None, float("inf")
        q = np.asarray(q, dtype=np.float64).reshape(7)
        best_q, best_res = q, float("inf")
        for _ in range(max_iters):
            pred = self.predict(q)
            settled = self.model.rigid.tcp_pose(q)[:3, 3] + pred.tcp_error
            residual = float(np.linalg.norm(settled - T_des[:3, 3]) * 1000.0)
            if orient:
                # 1 deg of tool tilt moves the tips about as much as 1 mm of TCP
                R_settled = self.model.tcp_pose(q - pred.dq)[:3, :3]
                residual += math.degrees(float(np.linalg.norm(_rotvec(T_des[:3, :3] @ R_settled.T))))
            if residual < best_res:
                best_q, best_res = q, residual
            if residual <= tol_m * 1000.0:
                break
            T_aim = T_des.copy()
            T_aim[:3, 3] = T_des[:3, 3] - pred.tcp_error
            if orient:
                R_cmd = self.model.rigid.tcp_pose(q)[:3, :3]
                R_settled = self.model.tcp_pose(q - pred.dq)[:3, :3]
                T_aim[:3, :3] = (R_settled @ R_cmd.T).T @ T_des[:3, :3]
            q_next = solve(T_aim, q)
            if q_next is None:
                break
            q = np.asarray(q_next, dtype=np.float64).reshape(7)
        return best_q, best_res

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
        """Model vs measurement, per record and overall.

        The records hold the hand as TF gives it, from the joint readings, so the bend under load is left out here too."""
        rows = []
        errs = []
        tcp = self.model.rigid.tcp_pose
        for i, rec in enumerate(records):
            pred = self.predict(rec.q_cmd)
            sag = tcp(pred.q_cmd - pred.dq)[:3, 3] - tcp(pred.q_cmd)[:3, 3]
            meas = np.asarray(rec.tcp_error, dtype=np.float64).reshape(3) \
                if rec.tcp_error is not None else None
            row = {
                "index": i,
                "q_cmd": [round(float(v), 4) for v in np.asarray(rec.q_cmd).reshape(7)],
                "predicted_mm": [round(float(v) * 1000.0, 1) for v in sag],
                "measured_mm": None if meas is None else [round(float(v) * 1000.0, 1) for v in meas],
            }
            if meas is not None:
                row["residual_mm"] = round(float(np.linalg.norm(sag - meas) * 1000.0), 1)
                errs.append(float(np.linalg.norm(sag - meas)))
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
    limits: bool = True,
    limit_margin: float = 1e-4,
) -> Optional[np.ndarray]:
    """Damped-least-squares IK for the arm, numpy only (no scipy, no ROS).

    Used by :meth:`GravityModel.compensate` and by the offline tooling. It is
    not a substitute for MoveIt's planner - it is a local solver - but a pick
    loop needs "is this pose reachable from here", and this answers that in
    ~1 ms without a ROS graph.
    """
    T_des = np.asarray(target, dtype=np.float64).reshape(4, 4)
    q = np.zeros(7) if q0 is None else np.asarray(q0, dtype=np.float64).reshape(7).copy()
    # URDF limits. Without them the solver happily returns q7 = 2.007 rad against
    # a +-1.5708 limit: the pose looks solved and the command is illegal, so
    # droop compensation would send the arm past a hard stop.
    lo, hi = model.joint_limits() if limits else (None, None)
    if lo is not None:
        q = np.clip(q, lo + limit_margin, hi - limit_margin)
    eps = 1e-5
    for _ in range(iters):
        T = model.tcp_pose(q)
        e = np.concatenate([
            T_des[:3, 3] - T[:3, 3],
            _rotvec(T_des[:3, :3] @ T[:3, :3].T),
        ])
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < tol * 10:
            return q
        # geometric Jacobian from one FK (was 14 FK central differences, same values to ~1e-9)
        _, J = model.tcp_jacobian6(q) if hasattr(model, "tcp_jacobian6") else (None, _fd_jacobian6(model, q, eps))
        A = J @ J.T + damping * np.eye(6)
        try:
            step = J.T @ np.linalg.solve(A, e)
        except np.linalg.LinAlgError:
            return None
        n = float(np.linalg.norm(step))
        if n > max_step_rad:
            step *= max_step_rad / n
        q = q + step
        if lo is not None:
            q = np.clip(q, lo + limit_margin, hi - limit_margin)
    T = model.tcp_pose(q)
    ok = np.linalg.norm(T_des[:3, 3] - T[:3, 3]) < 1e-3
    if ok and lo is not None:
        # a solution sitting exactly on a stop is the solver leaning on the
        # limit to satisfy the pose; treat it as unreachable rather than send it
        if np.any(q <= lo + 2 * limit_margin) or np.any(q >= hi - 2 * limit_margin):
            return None
    return q if ok else None


_POOL_GM: Optional["GravityModel"] = None


def _pool_init(gm: "GravityModel") -> None:
    global _POOL_GM
    gm.seed_pool = None
    _POOL_GM = gm


def _pool_fixed_point(job: Tuple[np.ndarray, np.ndarray, int, float, bool]) -> Tuple[Optional[np.ndarray], float]:
    T_des, seed, max_iters, tol_m, orient = job
    gm = _POOL_GM
    return gm._fixed_point(T_des, lambda T, s: solve_ik(gm.model.rigid, T, q0=s), seed, max_iters, tol_m, orient=orient)


class SeedPool:
    """Worker processes that run :meth:`GravityModel._fixed_point` for many seeds at once.

    ``gm.seed_pool = SeedPool(gm)`` makes ``gm.compensate`` use it for the local DLS solver. Each
    worker holds a copy of ``gm`` (same model and kp), so the results equal the serial ones."""

    def __init__(self, gm: "GravityModel", workers: Optional[int] = None) -> None:
        import multiprocessing as mp
        import os

        n = workers or max(1, min(13, (os.cpu_count() or 2) - 2))
        saved, gm.seed_pool = getattr(gm, "seed_pool", None), None
        try:
            self.pool = mp.get_context("fork").Pool(n, initializer=_pool_init, initargs=(gm,))
        finally:
            gm.seed_pool = saved
        self.workers = n

    def fixed_points(self, T_des: np.ndarray, seeds: Sequence[np.ndarray], max_iters: int, tol_m: float,
                     orient: bool) -> List[Tuple[Optional[np.ndarray], float]]:
        T = np.asarray(T_des, dtype=np.float64)
        return self.pool.map(_pool_fixed_point, [(T, np.asarray(s, dtype=np.float64), max_iters, tol_m, orient)
                                                 for s in seeds], chunksize=1)

    def close(self) -> None:
        self.pool.terminate()
        self.pool.join()


def _fd_jacobian6(model: Any, q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """6x7 central-difference Jacobian (reference, and for models without ``tcp_jacobian6``)."""
    J = np.zeros((6, 7))
    for j in range(7):
        dq = np.zeros(7)
        dq[j] = eps
        Tp = model.tcp_pose(q + dq)
        Tm = model.tcp_pose(q - dq)
        J[:3, j] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps)
        J[3:, j] = _rotvec(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * eps)
    return J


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
