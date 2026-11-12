#!/usr/bin/env python3
"""Fine joint-offset calibration from a fiducial on the hand, seen by the head camera.

Stage 2 of joint calibration (stage 1 is the limp-arm audit in
``pipeline/joint_calib.py``, which catches gross errors to ~1 deg with no
motion). This stage needs the arm to move to ~20 poses and an ArUco/AprilTag
taped to the hand, and gets the offsets to a few tenths of a degree.

Model
-----
For observation i with *measured* encoder angles q_i::

    T_body_tag(i) = FK_hand(q_i - delta) @ T_hand_tag          (prediction)
    T_body_tag(i) = T_body_cam @ T_cam_tag(i)                  (measurement)

Unknowns: ``delta`` (joint offsets, J1..J5) and ``T_hand_tag`` (6 dof: nobody
knows exactly where the tag was taped). ``T_body_cam`` is fixed at the
validated hand-eye (7.7 mm against ground truth); refining it as well would make
the J1 offset unobservable (a camera rotation about the shoulder axis and a J1
offset produce the same images).

Why measured, not commanded, joint angles: the encoders see the gravity sag of
each joint, so droop (65+ mm at the TCP) is not in the residual at all. That
is the main reason this beats "move to a pose and measure where the TCP went".

What cannot be identified, by construction
------------------------------------------
* ``delta_7``: a constant rotation of the last joint is indistinguishable from
  rotating the tag on the hand.
* ``delta_6`` is *weakly* identifiable: the J6 axis is ~0.1 m from the tag and
  only the J7 rotation between them separates it from the tag mount. In
  synthetic trials with 1 deg tag-orientation noise its error was 2-5 deg while
  J1-J5 stayed within ~0.3-0.9 deg. So J6 and J7 are taken from the limp
  audit's stop midpoints (``fixed_delta``) and only J1..J5 are fitted.
* Anything the pose set does not excite. :func:`identifiability` reports the
  singular values of the Jacobian; a parameter whose direction has a singular
  value < 1 % of the largest is flagged, and the planner in
  ``scripts/fiducial_calib.py`` varies every joint by +/-20 deg or more.

Solver: Levenberg-Marquardt with a numerical Jacobian. 12 parameters, ~20
observations x 6 residuals: milliseconds per iteration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .droop import ChainModel


def rotvec_to_R(r: Sequence[float]) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64).reshape(3)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def R_to_rotvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if abs(th - math.pi) < 1e-6:
        # axis from the symmetric part
        A = (R + np.eye(3)) / 2.0
        k = np.sqrt(np.maximum(np.diag(A), 0.0))
        k = k / max(np.linalg.norm(k), 1e-12)
        return k * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return v * th


def make_T(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


@dataclass
class Observation:
    q: np.ndarray            # measured joint angles (7)
    T_cam_tag: np.ndarray    # 4x4, tag in the left camera (rectified, OpenCV frame)
    weight: float = 1.0


@dataclass
class CalibResult:
    delta: np.ndarray                  # 7, rad (unfitted joints are 0)
    T_hand_tag: np.ndarray
    fit_joints: Tuple[int, ...]
    rms_pos_before_mm: float
    rms_pos_after_mm: float
    rms_rot_before_deg: float
    rms_rot_after_deg: float
    std_delta_deg: Dict[int, float]
    singular_values: List[float]
    weak_directions: List[str]
    iterations: int
    per_obs_pos_mm: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "delta_rad": {f"J{j}": round(float(self.delta[j - 1]), 5) for j in range(1, 8)},
            "delta_deg": {f"J{j}": round(math.degrees(float(self.delta[j - 1])), 3) for j in range(1, 8)},
            "std_delta_deg": {f"J{j}": round(v, 3) for j, v in self.std_delta_deg.items()},
            "fit_joints": list(self.fit_joints),
            "T_hand_tag": np.round(self.T_hand_tag, 5).tolist(),
            "rms_pos_mm": {"before": round(self.rms_pos_before_mm, 2), "after": round(self.rms_pos_after_mm, 2)},
            "rms_rot_deg": {"before": round(self.rms_rot_before_deg, 3), "after": round(self.rms_rot_after_deg, 3)},
            "singular_values": [round(v, 5) for v in self.singular_values],
            "weak_directions": self.weak_directions,
            "iterations": self.iterations,
            "per_observation_pos_mm": [round(v, 2) for v in self.per_obs_pos_mm],
        }


class FiducialCalibrator:
    """Least-squares joint offsets + tag mount from fiducial observations."""

    def __init__(self, model: ChainModel, T_body_cam: np.ndarray, *,
                 fit_joints: Sequence[int] = (1, 2, 3, 4, 5),
                 fixed_delta: Optional[Sequence[float]] = None,
                 rot_weight_m_per_rad: float = 0.02) -> None:
        self.model = model
        self.T_body_cam = np.asarray(T_body_cam, dtype=np.float64).reshape(4, 4)
        self.fit_joints = tuple(int(j) for j in fit_joints)
        self.wr = float(rot_weight_m_per_rad)
        # offsets of the joints NOT fitted here, e.g. J6/J7 from the limp audit's
        # stop midpoints (+/-0.5 deg); they are held, not estimated
        self.fixed = np.zeros(7) if fixed_delta is None else np.asarray(fixed_delta, dtype=np.float64).reshape(7)
        self.hand_link = f"openarm_{model.arm}_hand"

    # parameter vector: [delta for fit joints..., tag t (3), tag rotvec (3)]
    def _unpack(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(self.fit_joints)
        delta = self.fixed.copy()
        for k, j in enumerate(self.fit_joints):
            delta[j - 1] = x[k]
        T_ht = make_T(rotvec_to_R(x[n + 3:n + 6]), x[n:n + 3])
        return delta, T_ht

    def predict(self, q: np.ndarray, delta: np.ndarray, T_hand_tag: np.ndarray) -> np.ndarray:
        return self.model.fk(np.asarray(q) - delta)[self.hand_link] @ T_hand_tag

    def residuals(self, x: np.ndarray, obs: Sequence[Observation]) -> np.ndarray:
        delta, T_ht = self._unpack(x)
        out = []
        for o in obs:
            Tp = self.predict(o.q, delta, T_ht)
            Tm = self.T_body_cam @ o.T_cam_tag
            dp = Tp[:3, 3] - Tm[:3, 3]
            dr = R_to_rotvec(Tm[:3, :3].T @ Tp[:3, :3]) * self.wr
            out.append(np.concatenate([dp, dr]) * math.sqrt(o.weight))
        return np.concatenate(out)

    def _jac(self, x: np.ndarray, obs: Sequence[Observation], r0: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        J = np.zeros((len(r0), len(x)))
        for k in range(len(x)):
            xp = x.copy()
            xp[k] += eps
            J[:, k] = (self.residuals(xp, obs) - r0) / eps
        return J

    def initial_tag_mount(self, obs: Sequence[Observation]) -> np.ndarray:
        """T_hand_tag from the observations with delta = 0 (rotation average + mean)."""
        Rs, ts = [], []
        for o in obs:
            T_bh = self.model.fk(o.q)[self.hand_link]
            T_ht = np.linalg.inv(T_bh) @ (self.T_body_cam @ o.T_cam_tag)
            Rs.append(T_ht[:3, :3])
            ts.append(T_ht[:3, 3])
        M = np.sum(Rs, axis=0)
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        return make_T(R, np.mean(ts, axis=0))

    def solve(self, obs: Sequence[Observation], *, iters: int = 50,
              T_hand_tag0: Optional[np.ndarray] = None) -> CalibResult:
        if len(obs) < 4:
            raise ValueError("need at least 4 observations")
        n = len(self.fit_joints)
        T0 = self.initial_tag_mount(obs) if T_hand_tag0 is None else np.asarray(T_hand_tag0)
        x = np.concatenate([np.zeros(n), T0[:3, 3], R_to_rotvec(T0[:3, :3])])
        r = self.residuals(x, obs)
        before = self._stats(x, obs)
        lam = 1e-3
        it = 0
        for it in range(1, iters + 1):
            J = self._jac(x, obs, r)
            A = J.T @ J
            g = J.T @ r
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            x_new = x + step
            r_new = self.residuals(x_new, obs)
            if r_new @ r_new < r @ r:
                x, r = x_new, r_new
                lam = max(lam / 3.0, 1e-9)
                if np.linalg.norm(step) < 1e-9:
                    break
            else:
                lam *= 5.0
                if lam > 1e8:
                    break
        J = self._jac(x, obs, r)
        sv, weak = identifiability(J, self.fit_joints)
        dof = max(1, len(r) - len(x))
        sigma2 = float(r @ r) / dof
        try:
            cov = np.linalg.inv(J.T @ J) * sigma2
            std = {j: math.degrees(math.sqrt(max(cov[k, k], 0.0))) for k, j in enumerate(self.fit_joints)}
        except np.linalg.LinAlgError:
            std = {j: float("inf") for j in self.fit_joints}
        delta, T_ht = self._unpack(x)
        after = self._stats(x, obs)
        return CalibResult(delta=delta, T_hand_tag=T_ht, fit_joints=self.fit_joints,
                           rms_pos_before_mm=before[0], rms_pos_after_mm=after[0],
                           rms_rot_before_deg=before[1], rms_rot_after_deg=after[1],
                           std_delta_deg=std, singular_values=[float(v) for v in sv],
                           weak_directions=weak, iterations=it, per_obs_pos_mm=after[2])

    def _stats(self, x: np.ndarray, obs: Sequence[Observation]) -> Tuple[float, float, List[float]]:
        delta, T_ht = self._unpack(x)
        pe, re = [], []
        for o in obs:
            Tp = self.predict(o.q, delta, T_ht)
            Tm = self.T_body_cam @ o.T_cam_tag
            pe.append(float(np.linalg.norm(Tp[:3, 3] - Tm[:3, 3])) * 1000.0)
            re.append(math.degrees(float(np.linalg.norm(R_to_rotvec(Tm[:3, :3].T @ Tp[:3, :3])))))
        return (float(np.sqrt(np.mean(np.square(pe)))), float(np.sqrt(np.mean(np.square(re)))), pe)


def identifiability(J: np.ndarray, fit_joints: Sequence[int], rel_tol: float = 0.01) -> Tuple[np.ndarray, List[str]]:
    """Singular values of the column-normalised Jacobian and the weak parameters."""
    norms = np.linalg.norm(J, axis=0)
    Jn = J / np.where(norms > 0, norms, 1.0)
    _U, s, Vt = np.linalg.svd(Jn, full_matrices=False)
    names = [f"delta_J{j}" for j in fit_joints] + ["tag_x", "tag_y", "tag_z", "tag_rx", "tag_ry", "tag_rz"]
    weak = []
    for k, sv in enumerate(s):
        if sv < rel_tol * s[0]:
            v = Vt[k]
            top = np.argsort(-np.abs(v))[:2]
            weak.append(f"sv={sv:.2e}: {' + '.join(names[i] for i in top)}")
    return s, weak


def synthetic_observations(model: ChainModel, T_body_cam: np.ndarray, qs: Sequence[Sequence[float]],
                           delta_true: Sequence[float], T_hand_tag: np.ndarray, *,
                           pos_noise_m: float = 0.0, rot_noise_rad: float = 0.0,
                           seed: int = 0) -> List[Observation]:
    """Fake measurements for tests and for planning how many poses are enough."""
    rng = np.random.default_rng(seed)
    hand = f"openarm_{model.arm}_hand"
    inv_cam = np.linalg.inv(np.asarray(T_body_cam))
    out = []
    for q in qs:
        q = np.asarray(q, dtype=np.float64)
        T_true = model.fk(q - np.asarray(delta_true))[hand] @ T_hand_tag
        T_ct = inv_cam @ T_true
        if rot_noise_rad > 0:
            T_ct[:3, :3] = T_ct[:3, :3] @ rotvec_to_R(rng.normal(0, rot_noise_rad, 3))
        if pos_noise_m > 0:
            T_ct[:3, 3] += rng.normal(0, pos_noise_m, 3)
        out.append(Observation(q=q, T_cam_tag=T_ct))
    return out


def sample_calibration_poses(model: ChainModel, n: int, *, spread_deg: float = 25.0,
                             seed: int = 1, accept=None, max_tries: int = 5000) -> List[np.ndarray]:
    """Joint states around the work pose, every joint varied, filtered by ``accept(q)``."""
    from .joint_calib import reference_work_pose

    rng = np.random.default_rng(seed)
    base = reference_work_pose(model)
    base[1] -= math.radians(15.0) * (1 if model.arm == "left" else -1)   # a little outward
    lo, hi = model.joint_limits()
    out: List[np.ndarray] = []
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        q = base + np.radians(rng.uniform(-spread_deg, spread_deg, 7))
        q = np.clip(q, lo + 0.05, hi - 0.05)
        if accept is not None and not accept(q):
            continue
        out.append(q)
    return out


__all__ = ["Observation", "CalibResult", "FiducialCalibrator", "identifiability",
           "synthetic_observations", "sample_calibration_poses", "rotvec_to_R", "R_to_rotvec", "make_T"]
