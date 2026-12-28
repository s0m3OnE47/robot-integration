"""Joint offsets and arm bending from a marker block in the gripper, seen by both head cameras.

The hand has no flat face for a marker, so the gripper holds a small printed block
(``scripts/fiducial_calib.py block``) whose plate carries one ArUco marker on its hand-+x face.

Model, for a pose with measured encoder angles ``q`` and gravity torques ``tau(q)``::

    q_link   = q - delta - c * tau(q)          delta: encoder reading at the true zero, c: bending (rad/Nm)
    corner_i = T_body_hand(q_link) @ T_hand_marker @ corner_i  ->  pixel in the left and the right camera

Fitted: delta J1..J6, c of J1..J3, the marker mount (6) and the camera pose (6). The camera used to be held at its
stored pose; on 2026-12-28 that put the camera's error on the arm (test poses 12.3 mm off, 1.4 mm with it fitted).
A camera that looks further down and a J1 offset look the same to the marker, so the taped table height decides
between them. J7 cannot be told apart from a turned marker, so it stays at its value from the stops; J6 is only
weakly seen and gets a tight prior.

Fixed offset and bending look the same in one pose. They separate because bending follows the load:
the poses differ in how far the arm reaches out.

No ROS in this file. ``run_collect`` gets the executor, camera and prompts passed in.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .table_guard import GuardError, arm_points, densify, joint_trajectory_positions, resolve_scene
from .tag_check import DICT

# --- the block, in the hand frame (x: marker side, y: finger travel, z: out of the hand), metres ---------
# The jaws only have a flat pad at z 80..96 mm, 24 mm wide in x; further in they slope away. So the pads hold
# the boss, and the plate lies across the finger edges (x = 16 mm), close to the pads: the block then hardly
# pulls on the grip. The right way in is "plate on top of the fingers, marker to the ceiling".
MARKER_ID = 0
MARKER_M = 0.056                         # black square
FACE_X = 0.021                           # marker face
PLATE_T = 0.004
PLATE_Y = 0.076
PLATE_Z = (0.064, 0.140)
BOSS_X = (-0.020, FACE_X)
BOSS_Y = 0.040                           # gripped width
BOSS_Z = (0.076, 0.100)
MARKER_Z = 0.5 * (PLATE_Z[0] + PLATE_Z[1])
GRIP_N = (10, 20, 35)                    # per finger: least, usual, most. 35 N is what the motor can hold for long (3 Nm)
CLOSE_SPEED = 0.004                      # m/s per finger: about 5 s to the peg
FINGER_NOTHING, FINGER_PLATE = 0.003, 0.030    # closed completely; caught the 76 mm plate instead of the 40 mm peg

FIT_DELTA = (1, 2, 3, 4, 5, 6)
FIT_BEND = (1, 2, 3)
PIXEL_SIGMA = 0.4
CAM_SD = (0.05, 0.1)                     # how far the stored camera pose may be off: m, rad
SHOULDER_Z = 0.697                       # shoulder motor centre, body frame
TABLE_DROP_M = 0.450                     # shoulder motor centre down to the table top, by tape, 2026-12-27
TABLE_SD_M = 0.003
MIN_POSES = 12
REPEATS, MIN_REPEATS = 5, 3             # poses visited again at the end, to see whether the block slipped
MAX_SLIP_MM = 3.0
LEAN_GOOD_DEG, LEAN_MAX_DEG = 12, 25    # block against the hand: above the first advise, above the second demand a new grip
# The hand was found 34 mm lower than the joints say (2026-12-27), so believed clearance must cover that
SERIES_CLEARANCE_M = 0.080



def rotvec_to_R(r: Sequence[float]) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64).reshape(3)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def make_T(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


_h = MARKER_M / 2
CORNERS = np.array([[-_h, _h, 0], [_h, _h, 0], [_h, -_h, 0], [-_h, -_h, 0]])       # OpenCV order, marker frame
# marker right = hand +y, marker up = hand +z, marker normal = hand +x
NOMINAL_MOUNT = make_T(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float), [FACE_X, 0.0, MARKER_Z])


def block_points() -> np.ndarray:
    """Outer corners of the plate and the boss, hand frame."""
    p = [[x, y, z] for x in (FACE_X - PLATE_T, FACE_X) for y in (-PLATE_Y / 2, PLATE_Y / 2) for z in PLATE_Z]
    b = [[x, y, z] for x in BOSS_X for y in (-BOSS_Y / 2, BOSS_Y / 2) for z in BOSS_Z]
    return np.array(p + b)


# --- camera ----------------------------------------------------------------------------------------------


@dataclass
class StereoCamera:
    K: np.ndarray
    baseline_m: float
    T_body_cam: np.ndarray
    size: Tuple[int, int] = (640, 400)

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64)
        self.T_cam_body = np.linalg.inv(np.asarray(self.T_body_cam, dtype=np.float64))

    def moved(self, x: Sequence[float]) -> "StereoCamera":
        """The same camera shifted by x[:3] and turned about its own centre by the rotation vector x[3:], body axes."""
        T = np.asarray(self.T_body_cam, dtype=np.float64)
        return StereoCamera(self.K, self.baseline_m, make_T(rotvec_to_R(x[3:]) @ T[:3, :3], T[:3, 3] + x[:3]), self.size)

    @property
    def down_deg(self) -> float:
        return math.degrees(math.asin(-float(np.asarray(self.T_body_cam)[2, 2])))

    def project(self, pts_body: np.ndarray) -> np.ndarray:
        """(N,3) body points -> (N,4): uL, vL, uR, vR."""
        p = np.asarray(pts_body) @ self.T_cam_body[:3, :3].T + self.T_cam_body[:3, 3]
        z = p[:, 2]
        u = self.K[0, 0] * p[:, 0] / z + self.K[0, 2]
        v = self.K[1, 1] * p[:, 1] / z + self.K[1, 2]
        return np.stack([u, v, u - self.K[0, 0] * self.baseline_m / z, v], 1)

    def to_dict(self) -> Dict[str, Any]:
        return {"K": self.K.tolist(), "baseline_m": self.baseline_m, "size": list(self.size),
                "T_body_cam": np.asarray(self.T_body_cam).tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StereoCamera":
        return cls(np.array(d["K"]), float(d["baseline_m"]), np.array(d["T_body_cam"]), tuple(d["size"]))

    @classmethod
    def from_params(cls, params: Dict[str, Any], T_body_cam: np.ndarray) -> "StereoCamera":
        from . import calib

        size = calib.stereo_eye_size(params) or (640, 400)
        return cls(calib.get_rectified_K(params), float(calib.get_baseline_m(params)), T_body_cam, tuple(size))


def _corners(img: np.ndarray) -> Optional[np.ndarray]:
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT)),
                                  cv2.aruco.DetectorParameters())
    found, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None
    hits = [c.reshape(4, 2) for c, i in zip(found, ids.ravel()) if int(i) == MARKER_ID]
    if len(hits) != 1:                                     # two of the same marker: which one is in the hand?
        return None
    c = hits[0].astype(np.float32).copy()
    cell = float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1))) / 6.0
    win = int(np.clip(round(0.6 * cell), 2, 5))            # stay inside the one-cell black border
    cv2.cornerSubPix(gray, c, (win, win), (-1, -1),
                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.005))
    return c.astype(np.float64)


def detect(left: np.ndarray, right: np.ndarray, max_row_px: float = 1.5) -> Optional[np.ndarray]:
    """(4,4) uL vL uR vR of the marker corners, or None when either camera does not see it cleanly."""
    a, b = _corners(left), _corners(right)
    if a is None or b is None:
        return None
    if np.abs(a[:, 1] - b[:, 1]).max() > max_row_px or (a[:, 0] - b[:, 0]).min() <= 0:
        return None                                        # rectified images: same row, positive disparity
    return np.hstack([a, b])


def detect_many(frames: Sequence[Tuple[np.ndarray, np.ndarray]], min_seen: int = 5
                ) -> Tuple[Optional[np.ndarray], float]:
    """Median corners over several frames of a still arm, and their spread in pixels."""
    seen = [c for c in (detect(l, r) for l, r in frames) if c is not None]
    if len(seen) < min_seen:
        return None, float("nan")
    A = np.array(seen)
    return np.median(A, axis=0), float(np.sqrt(np.mean(np.var(A, axis=0))))


def triangulate(cam: StereoCamera, px: np.ndarray) -> np.ndarray:
    """(4,4) corner pixels -> (4,3) body points, from the disparity."""
    px = np.asarray(px, dtype=np.float64)
    z = cam.K[0, 0] * cam.baseline_m / (px[:, 0] - px[:, 2])
    v = 0.5 * (px[:, 1] + px[:, 3])
    p = np.stack([(px[:, 0] - cam.K[0, 2]) / cam.K[0, 0] * z, (v - cam.K[1, 2]) / cam.K[1, 1] * z, z], 1)
    T = np.asarray(cam.T_body_cam)
    return p @ T[:3, :3].T + T[:3, 3]


def marker_pose(cam: StereoCamera, px: np.ndarray) -> np.ndarray:
    """T_body_marker: rigid fit of the marker to its triangulated corners."""
    P = triangulate(cam, px)
    c = P.mean(0)
    U, _, Vt = np.linalg.svd(CORNERS.T @ (P - c))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    return make_T(Vt.T @ D @ U.T, c)


def detect_side(frames: Sequence[Tuple[np.ndarray, np.ndarray]], min_seen: int = 3
                ) -> Optional[Tuple[int, np.ndarray]]:
    """The camera that sees the marker best (0 left, 1 right) and its median corners, when both together do not."""
    seen = [[c for c in (_corners(f[k]) for f in frames) if c is not None] for k in (0, 1)]
    k = int(len(seen[1]) > len(seen[0]))
    return (k, np.median(seen[k], axis=0)) if len(seen[k]) >= min_seen else None


def side_normal(cam: StereoCamera, px: np.ndarray) -> Optional[np.ndarray]:
    """Marker normal in the body frame from one picture. Good for telling how the block leans, not for measuring."""
    import cv2

    _n, R, _t, _e = cv2.solvePnPGeneric(CORNERS, np.array(px, dtype=np.float64, order="C"), cam.K, None,
                                        flags=cv2.SOLVEPNP_IPPE_SQUARE)
    normals = [np.asarray(cam.T_body_cam)[:3, :3] @ cv2.Rodrigues(r)[0][:, 2] for r in R]
    return next((n for n in normals if n[2] > 0), None)    # best fit first; the marker faces up, so drop a mirrored one


def lean(normal: np.ndarray, hand: np.ndarray) -> Tuple[float, str]:
    """Angle in degrees between the marker and the hand it sits in, and which edge is too low. Body frame."""
    up = hand[:3, 0]                                       # an upright block has its marker along the hand's x
    d = np.asarray(normal) - up
    x, y = float(d[0]), float(d[1])                        # the marker leans towards its low edge
    edge = ("far edge, away from the robot," if x > 0 else "near edge, next to the robot,") if abs(x) >= abs(y) \
        else f"edge on the robot's {'left' if y > 0 else 'right'}"
    return math.degrees(math.acos(float(np.clip(up @ normal, -1, 1)))), edge


# --- fit -------------------------------------------------------------------------------------------------


@dataclass
class Shot:
    q: np.ndarray                # measured joints, rad
    px: np.ndarray               # (4,4) uL vL uR vR
    name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "q": np.asarray(self.q).tolist(), "px": np.asarray(self.px).tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Shot":
        return cls(np.array(d["q"], dtype=float), np.array(d["px"], dtype=float), d.get("name", ""))


@dataclass
class Fit:
    delta: np.ndarray            # 7, rad: encoder reading at the true zero
    bend: np.ndarray             # 7, rad/Nm
    mount: np.ndarray
    sd_delta: np.ndarray         # 7, rad (nan: not fitted)
    sd_bend: np.ndarray
    rms_px: float
    per_shot_px: List[float] = field(default_factory=list)
    cam: Optional[StereoCamera] = None

    def link_joints(self, model: Any, q: Sequence[float]) -> np.ndarray:
        """Where the links really are at encoder reading ``q``."""
        q = np.asarray(q, dtype=np.float64)
        return q - self.delta - self.bend * model.gravity_torques(q)

    def tip_shift(self, model: Any, q: Sequence[float]) -> np.ndarray:
        """Real minus believed gripper position at encoder reading ``q``, metres, body frame."""
        return model.tcp_pose(self.link_joints(model, q))[:3, 3] - model.tcp_pose(q)[:3, 3]

    def to_dict(self) -> Dict[str, Any]:
        def deg(v: np.ndarray, nd: int = 3) -> Dict[str, Optional[float]]:
            return {f"J{j + 1}": None if not np.isfinite(v[j]) else round(math.degrees(v[j]), nd) for j in range(7)}

        return {"delta_rad": [round(float(v), 6) for v in self.delta], "delta_deg": deg(self.delta),
                "sd_delta_deg": deg(self.sd_delta), "bend_rad_per_nm": [round(float(v), 7) for v in self.bend],
                "bend_deg_per_nm": deg(self.bend, 4), "sd_bend_deg_per_nm": deg(self.sd_bend, 4),
                "T_hand_marker": np.round(self.mount, 6).tolist(), "rms_px": round(self.rms_px, 3),
                "per_shot_px": [round(v, 2) for v in self.per_shot_px]}


class MarkerSolver:
    """Robust least squares on the pixels of both cameras, with weak priors."""

    def __init__(self, model: Any, cam: StereoCamera, *, stops: Optional[Dict[int, float]] = None,
                 sigma_px: float = PIXEL_SIGMA, table_seen: Optional[Sequence[float]] = None,
                 table_z: float = SHOULDER_Z - TABLE_DROP_M) -> None:
        """``table_seen``: a table point as ``cam`` measured it, body frame. ``table_z``: its real height."""
        self.model, self.cam, self.sigma = model, cam, float(sigma_px)
        self.table_z = table_z                             # the point in the camera frame stays true when the camera moves
        self.table_c = None if table_seen is None else (cam.T_cam_body @ np.r_[table_seen, 1.0])
        self.hand = f"openarm_{model.arm}_hand"
        self.fixed = np.zeros(7)
        for j, v in (stops or {}).items():                 # J6 and J7 from their end stops
            self.fixed[j - 1] = v
        self.nd, self.nb = len(FIT_DELTA), len(FIT_BEND)
        self.prior_sd = np.concatenate([[0.1 if j != 6 else math.radians(1.0) for j in FIT_DELTA],
                                        [0.01] * self.nb, [0.03] * 3, [0.5] * 3,
                                        [CAM_SD[0]] * 3, [CAM_SD[1]] * 3])

    def _unpack(self, x: np.ndarray, M0: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StereoCamera]:
        delta, bend = self.fixed.copy(), np.zeros(7)
        for k, j in enumerate(FIT_DELTA):
            delta[j - 1] += x[k]
        for k, j in enumerate(FIT_BEND):
            bend[j - 1] = x[self.nd + k]
        n = self.nd + self.nb
        M = M0.copy()
        M[:3, 3] += x[n:n + 3]
        M[:3, :3] = M0[:3, :3] @ rotvec_to_R(x[n + 3:n + 6])
        return delta, bend, M, self.cam.moved(x[n + 6:])

    def predict(self, q: np.ndarray, tau: np.ndarray, delta: np.ndarray, bend: np.ndarray, M: np.ndarray,
                cam: StereoCamera) -> np.ndarray:
        T = self.model.fk(q - delta - bend * tau)[self.hand] @ M
        return cam.project(CORNERS @ T[:3, :3].T + T[:3, 3])

    def table_height(self, cam: StereoCamera) -> Optional[float]:
        """Where the seen table point really is when the camera is at ``cam``."""
        return None if self.table_c is None else float((np.asarray(cam.T_body_cam) @ self.table_c)[2])

    def _table(self, x: np.ndarray) -> float:
        h = self.table_height(self.cam.moved(x[-6:]))
        return 0.0 if h is None else (h - self.table_z) / TABLE_SD_M

    def _res(self, x: np.ndarray, shots: Sequence[Shot], taus: Sequence[np.ndarray], M0: np.ndarray) -> np.ndarray:
        p = self._unpack(x, M0)
        return np.array([(self.predict(s.q, t, *p) - s.px).ravel() for s, t in zip(shots, taus)]) / self.sigma

    def _jac(self, x: np.ndarray, shots: Sequence[Shot], taus: Sequence[np.ndarray], M0: np.ndarray,
             r0: np.ndarray) -> np.ndarray:
        return np.stack([(self._res(x + e, shots, taus, M0) - r0) / 1e-6 for e in np.eye(len(x)) * 1e-6], 2)

    def solve(self, shots: Sequence[Shot], iters: int = 40) -> Fit:
        if len(shots) < 6:
            raise ValueError("need at least 6 poses")
        taus = [self.model.gravity_torques(s.q) for s in shots]
        # the marker can sit turned in the jaws, so start from what the camera saw
        Ms = [np.linalg.inv(self.model.fk(s.q - self.fixed)[self.hand]) @ marker_pose(self.cam, s.px) for s in shots]
        U, _, Vt = np.linalg.svd(np.sum([M[:3, :3] for M in Ms], axis=0))
        M0 = make_T(U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt, np.median([M[:3, 3] for M in Ms], axis=0))
        W = np.diag(1.0 / self.prior_sd ** 2)
        x, lam = np.zeros(len(self.prior_sd)), 1e-3

        def weights(r: np.ndarray) -> np.ndarray:          # Huber per pose: one bad picture must not bend the rest
            e = np.sqrt(np.mean(r ** 2, axis=1))
            k = 1.5 * max(float(np.median(e)), 0.5)
            return np.minimum(1.0, k / np.maximum(e, 1e-9))

        def cost(x: np.ndarray, r: np.ndarray, w: np.ndarray) -> float:
            return float(np.sum(w * np.sum(r ** 2, 1)) + x @ W @ x + self._table(x) ** 2)

        def table_row(x: np.ndarray) -> np.ndarray:
            return np.array([(self._table(x + e) - self._table(x)) / 1e-6 for e in np.eye(len(x)) * 1e-6])

        r = self._res(x, shots, taus, M0)
        w = weights(r)
        for _ in range(iters):
            J = self._jac(x, shots, taus, M0, r)
            h = table_row(x)
            A = np.einsum("i,ijk,ijl->kl", w, J, J) + W + np.outer(h, h)
            g = np.einsum("i,ijk,ij->k", w, J, r) + W @ x + h * self._table(x)
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            r2 = self._res(x + step, shots, taus, M0)
            if cost(x + step, r2, w) < cost(x, r, w):
                x, r, lam = x + step, r2, max(lam / 4, 1e-9)
                w = weights(r)
                if np.abs(step).max() < 1e-8:
                    break
            else:
                lam *= 6
                if lam > 1e8:
                    break
        J = self._jac(x, shots, taus, M0, r)
        A = np.einsum("i,ijk,ijl->kl", w, J, J)
        scale = max(1.0, float(np.sum(w * np.sum(r ** 2, 1))) / max(1.0, r.size - len(x)))
        sd = np.sqrt(np.diag(np.linalg.inv(A / scale + W + np.outer(table_row(x), table_row(x)))))
        d, b, M, cam = self._unpack(x, M0)
        sd_d, sd_b = np.full(7, np.nan), np.full(7, np.nan)
        sd_d[[j - 1 for j in FIT_DELTA]] = sd[:self.nd]
        sd_b[[j - 1 for j in FIT_BEND]] = sd[self.nd:self.nd + self.nb]
        e = np.sqrt(np.mean((r * self.sigma) ** 2, axis=1))
        return Fit(d, b, M, sd_d, sd_b, float(np.sqrt(np.mean(e ** 2))), [float(v) for v in e], cam)

    def misses_mm(self, fit: Fit, shots: Sequence[Shot]) -> List[float]:
        """How far the predicted marker is from the seen one, at the marker's distance."""
        out, cam = [], fit.cam or self.cam
        for s in shots:
            T = self.model.fk(fit.link_joints(self.model, s.q))[self.hand] @ fit.mount
            d = cam.project(CORNERS @ T[:3, :3].T + T[:3, 3]) - s.px
            depth = float((cam.T_cam_body @ T[:, 3])[2])
            # both cameras, sideways and up/down: rms length of the corner error
            out.append(float(np.sqrt(np.mean(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2 + d[:, 3] ** 2) / 2)
                             * depth / cam.K[0, 0] * 1000))
        return out


def slip_mm(s: MarkerSolver, fit: Fit, pairs: Sequence[Tuple[Shot, Shot]]) -> float:
    """How far the marker moved in the hand between the first and the second visit of the same poses.

    One shift for all pairs, from the *change* of the corners: what a single view gets wrong is much the same on
    both visits and drops out, and several views together fix the depth that one view hardly sees. More pictures of
    one view would not help, each is already the median of ten.
    """
    def px(shot: Shot, x: np.ndarray) -> np.ndarray:
        M = fit.mount @ make_T(rotvec_to_R(x[3:]), x[:3])
        return s.predict(shot.q, s.model.gravity_torques(shot.q), fit.delta, fit.bend, M, fit.cam).ravel()

    zero, eps = np.zeros(6), 1e-5
    A = np.concatenate([np.stack([(px(b, e) - px(b, -e)) / (2 * eps) for e in np.eye(6) * eps], 1) for _a, b in pairs])
    y = np.concatenate([(b.px - a.px).ravel() - px(b, zero) + px(a, zero) for a, b in pairs])
    x = zero
    for _ in range(20):                                    # Huber: one badly found corner must not decide
        e = np.abs(y - A @ x)
        w = np.minimum(1.0, 1.5 * max(float(np.median(e)), 0.05) / np.maximum(e, 1e-9))
        x = np.linalg.lstsq(A * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    return float(np.linalg.norm(x[:3]) * 1000)


def analyse(model: Any, cam: StereoCamera, shots: Sequence[Shot], check: Sequence[Shot], *,
            repeat: Sequence[Shot] = (), stops: Optional[Dict[int, float]] = None,
            pose: Optional[Sequence[float]] = None, table_seen: Optional[Sequence[float]] = None,
            table_z: float = SHOULDER_Z - TABLE_DROP_M) -> Dict[str, Any]:
    """Fit on ``shots``, test on the ``check`` poses the fit never saw, and say whether to trust it."""
    from .joint_calib import reference_work_pose

    s = MarkerSolver(model, cam, stops=stops, table_seen=table_seen, table_z=table_z)
    fit = s.solve(shots)
    q = np.asarray(reference_work_pose(model) if pose is None else pose, dtype=float)
    shift = fit.tip_shift(model, q) * 1000
    only = Fit(fit.delta, np.zeros(7), fit.mount, fit.sd_delta, fit.sd_bend, 0.0).tip_shift(model, q) * 1000
    real = np.r_[model.tcp_pose(fit.link_joints(model, q))[:3, 3], 1.0]     # and where a pickup sees it today
    seen = (np.asarray(cam.T_body_cam) @ fit.cam.T_cam_body @ real)[:3] - model.tcp_pose(q)[:3, 3]
    miss = s.misses_mm(fit, check)
    err = float(np.sqrt(np.mean(np.square(miss)))) if miss else float("nan")
    seen_before = {x.name: x for x in [*shots, *check]}
    pairs = [(seen_before[x.name], x) for x in repeat if x.name in seen_before]
    slip = slip_mm(s, fit, pairs) if len(pairs) >= MIN_REPEATS else None
    problems = []
    if len(shots) < MIN_POSES:
        problems.append(f"only {len(shots)} usable poses, {MIN_POSES} are needed")
    if not miss or not err <= 3.0:
        problems.append("no test poses" if not miss else f"the test poses miss by {err:.1f} mm, more than 3 mm")
    if slip is not None and slip > MAX_SLIP_MM:
        problems.append(f"the marker moved {slip:.1f} mm in the gripper during the series")
    if slip is None:
        problems.append(f"poses measured twice: {len(pairs)}, {MIN_REPEATS} are needed to see whether the block slipped")
    move = np.asarray(fit.cam.T_body_cam)[:3, 3] - np.asarray(cam.T_body_cam)[:3, 3]
    R = np.asarray(fit.cam.T_body_cam)[:3, :3] @ np.asarray(cam.T_body_cam)[:3, :3].T
    turn = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2))))
    if np.linalg.norm(move) > 0.06 or turn > 8:
        problems.append("the camera would be off by more than 6 cm or 8 degrees, which is not believable")
    if table_seen is None:
        problems.append("the table height is missing, so the camera's tilt and J1 cannot be told apart")
    big = [f"J{j + 1}" for j in range(7) if abs(fit.delta[j]) > math.radians(8)]
    if big:
        problems.append(f"{', '.join(big)} would be off by more than 8 degrees, which is not believable")
    if min(fit.bend) < -0.0015:
        problems.append("the fit says a joint bends upward under load, which is not possible")
    return {"ok": not problems, "problems": problems, "fit": fit.to_dict(), "poses": len(shots),
            "test_miss_mm": round(err, 2), "slip_mm": None if slip is None else round(slip, 2), "repeated": len(pairs),
            "tip_shift_mm": [round(float(v), 1) for v in shift],
            "tip_shift_from_offsets_mm": [round(float(v), 1) for v in only],
            "tip_shift_from_bending_mm": [round(float(v), 1) for v in shift - only],
            "camera_sees_mm": [round(float(v) * 1000, 1) for v in seen],
            "camera": {"stored": np.asarray(cam.T_body_cam).tolist(), "fitted": np.asarray(fit.cam.T_body_cam).tolist(),
                       "moved_mm": [round(float(v) * 1000, 1) for v in move], "turned_deg": round(turn, 2),
                       "down_deg_stored": round(cam.down_deg, 1), "down_deg": round(fit.cam.down_deg, 1)},
            "table": None if table_seen is None else {
                "seen": [round(float(v), 4) for v in table_seen], "tape_z": round(table_z, 4),
                "fitted_z": round(s.table_height(fit.cam), 4)},
            "at_joints_deg": [round(math.degrees(v), 1) for v in q]}


# --- poses -----------------------------------------------------------------------------------------------


def settled(gravity: Any, q_cmd: Sequence[float]) -> np.ndarray:
    q = np.asarray(q_cmd, dtype=np.float64)
    return q - gravity.predict(q).dq


def clearance(scene: Any, model: Any, q: Sequence[float]) -> float:
    """Smallest distance of the hand, forearm and block to the static boxes, at settled joints ``q``.

    The lowest of all fits when the model has the left-hand correction (pipeline.hand_correction)."""
    low = []
    for frames in model.fk_fits(q).values():
        pts, radii, _c, _l = arm_points(model, q, frames=frames)
        T = frames[f"openarm_{model.arm}_hand"]
        B = block_points() @ T[:3, :3].T + T[:3, 3]
        d = scene.min_sdf(np.vstack([pts, B]))[0]
        low.append(float((d - np.concatenate([radii, np.zeros(len(B))])).min()))
    return min(low)


def visible(cam: StereoCamera, model: Any, q: Sequence[float], *, border: float = 25.0, max_deg: float = 45.0,
            depth: Tuple[float, float] = (0.28, 0.65)) -> bool:
    """Marker inside both pictures, close enough, and not seen too much from the side."""
    T = model.fk(q)[f"openarm_{model.arm}_hand"] @ NOMINAL_MOUNT
    C = CORNERS @ T[:3, :3].T + T[:3, 3]
    z = (C @ cam.T_cam_body[:3, :3].T + cam.T_cam_body[:3, 3])[:, 2]
    if z.min() < depth[0] or z.max() > depth[1]:
        return False
    px = cam.project(C)
    w, h = cam.size
    if px[:, [0, 2]].min() < border or px[:, [0, 2]].max() > w - border or px[:, 1].min() < border \
            or px[:, 1].max() > h - border:
        return False
    for off in (0.0, cam.baseline_m):
        eye = np.asarray(cam.T_body_cam) @ np.array([off, 0, 0, 1.0])
        v = eye[:3] - T[:3, 3]
        if float(T[:3, 2] @ v) / float(np.linalg.norm(v)) < math.cos(math.radians(max_deg)):
            return False
    return True


def plan_poses(model: Any, cam: StereoCamera, scene: Any, gravity: Any, *, n: int = 20, n_check: int = 4,
               samples: int = 60000, seed: int = 1, accept: Optional[Callable[[np.ndarray], bool]] = None,
               min_clearance: float = SERIES_CLEARANCE_M + 0.02) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Commanded joints: the ``n`` most informative poses, then ``n_check`` spread-out ones for testing."""
    from .joint_calib import reference_work_pose

    rng = np.random.default_rng(seed)
    lo, hi = (v.copy() for v in model.joint_limits())
    for j in range(7):
        a, b = scene.joint_limits.get(f"openarm_{model.arm}_joint{j + 1}", (None, None))
        lo[j], hi[j] = max(lo[j], -9 if a is None else a), min(hi[j], 9 if b is None else b)
    lo, hi = lo + 0.10, hi - 0.10
    ref = reference_work_pose(model)
    Q = ref + np.radians(rng.uniform(-1, 1, (samples, 7)) * np.array([60, 40, 60, 50, 80, 44, 85]))
    Q = Q[np.all((Q > lo) & (Q < hi), axis=1)]
    good = []
    for q in Q:
        if not visible(cam, model, q):                     # quick look first, the settled one costs more
            continue
        s = settled(gravity, q)
        if visible(cam, model, s) and clearance(scene, model, s) >= min_clearance and (accept is None or accept(q)):
            good.append((q, s))
        if len(good) >= 400:
            break
    if len(good) < n + n_check:
        raise RuntimeError(f"only {len(good)} safe poses where both cameras see the marker")
    sol = MarkerSolver(model, cam)
    Js = []
    for _q, s in good:
        shot, x = [Shot(s, np.zeros((4, 4)))], np.zeros(len(sol.prior_sd))
        t = [model.gravity_torques(s)]
        Js.append(sol._jac(x, shot, t, NOMINAL_MOUNT, sol._res(x, shot, t, NOMINAL_MOUNT))[0])
    A, chosen = np.diag(1 / sol.prior_sd ** 2), []
    for _ in range(n):
        Ai = np.linalg.inv(A)
        gain = [-1.0 if i in chosen else np.linalg.slogdet(np.eye(16) + J @ Ai @ J.T)[1] for i, J in enumerate(Js)]
        k = int(np.argmax(gain))
        chosen.append(k)
        A = A + Js[k].T @ Js[k]
    check: List[int] = []
    P = np.array([q for q, _s in good])
    for _ in range(n_check):                               # farthest from everything used so far
        d = np.min([np.linalg.norm(P - P[i], axis=1) for i in chosen + check], axis=0)
        check.append(int(np.argmax(d)))
    return [P[i] for i in chosen], [P[i] for i in check]


def order_poses(start: Sequence[float], poses: Sequence[Tuple[str, np.ndarray]]) -> List[Tuple[str, np.ndarray]]:
    """Always the nearest next pose, so the arm travels less."""
    left, at, out = list(poses), np.asarray(start, dtype=float), []
    while left:
        k = min(range(len(left)), key=lambda i: float(np.abs(left[i][1] - at).max()))
        out.append(left.pop(k))
        at = out[-1][1]
    return out


# --- series ----------------------------------------------------------------------------------------------


class SeriesGuard:
    """The normal trajectory guard, plus a wider distance for the hand and the block while the marker is held."""

    def __init__(self, guard: Any, min_clearance: float = SERIES_CLEARANCE_M) -> None:
        self.guard, self.min_clearance, self.holding = guard, float(min_clearance), False

    def __call__(self, name: str, traj: Any) -> Any:
        rep = self.guard(name, traj)
        if self.holding:
            scene = resolve_scene(self.guard.scene)
            dense, _ = densify(joint_trajectory_positions(traj, self.guard.arm), 0.03)
            low = min(clearance(scene, self.guard.model, settled(self.guard.gravity, q)) for q in dense)
            if low < self.min_clearance:
                raise GuardError(f"{name}: the hand or the marker would come {low * 1000:.0f} mm from the table "
                                 f"(need {self.min_clearance * 1000:.0f} while measuring)")
        return rep


RISE_XYZ = (0.30, 0.30, 0.42)    # where the arm comes up: 12 cm over the usual home, which is only 6 cm over the table
OK, NO_STATE, REFUSED, DECLINED, FAILED = 0, 2, 3, 4, 5
HOLDING = "The arm holds where it is. Do not stop the robot software while it is raised: it goes limp and falls."
GO = "Type GO and press Enter"
AGAIN = "To hold the block again first, type AGAIN."        # the Studio shows a second button for this one


def run_collect(ex: Any, guard: SeriesGuard, look: Callable[[], Tuple[Optional[np.ndarray], float]],
                cam: StereoCamera, poses: Sequence[Tuple[str, np.ndarray]], q_load: np.ndarray, out: Path, *,
                scene_ok: Callable[[], bool], attach: Callable[[bool], bool],
                table_seen: Optional[Sequence[float]] = None,
                look_side: Callable[[], Optional[Tuple[int, np.ndarray]]] = lambda: None,
                ask: Callable[[str], str] = input, log: Callable[[str], None] = print) -> int:
    """Raise the arm, take the block, visit the poses, give the block back. Every part waits for its own GO.

    ``look`` returns the marker corners (or None) of the arm at rest; ``look_side`` what one camera saw in those same
    pictures, to say how the block leans when the two together do not see it. ``attach`` puts the block in MoveIt's hand
    or takes it out. Poses that MoveIt or the guard refuses, or where the marker is not seen, are skipped;
    a move that fails or is stopped after it was sent ends everything, and the arm holds.
    """
    from .autonomy import ExecutionError, FINGER_N_PER_M, NotSent, finger_gap_m

    grip = [float(GRIP_N[1]), 0.0]                         # force, and the finger position with the block

    def answer(text: str) -> str:                          # "GO 25" also sets the grip force
        log(f"{text} {GO}.")
        try:
            word, _, force = ask("> ").strip().upper().partition(" ")
            if force:
                grip[0] = min(max(float(force), GRIP_N[0]), GRIP_N[2])
            return word
        except (EOFError, KeyboardInterrupt, ValueError):
            return ""

    def go(text: str) -> bool:
        return answer(text) == "GO"

    def end(why: str, code: int) -> int:
        log(why)
        log(HOLDING)
        return code

    if ex.current_joints() is None:
        log("REFUSING: no joint positions. Is the robot software running? Nothing was sent.")
        return NO_STATE
    if not scene_ok():
        return end("REFUSING: the table is not in the planner's scene. Nothing was sent.", REFUSED)
    if not go("The LEFT arm rises in front of the robot and stops with the hand level. E-stop in hand."):
        return end("Not GO. Nothing was sent.", DECLINED)
    shots: Dict[str, Shot] = {}
    data: Dict[str, Any] = {"camera": cam.to_dict(), "table_seen": table_seen,
                             "arm": guard.guard.arm, "started": time.strftime("%F %T"),
                            "shots": [], "skipped": [], "repeat": []}

    def save() -> None:
        data["shots"] = [s.to_dict() for s in shots.values()]
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(out)

    def shoot(name: str) -> Optional[Shot]:
        q0 = ex.measured_joints(settle_s=1.5, window_s=0.5)
        px, spread = look()
        q1 = ex.measured_joints(settle_s=0.0, window_s=0.5)
        if q0 is None or q1 is None:
            raise ExecutionError("the joint positions stopped coming")
        if px is None:
            log(f"  {name}: marker not seen by both cameras, skipped")
        elif np.abs(np.subtract(q0, q1)).max() > 0.004:
            log(f"  {name}: the arm was still moving, skipped")
        else:
            log(f"  {name}: measured, picture noise {spread:.2f} px")
            return Shot(0.5 * (np.asarray(q0) + np.asarray(q1)), px, name)
        return None

    def visit(name: str, q: np.ndarray) -> None:
        try:
            ex.move_joints(name, list(q))
        except NotSent:                                    # straight there is not possible: over the loading pose
            ex.move_joints("loading pose", list(q_load))
            ex.move_joints(name, list(q))

    def still_held() -> bool:
        ex.current_joints()
        return ex.finger_position() > grip[1] - 0.5 * grip[0] / FINGER_N_PER_M    # without the block they close further

    def take_block() -> Optional[int]:
        """Close on the block, up to three tries. None when it is held, else the code to end with."""
        for _ in range(3):
            # open, the jaws are 84 mm apart and the plate is 76 mm wide: it only rests on them once they have closed a bit
            if not go("Hold the marker block between the fingertips: marker to the ceiling, peg down between them, plate "
                      "just above the fingers. Hold it by the plate edge that sticks out past the fingertips, and keep "
                      "holding until the gripper has it. The gripper closes slowly until it feels the block."):
                return end("Not GO. The gripper stays open.", DECLINED)
            shut = ex.squeeze(grip[0], CLOSE_SPEED)
            if not shut:
                return end(f"STOPPED: the gripper did not close. {shut.detail}", FAILED)
            grip[1] = ex.finger_position()
            if not shut.stalled or grip[1] < FINGER_NOTHING:
                log("  the gripper closed completely and felt nothing between the fingers, so it opens again")
            else:
                log(f"  it holds something about {finger_gap_m(grip[1]) * 1000:.0f} mm wide, with about {grip[0]:.0f} N "
                    "per finger, and stays closed")
                if grip[1] < FINGER_PLATE:
                    break
                log("  that is wider than the peg: the fingers caught the plate. Hold the block a little higher")
                if not go("Hold the block. The gripper opens."):
                    return end("Not GO. The gripper stays closed.", DECLINED)
            ex.open_gripper()
        else:
            return end("STOPPED: the gripper did not get hold of the block.", FAILED)
        return None

    def seat() -> Tuple[bool, str]:
        """Must the block be held again, and how it sits, in words."""
        hand = guard.guard.model.fk(ex.current_joints())[f"openarm_{guard.guard.arm}_hand"]
        px, _s = look()
        one = None if px is not None else look_side()
        normal = marker_pose(cam, px)[:3, 2] if px is not None else None if one is None else side_normal(cam, one[1])
        if normal is None:
            log("  marker not seen by either camera")
            return True, "The cameras do not see the marker. Check the light and that the marker faces up."
        tilt, edge = lean(normal, hand)
        how = f"The block leans {tilt:.0f} degrees, {edge} too low."
        if px is None:
            eye = ("left", "right")[one[0]]
            how = how.replace("leans", "leans about")      # one picture tells it to about 5 degrees
            log(f"  marker seen well by the {eye} camera only. {how}")
            return True, f"Only the {eye} camera sees the marker well. {how} " + (
                "Hold it level this time." if tilt > LEAN_GOOD_DEG else "Keep your hand and shadows off the marker.")
        off = float(np.linalg.norm(marker_pose(cam, px)[:3, 3] - (hand @ NOMINAL_MOUNT)[:3, 3])) * 1000
        log(f"  marker seen, {off:.0f} mm from where the joints put it, leaning {tilt:.0f} degrees, {edge} low")
        if tilt > LEAN_MAX_DEG:
            return True, f"{how} That is too much, the limit is {LEAN_MAX_DEG}. Hold it level this time."
        if off > 90:
            return True, f"The marker is {off:.0f} mm from where it should be. Put the peg fully between the fingertips."
        return False, how + " Better hold it again." if tilt > LEAN_GOOD_DEG else \
            f"The block sits well, it leans only {tilt:.0f} degrees."

    try:
        ex.unfold_if_needed(RISE_XYZ)
        ex.move_joints("loading pose", list(q_load))
        ex.current_joints()
        if FINGER_NOTHING < ex.finger_position() < 0.040 and not go("Hold what is in the gripper. The gripper opens."):
            return end("Not GO. The gripper stays as it is.", DECLINED)
        if not ex.open_gripper():
            return end("STOPPED: the gripper did not open.", FAILED)
        while True:                                        # until the block sits well; every round waits for a GO
            code = take_block()
            if code is not None:
                return code
            bad, note = seat()
            if not bad:
                if not attach(True):
                    return end("STOPPED: the planner did not accept the block in the hand.", FAILED)
                guard.holding = True
                word = answer(f"{note} {AGAIN} Step back. The arm now visits {len(poses)} poses, slowly, "
                              f"about {max(1, round((len(poses) + REPEATS) / 6))} minutes.")
                if word == "GO":
                    break
                if word != "AGAIN":
                    return end("Not GO. The arm keeps the block.", DECLINED)
                note = ""
            if not go(f"{note} Hold the block. The gripper opens.".strip()):
                return end("Not GO. The arm keeps the block.", DECLINED)
            if not ex.open_gripper():
                return end("STOPPED: the gripper did not open.", FAILED)
            if guard.holding:
                guard.holding = False
                attach(False)
        again: List[Tuple[str, np.ndarray]] = []           # the earliest poses: a later slip shows at all of them
        for i, (name, q) in enumerate(poses, 1):
            log(f"pose {i} of {len(poses)}")
            try:
                visit(name, q)
            except NotSent as exc:
                log(f"  {name}: no safe way there, skipped ({exc})")
                data["skipped"].append({"name": name, "why": str(exc)})
                continue
            if not still_held():
                save()
                attach(False)
                return end("STOPPED: the block is no longer in the gripper.", FAILED)
            s = shoot(name)
            if s is None:
                data["skipped"].append({"name": name, "why": "not measured"})
                continue
            if len(again) < REPEATS:
                again.append((name, q))
            shots[name] = s
            save()
        if again:
            log(f"back to the first {len(again)} poses, to see whether the block slipped")
        for name, q in again:
            try:
                visit(name, q)
            except NotSent as exc:
                log(f"  {name}: no safe way back to it ({exc})")
                continue
            if not still_held():
                save()
                attach(False)
                return end("STOPPED: the block is no longer in the gripper.", FAILED)
            s = shoot(name)
            if s is not None:
                data["repeat"].append(s.to_dict())
                save()
        save()
        ex.move_joints("loading pose", list(q_load))
        log(f"{len(shots)} poses measured. Saved: {out}")
        if not go("Hold the block. The gripper opens."):
            return end("Not GO. The gripper keeps the block.", DECLINED)
        ex.open_gripper()
        guard.holding = False
        attach(False)
    except (ExecutionError, KeyboardInterrupt) as exc:
        ex.abort()
        return end(f"STOPPED: {exc or 'by the keyboard'}", FAILED)
    log("Done. Take the block away, then lower the arm.")
    log(HOLDING)
    return OK


def split(data: Dict[str, Any]) -> Tuple[List[Shot], List[Shot], List[Shot]]:
    """Saved series -> poses to fit, poses to test (named check*), poses measured a second time."""
    s = [Shot.from_dict(d) for d in data["shots"]]
    rep = data.get("repeat") or []
    rep = [rep] if isinstance(rep, dict) else rep           # until 2026-12-28 only the first pose was repeated
    return ([x for x in s if not x.name.startswith("check")], [x for x in s if x.name.startswith("check")],
            [Shot.from_dict(d) for d in rep])


# --- synthetic data, for the tests and the simulator -----------------------------------------------------


def render(cam: StereoCamera, T_body_marker: np.ndarray, *, noise: float = 2.0, seed: int = 0,
           scale: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """What both cameras would see of the marker on a grey background, with blur and noise."""
    import cv2

    from .tag_check import tag_image

    tag = tag_image(MARKER_ID, 240)                        # with its white margin of 1/4 marker
    n = tag.shape[0]
    h = MARKER_M * 0.75
    C = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    px = cam.project(C @ T_body_marker[:3, :3].T + T_body_marker[:3, 3])
    rng, out = np.random.default_rng(seed), []
    w, hh = cam.size
    for c in (px[:, :2], px[:, 2:]):
        # pixel centres sit at whole numbers in OpenCV: shift by half a pixel on both grids
        src = np.array([[-.5, -.5], [n - .5, -.5], [n - .5, n - .5], [-.5, n - .5]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, ((c + 0.5) * scale - 0.5).astype(np.float32))
        big = cv2.warpPerspective(tag, H, (w * scale, hh * scale), flags=cv2.INTER_AREA,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=110)
        img = cv2.GaussianBlur(cv2.resize(big, (w, hh), interpolation=cv2.INTER_AREA), (0, 0), 0.6)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        out.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return out[0], out[1]
