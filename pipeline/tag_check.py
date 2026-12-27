"""Camera-to-arm (T_body_cam) check from ArUco tags taped on the table at measured body-frame positions.

No arm motion. Each tag (OpenCV DICT_4X4_50, black square side ``size_m``) is detected in the rectified
left image, its pose solved with ``cv2.solvePnP`` (IPPE_SQUARE, rectified K), carried to the body frame
with the current T_body_cam, and compared with where the tag was taped:

* per tag: x / y / z error (mm) and yaw error (deg); z is checked against the measured table top;
* with >= 2 tags: the best rigid 2D correction (dx, dy, dyaw) that maps the observed tag centres onto
  the taped ones (Kabsch in the table plane) and the residual after it. A large residual means the
  tape positions disagree with each other, not the camera.

Tape accuracy (~2 mm, ~0.5 deg) bounds what this can prove. The arm-observed method
(scripts/fiducial_calib.py, tag held by the gripper) checks the camera against the arm itself and needs motion.

    python3 scripts/table_tag_check.py --capture outputs/grasp_runs/<run> --size 0.080 \
        --tag 1:0.300,0.150,0 --tag 2:0.300,-0.050,0
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DICT = "DICT_4X4_50"


@dataclass
class TagObs:
    id: int
    xyz_body: List[float]
    yaw_deg: float
    reproj_px: float


@dataclass
class TagCheck:
    ok: bool
    reason: str
    tags: List[Dict] = field(default_factory=list)
    correction: Optional[Dict[str, float]] = None


def detect_tags(img_bgr: np.ndarray, K: np.ndarray, size_m: float, T_body_cam: np.ndarray) -> List[TagObs]:
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return []
    s = size_m / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)  # OpenCV corner order
    T = np.asarray(T_body_cam, dtype=np.float64)
    out = []
    for c, i in zip(corners, ids.ravel()):
        ref = c.reshape(4, 2).astype(np.float32).copy()
        cv2.cornerSubPix(gray, ref, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        img_pts = ref.astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img_pts, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rvec)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - img_pts, axis=1)))
        Tc = np.eye(4)
        Tc[:3, :3], Tc[:3, 3] = R, tvec.ravel()
        Tb = T @ Tc
        xa = Tb[:3, 0]  # tag +x (from corner 0 to corner 1: the marker's "right")
        out.append(TagObs(int(i), [float(v) for v in Tb[:3, 3]], math.degrees(math.atan2(xa[1], xa[0])), err))
    return out


def _kabsch2d(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, float]:
    """Rotation angle (rad), translation and rms residual mapping src -> dst (N x 2)."""
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    ang = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    Rm = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    t = cd - Rm @ cs
    res = float(np.sqrt(np.mean(np.sum((src @ Rm.T + t - dst) ** 2, axis=1))))
    return ang, t, res


def check_tags(obs: Sequence[TagObs], taped: Dict[int, Tuple[float, float, float]], *, table_z: Optional[float] = None,
               max_xy_mm: float = 5.0, max_yaw_deg: float = 1.0) -> TagCheck:
    """``taped``: id -> (x, y, yaw_deg) measured on the table, body frame."""
    seen = {o.id: o for o in obs}
    rows, src, dst = [], [], []
    for i, (x, y, yaw) in taped.items():
        o = seen.get(int(i))
        if o is None:
            rows.append({"id": int(i), "seen": False})
            continue
        dyaw = (o.yaw_deg - yaw + 180) % 360 - 180
        r = {"id": int(i), "seen": True, "dx_mm": (o.xyz_body[0] - x) * 1e3, "dy_mm": (o.xyz_body[1] - y) * 1e3,
             "dyaw_deg": dyaw, "reproj_px": o.reproj_px}
        if table_z is not None:
            r["dz_vs_table_mm"] = (o.xyz_body[2] - table_z) * 1e3
        rows.append(r)
        src.append(o.xyz_body[:2])
        dst.append([x, y])
    seen_rows = [r for r in rows if r["seen"]]
    if not seen_rows:
        return TagCheck(False, "no taped tag was detected", rows)
    corr = None
    if len(src) >= 2:
        ang, t, res = _kabsch2d(np.array(src), np.array(dst))
        corr = {"dx_mm": float(t[0] * 1e3), "dy_mm": float(t[1] * 1e3), "dyaw_deg": math.degrees(ang),
                "residual_mm": res * 1e3}
    worst_xy = max(math.hypot(r["dx_mm"], r["dy_mm"]) for r in seen_rows)
    worst_yaw = max(abs(r["dyaw_deg"]) for r in seen_rows)
    ok = worst_xy <= max_xy_mm and worst_yaw <= max_yaw_deg
    reason = (f"{len(seen_rows)}/{len(taped)} tags: worst x/y error {worst_xy:.1f} mm (limit {max_xy_mm:.0f}), "
              f"worst yaw {worst_yaw:.2f} deg (limit {max_yaw_deg:.1f})")
    if corr:
        reason += (f"; best rigid correction dx {corr['dx_mm']:+.1f} mm, dy {corr['dy_mm']:+.1f} mm, "
                   f"dyaw {corr['dyaw_deg']:+.2f} deg, residual {corr['residual_mm']:.1f} mm")
    return TagCheck(ok, reason, rows, corr)


def tag_image(tag_id: int, px: int = 800):
    """Printable marker (white quiet zone of 1/4 marker on each side)."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    m = cv2.aruco.generateImageMarker(d, int(tag_id), px)
    b = px // 4
    return cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255)


def to_json(c: TagCheck) -> str:
    return json.dumps(asdict(c), indent=1)
