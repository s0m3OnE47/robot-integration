"""Project Contact-GraspNet grasps onto RGB / depth images (no mayavi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANDA_CTRL = ROOT / "contact_graspnet" / "gripper_control_points" / "panda.npy"

# Wireframe topology matching contact_graspnet.visualization_utils.draw_grasps
_LINE_EDGES = [(0, 1), (1, 2), (2, 3), (1, 4), (4, 5), (5, 6)]


def _gripper_polyline(opening: float = 0.08) -> np.ndarray:
    """Return 7x3 gripper wireframe points in grasp coordinates."""
    raw = np.load(str(PANDA_CTRL))[:, :3].astype(np.float64)
    cps = np.asarray(
        [[0.0, 0.0, 0.0], raw[0], raw[1], raw[-2], raw[-1]],
        dtype=np.float64,
    )
    cps[1:3, 2] = 0.0584
    mid = 0.5 * (cps[1] + cps[2])
    line = np.stack(
        [cps[0], mid, cps[1], cps[3], cps[1], cps[2], cps[4]],
        axis=0,
    )
    # Scale finger tips by opening (same as CGN draw_grasps).
    line = line.copy()
    line[2:, 0] = np.sign(line[2:, 0]) * (opening / 2.0)
    return line


def _transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    return pts @ R.T + t[None, :]


def project_points(pts_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project Nx3 camera points to Nx2 pixels. Invalid (z<=0) → nan."""
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    z = pts_cam[:, 2]
    u = K[0, 0] * pts_cam[:, 0] / z + K[0, 2]
    v = K[1, 1] * pts_cam[:, 1] / z + K[1, 2]
    uv = np.stack([u, v], axis=1)
    uv[~np.isfinite(uv[:, 0]) | (z <= 1e-6)] = np.nan
    return uv


def _score_color(score: float, smin: float, smax: float) -> Tuple[int, int, int]:
    """BGR color from score (blue→cyan→green→yellow→red)."""
    if smax <= smin:
        t = 1.0
    else:
        t = float(np.clip((score - smin) / (smax - smin), 0.0, 1.0))
    val = int(round(t * 255))
    img = np.array([[val]], dtype=np.uint8)
    bgr = cv2.applyColorMap(img, cv2.COLORMAP_JET)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_gripper(
    image: np.ndarray,
    T: np.ndarray,
    K: np.ndarray,
    color: Tuple[int, int, int],
    opening: float = 0.08,
    thickness: int = 1,
) -> None:
    pts = _transform_points(_gripper_polyline(opening), T)
    uv = project_points(pts, K)
    h, w = image.shape[:2]
    for a, b in _LINE_EDGES:
        pa, pb = uv[a], uv[b]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        p1 = (int(round(pa[0])), int(round(pa[1])))
        p2 = (int(round(pb[0])), int(round(pb[1])))
        if not (0 <= p1[0] < w and 0 <= p1[1] < h) and not (0 <= p2[0] < w and 0 <= p2[1] < h):
            if max(abs(p1[0]), abs(p1[1]), abs(p2[0]), abs(p2[1])) > max(w, h) * 2:
                continue
        cv2.line(image, p1, p2, color, thickness, cv2.LINE_AA)


def _iter_grasps(
    grasps: Dict[str, Any],
) -> List[Tuple[str, np.ndarray, float, Optional[np.ndarray]]]:
    """Flatten segment dict → list of (seg_id, T_4x4, score, contact_or_None)."""
    out: List[Tuple[str, np.ndarray, float, Optional[np.ndarray]]] = []
    segments = grasps.get("segments", grasps)
    for seg_id, payload in segments.items():
        Ts = np.asarray(payload.get("grasps", []), dtype=np.float64)
        scores = np.asarray(payload.get("scores", []), dtype=np.float64)
        cps = payload.get("contact_pts")
        if Ts.ndim != 3 or len(Ts) == 0:
            continue
        if len(scores) != len(Ts):
            scores = np.zeros((len(Ts),), dtype=np.float64)
        for i, (T, s) in enumerate(zip(Ts, scores)):
            c = None
            if cps is not None and i < len(cps):
                c = np.asarray(cps[i], dtype=np.float64)
            out.append((str(seg_id), T, float(s), c))
    return out


def render_grasp_map(
    rgb_bgr: np.ndarray,
    K: np.ndarray,
    grasps: Dict[str, Any],
    *,
    depth: Optional[np.ndarray] = None,
    top_k: int = 40,
    gripper_width: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (rgb_overlay, depth_overlay) with top_k grasps + best highlighted.

    Red dots mark contact points (where fingers touch). Magenta marks the grasp
    frame origin (gripper base), which is offset along the approach axis — so
    the wireframe can look shifted even when the contact is correct.
    """
    items = _iter_grasps(grasps)
    items.sort(key=lambda x: x[2], reverse=True)
    selected = items[: max(top_k, 1)] if items else []

    rgb = rgb_bgr.copy()
    if depth is not None:
        d = np.asarray(depth, dtype=np.float32)
        valid = d > 0
        vis = np.zeros(d.shape, dtype=np.uint8)
        if np.any(valid):
            lo, hi = np.percentile(d[valid], [5, 95])
            hi = max(hi, lo + 1e-3)
            norm = np.clip((d - lo) / (hi - lo), 0, 1)
            vis = (norm * 255).astype(np.uint8)
        depth_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
        depth_bgr[~valid] = 0
    else:
        depth_bgr = rgb.copy()

    if not selected:
        cv2.putText(
            rgb,
            "no grasps",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return rgb, depth_bgr

    scores = [s for _, _, s, _ in selected]
    smin, smax = min(scores), max(scores)
    for seg_id, T, score, contact in reversed(selected[1:]):
        color = _score_color(score, smin, smax)
        _draw_gripper(rgb, T, K, color, opening=gripper_width, thickness=1)
        _draw_gripper(depth_bgr, T, K, color, opening=gripper_width, thickness=1)
        if contact is not None:
            uv = project_points(contact[None, :], K)[0]
            if np.isfinite(uv).all():
                p = (int(round(uv[0])), int(round(uv[1])))
                cv2.circle(rgb, p, 3, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(depth_bgr, p, 3, (0, 0, 255), -1, cv2.LINE_AA)

    best_seg, best_T, best_s, best_c = selected[0]
    _draw_gripper(rgb, best_T, K, (255, 0, 255), opening=gripper_width, thickness=2)
    _draw_gripper(depth_bgr, best_T, K, (255, 0, 255), opening=gripper_width, thickness=2)

    if best_c is not None:
        uv = project_points(best_c[None, :], K)[0]
        if np.isfinite(uv).all():
            p = (int(round(uv[0])), int(round(uv[1])))
            cv2.circle(rgb, p, 6, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(depth_bgr, p, 6, (0, 0, 255), 2, cv2.LINE_AA)

    # Grasp-frame origin (base) — often away from the object along approach.
    base = best_T[:3, 3]
    uv = project_points(base[None, :], K)[0]
    if np.isfinite(uv).all():
        p = (int(round(uv[0])), int(round(uv[1])))
        cv2.circle(rgb, p, 5, (255, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(depth_bgr, p, 5, (255, 0, 255), -1, cv2.LINE_AA)

    label = f"best={best_s:.2f} n={len(items)} show={len(selected)} seg={best_seg}"
    cv2.putText(
        rgb,
        label,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        rgb,
        label,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return rgb, depth_bgr


def save_grasp_maps(
    run_dir: Union[str, Path],
    *,
    rgb_bgr: np.ndarray,
    K: np.ndarray,
    grasps: Dict[str, Any],
    depth: Optional[np.ndarray] = None,
    top_k: int = 40,
) -> Dict[str, Path]:
    """Write grasp_map.png and grasp_map_depth.png into run_dir."""
    run_dir = Path(run_dir)
    rgb_map, depth_map = render_grasp_map(
        rgb_bgr, K, grasps, depth=depth, top_k=top_k
    )
    out_rgb = run_dir / "grasp_map.png"
    out_depth = run_dir / "grasp_map_depth.png"
    cv2.imwrite(str(out_rgb), rgb_map)
    cv2.imwrite(str(out_depth), depth_map)
    return {"grasp_map": out_rgb, "grasp_map_depth": out_depth}
