"""Depth inside a segmentation mask, in mm: the per-object numbers both segmenters report.

Same quantities and column names as docs/ffs_vs_crestereo_masks.csv:
  * camera-frame Z inside the full mask and the mask eroded by ``erode_px``
    (median, mean, std, min, max, p5, p95), invalid pixels (Z <= 0 or non-finite) excluded
  * valid-pixel fractions
  * centroid = per-axis median of the valid eroded mask's 3D points, camera and body frame
  * height above a support plane fitted (RANSAC, camera frame) to the ring 4..20 px around
    the mask, other masks excluded; ``height_valid`` is False when under half of the ring
    is on that plane or the object would sit below it (unmasked neighbours, clutter)

numpy + OpenCV only, so it runs in every venv (perception, sam3, FFS).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np

MASK_ERODE_PX = 2


def camera_points(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """HxWx3 camera-frame XYZ in metres (NaN where depth is invalid)."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = depth.astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    P = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    P[~ok] = np.nan
    return P


def local_plane(P: np.ndarray, *, thresh: float = 0.004, iters: int = 300,
                seed: int = 0) -> Optional[Dict[str, Any]]:
    """RANSAC plane, LSQ refit on inliers, 3-sigma trim. Normal points at the camera."""
    P = P[np.all(np.isfinite(P), axis=1)]
    if len(P) < 100:
        return None
    rng = np.random.default_rng(seed)
    n_ring = len(P)
    if len(P) > 2000:  # plenty for a plane; keeps the vectorised scoring small
        P = P[rng.choice(len(P), 2000, replace=False)]
    # all hypotheses at once: (iters, 3) samples -> normals -> (iters, N) residuals
    idx = rng.integers(0, len(P), size=(iters, 3))
    A, B, Cc = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
    N = np.cross(B - A, Cc - A)
    nn = np.linalg.norm(N, axis=1)
    ok = nn > 1e-9
    if not ok.any():
        return None
    N, A = N[ok] / nn[ok, None], A[ok]
    res = np.abs(P @ N.T - np.einsum("ij,ij->i", A, N)[None, :])  # (N_pts, iters)
    counts = (res < thresh).sum(axis=0)
    sel = res[:, int(np.argmax(counts))] < thresh
    for _ in range(3):
        Q = P[sel]
        c = Q.mean(axis=0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
        r = (P - c) @ n
        rms = float(np.sqrt(np.mean(r[sel] ** 2)))
        sel = np.abs(r) < max(3 * rms, 1e-4)
    d = -float(n @ c)
    if d < 0:
        n, d = -n, -d
    return {"n": n, "d": d, "rms_mm": rms * 1e3, "n_ring": int(n_ring), "inlier_frac": float(sel.mean())}


def _stats(z_m: np.ndarray, prefix: str) -> Dict[str, Any]:
    if len(z_m) == 0:
        return {f"{prefix}_n_valid": 0}
    z = z_m * 1e3
    return {f"{prefix}_n_valid": int(len(z)), f"{prefix}_median_mm": float(np.median(z)),
            f"{prefix}_mean_mm": float(np.mean(z)), f"{prefix}_std_mm": float(np.std(z)),
            f"{prefix}_min_mm": float(np.min(z)), f"{prefix}_max_mm": float(np.max(z)),
            f"{prefix}_p5_mm": float(np.percentile(z, 5)), f"{prefix}_p95_mm": float(np.percentile(z, 95))}


def mask_depth(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, T_body_cam: Optional[np.ndarray] = None,
               *, all_masks: Optional[np.ndarray] = None, erode_px: int = MASK_ERODE_PX,
               C: Optional[np.ndarray] = None, height: bool = True) -> Dict[str, Any]:
    """Per-mask depth record (see module doc). ``all_masks``: union of every mask in the frame."""
    m = np.asarray(mask).astype(bool)
    m8 = m.astype(np.uint8)
    k = 2 * erode_px + 1
    er = cv2.erode(m8, np.ones((k, k), np.uint8)) > 0
    valid = np.isfinite(depth) & (depth > 0)
    out: Dict[str, Any] = {"mask_px": int(m.sum()), "mask_px_eroded": int(er.sum()),
                           "erosion": f"{erode_px} px ({k}x{k} box)",
                           "valid_frac_full": float(valid[m].mean()) if m.any() else None,
                           "valid_frac_eroded": float(valid[er].mean()) if er.any() else None}
    full = _stats(depth[m & valid], "depth_full")
    ero = _stats(depth[er & valid], "depth_eroded")
    out.update(ero)
    out.update(full)
    if C is None:
        C = camera_points(depth, K)
    sel = er & valid if (er & valid).sum() >= 10 else m & valid
    if sel.any():
        c = np.median(C[sel], axis=0)
        out.update({"centroid_cam_x_mm": float(c[0]) * 1e3, "centroid_cam_y_mm": float(c[1]) * 1e3,
                    "centroid_cam_z_mm": float(c[2]) * 1e3,
                    "centroid_pixels": "eroded" if (er & valid).sum() >= 10 else "full"})
        if T_body_cam is not None:
            b = T_body_cam[:3, :3] @ c + T_body_cam[:3, 3]
            out.update({"centroid_body_x_mm": float(b[0]) * 1e3, "centroid_body_y_mm": float(b[1]) * 1e3,
                        "centroid_body_z_mm": float(b[2]) * 1e3})
    if height and sel.any():
        others = all_masks if all_masks is not None else m
        others = cv2.dilate(np.asarray(others).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ring = (cv2.dilate(m8, np.ones((41, 41), np.uint8)) > 0) & \
            ~(cv2.dilate(m8, np.ones((9, 9), np.uint8)) > 0) & ~others & valid
        lp = local_plane(C[ring])
        if lp is not None:
            H = (C[sel] @ lp["n"] + lp["d"]) * 1e3
            out.update({"height_median_mm": float(np.median(H)), "height_p95_mm": float(np.percentile(H, 95)),
                        "height_max_mm": float(np.max(H)), "support_plane_rms_mm": lp["rms_mm"],
                        "support_plane_ring_px": lp["n_ring"], "support_plane_inlier_frac": lp["inlier_frac"]})
            # The ring plane is only the support if most of the ring lies on it. Next to
            # unmasked neighbours (e.g. other cups) it can lock onto their rims instead.
            out["height_valid"] = bool(lp["inlier_frac"] >= 0.5 and out["height_median_mm"] > -3.0)
    return out


def footprint_mm(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, normal: np.ndarray,
                 C: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Length x width of the mask's 3D points projected on a plane (1st..99th pct extent)."""
    if C is None:
        C = camera_points(depth, K)
    P = C[np.asarray(mask).astype(bool) & np.isfinite(C[..., 2])]
    if len(P) < 30:
        return {}
    n = np.asarray(normal, float)
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    Q = np.c_[P @ e1, P @ e2]
    Q -= Q.mean(axis=0)
    A = Q @ np.linalg.svd(Q, full_matrices=False)[2].T
    ext = np.percentile(A, 99, axis=0) - np.percentile(A, 1, axis=0)
    return {"length_mm": float(ext[0]) * 1e3, "width_mm": float(ext[1]) * 1e3}
