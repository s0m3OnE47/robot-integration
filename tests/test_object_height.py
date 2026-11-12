#!/usr/bin/env python3
"""Object height for the thin-object rule (pipeline/object_height.py), synthetic top-down scenes.

The rule must accept a thin real object that stereo smooths into the table (the paint brush,
report §11/§12), and must still never let a grasp dip into the table: every kept grasp sits at
or above the table-clearance floor and passes ``table_guard.check_target``; a flat sticker
(no height) and tilted low grasps stay rejected.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cv2 = pytest.importorskip("cv2")
from pipeline.object_height import object_height, seg_info_heights  # noqa: E402

TOP = 0.2385
H, W = 240, 320
K = np.array([[400.0, 0, W / 2], [0, 400.0, H / 2], [0, 0, 1]])


def _T_body_cam(cam_z: float = 0.80) -> np.ndarray:
    """Camera straight above (0.30, 0, cam_z) looking down: cam +Z = body -Z, cam +X = body -Y."""
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    T[:3, 3] = [0.30, 0.0, cam_z]
    return T


def _scene(height_m: float, width_px: int = 30, length_px: int = 160, blur: int = 9, noise_m: float = 0.0012,
           seed: int = 0):
    T = _T_body_cam()
    d_table = T[2, 3] - TOP
    depth = np.full((H, W), d_table)
    mask = np.zeros((H, W), bool)
    r0, c0 = H // 2 - width_px // 2, W // 2 - length_px // 2
    mask[r0:r0 + width_px, c0:c0 + length_px] = True
    depth[mask] = d_table - height_m
    if blur:
        depth = cv2.GaussianBlur(depth, (blur, blur), 0)  # stereo smoothing at the edges
    depth = depth + np.random.default_rng(seed).normal(0, noise_m, depth.shape)
    return depth, mask, T


def test_thin_bar_reads_its_height_not_the_median_of_a_smoothed_mask():
    depth, mask, T = _scene(0.013, width_px=24)
    r = object_height(depth, mask, K, T, TOP, table_sigma_m=0.00145)
    assert r["ok"] and r["resolved"]
    assert 0.010 <= r["height_m"] <= 0.016, r
    # the median of the raw mask (segment_geometry's top_z) under-reads the same bar
    C = np.dstack(np.meshgrid(np.arange(W), np.arange(H))).astype(float)
    z = depth[mask]
    assert (T[2, 3] - np.median(z)) - TOP < r["height_m"]


def test_flat_sticker_is_not_an_object():
    depth, mask, T = _scene(0.0)
    r = object_height(depth, mask, K, T, TOP, table_sigma_m=0.00145)
    assert r["ok"] and not r["resolved"] and r["height_m"] == 0.0
    # a known-height floor must not turn a sticker into an object
    r2 = object_height(depth, mask, K, T, TOP, table_sigma_m=0.00145, known_height_m=0.011)
    assert r2["height_m"] == 0.0 and not r2["known_height_floor"]


def test_known_height_floor_only_raises_a_resolved_object():
    depth, mask, T = _scene(0.007)
    r = object_height(depth, mask, K, T, TOP, table_sigma_m=0.00145, known_height_m=0.011)
    assert r["resolved"] and r["known_height_floor"] and r["height_m"] == pytest.approx(0.011)


def _grasps_in_cam(T_body_cam, poses_body):
    Tcb = np.linalg.inv(T_body_cam)
    from pipeline.grasp_select import R_CGN_TO_TCP

    out = []
    for Tb in poses_body:
        Tg = Tb.copy()
        Tg[:3, :3] = Tb[:3, :3] @ R_CGN_TO_TCP.T  # TCP frame -> sampler/CGN frame (+X closing)
        out.append((Tcb @ Tg).tolist())
    return out


def _down(x, y, z, tilt_deg=0.0):
    a = np.radians(tilt_deg)
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R @ Ry, [x, y, z]
    return T


def test_no_table_dipping_grasp_survives_the_guard_chain():
    perceive = pytest.importorskip("pipeline.perceive")
    from pipeline.autonomy import WorkspaceBox
    from pipeline.table_guard import StaticScene, check_target, workspace_zmin

    scene = StaticScene.from_dict({"table": {"top_z": TOP, "x_near": 0.10, "x_far": 1.0, "y_min": -0.7,
                                             "y_max": 0.7, "measured": True}})
    floor = workspace_zmin(scene)
    box = WorkspaceBox(zmin=max(WorkspaceBox().zmin, floor))
    for h, expect_kept in ((0.013, True), (0.0, False)):
        depth, mask, T = _scene(h, width_px=24)
        seg = mask.astype(np.int32)
        si = perceive.segment_geometry(depth, seg, K, T, {"1": "brush"})
        si = seg_info_heights(si, depth, seg, K, T, TOP, table_sigma_m=0.00145)
        # straight-down grasps at object mid-height (well below the floor), plus a tilted low one
        # (at least 5 mm up, so the sticker's grasps get past the workspace floor to the thin rule)
        zg = TOP + max(h / 2, 0.005)
        poses = [_down(0.30, dy, zg) for dy in (-0.02, 0.0, 0.02)] + [_down(0.30, 0.0, TOP + 0.004, 30.0)]
        g = {"segments": {"1": {"grasps": _grasps_in_cam(T, poses), "scores": [0.9, 0.8, 0.7, 0.95],
                                "widths": [0.03] * 4}}}
        kept, rej = perceive.raise_thin_grasps(g, T, box, si, TOP, scene=scene)
        for c in kept:
            assert c.T_base[2, 3] >= floor - 1e-6, (h, c.T_base[2, 3], floor)
            assert check_target(scene, c.T_base).ok
            assert -c.T_base[2, 2] > 0.9  # the tilted low grasp is never kept
        assert bool(kept) == expect_kept, (h, [r["reason"] for r in rej])
        if not expect_kept:
            assert sum("too thin" in r["reason"] for r in rej) >= 3, [r["reason"] for r in rej]
