#!/usr/bin/env python3
"""Analytic grasp sampling: does the width and the pose match the object?

Synthetic ground truth (a known box / a known cylinder at a known pose) so the
numbers mean something:

  * the emitted width must match the object's true closing extent;
  * the grasp frame must sit inside the object, not beside it;
  * an object wider than the jaws must produce no candidates, not a squeeze;
  * the JSON must survive ``autonomy.rank_candidates`` and reach
    ``close_position_for_width`` with the right gap.

    python3 tests/test_grasp_sampler.py
    python3 -m pytest tests/test_grasp_sampler.py -q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import autonomy, calib  # noqa: E402
from pipeline import grasp_sampler as gs  # noqa: E402
from pipeline import hand_eye  # noqa: E402
from pipeline import obstacles as ob  # noqa: E402

W, H = 640, 400
# rectified intrinsics of the 640x400 stream (2026-08-07 calibration)
K = np.array([[300.9790101170846, 0.0, 308.0448633829752],
              [0.0, 300.9790101170846, 196.83025868733722],
              [0.0, 0.0, 1.0]])
TABLE_Z = 0.05
# The camera of 2026-11-01, kept for the cylinder. The width the sampler reads off a round object jumps between 47 and
# 60 mm with its place in the picture, for this pose and for later ones alike, so a new calibration must not move it.
CAMERA = hand_eye.xyz_rpy_to_T([0.12157373, 0.04, 0.75832075], [-2.55114763, 0.0, -1.57079631])
TOL_WIDTH_MM = 6.0
TOL_CENTRE_MM = 25.0   # a tilted approach shifts the TCP along the object; it must stay inside


# ---------------------------------------------------------------- renderer
def render_object(T_body_cam, centre, size, table_z=TABLE_Z, shape="box"):
    """Depth map (camera Z) of a box or a vertical cylinder on a plane."""
    R, C = T_body_cam[:3, :3], T_body_cam[:3, 3]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0],
                      (v - K[1, 2]) / K[1, 1],
                      np.ones_like(u, dtype=np.float64)], -1)
    d_body = d_cam @ R.T
    lo = np.asarray(centre) - np.asarray(size) / 2
    hi = np.asarray(centre) + np.asarray(size) / 2

    if shape == "box":
        t_near = np.full((H, W), -np.inf)
        t_far = np.full((H, W), np.inf)
        for axis in range(3):
            d = d_body[:, :, axis]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo[axis] - C[axis]) / d
                t2 = (hi[axis] - C[axis]) / d
            t_near = np.maximum(t_near, np.minimum(t1, t2))
            t_far = np.minimum(t_far, np.maximum(t1, t2))
        hit = (t_far >= t_near) & (t_near > 1e-6)
        t_obj = np.where(hit, t_near, np.inf)
    else:
        # vertical cylinder: solve |p_xy - c_xy| = r in the plane
        ox, oy = C[0] - centre[0], C[1] - centre[1]
        r = float(size[0]) / 2.0
        A = d_body[:, :, 0] ** 2 + d_body[:, :, 1] ** 2
        B = 2 * (ox * d_body[:, :, 0] + oy * d_body[:, :, 1])
        Cc = ox ** 2 + oy ** 2 - r * r
        disc = B ** 2 - 4 * A * Cc
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A)
        zl, zh = centre[2] - size[2] / 2, centre[2] + size[2] / 2
        zc = C[2] + t * d_body[:, :, 2]
        t_side = np.where((disc > 0) & (t > 1e-6) & (zc >= zl) & (zc <= zh), t, np.inf)
        # the top cap matters: a depth sensor sees it, and it is the face that
        # carries the object's full width
        with np.errstate(divide="ignore", invalid="ignore"):
            t_cap = (zh - C[2]) / d_body[:, :, 2]
        px = C[0] + t_cap * d_body[:, :, 0] - centre[0]
        py = C[1] + t_cap * d_body[:, :, 1] - centre[1]
        t_cap = np.where((t_cap > 1e-6) & (px ** 2 + py ** 2 <= r * r), t_cap, np.inf)
        t_obj = np.minimum(t_side, t_cap)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (table_z - C[2]) / d_body[:, :, 2]
    t_table = np.where(t_table > 1e-6, t_table, np.inf)
    depth = np.minimum(t_obj, t_table)
    depth[~np.isfinite(depth)] = 0.0
    return depth


def mask_of(depth, centre, size, T_body_cam):
    """Pixels whose depth is closer than the background - i.e. the object."""
    bg = render_object(T_body_cam, centre, size, table_z=TABLE_Z)
    # anything materially closer than the empty-scene depth is the object
    return (depth > 0) & (np.abs(depth - bg) < 1e-9) & (depth < TABLE_Z_BG(T_body_cam))


def TABLE_Z_BG(T):
    """Depth of the table plane straight ahead - a constant for a fixed pose."""
    return 5.0


def object_mask(depth, T_body_cam, centre, size, shape="box"):
    empty = render_object(T_body_cam, centre, size, shape=shape)
    just_table = render_object(T_body_cam, [99, 99, -99], [0.001, 0.001, 0.001],
                               shape="box")
    return (empty > 0) & (np.abs(empty - just_table) > 1e-6)


# ------------------------------------------------------------------- tests
def test_width_and_pose_of_a_known_box():
    T = ob.load_T_body_cam()
    centre = np.array([0.50, 0.02, TABLE_Z + 0.03])      # 60 mm tall, sitting on the table
    size = np.array([0.09, 0.042, 0.06])                 # true closing width 42 mm
    depth = render_object(T, centre, size)
    mask = object_mask(depth, T, centre, size)
    assert mask.sum() > 200, mask.sum()

    cands = gs.sample_mask_analytic(depth, mask, K, T)
    assert cands, "no candidates for a plain box"
    best = cands[0]
    dw = abs(best.width_m - 0.042) * 1000.0
    dc = np.linalg.norm(best.T_base[:3, 3] - centre) * 1000.0
    print(f"    {len(cands)} candidates, best width {best.width_m*1000:.1f} mm "
          f"(true 42.0), centre off {dc:.1f} mm")
    assert dw <= TOL_WIDTH_MM, f"width off by {dw:.1f} mm"
    assert dc <= TOL_CENTRE_MM, f"centre off by {dc:.1f} mm"
    lo = centre - size / 2 + 0.003
    hi = centre + size / 2 - 0.003
    xyz = best.T_base[:3, 3]
    assert np.all(xyz >= lo) and np.all(xyz <= hi), f"grasp {xyz} is not inside the object"
    # the closing axis must lie across the narrow dimension of the box
    closing = np.abs(np.asarray(best.closing_axis))
    assert closing[1] > 0.8, closing       # mostly body Y, the 42 mm axis


def test_cylinder_width_is_the_diameter():
    T = CAMERA
    centre = np.array([0.52, 0.0, TABLE_Z + 0.025])
    size = np.array([0.050, 0.050, 0.05])                # 50 mm diameter
    depth = render_object(T, centre, size, shape="cylinder")
    mask = object_mask(depth, T, centre, size, shape="cylinder")
    cands = gs.sample_mask_analytic(depth, mask, K, T)
    assert cands
    best = cands[0]
    dw = abs(best.width_m - 0.050) * 1000.0
    print(f"    cylinder: best width {best.width_m*1000:.1f} mm (true 50.0)")
    assert dw <= TOL_WIDTH_MM, dw


def test_object_wider_than_the_jaws_is_refused():
    T = ob.load_T_body_cam()
    centre = np.array([0.52, 0.0, TABLE_Z + 0.02])
    size = np.array([0.11, 0.10, 0.04])                  # 100 mm - jaw max is 80
    depth = render_object(T, centre, size)
    mask = object_mask(depth, T, centre, size)
    cands = gs.sample_mask_analytic(depth, mask, K, T)
    print(f"    too-wide object -> {len(cands)} candidates")
    assert cands == [], "the sampler must not propose a grasp wider than the jaws"


def test_json_round_trip_through_rank_candidates():
    """The sampler's JSON must feed the real autonomy entry point, widths and all."""
    T = ob.load_T_body_cam()
    centre = np.array([0.50, 0.02, TABLE_Z + 0.03])
    size = np.array([0.09, 0.042, 0.06])
    depth = render_object(T, centre, size)
    mask = object_mask(depth, T, centre, size)
    cands = gs.sample_mask_analytic(depth, mask, K, T)
    doc = gs.to_cgn_json(cands, seg_id="1")

    box = autonomy.WorkspaceBox(frame="openarm_body_link0",
                                xmin=0.1, xmax=0.9, ymin=-0.4, ymax=0.4,
                                zmin=-0.05, zmax=0.6)
    kept, rejected = autonomy.rank_candidates(doc, T, box=box)
    assert kept, f"all candidates rejected: {rejected[:2]}"
    assert kept[0].width_m is not None
    print(f"    rank_candidates kept {len(kept)}, width {kept[0].width_m*1000:.1f} mm")

    # and the width must survive into the gripper command
    q = autonomy.close_position_for_width(kept[0].width_m)
    gap = autonomy.finger_gap_m(q)
    assert abs(gap - (kept[0].width_m - 0.002)) < 1e-6, (gap, kept[0].width_m)
    assert autonomy.FINGER_MIN_M <= q <= autonomy.FINGER_MAX_M


def test_rank_candidates_without_widths_still_works():
    """A raw CGN export has no widths; nothing may break."""
    T = ob.load_T_body_cam()
    doc = {"segments": {"1": {"grasps": [np.eye(4).tolist()],
                              "scores": [0.5]}}}
    box = autonomy.WorkspaceBox(frame="openarm_body_link0",
                                xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0,
                                zmin=-1.0, zmax=1.0)
    kept, _ = autonomy.rank_candidates(doc, T, box=box)
    assert kept and kept[0].width_m is None


def test_width_for_an_existing_pose():
    """estimate_width_for_pose gives a CGN pose a width without moving it."""
    T = ob.load_T_body_cam()
    centre = np.array([0.50, 0.02, TABLE_Z + 0.03])
    size = np.array([0.09, 0.042, 0.06])
    depth = render_object(T, centre, size)
    mask = object_mask(depth, T, centre, size)
    Tb = gs.frame_from_axes(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]))
    Tb[:3, 3] = centre
    T_cam = np.linalg.inv(T) @ Tb
    w = gs.estimate_width_for_pose(depth, mask, K, T, T_cam)
    print(f"    width for an external pose: {w*1000:.1f} mm (true 42.0)")
    assert w is not None and abs(w - 0.042) * 1000.0 <= TOL_WIDTH_MM


def test_recorded_run_gives_candidates_with_widths():
    run = ROOT / "outputs" / "grasp_runs" / "20261101_075536"
    if not (run / "sam2" / "segmap.npy").is_file():
        print("    (recorded run not present - skipped)")
        return
    depth = np.load(run / "depth.npy").astype(np.float64)
    seg = np.load(run / "sam2" / "segmap.npy")
    params = json.loads((run / "params.json").read_text())
    K_r = calib.get_rectified_K(params)
    T = ob.load_T_body_cam()
    cands = gs.sample_mask_analytic(depth, seg == 1, K_r, T)
    assert cands, "no candidates on the recorded remote"
    widths = sorted(c.width_m for c in cands)
    print(f"    remote: {len(cands)} candidates, width {widths[0]*1000:.1f}-"
          f"{widths[-1]*1000:.1f} mm")
    lo_gap = autonomy.finger_gap_m(autonomy.FINGER_MAX_M)
    hi_gap = autonomy.finger_gap_m(autonomy.FINGER_MIN_M)
    assert all(min(lo_gap, hi_gap) <= w <= max(lo_gap, hi_gap) for w in widths)


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            print(t.__name__)
            t()
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
