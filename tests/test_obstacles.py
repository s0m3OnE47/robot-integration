#!/usr/bin/env python3
"""Obstacle layer: does the fitted collision object land where the box is?

Two things are checked end to end:

  * a synthetic depth map of a known box standing on a known table produces a
    collision object within a stated millimetre tolerance, and the table is
    found as a separate support plane;
  * points that belong to the robot (from the URDF at the current joint state)
    are rejected, and points in free space next to the arm are kept.

The synthetic renderer uses the same rectified intrinsics and the same
``T_body_cam`` the pipeline uses, so this also pins the K1-vs-P1 choice:
building the cloud with ``K1`` moves the box by tens of millimetres.

    python3 tests/test_obstacles.py
    python3 -m pytest tests/test_obstacles.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import obstacles as ob  # noqa: E402

W, H = 640, 400
# matches outputs/grasp_runs/20260807_163017/params.json (640x400 rectified)
K_RECT = np.array([[300.9790101170846, 0.0, 308.0448633829752],
                   [0.0, 300.9790101170846, 196.83025868733722],
                   [0.0, 0.0, 1.0]])
K_RAW = np.array([[286.95160973380695, 0.0, 308.788627383604],
                  [0.0, 287.2727915887312, 203.2907847694081],
                  [0.0, 0.0, 1.0]])

TABLE_Z = 0.02
BOX_CENTRE = np.array([0.55, 0.0, 0.07])
BOX_SIZE = np.array([0.20, 0.15, 0.10])       # 0.02 .. 0.12 in z, sitting on the table

TOL_CENTRE_MM = 20.0
TOL_SIZE_MM = 30.0


# --------------------------------------------------------------- rendering
def render_box_scene(T_body_cam: np.ndarray, K: np.ndarray,
                     centre=BOX_CENTRE, size=BOX_SIZE, table_z=TABLE_Z):
    """Depth map (metres, camera Z) of one axis-aligned box on a plane."""
    R, C = T_body_cam[:3, :3], T_body_cam[:3, 3]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0],
                      (v - K[1, 2]) / K[1, 1],
                      np.ones_like(u, dtype=np.float64)], -1)
    d_body = d_cam @ R.T                      # row-vector form of R @ d
    lo = np.asarray(centre) - np.asarray(size) / 2
    hi = np.asarray(centre) + np.asarray(size) / 2

    t_near = np.full((H, W), -np.inf)
    t_far = np.full((H, W), np.inf)
    for axis in range(3):
        d = d_body[:, :, axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo[axis] - C[axis]) / d
            t2 = (hi[axis] - C[axis]) / d
        t_near = np.maximum(t_near, np.minimum(t1, t2))
        t_far = np.minimum(t_far, np.maximum(t1, t2))
    hit_box = (t_far >= t_near) & (t_near > 1e-6)

    dz = d_body[:, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (table_z - C[2]) / dz
    t_table = np.where(t_table > 1e-6, t_table, np.inf)

    depth = np.minimum(np.where(hit_box, t_near, np.inf), t_table)
    depth[~np.isfinite(depth)] = 0.0
    return depth.astype(np.float64)


def _run(depth, K, T, **kw):
    params = {"P1": np.hstack([K, np.zeros((3, 1))]).tolist(),
              "K1": K_RAW.tolist(), "Q": None, "baseline_measured_m": 0.07916}
    run = ob.RunData(Path("synthetic"), depth, params, K, T)
    return ob.process(run, device="cpu", **kw)


# ------------------------------------------------------------------- tests
def test_synthetic_box_is_fitted_within_tolerance():
    T = ob.load_T_body_cam()
    depth = render_box_scene(T, K_RECT)
    res = _run(depth, K_RECT, T)

    boxes = [o for o in res.obstacles if o.kind == "box" and not o.object_id.startswith("support")]
    assert boxes, "no collision object produced for a 0.20 x 0.15 x 0.10 m box"
    # the box is the object nearest the ground truth
    best = min(boxes, key=lambda o: np.linalg.norm(np.asarray(o.centre) - BOX_CENTRE))
    dc = (np.asarray(best.centre) - BOX_CENTRE) * 1000.0
    ds = (np.asarray(best.size) - BOX_SIZE) * 1000.0
    print(f"    centre error {np.round(dc, 1)} mm   size error {np.round(ds, 1)} mm"
          f"   ({best.n_voxels} voxels)")

    assert np.linalg.norm(dc) <= TOL_CENTRE_MM, f"centre off by {dc} mm"
    assert np.all(np.abs(ds) <= TOL_SIZE_MM), f"size off by {ds} mm"
    # the volume must not be swallowed by a mega-box made of the table + wall
    assert max(best.size) < 0.35, best.size


def test_table_is_found_and_published_as_its_own_obstacle():
    T = ob.load_T_body_cam()
    depth = render_box_scene(T, K_RECT)
    res = _run(depth, K_RECT, T)
    assert res.planes, "support plane not found"
    z = res.planes[0]["height_m"]
    print(f"    support plane z={z:.4f} m (truth {TABLE_Z})")
    assert abs(z - TABLE_Z) < 0.010, z
    slabs = [o for o in res.obstacles if o.object_id.startswith("support")]
    assert slabs, "the table must be published as an obstacle too"
    # the slab models the material BELOW the surface, so its top face is the plane
    top = slabs[0].centre[2] + slabs[0].size[2] / 2.0
    assert abs(top - z) < 1e-6, (top, z)


def test_raw_K1_would_miss_the_box():
    """Guards the K choice: the same true frame, cloud built with K1 instead of P1."""
    T = ob.load_T_body_cam()
    depth_true = render_box_scene(T, K_RECT)        # true rectified geometry
    res = _run(depth_true, K_RAW, T)                # <-- wrong intrinsics
    boxes = [o for o in res.obstacles if o.kind == "box" and not o.object_id.startswith("support")]
    assert boxes
    best = min(boxes, key=lambda o: np.linalg.norm(np.asarray(o.centre) - BOX_CENTRE))
    err_raw = np.linalg.norm(np.asarray(best.centre) - BOX_CENTRE) * 1000.0

    res_ok = _run(depth_true, K_RECT, T)
    ok = [o for o in res_ok.obstacles if o.kind == "box" and not o.object_id.startswith("support")]
    err_ok = np.linalg.norm(np.asarray(min(ok, key=lambda o: np.linalg.norm(
        np.asarray(o.centre) - BOX_CENTRE)).centre) - BOX_CENTRE) * 1000.0
    print(f"    |centre error| rectified {err_ok:.1f} mm vs raw K1 {err_raw:.1f} mm")
    assert err_raw > 3.0 * err_ok + 5.0


def test_robot_points_are_rejected_and_free_space_kept():
    q = {f"openarm_left_joint{i}": v for i, v in
         enumerate([0.2, -0.4, 0.3, 1.1, -0.2, 0.1, 0.3], start=1)}
    model = ob.RobotModel()
    fr = model.forward(q)
    # a point on the wrist and one on the hand must be rejected
    wrist = fr["openarm_left_link7"][:3, 3]
    hand = fr["openarm_left_hand"][:3, 3]
    # free space: 30 cm in front of the body, on the table
    free = np.array([[0.55, 0.0, 0.10]])
    pts = np.vstack([wrist, hand, free])
    mask = model.self_mask(pts, q)
    print(f"    wrist {np.round(wrist, 3)} hand {np.round(hand, 3)} -> mask {mask.tolist()}")
    assert mask[0] and mask[1], "robot's own links were not rejected"
    assert not mask[2], "a free-space point was wrongly rejected"


def test_joint_state_changes_the_rejected_volume():
    """The self-filter must follow the arm, not a frozen pose."""
    model = ob.RobotModel()
    q_a = {"openarm_left_joint4": 0.0}
    q_b = {"openarm_left_joint4": 2.2}
    pa = model.forward(q_a)["openarm_left_hand_tcp"][:3, 3]
    pb = model.forward(q_b)["openarm_left_hand_tcp"][:3, 3]
    assert np.linalg.norm(pa - pb) > 0.15, (pa, pb)
    assert model.self_mask(pa[None], q_a)[0]
    assert not model.self_mask(pb[None], q_a)[0], "stale joint state still masks the moved hand"


def test_collision_object_fields():
    try:
        import moveit_msgs  # noqa: F401
    except Exception:
        print("    (moveit_msgs not on the path - skipped)")
        return
    ob_ = ob.Obstacle("obs_test", "box", (0.5, 0.1, 0.2), size=(0.2, 0.1, 0.05))
    msg = ob.to_collision_object(ob_)
    assert msg.header.frame_id == "openarm_body_link0"
    assert msg.id == "obs_test"
    assert len(msg.primitives) == 1 and len(msg.primitive_poses) == 1
    assert list(msg.primitives[0].dimensions) == [0.2, 0.1, 0.05]
    assert abs(msg.primitive_poses[0].position.z - 0.2) < 1e-9
    assert msg.operation == 0     # ADD


def test_ttl_expires_stale_obstacles():
    """An object that stops being seen must be REMOVEd after the TTL."""
    try:
        import moveit_msgs  # noqa: F401
    except Exception:
        print("    (moveit_msgs not on the path - skipped)")
        return

    class _Pub:
        def __init__(self):
            self.msgs = []

        def publish(self, msg):
            self.msgs.append(msg)

    pub = ob.ObstaclePublisher.__new__(ob.ObstaclePublisher)
    from moveit_msgs.msg import CollisionObject

    pub._add, pub._remove = CollisionObject.ADD, CollisionObject.REMOVE
    pub._pub = _Pub()
    pub.ttl = 1.0
    pub.seen = {}

    a = ob.Obstacle("obs_a", "box", (0.5, 0.0, 0.1), size=(0.1, 0.1, 0.1))
    b = ob.Obstacle("obs_b", "box", (0.7, 0.0, 0.1), size=(0.1, 0.1, 0.1))
    assert pub.update([a, b], now=10.0) == {"added": 2, "removed": 0, "tracked": 2}
    # only a is still visible 0.5 s later: nothing expires yet
    assert pub.update([a], now=10.5)["removed"] == 0
    # 1.2 s after its last sighting b must be removed
    counts = pub.update([a], now=11.3)
    assert counts["removed"] == 1 and counts["tracked"] == 1, counts
    removed = [m for m in pub._pub.msgs if m.operation == CollisionObject.REMOVE]
    assert [m.id for m in removed] == ["obs_b"]


def test_mask_grouping_frees_the_target_on_a_recorded_run():
    """A SAM2 segment must become its own tight obstacle, not part of a blob."""
    run = ROOT / "outputs" / "grasp_runs" / "20261101_073238"
    if not (run / "sam2" / "segmap.npy").is_file():
        print("    (recorded run not present - skipped)")
        return
    data = ob.load_run(run)
    ids = [int(v) for v in np.unique(data.segmap) if int(v) > 0]
    assert ids, "segmap has no segments"

    geo = ob.process(data, device="cpu", group="geometric")
    msk = ob.process(data, device="cpu", group="mask")
    target = [o for o in msk.obstacles if o.source.startswith("mask")]
    assert target, "no mask-derived obstacle"
    t = np.asarray(target[0].centre)

    def covering(result):
        out = []
        for o in result.obstacles:
            if o.kind != "box":
                continue
            lo, hi = ob._lo_hi(o)
            if np.all(t >= lo) and np.all(t <= hi):
                out.append(o)
        return out

    geo_cov = covering(geo)
    msk_cov = covering(msk)
    big = [o for o in geo_cov if o.source == "geometry"]
    print(f"    geometric: {len(geo_cov)} obstacles cover the target "
          f"({[tuple(round(float(v), 3) for v in o.size) for o in big]})")
    print(f"    mask     : {len(msk_cov)} obstacles cover the target, "
          f"target box {tuple(round(float(v), 3) for v in target[0].size)}")
    assert big, "this test needs a scene where geometry subsumes the target"
    assert not [o for o in msk_cov if o.source == "geometry"], \
        "a geometric box still covers the grasp target"
    assert max(target[0].size) < 0.15, target[0].size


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
