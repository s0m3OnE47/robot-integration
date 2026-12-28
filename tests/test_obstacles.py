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

import json
import math
import os
import sys
import xml.etree.ElementTree as ET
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
    moved = float(np.linalg.norm(pa - pb))
    assert moved > 0.15, (pa, pb)
    assert model.self_mask(pa[None], q_a)[0]
    # the gripper's own box reaches ~10 cm past the TCP, so probe just beyond it
    far = pb + (pb - pa) / moved * 0.15
    assert not model.self_mask(far[None], q_a)[0], \
        "stale joint state still masks the moved hand"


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
    if not big:
        print("    (geometry no longer subsumes the target either - nothing to prove)")
        return
    assert not [o for o in msk_cov if o.source == "geometry"], \
        "a geometric box still covers the grasp target"
    assert max(target[0].size) < 0.15, target[0].size


# ---------------------------------------------------------------- chain drift
FIXTURE = ROOT / "tests" / "data" / "openarm_v10_bimanual.urdf"


def _urdf_chain(xml_path: Path):
    """(joints by child link) straight out of the rendered URDF."""
    root = ET.parse(xml_path).getroot()
    by_child = {}
    for e in root:
        if not e.tag.endswith("joint"):
            continue
        o = e.find("origin")
        ax = e.find("axis")
        by_child[e.find("child").get("link")] = {
            "name": e.get("name"),
            "parent": e.find("parent").get("link"),
            "type": e.get("type"),
            "xyz": [float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()],
            "rpy": [float(v) for v in (o.get("rpy") if o is not None else "0 0 0").split()],
            "axis": [float(v) for v in (ax.get("xyz") if ax is not None else "0 0 1").split()],
        }
    return by_child


def _urdf_fk(by_child, tip: str, q: dict) -> np.ndarray:
    """Independent forward kinematics - plain numpy, no project code."""
    chain = []
    cur = tip
    while cur in by_child:
        chain.append(by_child[cur])
        cur = by_child[cur]["parent"]
    M = np.eye(4)
    for j in reversed(chain):
        T = np.eye(4)
        T[:3, :3] = ob.rpy_to_R(j["rpy"])
        T[:3, 3] = j["xyz"]
        M = M @ T
        if j["type"] in ("revolute", "prismatic"):
            a = np.asarray(j["axis"], dtype=float)
            a = a / np.linalg.norm(a)
            v = float(q.get(j["name"], 0.0))
            Mv = np.eye(4)
            if j["type"] == "revolute":
                K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                Mv[:3, :3] = np.eye(3) + math.sin(v) * K + (1 - math.cos(v)) * (K @ K)
            else:
                Mv[:3, 3] = a * v
            M = M @ Mv
    return M


def test_chain_matches_urdf_forward_kinematics():
    """The self-filter's chain must BE the URDF's, at any joint state.

    With the left-hand correction the left arm also bends under its load, as ``ChainModel.link_joints`` says."""
    from pipeline.droop import ChainModel

    assert FIXTURE.is_file(), f"missing {FIXTURE}; run scripts/gen_kinematics_chain.py"
    left = ChainModel(FIXTURE, arm="left")
    by_child = _urdf_chain(FIXTURE)
    model = ob.RobotModel()
    chain = ob.default_chain()
    limits = {(j["name"]): (j["lower"], j["upper"]) for j in chain["joints"]}

    rng = np.random.default_rng(7)
    poses = [{}]
    for _ in range(5):
        q = {}
        for name, (lo, hi) in limits.items():
            if lo is None or hi is None or not name.startswith("openarm_left_joint"):
                continue
            lo = max(float(lo), -2.5)
            hi = min(float(hi), 2.5)
            if hi > lo:
                q[name] = float(rng.uniform(lo, hi))
        poses.append(q)

    worst = 0.0
    for q in poses:
        real = {**q, **dict(zip(left.joint_names, left.link_joints([q.get(n, 0.0) for n in left.joint_names])))}
        for tip in ("openarm_left_hand_tcp", "openarm_right_hand_tcp"):
            want = _urdf_fk(by_child, tip, real)[:3, 3]
            got = model.forward(q)[tip][:3, 3]
            err = float(np.linalg.norm(got - want)) * 1000.0
            worst = max(worst, err)
    print(f"    worst TCP disagreement over {len(poses)} poses x 2 arms: {worst:.3f} mm")
    assert worst < 1.0, f"chain is {worst:.1f} mm off the URDF"


def test_chain_file_is_current():
    """Re-render the xacro when ROS is importable; otherwise check the fixture."""
    chain = ob.default_chain()
    if not FIXTURE.is_file():
        print("    (no fixture - skipped)")
        return
    source = Path(chain["source"])
    if os.environ.get("OPENARM_ROS2"):          # another checkout under test, as in test_v1_model.py
        source = Path(os.environ["OPENARM_ROS2"], *source.parts[source.parts.index("openarm_ros2") + 1:])
    joints = None
    try:
        import xacro  # type: ignore

        if source.is_file():
            xml = xacro.process_file(str(source),
                                     mappings={"bimanual": "true",
                                               "ros2_control": "false"}).toxml()
            tmp = Path("/tmp/openarm_chain_check.urdf")
            tmp.write_text(xml)
            joints = _urdf_chain(tmp)
            print("    re-rendered the xacro from", source)
    except Exception as exc:  # noqa: BLE001
        print(f"    (xacro unavailable: {type(exc).__name__}; comparing the fixture)")
    if joints is None:
        joints = _urdf_chain(FIXTURE)

    mine = {j["child"]: j for j in chain["joints"]}
    assert set(mine) == set(joints), (
        f"chain has {len(mine)} links, URDF has {len(joints)}")
    for child, j in joints.items():
        assert np.allclose(mine[child]["xyz"], j["xyz"], atol=1e-9), child
        assert np.allclose(mine[child]["rpy"], j["rpy"], atol=1e-9), child
        assert np.allclose(mine[child]["axis"], j["axis"], atol=1e-9), child
        assert mine[child]["type"] == j["type"], child


def test_capsule_radii_cover_the_real_links():
    """Every capsule radius must exceed the mesh half-width of both its links."""
    chain = ob.default_chain()
    rows = []
    for c in chain["capsules"]:
        ha, hb = c["mesh_half_extents_a"], c["mesh_half_extents_b"]
        if not ha or not hb or max(ha) <= 0:
            continue
        # a capsule spans link a -> link b and represents link a's body, so its
        # radius has to cover a's perpendicular half-extents (the mesh's z is
        # the link length, not its girth)
        need = max(ha[0], ha[1])
        rows.append((c["radius"] - need, c["a"], c["b"], need, c["radius"]))
    assert rows, "no mesh extents in the chain file"
    rows.sort()
    margin, a, b, need, got = rows[0]
    print(f"    thinnest coverage {margin*1000:+.1f} mm on {a}: "
          f"mesh half-width {need*1000:.1f} mm, capsule {got*1000:.1f} mm")
    assert margin >= -1e-6, f"capsule {a} is {(-margin)*1000:.1f} mm too thin"
    fattest = max(r[0] for r in rows)
    assert fattest <= 0.010, f"capsule inflated {fattest*1000:.1f} mm beyond the mesh"


def test_joint_states_dump_is_accepted(tmp_path=None):
    """/joint_states dumps (ros2 topic echo) must drive the self-filter."""
    from pathlib import Path as _P

    dump = {"name": ["openarm_left_joint1", "openarm_left_joint4",
                     "openarm_right_joint2"],
            "position": [0.3, 1.1, -0.2],
            "velocity": [0.0, 0.0, 0.0],
            "effort": [0.0, 0.0, 0.0]}
    path = _P("/tmp/openarm_joint_dump_test.json")
    path.write_text(json.dumps(dump))

    class Args:
        joints = None
        joints_file = path

    q = ob._load_joints(Args)
    assert q == {"openarm_left_joint1": 0.3, "openarm_left_joint4": 1.1,
                 "openarm_right_joint2": -0.2}, q

    model = ob.RobotModel()
    tcp_zero = model.forward({})["openarm_left_hand_tcp"][:3, 3]
    tcp_real = model.forward(q)["openarm_left_hand_tcp"][:3, 3]
    moved = float(np.linalg.norm(tcp_real - tcp_zero)) * 1000.0
    print(f"    dump moves the left TCP {moved:.0f} mm from the zero pose")
    assert moved > 50.0, "a real joint state must move the model"


JOINTS_FIXTURE = ROOT / "tests" / "data" / "joints_20261104.json"
REAL_RUN = ROOT / "outputs" / "grasp_runs" / "20261104_061820"


def test_stacked_support_surfaces_are_merged():
    """One table found three times is three slabs stacked 72 mm deep."""
    pts = []
    for z in (0.185, 0.210, 0.235):
        x, y = np.meshgrid(np.arange(0.2, 0.9, 0.02), np.arange(-0.3, 0.3, 0.02))
        pts.append(np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], 1))
    cloud = np.vstack(pts)
    rest, planes, _ = ob.find_support_planes(cloud)
    print(f"    three stacked surfaces -> {len(planes)} plane(s)")
    assert len(planes) <= 2, [p["height_m"] for p in planes]


def test_world_clears_the_robot_at_a_real_pose():
    """Every published obstacle stays SELF_MARGIN_M clear of the robot's real surface.

    Measured from the un-inflated links: growing the hand box by the margin on
    every axis over-states it at the corners (28 mm there, not 20).
    """
    if not (REAL_RUN / "depth.npy").is_file() or not JOINTS_FIXTURE.is_file():
        print("    (recorded run / joint fixture not present - skipped)")
        return
    q = json.loads(JOINTS_FIXTURE.read_text())
    run = ob.load_run(REAL_RUN)
    seg = run.segmap
    exclude = (seg == 2) if seg is not None and 2 in np.unique(seg) else None
    res = ob.process(run, joints=q, device="cpu", exclude_mask=exclude)
    rows = ob.robot_clearance(res.obstacles, ob.RobotModel(margin=0.0), q)
    worst = rows[0]
    print(f"    {len(res.obstacles)} objects, {sum(o.volume for o in res.obstacles):.4f} m3, "
          f"bottleneck {worst['clearance_m']*1000:+.1f} mm "
          f"({worst['obstacle']} vs {worst['part']})")
    assert worst["clearance_m"] >= ob.SELF_MARGIN_M, (
        f"{worst['obstacle']} is only {worst['clearance_m']*1000:.1f} mm from "
        f"{worst['part']}")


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
