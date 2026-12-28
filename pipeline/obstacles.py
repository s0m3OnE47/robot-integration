#!/usr/bin/env python3
"""Dynamic obstacle layer for MoveIt, built from the stereo head.

The 2026-11-01 incident: MoveIt planned a path straight through a cardboard box
because the planning scene was empty — no table, no box, no occupancy map, and
the DepthImageOctomapUpdater plugins are not installed. This module supplies the
missing layer: it turns one stereo frame into collision objects that the planner
knows about, and it expires them when the scene changes.

Pipeline
    depth (m) + rectified K  ->  points in openarm_body_link0
        -> workspace box          (configurable, body frame)
        -> voxel downsample       (2 cm; everything after this is O(voxels))
        -> robot self-filter      (URDF FK at the CURRENT joint state; without
                                   this the arms are the biggest "obstacle")
        -> support-plane removal  (the table/box lid is a real obstacle, but it
                                   must not merge with the things standing on it;
                                   each plane is re-published as a thin slab)
        -> Euclidean clustering   (26-connected occupied voxels)
        -> box / vertical-cylinder fit
        -> moveit_msgs/CollisionObject on /collision_object, ADD + TTL REMOVE

The intrinsics are the RECTIFIED ones (``calib_mod.get_rectified_K``): the
stream is already rectified and the depth came from Q, so K1 is the wrong
matrix and would put a ~5 % lateral scale error on every obstacle.

GPU: torch (CUDA) is used for back-projection and voxelisation when available
and meaningfully faster; everything else is CPU with a numpy fallback.

CLI
    # offline: one recorded run -> JSON + a review PNG, no ROS at all
    python3 -m pipeline.obstacles --run-dir outputs/grasp_runs/20261101_075536 \
        --out-dir /tmp/obst --viz --write-json

    # publish once to a running move_group (needs ROS 2 + moveit_msgs)
    python3 -m pipeline.obstacles --run-dir <run> --publish --ttl 2.0

    # live: re-read the newest run directory every 0.5 s, expire after 2 s
    python3 -m pipeline.obstacles --watch-dir outputs/grasp_runs --publish --ttl 2.0

Joint state matters: the self-filter needs the arm pose that produced the
frame. Recorded runs do not save it, so pass ``--joints`` / ``--joints-file``
(e.g. dumped from ``ros2 topic echo /joint_states``); the default is the URDF
zero pose (arms hanging straight down), which is only correct for a frame
captured in that pose.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import calib as calib_mod
from . import hand_correction

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HAND_EYE = Path(__file__).resolve().parent / "calib" / "hand_eye.yaml"

# ------------------------------------------------------------------ defaults
# Body-frame workspace: everything the arm can reach plus a margin, and low
# enough to keep the head itself out of it (torso top is z = 0.773).
WORKSPACE = {
    "x": (0.02, 1.10),
    "y": (-0.55, 0.55),
    "z": (0.00, 1.05),
}
VOXEL_M = 0.02
SELF_MARGIN_M = 0.02        # extra clearance on top of each link radius
MIN_CLUSTER_VOXELS = 8      # < this many voxels is sensor noise, not an object
MAX_CLUSTER_POINTS = 200_000
SUPPORT_PLANE_TOL_M = 0.012
SUPPORT_SLAB_M = 0.05           # published slab thickness, below the surface. Was 12 mm;
                                # OMPL validates motions every ~26 mm of hand travel here,
                                # so a 12 mm slab could be stepped over. The authoritative
                                # table is the static one (config/static_scene.yaml).
STATIC_PREFIX = "static_"       # ids owned by scripts/publish_static_scene.py: never expired

# ---------------------------------------------------- OpenArm v10 kinematics
# The chain is generated from the URDF by scripts/gen_kinematics_chain.py and
# committed as JSON. It used to be a hand-copied table, which drifted ~10 mm
# from the URDF at the TCP and made the self-filter mask the wrong volume.
# tests/test_obstacles.py re-derives the forward kinematics from the rendered
# URDF and fails if this file is stale, so the drift cannot come back.
CHAIN_PATH = Path(__file__).resolve().parent / "calib" / "openarm_v10_chain.json"


def load_chain(path: Optional[Path] = None) -> Dict[str, Any]:
    with Path(path or CHAIN_PATH).open("r", encoding="utf-8") as f:
        chain = json.load(f)
    if not chain.get("joints"):
        raise ValueError(f"{path or CHAIN_PATH} has no joints")
    return chain


def _chain_tuples(chain: Dict[str, Any]):
    """(name, parent, child, type, xyz, rpy, axis) for the FK, plus capsules."""
    joints = [
        (j["name"], j["parent"], j["child"], j["type"],
         tuple(j["xyz"]), tuple(j["rpy"]), tuple(j["axis"]))
        for j in chain["joints"]
    ]
    capsules = [(c["a"], c["b"], float(c["radius"])) for c in chain.get("capsules", [])]
    boxes = [(b["link"], tuple(float(v) for v in b["half_extents"]),
              tuple(float(v) for v in b.get("offset", [0.0, 0.0, 0.0])))
             for b in chain.get("self_filter_boxes", [])]
    return joints, capsules, boxes


_CHAIN = None


def default_chain() -> Dict[str, Any]:
    global _CHAIN
    if _CHAIN is None:
        _CHAIN = load_chain()
    return _CHAIN


# Back-compat names still imported by pipeline/path_check.py. Both are derived
# from the chain above at import time; nothing here is hand-written any more.
JOINTS, ARM_SEGMENTS, SELF_FILTER_BOXES = _chain_tuples(default_chain())


# Static body volumes in openarm_body_link0 (STL bounding boxes, metres):
# torso from body_link0.stl, head shell from Head3-BodyChamfer.stl measured in
# the mounted pose (scripts/measure_camera_hand_eye.py).
BODY_BOX = ((-0.155, -0.095, 0.0), (0.095, 0.095, 0.773))
HEAD_BOX = ((-0.049, -0.088, 0.777), (0.135, 0.088, 0.941))


# ------------------------------------------------------------------ geometry
def rpy_to_R(rpy: Sequence[float]) -> np.ndarray:
    """Fixed-axis R = Rz(yaw) @ Ry(pitch) @ Rx(roll) — same as pipeline.hand_eye."""
    r, p, y = [float(v) for v in rpy]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def load_T_body_cam(
    path: Optional[Path] = None,
    *,
    rectified: bool = False,
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Body -> camera transform for the frame the depth map was measured in.

    The stored pose in ``hand_eye.yaml`` was fitted against physical ground
    truth, so it already matches the frame ``depth.npy`` is measured in (the
    rectified left image): keep the default. ``rectified=True`` composes ``R1``
    and is for calibration experiments only - see
    ``docs/CAMERA_FRAME_RECTIFICATION.md``.
    """
    from .hand_eye import load_hand_eye

    he = load_hand_eye(path, rectified=rectified, params=params)
    return np.asarray(he["T_base_cam"], dtype=np.float64)


# ------------------------------------------------------------------ robot FK
@functools.lru_cache(maxsize=None)
def _bending_arm():
    """The left arm that knows how far it bends under load (pipeline.hand_correction)."""
    from .droop import BIMANUAL_URDF, ChainModel

    return ChainModel(BIMANUAL_URDF, arm="left")


class RobotModel:
    """Forward kinematics + swept-volume test for the OpenArm v10 bimanual.

    With the left-hand correction in the chain, :meth:`forward` puts the left arm where it really is, like
    ``pipeline.droop.ChainModel.fk``."""

    def __init__(
        self,
        chain: Optional[Dict[str, Any]] = None,
        *,
        joints: Optional[Sequence] = None,
        segments: Optional[Sequence] = None,
        margin: float = SELF_MARGIN_M,
    ) -> None:
        chain = chain if chain is not None else default_chain()
        built_joints, built_segments, built_boxes = _chain_tuples(chain)
        self.joints = list(joints if joints is not None else built_joints)
        box_links = {name for name, _, _ in built_boxes}
        # a capsule around a plate-like link (the gripper) is a 168 mm sphere:
        # it over-filters the clutter the hand is about to touch and over-states
        # clearance. Those links are tested as oriented boxes instead.
        self.segments = list(segments if segments is not None
                             else [c for c in built_segments if c[0] not in box_links])
        self.segments = [c for c in self.segments if c[0] not in box_links]
        self.boxes = list(built_boxes)
        self.chain_source = chain.get("source", str(CHAIN_PATH))
        self.margin = float(margin)
        self._by_parent: Dict[str, List[Any]] = {}
        for j in self.joints:
            self._by_parent.setdefault(j[1], []).append(j)
        self.movable = [j[0] for j in self.joints if j[3] in ("revolute", "prismatic")]
        rpy = {j[0]: j[5] for j in self.joints}
        left = [rpy_to_R(rpy[n]) for n in (f"openarm_left_joint{i}" for i in range(1, 8)) if n in rpy]
        self._bends = len(left) == 7 and hand_correction.of_model(left) is not None

    def forward(self, q: Optional[Dict[str, float]] = None) -> Dict[str, np.ndarray]:
        """Link name -> 4x4 pose in openarm_body_link0 at joint state ``q``."""
        q = q or {}
        if self._bends:
            arm = _bending_arm()
            q = {**q, **dict(zip(arm.joint_names, arm.link_joints([q.get(n, 0.0) for n in arm.joint_names])))}
        frames: Dict[str, np.ndarray] = {"openarm_body_link0": np.eye(4)}
        frontier = ["openarm_body_link0"]
        while frontier:
            parent = frontier.pop()
            for name, p, child, typ, xyz, rpy, axis in self._by_parent.get(parent, ()):
                T = np.eye(4)
                T[:3, :3] = rpy_to_R(rpy)
                T[:3, 3] = xyz
                if typ == "revolute":
                    v = float(q.get(name, 0.0))
                    a = np.asarray(axis, dtype=np.float64)
                    a = a / np.linalg.norm(a)
                    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                    M = np.eye(4)
                    M[:3, :3] = np.eye(3) + math.sin(v) * K + (1 - math.cos(v)) * (K @ K)
                    T = T @ M
                elif typ == "prismatic":
                    v = float(q.get(name, 0.0))
                    a = np.asarray(axis, dtype=np.float64)
                    a = a / np.linalg.norm(a)
                    T[:3, 3] = T[:3, 3] + a * v
                frames[child] = frames[parent] @ T
                frontier.append(child)
        return frames

    def capsules_named(self, q=None):
        """(link_a, link_b, start, end, radius) for the swept-volume capsules."""
        fr = self.forward(q)
        out = []
        for a, b, r in self.segments:
            if a in fr and b in fr:
                out.append((a, b, fr[a][:3, 3], fr[b][:3, 3], r + self.margin))
        return out

    def capsules(self, q=None) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        fr = self.forward(q)
        out = []
        for a, b, r in self.segments:
            if a in fr and b in fr:
                out.append((fr[a][:3, 3], fr[b][:3, 3], r + self.margin))
        return out

    def link_boxes(self, q=None):
        """Oriented boxes (centre, rotation, half-extents) for plate-like links."""
        fr = self.forward(q)
        out = []
        for name, half, offset in self.boxes:
            if name in fr:
                R = fr[name][:3, :3]
                centre = fr[name][:3, 3] + R @ np.asarray(offset)
                out.append((name, centre, R, np.asarray(half) + self.margin))
        return out

    def self_mask(self, points: np.ndarray, q=None) -> np.ndarray:
        """True where a point sits inside the robot's own swept volume."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        keep = np.zeros(len(p), dtype=bool)
        for start, end, radius in self.capsules(q):
            keep |= _point_segment_dist(p, start, end) < radius
        for name, centre, R, half in self.link_boxes(q):
            local = (p - centre) @ R
            keep |= np.all(np.abs(local) <= half, axis=1)
        for lo, hi in (BODY_BOX, HEAD_BOX):
            lo = np.asarray(lo) - self.margin
            hi = np.asarray(hi) + self.margin
            keep |= np.all((p >= lo) & (p <= hi), axis=1)
        return keep


# The camera and the joints disagree by 3-5 cm at the hand (2026-12-27), so cutting the arm out with
# SELF_MARGIN_M leaves a shell of it behind, and the planner takes that shell for an obstacle.
OWN_ARM_REACH_M = 0.08      # how far from the modelled arm a point may be and still belong to it
OWN_ARM_LINK_M = 0.02       # points closer than about this are one piece
OWN_ARM_ABOVE_M = 0.025     # nothing this close to the table top is ever taken for the arm


def own_arm_mask(points: np.ndarray, q: Dict[str, float], *, table_top_z: float) -> np.ndarray:
    """True for the points of a cloud that are the robot's own raised arm.

    Points inside the modelled arm, plus whatever is joined to them, within
    ``OWN_ARM_REACH_M`` of the model. An object that stands apart from the arm stays
    an obstacle even inside that distance, and so does everything low on the table.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out = np.zeros(len(p), dtype=bool)
    high = np.flatnonzero(np.isfinite(p).all(axis=1) & (p[:, 2] > float(table_top_z) + OWN_ARM_ABOVE_M))
    if not len(high):
        return out
    high = high[RobotModel(margin=OWN_ARM_REACH_M).self_mask(p[high], q)]
    if not len(high):
        return out
    core = RobotModel(margin=SELF_MARGIN_M).self_mask(p[high], q)
    cell = np.floor(p[high] / OWN_ARM_LINK_M).astype(int)
    cell -= cell.min(axis=0)
    grid = np.zeros(cell.max(axis=0) + 1, dtype=bool)
    grid[tuple(cell.T)] = True
    out[high[_joined(grid, cell[core])[tuple(cell.T)]]] = True
    return out


def _joined(grid: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Cells of a boolean 3-D grid connected (corners count) to the cells ``start``, (N,3) indices.

    numpy only: the real runs use the ROS python, which has no scipy.
    """
    full = np.pad(grid, 1)
    hit = np.zeros_like(full)
    new = np.asarray(start, dtype=int).reshape(-1, 3) + 1
    step = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    while len(new):
        hit[tuple(new.T)] = True
        near = np.unique((new[:, None] + step).reshape(-1, 3), axis=0)
        new = near[full[tuple(near.T)] & ~hit[tuple(near.T)]]
    return hit[1:-1, 1:-1, 1:-1]


def _point_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return np.linalg.norm(p - a, axis=1)
    t = np.clip(((p - a) @ ab) / denom, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _obstacle_aabb(ob: Obstacle) -> Tuple[np.ndarray, np.ndarray]:
    c = np.asarray(ob.centre, dtype=np.float64)
    if ob.kind == "box":
        h = np.asarray(ob.size, dtype=np.float64) / 2.0
    else:
        h = np.array([ob.radius, ob.radius, ob.height / 2.0])
    return c - h, c + h


def _dist_to_aabb(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    d = np.maximum(np.maximum(lo - points, points - hi), 0.0)
    return np.linalg.norm(d, axis=1)


def robot_clearance(
    obstacles: Sequence[Obstacle],
    model: Optional["RobotModel"] = None,
    q: Optional[Dict[str, float]] = None,
    *,
    seg_samples: int = 40,
    box_samples: Tuple[int, int, int] = (3, 6, 2),
) -> List[Dict[str, Any]]:
    """Distance from every published obstacle to the robot's own surface.

    Negative = the obstacle reaches inside the robot's swept volume. This is
    the number a planner refuses on, so it is the number worth measuring: a
    world can pass "no link origin inside a box" and still be unusable.
    """
    model = model or RobotModel()
    q = q or {}
    caps = model.capsules_named(q)
    boxes = model.link_boxes(q)
    ts = np.linspace(0.0, 1.0, max(2, seg_samples))[:, None]
    rows: List[Dict[str, Any]] = []
    for ob in obstacles:
        lo, hi = _obstacle_aabb(ob)
        for a, b, p0, p1, radius in caps:
            seg = p0 + (p1 - p0) * ts
            d = float(np.min(_dist_to_aabb(seg, lo, hi)))
            rows.append({"obstacle": ob.object_id, "source": ob.source,
                         "part": a, "kind": "capsule",
                         "clearance_m": d - radius, "distance_m": d,
                         "volume_m3": ob.volume})
        for name, centre, R, half in boxes:
            g = [np.linspace(-h, h, n) for h, n in zip(half, box_samples)]
            local = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
            world = local @ R.T + centre
            d = float(np.min(_dist_to_aabb(world, lo, hi)))
            rows.append({"obstacle": ob.object_id, "source": ob.source,
                         "part": name, "kind": "box",
                         "clearance_m": d, "distance_m": d,
                         "volume_m3": ob.volume})
    rows.sort(key=lambda r: r["clearance_m"])
    return rows


# ------------------------------------------------------------------ shapes
@dataclass
class Obstacle:
    """One fitted collision object, in openarm_body_link0."""

    object_id: str
    kind: str                       # "box" | "cylinder"
    centre: Tuple[float, float, float]
    size: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # box: full extents
    radius: float = 0.0                                  # cylinder
    height: float = 0.0
    n_points: int = 0
    n_voxels: int = 0
    rms_m: float = 0.0
    source: str = "geometry"        # "mask:<seg id>" when the SAM2 mask grouped it

    @property
    def volume(self) -> float:
        if self.kind == "box":
            return float(np.prod(np.maximum(np.asarray(self.size, float), 0.0)))
        return float(math.pi * self.radius ** 2 * self.height)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.object_id,
            "kind": self.kind,
            "frame": "openarm_body_link0",
            "centre": [round(float(v), 4) for v in self.centre],
            "size": [round(float(v), 4) for v in self.size] if self.kind == "box" else None,
            "radius": round(float(self.radius), 4) if self.kind == "cylinder" else None,
            "height": round(float(self.height), 4) if self.kind == "cylinder" else None,
            "n_points": self.n_points,
            "n_voxels": self.n_voxels,
            "volume_m3": round(self.volume, 6),
            "source": self.source,
            "rms_mm": round(self.rms_m * 1000.0, 1),
        }


def fit_box(points: np.ndarray) -> Obstacle:
    points = np.asarray(points, dtype=np.float64)
    lo, hi = points.min(0), points.max(0)
    centre = (lo + hi) / 2.0
    size = hi - lo
    # residual = distance to the box surface, as a stand-in for fit quality
    d = np.abs(points - centre) - (size / 2.0)
    rms = float(np.sqrt(np.mean(np.clip(d, 0, None) ** 2)))
    return Obstacle("", "box", tuple(centre), tuple(size), rms_m=rms)


def fit_cylinder(points: np.ndarray) -> Obstacle:
    """Vertical cylinder: Kasa circle in XY + z extent."""
    points = np.asarray(points, dtype=np.float64)
    xy = points[:, :2]
    A = np.c_[2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    r = math.sqrt(max(c + cx * cx + cy * cy, 1e-9))
    zlo, zhi = float(points[:, 2].min()), float(points[:, 2].max())
    rms = float(np.sqrt(np.mean((np.linalg.norm(xy - [cx, cy], axis=1) - r) ** 2)))
    return Obstacle(
        "", "cylinder", (float(cx), float(cy), (zlo + zhi) / 2.0),
        radius=float(r), height=float(zhi - zlo), rms_m=rms,
    )


def choose_fit(points: np.ndarray, mode: str = "auto") -> Obstacle:
    if mode == "box":
        return fit_box(points)
    if mode == "cylinder":
        return fit_cylinder(points)
    cyl = fit_cylinder(points)
    box = fit_box(points)
    extent_xy = max(box.size[0], box.size[1])
    # a cylinder wins when a circle explains the footprint about as well as a
    # box does (radius residual small) and the footprint is roughly round
    if (
        cyl.radius > 0
        and cyl.rms_m < 0.12 * max(cyl.radius, 1e-6)
        and extent_xy < 2.6 * cyl.radius
    ):
        return cyl
    return box


def _snap_to_support(ob: Obstacle, planes: Sequence[Dict[str, Any]],
                     reach_m: float = 0.05) -> None:
    """Grow a box down to the support surface it stands on.

    Removing the support plane also deletes the bottom few centimetres of every
    object standing on it, so the fitted box would float above the table by a
    voxel or two. Snapping the floor of the box to the surface makes the
    collision object touch it, which is what the planner needs.
    """
    if ob.kind != "box":
        return
    bottom = ob.centre[2] - ob.size[2] / 2.0
    for p in planes:
        z = float(p["height_m"])
        if 0.0 <= bottom - z <= reach_m:
            top = ob.centre[2] + ob.size[2] / 2.0
            ob.centre = (ob.centre[0], ob.centre[1], (z + top) / 2.0)
            ob.size = (ob.size[0], ob.size[1], top - z)
            return


def split_boxes(
    points: np.ndarray,
    *,
    max_extent: float = 0.30,
    max_boxes: int = 24,
    min_points: int = MIN_CLUSTER_VOXELS,
) -> List[Obstacle]:
    """Decompose one cluster into axis-aligned boxes no larger than max_extent.

    A single AABB around a connected scene (box side + table edge + wall) is
    metres wide and swallows the grasp target, which is worse than useless for
    the planner. Splitting at the median along the longest axis until every box
    is below ``max_extent`` keeps the boxes hugging the observed surface. It
    over-covers concave shapes — an octomap would not — but it is bounded,
    cheap and safe.
    """
    points = np.asarray(points, dtype=np.float64)
    out: List[Tuple[np.ndarray, Obstacle]] = []
    stack = [points]
    while stack:
        pts = stack.pop()
        if len(pts) < min_points:
            continue
        ob = fit_box(pts)
        if max(ob.size) <= max_extent or len(out) + len(stack) + 1 >= max_boxes:
            out.append((pts, ob))
            continue
        axis = int(np.argmax(ob.size))
        cut = float(np.median(pts[:, axis]))
        lo = pts[pts[:, axis] <= cut]
        hi = pts[pts[:, axis] > cut]
        if len(lo) < min_points or len(hi) < min_points:
            out.append((pts, ob))
            continue
        stack.extend((lo, hi))
    for pts, ob in out:
        ob.n_points = int(len(pts))
    return [ob for _, ob in out]


def _lo_hi(ob: Obstacle) -> Tuple[np.ndarray, np.ndarray]:
    c = np.asarray(ob.centre, dtype=np.float64)
    s = np.asarray(ob.size, dtype=np.float64)
    return c - s / 2.0, c + s / 2.0


def carve_holes(
    ob: Obstacle,
    holes: Sequence[Tuple[np.ndarray, np.ndarray]],
    workspace: Dict[str, Tuple[float, float]],
) -> List[Obstacle]:
    """AABB minus a set of AABB holes, as a small set of AABBs.

    A geometric box that happens to span an object published separately hides
    that object inside itself: the planner then cannot reach the grasp point
    even though the object has its own, tight collision box. Slab decomposition
    removes the overlap exactly, at the cost of a handful of extra boxes.
    """
    lo, hi = _lo_hi(ob)
    pieces = [(lo, hi)]
    for h_lo, h_hi in holes:
        nxt: List[Tuple[np.ndarray, np.ndarray]] = []
        for plo, phi in pieces:
            if np.any(h_hi <= plo) or np.any(h_lo >= phi):
                nxt.append((plo, phi))
                continue
            cur_lo, cur_hi = plo.copy(), phi.copy()
            for axis in range(3):
                if h_lo[axis] > cur_lo[axis]:
                    a_lo, a_hi = cur_lo.copy(), cur_hi.copy()
                    a_hi[axis] = h_lo[axis]
                    if np.all(a_hi - a_lo > 1e-3):
                        nxt.append((a_lo, a_hi))
                    cur_lo[axis] = h_lo[axis]
                if h_hi[axis] < cur_hi[axis]:
                    b_lo, b_hi = cur_lo.copy(), cur_hi.copy()
                    b_lo[axis] = h_hi[axis]
                    if np.all(b_hi - b_lo > 1e-3):
                        nxt.append((b_lo, b_hi))
                    cur_hi[axis] = h_hi[axis]
        pieces = nxt
    out: List[Obstacle] = []
    for plo, phi in pieces:
        size = phi - plo
        if np.any(size <= 1e-3):
            continue
        out.append(Obstacle(
            object_id=f"{ob.object_id}_c{len(out)}" if len(pieces) > 1 else ob.object_id,
            kind="box",
            centre=tuple(float(v) for v in (plo + phi) / 2.0),
            size=tuple(float(v) for v in size),
            n_points=ob.n_points,
            n_voxels=ob.n_voxels,
            source=ob.source,
        ))
    return out


def obstacle_id(centre: Sequence[float]) -> str:
    """Stable id from a 5 cm quantised centroid, so TTL updates keep identity."""
    q = [int(round(c / 0.05)) for c in centre]
    return f"obs_{q[0]}_{q[1]}_{q[2]}"


# ------------------------------------------------------------------ filters
def workspace_mask(points: np.ndarray, workspace: Dict[str, Tuple[float, float]]) -> np.ndarray:
    m = np.ones(len(points), dtype=bool)
    for i, axis in enumerate("xyz"):
        lo, hi = workspace[axis]
        m &= (points[:, i] >= lo) & (points[:, i] <= hi)
    return m


def voxel_downsample(points: np.ndarray, voxel: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (voxel centres, integer voxel coordinates) — numpy/CPU path."""
    idx = np.floor(points / voxel).astype(np.int64)
    uniq, inv = np.unique(idx, axis=0, return_inverse=True)
    counts = np.bincount(inv.ravel(), minlength=len(uniq))
    sums = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(sums, inv.ravel(), points)
    return sums / counts[:, None], uniq


def cluster_voxels(vox: np.ndarray, min_voxels: int) -> np.ndarray:
    """26-connected components over occupied voxels; labels start at 1, 0 = noise."""
    labels = np.zeros(len(vox), dtype=np.int32)
    grid = {tuple(v): i for i, v in enumerate(vox)}
    nxt = 0
    neigh = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
             if (dx, dy, dz) != (0, 0, 0)]
    for i in range(len(vox)):
        if labels[i]:
            continue
        nxt += 1
        stack = [i]
        labels[i] = nxt
        size = 0
        members = [i]
        while stack:
            cur = stack.pop()
            size += 1
            base = vox[cur]
            for d in neigh:
                k = grid.get((base[0] + d[0], base[1] + d[1], base[2] + d[2]))
                if k is not None and not labels[k]:
                    labels[k] = nxt
                    stack.append(k)
                    members.append(k)
        if size < min_voxels:
            for idx in members:
                labels[idx] = 0
            nxt -= 1
    return labels


def find_support_planes(
    points: np.ndarray,
    *,
    tol: float = SUPPORT_PLANE_TOL_M,
    max_planes: int = 3,
    min_frac: float = 0.08,
    min_extent_m: float = 0.20,
    max_horizontal_deg: float = 12.0,
    bin_m: float = 0.03,
    merge_m: float = 0.05,
) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray]:
    """Find near-horizontal support surfaces (floor / table / box lid).

    Horizontal candidates are found by a 1-D height histogram rather than by
    RANSAC: a support surface covers a lot of Z-bins' worth of nothing, so a
    random 3-point sample only lands inside a 12 %-inlier plane once in ~600
    tries. The histogram finds it deterministically in one pass; the plane is
    then least-squares refined and re-thresholded over the full cloud.

    Returns (remaining points, plane descriptions, keep-mask over the input).
    Each removed plane still has to be published as an obstacle — the planner
    must know about the table even though it is not something to grasp.
    """
    points = np.asarray(points, dtype=np.float64)
    keep = np.ones(len(points), dtype=bool)
    planes: List[Dict[str, Any]] = []
    floor_cos = math.cos(math.radians(max_horizontal_deg))

    for _ in range(max_planes):
        live = np.flatnonzero(keep)
        if len(live) < 500:
            break
        pts = points[live]
        z = pts[:, 2]
        lo, hi = float(z.min()), float(z.max())
        if hi - lo < 1e-6:
            break                     # a single height: nothing to split
        edges = np.arange(lo, hi + bin_m, bin_m)
        counts, edges = np.histogram(z, bins=edges)
        found = False
        for i in np.argsort(counts)[::-1]:
            if counts[i] < min_frac * len(pts):
                break
            in_bin = (z >= edges[i]) & (z < edges[i + 1])
            if not in_bin.any():
                continue
            # the bin median, not the bin centre: data piled up at the array
            # minimum (a surface at z=0) sits on the first edge, not mid-bin
            centre_z = float(np.median(z[in_bin]))
            if _try_plane(pts, live, keep, centre_z, tol, floor_cos,
                          min_frac, min_extent_m, planes):
                found = True
                break
        if not found:
            break

    return points[keep], planes, keep


def _try_plane(pts, live, keep, centre_z, tol, floor_cos,
               min_frac, min_extent_m, planes) -> bool:
    """Refine one histogram candidate into a plane; append it if it holds up."""
    z = pts[:, 2]
    slab = np.abs(z - centre_z) < tol
    if slab.sum() < 20:
        return False
    sub = pts[slab]
    mu = sub.mean(0)
    _, _, Vt = np.linalg.svd(sub - mu, full_matrices=False)
    n = Vt[2] / np.linalg.norm(Vt[2])
    if n[2] < 0:
        n = -n
    if n[2] < floor_cos:
        return False
    d = -float(n @ mu)
    inl = np.abs(pts @ n + d) < tol * 2.5     # wide: do not re-detect the same
                                              # surface three bins later
    frac = float(inl.mean())
    if frac < min_frac:
        return False
    in_plane = pts[inl]
    lo_xy = in_plane[:, :2].min(0)
    hi_xy = in_plane[:, :2].max(0)
    if float(np.hypot(*(hi_xy - lo_xy))) < min_extent_m:
        return False
    planes.append({
        "height_m": float(mu[2]),
        "normal": [round(float(v), 4) for v in n],
        "inlier_fraction": round(frac, 3),
        "extent_xy": [[round(float(a), 3) for a in lo_xy],
                      [round(float(b), 3) for b in hi_xy]],
        "n_points": int(inl.sum()),
        "rms_mm": round(float(np.sqrt(np.mean(((in_plane - mu) @ n) ** 2))) * 1000.0, 1),
    })
    keep[live[inl]] = False
    return True


# ------------------------------------------------------------------ run input
@dataclass
class RunData:
    run_dir: Path
    depth: np.ndarray
    params: Dict[str, Any]
    K: np.ndarray
    T_body_cam: np.ndarray
    segmap: Optional[np.ndarray] = None


def load_run(run_dir: Path, hand_eye: Optional[Path] = None) -> RunData:
    run_dir = Path(run_dir)
    depth, params = calib_mod.load_capture_depth(run_dir)
    K = calib_mod.get_rectified_K(params)
    seg_path = run_dir / "sam2" / "segmap.npy"
    segmap = np.load(seg_path) if seg_path.is_file() else None
    if segmap is not None and segmap.shape != depth.shape:
        raise ValueError(f"segmap {segmap.shape} != depth {depth.shape}")
    return RunData(run_dir, depth, params, K, load_T_body_cam(hand_eye, params=params), segmap)


def backproject_pixels(depth: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray,
                       mask: np.ndarray) -> np.ndarray:
    """Back-project only the pixels selected by ``mask`` (body frame)."""
    vs, us = np.nonzero(np.asarray(mask, dtype=bool))
    z = depth[vs, us]
    ok = np.isfinite(z) & (z > 0)
    vs, us, z = vs[ok], us[ok], z[ok]
    if z.size == 0:
        return np.zeros((0, 3))
    X = (us - K[0, 2]) * z / K[0, 0]
    Y = (vs - K[1, 2]) * z / K[1, 1]
    P = np.stack([X, Y, z], 1)
    return P @ T_body_cam[:3, :3].T + T_body_cam[:3, 3]


def backproject_body(depth: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray) -> np.ndarray:
    """Depth map -> points in openarm_body_link0 (numpy, CPU)."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    Z = depth.reshape(-1)
    ok = Z > 0
    X = (u.reshape(-1)[ok] - K[0, 2]) * Z[ok] / K[0, 0]
    Y = (v.reshape(-1)[ok] - K[1, 2]) * Z[ok] / K[1, 1]
    P = np.stack([X, Y, Z[ok]], -1)
    return P @ T_body_cam[:3, :3].T + T_body_cam[:3, 3]


def backproject_body_torch(depth, K, T_body_cam, device="cuda"):
    """Same as backproject_body on the GPU. Returns (points, keep_mask)."""
    import torch

    h, w = depth.shape
    dev = torch.device(device)
    Z = torch.as_tensor(depth, dtype=torch.float32, device=dev).reshape(-1)
    ok = Z > 0
    u = torch.arange(w, dtype=torch.float32, device=dev).repeat(h)
    v = torch.arange(h, dtype=torch.float32, device=dev).repeat_interleave(w)
    X = (u[ok] - float(K[0, 2])) * Z[ok] / float(K[0, 0])
    Y = (v[ok] - float(K[1, 2])) * Z[ok] / float(K[1, 1])
    P = torch.stack([X, Y, Z[ok]], 1)
    R = torch.as_tensor(T_body_cam[:3, :3], dtype=torch.float32, device=dev)
    t = torch.as_tensor(T_body_cam[:3, 3], dtype=torch.float32, device=dev)
    return (P @ R.T + t).cpu().numpy(), ok.cpu().numpy()


def voxel_downsample_torch(points, voxel):
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = torch.as_tensor(points, dtype=torch.float32, device=dev)
    idx = torch.floor(p / voxel).to(torch.int64)
    uniq, inv, counts = torch.unique(idx, dim=0, return_inverse=True, return_counts=True)
    sums = torch.zeros((len(uniq), 3), dtype=torch.float32, device=dev)
    sums.index_add_(0, inv, p)
    return (sums / counts[:, None]).cpu().numpy(), uniq.cpu().numpy()


# ------------------------------------------------------------------ pipeline
@dataclass
class Result:
    obstacles: List[Obstacle]
    timings_ms: Dict[str, float]
    stats: Dict[str, Any]
    points_body: Optional[np.ndarray] = None
    self_points: Optional[np.ndarray] = None
    keep_mask: Optional[np.ndarray] = None
    plane: Optional[Dict[str, Any]] = None
    planes: Optional[List[Dict[str, Any]]] = None


def process(
    run: RunData,
    *,
    joints: Optional[Dict[str, float]] = None,
    workspace: Optional[Dict[str, Tuple[float, float]]] = None,
    voxel: float = VOXEL_M,
    min_cluster_voxels: int = MIN_CLUSTER_VOXELS,
    fit: str = "auto",
    max_box_extent: float = 0.30,
    max_boxes: int = 24,
    self_filter: bool = True,
    support_plane: str = "auto",
    device: str = "auto",
    robot: Optional[RobotModel] = None,
    exclude_mask: Optional[np.ndarray] = None,
    group: str = "auto",
) -> Result:
    """One frame -> collision objects, with per-stage timings.

    ``exclude_mask`` is a 2-D boolean image mask of pixels to IGNORE. Pass the
    segmentation mask of the object being grasped: the target must not be
    published as an obstacle, or the planner refuses to reach it. Everything
    else in the scene is still treated as solid.

    ``group`` selects how points become objects:

    * ``"geometry"`` - the original 26-connected voxel clustering. A connected
      scene (box side + table + wall) is one object, which is how a 39x72x57 cm
      blob came to subsume the grasp target.
    * ``"mask"`` / ``"auto"`` - every SAM2 segment in ``run.segmap`` becomes its
      own obstacle, fitted only to its own points, and the segmentation is then
      removed from the geometric pass so nothing is published twice. Points
      with no mask (floor, walls, the rest of the scene) still fall back to
      geometric clustering, so the world is never under-populated.
    """
    t: Dict[str, float] = {}

    def tick(name: str, t0: float) -> float:
        t[name] = (time.perf_counter() - t0) * 1000.0
        return time.perf_counter()

    ws = workspace or WORKSPACE
    use_torch = device != "cpu"
    if use_torch:
        try:
            import torch

            use_torch = torch.cuda.is_available()
        except Exception:          # noqa: BLE001 - torch missing/broken -> CPU
            use_torch = False

    depth = run.depth
    n_excluded = 0
    if exclude_mask is not None:
        m = np.asarray(exclude_mask, dtype=bool)
        if m.shape != depth.shape:
            raise ValueError(
                f"exclude_mask shape {m.shape} does not match depth {depth.shape}")
        depth = depth.copy()
        n_excluded = int(((depth > 0) & m).sum())
        depth[m] = 0.0

    # ---- semantic grouping: one obstacle per SAM2 segment -------------------
    # Fitted from the segment's own pixels only, so an object next to a wall or
    # standing on the table cannot inherit their extent.
    mask_objects: List[Obstacle] = []
    seg = run.segmap
    if group in ("mask", "auto") and seg is not None:
        tm = time.perf_counter()
        for sid in [int(v) for v in np.unique(seg) if int(v) > 0]:
            m = seg == sid
            if int(m.sum()) < 20:
                continue
            pts_i = backproject_pixels(depth, run.K, run.T_body_cam, m)
            if len(pts_i) < 20:
                continue
            cen_i, vox_i = voxel_downsample(pts_i, voxel)
            if self_filter and len(cen_i):
                own_i = (robot or RobotModel()).self_mask(cen_i, joints)
                cen_i, vox_i = cen_i[~own_i], vox_i[~own_i]
            if len(cen_i) < 2:
                continue
            lab_i = cluster_voxels(vox_i, min_cluster_voxels)
            for lab in sorted(set(lab_i.tolist()) - {0}):
                cl = cen_i[lab_i == lab]
                parts = split_boxes(cl, max_extent=max_box_extent, max_boxes=max_boxes)
                for k, ob in enumerate(parts):
                    ob.source = f"mask:{sid}"
                    ob.n_voxels = ob.n_points if len(parts) > 1 else int(len(cl))
                    ob.object_id = (f"obj_s{sid}_{k}" if len(parts) > 1 else f"obj_s{sid}")
                    mask_objects.append(ob)
        t["mask_group"] = (time.perf_counter() - tm) * 1000.0

    if group in ("mask", "auto") and seg is not None and mask_objects:
        # the segments are published above; keep the geometric pass off them so
        # the object is not also inside a scene-sized box
        depth = depth.copy()
        depth[seg > 0] = 0.0

    t0 = time.perf_counter()
    if use_torch:
        pts, _ = backproject_body_torch(depth, run.K, run.T_body_cam, "cuda")
    else:
        pts = backproject_body(depth, run.K, run.T_body_cam)
    t0 = tick("backproject", t0)

    m = workspace_mask(pts, ws)
    pts = pts[m]
    t0 = tick("workspace", t0)

    # Voxelise first: every later stage is O(voxels), not O(pixels). At a 2 cm
    # voxel the centres are still finer than the 5 cm link radius + 2 cm margin
    # used by the self-filter, so nothing leaks through the arms.
    if len(pts):
        if use_torch:
            centres, vox = voxel_downsample_torch(pts, voxel)
        else:
            centres, vox = voxel_downsample(pts, voxel)
    else:
        centres, vox = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    t0 = tick("voxel", t0)

    if self_filter and len(centres):
        model = robot or RobotModel()
        own = model.self_mask(centres, joints)
        self_pts = centres[own]
        centres = centres[~own]
        vox = vox[~own]
    else:
        self_pts = np.zeros((0, 3))
    t0 = tick("self_filter", t0)

    planes: List[Dict[str, Any]] = []
    if support_plane != "off" and len(centres):
        centres, planes, keep = find_support_planes(centres)
        vox = vox[keep]
    t0 = tick("support_plane", t0)

    if len(centres) == 0:
        return Result(mask_objects, t,
                      {"points_in_workspace": int(len(pts)), "voxels": int(len(vox)),
                       "mask_objects": len(mask_objects),
                       "clusters": len(mask_objects)},
                      centres, self_pts, None, planes[0] if planes else None, planes)

    labels = cluster_voxels(vox, min_cluster_voxels)
    t0 = tick("cluster", t0)

    obstacles: List[Obstacle] = list(mask_objects)
    # The support surfaces are still obstacles: publish each as a thin slab
    # clipped to the workspace so the planner cannot plan through the table.
    for i, p in enumerate(planes):
        (x0, y0), (x1, y1) = p["extent_xy"]
        x0, x1 = max(x0, ws["x"][0]), min(x1, ws["x"][1])
        y0, y1 = max(y0, ws["y"][0]), min(y1, ws["y"][1])
        if x1 <= x0 or y1 <= y0:
            continue
        # The slab represents the material BELOW the surface, not above it: a
        # 25 mm-tall object sitting on the plane would otherwise have its own
        # centre inside the table box, and the planner would refuse to reach it.
        thick = SUPPORT_SLAB_M
        obstacles.append(Obstacle(
            object_id=f"support_{i}",
            kind="box",
            centre=(float((x0 + x1) / 2), float((y0 + y1) / 2),
                    float(p["height_m"]) - thick / 2),
            size=(float(x1 - x0), float(y1 - y0), thick),
            n_points=int(p.get("n_points", 0)),
            source="support",
        ))
    # points of each occupied voxel are represented by its centre; that is all
    # the fit needs at 2 cm resolution and keeps the cost flat.
    for lab in sorted(set(labels.tolist()) - {0}):
        sel = labels == lab
        cluster = centres[sel]
        if len(cluster) < min_cluster_voxels:
            continue
        if fit == "box" or (fit == "auto" and max(cluster.max(0) - cluster.min(0)) > max_box_extent):
            parts = split_boxes(cluster, max_extent=max_box_extent, max_boxes=max_boxes)
        else:
            parts = [choose_fit(cluster, fit)]
        for i, ob in enumerate(parts):
            _snap_to_support(ob, planes)
            if len(parts) == 1:
                ob.n_points = int(sel.sum())
                ob.n_voxels = int(sel.sum())
            else:
                ob.n_voxels = ob.n_points
            ob.object_id = (
                obstacle_id(ob.centre) if len(parts) == 1
                else f"{obstacle_id(ob.centre)}_{i}"
            )
            obstacles.append(ob)
    if mask_objects:
        holes = [(_lo_hi(o)) for o in mask_objects if o.kind == "box"]
        carved: List[Obstacle] = []
        for ob in obstacles:
            if ob.kind != "box" or ob.source.startswith(("support", "mask")):
                carved.append(ob)
                continue
            carved.extend(carve_holes(ob, holes, ws))
        obstacles = carved
    obstacles.sort(key=lambda o: -o.n_voxels)
    t0 = tick("fit", t0)

    voxel_volume = float(voxel) ** 3
    occupied = float(len(vox)) * voxel_volume + sum(
        max(o.n_voxels, 1) for o in mask_objects) * voxel_volume
    published = float(sum(o.volume for o in obstacles))
    stats = {
        "points_in_workspace": int(len(pts)),
        "voxels_after_filters": int(len(vox)),
        "robot_voxels_removed": int(len(self_pts)),
        "clusters": len(obstacles),
        "mask_objects": len(mask_objects),
        "published_volume_m3": round(published, 6),
        "occupied_volume_m3": round(occupied, 6),
        "over_coverage": round(published / occupied, 2) if occupied > 0 else 0.0,
        "device": "cuda" if use_torch else "cpu",
    }
    return Result(obstacles, t, stats, centres, self_pts, None,
                  planes[0] if planes else None, planes)


# ------------------------------------------------------------------ MoveIt
def to_collision_object(ob: Obstacle, *, operation: int = 0):
    """Build a moveit_msgs/CollisionObject. Import is lazy (needs ROS 2)."""
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject
    from shape_msgs.msg import SolidPrimitive

    msg = CollisionObject()
    msg.header.frame_id = "openarm_body_link0"
    msg.id = ob.object_id
    msg.operation = operation

    pose = Pose()
    pose.orientation.w = 1.0
    pose.position.x, pose.position.y, pose.position.z = [float(v) for v in ob.centre]

    primitive = SolidPrimitive()
    if ob.kind == "box":
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [max(float(v), 1e-3) for v in ob.size]
    else:
        primitive.type = SolidPrimitive.CYLINDER
        primitive.dimensions = [max(float(ob.height), 1e-3), max(float(ob.radius), 1e-3)]
    msg.primitives = [primitive]
    msg.primitive_poses = [pose]
    return msg


class ObstaclePublisher:
    """Publish collision objects and expire the ones that are no longer seen."""

    def __init__(self, node, topic: str = "/collision_object", ttl: float = 2.0) -> None:
        from moveit_msgs.msg import CollisionObject

        self._add = CollisionObject.ADD
        self._remove = CollisionObject.REMOVE
        self._pub = node.create_publisher(CollisionObject, topic, 10)
        self.ttl = float(ttl)
        self.seen: Dict[str, float] = {}

    def update(self, obstacles: Iterable[Obstacle], now: Optional[float] = None) -> Dict[str, int]:
        now = time.monotonic() if now is None else now
        added = 0
        for ob in obstacles:
            if ob.object_id.startswith(STATIC_PREFIX):
                continue   # the static scene is not this layer's to add or expire
            self._pub.publish(to_collision_object(ob, operation=self._add))
            self.seen[ob.object_id] = now
            added += 1
        removed = 0
        for oid, stamp in list(self.seen.items()):
            if oid.startswith(STATIC_PREFIX):
                del self.seen[oid]
                continue
            if now - stamp > self.ttl:
                msg = to_collision_object(
                    Obstacle(oid, "box", (0.0, 0.0, 0.0)), operation=self._remove
                )
                self._pub.publish(msg)
                del self.seen[oid]
                removed += 1
        return {"added": added, "removed": removed, "tracked": len(self.seen)}


# ------------------------------------------------------------------ visuals
def render_review(
    run: RunData,
    result: Result,
    out_png: Path,
    *,
    joints: Optional[Dict[str, float]] = None,
) -> Path:
    """2x2 review sheet: depth + kept/robot masks, and two orthographic views."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depth = run.depth
    h, w = depth.shape
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    ax = axes[0, 0]
    im = ax.imshow(np.where(depth > 0, depth, np.nan), cmap="turbo", vmin=0.2, vmax=2.0)
    ax.set_title(f"{run.run_dir.name}: depth (m)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_xticks([]), ax.set_yticks([])

    ax = axes[0, 1]
    ax.imshow(np.zeros((h, w, 3)), vmin=0, vmax=1)
    kept = result.points_body if result.points_body is not None else np.zeros((0, 3))
    selfp = result.self_points if result.self_points is not None else np.zeros((0, 3))
    for pts, colour, label in ((selfp, (1, 0.2, 0.2), "robot (removed)"),
                               (kept, (0.2, 1, 0.3), "obstacles (kept)")):
        if len(pts):
            uv = (pts - run.T_body_cam[:3, 3]) @ run.T_body_cam[:3, :3]
            z = uv[:, 2]
            ok = z > 0.05
            u = (uv[ok, 0] * run.K[0, 0] / z[ok] + run.K[0, 2]).astype(int)
            v = (uv[ok, 1] * run.K[1, 1] / z[ok] + run.K[1, 2]).astype(int)
            inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            ax.scatter(u[inside], v[inside], s=1, c=[colour], label=label)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title("points by class")
    ax.legend(loc="lower left", markerscale=6, fontsize=7)

    for ax, (i, j, name) in zip(axes[1], ((0, 1, "X (fwd) / Y (left)"),
                                          (0, 2, "X (fwd) / Z (up)"))):
        if len(kept):
            ax.scatter(kept[:, i], kept[:, j], s=1, c="0.6", label="kept")
        if len(selfp):
            ax.scatter(selfp[:, i], selfp[:, j], s=1, c="tab:red", label="robot")
        for ob in result.obstacles:
            c = ob.centre
            if ob.kind == "box":
                x0 = c[i] - ob.size[i] / 2
                y0 = c[j] - ob.size[j] / 2
                ax.add_patch(plt.Rectangle((x0, y0), ob.size[i], ob.size[j],
                                           fill=False, ec="tab:blue", lw=1.2))
            else:
                ax.add_patch(plt.Rectangle((c[i] - ob.radius, c[j] - ob.radius),
                                           2 * ob.radius, 2 * ob.radius,
                                           fill=False, ec="tab:blue", lw=1.2))
            ax.text(c[i], c[j], ob.object_id.replace("obs_", ""), fontsize=6,
                    color="tab:blue")
        ax.set_xlabel(name.split(" / ")[0])
        ax.set_ylabel(name.split(" / ")[1])
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[1, 0].set_title(f"{len(result.obstacles)} collision objects (top view)")
    axes[1, 1].set_title("side view")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


# ------------------------------------------------------------------ CLI
def _parse_kv(s: Optional[str]) -> Optional[Dict[str, float]]:
    if not s:
        return None
    return {k: float(v) for k, v in json.loads(s).items()}


def _load_joints(args) -> Optional[Dict[str, float]]:
    if args.joints_file:
        data = json.loads(Path(args.joints_file).read_text())
        if isinstance(data, dict) and "position" in data and "name" in data:
            return dict(zip(data["name"], data["position"]))
        return {k: float(v) for k, v in data.items()}
    return _parse_kv(args.joints)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, help="recorded run with depth.npy + params.json")
    p.add_argument("--watch-dir", type=Path, help="root of grasp runs; use the newest each tick")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/obstacles"))
    p.add_argument("--hand-eye", type=Path, default=None)
    p.add_argument("--joints", type=str, default=None, help='JSON dict, e.g. \'{"openarm_left_joint1": 0.2}\'')
    p.add_argument("--joints-file", type=Path, default=None, help="JSON dict or /joint_states message dump")
    p.add_argument("--voxel", type=float, default=VOXEL_M)
    p.add_argument("--min-cluster-voxels", type=int, default=MIN_CLUSTER_VOXELS)
    p.add_argument("--fit", choices=("auto", "box", "cylinder"), default="auto")
    p.add_argument("--max-box-extent", type=float, default=0.30,
                   help="split bigger clusters into boxes no larger than this [m]")
    p.add_argument("--max-boxes", type=int, default=24)
    p.add_argument("--support-plane", choices=("auto", "off"), default="auto")
    p.add_argument("--group", choices=("auto", "geometric", "mask"), default="auto",
                   help="auto/mask: one obstacle per SAM2 segment, geometry for the rest")
    p.add_argument("--no-mask-group", action="store_true",
                   help="force pure geometric clustering (the pre-2026-11-04 behaviour)")
    p.add_argument("--no-self-filter", action="store_true")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--exclude-segment", type=int, default=None,
                   help="exclude this segment id from sam2/segmap.npy - the object being "
                        "grasped must not become an obstacle, or the planner cannot reach it")
    p.add_argument("--exclude-segment-all", action="store_true",
                   help="exclude every nonzero segment in sam2/segmap.npy (all detected objects)")
    p.add_argument("--viz", action="store_true")
    p.add_argument("--write-json", action="store_true")
    p.add_argument("--publish", action="store_true", help="publish to /collision_object (needs move_group)")
    p.add_argument("--ttl", type=float, default=2.0)
    p.add_argument("--hz", type=float, default=2.0)
    p.add_argument("--ticks", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1, help="median timing over N runs")
    return p.parse_args(argv)


def _newest_run(root: Path) -> Optional[Path]:
    runs = [d for d in root.iterdir() if (d / "depth.npy").is_file()]
    return max(runs, key=lambda d: d.stat().st_mtime) if runs else None


def main(argv=None) -> int:
    args = parse_args(argv)
    joints = _load_joints(args)

    node = publisher = None
    if args.publish:
        import rclpy

        rclpy.init()
        node = rclpy.create_node("openarm_obstacles")
        publisher = ObstaclePublisher(node, ttl=args.ttl)

    try:
        for tick in range(args.ticks):
            run_dir = args.run_dir
            if args.watch_dir:
                run_dir = _newest_run(args.watch_dir)
                if run_dir is None:
                    print(f"no run directories under {args.watch_dir}")
                    return 1
            if run_dir is None:
                print("need --run-dir or --watch-dir")
                return 2

            run = load_run(run_dir, args.hand_eye)
            exclude = None
            if args.exclude_segment is not None or args.exclude_segment_all:
                seg_path = run_dir / "sam2" / "segmap.npy"
                if not seg_path.is_file():
                    print(f"{seg_path} missing; cannot exclude a segment", file=sys.stderr)
                    return 2
                seg = np.load(seg_path)
                if args.exclude_segment_all:
                    exclude = seg > 0
                else:
                    exclude = seg == args.exclude_segment
                if exclude.shape != run.depth.shape:
                    print(f"segmap {exclude.shape} != depth {run.depth.shape}", file=sys.stderr)
                    return 2
                print(f"excluding {int(exclude.sum())} px "
                      f"({'all segments' if args.exclude_segment_all else f'segment {args.exclude_segment}'})")
            best: Optional[Result] = None
            for _ in range(max(1, args.repeat)):
                res = process(
                    run, joints=joints, voxel=args.voxel,
                    min_cluster_voxels=args.min_cluster_voxels, fit=args.fit,
                    max_box_extent=args.max_box_extent, max_boxes=args.max_boxes,
                    self_filter=not args.no_self_filter,
                    support_plane=args.support_plane, device=args.device,
                    exclude_mask=exclude,
                    group="geometric" if args.no_mask_group else args.group,
                )
                best = res if best is None else _merge_timings(best, res)
            res = best

            print(f"[{run.run_dir.name}] {len(res.obstacles)} objects  "
                  + "  ".join(f"{k}={v:.1f}ms" for k, v in res.timings_ms.items()))
            for ob in res.obstacles:
                d = ob.to_dict()
                print(f"  {d['id']:<18} {d['kind']:<8} centre={d['centre']} "
                      f"{'size=' + str(d['size']) if d['kind'] == 'box' else 'r=' + str(d['radius']) + ' h=' + str(d['height'])}"
                      f"  voxels={d['n_voxels']}")
            if res.plane:
                print(f"  support plane z={res.plane['height_m']:.3f} m "
                      f"(inliers {res.plane['inlier_fraction']:.0%})")

            if args.write_json:
                out = Path(args.out_dir) / f"{run.run_dir.name}_obstacles.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({
                    "run_dir": str(run.run_dir),
                    "frame": "openarm_body_link0",
                    "timings_ms": {k: round(v, 2) for k, v in res.timings_ms.items()},
                    "stats": res.stats,
                    "support_planes": res.planes or [],
                    "obstacles": [o.to_dict() for o in res.obstacles],
                }, indent=2))
                print(f"  wrote {out}")

            if args.viz:
                png = render_review(run, res, Path(args.out_dir) / f"{run.run_dir.name}_obstacles.png",
                                    joints=joints)
                print(f"  wrote {png}")

            if publisher is not None:
                counts = publisher.update(res.obstacles)
                print(f"  published added={counts['added']} removed={counts['removed']} "
                      f"tracked={counts['tracked']}")
                rclpy.spin_once(node, timeout_sec=0.0)

            if args.ticks > 1:
                time.sleep(max(0.0, 1.0 / max(args.hz, 1e-3)))
    finally:
        if node is not None:
            node.destroy_node()
            rclpy.shutdown()
    return 0


def _merge_timings(a: Result, b: Result) -> Result:
    """Keep the minimum per stage across repeats (best-case timing)."""
    merged = dict(a.timings_ms)
    for k, v in b.timings_ms.items():
        merged[k] = min(merged.get(k, v), v)
    a.timings_ms = merged
    return a


if __name__ == "__main__":
    raise SystemExit(main())
