#!/usr/bin/env python3
"""Path clearance check: refuse to execute a trajectory that touches the world.

The 2026-11-01 crash happened because nothing looked at the path against the
obstacles -- MoveIt planned in an empty scene, and the executor sent whatever it
got. This module is the missing gate, and it is deliberately independent of the
planner: it re-derives the robot's swept volume from the URDF at every waypoint
and measures it against the same ``Obstacle`` list that fills the planning scene
(:class:`pipeline.obstacles.Obstacle`).

Why not ask MoveIt? Because the question "is this trajectory clear?" has to be
answerable for a trajectory that came from anywhere -- MoveIt, cuRobo, a
recorded run, or a hand-written list -- and the answer must not depend on the
planner's internal state. It also runs offline, which is how the check itself
gets tested.

Geometry
--------
The arm is approximated by the capsule chain in ``pipeline.obstacles``
(``ARM_SEGMENTS``: one capsule per link pair, radius 4-5.5 cm) plus the static
body and head boxes. Each capsule axis is sampled every ``sample_step_m`` and
the point is measured against every obstacle; the reported clearance is
``distance - capsule_radius``.

That approximation is the honest limit of this check: it over-estimates the arm
near elbows (a capsule is fatter than the link) and under-estimates it where a
link is wider than its capsule. For a 20 mm threshold on 40-55 mm capsules the
error is a few millimetres, which is the right order for "refuse if closer than
N mm" and is stated here rather than implied.

What this does NOT do: self-collision (the arm against itself), and it cannot
see obstacles the perception layer missed. It is a check on the plan, not on the
world model.

``include_body`` (off by default) measures the arm against the torso and head
bounding boxes from ``pipeline.obstacles``. It is off because those boxes are
STL *bounding* boxes that contain the arm mounts themselves, so the shoulder
reads as a 50 mm collision at every pose. Use it only with a tighter body
collision geometry; as written it produces false refusals.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.obstacles import ARM_SEGMENTS, BODY_BOX, HEAD_BOX, Obstacle, RobotModel

DEFAULT_THRESHOLD_M = 0.020     # refuse if any part of the arm gets this close
DEFAULT_STEP_M = 0.010          # capsule sampling step
EARLY_EXIT_MARGIN_M = 0.001     # stop sampling a capsule once this far under


class PathCollisionError(RuntimeError):
    """The trajectory comes closer to an obstacle than the threshold allows."""


@dataclass
class ClearanceHit:
    waypoint: int
    link: str
    obstacle_id: str
    distance_m: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "waypoint": self.waypoint,
            "link": self.link,
            "obstacle": self.obstacle_id,
            "clearance_mm": round(self.distance_m * 1000.0, 1),
        }


@dataclass
class PathReport:
    ok: bool
    threshold_m: float
    min_clearance_m: float
    n_waypoints: int
    worst: Optional[ClearanceHit] = None
    per_waypoint_m: List[float] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "threshold_mm": round(self.threshold_m * 1000.0, 1),
            "min_clearance_mm": (
                None if not np.isfinite(self.min_clearance_m)
                else round(self.min_clearance_m * 1000.0, 1)
            ),
            "n_waypoints": self.n_waypoints,
            "worst": None if self.worst is None else self.worst.to_dict(),
            "per_waypoint_mm": [round(v * 1000.0, 1) for v in self.per_waypoint_m],
        }


# ---------------------------------------------------------------- geometry


def point_box_distance(p: np.ndarray, centre: Sequence[float], size: Sequence[float]) -> np.ndarray:
    """Distance from points to an axis-aligned box (0 inside)."""
    c = np.asarray(centre, dtype=np.float64)
    h = np.asarray(size, dtype=np.float64) / 2.0
    d = np.abs(np.asarray(p, dtype=np.float64) - c) - h
    return np.linalg.norm(np.maximum(d, 0.0), axis=-1)


def point_cylinder_distance(
    p: np.ndarray, centre: Sequence[float], radius: float, height: float
) -> np.ndarray:
    """Distance from points to a vertical cylinder (0 inside)."""
    p = np.asarray(p, dtype=np.float64)
    c = np.asarray(centre, dtype=np.float64)
    dxy = np.linalg.norm(p[:, :2] - c[:2], axis=1) - float(radius)
    dz = np.abs(p[:, 2] - c[2]) - float(height) / 2.0
    radial = np.maximum(dxy, 0.0)
    axial = np.maximum(dz, 0.0)
    return np.sqrt(radial ** 2 + axial ** 2)


def capsule_points(a: np.ndarray, b: np.ndarray, step_m: float) -> np.ndarray:
    """Points along a capsule axis, including both ends."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    length = float(np.linalg.norm(b - a))
    n = max(2, int(math.ceil(length / max(step_m, 1e-3))) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return a + t * (b - a)


def load_obstacles(path: Optional[Path]) -> List[Obstacle]:
    """Read the JSON written by ``pipeline.obstacles`` (a list of dicts)."""
    if path is None:
        return []
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("obstacles", raw.get("objects", []))
    out: List[Obstacle] = []
    for d in raw:
        kind = d.get("kind", "box")
        out.append(
            Obstacle(
                object_id=str(d.get("id", d.get("object_id", "obstacle"))),
                kind=kind,
                centre=tuple(d["centre"]),
                size=tuple(d.get("size") or (0.0, 0.0, 0.0)),
                radius=float(d.get("radius") or 0.0),
                height=float(d.get("height") or 0.0),
            )
        )
    return out


# ---------------------------------------------------------------- the check


def _obstacle_distance(points: np.ndarray, ob: Obstacle) -> np.ndarray:
    if ob.kind == "cylinder":
        return point_cylinder_distance(points, ob.centre, ob.radius, ob.height)
    return point_box_distance(points, ob.centre, ob.size)


def check_path(
    q_path: Sequence[Sequence[float]],
    obstacles: Iterable[Obstacle],
    *,
    model: Optional[RobotModel] = None,
    threshold_m: float = DEFAULT_THRESHOLD_M,
    sample_step_m: float = DEFAULT_STEP_M,
    include_body: bool = False,
    segments: Optional[Sequence[Tuple[str, str, float]]] = None,
) -> PathReport:
    """Minimum clearance between the arm along ``q_path`` and the obstacles.

    ``q_path`` is a sequence of 7-vectors (or dicts of joint name -> value) in
    the order the controller will execute them. Every waypoint is checked; the
    trajectory is sampled as *waypoints*, not interpolated between them, so a
    path with sparse waypoints can still slip between two samples -- the
    executor's interpolated trajectories are dense enough (25-50 ms steps) that
    this is not the limiting error, and the alternative (interpolating joint
    space here) would duplicate the controller's job.
    """
    obstacles = list(obstacles)
    model = model or RobotModel()
    # ``segments`` lets a caller describe a different end effector: the default
    # table ends in one 55 mm capsule from the hand to the TCP, which is far too
    # fat for a parallel gripper and would flag every grasp as a desk collision.
    segments = list(segments) if segments is not None else list(ARM_SEGMENTS)
    joint_names = [f"openarm_left_joint{i}" for i in range(1, 8)]

    if not q_path:
        return PathReport(False, threshold_m, float("nan"), 0, reason="empty trajectory")
    if not obstacles:
        # No world is itself a refusal: this is the exact condition that let the
        # arm punch the box. Callers that truly want an unworlded check pass an
        # explicit allow flag through check_path_allow_empty().
        return PathReport(
            False, threshold_m, float("nan"), len(q_path),
            reason="no obstacles in the world: refusing to certify a path "
                   "against an empty scene",
        )

    worst: Optional[ClearanceHit] = None
    worst_d = float("inf")
    per_waypoint: List[float] = []

    for i, q in enumerate(q_path):
        if isinstance(q, dict):
            qd = {k: float(v) for k, v in q.items()}
        else:
            qd = {n: float(v) for n, v in zip(joint_names, np.asarray(q).reshape(-1))}
        frames = model.forward(qd)
        wp_min = float("inf")
        for a_name, b_name, radius in segments:
            if not a_name.startswith("openarm_left") or a_name not in frames or b_name not in frames:
                continue
            pts = capsule_points(frames[a_name][:3, 3], frames[b_name][:3, 3], sample_step_m)
            for ob in obstacles:
                d = float(np.min(_obstacle_distance(pts, ob))) - radius
                if d < wp_min:
                    wp_min = d
                if d < worst_d:
                    worst_d = d
                    worst = ClearanceHit(i, b_name, ob.object_id, d)
        if include_body:
            # The arm must also stay out of the torso and the head. The first two
            # segments are the ones mounted ON the torso (link0/link1 sit inside
            # BODY_BOX by construction), so they are excluded -- otherwise every
            # path "collides" at the shoulder.
            for name, (lo, hi) in (("torso", BODY_BOX), ("head", HEAD_BOX)):
                size = np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64)
                centre = (np.asarray(hi, dtype=np.float64) + np.asarray(lo, dtype=np.float64)) / 2.0
                for k, (a_name, b_name, radius) in enumerate(segments):
                    if not a_name.startswith("openarm_left") or k < 2:
                        continue
                    if a_name not in frames or b_name not in frames:
                        continue
                    pts = capsule_points(frames[a_name][:3, 3], frames[b_name][:3, 3], sample_step_m)
                    d = float(np.min(point_box_distance(pts, centre, size))) - radius
                    wp_min = min(wp_min, d)
                    if d < worst_d:
                        worst_d = d
                        worst = ClearanceHit(i, b_name, name, d)
        per_waypoint.append(wp_min)

    min_clear = worst_d
    ok = bool(np.isfinite(min_clear) and min_clear >= threshold_m)
    if ok:
        reason = f"clearance {min_clear * 1000:.1f} mm >= {threshold_m * 1000:.1f} mm"
    elif worst is None:
        reason = "no measurable clearance"
    else:
        reason = (
            f"{worst.link} at waypoint {worst.waypoint} is "
            f"{worst.distance_m * 1000:.1f} mm from {worst.obstacle_id} "
            f"(threshold {threshold_m * 1000:.1f} mm)"
        )
    return PathReport(
        ok=ok,
        threshold_m=threshold_m,
        min_clearance_m=min_clear,
        n_waypoints=len(q_path),
        worst=worst,
        per_waypoint_m=per_waypoint,
        reason=reason,
    )


def assert_path_clear(
    q_path: Sequence[Sequence[float]],
    obstacles: Iterable[Obstacle],
    *,
    threshold_m: float = DEFAULT_THRESHOLD_M,
    **kwargs: Any,
) -> PathReport:
    """``check_path`` that raises :class:`PathCollisionError` when it refuses."""
    report = check_path(q_path, obstacles, threshold_m=threshold_m, **kwargs)
    if not report.ok:
        raise PathCollisionError(report.reason)
    return report


def check_json(path: Optional[Path] = None, **kwargs: Any) -> PathReport:
    """Convenience wrapper used by the CLI: reads the trajectory from JSON.

    The file is ``{"trajectory": {"joint_names": [...], "points": [[...], ...]}}``
    -- the same shape ``pick_plan.json`` stores.
    """
    if path is None:
        raise ValueError("path required")
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    traj = raw.get("trajectory", raw)
    pts = traj["points"] if isinstance(traj, dict) else traj
    obstacles = load_obstacles(kwargs.pop("obstacles_path", None))
    return check_path(pts, obstacles, **kwargs)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="check a planned path for clearance")
    ap.add_argument("trajectory", type=Path, help="JSON with joint-space points")
    ap.add_argument("--obstacles", type=Path, default=None,
                    help="JSON list from pipeline.obstacles --write-json")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD_M,
                    help="refuse below this clearance [m] (default 0.02)")
    args = ap.parse_args(argv)

    raw = json.loads(args.trajectory.read_text(encoding="utf-8"))
    traj = raw.get("trajectory", raw)
    pts = traj["points"] if isinstance(traj, dict) else traj
    report = check_path(
        pts, load_obstacles(args.obstacles), threshold_m=args.threshold
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.ok else 1
