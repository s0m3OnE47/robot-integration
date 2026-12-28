#!/usr/bin/env python3
"""Closed-loop pick: perceive -> plan -> execute -> verify -> retry | succeed | abort.

Why this exists
---------------
``pipeline/execute_pick.py`` runs one fixed sequence and trusts it: it cannot
tell a grasp from an empty close, and it has no way to recover. This module
adds the loop around that sequence, with three rules that make the difference:

1. **A grasp is only "likely" when the fingers stop short.** With
   ``goal_tolerance`` at 1 mm the finger encoder is a real measurement, so a
   close that ends more than 2 mm above the command, and holds, means something
   is between the jaws. See :func:`verify_grasp` for the rule and its failure
   modes.
2. **Nothing is committed until the object has been seen to move.** After a
   short lift the target is segmented again and its 3-D centroid must track the
   TCP. See :func:`verify_lift`.
3. **A retry is never a repeat.** A failed grasp is re-perceived and the next
   ranked candidate is tried; the pose that just failed is excluded. Failures
   here are systematic (transform error, wrong closing width, an obstruction),
   so re-running the same pose reproduces the same failure -- and worse, each
   attempt nudges the object somewhere unknown.

The module is deliberately free of ROS imports at module level: the loop talks
to injected ``perceive`` / ``execute`` objects, so the whole thing is testable
with fakes (``tests/test_autonomy.py``) and the ROS wiring stays in one place
(see :class:`MoveItExecutor`, which is the only hardware-facing part and is not
covered by the unit tests).

Units, unless a name says otherwise: metres, radians, seconds. Frames:
``openarm_body_link0`` for anything named ``T_base_*``, ``left_camera`` for
``T_cam_*``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.grasp_select import (
    apply_gripper_frame,
)

# --- tuning -----------------------------------------------------------------

MAX_RETRIES = 2                 # three attempts maximum (1 + 2 retries)
VERIFY_WINDOW_S = 0.30          # how long the fingers must hold still
VERIFY_SAMPLE_PERIOD_S = 0.02   # ~50 Hz over the window
VERIFY_MIN_SAMPLES = 6          # below this the window proved nothing
PLATEAU_BAND_M = 0.0005         # peak-to-peak "not moving" band, 0.5 mm
SHORTFALL_MIN_M = 0.002         # fingers stopped this far above the command
FREE_SPACE_BAND_M = 0.001       # an empty close lands within this of the command
LIFT_SHORT_M = 0.025            # verification lift before committing
COMMIT_LIFT_M = 0.080           # lift once the grasp is verified
DEFAULT_STANDOFF_M = 0.08       # pregrasp retreat along the approach axis
LIFT_ACCEPT_ALONG = 0.5         # object must move this fraction of the lift
LIFT_ACCEPT_SLACK_M = 0.008     # absolute slack in the centroid/tcp comparison
LIFT_ACCEPT_SLACK_REL = 0.35    # or this fraction of the lift, whichever is larger

DEFAULT_VELOCITY_SCALE = 0.05
DEFAULT_ACCEL_SCALE = 0.05
MAX_VELOCITY_SCALE = 0.25       # hard ceiling for this module
MAX_ACCEL_SCALE = 0.25

# Finger joint: prismatic, metres, 0.000-0.044 (openarm_hand.xacro:72).
# Measured on this robot: gap between the jaws = 2 * (q - 0.002).
FINGER_ZERO_M = 0.002
FINGER_MIN_M = 0.000
FINGER_MAX_M = 0.044
# Grip force of one finger per metre that the goal lies behind it: kp_hand 30 Nm/rad (control_gains.yaml), 23.8 motor
# rad per metre, shared by two fingers. Calculated, not measured: the driver reports no gripper torque.
FINGER_N_PER_M = 30.0 * 23.8 ** 2 / 2
MIN_RETRY_SEPARATION_M = 0.005  # a retry must move the fingers this far


class WorkspaceError(RuntimeError):
    """A planned pose falls outside the documented workspace box."""


class ExecutionError(RuntimeError):
    """A motion, gripper command, or planner step failed."""


class NotSent(ExecutionError):
    """Refused before anything was sent to the controller: the arm did not move for this step."""


class HoldUncertain(ExecutionError):
    """The hand may hold the object, but the grasp or lift could not be identified. Never open automatically."""


class DescentRefused(ExecutionError):
    """Measured sag says the pads would reach the table. Another candidate at the
    same height would meet the same arm, so this ends the pick instead of retrying."""


# --- workspace --------------------------------------------------------------


@dataclass(frozen=True)
class WorkspaceBox:
    """Axis-aligned box in ``openarm_body_link0`` that a target must be inside.

    Defaults are a conservative subset of the left arm's reachable TCP set,
    sampled with FK over the URDF joint limits (30k random configurations,
    left arm mounted at ``(0, 0.030, 0.697)``, ``rpy (-pi/2, 0, 0)``):

    * ``x`` max 0.34: ``camera_mount.yaml`` records that ``x = 0.35`` at
      ``z = 0.20`` is 12.7 mm beyond reach, so 0.34 is inside the envelope with
      margin. ``x`` min 0.15 keeps the hand in front of the torso.
    * ``z`` min 0.15: the place pose is at 0.20; anything below 0.15 is through
      the table (the TCP carries ~80 mm of hand below it).
    * ``y`` +/-0.20 and ``z`` max 0.45: frontal region both arms can reach.

    These are **provisional**. They are a subset of the sampled reachable set,
    not a measured obstacle map: the table, the camera head, and the body are
    not modelled. Re-derive after Test 0b (table plane) and record the numbers
    here.
    """

    xmin: float = 0.16   # operator-approved 2026-11-12 (report §12.2): left arm, straight-down grasps at the
    xmax: float = 0.33   # table floor, normal branch only, from the cuRobo free grid. Was x 0.15-0.34,
    ymin: float = -0.06  # y +-0.20.
    ymax: float = 0.36
    zmin: float = 0.15
    zmax: float = 0.45
    frame: str = "openarm_body_link0"
    name: str = "approved WorkspaceBox"
    # a named extension for plan-only runs: RealBackend and CuroboPickExecutor refuse it when motion could follow
    dry_run_only: bool = False

    def contains(self, xyz: Sequence[float]) -> bool:
        x, y, z = (float(v) for v in np.asarray(xyz, dtype=np.float64).reshape(3))
        return (
            self.xmin <= x <= self.xmax
            and self.ymin <= y <= self.ymax
            and self.zmin <= z <= self.zmax
        )

    def reject_reason(self, xyz: Sequence[float]) -> Optional[str]:
        if self.contains(xyz):
            return None
        x, y, z = (float(v) for v in np.asarray(xyz, dtype=np.float64).reshape(3))
        return (
            f"outside workspace {self.frame}: "
            f"x={x:.3f} in [{self.xmin:.2f},{self.xmax:.2f}], "
            f"y={y:.3f} in [{self.ymin:.2f},{self.ymax:.2f}], "
            f"z={z:.3f} in [{self.zmin:.2f},{self.zmax:.2f}]"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dry_run_only": self.dry_run_only,
            "frame": self.frame,
            "x": [self.xmin, self.xmax],
            "y": [self.ymin, self.ymax],
            "z": [self.zmin, self.zmax],
        }


DEFAULT_WORKSPACE = WorkspaceBox()

# Dry-run extensions for the 2026-11-27 scene (the user will not move the box or the remote): the
# remote's grasps are at x 0.335-0.39 and the box (centre 0.39, -0.135) is on the robot's right.
# Approved by Bunty for DRY RUNS ONLY (2026-11-27); live motion inside them needs the user's approval.
# Every record that uses them says "outside approved workspace, dry-run extension".
DRYRUN_PICK_ZONE_1127 = WorkspaceBox(xmax=0.40, name="dry-run pick-zone extension 2026-11-27 (x <= 0.40)",
                                     dry_run_only=True)
DRYRUN_PLACE_ZONE_1127 = WorkspaceBox(xmin=0.16, xmax=0.40, ymin=-0.16, ymax=0.36, zmin=0.15, zmax=0.55,
                                      name="dry-run place-zone extension 2026-11-27 (x <= 0.40, y >= -0.16, z <= 0.55)",
                                      dry_run_only=True)

# LIVE extension for the rearranged 2026-11-27 layout. User decision via Bunty (message 8d184409, 2026-11-27):
# "Widen the approved area" -- x max 0.33 -> 0.39 (+60 mm), y min -0.06 -> -0.08 (+20 mm on the side the drop
# crossed), z max 0.45 -> 0.475 (+25 mm); nothing else changes. For this layout only; not the default.
# Pick and place both use it. Anything outside these bounds is refused, live or dry.
LIVE_ZONE_1127_REARRANGED = WorkspaceBox(xmin=0.16, xmax=0.39, ymin=-0.08, ymax=0.36, zmin=0.15, zmax=0.475,
                                         name="user-approved live extension 2026-11-27 rearranged layout "
                                              "(x <= 0.39, y >= -0.08, z <= 0.475)",
                                         dry_run_only=False)


# --- gripper geometry -------------------------------------------------------


def finger_gap_m(finger_position_m: float) -> float:
    """Jaw gap for a finger joint reading (measured mapping on this robot)."""
    return max(0.0, 2.0 * (float(finger_position_m) - FINGER_ZERO_M))


def close_position_for_width(width_m: float, preload_m: float = 0.002) -> float:
    """Finger command that closes on an object of ``width_m`` with a preload.

    Closing to a fixed ``0.004`` is unsafe and uninformative: the effort clamp
    is inert on this hardware (the v10 plugin passes torque 0.0), so the squeeze
    force is whatever the position servo generates from the residual error --
    unbounded. Commanding the measured width minus a small preload keeps the
    residual, and therefore the force, predictable, and keeps the fingers from
    driving through the object.

    Below ~4 mm the jaws cannot grip at all (the finger zero is 2 mm and the
    tips have thickness), so a narrower estimate can only produce a pinch at
    the tips; the caller should reject such a candidate rather than close on it.
    """
    gap = max(0.0, float(width_m) - float(preload_m))
    return float(np.clip(gap / 2.0 + FINGER_ZERO_M, FINGER_MIN_M, FINGER_MAX_M))


# --- candidates and plans ---------------------------------------------------


@dataclass(frozen=True)
class GraspCandidate:
    """One Contact-GraspNet grasp, already mapped into the body frame."""

    seg_id: str
    index: int
    score: float
    T_cam: np.ndarray
    T_base: np.ndarray
    width_m: Optional[float] = None

    @property
    def xyz(self) -> np.ndarray:
        return self.T_base[:3, 3]

    def key(self) -> str:
        return f"seg{self.seg_id}#{self.index}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key(),
            "score": float(self.score),
            "xyz": [round(float(v), 4) for v in self.T_base[:3, 3]],
            "width_m": self.width_m,
            "T_base": np.round(self.T_base, 5).tolist(),
        }


@dataclass(frozen=True)
class PickPlan:
    """Named poses for one candidate, all in ``openarm_body_link0``."""

    pregrasp: np.ndarray
    grasp: np.ndarray
    lift_short: np.ndarray
    lift: np.ndarray
    place: Optional[np.ndarray] = None

    def named(self) -> Dict[str, np.ndarray]:
        out = {
            "pregrasp": self.pregrasp,
            "grasp": self.grasp,
            "lift_short": self.lift_short,
            "lift": self.lift,
        }
        if self.place is not None:
            out["place"] = self.place
        return out


def rank_candidates(
    grasps: Dict[str, Any],
    T_base_cam: np.ndarray,
    *,
    box: WorkspaceBox = DEFAULT_WORKSPACE,
    min_score: float = 0.0,
    min_separation_m: float = 0.010,
    min_separation_rad: float = 0.15,
    limit: Optional[int] = None,
) -> Tuple[List[GraspCandidate], List[Dict[str, Any]]]:
    """Order Contact-GraspNet grasps best-first, dropping unusable ones.

    Beyond the score, two filters matter for retries:

    * workspace: a pose outside ``box`` is rejected here rather than after
      planning (a failed plan costs seconds and tells you nothing).
    * separation: two grasps 2 mm apart are the same grasp for our purposes,
      and retrying one after the other is a blind repeat in disguise. Poses
      within ``min_separation_m`` and ``min_separation_rad`` of a
      higher-scored one are dropped, so "next ranked" always means a
      physically different attempt.

    A ``widths`` list in the payload (metres, one per grasp) is carried through
    to ``GraspCandidate.width_m``. Contact-GraspNet never wrote one, so a raw
    CGN export still yields ``None`` and the loop falls back to the configured
    close and logs that the force is unclamped; ``pipeline.grasp_sampler`` and
    ``grasp_sampler.estimate_width_for_pose`` do supply it.
    """
    T_base_cam = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)
    segments = grasps.get("segments", grasps)
    raw: List[Tuple[float, str, int, np.ndarray, Optional[float]]] = []
    for seg_id, payload in segments.items():
        Ts = payload.get("grasps") or []
        scores = payload.get("scores") or []
        widths = payload.get("widths") or []
        for i, T in enumerate(Ts):
            score = float(scores[i]) if i < len(scores) else 0.0
            w = widths[i] if i < len(widths) else None
            try:
                w = None if w is None else float(w)
            except (TypeError, ValueError):
                w = None
            if w is not None and not (np.isfinite(w) and w > 0.0):
                w = None
            raw.append((score, str(seg_id), i,
                        np.asarray(T, dtype=np.float64).reshape(4, 4), w))
    raw.sort(key=lambda r: r[0], reverse=True)

    kept: List[GraspCandidate] = []
    rejected: List[Dict[str, Any]] = []
    for score, seg_id, index, T_cam, width in raw:
        entry = {"seg_id": seg_id, "index": index, "score": score}
        if width is not None:
            entry["width_m"] = round(float(width), 4)
        if score < min_score:
            rejected.append({**entry, "reason": f"score {score:.3f} < {min_score:.3f}"})
            continue
        T_base = T_base_cam @ apply_gripper_frame(T_cam)
        reason = box.reject_reason(T_base[:3, 3])
        if reason:
            rejected.append({**entry, "reason": reason})
            continue
        if not np.all(np.isfinite(T_base)):
            rejected.append({**entry, "reason": "non-finite pose"})
            continue
        duplicate_of = None
        for other in kept:
            dt = np.linalg.norm(T_base[:3, 3] - other.T_base[:3, 3])
            dR = T_base[:3, :3].T @ other.T_base[:3, :3]
            ang = np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))
            if dt < min_separation_m and ang < min_separation_rad:
                duplicate_of = other.key()
                break
        if duplicate_of is not None:
            rejected.append(
                {**entry, "reason": f"duplicate of {duplicate_of} within "
                                    f"{min_separation_m*1000:.0f} mm"}
            )
            continue
        kept.append(
            GraspCandidate(
                seg_id=seg_id,
                index=index,
                score=score,
                T_cam=T_cam,
                T_base=T_base,
                width_m=width,
            )
        )
        if limit is not None and len(kept) >= limit:
            break
    return kept, rejected


def _translate_local(T: np.ndarray, xyz_local: Sequence[float]) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    out = T.copy()
    out[:3, 3] = T[:3, 3] + T[:3, :3] @ np.asarray(xyz_local, dtype=np.float64).reshape(3)
    return out


def _translate_world(T: np.ndarray, xyz_world: Sequence[float]) -> np.ndarray:
    out = np.asarray(T, dtype=np.float64).reshape(4, 4).copy()
    out[:3, 3] = out[:3, 3] + np.asarray(xyz_world, dtype=np.float64).reshape(3)
    return out


def plan_candidate(
    candidate: GraspCandidate,
    *,
    box: WorkspaceBox = DEFAULT_WORKSPACE,
    T_base_place: Optional[np.ndarray] = None,
    standoff_m: float = DEFAULT_STANDOFF_M,
    lift_m: float = LIFT_SHORT_M,
    commit_lift_m: float = COMMIT_LIFT_M,
) -> PickPlan:
    """Build the named poses for one grasp and check every one against ``box``.

    The pregrasp retreats along the gripper's own -Z (the approach axis), so the
    last 80 mm into the object is a straight line *if the executor interpolates
    the approach*. ``lift_short`` is what verification uses; ``lift`` is the
    committed height. Raises :class:`WorkspaceError` naming the offending pose.
    """
    T_grasp = np.asarray(candidate.T_base, dtype=np.float64).reshape(4, 4)
    plan = PickPlan(
        pregrasp=_translate_local(T_grasp, [0.0, 0.0, -float(standoff_m)]),
        grasp=T_grasp,
        lift_short=_translate_world(T_grasp, [0.0, 0.0, float(lift_m)]),
        lift=_translate_world(T_grasp, [0.0, 0.0, float(commit_lift_m)]),
        place=None if T_base_place is None else np.asarray(T_base_place, dtype=np.float64).reshape(4, 4),
    )
    for name, T in plan.named().items():
        reason = box.reject_reason(T[:3, 3])
        if reason:
            raise WorkspaceError(f"{candidate.key()} {name} {reason}")
    return plan


def top_down_same_closing(T_grasp: np.ndarray, *, yaw_offset: float = 0.0, flip: bool = False) -> np.ndarray:
    """Straight-down pose at the same point, jaws closing along the same line.

    The jaws travel along tool +Y. ``yaw_offset`` turns them about body Z off that
    line; ``flip`` is the same grasp with the hand turned 180 deg (the jaws are
    symmetric, the wrist is not, so the two have different joint margins).
    """
    T = np.asarray(T_grasp, dtype=np.float64).reshape(4, 4)
    c = T[:2, 1]
    if float(np.linalg.norm(c)) < 1e-6:
        raise ValueError("jaw axis is vertical: no top-down pose closes along it")
    # Rz(yaw) @ diag(1, -1, -1) has tool +Y = (sin yaw, -cos yaw, 0)
    yaw = float(np.arctan2(c[0], -c[1])) + float(yaw_offset) + (np.pi if flip else 0.0)
    cy, sy = np.cos(yaw), np.sin(yaw)
    out = np.eye(4)
    out[:3, :3] = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
    out[:3, 3] = T[:3, 3]
    return out


# How far the jaws may turn off the sampled closing line to reach a pose the arm
# can hold. Inside a friction cone of about 15 deg (mu ~ 0.27) they still pinch;
# past it they rotate the object on the table instead. Not measured on this hand.
MAX_CLOSING_OFFSET_DEG = 15.0
CLOSING_OFFSET_STEP_DEG = 6.0
GOOD_MARGIN_RAD = 0.10           # enough joint margin to stop trading jaw alignment for more


def reachable_candidate(
    candidate: GraspCandidate,
    plan_fn: Callable[[GraspCandidate], PickPlan],
    margin_of: Callable[[str, np.ndarray], Optional[float]],
    *,
    log: Callable[[str], None] = print,
) -> Tuple[Optional[GraspCandidate], Dict[str, Any]]:
    """The candidate as sampled if the arm can hold it, else its top-down version.

    ``margin_of(name, T)`` is the executor's verdict on one pose (droop
    compensation and table guard included): joint margin in rad, None if refused.
    Top-down variants are tried closest to the sampled closing line first and the
    first with ``GOOD_MARGIN_RAD`` on every pose of the pick wins; otherwise the
    best margin found. None means no variant passed: nothing was relaxed.
    """
    variants: List[Tuple[str, float, np.ndarray]] = [("sampled", 0.0, candidate.T_base)]
    offsets = [0.0]
    step = CLOSING_OFFSET_STEP_DEG
    while step <= MAX_CLOSING_OFFSET_DEG:
        offsets += [step, -step]
        step += CLOSING_OFFSET_STEP_DEG
    for deg in offsets:
        for flip in (False, True):
            T = top_down_same_closing(candidate.T_base, yaw_offset=np.radians(deg), flip=flip)
            variants.append((f"top-down{' flipped' if flip else ''} {deg:+.0f} deg", deg, T))

    tried: List[Dict[str, Any]] = []
    best: Optional[Tuple[float, GraspCandidate, str, float]] = None
    for label, deg, T in variants:
        cand = replace(candidate, T_base=T)
        try:
            poses = plan_fn(cand).named()
        except WorkspaceError as exc:
            tried.append({"variant": label, "refused": str(exc)})
            continue
        # the grasp is the tightest pose, so it is asked first and most variants stop there
        ordered = sorted(poses.items(), key=lambda kv: kv[0] != "grasp")
        margin: Optional[float] = float("inf")
        refused_at = ""
        for name, T_pose in ordered:
            if T_pose is None:
                continue
            m = margin_of(name, T_pose)
            if m is None:
                margin, refused_at = None, name
                break
            margin = min(margin, float(m))
        tried.append({"variant": label, "margin_rad": None if margin is None else round(margin, 3),
                      **({"refused_at": refused_at} if refused_at else {})})
        if margin is None:
            continue
        if best is None or margin > best[0]:
            best = (margin, cand, label, deg)
        if margin >= GOOD_MARGIN_RAD:
            break
    info: Dict[str, Any] = {"tried": tried}
    if best is None:
        info["reason"] = "no sampled or top-down variant is holdable: " + "; ".join(
            f"{t['variant']} refused at {t.get('refused_at', t.get('refused'))}" for t in tried)
        return None, info
    margin, cand, label, deg = best
    info.update(variant=label, margin_rad=round(margin, 3), closing_offset_deg=deg)
    if label != "sampled":
        log(f"  grasp: sampled pose not holdable, using {label} (joint margin {margin:.3f} rad)")
    return cand, info


# --- perception helpers -----------------------------------------------------


def mask_centroid_base(
    depth_m: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    *,
    min_points: int = 50,
    stride: int = 2,
) -> Optional[np.ndarray]:
    """3-D centroid of a segmentation mask in ``openarm_body_link0``.

    The loop needs to know where the target *is*, not just which pixels it
    covers, to tell whether it moved with the gripper. This is the smallest
    correct version of that: back-project the masked depth pixels with the
    **rectified** intrinsic matrix ``K`` (use ``P1``, not ``K1`` -- the Jetson
    sends rectified frames, see ``tests/test_rectified_intrinsics.py``),
    take a median in 3-D so a few stray pixels cannot drag the result, and
    transform by ``T_base_cam``.

    Returns ``None`` when fewer than ``min_points`` masked pixels have a
    positive depth -- an absent observation, never a zero vector.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    mask_bool = np.asarray(mask).astype(bool)
    if depth.shape != mask_bool.shape:
        raise ValueError(f"depth {depth.shape} and mask {mask_bool.shape} differ")
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("K has non-positive focal length")

    vs, us = np.nonzero(mask_bool)
    if vs.size == 0:
        return None
    vs, us = vs[:: max(1, int(stride))], us[:: max(1, int(stride))]
    z = depth[vs, us]
    ok = np.isfinite(z) & (z > 0.0)
    if int(ok.sum()) < min_points:
        return None
    vs, us, z = vs[ok], us[ok], z[ok]
    pts = np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=1)
    centroid_cam = np.median(pts, axis=0)
    T = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)
    return T[:3, :3] @ centroid_cam + T[:3, 3]


# --- verification -----------------------------------------------------------


@dataclass(frozen=True)
class FingerSample:
    t: float
    q: float


@dataclass(frozen=True)
class GraspVerdict:
    """Does the finger trace show something between the jaws?"""

    likely: bool
    settled: bool
    shortfall_m: float
    achieved_m: float
    reference_m: float
    gap_m: float
    plateau_m: float
    sample_count: int
    reason: str

    def __bool__(self) -> bool:
        return self.likely

    def to_dict(self) -> Dict[str, Any]:
        return {
            "likely": self.likely,
            "settled": self.settled,
            "shortfall_mm": round(self.shortfall_m * 1000.0, 2),
            "achieved_m": round(self.achieved_m, 5),
            "reference_m": round(self.reference_m, 5),
            "gap_mm": round(self.gap_m * 1000.0, 2),
            "plateau_mm": round(self.plateau_m * 1000.0, 3),
            "samples": self.sample_count,
            "reason": self.reason,
        }


def verify_grasp(
    samples: Sequence[FingerSample],
    *,
    commanded_q: float,
    free_space_q: Optional[float] = None,
    min_shortfall_m: float = SHORTFALL_MIN_M,
    plateau_band_m: float = PLATEAU_BAND_M,
    min_samples: int = VERIFY_MIN_SAMPLES,
) -> GraspVerdict:
    """The grasp test: fingers stopped short of the command, and held there.

    **Rule.** Take the samples collected over ``VERIFY_WINDOW_S`` after the
    close returns. ``achieved`` is their median. Against a *reference* -- the
    command, or better the measured free-space close when one is known --
    a grasp is ``likely`` when both hold:

    * ``shortfall = achieved - reference > 2 mm``: the fingers did not get where
      they were sent, so something is between them. (The reading is the jaw
      opening -- 0 is closed -- so a blocked close lands *above* the command.)
    * plateau span (max - min) ``< 0.5 mm``: they are not still creeping, so
      the reading at that line is a resting position, not a moment in transit.

    Two millimetres at the finger is 4 mm at the jaws
    (:func:`finger_gap_m`), which is about the resolution that matters against
    a 44 mm stroke. The 300 ms window is 15 samples at 50 Hz: long enough for
    a 1 mm-tolerance servo to settle, short enough that a failed attempt does
    not cost a second.

    **Failure modes** -- each of these can produce the wrong answer, which is
    why :func:`verify_lift` is mandatory and why this verdict is "likely", not
    "grasped":

    1. *Object narrower than the commanded gap.* The fingers reach the command
       and stop; shortfall ~0 reads as "no grasp" even if the object is between
       them. Fix: close to the measured width, not to a constant.
    2. *Soft or compliant object.* The fingers keep creeping through the
       window, the plateau test fails, and the verdict is ``not_settled`` --
       ambiguous, not proof of failure. A longer window helps but also delays
       every attempt.
    3. *Obstruction that is not the object* -- table edge, body, a cable. It
       stops the fingers exactly like a grasp does. Undetectable here.
    4. *Hard stop / motor stall with nothing in the jaws.* Same signature as
       (3); the encoder cannot tell "held an object" from "pushed against
       something".
    5. *Object pushed away by the close.* The shortfall is real (the fingers
       are blocked by whatever they shoved into), but nothing is held -- caught
       only after the lift.
    6. *Force is unclamped.* A large shortfall means a large residual and a
       large squeeze; this test cannot see force, only position, so a
       plausible verdict does not mean the object survived.
    7. *Calibration drift.* The 0.002 m finger zero and the 2x gap factor are
       measured values for this robot; they shift ``gap_m`` but not the
       shortfall comparison, which is relative to a reference.
    8. *Reference error.* If ``free_space_q`` was measured with a different
       command or a dirty jaw, the shortfall is biased by the difference. The
       command is the safer default; the free-space close is the better one
       only when the servo has a known steady-state offset.
    """
    q_list = [float(s.q) for s in samples]
    reference = float(commanded_q if free_space_q is None else free_space_q)
    if len(q_list) < min_samples:
        return GraspVerdict(
            likely=False, settled=False, shortfall_m=0.0, achieved_m=float("nan"),
            reference_m=reference, gap_m=float("nan"), plateau_m=float("nan"),
            sample_count=len(q_list),
            reason=f"insufficient_samples ({len(q_list)} < {min_samples})",
        )
    achieved = float(np.median(q_list))
    plateau = float(np.max(q_list) - np.min(q_list))
    # Finger position is the jaw *opening* (0 = closed), so a blocked close
    # leaves it ABOVE the reference: shortfall is positive.
    shortfall = achieved - reference
    settled = plateau < plateau_band_m
    gap = finger_gap_m(achieved)
    if not settled:
        reason = f"not_settled (span {plateau*1000:.2f} mm over the window)"
    elif shortfall <= min_shortfall_m:
        reason = (
            f"no_shortfall (achieved {achieved:.4f} vs reference {reference:.4f}, "
            f"gap {gap*1000:.1f} mm)"
        )
    else:
        reason = (
            f"shortfall {shortfall*1000:.1f} mm, gap {gap*1000:.1f} mm, "
            f"plateau {plateau*1000:.2f} mm"
        )
    return GraspVerdict(
        likely=bool(settled and shortfall > min_shortfall_m),
        settled=settled,
        shortfall_m=float(shortfall),
        achieved_m=achieved,
        reference_m=reference,
        gap_m=float(gap),
        plateau_m=plateau,
        sample_count=len(q_list),
        reason=reason,
    )


@dataclass(frozen=True)
class LiftVerdict:
    """Did the segmented object move with the TCP?"""

    passed: bool
    residual_m: float
    along_m: float
    object_delta: Optional[List[float]]
    tcp_delta: Optional[List[float]]
    reason: str

    def __bool__(self) -> bool:
        return self.passed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "residual_mm": None if not np.isfinite(self.residual_m) else round(self.residual_m * 1000.0, 2),
            "along_mm": None if not np.isfinite(self.along_m) else round(self.along_m * 1000.0, 2),
            "object_delta": None if self.object_delta is None else [round(v, 4) for v in self.object_delta],
            "tcp_delta": None if self.tcp_delta is None else [round(v, 4) for v in self.tcp_delta],
            "reason": self.reason,
        }


def verify_lift(
    pre_centroid_base: Optional[Sequence[float]],
    post_centroid_base: Optional[Sequence[float]],
    tcp_delta_base: Sequence[float],
    *,
    accept_along: float = LIFT_ACCEPT_ALONG,
    slack_m: float = LIFT_ACCEPT_SLACK_M,
    slack_rel: float = LIFT_ACCEPT_SLACK_REL,
) -> LiftVerdict:
    """The commit test: the target moved roughly as far as the TCP did.

    **Rule.** ``d_obj`` is the change in the target's segmented 3-D centroid
    (base frame, from the same camera before and after the short lift);
    ``d_tcp`` is the commanded TCP change. Pass when both hold:

    * ``d_obj . u >= 0.5 * |d_tcp|`` -- the object moved *along* the lift. A
      static object scores 0; an object dragged sideways scores ~0; an object
      that stayed on the table but slid still scores low.
    * ``|d_obj - d_tcp| <= max(8 mm, 0.35 * |d_tcp|)`` -- and roughly as far.
      For a 25 mm lift that is 8 mm of slack, which absorbs depth noise and a
      few pixels of mask jitter at table range without accepting an object
      left behind.

    **Failure modes.** Segmentation can latch onto a different object of the
    same class that happens to be moving (nothing else moves here, but a
    hand or sleeve can); the mask centroid shifts when the fingers occlude a
    different part of the object, which biases ``d_obj`` low; a compliant
    object that deforms around the fingers moves less than the TCP; and a
    rotated object moves its centroid even if it is held. The last one is a
    false pass, the middle ones are false failures -- which is why a failure
    here leads to another attempt rather than to a conclusion about the robot.
    """
    if pre_centroid_base is None or post_centroid_base is None:
        return LiftVerdict(False, float("nan"), float("nan"), None, None,
                           "no_object_observation")
    d_tcp = np.asarray(tcp_delta_base, dtype=np.float64).reshape(3)
    d_obj = np.asarray(post_centroid_base, dtype=np.float64).reshape(3) - np.asarray(
        pre_centroid_base, dtype=np.float64
    ).reshape(3)
    dist = float(np.linalg.norm(d_tcp))
    if dist < 1e-6:
        return LiftVerdict(False, float("nan"), float("nan"),
                           d_obj.tolist(), d_tcp.tolist(), "zero_lift_commanded")
    along = float(d_obj @ (d_tcp / dist))
    residual = float(np.linalg.norm(d_obj - d_tcp))
    tolerance = max(slack_m, slack_rel * dist)
    passed = along >= accept_along * dist and residual <= tolerance
    reason = (
        f"object moved {along*1000:.1f} mm along the lift, "
        f"TCP {dist*1000:.1f} mm, residual {residual*1000:.1f} mm "
        f"(tolerance {tolerance*1000:.1f} mm)"
    )
    return LiftVerdict(passed, residual, along, d_obj.tolist(), d_tcp.tolist(), reason)


# --- preconditions ----------------------------------------------------------


def check_hand_eye(hand_eye: Dict[str, Any]) -> None:
    """Refuse to run when the camera-to-body transform is not trusted.

    A pick planned with an untrusted transform aims at a point that is off by
    however wrong the transform is -- at 0.79 m lever, 1 degree of mount error
    is ~14 mm at the target. The loop cannot verify its way out of that: every
    candidate would be wrong in the same direction, so three attempts would
    fail identically and cost time. Refuse instead.
    """
    if not isinstance(hand_eye, dict):
        raise RuntimeError("hand_eye must be the dict returned by load_hand_eye()")
    if bool(hand_eye.get("placeholder", True)):
        raise RuntimeError(
            "hand_eye.yaml is still marked placeholder: true "
            f"({hand_eye.get('path', '<unknown>')}). The camera head was re-fitted; "
            "measure it, run pipeline.sync_camera_mount, set placeholder: false, "
            "and re-run. Refusing to plan a pick against an untrusted transform."
        )


def check_scales(velocity_scale: float, acceleration_scale: float) -> None:
    for name, value, ceiling in (
        ("velocity", velocity_scale, MAX_VELOCITY_SCALE),
        ("acceleration", acceleration_scale, MAX_ACCEL_SCALE),
    ):
        if not (0.0 < float(value) <= ceiling):
            raise RuntimeError(
                f"{name} scaling {value} outside (0, {ceiling}]; "
                "first hardware runs use 0.05"
            )


# --- perception / execution interfaces --------------------------------------


@dataclass
class Perception:
    """Everything one perception call produces."""

    candidates: List[GraspCandidate]
    object_centroid_base: Optional[np.ndarray] = None
    run_dir: Optional[Path] = None
    rejections: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # seg id -> {"label", "xyz", "yaw_rad", "extent_m", "label_yaw_rad"}; filled
    # by pipeline.perceive, consumed by skills.RealBackend.scan (optional).
    segments: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class Perceiver:
    """Callable that returns a :class:`Perception`."""

    def __call__(self, prompt: str, *, attempt: int, purpose: str) -> Perception:  # pragma: no cover
        raise NotImplementedError


class Executor:
    """Motions and gripper commands. Implemented for real by MoveItExecutor."""

    def open_gripper(self) -> Any:  # pragma: no cover - interface
        raise NotImplementedError

    def close_gripper(self, position_m: float) -> Any:  # pragma: no cover
        raise NotImplementedError

    def move(self, name: str, T_base: np.ndarray) -> None:  # pragma: no cover
        raise NotImplementedError

    def retreat(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def finger_position(self) -> float:  # pragma: no cover
        raise NotImplementedError

    def abort(self) -> None:  # pragma: no cover
        """Stop whatever is running. Must be safe to call when idle."""
        raise NotImplementedError

    def now(self) -> float:  # pragma: no cover
        return time.monotonic()


# --- records ----------------------------------------------------------------


@dataclass
class AttemptRecord:
    attempt: int
    candidate: Optional[GraspCandidate] = None
    plan: Optional[PickPlan] = None
    commanded_q: Optional[float] = None
    achieved_q: Optional[float] = None
    grasp_verdict: Optional[Dict[str, Any]] = None
    lift_verdict: Optional[Dict[str, Any]] = None
    outcome: str = "unknown"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt": self.attempt,
            "candidate": None if self.candidate is None else self.candidate.to_dict(),
            "commanded_q": None if self.commanded_q is None else round(self.commanded_q, 5),
            "achieved_q": None if self.achieved_q is None else round(self.achieved_q, 5),
            "grasp": self.grasp_verdict,
            "lift": self.lift_verdict,
            "outcome": self.outcome,
            "reason": self.reason,
        }


@dataclass
class AutonomyResult:
    status: str                       # "succeeded" | "aborted"
    reason: str
    attempts: List[AttemptRecord] = field(default_factory=list)
    run_dir: Optional[Path] = None

    def __bool__(self) -> bool:
        return self.status == "succeeded"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "run_dir": None if self.run_dir is None else str(self.run_dir),
            "attempts": [a.to_dict() for a in self.attempts],
        }


# --- the loop ---------------------------------------------------------------


def _curobo_select(executor: Any) -> Optional[Callable[..., Any]]:
    """The executor's ``select_candidate`` if its class defines one (pipeline.curobo_pick), else None.

    Looked up on the class: a wrapper or test double that answers every attribute through
    ``__getattr__`` must not switch the loop to the cuRobo path by accident."""
    return getattr(executor, "select_candidate") if callable(getattr(type(executor), "select_candidate", None)) else None


class AutonomyLoop:
    """Perceive -> plan -> execute -> verify -> retry | succeed | abort."""

    def __init__(
        self,
        *,
        perceive: Callable[..., Perception],
        execute: Executor,
        hand_eye: Dict[str, Any],
        T_base_place: Optional[np.ndarray] = None,
        box: WorkspaceBox = DEFAULT_WORKSPACE,
        commanded_close_m: float = 0.004,
        free_space_q: Optional[float] = None,
        max_retries: int = MAX_RETRIES,
        standoff_m: float = DEFAULT_STANDOFF_M,
        lift_m: float = LIFT_SHORT_M,
        place: bool = True,
        velocity_scale: float = DEFAULT_VELOCITY_SCALE,
        acceleration_scale: float = DEFAULT_ACCEL_SCALE,
        verify_window_s: float = VERIFY_WINDOW_S,
        log: Callable[[str], None] = print,
        sleep: Callable[[float], None] = time.sleep,
        pre_motion_check: Optional[Callable[[GraspCandidate, PickPlan], Tuple[bool, str]]] = None,
        hold_on_uncertain: bool = False,
    ) -> None:
        # (candidate, plan) -> (ok, reason): the rest of the task (lift, carry, drop) planned and guarded for THIS
        # grasp, BEFORE the first motion of the attempt. A refusal moves nothing: the grasp is re-planned (first
        # the same pose afresh, then the next candidate) and checked again.
        self.pre_motion_check = pre_motion_check
        # Studio pickup: if the jaws may hold something but its identity or the lift is uncertain,
        # do not open, retreat or retry. The arm holds where it is for supervised recovery.
        self.hold_on_uncertain = bool(hold_on_uncertain)
        self.selected_perception: Optional[Perception] = None
        self.perceive = perceive
        self.execute = execute
        self.hand_eye = hand_eye
        self.T_base_place = T_base_place
        self.box = box
        self.commanded_close_m = float(commanded_close_m)
        self.free_space_q = free_space_q
        self.max_retries = int(max_retries)
        self.standoff_m = float(standoff_m)
        self.lift_m = float(lift_m)
        self.place = bool(place)
        self.velocity_scale = float(velocity_scale)
        self.acceleration_scale = float(acceleration_scale)
        self.verify_window_s = float(verify_window_s)
        self.log = log
        self.sleep = sleep
        self.attempts: List[AttemptRecord] = []

    # -- public ------------------------------------------------------------

    def run(self, prompt: str) -> AutonomyResult:
        """Run the loop. Never raises for an ordinary pick failure."""
        from .pickup_guard import check_executor
        check_executor(self.execute)
        check_hand_eye(self.hand_eye)
        check_scales(self.velocity_scale, self.acceleration_scale)

        tried: List[np.ndarray] = []
        attempts: List[AttemptRecord] = []
        self._prompt = prompt
        self.attempts = attempts
        self.log(
            f"autonomy: prompt={prompt!r} max_retries={self.max_retries} "
            f"vel={self.velocity_scale} acc={self.acceleration_scale} "
            f"close={self.commanded_close_m:.4f} m"
        )
        last_perception: Optional[Perception] = None
        try:
            for attempt in range(1, self.max_retries + 2):
                perception = self.perceive(prompt, attempt=attempt, purpose="pick")
                last_perception = perception
                if not perception.candidates:
                    return self._finish(attempts, "aborted", "no_detections", perception)
                candidate = self._next_candidate(perception.candidates, tried)
                if candidate is None:
                    return self._finish(attempts, "aborted", "no_candidates_left", perception)
                tried.append(candidate.T_base)
                rec = AttemptRecord(attempt=attempt, candidate=candidate)
                attempts.append(rec)

                select = _curobo_select(self.execute)
                margin_of = getattr(self.execute, "pose_margin", None)
                if callable(select):
                    # cuRobo path (pipeline.curobo_pick): reach + MotionGen + guards decide the candidate
                    resolved, _plan, how = select(perception, tried[:-1], plan_fn=self._plan_fn, box=self.box,
                                                  prompt=prompt)
                    if resolved is None:
                        rec.outcome, rec.reason = "rejected_unreachable", how.get("reason", "")
                        self.log(f"  rejected: {rec.reason}")
                        return self._finish(attempts, "aborted", "no_plannable_candidate", perception)
                    candidate = rec.candidate = resolved
                    tried[-1] = candidate.T_base
                elif callable(margin_of):
                    resolved, how = reachable_candidate(
                        candidate,
                        lambda c: plan_candidate(c, box=self.box, T_base_place=self.T_base_place,
                                                 standoff_m=self.standoff_m, lift_m=self.lift_m),
                        margin_of, log=self.log)
                    if resolved is None:
                        rec.outcome, rec.reason = "rejected_unreachable", how["reason"]
                        self.log(f"  rejected: {how['reason']}")
                        continue
                    candidate = rec.candidate = resolved

                self.log(
                    f"[attempt {attempt}/{self.max_retries + 1}] candidate "
                    f"{candidate.key()} score={candidate.score:.3f} "
                    f"xyz={np.round(candidate.xyz, 3).tolist()}"
                )

                try:
                    plan = plan_candidate(
                        candidate,
                        box=self.box,
                        T_base_place=self.T_base_place,
                        standoff_m=self.standoff_m,
                        lift_m=self.lift_m,
                    )
                except WorkspaceError as exc:
                    rec.outcome, rec.reason = "rejected_workspace", str(exc)
                    self.log(f"  rejected: {exc}")
                    continue
                rec.plan = plan
                if self.pre_motion_check is not None:
                    ok_set, why_set = self.pre_motion_check(candidate, plan)
                    if not ok_set:
                        rec.outcome, rec.reason = "full_set_refused", why_set
                        self.log(f"  full set refused before any motion: {why_set}")
                        refusals = sum(1 for r in attempts if r.outcome == "full_set_refused")
                        if refusals == 1:
                            tried.pop()                 # first refusal: the same pose may re-plan afresh
                        continue

                try:
                    ok, reason = self._attempt(
                        prompt, candidate, plan, perception, rec, attempt
                    )
                except HoldUncertain as exc:
                    rec.outcome, rec.reason = "hold_uncertain", str(exc)
                    self.log(f"  holding without automatic opening, retreat or retry: {exc}")
                    return self._finish(attempts, "aborted", "hold_uncertain", perception)
                except DescentRefused as exc:
                    rec.outcome, rec.reason = "descent_refused", str(exc)
                    self.log(f"  refused to descend: {exc}")
                    return self._finish(attempts, "aborted", "descent_refused", perception)
                except ExecutionError as exc:
                    rec.outcome, rec.reason = "execute_failed", str(exc)
                    self._safe_abort()
                    self.log(f"  execute failed: {exc}")
                    continue
                if ok:
                    return self._finish(attempts, "succeeded", reason, perception)
                self.log(f"  rejected: {reason}")
            return self._finish(
                attempts, "aborted", "verification_failed_after_retries", last_perception
            )
        except Exception:
            # Nothing may keep running after an unexpected failure.
            self._safe_abort()
            raise
        finally:
            self._safe_abort()

    def _plan_fn(self, c: GraspCandidate) -> PickPlan:
        return plan_candidate(c, box=self.box, T_base_place=self.T_base_place,
                              standoff_m=self.standoff_m, lift_m=self.lift_m)

    def plan_only(self, prompt: str) -> Tuple[Optional[GraspCandidate], Optional[PickPlan], Dict[str, Any]]:
        """Dry run: perceive and choose + plan the grasp the way :meth:`run` would, send nothing.

        With a cuRobo executor (``select_candidate``) the plan includes the guarded MotionGen
        trajectory; otherwise the old per-pose reach check (``pose_margin``) decides.
        """
        check_hand_eye(self.hand_eye)
        perception = self.perceive(prompt, attempt=1, purpose="pick")
        select = _curobo_select(self.execute)
        if callable(select):  # also with no perception candidate: the reach-aware sampler may find one
            if self.pre_motion_check is None:
                return select(perception, [], plan_fn=self._plan_fn, box=self.box, prompt=prompt)
            excl: List[np.ndarray] = []
            refused: List[str] = []
            for k in range(self.max_retries + 1):       # the same budget as run()
                cand, plan, how = select(perception, list(excl), plan_fn=self._plan_fn, box=self.box, prompt=prompt)
                if cand is None:
                    break
                ok_set, why_set = self.pre_motion_check(cand, plan)
                if ok_set:
                    how = dict(how or {})
                    how["full_set"] = {"ok": True, "refused_before": refused}
                    return cand, plan, how
                refused.append(why_set)
                self.log(f"  full set refused before any motion: {why_set}")
                if k >= 1:                              # first refusal: the same pose may re-plan afresh
                    excl.append(cand.T_base)
            how = dict(how or {})
            how["full_set"] = {"ok": False, "refused_before": refused}
            how["reason"] = ("no grasp whose lift, carry and drop all plan: " + "; ".join(refused[-2:])) if refused \
                else how.get("reason")
            return None, None, how
        if not perception.candidates:
            return None, None, {"reason": f"no grasp candidate for {prompt!r}", "notes": perception.notes,
                                "rejections": perception.rejections[:5]}
        margin_of = getattr(self.execute, "pose_margin", None)
        reasons: List[str] = []
        for candidate in perception.candidates:
            how: Dict[str, Any] = {"planner": "legacy (droop IK per pose; MoveIt plans at execution)"}
            if callable(margin_of):
                resolved, h2 = reachable_candidate(candidate, self._plan_fn, margin_of, log=self.log)
                how.update(h2)
                if resolved is None:
                    reasons.append(h2["reason"])
                    continue
                candidate = resolved
            try:
                return candidate, self._plan_fn(candidate), how
            except WorkspaceError as exc:
                reasons.append(str(exc))
        return None, None, {"reason": f"no candidate: {reasons[:3]}"}

    def approach(self, prompt: str) -> Tuple[GraspCandidate, PickPlan, Dict[str, Any]]:
        """First-run stage: perceive, choose the grasp, go to its pregrasp, and stop.

        One move and nothing after it: no gripper command, no descent, no retreat,
        and no abort on the way out, so the arm holds where it arrived. Raises
        :class:`ExecutionError` if nothing can be approached.
        """
        from .pickup_guard import check_executor
        check_executor(self.execute)
        check_hand_eye(self.hand_eye)
        check_scales(self.velocity_scale, self.acceleration_scale)
        perception = self.perceive(prompt, attempt=1, purpose="pick")
        if not perception.candidates:
            raise ExecutionError(f"no grasp candidate for {prompt!r}")
        plan_fn = lambda c: plan_candidate(c, box=self.box, T_base_place=self.T_base_place,  # noqa: E731
                                           standoff_m=self.standoff_m, lift_m=self.lift_m)
        select = _curobo_select(self.execute)
        if callable(select):
            cand, plan, how = select(perception, [], plan_fn=plan_fn, box=self.box, prompt=prompt)
            if cand is None:
                raise ExecutionError(f"no candidate can be approached: {how.get('reason')}")
            self.execute.move("pregrasp", plan.pregrasp)
            return cand, plan, how
        reasons: List[str] = []
        for candidate in perception.candidates:
            how: Dict[str, Any] = {}
            margin_of = getattr(self.execute, "pose_margin", None)
            if callable(margin_of):
                resolved, how = reachable_candidate(candidate, plan_fn, margin_of, log=self.log)
                if resolved is None:
                    reasons.append(how["reason"])
                    continue
                candidate = resolved
            try:
                plan = plan_fn(candidate)
            except WorkspaceError as exc:
                reasons.append(str(exc))
                continue
            self.execute.move("pregrasp", plan.pregrasp)
            return candidate, plan, how
        raise ExecutionError(f"no candidate can be approached: {reasons}")

    # -- one attempt -------------------------------------------------------

    def _attempt(
        self,
        prompt: str,
        candidate: GraspCandidate,
        plan: PickPlan,
        perception: Perception,
        rec: AttemptRecord,
        attempt: int,
    ) -> Tuple[bool, str]:
        open_res = self.execute.open_gripper()
        self._require(open_res, "open_gripper")

        self.execute.move("pregrasp", plan.pregrasp)
        descent_check = getattr(self.execute, "descent_check", None)
        if callable(descent_check):
            descent_check(plan.grasp)
        self.execute.move("grasp", plan.grasp)

        if candidate.width_m is not None:
            close_q = close_position_for_width(candidate.width_m)
        else:
            close_q = self.commanded_close_m
            self.log(
                "  width unknown (CGN export carries none): closing to the fixed "
                f"{close_q:.4f} m, which does not bound the squeeze force"
            )
        rec.commanded_q = close_q

        close_res = self.execute.close_gripper(close_q)
        if not self._require(close_res, "close_gripper", quiet=True):
            rec.outcome, rec.reason = "close_failed", getattr(close_res, "detail", "close failed")
            self._release()
            self._retreat()
            return False, rec.reason

        samples = self._sample_fingers(self.verify_window_s)
        verdict = verify_grasp(
            samples,
            commanded_q=close_q,
            free_space_q=self.free_space_q,
        )
        rec.achieved_q = verdict.achieved_m if np.isfinite(verdict.achieved_m) else None
        rec.grasp_verdict = verdict.to_dict()
        if not verdict.likely:
            rec.outcome = "grasp_not_verified"
            rec.reason = verdict.reason
            # In the Studio path a close that did not settle cleanly could still be resting on an object.
            if self.hold_on_uncertain and not (verdict.settled and verdict.shortfall_m <= SHORTFALL_MIN_M):
                raise HoldUncertain(f"{verdict.reason}. The hand may be resting on something; "
                                    "no automatic opening, retreat or retry")
            self._release()
            self._retreat()
            return False, rec.reason

        # Something is between the jaws. Prove it is the object we picked.
        pre = perception.object_centroid_base
        self.execute.move("lift_short", plan.lift_short)
        after = self.perceive(prompt, attempt=attempt, purpose="verify")
        tcp_delta = plan.lift_short[:3, 3] - plan.grasp[:3, 3]
        from .pick_target import lift_centroid
        picker = getattr(self.perceive, "lift_centroid", None)
        if callable(picker):
            post = picker(after, pre, tcp_delta)
        elif getattr(after, "segments", None):
            nm = prompt.rstrip(". ").strip() if prompt.count(".") == 1 else None
            post = lift_centroid(after, pre, tcp_delta, nm, strict=False)
        else:
            post = after.object_centroid_base
        lift_verdict = verify_lift(pre, post, tcp_delta)
        rec.lift_verdict = lift_verdict.to_dict()
        if not lift_verdict.passed:
            rec.outcome = "lift_not_verified"
            rec.reason = lift_verdict.reason
            if self.hold_on_uncertain:
                # The jaws may hold the object. Leave the arm holding where it is and stop.
                raise HoldUncertain(f"{lift_verdict.reason}. Identity or lift not confirmed; "
                                    "no automatic opening, retreat or retry")
            self._release()
            self._retreat()
            return False, rec.reason

        self.selected_perception = perception
        rec.outcome = "succeeded"
        rec.reason = f"{verdict.reason}; {lift_verdict.reason}"
        self._commit(plan)
        return True, rec.reason

    def _commit(self, plan: PickPlan) -> None:
        if self.place and plan.place is not None:
            self.execute.move("lift", plan.lift)
            self.execute.move("place", plan.place)
            self._require(self.execute.open_gripper(), "open_gripper (release)")
        else:
            self.execute.move("lift", plan.lift)

    def _release(self) -> None:
        """Open the jaws after a failed attempt, without changing the outcome."""
        try:
            self.execute.open_gripper()
        except Exception as exc:  # noqa: BLE001 - release must not mask the failure
            self.log(f"  warning: release failed: {exc}")

    def _retreat(self) -> None:
        try:
            self.execute.retreat()
        except Exception as exc:  # noqa: BLE001
            self.log(f"  warning: retreat failed: {exc}")

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _next_candidate(
        candidates: Sequence[GraspCandidate], tried: Sequence[np.ndarray]
    ) -> Optional[GraspCandidate]:
        for cand in candidates:
            if all(
                np.linalg.norm(cand.T_base[:3, 3] - t[:3, 3]) > MIN_RETRY_SEPARATION_M
                for t in tried
            ):
                return cand
        return None

    def _sample_fingers(self, window_s: float) -> List[FingerSample]:
        t0 = self.execute.now()
        samples: List[FingerSample] = []
        while True:
            t = self.execute.now() - t0
            samples.append(FingerSample(t=t, q=float(self.execute.finger_position())))
            if t >= window_s:
                break
            self.sleep(VERIFY_SAMPLE_PERIOD_S)
        return samples

    @staticmethod
    def _require(result: Any, what: str, *, quiet: bool = False) -> bool:
        ok = bool(result)
        if not ok and not quiet:
            detail = getattr(result, "detail", None) or repr(result)
            raise ExecutionError(f"{what} failed: {detail}")
        return ok

    def _safe_abort(self) -> None:
        try:
            self.execute.abort()
        except Exception as exc:  # noqa: BLE001 - abort must never raise
            self.log(f"  warning: abort failed: {exc}")

    def _finish(
        self,
        attempts: List[AttemptRecord],
        status: str,
        reason: str,
        perception: Optional[Perception],
    ) -> AutonomyResult:
        run_dir = perception.run_dir if perception is not None else None
        result = AutonomyResult(status=status, reason=reason, attempts=attempts, run_dir=run_dir)
        self._write_log(result, perception)
        self.log(f"autonomy: {status} ({reason}) after {len(attempts)} attempt(s)")
        return result

    def _write_log(self, result: AutonomyResult, perception: Optional[Perception]) -> None:
        if result.run_dir is None:
            return
        payload = {
            "status": result.status,
            "reason": result.reason,
            "prompt": getattr(self, "_prompt", None),
            "params": {
                "max_retries": self.max_retries,
                "commanded_close_m": self.commanded_close_m,
                "free_space_q": self.free_space_q,
                "standoff_m": self.standoff_m,
                "lift_m": self.lift_m,
                "velocity_scale": self.velocity_scale,
                "acceleration_scale": self.acceleration_scale,
                "verify_window_s": self.verify_window_s,
                "workspace": self.box.to_dict(),
            },
            "attempts": [a.to_dict() for a in result.attempts],
            "perception_rejections": [] if perception is None else perception.rejections,
            "notes": [] if perception is None else perception.notes,
        }
        path = Path(result.run_dir) / "autonomy_log.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.log(f"autonomy: wrote {path}")
        except OSError as exc:
            self.log(f"autonomy: warning: could not write {path}: {exc}")


# --- hardware wiring (not covered by the unit tests) ------------------------


class MoveItExecutor(Executor):
    """Drive :class:`pipeline.moveit_client.MoveItPickClient` step by step.

    Every ``move`` re-plans from the *current* joint state and executes the
    resulting trajectory immediately. That is deliberate: the old path planned
    all four trajectories from one state and then ran them back to back, so
    each trajectory began somewhere the robot no longer was. Re-planning costs
    a second per step and removes the question.

    Untested on hardware as of this commit -- the loop it serves is unit-tested
    with fakes, and the planner/gripper primitives are covered by their own
    checks, but the composition has not moved an arm.
    """

    def __init__(
        self,
        *,
        arm: str,
        velocity_scale: float = DEFAULT_VELOCITY_SCALE,
        acceleration_scale: float = DEFAULT_ACCEL_SCALE,
        planning_time: float = 5.0,
        retreat_m: float = 0.05,
        log: Callable[[str], None] = print,
        validator: Optional[Callable[[str, Any], Any]] = None,
    ) -> None:
        import rclpy
        from sensor_msgs.msg import JointState

        from pipeline.moveit_client import ARM_GROUPS, MoveItPickClient, T_to_pose

        self._rclpy = rclpy
        self._T_to_pose = T_to_pose
        self.arm = arm
        self.log = log
        self.retreat_m = float(retreat_m)
        # Called as validator(name, joint_trajectory) after planning and before
        # execution; raising refuses the move. pipeline.table_guard.TrajectoryGuard
        # is the intended one: MoveIt checks the commanded path, the guard checks
        # the path the arm will actually follow (droop) against the static table.
        self.validator = validator
        self._finger_joint = ARM_GROUPS[arm]["gripper_joint"]
        self._finger_q: Optional[float] = None
        self._pending = None
        if not rclpy.ok():
            rclpy.init()
        self.client = MoveItPickClient(
            node_name="openarm_autonomy",
            planning_frame="openarm_body_link0",
            planning_time=planning_time,
            velocity_scale=velocity_scale,
            acceleration_scale=acceleration_scale,
        )
        self.client.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)
        from control_msgs.action import FollowJointTrajectory
        from control_msgs.msg import JointTrajectoryControllerState
        from rclpy.action import ActionClient

        # Straight to the arm's controller. MoveIt's execute_trajectory only takes a path that starts
        # at the measured (sagged) joints, and that start is what made the hand dip (hold_start.py).
        controller = f"/{arm}_joint_trajectory_controller"
        self._held_msg: Any = None
        self.client.create_subscription(JointTrajectoryControllerState, f"{controller}/controller_state",
                                        self._on_controller_state, 10)
        self._exec = ActionClient(self.client, FollowJointTrajectory, f"{controller}/follow_joint_trajectory")
        if not self.client.wait_for_servers(timeout_sec=30.0):
            raise ExecutionError("MoveGroup action server not available")
        if not self._exec.wait_for_server(timeout_sec=10.0):
            raise ExecutionError(f"{controller} is not available")
        self._T_last_grasp: Optional[np.ndarray] = None

    def _on_joint_state(self, msg: Any) -> None:
        self._last_joints = {n: float(p) for n, p in zip(msg.name, msg.position)}
        for name, pos in zip(msg.name, msg.position):
            if name == self._finger_joint:
                self._finger_q = float(pos)

    def _read_joints(self) -> Optional[list]:
        js = getattr(self, "_last_joints", None) or {}
        names = __import__("pipeline.moveit_client", fromlist=["ARM_GROUPS"]).ARM_GROUPS[self.arm]["joints"]
        if not all(n in js for n in names):
            return None
        return [js[n] for n in names]

    def current_joints(self, timeout_s: float = 3.0) -> Optional[list]:
        """Newest arm joint values, or None if none arrive in ``timeout_s``.

        The subscription only delivers while this node spins, and between moves
        nothing spins it: without this the first call after start-up sees nothing
        and later calls see the state from the end of the last move.
        """
        self._last_joints = None
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            self._rclpy.spin_once(self.client, timeout_sec=0.05)
            q = self._read_joints()
            if q is not None:
                return q
        return None

    def _on_controller_state(self, msg: Any) -> None:
        self._held_msg = msg

    def held_joints(self, timeout_s: float = 3.0) -> Optional[list]:
        """The joint command the controller is holding right now, or None if it does not say."""
        names = self._arm_joints()
        self._held_msg = None
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            self._rclpy.spin_once(self.client, timeout_sec=0.05)
            msg = self._held_msg
            if msg is None:
                continue
            ref = dict(zip(msg.joint_names, msg.reference.positions))
            if all(n in ref for n in names):
                return [float(ref[n]) for n in names]
        return None

    def _arm_joints(self) -> List[str]:
        from pipeline.moveit_client import ARM_GROUPS

        return list(ARM_GROUPS[self.arm]["joints"])

    def measured_joints(self, settle_s: float = 1.0, window_s: float = 1.0) -> Optional[list]:
        """Joint values after the arm has settled: median over ``window_s``."""
        end = time.monotonic() + float(settle_s)
        while time.monotonic() < end:
            self._rclpy.spin_once(self.client, timeout_sec=0.05)
        samples = []
        end = time.monotonic() + float(window_s)
        while time.monotonic() < end:
            self._rclpy.spin_once(self.client, timeout_sec=0.05)
            q = self._read_joints()
            if q is not None:
                samples.append(q)
        return [float(v) for v in np.median(np.asarray(samples), axis=0)] if samples else None

    def move_joints(self, name: str, positions: Sequence[float]) -> None:
        """Joint-space move. Used by the unfold, where a pose goal would let the
        planner pick any IK branch and a joint goal pins the configuration."""
        ok, traj, msg = self.client.plan_joints(self.arm, list(positions),
                                                start_state=None)
        self._execute(name, ok, traj, msg, timeout_s=120.0)
        self.log(f"  moved {name} (joint goal)")

    def _execute(self, name: str, ok: bool, traj: Any, msg: str, *, timeout_s: float,
                 before_send: Optional[Callable[[], None]] = None,
                 monitor: Optional[Callable[[], None]] = None) -> None:
        """Join the plan to the held command, check the path that will really be sent, then send it."""
        import rclpy
        from action_msgs.msg import GoalStatus
        from control_msgs.action import FollowJointTrajectory

        from pipeline.hold_start import StartError, check_start, join_from_held

        if not ok or traj is None:
            raise NotSent(f"plan failed for {name}: {msg}")
        joints = self._arm_joints()
        held, now = self.held_joints(), self.current_joints()
        if held is None or now is None:
            raise NotSent(f"{name}: cannot read what the arm is holding, so its start is unknown. Nothing was sent")
        try:
            check_start(traj, joints, held, now)
            traj = join_from_held(traj, joints, held)
        except StartError as exc:
            raise NotSent(f"{name} refused before execution: {exc}") from exc
        if self.validator is not None:
            try:
                self.validator(name, traj)
            except Exception as exc:  # noqa: BLE001 - any refusal stops the move
                raise NotSent(f"{name} refused before execution: {exc}") from exc
        self._check_joined(name, traj, joints)
        if before_send is not None:
            before_send()

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        goal.trajectory.header.stamp.sec, goal.trajectory.header.stamp.nanosec = 0, 0      # start now
        self._pending = None
        send = self._exec.send_goal_async(goal)
        rclpy.spin_until_future_complete(self.client, send, timeout_sec=15.0)
        handle = send.result() if send.done() else None
        if handle is None or not handle.accepted:
            raise ExecutionError(f"{name} trajectory rejected")
        self._pending = handle
        result_future = handle.get_result_async()
        deadline = time.monotonic() + max(float(timeout_s), self._duration_s(traj) * 1.5 + 10.0)
        self.last_leg_joints = []
        while not result_future.done():
            rclpy.spin_once(self.client, timeout_sec=0.05)
            if monitor is not None:
                try:
                    monitor()
                except Exception:
                    handle.cancel_goal_async()
                    raise
            q_now = self._read_joints()
            if q_now is not None:
                self.last_leg_joints.append(q_now)
            if time.monotonic() > deadline:
                handle.cancel_goal_async()
                self._pending = None
                raise ExecutionError(f"{name} timed out (goal cancelled)")
        self._pending = None
        answer = result_future.result()
        # A cancelled goal comes back with the default error code, which is "successful": without the
        # status, a move that Stop interrupted would count as done and the next one would be sent.
        if int(answer.status) != GoalStatus.STATUS_SUCCEEDED or \
                int(answer.result.error_code) != FollowJointTrajectory.Result.SUCCESSFUL:
            how = "was stopped before its end" if int(answer.status) == GoalStatus.STATUS_CANCELED else "execute failed"
            raise ExecutionError(f"{name} {how}: error_code={answer.result.error_code} {answer.result.error_string}")

    @staticmethod
    def _duration_s(traj: Any) -> float:
        end = traj.points[-1].time_from_start
        return float(end.sec) + float(end.nanosec) * 1e-9

    def _check_joined(self, name: str, traj: Any, joints: Sequence[str], samples: int = 12) -> None:
        """MoveIt planned a slightly different path: its collision model checks the joined one too."""
        idx = [list(traj.joint_names).index(j) for j in joints]
        n = len(traj.points)
        for i in sorted({int(round(v)) for v in np.linspace(0, n - 1, min(n, samples))}):
            if not self.client.state_valid(self.arm, [float(traj.points[i].positions[k]) for k in idx]):
                raise NotSent(f"{name} refused before execution: MoveIt finds a collision at point {i + 1} of {n}")

    # -- moves -------------------------------------------------------------

    def move_to_config(self, name: str, T_base: np.ndarray, q: Sequence[float]) -> None:
        """Move to an exact joint solution of ``T_base``. The pose is kept for retreat()."""
        ok, traj, msg = self.client.plan_joints(self.arm, [float(v) for v in q])
        self._run_planned(name, T_base, ok, traj, msg)

    def move(self, name: str, T_base: np.ndarray) -> None:
        ok, traj, msg = self.client.plan_pose(self.arm, self._T_to_pose(T_base))
        self._run_planned(name, T_base, ok, traj, msg)

    def _run_planned(self, name: str, T_base: np.ndarray, ok: bool, traj: Any, msg: str) -> None:
        def remember() -> None:
            if name == "grasp":
                self._T_last_grasp = np.asarray(T_base, dtype=np.float64).reshape(4, 4)

        self._execute(name, ok, traj, msg, timeout_s=60.0, before_send=remember)
        self.log(f"  moved {name}")

    def retreat(self) -> None:
        if self._T_last_grasp is None:
            return
        T = self._T_last_grasp.copy()
        T[:3, 3] = T[:3, 3] - T[:3, 2] * self.retreat_m
        self.move("retreat", T)

    # -- gripper -----------------------------------------------------------

    def open_gripper(self) -> Any:
        return self.client.set_gripper(self.arm, FINGER_MAX_M, None)

    def close_gripper(self, position_m: float) -> Any:
        return self.client.set_gripper(self.arm, position_m, None)

    def squeeze(self, force_n: float, speed: float) -> Any:
        """Close at ``speed`` m/s per finger until something resists, then hold it with ``force_n`` per finger."""
        if self.current_joints() is None:                  # an old finger reading would start with a jump
            raise ExecutionError("no joint positions, so the gripper cannot close slowly")
        return self.client.squeeze_gripper(self.arm, self.finger_position, force_n, speed)

    def finger_position(self) -> float:
        if self._finger_q is None:
            raise ExecutionError(
                f"no /joint_states reading for {self._finger_joint}; "
                "cannot verify a grasp without the finger encoder"
            )
        return self._finger_q

    # -- teardown ----------------------------------------------------------

    def abort(self) -> None:
        """Cancel the trajectory in flight, if any. Safe when idle."""
        handle, self._pending = self._pending, None
        if handle is None:
            return
        try:
            handle.cancel_goal_async()
            self.log("  abort: cancelled the running trajectory")
        except Exception:
            pass

    def now(self) -> float:
        return time.monotonic()

    def shutdown(self) -> None:
        try:
            self.client.destroy_node()
        finally:
            if self._rclpy.ok():
                self._rclpy.shutdown()


def run_pick(
    prompt: str,
    *,
    perceive: Callable[..., Perception],
    execute: Executor,
    hand_eye: Dict[str, Any],
    T_base_place: Optional[np.ndarray] = None,
    **kwargs: Any,
) -> AutonomyResult:
    """Convenience wrapper: build a loop and run it once."""
    return AutonomyLoop(
        perceive=perceive,
        execute=execute,
        hand_eye=hand_eye,
        T_base_place=T_base_place,
        **kwargs,
    ).run(prompt)
