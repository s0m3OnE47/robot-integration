#!/usr/bin/env python3
"""Start every move from what the motors hold, not from where the arm sagged to.

The motors hold a command with stiffness only, so the arm rests ``tau_g/kp`` below it
(``pipeline/droop.py``). MoveIt plans from the measured joints, i.e. from the sagged pose.
Sent as planned, the first point replaces the held command with the sagged one and the arm
sags a second time: 46 mm at home, on 2026-12-27 enough to touch the table once.

:func:`join_from_held` keeps the plan and its goal, and adds the difference between the held
command and the plan's first point, faded out smoothly over the leg. The command is then
continuous, so nothing drops at the start. The result must be guarded, not the plan.

No ROS is imported here.
"""

from __future__ import annotations

import copy
from typing import Any, List, Optional, Sequence

import numpy as np

# How fast the fade may move a joint. A short leg is stretched in time to respect it.
MAX_FADE_RAD_S = 0.10
# A held command further than this from the measured joints is not sag: something is pushing the arm.
MAX_HELD_OFFSET_RAD = 0.30
# MoveIt's own start tolerance (allowed_start_tolerance), applied here because the leg goes straight
# to the controller: the plan must start where the arm is, or at the command it is holding.
START_TOLERANCE_RAD = 0.01


class StartError(RuntimeError):
    """The leg does not start where the arm is."""


def _seconds(d: Any) -> float:
    return float(d.sec) + float(d.nanosec) * 1e-9


def _columns(traj: Any, joints: Sequence[str]) -> List[int]:
    names = list(traj.joint_names)
    missing = [j for j in joints if j not in names]
    if missing:
        raise StartError(f"trajectory has no {missing[0]}")
    return [names.index(j) for j in joints]


def check_start(traj: Any, joints: Sequence[str], q_held: Sequence[float], q_measured: Sequence[float]) -> None:
    """Refuse a plan made for another pose, and a held command that sag cannot explain."""
    idx = _columns(traj, joints)
    if not len(traj.points):
        raise StartError("empty trajectory")
    first = np.asarray(traj.points[0].positions, dtype=np.float64)[idx]
    held, meas = np.asarray(q_held, dtype=np.float64), np.asarray(q_measured, dtype=np.float64)
    if not (np.all(np.isfinite(held)) and np.all(np.isfinite(meas))):
        raise StartError("the held or measured joints are not numbers")
    off = float(np.max(np.abs(held - meas)))
    if off > MAX_HELD_OFFSET_RAD:
        raise StartError(f"the arm is {off:.2f} rad from the command it holds (limit {MAX_HELD_OFFSET_RAD}): "
                         "more than its own weight explains")
    miss = min(float(np.max(np.abs(first - meas))), float(np.max(np.abs(first - held))))
    if miss > START_TOLERANCE_RAD:
        raise StartError(f"the plan starts {miss:.3f} rad from the arm (limit {START_TOLERANCE_RAD}): it has moved since")


def join_from_held(traj: Any, joints: Sequence[str], q_held: Sequence[float],
                   max_fade_rad_s: float = MAX_FADE_RAD_S) -> Any:
    """Copy of ``traj`` that starts at ``q_held`` at time zero and ends exactly where the plan ends."""
    idx = _columns(traj, joints)
    out = copy.deepcopy(traj)
    pts = list(out.points)
    if not pts:
        return out
    if len(pts) == 1:                       # start == goal: give the fade a leg to run on
        pts = [pts[0], copy.deepcopy(pts[0])]
        if hasattr(pts[0], "time_from_start"):
            d = type(pts[0].time_from_start)
            pts[0].time_from_start, pts[1].time_from_start = d(sec=0, nanosec=0), d(sec=1, nanosec=0)
    P = np.asarray([p.positions for p in pts], dtype=np.float64)
    d = np.zeros(P.shape[1])
    d[idx] = np.asarray(q_held, dtype=np.float64) - P[0, idx]

    timed = all(hasattr(p, "time_from_start") for p in pts)
    t = np.array([_seconds(p.time_from_start) for p in pts]) if timed else np.arange(len(pts), dtype=np.float64)
    t = t - t[0]
    T = float(t[-1])
    if T <= 0.0:
        raise StartError("the trajectory has no duration")
    k = max(1.0, 1.875 * float(np.max(np.abs(d))) / (max_fade_rad_s * T)) if timed else 1.0
    s, Tk = t / T, T * k
    w = 1.0 - (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
    dw = -(30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / Tk
    ddw = -(60 * s - 180 * s ** 2 + 120 * s ** 3) / Tk ** 2
    for i, p in enumerate(pts):
        p.positions = [float(v) for v in P[i] + d * w[i]]
        if len(getattr(p, "velocities", None) or []) == len(d):
            p.velocities = [float(v) for v in np.asarray(p.velocities) / k + d * dw[i]]
        if len(getattr(p, "accelerations", None) or []) == len(d):
            p.accelerations = [float(v) for v in np.asarray(p.accelerations) / k ** 2 + d * ddw[i]]
        if timed:
            ns = int(round(t[i] * k * 1e9))
            p.time_from_start = type(p.time_from_start)(sec=ns // 10 ** 9, nanosec=ns % 10 ** 9)
    out.points = pts
    return out


def held_or_plan(traj: Any, joints: Sequence[str], q_held: Optional[Sequence[float]]) -> Any:
    """:func:`join_from_held`, or the plan itself when the held command is not known (planning only)."""
    if q_held is None or not hasattr(traj, "joint_names"):
        return traj
    return join_from_held(traj, joints, q_held)
