#!/usr/bin/env python3
"""Grasp candidates that are actually reachable: sweep the approach, filter by IK.

The problem this solves
-----------------------
Straight-down grasps at table height are reachable **8/100** without obstacles
and **4/100** with the cardboard box, measured with batched IK on the real
kinematics (docs/DECISIONS.md D4). That is not an IK-quality problem -- KDL and
cuRobo agree -- it is this arm's joint limits eating the top-down family. A
sampler that emits one confident straight-down pose therefore fails 92-96 % of
the time before planning even starts.

The fix is to aim at the *reachable family* instead: sweep the approach
direction around the object (azimuth x tilt), keep the poses that batched IK
solves collision-free, and hand the survivors to
:func:`pipeline.autonomy.rank_candidates`. The first experiment with this sweep
took one target from 1 reachable pose to 19 of 60 (31 %) -- see
``tools/curobo_spike/feasible_grasps.py`` and the numbers in the commit message.

Contract with the rest of the pipeline
--------------------------------------
:func:`sweep_candidates` returns the **same JSON shape** as ``grasps.json``
(``{"segments": {id: {"grasps": [4x4...], "scores": [...]}}}``), so it is a
drop-in input for ``rank_candidates`` with ``T_base_cam = I``: the poses are
already in ``openarm_body_link0``. The reachability filter is injected, because
the GPU solver lives in its own environment:

    from pipeline import feasibility
    cands = feasibility.sweep_candidates(target_xyz, yaw=0.0)
    mask = feasibility.filter_with_curobo(cands)      # subprocess, GPU venv
    ranked = feasibility.to_grasp_json(cands, mask)

Nothing here imports ROS, and nothing here needs a GPU unless you call the
filter. The pose generation alone is enough for tests and for planning-scene
checks.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CUROBO_PY = ROOT / "tools" / "curobo_spike" / ".venv" / "bin" / "python"
CUROBO_SCRIPT = ROOT / "tools" / "curobo_spike" / "feasible_grasps.py"

# The tool approaches along its own +Z, so "straight down" is a 180 deg roll.
# Tilt is applied about the tool's X axis, then the whole thing is yawed about
# the world Z. This is the same convention as camera_mount.yaml `place.rpy`.
DEFAULT_TILTS_DEG = (0.0, 15.0, 30.0, 45.0)
DEFAULT_AZIMUTHS = 8
DEFAULT_STANDOFF_M = 0.0        # candidate poses are at the grasp, not pre-grasp


@dataclass
class Candidate:
    index: int
    position: np.ndarray
    R: np.ndarray
    tilt_deg: float
    azimuth_deg: float
    score: float = 0.0
    reachable: Optional[bool] = None
    q: Optional[List[float]] = None
    reject_reason: str = ""

    @property
    def T(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.position
        return T

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "xyz": [round(float(v), 4) for v in self.position],
            "tilt_deg": round(self.tilt_deg, 1),
            "azimuth_deg": round(self.azimuth_deg, 1),
            "score": round(self.score, 4),
            "reachable": self.reachable,
            "q": None if self.q is None else [round(float(v), 4) for v in self.q],
            "reject_reason": self.reject_reason,
        }


def approach_rotation(tilt_deg: float, azimuth_deg: float) -> np.ndarray:
    """Tool rotation for an approach direction: tilt away from vertical, then yaw.

    tilt 0 = straight down. The score prefers small tilts because a tilted grasp
    brings the wrist closer to the object and to the table, and because the
    straight-down family is the one the pipeline already understands.
    """
    t = math.radians(float(tilt_deg))
    a = math.radians(float(azimuth_deg))
    Rz = np.array([[math.cos(a), -math.sin(a), 0.0],
                   [math.sin(a), math.cos(a), 0.0],
                   [0.0, 0.0, 1.0]])
    Ry = np.array([[math.cos(t), 0.0, math.sin(t)],
                   [0.0, 1.0, 0.0],
                   [-math.sin(t), 0.0, math.cos(t)]])
    Rx = np.array([[1.0, 0.0, 0.0],
                   [0.0, -1.0, 0.0],
                   [0.0, 0.0, -1.0]])     # tool +Z points down
    return Rz @ Ry @ Rx


def sweep_candidates(
    target_xyz: Sequence[float],
    *,
    tilts_deg: Sequence[float] = DEFAULT_TILTS_DEG,
    azimuths: int = DEFAULT_AZIMUTHS,
    grasp_depth_m: float = 0.0,
    position_jitter_m: float = 0.0,
    table_clearance_m: float = 0.0,
    table_z: float = 0.0,
) -> List[Candidate]:
    """Grid of approach orientations around one target point.

    ``grasp_depth_m`` pushes the tool point along its approach axis (negative =
    deeper into the object). ``position_jitter_m`` adds a small lateral spread
    so the filter has positional slack to work with, because the target itself
    carries the hand-eye residual (7.7 mm measured).

    Poses whose tool point would end up below ``table_z + table_clearance_m``
    are dropped before the (expensive) IK call.
    """
    p0 = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    out: List[Candidate] = []
    idx = 0
    offsets = [(0.0, 0.0)]
    if position_jitter_m > 0:
        j = float(position_jitter_m)
        offsets += [(j, 0.0), (-j, 0.0), (0.0, j), (0.0, -j)]
    for tilt in tilts_deg:
        for k in range(int(azimuths)):
            az = 360.0 * k / max(int(azimuths), 1)
            R = approach_rotation(tilt, az)
            for dx, dy in offsets:
                # +Z is the approach direction (tool -> object), so a positive
                # depth pushes the tool point further along the approach
                p = p0 + R @ np.array([0.0, 0.0, float(grasp_depth_m)])
                p = p + np.array([dx, dy, 0.0])
                if p[2] < float(table_z) + float(table_clearance_m):
                    continue
                # prefer small tilts, then small jitter
                score = math.cos(math.radians(min(float(tilt), 90.0))) - 0.05 * (
                    abs(dx) + abs(dy)
                ) / max(position_jitter_m, 1e-6)
                out.append(
                    Candidate(
                        index=idx,
                        position=p,
                        R=R,
                        tilt_deg=float(tilt),
                        azimuth_deg=az,
                        score=float(score),
                    )
                )
                idx += 1
    return out


def to_grasp_json(
    candidates: Sequence[Candidate], *, segment_id: str = "sweep"
) -> Dict[str, Any]:
    """``grasps.json``-shaped dict of the reachable candidates, best first.

    Feed the result to ``pipeline.autonomy.rank_candidates(grasps, np.eye(4))``:
    the poses are already in the body frame.
    """
    keep = [c for c in candidates if c.reachable is not False]
    keep.sort(key=lambda c: c.score, reverse=True)
    return {
        "segments": {
            segment_id: {
                "grasps": [c.T.tolist() for c in keep],
                "scores": [float(c.score) for c in keep],
                "contact_pts": [c.position.tolist() for c in keep],
            }
        }
    }


def reachable_fraction(candidates: Sequence[Candidate]) -> Tuple[int, int]:
    known = [c for c in candidates if c.reachable is not None]
    return sum(1 for c in known if c.reachable), len(known)


# ------------------------------------------------------------------ filters


def filter_identity(candidates: Sequence[Candidate]) -> List[Candidate]:
    """No-op filter: mark everything reachable. Used by tests and dry runs."""
    for c in candidates:
        c.reachable = True
    return list(candidates)


def filter_with_curobo(
    candidates: Sequence[Candidate],
    *,
    robot: Optional[Path] = None,
    timeout_s: float = 180.0,
    python: Optional[Path] = None,
    script: Optional[Path] = None,
) -> List[Candidate]:
    """Batched collision-free IK through cuRobo, in its own GPU environment.

    Shells out because cuRobo lives in a python 3.10 + torch venv and this
    module runs in the pipeline's interpreter. Returns the same list with
    ``reachable`` / ``q`` / ``reject_reason`` filled in; an unavailable venv is
    reported as a clear error rather than silently marking everything reachable.
    """
    python = Path(python or CUROBO_PY)
    script = Path(script or CUROBO_SCRIPT)
    if not python.is_file() or not script.is_file():
        raise RuntimeError(
            f"cuRobo environment not available ({python}). Build it with the "
            "commands in tools/curobo_spike/README.md, or pass a filter= to "
            "sweep/rank instead of using the GPU path."
        )
    payload = {
        "poses": [c.T.tolist() for c in candidates],
        "robot": str(robot) if robot else None,
    }
    with tempfile.TemporaryDirectory(prefix="feas_") as tmp:
        src = Path(tmp) / "poses.json"
        dst = Path(tmp) / "result.json"
        src.write_text(json.dumps(payload), encoding="utf-8")
        cmd = [str(python), str(script), "--poses", str(src), "--out", str(dst)]
        if robot:
            cmd += ["--robot", str(robot)]
        env = {
            k: v
            for k, v in __import__("os").environ.items()
            if k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")
        }
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        if proc.returncode != 0:
            raise RuntimeError(
                f"cuRobo filter failed ({proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[-800:]}"
            )
        result = json.loads(dst.read_text(encoding="utf-8"))

    for i, c in enumerate(candidates):
        r = result["results"][i]
        c.reachable = bool(r["success"])
        c.q = r.get("q")
        c.reject_reason = r.get("reason", "")
    return list(candidates)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="sweep reachable grasp candidates")
    ap.add_argument("x", type=float)
    ap.add_argument("y", type=float)
    ap.add_argument("z", type=float)
    ap.add_argument("--tilts", type=float, nargs="+", default=list(DEFAULT_TILTS_DEG))
    ap.add_argument("--azimuths", type=int, default=DEFAULT_AZIMUTHS)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--cu", action="store_true", help="filter with cuRobo (GPU venv)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    cands = sweep_candidates(
        [args.x, args.y, args.z], tilts_deg=args.tilts,
        azimuths=args.azimuths, position_jitter_m=args.jitter,
    )
    if args.cu:
        cands = filter_with_curobo(cands)
        ok, n = reachable_fraction(cands)
        print(f"reachable {ok}/{n}")
    payload = {
        "candidates": [c.to_dict() for c in cands],
        "grasps": to_grasp_json(cands),
    }
    text = json.dumps(payload, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0
