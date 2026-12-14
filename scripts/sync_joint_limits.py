#!/usr/bin/env python3
"""Write the measured arm limits into the MoveIt joint_limits.yaml.

The measured table lives in ``config/static_scene.yaml`` (``joint_limits``) and
is what the table/stop guard and the cuRobo branch limits use. MoveIt is the
third consumer: without ``min_position`` / ``max_position`` it takes the URDF
limits, which on the left shoulder are 80 deg against a measured stop of
70.3 deg. This script copies the table into
``openarm_bimanual_moveit_config/config/openarm_v1.0/joint_limits.yaml`` so all
three agree, and ``--check`` reports drift without writing (the test suite runs
it that way).

    python3 scripts/sync_joint_limits.py            # write
    python3 scripts/sync_joint_limits.py --check     # exit 1 if out of date
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "config" / "static_scene.yaml"
MOVEIT = (Path.home() / "Projects/Work/openarm_ros2" / "openarm_bimanual_moveit_config"
          / "config" / "openarm_v1.0" / "joint_limits.yaml")

# The left elbow's model zero reads 0.0 while its measured near stop is +0.0097 rad:
# the arm rests, and boots, at model 0, which is 0.56 deg (on the far side of) the stop.
# A min_position of 0.04 (or even 0.0097) makes MoveIt refuse every plan from that start
# state - "Joint 'openarm_left_joint4' from the starting state is outside bounds",
# CheckStartStateBounds - which the 2026-12-14 moveit demo test caught. MoveIt therefore
# gets no lower bound on this one joint; the runtime guard (config/static_scene.yaml,
# checked in execute_pick and the cuRobo handoff) still refuses any commanded position
# below 0.04 rad, so a plan that dips there is refused rather than sent.
MOVEIT_SKIP_LOWER = {"openarm_left_joint4"}

ENTRY = re.compile(r"^  (openarm_(?:left|right)_joint[1-7]):\s*$")
# any new top-level joint entry ends the block (finger joints included)
ANY_ENTRY = re.compile(r"^  \S+:")
POSITION = re.compile(r"^\s+(min_position|max_position):")


def scene_limits(path: Path = SCENE):
    """{joint name: (lower or None, upper or None)} from the measured table."""
    raw = yaml.safe_load(path.read_text()) or {}
    out = {}
    for name, lim in (raw.get("joint_limits") or {}).items():
        lo, hi = lim.get("lower"), lim.get("upper")
        out[str(name)] = (None if lo is None else float(lo), None if hi is None else float(hi))
    return out


def _fmt(value: float) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def apply_limits(lines: list[str], limits: dict) -> list[str]:
    """Return ``lines`` with every table joint carrying its position bounds."""
    out: list[str] = []
    i = 0
    seen = set()
    while i < len(lines):
        line = lines[i]
        m = ENTRY.match(line)
        if not m:
            out.append(line)
            i += 1
            continue
        name = m.group(1)
        out.append(line)
        i += 1
        block: list[str] = []
        while i < len(lines) and not ANY_ENTRY.match(lines[i]) and lines[i].strip():
            block.append(lines[i])
            i += 1
        block = [b for b in block if not POSITION.match(b)]
        if name in limits:
            lo, hi = limits[name]
            if lo is not None and name not in MOVEIT_SKIP_LOWER:
                block.append(f"   min_position: {_fmt(lo)}\n")
            if hi is not None:
                block.append(f"   max_position: {_fmt(hi)}\n")
            seen.add(name)
        out.extend(block)
    missing = set(limits) - seen
    if missing:
        raise SystemExit(f"joints not found in {MOVEIT}: {sorted(missing)}")
    return out


def expected_lines(path: Path = MOVEIT) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"MoveIt joint limits not found: {path}")
    return apply_limits(path.read_text().splitlines(keepends=True), scene_limits())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="report drift, write nothing")
    ap.add_argument("--moveit", type=Path, default=MOVEIT)
    ap.add_argument("--scene", type=Path, default=SCENE)
    args = ap.parse_args(argv)

    limits = scene_limits(args.scene)
    current = args.moveit.read_text().splitlines(keepends=True) if args.moveit.is_file() else []
    want = apply_limits(current, limits)
    if want == current:
        print(f"{args.moveit}: already matches {args.scene} ({len(limits)} joints)")
        return 0
    if args.check:
        diff = [(a.rstrip(), b.rstrip()) for a, b in zip(current, want) if a != b]
        print(f"{args.moveit}: OUT OF DATE vs {args.scene}")
        for a, b in diff[:12]:
            print(f"  - {a!r}\n  + {b!r}")
        return 1
    args.moveit.write_text("".join(want))
    print(f"{args.moveit}: written from {args.scene} ({len(limits)} joints)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
