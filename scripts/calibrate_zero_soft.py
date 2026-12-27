#!/usr/bin/env python3
"""OpenArm V1 guided zero measurements. Default to offline practice.

This entry point no longer drives to stops or programs encoder flash.
Use --measure to make a status-only connection available after the GUI
checklist. Only the movement test after the report drives a motor, 5° at
a time, when its button is pressed. No ROS, cameras or vendor bindings are required.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import zero_guide as guide  # noqa: E402
from pipeline.zero_reader import DEFAULT_IFACE  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-side", "--arm", choices=["left", "right", "left_arm", "right_arm"])
    parser.add_argument("--canport", choices=list(DEFAULT_IFACE.values()))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Run offline self-checks without a window.")
    mode.add_argument("--replay", type=Path, help="Recheck a saved guide JSON without a connection.")
    mode.add_argument("--measure", action="store_true", help="Allow disabled encoder sampling in the GUI.")
    parser.add_argument("--gui", action="store_true", help="Open the window (default).")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/zero_guide")
    args = parser.parse_args(argv)
    side = args.arm_side.split("_")[0] if args.arm_side else None
    if args.canport and args.canport != DEFAULT_IFACE[side or "left"]:
        parser.error("Wrong interface. Left uses can0. Right uses can1.")
    if args.measure and not side:
        parser.error("Select --arm left or --arm right for a measurement session.")
    if args.replay:
        data = json.loads(args.replay.read_text())
        if data.get("format") != guide.REPORT_FORMAT:
            parser.error("This session lacks the current endpoint and gripper format. Capture a new session.")
        if side and data["arm"] != side:
            parser.error("Wrong side. Use a zero guide JSON for the correct arm.")
        result = guide.report(guide.load_model(data["arm"]), data["samples_rad"],
                              practice=data["practice"], source_hash=data["urdf_sha256"],
                              confirmed_endpoints=data.get("confirmed_endpoints", ()))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] in ("PRACTICE", "MEASURED") else 2
    if args.dry_run:
        for arm in [side] if side else DEFAULT_IFACE:
            model = guide.load_model(arm)
            data = guide.example(model)
            result = guide.report(model, data, practice=True, source_hash=model.guide_hash)
            print(f"{arm} · {len(data)} synthetic captures · {result['status']} "
                  f"· gripper {result['gripper']['status']}")
            print("Gravity estimate with J3–J7 at zero (deg)",
                  np.array2string(np.degrees(model.guide_rest), precision=2, suppress_small=True))
            print("Display pose (deg)", np.degrees(guide.hanging(model)).round(2))
            q = guide.hanging(model)
            target = model.tcp_pose(q)[:3, 3]*1000 + [30., 0., 20.]
            solution = guide.inverse(model, q, target)
            if result["issues"] or solution is None:
                print(result["issues"] or "IK failed")
                return 1
            residual = np.linalg.norm(model.tcp_pose(solution)[:3, 3]*1000-target)
            print(f"FK after position IK · {residual:.4f} mm residual")
        return 0
    try:
        from pipeline.zero_gui import run
    except ModuleNotFoundError as exc:
        if exc.name != "PySide6":
            raise
        parser.error("The window needs PySide6. See docs/ZERO_GUIDE.md for setup.")
    return run(side or "left", args.measure, args.out)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, ValueError, TypeError) as exc:
        sys.exit(f"Cannot use this model or session. {exc}")
