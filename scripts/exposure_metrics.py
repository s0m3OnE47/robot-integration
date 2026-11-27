#!/usr/bin/env python3
"""Desk exposure metrics for a set of captures (camera only, nothing moves).

Per capture and over the set:
  * clipped desk share: left/right image pixels >= 250 in the white-desk window (rows 90-340, cols 215-330);
  * table top (``table_monitor.measure_run``): sd and range (the session check refuses a range > 3 mm), and the
    fitted tilt's range (the table watch before each descent refuses a tilt change > 0.5 deg);
  * false depth points next to the remote: non-object points 8-20 mm above the table within 3 cm of the remote
    (``layout_preflight``; grasp-blocking frames had 915-1608, good frames 0-282);
  * remote apparent height (true 14.6 mm) and mean brightness.

    Grounded-SAM-2/.venv/bin/python scripts/exposure_metrics.py <run_dir>[,<run_dir>...] [--out file.json]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import layout_preflight as LP  # noqa: E402
from pipeline.table_monitor import measure_run  # noqa: E402


def one(r: Path) -> dict:
    L = cv2.imread(str(r / "left.png"), 0)
    R = cv2.imread(str(r / "right.png"), 0)
    f = measure_run(r)
    top = None if f is None else float(f.top_z)
    m = LP.measure([r], {"ok": True, "top_z": top}, None)
    out = {"capture": r.name, "brightness": round(float(L.mean()), 1),
           "clipped_desk_left": round(float((L[90:340, 215:330] >= 250).mean()), 4),
           "clipped_desk_right": None if R is None else round(float((R[90:340, 215:330] >= 250).mean()), 4),
           "table_top_z": None if top is None else round(top, 5),
           "table_tilt_deg": None if f is None else round(float(f.tilt_deg), 3),
           "phantom_points_near_remote": m.get("phantom_points_near_remote")}
    return out


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    out_p = None
    if "--out" in a:
        i = a.index("--out")
        out_p = Path(a[i + 1])
        del a[i:i + 2]
    runs = []
    for x in a[0].split(","):
        p = Path(x)
        runs.append(p if p.is_absolute() else (ROOT / p if (ROOT / p).exists() else ROOT / "outputs" / "grasp_runs" / x))
    rows = [one(r) for r in runs]
    tops = np.array([r["table_top_z"] for r in rows if r["table_top_z"] is not None])
    summ = {"n": len(rows),
            "clipped_desk_left_mean": round(float(np.mean([r["clipped_desk_left"] for r in rows])), 4),
            "brightness_mean": round(float(np.mean([r["brightness"] for r in rows])), 1),
            "table_sd_mm": round(float(tops.std() * 1e3), 2) if len(tops) else None,
            "table_range_mm": round(float((tops.max() - tops.min()) * 1e3), 2) if len(tops) else None,
            "tilt_range_deg": round(float(np.ptp([r["table_tilt_deg"] for r in rows if r["table_tilt_deg"] is not None])), 3),
            "phantom_points_median": float(np.median([r["phantom_points_near_remote"] or 0 for r in rows]))}
    res = {"summary": summ, "captures": rows}
    print(json.dumps(res, indent=1))
    if out_p:
        out_p.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
