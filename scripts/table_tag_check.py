#!/usr/bin/env python3
"""Check T_body_cam (x, y, yaw) against ArUco tags taped on the table at measured positions. No arm motion.

    # print the tags (A4, 100 % scale; the black square must measure exactly --size)
    python3 scripts/table_tag_check.py --make-tags 1,2 --size 0.080 --out docs/img/tags

    # after taping them flat (see docs/GRASP_POSE_TEST_REPORT.md §13.4 for where), on a capture:
    python3 scripts/table_tag_check.py --capture outputs/grasp_runs/<run> --size 0.080 \
        --tag 1:0.300,0.150,0 --tag 2:0.300,-0.050,0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-tags", default=None, help="comma-separated ids to write as PNGs")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "img" / "tags")
    ap.add_argument("--capture", type=Path, default=None)
    ap.add_argument("--size", type=float, default=0.080, help="black square side, metres")
    ap.add_argument("--tag", action="append", default=[], help="id:x,y,yaw_deg (body frame, taped)")
    a = ap.parse_args(argv)
    if a.make_tags:
        import cv2

        from pipeline.tag_check import tag_image

        a.out.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        dpi = 300
        px = int(round(a.size / 0.0254 * dpi))        # black square at exactly --size when printed at 100 %
        for i in a.make_tags.split(","):
            p = a.out / f"aruco_4x4_50_id{int(i)}_{a.size * 1000:.0f}mm.png"
            img = tag_image(int(i), px)
            cv2.putText(img, f"id {int(i)}  {a.size * 1000:.0f} mm  TOP (away from robot)", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2, cv2.LINE_AA)
            Image.fromarray(img).save(p, dpi=(dpi, dpi))
            print(f"wrote {p}: print at 100 % (no fit-to-page); the BLACK square must measure {a.size * 1000:.0f} mm")
        return 0
    if a.capture is None:
        ap.error("--capture or --make-tags")
    import cv2
    import numpy as np

    from pipeline import calib as calib_mod
    from pipeline.obstacles import load_T_body_cam
    from pipeline.table_monitor import measure_run
    from pipeline.tag_check import check_tags, detect_tags, to_json

    K = calib_mod.get_rectified_K(json.loads((a.capture / "params.json").read_text()))
    img = cv2.imread(str(a.capture / "left.png"))
    obs = detect_tags(img, K, a.size, load_T_body_cam(None))
    for o in obs:
        print(f"tag {o.id}: body {np.round(o.xyz_body, 4).tolist()} m, yaw {o.yaw_deg:+.2f} deg, reproj {o.reproj_px:.2f} px")
    taped = {}
    for t in a.tag:
        i, rest = t.split(":")
        x, y, yaw = (float(v) for v in rest.split(","))
        taped[int(i)] = (x, y, yaw)
    if not taped:
        return 0
    fit = measure_run(a.capture)
    res = check_tags(obs, taped, table_z=None if fit is None else fit.top_z)
    print(("OK: " if res.ok else "CHECK FAILED: ") + res.reason)
    (a.capture / "tag_check.json").write_text(to_json(res))
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
