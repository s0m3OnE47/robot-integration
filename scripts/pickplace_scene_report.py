#!/usr/bin/env python3
"""Pick-and-place scene from fresh captures: per-run table init, box geometry, place target, remote. No motion.

    Grounded-SAM-2/.venv/bin/python scripts/pickplace_scene_report.py --runs outputs/grasp_runs/A,B,C \
        --out docs/pickplace_scene_<tag>.json

The table for the box/target is the run's measured table when init succeeds, else (labelled) each capture's own
table fit, so the geometry can still be reported while the run itself is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--box-label", default="box")
    ap.add_argument("--object-label", default="remote control")
    ap.add_argument("--held-offset", type=float, default=0.0125, help="TCP above the object's bottom while held (m)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    from pipeline import calib as calib_mod
    from pipeline.autonomy import WorkspaceBox
    from pipeline.box_perception import box_collision_cuboids, box_contract, perceive_box, place_target
    from pipeline.grasp_sampler import mask_points
    from pipeline.obstacles import load_T_body_cam
    from pipeline.table_monitor import init_run, measure_run

    runs = [Path(r) for r in a.runs.split(",") if r]
    rt = init_run(runs)
    T = load_T_body_cam(None)
    out = {"run_table": rt.to_dict(), "captures": {}}
    for r in runs:
        depth = np.load(r / "depth.npy").astype(np.float64)
        K = calib_mod.get_rectified_K(json.loads((r / "params.json").read_text()))
        seg = np.load(r / "sam2" / "segmap.npy")
        labels = json.loads((r / "meta.json").read_text()).get("labels", [])
        top = rt.top_z if rt.ok else measure_run(r).top_z
        rec = {"table_z_used": top, "table_source": "run init" if rt.ok else "this capture (run init refused)"}
        if a.box_label in labels:
            b = perceive_box(depth, seg == labels.index(a.box_label) + 1, K, T, top)
            rec["box"] = b.to_dict()
            if b.ok:
                rec["box_contract"] = box_contract(b)
                rec["collision_cuboids"] = len(box_collision_cuboids(b))
                p = place_target(b, held_offset_m=a.held_offset, workspace=WorkspaceBox())
                rec["place"] = {k: v for k, v in p.__dict__.items()}
        if a.object_label in labels:
            P = mask_points(depth, seg == labels.index(a.object_label) + 1, K, T)[0]
            c = P.mean(0)
            rec["object"] = {"centroid_xyz": [round(float(v), 4) for v in c],
                             "in_workspace": WorkspaceBox().reject_reason([c[0], c[1], 0.30]) is None}
        out["captures"][r.name] = rec
        b = rec.get("box", {})
        print(f"{r.name}: box {b.get('reason')} | place: {rec.get('place', {}).get('reason')} | object at "
              f"{rec.get('object', {}).get('centroid_xyz')}")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
