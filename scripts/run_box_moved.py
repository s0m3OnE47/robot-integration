#!/usr/bin/env python3
"""Dry run: render the box at another pose (rotation about its centre + translation) on every capture of a
session (init and trials), from the box's KNOWN solids (walls ray-cast into depth/segmap; the measured flap
solids added to the collision world at the moved pose), then run the trial harness on the rendered session.
Rendered geometry: dry run only, labelled, never an approved scene. Nothing moves.

    run_box_moved.py <session.json> <x> <y> <yaw_deg> <tag> [harness args...]
"""
import copy
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
import pick_place_trials as PPT  # noqa: E402
from box_push_scene import move_cuboid, render  # noqa: E402

sess_p, x, y, yaw_deg, tag = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
extra_args = sys.argv[6:]
rec = json.loads(Path(sess_p).read_text())
gr = ROOT / "outputs" / "grasp_runs"
from pipeline import pickplace_perception as PP  # noqa: E402

init = [str(gr / c) for c in rec["init"]["captures"]]
rt = PP.table_init(init, log=lambda *_a: None)
box = PP.box_geometry_session(init, "box", table_z=rt["top_z"], held_offset_m=0.0125)
c0 = box["centre_xyz"][:2]
rot = math.radians(yaw_deg) - float(box["yaw_rad"])
delta = (x - c0[0], y - c0[1])
flaps = [c for c in box.get("collision_cuboids") or [] if str(c.get("name", "")).startswith("box_flap")]


def do(name: str) -> str:
    src = gr / name
    out = render(src, box, delta, float(rt["top_z"]), gr / f"{name}_{tag}", rot_rad=rot, pivot_xy=c0)
    extra = []
    for i, c in enumerate(flaps):
        c2 = move_cuboid(c, delta, rot, c0)
        c2["name"] = f"moved_flap_{i}"
        extra.append(c2)
    PPT.BOX_EXTRA_CUBOIDS_BY_CAPTURE[out.name] = extra
    return out.name


new_init = [do(c) for c in rec["init"]["captures"]]
trials = [{"capture": do(t["capture"]), "from": t["capture"]} for t in rec["trials"]]
j = {"what": f"box rendered at ({x:.3f}, {y:.3f}), yaw {yaw_deg:.0f} deg from its known solids (dry run, not an approved scene)",
     "rearrange": {"kind": "box_moved_rendered", "target_xy": [x, y], "target_yaw_deg": yaw_deg,
                   "from_xy": [round(c0[0], 4), round(c0[1], 4)], "from_yaw_deg": round(math.degrees(box["yaw_rad"]), 2),
                   "note": "rendered geometry, dry run only; not an approved scene"},
     "init": {"captures": new_init}, "trials": trials}
p = ROOT / "docs" / f"pickplace_captures_{tag}.json"
p.write_text(json.dumps(j, indent=1))
print(p, flush=True)
raise SystemExit(PPT.main(["--captures-json", str(p), "--warm", "--tag", tag] + extra_args))
