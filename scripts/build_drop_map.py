#!/usr/bin/env python3
"""Build the reachable-drop map for ONE box pose, once (planning only, CPU, nothing moves).

The box is the session's (``pickplace_perception.box_geometry_session`` over the session's init captures, the
same call the trials use), so the map's box key matches what the trials see. Candidates are every drop the
geometry allows for the held remote at the grasp offsets given (the two hold directions seen in the trials),
release AND pre-release inside the zone; each is checked like ``drop_place_search`` (droop-compensated IK for
release and pre-release, release guard with the box, held-object clearance). The feasible release poses are
written as a keyed map; ``drop_place.load_reach_map(box=...)`` uses it only when the box matches the key
(``drop_place.BOX_KEY_TOL``). A map is a prior only: every trial re-plans and re-guards every leg.

    Grounded-SAM-2/.venv/bin/python scripts/build_drop_map.py --captures-json docs/pickplace_captures_1127_rearranged10.json \\
        --zone live1127 --tag 1127_rearranged
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures-json", required=True, help="session record: init captures give the table and box")
    ap.add_argument("--zone", choices=("approved", "live1127"), default="approved")
    ap.add_argument("--grasp-offsets", default="0.0204,-0.0204", help="held object's middle from the TCP (m), each sign")
    ap.add_argument("--held-z", type=float, default=0.0057,
                    help="held object's centre below the TCP along tool Z (m); trials report centre_in_tcp_m[2] = 0.0057")
    ap.add_argument("--zmax", type=float, default=None, help="diagnostic: override the zone's z max (dry run only)")
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--box-json", default=None, help="use this box dict (e.g. a rendered pose) instead of perception")
    a = ap.parse_args(argv)

    from dataclasses import replace

    import drop_place_search as S
    from pipeline import drop_place as DP
    from pipeline import pickplace_perception as PP
    from pipeline.autonomy import DEFAULT_WORKSPACE, LIVE_ZONE_1127_REARRANGED
    from pipeline.place_box import BoxGeometry, HeldObject, known_dims, scene_with_box, top_down
    from pipeline.table_guard import Box, LiveScene, resolve_scene

    zone = LIVE_ZONE_1127_REARRANGED if a.zone == "live1127" else DEFAULT_WORKSPACE
    if a.zmax is not None:
        zone = replace(zone, zmax=float(a.zmax), dry_run_only=True, name=f"DIAGNOSTIC {zone.name} with z <= {a.zmax}")
    rec = json.loads(Path(a.captures_json).read_text())
    gr = ROOT / "outputs" / "grasp_runs"
    init = [str(gr / c) for c in rec["init"]["captures"]]
    rt = PP.table_init(init, log=lambda *_a: None)
    if not rt.get("ok"):
        print(f"table init refused: {rt.get('reason')}")
        return 2
    top = float(rt["top_z"])
    if a.box_json:
        g = json.loads(Path(a.box_json).read_text())
    else:
        g = PP.box_geometry_session(init, "box", table_z=top, held_offset_m=0.0125)
        if not g.get("ok"):
            print(f"box refused: {g.get('reason')}")
            return 2
    g = dict(g)
    g.pop("collision_cuboids", None)
    box = BoxGeometry.from_dict("box", g)
    dims = known_dims("remote")
    t0 = time.perf_counter()
    sel, seen = [], set()
    helds = []
    for off in (float(v) for v in a.grasp_offsets.split(",")):
        held = HeldObject.from_grasp("remote", top_down((0.0, 0.0, top + dims[2] / 2 + 0.003), 0.0), top)
        held.T_obj_tcp[0, 3] = off
        held.T_obj_tcp[2, 3] = float(a.held_z)
        helds.append(held)
        for c in DP.candidate_drops(box, held, step_m=a.step):
            p = c.T_release[:3, 3]
            if not (zone.contains(p) and zone.contains(p + np.array([0.0, 0.0, 0.08]))):
                continue
            k = DP.target_key(c.T_release)
            if k not in seen:
                seen.add(k)
                sel.append(c)
    geo_s = time.perf_counter() - t0
    print(f"geometry: {len(sel)} in-zone drops over {len(helds)} hold offsets ({geo_s:.1f} s)", flush=True)
    base = resolve_scene(LiveScene().get())
    tb = base.table
    base = replace(base, table=Box(tb.id, (tb.center[0], tb.center[1], tb.center[2] + top - tb.top_z), tb.size))
    scene_b = scene_with_box(base, box)
    jobs = [(i, "left", c.T_release, c.T_pre) for i, c in enumerate(sel)]
    t1 = time.perf_counter()
    res = []
    with get_context("fork").Pool(a.workers, initializer=S._init, initargs=({"left": scene_b}, helds[0])) as pool:
        for r in pool.imap_unordered(S._check, jobs, chunksize=8):
            res.append(r)
    ik_s = time.perf_counter() - t1
    ok = [r for r in res if r["ok"]]
    why = {}
    for r in res:
        if not r["ok"]:
            k = r["why"].split(":")[0]
            why[k] = why.get(k, 0) + 1
    entries = []
    for r in ok:
        c = sel[r["i"]]
        entries.append({"T_release": [round(float(v), 6) for v in np.asarray(c.T_release).ravel()],
                        "yaw": c.yaw, "roll": c.roll, "pitch": c.pitch,
                        "offline": {"release_margin_rad": r.get("release_margin_rad"), "pre_margin_rad": r.get("pre_margin_rad"),
                                    "release_clearance_mm": r.get("release_clearance_mm")}})
    out = {"what": "reachable-drop map for one box pose (left arm); a prior only, every leg is re-planned online",
           "arm": "left", "box_key": DP.box_key(box), "zone": zone.name, "table_top_z": round(top, 4),
           "built_from": rec["init"]["captures"], "grasp_offsets_m": a.grasp_offsets, "held_z_m": a.held_z, "step_m": a.step,
           "candidates": len(sel), "feasible": len(ok), "refusals": why,
           "build_s": {"geometry": round(geo_s, 1), "ik": round(ik_s, 1)}, "entries": entries}
    p = ROOT / "docs" / "drop_search" / f"left_reach_map_{a.tag}.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "entries"}, indent=1))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
