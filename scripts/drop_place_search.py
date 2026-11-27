#!/usr/bin/env python3
"""Offline search for a drop release over a box (planning only, CPU, nothing moves).

For every drop the geometry allows (``pipeline.drop_place.candidate_drops``: object centre anywhere
over the opening, release higher over the rim, any yaw, tool rolled/pitched) this checks, per arm:

  * droop-compensated IK for the release and the pre-release (``GravityModel.compensate``, orient=True:
    the settled pose is the target; normal branch; joint margin);
  * the static guard at the release (``table_guard.check_trajectory`` on the one configuration, with
    the box walls and floor in the scene, settled with droop) and the held object's clearance;
  * whether the release TCP is inside the approved ``WorkspaceBox`` or only inside the named
    dry-run place-zone extension.

The box is perception's (``pickplace_perception.box_geometry``) on each capture given; a drop must
pass on every capture's box estimate (its margin is the smallest of them).

    python3 scripts/drop_place_search.py --captures 20261126_213420,20261126_213501,20261126_213537 \\
        --grasp-offset 0.055 --out docs/drop_search_1127.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_W: Dict[str, Any] = {}


def _init(arm_scenes: Dict[str, Any], held: Any) -> None:
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel

    _W["gm"] = {a: GravityModel(model=ChainModel(BIMANUAL_URDF, arm=a)) for a in arm_scenes}
    _W["scene"] = arm_scenes
    _W["held"] = held


def _check(job: Any) -> Dict[str, Any]:
    from pipeline.place_box import check_held_object
    from pipeline.table_guard import check_joint_limits, check_trajectory

    i, arm, T_rel, T_pre = job
    gm = _W["gm"][arm]
    sc = _W["scene"][arm]
    out: Dict[str, Any] = {"i": i, "arm": arm, "ok": False}
    q, info = gm.compensate(T_rel, orient=True)
    if q is None:
        out["why"] = "release: " + info.get("reason", "no IK")[:160]
        return out
    out["q_release"] = [round(float(v), 4) for v in q]
    out["release_residual_mm"] = info.get("residual_mm")
    out["release_margin_rad"] = info.get("margin_rad")
    bad = check_joint_limits(sc, arm, np.asarray([q]))
    if bad:
        out["why"] = f"release: {bad}"
        return out
    rep = check_trajectory(sc, gm.model, [q], gravity=gm, name="release")
    out["release_clearance_mm"] = round(rep.min_clearance_m * 1e3, 1)
    out["release_worst"] = f"{rep.worst_point} vs {rep.worst_box}"
    if not rep.ok:
        out["why"] = "release guard: " + rep.reason[:200]
        return out
    ho = check_held_object(sc, gm.model, gm, _W["held"], np.asarray([q]), name="release")
    out["held_clearance_mm"] = ho["min_clearance_mm"]
    if not ho["ok"]:
        out["why"] = "held object: " + ho["reason"][:200]
        return out
    qp, ip = gm.compensate(T_pre, q0=q, orient=True, continuity=True)
    if qp is None:
        out["why"] = "pre-release: " + ip.get("reason", "no IK")[:160]
        return out
    out["q_pre"] = [round(float(v), 4) for v in qp]
    out["pre_margin_rad"] = ip.get("margin_rad")
    out["ok"] = True
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", required=True)
    ap.add_argument("--grasp-offset", type=float, default=0.055,
                    help="object centre ahead of the TCP along tool X (m): the grasp is this far from the middle")
    ap.add_argument("--arms", default="left,right")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0, help="check only the best N geometric candidates per arm")
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from pipeline import drop_place as DP
    from pipeline import pickplace_perception as PP
    from pipeline.autonomy import WorkspaceBox
    from pipeline.place_box import BoxGeometry, HeldObject, known_dims, scene_with_box, top_down
    from pipeline.table_guard import LiveScene, resolve_scene

    runs = [str(ROOT / "outputs" / "grasp_runs" / c) for c in args.captures.split(",")]
    rt = PP.table_init(runs, log=lambda *_a: None)
    if not rt.get("ok"):
        print(f"table init refused: {rt.get('reason')}")
        return 2
    top = float(rt["top_z"])
    boxes = []
    for r in runs:
        g = PP.box_geometry(r, "box", table_z=top, held_offset_m=0.0125)
        if not g.get("ok"):
            print(f"{r}: box geometry refused: {g.get('reason')}")
            return 2
        g = dict(g)
        g.pop("collision_cuboids", None)       # walls from the geometry (floor + 4 walls), flaps not needed here
        boxes.append(BoxGeometry.from_dict("box", g))
    # the conservative box for the guards: the narrowest inner width, mean centre/yaw
    b0 = boxes[-1]
    dims = known_dims("remote")
    Tg = top_down((0.0, 0.0, top + dims[2] / 2 + 0.003), 0.0)
    held = HeldObject.from_grasp("remote", Tg, top)
    held.T_obj_tcp[0, 3] = float(args.grasp_offset)
    held.dims_source = f"known, grasp {args.grasp_offset * 1e3:.0f} mm from the middle along the object"

    t = time.perf_counter()
    cands = DP.candidate_drops(b0, held, step_m=args.step)
    # must pass on every capture's box estimate
    keep = []
    for c in cands:
        evs = [DP.evaluate_drop(b, c.T_obj, (held.length, held.width, held.height)) for b in boxes]
        if all(e.ok for e in evs):
            c.drop = min(evs, key=lambda e: e.margin_m)
            keep.append(c)
    keep.sort(key=lambda d: (-d.drop.margin_m, d.drop.drop_m, abs(d.roll) + abs(d.pitch)))
    geo_s = time.perf_counter() - t
    print(f"geometry: {len(cands)} drops on the last box, {len(keep)} pass on all {len(boxes)} box estimates ({geo_s:.1f} s)")

    base = resolve_scene(LiveScene().get())
    from dataclasses import replace

    from pipeline.table_guard import Box

    tb = base.table
    base = replace(base, table=Box(tb.id, (tb.center[0], tb.center[1], tb.center[2] + top - tb.top_z), tb.size))
    narrow = min(boxes, key=lambda b: b.inner_w_m)
    scene_b = scene_with_box(base, narrow)
    arms = [a for a in args.arms.split(",") if a]
    sel = keep if not args.limit else keep[: args.limit]
    jobs = [(i, a, c.T_release, c.T_pre) for a in arms for i, c in enumerate(sel)]
    print(f"checking {len(jobs)} (arm, drop) pairs on {args.workers} workers ...", flush=True)
    t = time.perf_counter()
    res: List[Dict[str, Any]] = []
    with get_context("fork").Pool(args.workers, initializer=_init, initargs=({a: scene_b for a in arms}, held)) as pool:
        for k, r in enumerate(pool.imap_unordered(_check, jobs, chunksize=8)):
            res.append(r)
            if (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{len(jobs)} ({time.perf_counter() - t:.0f} s), ok so far "
                      f"{sum(1 for x in res if x['ok'])}", flush=True)
    ik_s = time.perf_counter() - t
    ws = WorkspaceBox()
    rows = []
    for r in res:
        c = sel[r["i"]]
        p = c.T_release[:3, 3]
        rows.append({**c.to_dict(), **{k: v for k, v in r.items() if k != "i"},
                     "in_approved_workspace": ws.contains(p), "workspace_reason": ws.reject_reason(p)})
    ok = [r for r in rows if r["ok"]]
    ok.sort(key=lambda r: (-r["drop"]["margin_mm"], r["drop"]["drop_mm"]))
    why: Dict[str, int] = {}
    for r in rows:
        if not r["ok"]:
            k = r["arm"] + ": " + r["why"].split(":")[0]
            why[k] = why.get(k, 0) + 1
    best_by_arm = {a: next((r for r in ok if r["arm"] == a), None) for a in arms}
    summary = {"captures": [Path(r).name for r in runs], "table_top_z": round(top, 4),
               "boxes": [b.to_dict() for b in boxes], "held": held.to_dict(),
               "geometry_candidates": len(cands), "geometry_ok_all_boxes": len(keep), "checked": len(jobs),
               "feasible": len(ok), "feasible_by_arm": {a: sum(1 for r in ok if r["arm"] == a) for a in arms},
               "refusals": why, "best_by_arm": best_by_arm, "top20": ok[:20],
               "geometry_s": round(geo_s, 1), "ik_s": round(ik_s, 1),
               "fall_model": DP.__doc__.split("Fall model")[1].split("A drop target")[0].strip()}
    Path(args.out).write_text(json.dumps(summary, indent=1, default=str))
    Path(args.out).with_suffix(".rows.json").write_text(json.dumps(rows, default=str))
    print(json.dumps({k: summary[k] for k in ("geometry_candidates", "geometry_ok_all_boxes", "checked", "feasible",
                                                "feasible_by_arm", "refusals")}, indent=1))
    for a, r in best_by_arm.items():
        print(a, json.dumps(r, default=str)[:900] if r else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
