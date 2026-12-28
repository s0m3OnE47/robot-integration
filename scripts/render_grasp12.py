#!/usr/bin/env python3
"""Pictures of the planned grasps and per-object depth for report §12.13 (planning only, nothing moves).

For each capture, the live pick path's dry-run selection (``pipeline.curobo_pick.CuroboPickExecutor``
through ``autonomy.AutonomyLoop.plan_only``, cuRobo loaded once) is run for each named object, then:

  <out>/<run>_overlay.png        left image, SAM masks + labels, per-object depth label, the executed grasp:
                                 jaw line with its closing width, approach arrow (pre-grasp -> grasp), TCP
  <out>/<run>_<object>_arm.png   3D + side view: the arm (commanded joints) at the planned grasp, the TCP path
                                 home -> pre-grasp -> grasp -> lift, table plane, FFS obstacle voxels, object
  docs/grasp_pose_depth_brushremote.csv / .json   per detection: camera-frame depth (median, p10, p90 over the
                                 eroded mask) for FFS and for a stereo-only OpenCV SGBM depth from the same rectified
                                 pair, and the object's height above the table (object_height)

  Grounded-SAM-2/.venv/bin/python scripts/render_grasp12.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CAPS = ["20261112_130235", "20261112_130259", "20261112_130324", "20261112_130348"]
OBJECTS = {"brush": "brush", "remote control": "remote"}
COLORS = {"brush": (60, 180, 255), "remote control": (90, 230, 90)}  # BGR


def load(run: str):
    import cv2

    from pipeline import calib as calib_mod

    d = ROOT / "outputs" / "grasp_runs" / run
    P = json.loads((d / "params.json").read_text())
    return (cv2.imread(str(d / "left.png")), cv2.imread(str(d / "right.png")), np.load(d / "depth.npy").astype(np.float64),
            calib_mod.get_rectified_K(P), calib_mod.get_baseline_m(P), np.load(d / "sam2" / "segmap.npy"),
            json.loads((d / "meta.json").read_text()).get("labels", []), d)


def sgbm_depth(L, R, K, B):
    """Classic stereo (OpenCV SGBM) on the same rectified pair: the stereo-only reference."""
    import cv2

    gl, gr = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    bs = 5
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=96, blockSize=bs, P1=8 * bs * bs, P2=32 * bs * bs,
                               disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                               mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sg.compute(gl, gr).astype(np.float32) / 16.0
    Z = np.full(disp.shape, np.nan)
    ok = disp > 0.5
    Z[ok] = K[0, 0] * B / disp[ok]
    return Z


def zstats(Z, m):
    v = Z[m]
    v = v[np.isfinite(v) & (v > 0)]
    if len(v) < 10:
        return None
    return {"median_mm": float(np.median(v) * 1e3), "p10_mm": float(np.percentile(v, 10) * 1e3),
            "p90_mm": float(np.percentile(v, 90) * 1e3), "n": int(len(v))}


def project(K, T_cam_body, p_body):
    p = T_cam_body[:3, :3] @ np.asarray(p_body, float) + T_cam_body[:3, 3]
    return (int(round(K[0, 0] * p[0] / p[2] + K[0, 2])), int(round(K[1, 1] * p[1] / p[2] + K[1, 2])))


def draw_overlay(img, seg, labels, depth_rows, plans, K, T_body_cam, path):
    import cv2

    out = img.copy()
    T_cb = np.linalg.inv(T_body_cam)
    for sid in [int(v) for v in np.unique(seg) if v > 0]:
        lab = labels[sid - 1] if sid - 1 < len(labels) else "obj"
        col = COLORS.get(lab, (200, 200, 200))
        m = seg == sid
        tint = out.copy()
        tint[m] = (0.45 * np.array(col) + 0.55 * tint[m]).astype(np.uint8)
        out = tint
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col, 1)
        r = next((r for r in depth_rows if r["seg_id"] == sid), None)
        ys, xs = np.nonzero(m)
        x0, y0 = int(xs.min()), int(ys.min())
        below = sid % 2 == 1  # alternate above/below the mask so neighbouring labels do not overlap
        txt = [lab]
        if r is not None:
            txt.append(f"Z {r['ffs_z_median_mm']:.0f} mm [{r['ffs_z_p10_mm']:.0f}-{r['ffs_z_p90_mm']:.0f}]")
            txt.append(f"h {r['height_mm']:.1f} mm" + (" (cal. floor)" if r.get("height_floor") else ""))
        for k, t in enumerate(txt):
            yy = (int(ys.max()) + 16 + 13 * k) if below else max(12, y0 - 6 - 13 * (len(txt) - 1 - k))
            cv2.putText(out, t, (x0, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, t, (x0, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
    for lab, p in plans.items():
        if p.get("T_tcp") is None:
            continue
        T = np.asarray(p["T_tcp"])
        w = float(p["width_m"] or 0.0)
        c = T[:3, 3]
        jy, az = T[:3, 1], T[:3, 2]
        a, b = project(K, T_cb, c + jy * w / 2), project(K, T_cb, c - jy * w / 2)
        cv2.line(out, a, b, (0, 0, 255), 2, cv2.LINE_AA)
        for e in (a, b):
            cv2.circle(out, e, 3, (0, 0, 255), -1, cv2.LINE_AA)
        pre = project(K, T_cb, c - 0.08 * az)
        tcp = project(K, T_cb, c)
        cv2.arrowedLine(out, pre, tcp, (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.25)
        cv2.drawMarker(out, tcp, (255, 255, 255), cv2.MARKER_CROSS, 10, 2)
        t = f"jaw {w * 1e3:.1f} mm"
        cv2.putText(out, t, (b[0] + 6, b[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, t, (b[0] + 6, b[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(out, "red: jaw line + closing width   magenta: approach (pre-grasp -> grasp)   white +: TCP",
                (6, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def draw_arm(model, gm, plan, body_obj, body_scene, top, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chain = [f"openarm_{model.arm}_link{k}" for k in range(8)] + [f"openarm_{model.arm}_hand", model.tcp_link]

    def skel(q):
        f = model.fk(q)
        return np.array([f[n][:3, 3] for n in chain if n in f]), [f[n][:3, 3] for n in f if "finger" in n]

    fig = plt.figure(figsize=(11, 5.2), dpi=90)
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    # table plane
    from pipeline.table_guard import StaticScene

    near = StaticScene.load().table
    near = near.center[0] - near.size[0] / 2
    xs, ys = np.array([near, 0.65]), np.array([-0.35, 0.40])
    X, Y = np.meshgrid(xs, ys)
    ax.plot_surface(X, Y, np.full_like(X, top), color="tan", alpha=0.25)
    ax2.fill_between([near, 0.65], [top - 0.02, top - 0.02], [top, top], color="tan", alpha=0.5, label="table")
    # FFS voxels (2 cm) above the table, target cut out
    if len(body_scene):
        v = np.unique(np.floor(body_scene / 0.02), axis=0) * 0.02 + 0.01
        v = v[(v[:, 2] > top + 0.008) & (v[:, 0] > 0.1) & (v[:, 0] < 0.8) & (np.abs(v[:, 1]) < 0.6)]
        ax.scatter(v[:, 0], v[:, 1], v[:, 2], s=4, c="grey", alpha=0.35, depthshade=False, label="FFS voxels")
        ax2.scatter(v[:, 0], v[:, 2], s=3, c="grey", alpha=0.3)
    ob = body_obj[np.random.default_rng(0).choice(len(body_obj), min(800, len(body_obj)), replace=False)]
    ax.scatter(ob[:, 0], ob[:, 1], ob[:, 2], s=2, c="tab:orange", depthshade=False, label="object")
    ax2.scatter(ob[:, 0], ob[:, 2], s=2, c="tab:orange")
    cols = {"approach": "tab:blue", "grasp": "tab:red", "lift": "tab:green"}
    legs = plan.get("legs") or {}

    def settled_q(q):
        # the arm settles below its command (droop model): draw where it will actually be
        return np.asarray(q, float) - gm.predict(q).dq

    for ph, q in legs.items():
        Pc = np.array([model.tcp_pose(qq)[:3, 3] for qq in q])
        Ps = np.array([model.tcp_pose(settled_q(qq))[:3, 3] for qq in q])
        ax.plot(Ps[:, 0], Ps[:, 1], Ps[:, 2], c=cols.get(ph, "k"), lw=2, label=f"TCP {ph} (settled)")
        ax2.plot(Ps[:, 0], Ps[:, 2], c=cols.get(ph, "k"), lw=2, label=f"TCP {ph} (settled)")
        ax2.plot(Pc[:, 0], Pc[:, 2], c=cols.get(ph, "k"), lw=1, ls="--", alpha=0.6)
    if plan.get("T_tcp") is not None:
        g = np.asarray(plan["T_tcp"])[:3, 3]
        ax.scatter([g[0]], [g[1]], [g[2]], marker="x", c="red", s=60, label="target TCP")
        ax2.scatter([g[0]], [g[2]], marker="x", c="red", s=60, label="target TCP")
    if legs.get("approach") is not None and len(legs["approach"]):
        S0, _ = skel(settled_q(legs["approach"][0]))
        ax.plot(S0[:, 0], S0[:, 1], S0[:, 2], c="k", alpha=0.25, lw=2, label="arm at start (home)")
    q_g = legs["grasp"][-1] if legs.get("grasp") is not None and len(legs["grasp"]) else None
    if q_g is not None:
        S, F = skel(settled_q(q_g))
        Sc, _ = skel(q_g)
        ax.plot(S[:, 0], S[:, 1], S[:, 2], "-o", c="k", ms=3, lw=2.5, label="arm at grasp (settled)")
        ax2.plot(S[:, 0], S[:, 2], "-o", c="k", ms=3, lw=2.5, label="arm at grasp (settled)")
        ax2.plot(Sc[:, 0], Sc[:, 2], "--", c="k", lw=1, alpha=0.5, label="commanded (droop-compensated)")
        for f in F:
            ax.scatter([f[0]], [f[1]], [f[2]], c="k", s=8)
    ax.set_xlim(-0.05, 0.6)
    ax.set_ylim(-0.35, 0.45)
    ax.set_zlim(0.15, 0.85)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.view_init(elev=22, azim=-128)
    ax.set_title("3D (body frame)", fontsize=9)
    ax2.set_xlim(-0.05, 0.6)
    ax2.set_ylim(0.15, 0.85)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x forward (m)")
    ax2.set_ylabel("z up (m)")
    ax2.set_title("side (x-z)", fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7, loc="upper right")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caps", default=",".join(CAPS))
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "img" / "grasp12")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from pipeline import obstacles as ob
    from pipeline.autonomy import AutonomyLoop, WorkspaceBox
    from pipeline.curobo_pick import CuroboPickExecutor, DryRunInner
    from pipeline.droop import BIMANUAL_URDF, ChainModel
    from pipeline.grasp_sampler import mask_points
    from pipeline.hand_eye import load_hand_eye
    from pipeline.object_height import seg_info_heights
    from pipeline.obstacles import load_T_body_cam
    from pipeline.perceive import StereoPerceiver, TABLE_SIGMA_M, segment_geometry
    from pipeline.safe_executor import SafeExecutor
    from pipeline.table_guard import StaticScene, TrajectoryGuard, workspace_zmin
    from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

    scene = StaticScene.load(ROOT / "config" / "static_scene.yaml")
    top = scene.table_top_z
    box = WorkspaceBox(zmin=max(WorkspaceBox().zmin, workspace_zmin(scene)))
    T = load_T_body_cam(None)
    model = ChainModel(BIMANUAL_URDF, arm="left")
    q_home = home_joints(model, DEFAULT_HOME_XYZ)
    guard = TrajectoryGuard(scene, "left", droop=True, log=lambda *_: None)
    logs: List[str] = []
    ex = CuroboPickExecutor(SafeExecutor(DryRunInner(q_home), scene, arm="left", log=lambda *_: None), scene,
                            arm="left", guard=guard, dry_run=True, log=logs.append, q_home=q_home)
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for run in [c for c in a.caps.split(",") if c]:
        import cv2

        L, R, depth, K, B, seg, labels, d = load(run)
        Zs = sgbm_depth(L, R, K, B)
        si = segment_geometry(depth, seg, K, T, {str(i + 1): lb for i, lb in enumerate(labels)})
        si = seg_info_heights(si, depth, seg, K, T, top, table_sigma_m=TABLE_SIGMA_M)
        drows = []
        for sid in [int(v) for v in np.unique(seg) if v > 0]:
            m = seg == sid
            core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            f, s_ = zstats(depth, core), zstats(Zs, core)
            h = si[str(sid)]["height_estimate"]
            r = {"run": run, "seg_id": sid, "label": labels[sid - 1] if sid - 1 < len(labels) else "",
                 "ffs_z_median_mm": f["median_mm"], "ffs_z_p10_mm": f["p10_mm"], "ffs_z_p90_mm": f["p90_mm"],
                 "sgbm_z_median_mm": None if s_ is None else s_["median_mm"],
                 "sgbm_z_p10_mm": None if s_ is None else s_["p10_mm"], "sgbm_z_p90_mm": None if s_ is None else s_["p90_mm"],
                 "sgbm_valid_share": None if s_ is None else round(s_["n"] / max(1, f["n"]), 3),
                 "ffs_minus_sgbm_mm": None if s_ is None else f["median_mm"] - s_["median_mm"],
                 "height_raw_mm": h.get("height_raw_m", float("nan")) * 1e3, "height_mm": h.get("height_m", float("nan")) * 1e3,
                 "height_floor": bool(h.get("known_height_floor"))}
            drows.append(r)
        # table ring check: FFS vs SGBM on the table around the objects (no object pixels)
        ring = (cv2.dilate((seg > 0).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & (seg == 0)
        tf, ts = zstats(depth, ring), zstats(Zs, ring)
        summary.setdefault(run, {})["table_ring"] = {"ffs_median_mm": tf["median_mm"],
                                                     "sgbm_median_mm": None if ts is None else ts["median_mm"]}
        rows += drows
        plans: Dict[str, Any] = {}
        persp = StereoPerceiver(T, box=box, capture_fn=lambda p, d=d: d, scene=scene, log=lambda *_: None)
        for lab, short in OBJECTS.items():
            if lab not in labels:
                continue
            loop = AutonomyLoop(perceive=persp, execute=ex, hand_eye=load_hand_eye(None), place=False, box=box,
                                log=lambda *_: None)
            cand, plan, info = loop.plan_only(lab)
            p = {"chosen": info.get("chosen"), "reason": info.get("reason")}
            if cand is not None:
                p.update(T_tcp=np.asarray(cand.T_base).tolist(), width_m=cand.width_m,
                         legs={k: v.q for k, v in ex.legs.items()})
            plans[lab] = p
            sid = labels.index(lab) + 1
            body = mask_points(depth, seg == sid, K, T)[0]
            pts = ob.backproject_body(depth, K, T)
            keep = np.ones(len(pts), bool)
            if len(body):
                from scipy.spatial import cKDTree

                dd, _ = cKDTree(body).query(pts, distance_upper_bound=0.02)
                keep = ~np.isfinite(dd)
            ch = p.get("chosen") or {}
            title = (f"{run}  {lab}: " + (f"{ch.get('source')} grasp, TCP {ch.get('tcp_xyz')}, width {ch.get('width_mm')} mm, "
                                         f"MotionGen {ch.get('plan_ms')} ms, guards ok" if cand is not None
                                         else f"no plan: {p['reason']}"))
            draw_arm(model, ex.gm, p, body, pts[keep], top, title, a.out / f"{run}_{short}_arm.png")
            summary[run][lab] = {k: v for k, v in p.items() if k not in ("legs", "T_tcp")}
            if cand is not None:
                summary[run][lab]["guards"] = {k: v.guard for k, v in ex.legs.items()}
        draw_overlay(L, seg, labels, drows, plans, K, T, a.out / f"{run}_overlay.png")
        print(run, {lab: (v.get("chosen") or {}).get("tcp_xyz") for lab, v in plans.items()}, flush=True)
    ex.close()
    cols = list(rows[0].keys())
    with (ROOT / "docs" / "grasp_pose_depth_brushremote.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    (ROOT / "docs" / "grasp_pose_depth_brushremote.json").write_text(
        json.dumps({"rows": rows, "per_capture": summary, "selection_log": logs}, indent=1, default=float))
    for r in rows:
        print(r["run"][-6:], r["label"], {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()
                                           if k not in ("run", "label", "seg_id")})
    print({k: v["table_ring"] for k, v in summary.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
