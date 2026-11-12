#!/usr/bin/env python3
"""Grasp sources (Contact-GraspNet, analytic sampler, GraspGen-X PyTorch/TensorRT) and
FoundationPose (PyTorch/TensorRT): timing, grasp quality without motion, pose checks.

Inputs per capture: the SAM 3.1 (TensorRT) masks and FFS (TensorRT) depth of the last
report (``<run>/trt_compare/{sam31_trt.npz, ffs_trt_depth.npy}``), or, for captures taken
through the new default path, ``sam2/segmap.npy`` + ``depth.npy``. Steps (``--all`` runs
them in order, each model in its own process, one at a time):

  prep     scene npz (FFS depth + SAM 3.1 segmap + rectified K) for Contact-GraspNet
  cgn      Contact-GraspNet, TF 2.15 venv, model loaded once (scripts/cgn_bench_tf215.py)
  grasps   analytic sampler, GraspGen-X PyTorch, GraspGen-X TensorRT: per-frame timing, grasps
  e2e      SAM 3.1 TRT -> FFS TRT -> grasps, per frame, persistent workers
  pose     FoundationPose register/track, PyTorch and TensorRT, remote captures
  analyse  quality metrics -> docs/grasp_pose_*.{csv,json}

  python3 scripts/bench_grasp_pose.py --all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

G = Path.home() / "Projects/Work/grasp-candidates"
GSM_PY = ROOT / "Grounded-SAM-2" / ".venv" / "bin" / "python"
CGN_PY = G / ".venv-cgn" / "bin" / "python"
CGN_COPY = G / "contact_graspnet_tf215"
RUNS = ROOT / "outputs" / "grasp_runs"
DOCS = ROOT / "docs"
TMP = Path(os.environ.get("TMPDIR", G / "tmp"))

PREV = ["20261105_020554", "20261101_075536", "20261109_065510", "20261109_065539", "20261109_065558",
        "20261109_065617", "20261109_065656", "20261109_065714", "20261109_065731", "20261109_070119",
        "20261109_070139", "20261109_072823", "20261109_073304", "20261109_073328", "20261109_073350",
        "20261109_090556", "20261109_090617", "20261109_090638"]
FRESH = ["20261110_055219", "20261110_055301", "20261110_055341"]
CAPS = PREV + FRESH
# rerun overrides (tableup, 2026-11-10): capture list, output suffix, explicit table height
if os.environ.get("BENCH_CAPS"):
    CAPS = [c.strip() for c in os.environ["BENCH_CAPS"].split(",") if c.strip()]
    FRESH = list(CAPS)
TAG = os.environ.get("BENCH_TAG", "")
TABLE_TOP = float(os.environ["BENCH_TABLE_TOP"]) if os.environ.get("BENCH_TABLE_TOP") else None
REMOTE_RUNS = {"20261105_020554": 1, "20261101_075536": 1}  # capture -> seg id of the remote
REMOTE_LONG_YAW_DEG = -88.0
CGN_TCP_DEPTH = 0.1034  # Contact-GraspNet gripper base -> contact centre
JAW_MAX = 0.084
METHODS = ["cgn", "analytic", "graspgenx_pytorch", "graspgenx_trt", "hybrid"]


def _stats(v):
    v = [x for x in v if x is not None and x == x]
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v),
            "std": statistics.stdev(v) if len(v) > 1 else 0.0, "min": min(v), "max": max(v)} if v else {"n": 0}


def load_capture(run: str):
    import cv2

    from pipeline import calib as calib_mod

    d = RUNS / run
    P = json.loads((d / "params.json").read_text())
    K = calib_mod.get_rectified_K(P)
    L = cv2.imread(str(d / "left.png"))
    tc = d / "trt_compare"
    if (tc / "sam31_trt.npz").exists():
        z = np.load(tc / "sam31_trt.npz", allow_pickle=True)
        shp = tuple(int(v) for v in z["shape"])
        masks = (np.unpackbits(z["masks"])[: int(np.prod(shp))].reshape(shp).astype(bool) if shp[0]
                 else np.zeros(shp, bool))
        labels = [str(x) for x in z["labels"]]
        depth = np.load(tc / "ffs_trt_depth.npy").astype(np.float64)
    else:
        seg = np.load(d / "sam2" / "segmap.npy")
        ids = [int(v) for v in np.unique(seg) if v > 0]
        masks = np.stack([seg == i for i in ids]) if ids else np.zeros((0, *seg.shape), bool)
        labels = json.loads((d / "meta.json").read_text()).get("labels", [])
        depth = np.load(d / "depth.npy").astype(np.float64)
    return L, depth, K, masks, labels, P


# ---------------------------------------------------------------- steps
def step_prep() -> None:
    from pipeline.export_cgn import export_scene_npy

    for run in CAPS:
        L, depth, K, masks, labels, _ = load_capture(run)
        seg = np.zeros(depth.shape, np.int32)
        for i, m in enumerate(masks):
            seg[m] = i + 1
        out = RUNS / run / "grasp_compare"
        out.mkdir(exist_ok=True)
        export_scene_npy(out / "scene_ffs_sam31.npz", depth=depth.astype(np.float32), K=K, segmap=seg, rgb_bgr=L)
    print("prep done")


def step_cgn(warmup: int, repeats: int) -> None:
    scenes = [str(RUNS / r / "grasp_compare" / "scene_ffs_sam31.npz") for r in CAPS]
    out = TMP / f"bench_cgn{TAG}.json"
    # CUDA_LAUNCH_BLOCKING=1: the rebuilt PointNet2 ops abort TF ("Unexpected Event status: 1")
    # on multi-object scenes with asynchronous launches; synchronous launches avoid it
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", PYOPENGL_PLATFORM="egl", TMPDIR=str(TMP), CUDA_LAUNCH_BLOCKING="1")
    subprocess.run([str(CGN_PY), str(ROOT / "scripts" / "cgn_bench_tf215.py"), "--cgn_root", str(CGN_COPY),
                    "--scenes", *scenes, "--out", str(out), "--warmup", str(warmup), "--repeats", str(repeats)],
                   cwd=str(CGN_COPY), env=env, check=True)
    res = json.loads(out.read_text())
    for run, s in zip(CAPS, scenes):
        segs = res["scenes"].get(s, {})
        payload = {"segments": {}}
        for k, v in segs.items():
            T = np.asarray(v["grasps"], dtype=np.float64).reshape(-1, 4, 4)
            # base -> contact centre so all methods share the TCP-centred convention
            T = T @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, CGN_TCP_DEPTH], [0, 0, 0, 1]], float)
            payload["segments"][str(int(float(k)))] = {"grasps": T.tolist(), "scores": v["scores"], "source": "cgn"}
        (RUNS / run / "grasp_compare" / "cgn.json").write_text(json.dumps(payload))
    rows = [{"method": "cgn", "run": Path(r["scene"]).parents[1].name, "phase": "timed", "rep": r["rep"],
             "grasp_ms": r["total_ms"], "inference_ms": r["inference_ms"], "pointcloud_ms": r["pointcloud_ms"]}
            for r in res["rows"]]
    rows += [{"method": "cgn", "run": CAPS[0], "phase": "warmup", "rep": i, "grasp_ms": w["total_ms"]}
             for i, w in enumerate(res["warmup"])]
    (TMP / f"bench_rows_cgn{TAG}.json").write_text(json.dumps({"rows": rows, "peak_mib": res.get("peak_mib"),
                                                          "thresholds": res["thresholds"]}))
    print("cgn done")


def step_grasps(warmup: int, repeats: int) -> None:
    from pipeline.grasp_sampler import load_T_body_cam, sample_mask_analytic, sample_mask_graspgenx, to_cgn_json
    from pipeline.graspgen import GraspGenX

    T = load_T_body_cam()
    caps = {r: load_capture(r) for r in CAPS}
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.grasp_select import cam_grasp_to_base
    from pipeline.table_guard import StaticScene, check_target

    gms = {arm: GravityModel(model=ChainModel(BIMANUAL_URDF, arm=arm)) for arm in ("left", "right")}
    top = TABLE_TOP if TABLE_TOP is not None else 0.224
    hscene = StaticScene.from_dict({"table": {"top_z": top, "x_near": 0.10, "x_far": 1.2, "y_min": -0.8,
                                              "y_max": 0.8, "measured": True}})
    hybrid_choice: Dict[str, Dict[str, str]] = {}

    def analytic_reachable(cands, k=10) -> bool:
        """Any of the top-k analytic poses passes check_target and has a droop-compensated IK solution."""
        for c in cands[:k]:
            Tb = cam_grasp_to_base(c.T_cam, T)
            if not check_target(hscene, Tb).ok:
                continue
            try:
                q, _ = gms["left" if Tb[1, 3] >= 0 else "right"].compensate(Tb, orient=True)
            except Exception:  # noqa: BLE001
                q = None
            if q is not None:
                return True
        return False

    for method in ("analytic", "graspgenx_pytorch", "graspgenx_trt", "hybrid"):
        client = None
        if method == "hybrid":
            client = GraspGenX(runtime="trt")
            extra[method] = {"runtime": f"analytic + graspgenx[{client.runtime}] fallback", "table_top_z": top}
        if method.startswith("graspgenx"):
            t = time.time()
            client = GraspGenX(runtime=method.split("_")[1])
            extra[method] = {"startup_s": time.time() - t, "runtime": client.runtime}
            assert client.runtime == method.split("_")[1], (method, client.runtime)

        def one(run, phase, rep):
            L, depth, K, masks, labels, _ = caps[run]
            payload = {"segments": {}}
            t0 = time.perf_counter()
            per_obj = []
            for i, m in enumerate(masks):
                ts = time.perf_counter()
                if method == "analytic":
                    c = sample_mask_analytic(depth, m, K, T)
                elif method == "hybrid":
                    c = sample_mask_analytic(depth, m, K, T)
                    used = "analytic"
                    if not c or not analytic_reachable(c):
                        c = sample_mask_graspgenx(depth, m, K, T, client=client)
                        used = "graspgenx_trt"
                    if phase == "timed" and rep == 0:
                        hybrid_choice.setdefault(run, {})[str(i + 1)] = used
                else:
                    c = sample_mask_graspgenx(depth, m, K, T, client=client)
                per_obj.append((time.perf_counter() - ts) * 1e3)
                if c:
                    payload["segments"][str(i + 1)] = to_cgn_json(c, seg_id=str(i + 1), label=labels[i] if i < len(labels) else "")["segments"][str(i + 1)]
            rows.append({"method": method, "run": run, "phase": phase, "rep": rep,
                         "grasp_ms": (time.perf_counter() - t0) * 1e3, "n_objects": len(masks),
                         "per_object_ms_mean": float(np.mean(per_obj)) if per_obj else None})
            if phase == "timed" and rep == 0:
                (RUNS / run / "grasp_compare" / f"{method}.json").write_text(json.dumps(payload))

        for i in range(warmup):
            one(CAPS[0], "warmup", i)
        for rep in range(repeats):
            for r in CAPS:
                one(r, "timed", rep)
        if client is not None:
            extra[method]["peak_mib"] = client.peak_mib
            client.close()
    (TMP / f"bench_rows_grasps{TAG}.json").write_text(json.dumps({"rows": rows, "extra": extra,
                                                                 "hybrid_choice": hybrid_choice}))
    print("grasps done")


def step_e2e(warmup: int, repeats: int) -> None:
    """Per frame: SAM 3.1 TRT -> FFS TRT -> grasps (all masks). Workers persistent."""
    import cv2

    from pipeline.grasp_sampler import load_T_body_cam, sample_mask_analytic, sample_mask_graspgenx
    from pipeline.graspgen import GraspGenX
    from pipeline.segment import Sam31Segmenter
    from pipeline.stereo_depth import FFSDepth
    import bench_perception as BP

    T = load_T_body_cam()
    prompts = {}
    for r in CAPS:
        meta = json.loads((RUNS / r / "meta.json").read_text())
        sc = BP.CAPTURES.get(r)
        prompts[r] = BP.SCENES[sc]["prompt"] if sc in BP.SCENES else meta.get("prompt", "red flower.")
    frames = {r: (cv2.imread(str(RUNS / r / "left.png")), cv2.imread(str(RUNS / r / "right.png")),
                  json.loads((RUNS / r / "params.json").read_text())) for r in CAPS}
    seg = Sam31Segmenter(runtime="trt")
    ffs = FFSDepth(runtime="trt")
    rows = []
    for method in ("analytic", "graspgenx_trt", "graspgenx_pytorch"):
        client = GraspGenX(runtime=method.split("_")[1]) if method.startswith("graspgenx") else None

        def one(run, phase, rep):
            from pipeline import calib as calib_mod

            Lb, Rb, P = frames[run]
            K = calib_mod.get_rectified_K(P)
            t0 = time.perf_counter()
            segmap, labels, _, masks, _ = seg.run(Lb, prompts[run])
            t1 = time.perf_counter()
            depth, _ = ffs.depth(Lb, Rb, P)
            t2 = time.perf_counter()
            n = 0
            for m in np.asarray(masks, bool).reshape(-1, *Lb.shape[:2]):
                c = (sample_mask_analytic(depth, m, K, T) if client is None
                     else sample_mask_graspgenx(depth, m, K, T, client=client))
                n += len(c)
            t3 = time.perf_counter()
            rows.append({"method": method, "run": run, "phase": phase, "rep": rep, "segment_ms": (t1 - t0) * 1e3,
                         "depth_ms": (t2 - t1) * 1e3, "grasp_ms": (t3 - t2) * 1e3, "e2e_ms": (t3 - t0) * 1e3,
                         "n_masks": len(labels), "n_grasps": n})

        for i in range(warmup):
            one(CAPS[0], "warmup", i)
        for rep in range(repeats):
            for r in CAPS:
                one(r, "timed", rep)
        if client is not None:
            client.close()
    seg.close()
    ffs.close()
    (TMP / f"bench_rows_e2e{TAG}.json").write_text(json.dumps({"rows": rows}))
    print("e2e done")


def step_pose(warmup: int, repeats: int) -> None:
    import cv2

    from pipeline import calib as calib_mod
    from pipeline.grasp_sampler import load_T_body_cam
    from pipeline.pose import FoundationPoseTracker

    T = load_T_body_cam()
    out = {"rows": [], "poses": {}}
    for rt in ("pytorch", "trt"):
        fp = FoundationPoseTracker("remote", runtime=rt)
        assert fp.runtime == rt
        for run, sid in REMOTE_RUNS.items():
            d = RUNS / run
            L = cv2.imread(str(d / "left.png"))
            _, depth, K, masks, labels, _ = load_capture(run)
            m = masks[sid - 1]
            for i in range(warmup + repeats * 3):
                Tc = fp.register(L, depth, m, K)
                out["rows"].append({"runtime": rt, "run": run, "phase": "warmup" if i < warmup else "timed",
                                    "op": "register", "ms": fp.last_ms})
            out["poses"][f"{rt}|{run}"] = Tc.tolist()
            for i in range(warmup + repeats * 15):
                fp.track(L, depth, K)
                out["rows"].append({"runtime": rt, "run": run, "phase": "warmup" if i < warmup else "timed",
                                    "op": "track", "ms": fp.last_ms})
        out[f"peak_mib_{rt}"] = fp.peak_mib
        fp.close()
    (TMP / f"bench_rows_pose{TAG}.json").write_text(json.dumps(out))
    print("pose done")


# ---------------------------------------------------------------- analysis
def finger_collision_points(T_tcp_body: np.ndarray, width: float, pts_body: np.ndarray) -> int:
    """Scene points inside the two OpenArm finger boxes or the palm, TCP frame (+Y closing)."""
    R, t = T_tcp_body[:3, :3], T_tcp_body[:3, 3]
    q = (pts_body - t) @ R  # into TCP frame
    open_half = min(JAW_MAX, width + 0.010) / 2
    x_ok = np.abs(q[:, 0]) <= 0.0305
    z_fing = (q[:, 2] >= 0.0156 - 0.090) & (q[:, 2] <= 0.1005 - 0.090)
    in_f = x_ok & z_fing & (np.abs(q[:, 1]) >= open_half) & (np.abs(q[:, 1]) <= open_half + 0.033)
    in_palm = (np.abs(q[:, 0]) <= 0.0285) & (np.abs(q[:, 1]) <= 0.084) & (q[:, 2] >= -0.090) & (q[:, 2] <= -0.064)
    return int(in_f.sum() + in_palm.sum())


def analyse(caps=None) -> None:
    import cv2

    from pipeline.autonomy import DEFAULT_WORKSPACE, WorkspaceBox
    from pipeline.perceive import raise_thin_grasps, segment_geometry
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.grasp_sampler import load_T_body_cam, mask_points
    from pipeline.grasp_select import cam_grasp_to_base
    from pipeline.table_guard import StaticScene, check_target, fit_table
    from pipeline import obstacles as ob

    T = load_T_body_cam()
    gms = {arm: GravityModel(model=ChainModel(BIMANUAL_URDF, arm=arm)) for arm in ("left", "right")}
    rows: List[Dict[str, Any]] = []
    for run in (caps or CAPS):
        t_run = time.time()
        L, depth, K, masks, labels, _ = load_capture(run)
        pts = ob.backproject_body(depth, K, T)
        pts = pts[ob.workspace_mask(pts, ob.WORKSPACE)]
        cen, _ = ob.voxel_downsample(pts, ob.VOXEL_M)
        tf_ = None
        for ref in (0.224, 0.250, 0.212):
            tf_ = fit_table(cen, ref)
            if tf_ is not None:
                break
        top = tf_.top_z if tf_ is not None else 0.224
        if TABLE_TOP is not None:
            top = TABLE_TOP  # explicit (camera-plane fit at x 0.25-0.30 m), config/static_scene.yaml untouched
        scene = StaticScene.from_dict({"table": {"top_z": top, "x_near": 0.10, "x_far": 1.2, "y_min": -0.8,
                                                 "y_max": 0.8, "measured": True}})
        seg = np.zeros(depth.shape, np.int32)
        for i, m in enumerate(masks):
            seg[m] = i + 1
        seg_info = segment_geometry(depth, seg, K, T, {str(i + 1): (labels[i] if i < len(labels) else "")
                                                      for i in range(len(masks))})
        wide = WorkspaceBox(xmin=0.05, xmax=0.90, ymin=-0.70, ymax=0.70, zmin=top, zmax=0.70)
        pipe_kept: Dict[str, Dict[str, int]] = {}
        for method in METHODS:
            f = RUNS / run / "grasp_compare" / f"{method}.json"
            if f.exists():
                gj = json.loads(f.read_text())
                for bname, box in (("default", DEFAULT_WORKSPACE), ("wide", wide)):
                    try:
                        kept, _rej = raise_thin_grasps(gj, T, box, seg_info, top, scene=scene)
                    except Exception:  # noqa: BLE001
                        kept = []
                    for c in kept:
                        pipe_kept.setdefault(f"{method}|{bname}", {}).setdefault(str(c.seg_id), 0)
                        pipe_kept[f"{method}|{bname}"][str(c.seg_id)] += 1
        env_cache: Dict[int, np.ndarray] = {}
        for method in METHODS:
            f = RUNS / run / "grasp_compare" / f"{method}.json"
            if not f.exists():
                continue
            segs = json.loads(f.read_text())["segments"]
            for i, m in enumerate(masks):
                lab = labels[i] if i < len(labels) else ""
                body, _, _ = mask_points(depth, m, K, T)
                if len(body) < 20:
                    continue
                xy = body[:, :2] - body[:, :2].mean(0)
                ev, evec = np.linalg.eigh(np.cov(xy.T))
                proj = xy @ evec
                obj_minor = float(np.percentile(proj[:, 0], 99) - np.percentile(proj[:, 0], 1))
                p = segs.get(str(i + 1), {})
                Ts = [np.asarray(t, float) for t in p.get("grasps", [])]
                widths = p.get("widths") or []
                rec = {"run": run, "capture": "fresh" if run in FRESH else "recorded" if run in REMOTE_RUNS else "live",
                       "method": method, "object_id": i + 1, "label": lab, "n_grasps": len(Ts),
                       "object_minor_mm": obj_minor * 1e3, "table_top_mm": top * 1e3}
                if not Ts:
                    rows.append(rec)
                    continue
                Tb = [cam_grasp_to_base(t, T) for t in Ts]
                if i not in env_cache:
                    md = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                    e_, _, _ = mask_points(depth, ~md & np.isfinite(depth) & (depth > 0), K, T, stride=3)
                    env_cache[i] = e_[ob.workspace_mask(e_, ob.WORKSPACE)]
                env_pts = env_cache[i]
                guard = [check_target(scene, t).ok for t in Tb]
                B_ = DEFAULT_WORKSPACE
                ws = [bool(B_.xmin <= t[0, 3] <= B_.xmax and B_.ymin <= t[1, 3] <= B_.ymax and B_.zmin <= t[2, 3] <= B_.zmax)
                      for t in Tb]
                ww = [w for w in widths if w is not None]
                coll = [finger_collision_points(t, (widths[k] if k < len(widths) and widths[k] else obj_minor), env_pts)
                        for k, t in enumerate(Tb[:20])]
                # reachability + droop compensation on the top 10 guard-passing grasps
                reach, tried = 0, 0
                for k, t in enumerate(Tb):
                    if tried >= 10:
                        break
                    tried += 1
                    arm = "left" if t[1, 3] >= 0 else "right"
                    try:
                        q, _info = gms[arm].compensate(t, orient=True)
                    except Exception:  # noqa: BLE001
                        q = None
                    reach += int(q is not None)
                nk_d = pipe_kept.get(f"{method}|default", {}).get(str(i + 1), 0)
                nk_w = pipe_kept.get(f"{method}|wide", {}).get(str(i + 1), 0)
                rec.update({"raw_check_target_share": float(np.mean(guard)),
                            "pipeline_kept_default_box": nk_d, "pipeline_kept_wide_box": nk_w,
                            "pipeline_kept_wide_share": nk_w / len(Ts),
                            "workspace_share": float(np.mean(ws)),
                            "width_median_mm": float(np.median(ww)) * 1e3 if ww else None,
                            "width_minus_object_median_mm": float(np.median(np.asarray(ww) - obj_minor)) * 1e3 if ww else None,
                            "width_over_jaw_share": float(np.mean(np.asarray(ww) > JAW_MAX)) if ww else None,
                            "collision_free_share_top20": float(np.mean([c <= 20 for c in coll])),
                            "reachable_droop_top10": f"{reach}/{tried}", "reachable_share_top10": reach / tried if tried else None})
                if run in REMOTE_RUNS and i + 1 == REMOTE_RUNS[run]:
                    short = np.radians(REMOTE_LONG_YAW_DEG + 90.0)
                    dev = []
                    for t in Tb:
                        jy = t[:3, 1]  # OpenArm jaw (closing) axis = TCP +Y
                        a = np.degrees(np.arctan2(jy[1], jy[0]))
                        dev.append(abs(((a - np.degrees(short)) + 90) % 180 - 90))
                    rec["jaw_vs_short_axis_median_deg"] = float(np.median(dev))
                    rec["jaw_within_15deg_share"] = float(np.mean(np.asarray(dev) <= 15))
                rows.append(rec)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "capture", "method", "object_id", "label"), k))
    with (DOCS / f"grasp_pose_quality{TAG}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})
    # timing
    timing: Dict[str, Any] = {"captures": CAPS, "fresh": FRESH}
    allrows = []
    for part in ("cgn", "grasps", "e2e", "pose"):
        f = TMP / f"bench_rows_{part}{TAG}.json"
        if f.exists():
            d = json.loads(f.read_text())
            timing[part] = d
            allrows += [dict(r, part=part) for r in d["rows"]]
    stats: Dict[str, Any] = {}
    for part in ("cgn", "grasps", "e2e"):
        for r in timing.get(part, {}).get("rows", []):
            pass
        rs = [r for r in timing.get(part, {}).get("rows", []) if r.get("phase") == "timed"]
        for m in sorted({r["method"] for r in rs}):
            sel = [r for r in rs if r["method"] == m]
            keys = [k for k in sel[0] if k.endswith("_ms")]
            stats[f"{part}:{m}"] = {k: _stats([r.get(k) for r in sel]) for k in keys}
    if "pose" in timing:
        for rt in ("pytorch", "trt"):
            for op in ("register", "track"):
                sel = [r["ms"] for r in timing["pose"]["rows"] if r["runtime"] == rt and r["op"] == op and r["phase"] == "timed"]
                stats[f"pose:{rt}:{op}"] = _stats(sel)
    timing["stats"] = stats
    (DOCS / f"grasp_pose_timing{TAG}.json").write_text(json.dumps(timing, indent=1, default=float))
    keys = sorted({k for r in allrows for k in r})
    with (DOCS / f"grasp_pose_timing{TAG}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in allrows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("analysis written")


def pose_checks() -> None:
    """FoundationPose remote poses vs references that do not come from FoundationPose."""
    import cv2

    from pipeline.grasp_sampler import load_T_body_cam
    from pipeline.mask_depth import camera_points, local_plane

    T = load_T_body_cam()
    d = json.loads((TMP / f"bench_rows_pose{TAG}.json").read_text())
    L_, W_, H_ = 0.114, 0.034, 0.011
    corners = np.array([[sx * L_ / 2, sy * W_ / 2, sz * H_ / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    out = {}
    for key, Tc in d["poses"].items():
        rt, run = key.split("|")
        Tc = np.asarray(Tc, float)
        _, depth, K, masks, labels, _ = load_capture(run)
        m = masks[REMOTE_RUNS[run] - 1]
        # 1) silhouette IoU: projected box hull vs the SAM 3.1 mask
        pc = corners @ Tc[:3, :3].T + Tc[:3, 3]
        uv = (pc[:, :2] / pc[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        sil = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(sil, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
        iou = float((sil.astype(bool) & m).sum() / max((sil.astype(bool) | m).sum(), 1))
        # 2) bottom face vs local support plane (ring around the mask, camera frame)
        C = camera_points(depth, K)
        m8 = m.astype(np.uint8)
        ring = (cv2.dilate(m8, np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(m8, np.ones((9, 9), np.uint8)) > 0)
        lp = local_plane(C[ring])
        z_axis = Tc[:3, 2]
        h_centre = float(lp["n"] @ Tc[:3, 3] + lp["d"]) if lp else None
        tilt = float(np.degrees(np.arccos(abs(z_axis @ lp["n"])))) if lp else None
        # 3) long axis yaw in the body frame vs the known -88 deg
        Tb = T @ Tc
        lx = Tb[:3, 0]
        yaw = float(np.degrees(np.arctan2(lx[1], lx[0])))
        dyaw = abs(((yaw - REMOTE_LONG_YAW_DEG) + 90) % 180 - 90)
        out[key] = {"silhouette_iou_vs_sam31_mask": iou,
                    "centre_height_above_support_mm": None if h_centre is None else h_centre * 1e3,
                    "bottom_face_vs_support_mm": None if h_centre is None else (h_centre - H_ / 2) * 1e3,
                    "thin_axis_tilt_from_support_normal_deg": tilt, "long_axis_yaw_body_deg": yaw,
                    "long_axis_yaw_error_deg": dyaw, "centre_cam_mm": (Tc[:3, 3] * 1e3).tolist(),
                    "centre_body_mm": (Tb[:3, 3] * 1e3).tolist()}
    keys = list(out)
    for run in REMOTE_RUNS:
        a, b = out.get(f"pytorch|{run}"), out.get(f"trt|{run}")
        if a and b:
            out[f"trt_minus_pytorch|{run}"] = {"centre_mm": float(np.linalg.norm(np.subtract(a["centre_cam_mm"], b["centre_cam_mm"])))}
    (DOCS / f"grasp_pose_posecheck{TAG}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=("prep", "cgn", "grasps", "e2e", "pose", "analyse", "posecheck"))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    steps = ["prep", "cgn", "grasps", "e2e", "pose", "analyse", "posecheck"] if a.all else [a.step]
    for s in steps:
        print(f"== {s}", flush=True)
        if s == "cgn":
            step_cgn(a.warmup, a.repeats)
            continue
        if a.all:  # every other step in a fresh perception-venv process (one model set resident)
            subprocess.run([str(GSM_PY), str(Path(__file__).resolve()), "--step", s, "--warmup", str(a.warmup),
                            "--repeats", str(a.repeats)], cwd=str(ROOT), check=True)
            continue
        {"prep": step_prep, "analyse": analyse, "posecheck": pose_checks}.get(s, lambda: None)() if s in ("prep", "analyse", "posecheck") else \
            {"grasps": step_grasps, "e2e": step_e2e, "pose": step_pose}[s](a.warmup, a.repeats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
