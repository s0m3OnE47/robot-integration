#!/usr/bin/env python3
"""Grasp benchmark on fresh captures with cuRobo reach/collision/planning (report §11).

Perception only: nothing here commands the robot. cuRobo plans, it never executes.

Steps (run in order; each writes raw rows under grasp-candidates/tmp/bench11/ and the
analysis writes docs/grasp_pose_*_brush.*):

  geometry   table plane (camera + body frame), hand-eye cross-check, target object size/reach
  grasps     grasp-only timing + candidates: analytic, GraspGen-X PyTorch / TensorRT
  cgn        Contact-GraspNet (TF 2.15 env), same captures
  e2e        capture -> SAM 3.1 TRT -> FFS TRT -> grasps, per method
  reach      guard chain -> cuRobo batched IK + collision -> droop compensation -> MotionGen,
             old DLS/droop IK on a sample for agreement + time; hybrid (analytic -> GraspGen-X)
  pose       FoundationPose on the target (approximate primitive mesh, labelled)
  vram       peak VRAM per loading scenario
  analyse    CSV/JSON + medians

  Grounded-SAM-2/.venv/bin/python scripts/bench_grasp_curobo.py --step geometry
  BENCH11_CAPS=20261112_120645,... BENCH11_TABLE_TOP=0.25 ... --step reach

The table height used is the median of this script's own camera fits (``geometry``), passed
explicitly; config/static_scene.yaml is read, never written.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RUNS = ROOT / "outputs" / "grasp_runs"
DOCS = ROOT / "docs"
TMP = Path(os.environ.get("BENCH11_TMP", Path.home() / "Projects/Work/grasp-candidates/tmp/bench11"))
CAPS = [c.strip() for c in os.environ.get(
    "BENCH11_CAPS", "20261112_120645,20261112_120708,20261112_120730,20261112_120754").split(",") if c.strip()]
TAG = os.environ.get("BENCH11_TAG", "_brush")
PROMPT = os.environ.get("BENCH11_PROMPT", "brush.")
CONFIG_TOP = float(os.environ.get("BENCH11_CONFIG_TOP", 0.2385))  # config/static_scene.yaml table.top_z (read, not edited)
JAW_MAX = 0.084      # mechanical gap (URDF finger limits); grasps are accepted to 0.080
ENVELOPE_XMAX = 0.34  # autonomy.WorkspaceBox.xmax


def table_top() -> float:
    v = os.environ.get("BENCH11_TABLE_TOP")
    if v:
        return float(v)
    f = TMP / f"geometry{TAG}.json"
    if f.exists():
        return float(json.loads(f.read_text())["table"]["top_z_median_m"])
    return CONFIG_TOP


def load_capture(run: str):
    import cv2

    from pipeline import calib as calib_mod

    d = RUNS / run
    P = json.loads((d / "params.json").read_text())
    K = calib_mod.get_rectified_K(P)
    L = cv2.imread(str(d / "left.png"))
    seg = np.load(d / "sam2" / "segmap.npy")
    ids = [int(v) for v in np.unique(seg) if v > 0]
    masks = np.stack([seg == i for i in ids]) if ids else np.zeros((0, *seg.shape), bool)
    labels = json.loads((d / "meta.json").read_text()).get("labels", [])
    depth = np.load(d / "depth.npy").astype(np.float64)
    return L, depth, K, masks, labels, P


def _stats(v: List[float]) -> Dict[str, Any]:
    v = [float(x) for x in v if x == x]
    if not v:
        return {"n": 0}
    return {"n": len(v), "median": statistics.median(v), "mean": statistics.fmean(v),
            "std": statistics.pstdev(v) if len(v) > 1 else 0.0, "min": min(v), "max": max(v)}


# ------------------------------------------------------------------ geometry
def _ransac_plane(P: np.ndarray, iters: int = 400, tol: float = 0.006, seed: int = 0):
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = -n @ a
        k = int((np.abs(P @ n + d) < tol).sum())
        if k > best_n:
            best, best_n = (n, d), k
    n, d = best
    inl = P[np.abs(P @ n + d) < tol]
    c = inl.mean(0)
    _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
    n = vt[2] / np.linalg.norm(vt[2])
    d = -n @ c
    if d < 0:
        n, d = -n, -d
    res = inl @ n + d
    return n, float(d), inl, float(np.sqrt(np.mean(res ** 2)))


def urdf_T_body_left_camera() -> np.ndarray:
    """body -> left_camera from pipeline/model/openarm_v10_bimanual.urdf (the CAD mount chain)."""
    import xml.etree.ElementTree as ET

    from pipeline.obstacles import rpy_to_R

    r = ET.parse(ROOT / "pipeline" / "model" / "openarm_v10_bimanual.urdf").getroot()
    J = {j.find("child").get("link"): j for j in r.findall("joint")}
    T = np.eye(4)
    chain = []
    link = "left_camera"
    while link in J and link != "openarm_body_link0":
        j = J[link]
        o = j.find("origin")
        Tj = np.eye(4)
        Tj[:3, :3] = rpy_to_R([float(v) for v in o.get("rpy").split()])
        Tj[:3, 3] = [float(v) for v in o.get("xyz").split()]
        chain.append(Tj)
        link = j.find("parent").get("link")
    for Tj in reversed(chain):
        T = T @ Tj
    return T


def step_geometry() -> Dict[str, Any]:
    from pipeline.grasp_sampler import mask_points
    from pipeline.mask_depth import camera_points
    from pipeline.obstacles import load_T_body_cam
    from pipeline.table_guard import estimate_table_from_run

    T = load_T_body_cam()
    out: Dict[str, Any] = {"captures": CAPS, "config_top_z": CONFIG_TOP, "per_capture": {}}
    tops, dists = [], []
    for run in CAPS:
        L, depth, K, masks, labels, _ = load_capture(run)
        C = camera_points(depth, K).reshape(-1, 3)
        valid = np.isfinite(C).all(1) & (C[:, 2] > 0.2) & (C[:, 2] < 1.5)
        objm = masks.any(0).reshape(-1) if len(masks) else np.zeros(len(C), bool)
        P = C[valid & ~objm]
        P = P[np.random.default_rng(0).choice(len(P), min(40000, len(P)), replace=False)]
        Pb = P @ T[:3, :3].T + T[:3, 3]
        # the table is the plane the object stands on: fit within a 25 cm-wide body-x band
        # around the object, so the floor and the door are not candidates
        rec: Dict[str, Any] = {"labels": labels}
        objs = []
        for i, m in enumerate(masks):
            body, _, _ = mask_points(depth, m, K, T)
            if len(body) < 40:
                continue
            c = body.mean(0)
            # length / width in the table plane (PCA on x, y), height above the table later
            xy = body[:, :2] - c[:2]
            ev, evec = np.linalg.eigh(np.cov(xy.T))
            ax = evec[:, 1]
            u, v = xy @ ax, xy @ evec[:, 0]
            # width profile along the length: 10 bins, robust width per bin
            bins = np.linspace(u.min(), u.max(), 11)
            prof = []
            for a, b in zip(bins[:-1], bins[1:]):
                s = (u >= a) & (u < b)
                prof.append(float(np.percentile(v[s], 97) - np.percentile(v[s], 3)) if s.sum() >= 15 else float("nan"))
            objs.append({"index": i + 1, "label": labels[i] if i < len(labels) else "", "n_points": int(len(body)),
                         "centroid_body_m": [round(float(x), 4) for x in c],
                         "x_range_m": [round(float(body[:, 0].min()), 4), round(float(body[:, 0].max()), 4)],
                         "length_mm": round(float(np.percentile(u, 99) - np.percentile(u, 1)) * 1e3, 1),
                         "width_p3_p97_mm": round(float(np.percentile(v, 97) - np.percentile(v, 3)) * 1e3, 1),
                         "width_profile_mm": [round(w * 1e3, 1) for w in prof],
                         "long_axis_yaw_deg": round(math.degrees(math.atan2(ax[1], ax[0])), 1),
                         "top_z_p95_m": round(float(np.percentile(body[:, 2], 95)), 4),
                         "in_envelope_x": bool(c[0] <= ENVELOPE_XMAX)})
        band = np.ones(len(Pb), bool)
        if objs:
            cx = objs[0]["centroid_body_m"][0]
            band = np.abs(Pb[:, 0] - cx) < 0.25
        n, d, inl, rms = _ransac_plane(P[band])
        inl_b = inl @ T[:3, :3].T + T[:3, 3]
        nb = T[:3, :3] @ n
        tilt = math.degrees(math.acos(min(1.0, abs(float(nb[2])))))
        top_here = float(np.median(inl_b[:, 2]))
        near = inl_b[(inl_b[:, 0] > 0.25) & (inl_b[:, 0] < 0.30)]
        rec["camera_plane"] = {"dist_mm": round(d * 1e3, 1), "normal_cam": [round(float(x), 4) for x in n],
                               "angle_to_optical_axis_deg": round(math.degrees(math.acos(abs(float(n[2])))), 2),
                               "rms_mm": round(rms * 1e3, 2), "inliers": int(len(inl))}
        rec["body_plane"] = {"top_z_median_m": round(top_here, 4),
                             "top_z_x025_030_m": round(float(np.median(near[:, 2])), 4) if len(near) > 50 else None,
                             "tilt_deg": round(tilt, 2),
                             "x_range_m": [round(float(np.percentile(inl_b[:, 0], 2)), 3),
                                           round(float(np.percentile(inl_b[:, 0], 98)), 3)]}
        guard = estimate_table_from_run(RUNS / run, CONFIG_TOP)
        rec["table_guard_fit"] = guard
        for o in objs:
            o["height_above_table_mm"] = round((o["top_z_p95_m"] - top_here) * 1e3, 1)
        rec["objects"] = objs
        out["per_capture"][run] = rec
        tops.append(top_here)
        dists.append(d * 1e3)
    out["table"] = {"top_z_median_m": round(statistics.median(tops), 4),
                    "top_z_spread_mm": round((max(tops) - min(tops)) * 1e3, 1),
                    "top_z_each_m": [round(t, 4) for t in tops],
                    "delta_vs_config_mm": round((statistics.median(tops) - CONFIG_TOP) * 1e3, 1),
                    "camera_plane_dist_mm_each": [round(x, 1) for x in dists]}
    Tu = urdf_T_body_left_camera()
    Th = T
    dR = Tu[:3, :3].T @ Th[:3, :3]
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))
    # optical axis: +Z of the rectified left camera in hand_eye.yaml; the URDF left_camera
    # frame may be a body-style frame, so compare the axis each frame points most nearly down
    out["hand_eye"] = {
        "hand_eye_yaml_xyz_m": [round(float(x), 4) for x in Th[:3, 3]],
        "urdf_left_camera_xyz_m": [round(float(x), 4) for x in Tu[:3, 3]],
        "position_delta_mm": round(float(np.linalg.norm(Th[:3, 3] - Tu[:3, 3])) * 1e3, 1),
        "rotation_delta_deg": round(ang, 2),
        "optical_axis_depression_deg": round(math.degrees(math.asin(-float(Th[2, 2]))), 2),
        "note": "both are CAD/mount-model values; neither is an arm-observed hand-eye calibration",
    }
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / f"geometry{TAG}.json").write_text(json.dumps(out, indent=1))
    (DOCS / f"grasp_pose_geometry{TAG}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"table": out["table"], "hand_eye": out["hand_eye"],
                      "objects": {r: v["objects"] for r, v in out["per_capture"].items()},
                      "planes": {r: (v["camera_plane"], v["body_plane"], v["table_guard_fit"].get("fit"))
                                 for r, v in out["per_capture"].items()}}, indent=1))
    return out



# ------------------------------------------------------------------ grasp sources
G = Path(os.environ.get("OPENARM_GRASP_CANDIDATES", Path.home() / "Projects/Work/grasp-candidates"))
CGN_PY = G / ".venv-cgn" / "bin" / "python"
CGN_COPY = G / "contact_graspnet_tf215"
CGN_TCP_DEPTH = 0.1034
WARMUP = int(os.environ.get("BENCH11_WARMUP", 1))
REPEATS = int(os.environ.get("BENCH11_REPEATS", 2))
GRASP_METHODS = ("analytic", "graspgenx_pytorch", "graspgenx_trt")


def _cand_payload(cands) -> Dict[str, Any]:
    from pipeline.grasp_sampler import to_cgn_json

    return to_cgn_json(cands, seg_id="x")["segments"]["x"] if cands else {"grasps": [], "scores": [], "widths": []}


def step_grasps() -> None:
    """Grasp generation alone, per frame (all masks), warm-up excluded; candidates saved per capture."""
    from pipeline.grasp_sampler import load_T_body_cam, sample_mask_analytic, sample_mask_graspgenx
    from pipeline.graspgen import GraspGenX

    T = load_T_body_cam()
    caps = {r: load_capture(r) for r in CAPS}
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}
    for method in GRASP_METHODS:
        client = None
        if method.startswith("graspgenx"):
            t = time.time()
            client = GraspGenX(runtime=method.split("_")[1])
            extra[method] = {"startup_s": time.time() - t, "runtime": client.runtime}
            if client.runtime != method.split("_")[1]:
                raise RuntimeError(f"{method}: worker fell back to {client.runtime}")

        def frame(run):
            L, depth, K, masks, labels, _ = caps[run]
            per, segs = [], {}
            for i, m in enumerate(masks):
                ts = time.perf_counter()
                c = (sample_mask_analytic(depth, m, K, T) if client is None
                     else sample_mask_graspgenx(depth, m, K, T, client=client))
                per.append((time.perf_counter() - ts) * 1e3)
                segs[str(i + 1)] = _cand_payload(c)
            return per, segs

        for i in range(WARMUP):
            per, _ = frame(CAPS[0])
            rows.append({"method": method, "run": CAPS[0], "phase": "warmup", "rep": i, "grasp_ms": sum(per)})
        for rep in range(REPEATS):
            for run in CAPS:
                per, segs = frame(run)
                rows.append({"method": method, "run": run, "phase": "timed", "rep": rep, "grasp_ms": sum(per),
                             "n_objects": len(per), "n_grasps": sum(len(v["grasps"]) for v in segs.values())})
                if rep == 0:
                    d = RUNS / run / "grasp_compare"
                    d.mkdir(exist_ok=True)
                    (d / f"{method}{TAG}.json").write_text(json.dumps({"segments": segs}))
        if client is not None:
            extra[method]["peak_mib"] = client.peak_mib
            client.close()
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / f"rows_grasps{TAG}.json").write_text(json.dumps({"rows": rows, "extra": extra}))
    print("grasps done", {m: _stats([r["grasp_ms"] for r in rows if r["method"] == m and r["phase"] == "timed"])
                          for m in GRASP_METHODS})


def step_cgn() -> None:
    import subprocess

    from pipeline.export_cgn import export_scene_npy
    from pipeline.grasp_sampler import estimate_width_for_pose, load_T_body_cam

    T = load_T_body_cam()
    scenes = []
    for run in CAPS:
        L, depth, K, masks, labels, _ = load_capture(run)
        seg = np.zeros(depth.shape, np.int32)
        for i, m in enumerate(masks):
            seg[m] = i + 1
        d = RUNS / run / "grasp_compare"
        d.mkdir(exist_ok=True)
        export_scene_npy(d / "scene_ffs_sam31.npz", depth=depth.astype(np.float32), K=K, segmap=seg, rgb_bgr=L)
        scenes.append(str(d / "scene_ffs_sam31.npz"))
    out = TMP / f"cgn{TAG}.json"
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", PYOPENGL_PLATFORM="egl", TMPDIR=str(G / "tmp"),
               CUDA_LAUNCH_BLOCKING="1")
    subprocess.run([str(CGN_PY), str(ROOT / "scripts" / "cgn_bench_tf215.py"), "--cgn_root", str(CGN_COPY),
                    "--scenes", *scenes, "--out", str(out), "--warmup", str(WARMUP), "--repeats", str(REPEATS)],
                   cwd=str(CGN_COPY), env=env, check=True)
    res = json.loads(out.read_text())
    for run, sc in zip(CAPS, scenes):
        L, depth, K, masks, labels, _ = load_capture(run)
        segs = {}
        for k, v in res["scenes"].get(sc, {}).items():
            Tg = np.asarray(v["grasps"], dtype=np.float64).reshape(-1, 4, 4)
            Tg = Tg @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, CGN_TCP_DEPTH], [0, 0, 0, 1]], float)
            sid = int(float(k))
            m = masks[sid - 1] if 0 < sid <= len(masks) else None
            w = [None if m is None else estimate_width_for_pose(depth, m, K, T, t) for t in Tg]
            order = np.argsort(-np.asarray(v["scores"], float))
            segs[str(sid)] = {"grasps": [Tg[i].tolist() for i in order], "scores": [float(v["scores"][i]) for i in order],
                              "widths": [None if w[i] is None else round(float(w[i]), 4) for i in order]}
        (RUNS / run / "grasp_compare" / f"cgn{TAG}.json").write_text(json.dumps({"segments": segs}))
    rows = [{"method": "cgn", "run": CAPS[CAPS.index(next(c for c in CAPS if c in r["scene"]))], "phase": "timed",
             "rep": r["rep"], "grasp_ms": r["total_ms"]} for r in res["rows"]]
    rows += [{"method": "cgn", "run": CAPS[0], "phase": "warmup", "rep": i, "grasp_ms": w["total_ms"]}
             for i, w in enumerate(res["warmup"])]
    (TMP / f"rows_cgn{TAG}.json").write_text(json.dumps({"rows": rows, "peak_mib": res.get("peak_mib"),
                                                         "thresholds": res.get("thresholds")}))
    print("cgn done", _stats([r["grasp_ms"] for r in rows if r["phase"] == "timed"]))


def _gpu_used_mib() -> float:
    import subprocess

    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return float(out[0]) if out else float("nan")


def step_e2e() -> None:
    """Per frame: SAM 3.1 TRT -> FFS TRT -> grasps (all masks), from the stored stereo pair."""
    import cv2

    from pipeline import calib as calib_mod
    from pipeline.grasp_sampler import load_T_body_cam, sample_mask_analytic, sample_mask_graspgenx
    from pipeline.graspgen import GraspGenX
    from pipeline.segment import Sam31Segmenter
    from pipeline.stereo_depth import FFSDepth

    T = load_T_body_cam()
    frames = {r: (cv2.imread(str(RUNS / r / "left.png")), cv2.imread(str(RUNS / r / "right.png")),
                  json.loads((RUNS / r / "params.json").read_text())) for r in CAPS}
    vram = {"desktop_baseline_mib": _gpu_used_mib()}
    seg = Sam31Segmenter(runtime="trt")
    vram["sam31_trt_mib"] = _gpu_used_mib()
    ffs = FFSDepth(runtime="trt")
    vram["sam31_trt+ffs_trt_mib"] = _gpu_used_mib()
    rows = []
    for method in GRASP_METHODS:
        client = GraspGenX(runtime=method.split("_")[1]) if method.startswith("graspgenx") else None
        if client is not None:
            vram[f"sam31_trt+ffs_trt+{method}_mib"] = _gpu_used_mib()

        def one(run, phase, rep):
            Lb, Rb, P = frames[run]
            K = calib_mod.get_rectified_K(P)
            t0 = time.perf_counter()
            segmap, labels, _, masks, _ = seg.run(Lb, PROMPT)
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

        for i in range(WARMUP):
            one(CAPS[0], "warmup", i)
        for rep in range(REPEATS):
            for run in CAPS:
                one(run, "timed", rep)
        if client is not None:
            client.close()
    seg.close()
    ffs.close()
    (TMP / f"rows_e2e{TAG}.json").write_text(json.dumps({"rows": rows, "vram": vram}))
    print("e2e done", {m: _stats([r["e2e_ms"] for r in rows if r["method"] == m and r["phase"] == "timed"])
                       for m in GRASP_METHODS}, vram)


# ------------------------------------------------------------------ guard chain + cuRobo
def _scene_and_boxes(top: float):
    from pipeline.autonomy import DEFAULT_WORKSPACE, WorkspaceBox
    from pipeline.table_guard import StaticScene

    scene = StaticScene.from_dict({"table": {"top_z": top, "x_near": 0.161, "x_far": 1.0, "y_min": -0.70,
                                             "y_max": 0.70, "measured": True}})
    wide = WorkspaceBox(xmin=0.05, xmax=0.90, ymin=-0.70, ymax=0.70, zmin=top, zmax=0.70)
    return scene, DEFAULT_WORKSPACE, wide


# BENCH11_RELAX=1: labelled sensitivity run. The pipeline's object height (segment_geometry, 80th
# percentile) reads the brush 1-2 mm above the table, so raise_thin_grasps refuses every pose as too
# thin. Relaxed: object top = 95th percentile of its mask points (geometry step) and a 5 mm minimum.
RELAX = os.environ.get("BENCH11_RELAX", "") == "1"
RTAG = "_relaxed" if RELAX else ""


def guard_chain(payload_segments: Dict[str, Any], T: np.ndarray, top: float, seg_info, scene, box):
    """The pipeline's own chain: rank_candidates + raise_thin_grasps (workspace floor), then check_target."""
    from pipeline.perceive import raise_thin_grasps
    from pipeline.table_guard import check_target

    try:
        kept, _rej = raise_thin_grasps({"segments": payload_segments}, T, box, seg_info, top, scene=scene,
                                       min_object_height_m=0.005 if RELAX else 0.008)
    except Exception as e:  # noqa: BLE001
        print("guard chain error:", type(e).__name__, e)
        kept = []
    return [c for c in kept if check_target(scene, c.T_base).ok]


def _brush_frame(geo_obj: Dict[str, Any]):
    """Short (jaw) axis of the object in the table plane and the handle/head split along x."""
    yaw = math.radians(geo_obj["long_axis_yaw_deg"])
    short = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    prof = geo_obj["width_profile_mm"]
    x0, x1 = geo_obj["x_range_m"]
    # profile bins run from the far (+x) end to the near end (long axis points to -x)
    edges = np.linspace(x1, x0, len(prof) + 1)
    split = None
    for k in range(len(prof) - 1, -1, -1):  # from the near end: first bin wider than 25 mm
        if prof[k] == prof[k] and prof[k] > 25.0:
            split = float(edges[k + 1])
            break
    return short, split


def jaw_deviation_deg(T_tcp: np.ndarray, short_axis: np.ndarray) -> float:
    jy = T_tcp[:3, 1]  # OpenArm jaws close along TCP +Y
    a = math.degrees(math.atan2(jy[1], jy[0]))
    s = math.degrees(math.atan2(short_axis[1], short_axis[0]))
    return abs(((a - s) + 90.0) % 180.0 - 90.0)


def step_reach() -> None:
    """Guard chain -> cuRobo (IK free / with world / droop / settled collision) -> MotionGen plan_grasp.

    Also: old DLS+droop compensate on a sample (time + agreement), and the hybrid
    (analytic -> GraspGen-X TRT only for objects with no cuRobo-feasible analytic grasp in its top 10).
    """
    import cv2

    from pipeline import obstacles as ob
    from pipeline.curobo_reach import CuroboReach
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.grasp_sampler import load_T_body_cam, mask_points, sample_mask_analytic, sample_mask_graspgenx
    from pipeline.graspgen import GraspGenX
    from pipeline.perceive import segment_geometry
    from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

    T = load_T_body_cam()
    top = table_top()
    geo = json.loads((TMP / f"geometry{TAG}.json").read_text())
    scene, box_default, box_wide = _scene_and_boxes(top)
    gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm="left"))
    q_home = np.asarray(home_joints(gm.model, DEFAULT_HOME_XYZ), dtype=np.float64)
    vram = {"before_mib": _gpu_used_mib()}
    t = time.time()
    R = CuroboReach("left")
    startup_s = time.time() - t
    vram["curobo_ik_mib"] = _gpu_used_mib()
    methods = ("cgn", "analytic", "graspgenx_pytorch", "graspgenx_trt")
    out: Dict[str, Any] = {"table_top_z": top, "q_home": q_home.tolist(), "home_xyz": list(DEFAULT_HOME_XYZ),
                           "curobo_startup_s": startup_s, "per": [], "plans": [], "old_ik": [], "hybrid": [],
                           "solve_times": []}
    old_budget = int(os.environ.get("BENCH11_OLD_IK_N", 24))
    for run in CAPS:
        L, depth, K, masks, labels, _ = load_capture(run)
        seg = np.zeros(depth.shape, np.int32)
        for i, m in enumerate(masks):
            seg[m] = i + 1
        seg_info = segment_geometry(depth, seg, K, T, {str(i + 1): (labels[i] if i < len(labels) else "")
                                                      for i in range(len(masks))})
        if RELAX:
            for o in geo["per_capture"][run]["objects"]:
                seg_info.setdefault(str(o["index"]), {})["top_z"] = o["top_z_p95_m"]
        pts = ob.backproject_body(depth, K, T)
        target = np.concatenate([mask_points(depth, cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0,
                                             K, T)[0] for m in masks]) if len(masks) else np.zeros((0, 3))
        winfo = R.set_world(table_top_z=top, points_body=pts, exclude_points=target)
        geo_objs = {o["index"]: o for o in geo["per_capture"][run]["objects"]}
        out.setdefault("object_top_used", {})[run] = {k: v.get("top_z") for k, v in seg_info.items()}
        for method in methods:
            f = RUNS / run / "grasp_compare" / f"{method}{TAG}.json"
            if not f.exists():
                continue
            segs = json.loads(f.read_text())["segments"]
            for sid, payload in segs.items():
                n_raw = len(payload.get("grasps", []))
                kd = guard_chain({sid: payload}, T, top, seg_info, scene, box_default)
                kw = guard_chain({sid: payload}, T, top, seg_info, scene, box_wide)
                rec: Dict[str, Any] = {"run": run, "method": method, "object_id": int(sid), "label": payload.get("label", ""),
                                       "n_candidates": n_raw, "guard_default_box": len(kd), "guard_wide_box": len(kw),
                                       "world": winfo}
                go = geo_objs.get(int(sid))
                short, split = _brush_frame(go) if go else (None, None)
                if kw:
                    Tb = np.stack([c.T_base for c in kw])
                    t0 = time.perf_counter()
                    rr = R.reach(Tb, gm)
                    rec["curobo_ms"] = (time.perf_counter() - t0) * 1e3
                    rec["curobo_timing"] = rr.timing_ms
                    out["solve_times"].append({"n": len(Tb), "ms": rec["curobo_ms"]})
                    rec.update({"ik_feasible": int(rr.ik_free.sum()), "ik_world_feasible": int(rr.ik_world.sum()),
                                "droop_compensated": int(rr.compensated.sum()),
                                "collision_free": int(rr.feasible.sum())})
                    reasons: Dict[str, int] = {}
                    for rs in rr.reason:
                        k = rs.split(" (")[0] if rs else "ok"
                        reasons[k] = reasons.get(k, 0) + 1
                    rec["reasons"] = reasons
                    widths = [c.width_m for c in kw]
                    rec["width_median_mm"] = float(np.median([w for w in widths if w])) * 1e3 if any(widths) else None
                    if short is not None:
                        dev = [jaw_deviation_deg(t, short) for t in Tb]
                        on_handle = [bool(split is not None and t[0, 3] < split) for t in Tb]
                        rec["jaw_dev_median_deg"] = float(np.median(dev))
                        rec["jaw_within_15deg_share"] = float(np.mean(np.asarray(dev) <= 15))
                        rec["on_handle_share"] = float(np.mean(on_handle))
                        feas = np.nonzero(rr.feasible)[0]
                        rec["feasible_on_handle"] = int(sum(on_handle[i] for i in feas))
                        rec["feasible_jaw_dev_deg"] = [round(dev[i], 1) for i in feas]
                        rec["feasible_width_mm"] = [None if widths[i] is None else round(widths[i] * 1e3, 1) for i in feas]
                        rec["feasible_xyz"] = [[round(float(v), 4) for v in Tb[i][:3, 3]] for i in feas]
                    # MotionGen: home -> pre-grasp -> grasp -> lift, goalset of the top <= 8 feasible commands
                    feas = [i for i in np.nonzero(rr.feasible)[0]][:8]
                    if feas:
                        Gc = R.fk(np.stack([rr.q_cmd[i] for i in feas]))
                        pl = R.plan_grasp(q_home, Gc)
                        rec["plan"] = {k: pl.get(k) for k in ("success", "approach_success", "grasp_success",
                                                              "lift_success", "ms", "status", "goalset_index",
                                                              "n_waypoints")}
                        out["plans"].append({"run": run, "method": method, "object_id": int(sid), **rec["plan"],
                                             "goalset": len(feas)})
                    # old IK: same poses, sample
                    for i in range(min(len(Tb), max(0, old_budget))):
                        t1 = time.perf_counter()
                        try:
                            q_old, _info = gm.compensate(Tb[i], orient=True)
                        except Exception:  # noqa: BLE001
                            q_old = None
                        ms_old = (time.perf_counter() - t1) * 1e3
                        old_budget -= 1
                        row = {"run": run, "method": method, "object_id": int(sid), "i": i, "old_ms": ms_old,
                               "old_ok": q_old is not None, "curobo_ok": rr.q_cmd[i] is not None,
                               "curobo_feasible": bool(rr.feasible[i]), "curobo_reason": rr.reason[i]}
                        if q_old is not None and rr.q_cmd[i] is not None:
                            def settled(q):
                                p = gm.predict(q)
                                return gm.model.tcp_pose(q)[:3, 3] + p.tcp_error
                            row["settled_diff_mm"] = float(np.linalg.norm(settled(q_old) - settled(rr.q_cmd[i])) * 1e3)
                            row["q_diff_deg"] = float(np.degrees(np.abs(q_old - rr.q_cmd[i]).max()))
                        out["old_ik"].append(row)
                out["per"].append(rec)
                print(run, method, sid, {k: rec.get(k) for k in ("n_candidates", "guard_default_box", "guard_wide_box",
                                                                 "ik_feasible", "ik_world_feasible", "droop_compensated",
                                                                 "collision_free", "feasible_on_handle")},
                      rec.get("plan", {}).get("success"), flush=True)
    vram["curobo_ik+planner_mib"] = _gpu_used_mib()
    # hybrid: analytic first, GraspGen-X TRT only where analytic has no cuRobo-feasible grasp in its top 10
    client = GraspGenX(runtime="trt")
    vram["curobo+graspgenx_trt_mib"] = _gpu_used_mib()
    caps = {r: load_capture(r) for r in CAPS}

    def hybrid_frame(run, phase, rep):
        L, depth, K, masks, labels, _ = caps[run]
        seg = np.zeros(depth.shape, np.int32)
        for i, m in enumerate(masks):
            seg[m] = i + 1
        seg_info = segment_geometry(depth, seg, K, T, {str(i + 1): (labels[i] if i < len(labels) else "")
                                                      for i in range(len(masks))})
        if RELAX:
            for o in geo["per_capture"][run]["objects"]:
                seg_info.setdefault(str(o["index"]), {})["top_z"] = o["top_z_p95_m"]
        t0 = time.perf_counter()
        per = []
        for i, m in enumerate(masks):
            ts = time.perf_counter()
            c = sample_mask_analytic(depth, m, K, T)
            ta = time.perf_counter()
            kw = guard_chain({str(i + 1): _cand_payload(c)}, T, top, seg_info, scene, box_wide)[:10]
            ok = 0
            if kw:
                rr = R.reach(np.stack([k.T_base for k in kw]), gm)
                ok = int(rr.feasible.sum())
            tr = time.perf_counter()
            used, ok2 = "analytic", ok
            if ok == 0 and BF:
                from pipeline.reach_aware_sampler import sample_reachable_long

                c3, _inf = sample_reachable_long(depth, m, K, T, RR[arm], gms[arm], table_top_z=top, floor_z=floor)
                kw3, _ = guard_chain12({str(i + 1): _cand_payload(c3)}, T, top, si, scene, box_wide)
                if kw3:
                    ok = ok2 = int(RR[arm].reach(np.stack([k.T_base for k in kw3[:10]]), gms[arm],
                                                 symmetric=SYMMETRIC).feasible.sum())
                    used = "reach_aware"
            if ok == 0:
                c2 = sample_mask_graspgenx(depth, m, K, T, client=client)
                kw2 = guard_chain({str(i + 1): _cand_payload(c2)}, T, top, seg_info, scene, box_wide)[:10]
                ok2 = 0
                if kw2:
                    rr2 = R.reach(np.stack([k.T_base for k in kw2]), gm)
                    ok2 = int(rr2.feasible.sum())
                used = "graspgenx_trt"
            per.append({"object_id": i + 1, "used": used, "analytic_feasible_top10": ok, "final_feasible_top10": ok2,
                        "analytic_ms": (ta - ts) * 1e3, "reach_ms": (tr - ta) * 1e3,
                        "object_ms": (time.perf_counter() - ts) * 1e3})
        out["hybrid"].append({"run": run, "phase": phase, "rep": rep, "frame_ms": (time.perf_counter() - t0) * 1e3,
                              "objects": per})

    for i in range(WARMUP):
        hybrid_frame(CAPS[0], "warmup", i)
    for rep in range(REPEATS):
        for run in CAPS:
            hybrid_frame(run, "timed", rep)
    client.close()
    out["vram"] = vram
    out["curobo_peak_mib"] = R.peak_mib
    R.close()
    out["relaxed"] = RELAX
    (TMP / f"rows_reach{TAG}{RTAG}.json").write_text(json.dumps(out, default=float))
    print("reach done; hybrid frame ms", _stats([h["frame_ms"] for h in out["hybrid"] if h["phase"] == "timed"]))



def _tcp_pose(xyz, jaw_dir_xy, tilt_deg: float = 0.0) -> np.ndarray:
    """TCP pose: jaws (TCP +Y) along ``jaw_dir_xy``, approach (+Z) down, tilted ``tilt_deg`` about the jaw
    axis so a positive tilt leans the wrist back toward the robot (approach gains +x)."""
    y = np.array([jaw_dir_xy[0], jaw_dir_xy[1], 0.0])
    y /= np.linalg.norm(y)
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    R0 = np.stack([x, y, z], axis=1)
    a = math.radians(tilt_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    R = R0 @ Ry
    if R[0, 2] < 0 and tilt_deg > 0:  # lean so the approach points away from the body (+x)
        R = R0 @ Ry.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def _map_bins():
    yaws = [math.radians(a) for a in (0, 30, 60, 90, 120, 150)]  # jaw direction (mod 180)
    tilts = (0.0, 20.0)
    return yaws, tilts


def step_probe() -> None:
    """cuRobo along the brush handle, plan_grasp, old-vs-new IK agreement, reachability map + FN rate."""
    from pipeline import obstacles as ob
    from pipeline.curobo_reach import CuroboReach
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.grasp_sampler import load_T_body_cam, mask_points
    from pipeline.table_guard import workspace_zmin
    from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

    T = load_T_body_cam()
    top = table_top()
    geo = json.loads((TMP / f"geometry{TAG}.json").read_text())
    scene, _bd, _bw = _scene_and_boxes(top)
    floor = workspace_zmin(scene)
    gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm="left"))
    q_home = np.asarray(home_joints(gm.model, DEFAULT_HOME_XYZ), dtype=np.float64)
    R = CuroboReach("left")
    run = CAPS[0]
    L, depth, K, masks, labels, _ = load_capture(run)
    target = np.concatenate([mask_points(depth, m, K, T)[0] for m in masks])
    R.set_world(table_top_z=top, points_body=ob.backproject_body(depth, K, T), exclude_points=target)
    obj = geo["per_capture"][run]["objects"][0]
    short, split = _brush_frame(obj)
    cx, cy = obj["centroid_body_m"][:2]
    yaw = math.radians(obj["long_axis_yaw_deg"])
    out: Dict[str, Any] = {"run": run, "floor_z": floor, "table_top_z": top, "split_x": split, "probe": [],
                           "agreement": [], "map": {}}
    # 1. handle probe: centreline points every 10 mm, jaw across +-15 deg, straight down and 15 deg tilt
    poses, meta = [], []
    for x in np.arange(0.27, 0.411, 0.01):
        y = cy + (x - cx) * math.tan(yaw)
        for dj in (-15.0, 0.0, 15.0):
            a = math.atan2(short[1], short[0]) + math.radians(dj)
            for tilt in (0.0, 15.0):
                poses.append(_tcp_pose([x, y, floor], (math.cos(a), math.sin(a)), tilt))
                meta.append({"x": round(float(x), 3), "y": round(float(y), 4), "jaw_offset_deg": dj, "tilt_deg": tilt,
                             "on_handle": bool(split is None or x < split)})
    rr = R.reach(np.stack(poses), gm)
    rr = R.reach(np.stack(poses), gm)  # second call: steady-state timing (first includes graph capture)
    out["probe_timing_ms"] = rr.timing_ms
    for i, m in enumerate(meta):
        out["probe"].append({**m, "ik_free": bool(rr.ik_free[i]), "ik_world": bool(rr.ik_world[i]),
                             "compensated": rr.q_cmd[i] is not None, "feasible": bool(rr.feasible[i]),
                             "residual": float(rr.residual_mm[i]), "reason": rr.reason[i]})
    feas = [i for i in range(len(poses)) if rr.feasible[i]]
    plans = []
    if feas:
        Gc = R.fk(np.stack([rr.q_cmd[i] for i in feas[:8]]))
        for k in range(3):  # first call includes planner build + warm-up
            pl = R.plan_grasp(q_home, Gc)
            plans.append({k2: pl.get(k2) for k2 in ("success", "approach_success", "grasp_success", "lift_success",
                                                    "ms", "status", "goalset_index", "n_waypoints")})
        for i in feas[:8]:
            pl = R.plan_grasp(q_home, R.fk(rr.q_cmd[i][None]))
            plans.append({"single": meta[i], **{k2: pl.get(k2) for k2 in ("success", "approach_success",
                                                                          "grasp_success", "lift_success", "ms")}})
    out["plans"] = plans
    # 2. agreement: old droop-compensated DLS vs cuRobo on probe poses + random poses in the table region
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(int(os.environ.get("BENCH11_AGREE_RANDOM", 24))):
        a = rng.uniform(0, math.pi)
        rand.append(_tcp_pose([rng.uniform(0.20, 0.42), rng.uniform(-0.10, 0.30), floor + rng.uniform(0.0, 0.08)],
                              (math.cos(a), math.sin(a)), float(rng.choice([0.0, 15.0]))))
    pick = list(range(0, len(poses), max(1, len(poses) // 24)))[:24]
    A = [poses[i] for i in pick] + rand
    t0 = time.perf_counter()
    rA = R.reach(np.stack(A), gm)
    curobo_ms = (time.perf_counter() - t0) * 1e3
    out["agreement_curobo_batch_ms"] = curobo_ms
    for j, Tp in enumerate(A):
        t1 = time.perf_counter()
        try:
            q_old, info = gm.compensate(Tp, orient=True)
        except Exception as e:  # noqa: BLE001
            q_old, info = None, {"reason": str(e)}
        ms = (time.perf_counter() - t1) * 1e3
        row = {"set": "probe" if j < len(pick) else "random", "xyz": [round(float(v), 4) for v in Tp[:3, 3]],
               "old_ms": ms, "old_ok": q_old is not None, "curobo_ok": rA.q_cmd[j] is not None,
               "curobo_feasible": bool(rA.feasible[j]), "curobo_reason": rA.reason[j],
               "old_reason": (info or {}).get("reason", "")[:160]}
        if q_old is not None and rA.q_cmd[j] is not None:
            def settled(q):
                p = gm.predict(q)
                return gm.model.tcp_pose(q)[:3, 3] + p.tcp_error
            row["settled_diff_mm"] = float(np.linalg.norm(settled(q_old) - settled(rA.q_cmd[j])) * 1e3)
            row["q_diff_max_deg"] = float(np.degrees(np.abs(q_old - rA.q_cmd[j]).max()))
        out["agreement"].append(row)
    # 3. reachability map: kinematic cuRobo IK (no world, no droop) on a voxel grid x orientation bins
    res = float(os.environ.get("BENCH11_MAP_RES", 0.02))
    xs = np.arange(0.20, 0.50 + 1e-9, res)
    ys = np.arange(-0.20, 0.30 + 1e-9, res)
    zs = np.array([floor, floor + 0.02, floor + 0.05])
    yaws, tilts = _map_bins()
    grid, keys = [], []
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            for iz, z in enumerate(zs):
                for iw, w in enumerate(yaws):
                    for it, tl in enumerate(tilts):
                        grid.append(_tcp_pose([x, y, z], (math.cos(w), math.sin(w)), tl))
                        keys.append((ix, iy, iz, iw, it))
    t0 = time.perf_counter()
    _, okm, _, _ = R.ik(np.stack(grid), world=False)
    build_s = time.perf_counter() - t0
    M = np.zeros((len(xs), len(ys), len(zs), len(yaws), len(tilts)), bool)
    for k, o in zip(keys, okm):
        M[k] = bool(o)
    np.save(TMP / f"reach_map{TAG}.npy", M)

    def lookup(Tp) -> bool:
        p = Tp[:3, 3]
        ix = int(round((p[0] - xs[0]) / res))
        iy = int(round((p[1] - ys[0]) / res))
        iz = int(np.argmin(np.abs(zs - p[2])))
        if not (0 <= ix < len(xs) and 0 <= iy < len(ys)):
            return False
        jy = Tp[:3, 1]
        w = math.atan2(jy[1], jy[0]) % math.pi
        iw = int(np.argmin([abs(((w - b) + math.pi / 2) % math.pi - math.pi / 2) for b in yaws]))
        tl = math.degrees(math.acos(min(1.0, abs(float(Tp[2, 2])))))
        it = int(np.argmin([abs(tl - t) for t in tilts]))
        # conservative: reachable if the cell or any face neighbour (x, y) is reachable
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            jx, jy2 = ix + dx, iy + dy
            if 0 <= jx < len(xs) and 0 <= jy2 < len(ys) and M[jx, jy2, iz, iw, it]:
                return True
        return False

    # FN/FP against cuRobo kinematic IK on fresh random poses (not grid points)
    test = []
    for _ in range(int(os.environ.get("BENCH11_MAP_TEST", 512))):
        a = rng.uniform(0, math.pi)
        test.append(_tcp_pose([rng.uniform(0.20, 0.50), rng.uniform(-0.20, 0.30), floor + rng.uniform(0.0, 0.05)],
                              (math.cos(a), math.sin(a)), float(rng.choice([0.0, 20.0]))))
    _, okt, _, _ = R.ik(np.stack(test), world=False)
    t0 = time.perf_counter()
    pred = np.array([lookup(t) for t in test])
    lookup_us = (time.perf_counter() - t0) / len(test) * 1e6
    pos = okt.astype(bool)
    out["map"] = {"resolution_m": res, "x": [float(xs[0]), float(xs[-1])], "y": [float(ys[0]), float(ys[-1])],
                  "z": [float(v) for v in zs], "jaw_yaw_bins_deg": [0, 30, 60, 90, 120, 150], "tilt_bins_deg": list(tilts),
                  "cells": int(M.size), "reachable_cells": int(M.sum()), "build_s": build_s, "lookup_us": lookup_us,
                  "test_n": len(test), "test_reachable": int(pos.sum()),
                  "false_negative": int((pos & ~pred).sum()), "false_positive": int((~pos & pred).sum()),
                  "fn_rate_of_reachable": float((pos & ~pred).sum() / max(1, pos.sum())),
                  "fp_rate_of_unreachable": float((~pos & pred).sum() / max(1, (~pos).sum())),
                  "note": "kinematic IK only (self-collision, no world, no droop); neighbour-dilated lookup"}
    out["probe_map_agree"] = int(sum(lookup(p) == bool(f) for p, f in zip(poses, rr.ik_free)))
    out["probe_n"] = len(poses)
    out["curobo_peak_mib"] = R.peak_mib
    out["vram_curobo_ik+planner_mib"] = _gpu_used_mib()
    R.close()
    (TMP / f"rows_probe{TAG}.json").write_text(json.dumps(out, default=float))
    fe = [p for p in out["probe"] if p["feasible"]]
    print("probe feasible", len(fe), "/", len(out["probe"]), sorted({p["x"] for p in fe}), "plans",
          [(p.get("success"), round(p.get("ms") or 0)) for p in plans], "map", out["map"])


# APPROXIMATE brush mesh, from this run's stereo measurements only (no caliper): total length
# 213 mm, bristle head + ferrule 45 mm wide over the far 107 mm, handle 15 mm wide over the near
# 106 mm, both 10 mm thick (95th-percentile height 7.5-9.6 mm; stereo under-reads thin parts).
BRUSH_APPROX_MM = {"head": (107.0, 45.0, 10.0), "handle": (106.0, 15.0, 10.0)}


def brush_mesh_path() -> Path:
    out = ROOT / "outputs" / "pose" / "meshes" / "brush_approx_2box.obj"
    out.parent.mkdir(parents=True, exist_ok=True)
    hl, hw, hh = (v / 1000 for v in BRUSH_APPROX_MM["head"])
    gl, gw, gh = (v / 1000 for v in BRUSH_APPROX_MM["handle"])
    L = hl + gl
    boxes = [((-L / 2 + hl / 2, 0.0, 0.0), (hl, hw, hh)), ((L / 2 - gl / 2, 0.0, 0.0), (gl, gw, gh))]
    verts, faces = [], []
    n = 6
    for (cx, cy, cz), ext in boxes:
        for axis in range(3):
            for sign in (-1, 1):
                base = len(verts)
                u_ax, v_ax = [a for a in range(3) if a != axis]
                e = np.array(ext) / 2
                for i in range(n + 1):
                    for j in range(n + 1):
                        x = np.zeros(3)
                        x[axis] = sign * e[axis]
                        x[u_ax] = -e[u_ax] + 2 * e[u_ax] * i / n
                        x[v_ax] = -e[v_ax] + 2 * e[v_ax] * j / n
                        verts.append(x + np.array([cx, cy, cz]))
                for i in range(n):
                    for j in range(n):
                        a, b = base + i * (n + 1) + j, base + (i + 1) * (n + 1) + j
                        for t in ((a, b, b + 1), (a, b + 1, a + 1)):
                            faces.append(t if (sign > 0) == (axis != 1) else t[::-1])
    with out.open("w") as f:
        f.write("# APPROXIMATE paint brush: two boxes from stereo measurements, see bench_grasp_curobo.py\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in faces:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
    return out


def step_pose() -> None:
    """FoundationPose register + track on the brush (approximate mesh), PyTorch and TensorRT."""
    from pipeline.grasp_sampler import load_T_body_cam, mask_points
    from pipeline.pose import FoundationPoseTracker, rot_deg

    T = load_T_body_cam()
    mesh = brush_mesh_path()
    geo = json.loads((TMP / f"geometry{TAG}.json").read_text())
    out: Dict[str, Any] = {"mesh": str(mesh), "mesh_dims_mm": BRUSH_APPROX_MM, "rows": [], "poses": {}, "checks": []}
    n_track = int(os.environ.get("BENCH11_TRACK_N", 30))
    for rt in ("pytorch", "trt"):
        before = _gpu_used_mib()
        fp = FoundationPoseTracker(str(mesh), runtime=rt)
        out[f"vram_{rt}_mib"] = _gpu_used_mib() - before
        if fp.runtime != rt:
            out[f"note_{rt}"] = f"requested {rt}, worker runs {fp.runtime}"
        for run in CAPS:
            L, depth, K, masks, labels, _ = load_capture(run)
            m = masks[0]
            for i in range(WARMUP + REPEATS):
                Tc = fp.register(L, depth, m, K)
                out["rows"].append({"runtime": rt, "run": run, "phase": "warmup" if (i < WARMUP and run == CAPS[0]) else "timed",
                                    "op": "register", "ms": fp.last_ms})
            out["poses"][f"{rt}|{run}"] = Tc.tolist()
            tr = []
            for i in range(WARMUP + n_track):
                Tt = fp.track(L, depth, K)
                if i >= WARMUP:
                    tr.append(Tt)
                out["rows"].append({"runtime": rt, "run": run, "phase": "warmup" if i < WARMUP else "timed",
                                    "op": "track", "ms": fp.last_ms})
            P = np.array([t[:3, 3] for t in tr])
            jit_mm = float(np.linalg.norm(P - P.mean(0), axis=1).max() * 1e3)
            jit_deg = float(max(rot_deg(tr[0][:3, :3], t[:3, :3]) for t in tr))
            Tb = T @ Tc
            body, _, _ = mask_points(depth, m, T=T, K=K, T_body_cam=T) if False else mask_points(depth, m, K, T)
            obj = geo["per_capture"][run]["objects"][0]
            ax = Tb[:3, 0]  # mesh long axis = +X
            yaw_fp = math.degrees(math.atan2(ax[1], ax[0]))
            dyaw = abs(((yaw_fp - obj["long_axis_yaw_deg"]) + 90) % 180 - 90)
            # mesh bottom face height vs the table (object rests on it): lowest mesh corner in body z
            corners = np.array([[sx * 0.1065, sy * 0.0225, sz * 0.005] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            zc = (Tb[:3, :3] @ corners.T).T[:, 2] + Tb[2, 3]
            out["checks"].append({"runtime": rt, "run": run, "track_jitter_mm": jit_mm, "track_jitter_deg": jit_deg,
                                  "long_axis_yaw_fp_deg": yaw_fp, "long_axis_yaw_pca_deg": obj["long_axis_yaw_deg"],
                                  "yaw_diff_deg": dyaw,
                                  "centre_vs_mask_centroid_mm": float(np.linalg.norm(Tb[:2, 3] - body[:, :2].mean(0)) * 1e3),
                                  "bottom_minus_table_mm": float((zc.min() - table_top()) * 1e3),
                                  "tilt_from_table_deg": math.degrees(math.acos(min(1.0, abs(float(Tb[2, 2])))))})
        out[f"peak_mib_{rt}"] = fp.peak_mib
        fp.close()
    for run in CAPS:
        a, b = np.asarray(out["poses"][f"pytorch|{run}"]), np.asarray(out["poses"][f"trt|{run}"])
        out.setdefault("parity", []).append({"run": run, "dt_mm": float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1e3),
                                             "dR_deg": rot_deg(a[:3, :3], b[:3, :3])})
    (TMP / f"rows_pose{TAG}.json").write_text(json.dumps(out, default=float))
    for rt in ("pytorch", "trt"):
        print(rt, "register", _stats([r["ms"] for r in out["rows"] if r["runtime"] == rt and r["op"] == "register" and r["phase"] == "timed"]),
              "track", _stats([r["ms"] for r in out["rows"] if r["runtime"] == rt and r["op"] == "track" and r["phase"] == "timed"]))
    print("checks", out["checks"], "parity", out["parity"])


def step_vram() -> None:
    """Device memory (nvidia-smi, whole card) as models are added: SAM 3.1 TRT, FFS TRT, GraspGen-X TRT,
    cuRobo IK + planner, then FoundationPose. Each figure is the card total after that load."""
    import cv2

    from pipeline.curobo_reach import CuroboReach
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.graspgen import GraspGenX
    from pipeline.grasp_sampler import load_T_body_cam
    from pipeline.pose import FoundationPoseTracker
    from pipeline.segment import Sam31Segmenter
    from pipeline.stereo_depth import FFSDepth
    from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

    run = CAPS[0]
    Lb, Rb = cv2.imread(str(RUNS / run / "left.png")), cv2.imread(str(RUNS / run / "right.png"))
    P = json.loads((RUNS / run / "params.json").read_text())
    v: Dict[str, Any] = {"total_mib": 10240, "baseline": _gpu_used_mib()}
    held = []
    seg = Sam31Segmenter(runtime="trt"); held.append(seg)
    seg.run(Lb, PROMPT)
    v["+sam31_trt"] = _gpu_used_mib()
    ffs = FFSDepth(runtime="trt"); held.append(ffs)
    ffs.depth(Lb, Rb, P)
    v["+ffs_trt"] = _gpu_used_mib()
    gg = GraspGenX(runtime="trt"); held.append(gg)
    v["+graspgenx_trt"] = _gpu_used_mib()
    R = CuroboReach("left"); held.append(R)
    gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm="left"))
    q_home = np.asarray(home_joints(gm.model, DEFAULT_HOME_XYZ))
    R.set_world(table_top_z=table_top())
    v["+curobo_ik"] = _gpu_used_mib()
    G = R.fk(q_home[None])
    R.plan_grasp(q_home, G)
    v["+curobo_planner"] = _gpu_used_mib()
    try:
        fp = FoundationPoseTracker(str(brush_mesh_path()), runtime="pytorch"); held.append(fp)
        _, depth, K, masks, _, _ = load_capture(run)
        fp.register(Lb, depth, masks[0], K)
        v["+foundationpose_pytorch"] = _gpu_used_mib()
        v["foundationpose"] = "registered with everything resident"
    except Exception as e:  # noqa: BLE001
        v["+foundationpose_pytorch"] = _gpu_used_mib()
        v["foundationpose"] = f"failed with everything resident: {type(e).__name__}: {str(e)[:200]}"
    for h in reversed(held):
        try:
            h.close()
        except Exception:  # noqa: BLE001
            pass
    v["after_close"] = _gpu_used_mib()
    (TMP / f"rows_vram{TAG}.json").write_text(json.dumps(v))
    print("vram", v)


def step_analyse() -> None:
    """Raw rows -> docs/grasp_pose_{timing,quality}_brush.csv + docs/grasp_pose_curobo_brush.json."""
    import csv

    def load(name):
        f = TMP / f"{name}{TAG}.json"
        return json.loads(f.read_text()) if f.exists() else None

    timing = []
    g = load("rows_grasps") or {"rows": []}
    for r in g["rows"]:
        timing.append({"stage": "grasp_only", "method": r["method"], "run": r["run"], "phase": r["phase"],
                       "rep": r["rep"], "ms": r["grasp_ms"]})
    c = load("rows_cgn") or {"rows": []}
    for r in c["rows"]:
        timing.append({"stage": "grasp_only", "method": "cgn", "run": r["run"], "phase": r["phase"], "rep": r["rep"],
                       "ms": r["grasp_ms"]})
    e = load("rows_e2e") or {"rows": []}
    for r in e["rows"]:
        timing.append({"stage": "end_to_end", "method": r["method"], "run": r["run"], "phase": r["phase"],
                       "rep": r["rep"], "ms": r["e2e_ms"], "segment_ms": r["segment_ms"], "depth_ms": r["depth_ms"],
                       "grasp_ms": r["grasp_ms"]})
    for suffix, label in (("", "hybrid_strict"), ("_relaxed", "hybrid_relaxed")):
        f = TMP / f"rows_reach{TAG}{suffix}.json"
        if f.exists():
            for h in json.loads(f.read_text())["hybrid"]:
                timing.append({"stage": "grasp_plus_curobo_reach", "method": label, "run": h["run"], "phase": h["phase"],
                               "rep": h["rep"], "ms": h["frame_ms"],
                               "used": ";".join(o["used"] for o in h["objects"])})
    pz = load("rows_pose") or {"rows": []}
    for r in pz["rows"]:
        timing.append({"stage": f"pose_{r['op']}", "method": f"foundationpose_{r['runtime']}", "run": r["run"],
                       "phase": r["phase"], "rep": "", "ms": r["ms"]})
    cols = ["stage", "method", "run", "phase", "rep", "ms", "segment_ms", "depth_ms", "grasp_ms", "used"]
    with (DOCS / f"grasp_pose_timing{TAG}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in timing:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    summary: Dict[str, Any] = {}
    for st, m in sorted({(r["stage"], r["method"]) for r in timing}):
        summary[f"{st}|{m}"] = _stats([r["ms"] for r in timing if r["stage"] == st and r["method"] == m
                                       and r["phase"] == "timed"])
    quality = []
    for suffix, mode in (("", "strict"), ("_relaxed", "relaxed")):
        f = TMP / f"rows_reach{TAG}{suffix}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        for r in d["per"]:
            pl = r.get("plan") or {}
            quality.append({"guard_mode": mode, "run": r["run"], "method": r["method"], "object_id": r["object_id"],
                            "n_candidates": r["n_candidates"], "guard_default_box": r["guard_default_box"],
                            "guard_wide_box": r["guard_wide_box"], "ik_feasible": r.get("ik_feasible", 0),
                            "ik_world_feasible": r.get("ik_world_feasible", 0),
                            "droop_compensated": r.get("droop_compensated", 0), "collision_free": r.get("collision_free", 0),
                            "planned": int(bool(pl.get("success"))) if pl else 0, "plan_ms": pl.get("ms"),
                            "width_median_mm": r.get("width_median_mm"), "jaw_dev_median_deg": r.get("jaw_dev_median_deg"),
                            "jaw_within_15deg_share": r.get("jaw_within_15deg_share"), "on_handle_share": r.get("on_handle_share"),
                            "curobo_ms": r.get("curobo_ms"), "reasons": json.dumps(r.get("reasons", {})),
                            "object_top_used_m": (d.get("object_top_used", {}).get(r["run"], {}) or {}).get(str(r["object_id"]))})
    qcols = list(quality[0].keys()) if quality else []
    with (DOCS / f"grasp_pose_quality{TAG}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=qcols)
        w.writeheader()
        for r in quality:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    probe = load("rows_probe")
    reach_strict = load("rows_reach")
    out = {"captures": CAPS, "prompt": PROMPT, "table_top_z_used": table_top(), "warmup_frames": WARMUP,
           "repeats": REPEATS, "timing_summary_ms": summary,
           "grasp_peak_mib": (g.get("extra") or {}), "cgn_peak_mib": c.get("peak_mib"),
           "e2e_vram_mib": e.get("vram"), "vram_combined_mib": load("rows_vram"),
           "curobo": {"startup_s": (reach_strict or {}).get("curobo_startup_s"),
                      "vram": (reach_strict or {}).get("vram"), "peak_mib": (reach_strict or {}).get("curobo_peak_mib"),
                      "q_home": (reach_strict or {}).get("q_home"), "home_xyz": (reach_strict or {}).get("home_xyz")},
           "probe": probe, "pose": {k: v for k, v in (pz or {}).items() if k != "rows"}}
    (DOCS / f"grasp_pose_curobo{TAG}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(summary, indent=1))


# =================================================================== §12 (brush + remote, 2026-11-12)
# Differences from §11: the arm is chosen per object (left if its centroid y >= 0, as the pipeline
# does); cuRobo runs the "free" variant (URDF limits + measured stops, folded branch allowed) unless
# BENCH12_VARIANT=branch; the guard floor is auto_session's max(0.15, workspace_zmin) (§11 passed
# 0.15 / the table top, see §12.1); object heights come from pipeline/object_height.py
# (BENCH12_KNOWN=1 also applies the remote's 11 mm model height as a floor, labelled).
VARIANT = os.environ.get("BENCH12_VARIANT", "free")
SYMMETRIC = os.environ.get("BENCH12_SYMMETRIC", "1") == "1"
# BENCH12_BF=1 (§12.11): branch-first cuRobo (normal branch first, folded only as a labelled fallback),
# the jaw-width guard after the guard chain, and the reach-aware sampler as a fifth source
BF = os.environ.get("BENCH12_BF", "") == "1"
# BENCH12_NOFOLD=1: normal branch only (operator decision 2026-11-12 with the approved WorkspaceBox)
NOFOLD = os.environ.get("BENCH12_NOFOLD", "") == "1"
KNOWN = os.environ.get("BENCH12_KNOWN", "") == "1"
# remote control: calipered 12.5-16.7 mm (2026-11-12), floor = 12.5 mm (object_height.KNOWN_OBJECT_HEIGHTS_M).
# Runs before that (§12, §12.11 "_known") used the uncalipered 11 mm; BENCH12_KNOWN_LEGACY=1 reproduces them.
KNOWN_HEIGHTS = ({"remote control": 0.011} if os.environ.get("BENCH12_KNOWN_LEGACY") == "1"
                 else {"remote control": 0.0125})
TABLE_SIGMA = 0.00145  # median plane-fit rms of the geometry step (1.4-1.5 mm)
# the pipeline executes with the LEFT arm (run_instruction --arm left, auto_session); BENCH12_ARM=auto
# picks per object by centroid y (left if y >= 0), as a comparison
ARM_MODE = os.environ.get("BENCH12_ARM", "left")
VTAG = ("" if VARIANT == "free" else f"_{VARIANT}") + (("_known" if os.environ.get("BENCH12_KNOWN_LEGACY") == "1" else "_caliper") if KNOWN else "") + ("" if ARM_MODE == "left" else f"_arm{ARM_MODE}") + ("" if SYMMETRIC else "_nosym") + ("_bf" if BF else "") + ("_nofold" if NOFOLD else "")


def arm_for(y: float) -> str:
    return "left" if ARM_MODE == "left" else "right" if ARM_MODE == "right" else ("left" if y >= 0 else "right")


def safe_home(R, gm, xyz) -> Dict[str, Any]:
    """unfold.home_joints at ``xyz``; if cuRobo finds it in collision (self or scene), the first
    collision-free droop-compensated top-down pose at ``xyz`` over 12 jaw yaws instead."""
    from pipeline.unfold import home_joints

    q = home_joints(gm.model, xyz)
    if q is not None:
        sd, cd = R.collide(np.asarray(q)[None])
        if sd[0] <= 0 and cd[0] <= 0:
            return {"q": np.asarray(q, float), "source": "unfold.home_joints"}
    Hs = [_tcp_pose(list(xyz), (math.cos(math.radians(a)), math.sin(math.radians(a))), 0.0) for a in range(0, 180, 15)]
    rh = R.reach(Hs, gm)
    ok = np.nonzero(rh.feasible)[0]
    if len(ok):
        return {"q": rh.q_cmd[int(ok[0])], "source": f"cuRobo top-down, jaw yaw {int(ok[0]) * 15} deg",
                "home_joints_rejected": "in collision" if q is not None else "no solution"}
    return {"q": None, "source": "none feasible"}


def pipeline_boxes(top: float):
    """auto_session's box (zmin = max(0.15, workspace_zmin)) and a wide box with the same floor."""
    from pipeline.autonomy import WorkspaceBox
    from pipeline.table_guard import StaticScene, workspace_zmin

    scene = StaticScene.from_dict({"table": {"top_z": top, "x_near": 0.161, "x_far": 1.0, "y_min": -0.70,
                                             "y_max": 0.70, "measured": True}})
    floor = max(WorkspaceBox().zmin, workspace_zmin(scene))
    default = WorkspaceBox(zmin=floor)
    wide = WorkspaceBox(xmin=0.05, xmax=0.90, ymin=-0.70, ymax=0.70, zmin=floor, zmax=0.70)
    return scene, default, wide, floor


def guard_chain12(payload_segments, T, top, seg_info, scene, box):
    from pipeline.perceive import raise_thin_grasps
    from pipeline.table_guard import check_target

    kept, rej = raise_thin_grasps({"segments": payload_segments}, T, box, seg_info, top, scene=scene)
    ok = [c for c in kept if check_target(scene, c.T_base).ok]
    reasons: Dict[str, int] = {}
    for r in rej:
        k = r.get("reason", "").split(":")[0].split(" at z")[0][:48]
        reasons[k] = reasons.get(k, 0) + 1
    if len(ok) < len(kept):
        reasons["check_target"] = len(kept) - len(ok)
    return ok, reasons


def object_profile(body: np.ndarray) -> Dict[str, Any]:
    """Long axis, short axis and width profile of an object's body-frame points (table plane)."""
    c = body.mean(0)
    xy = body[:, :2] - c[:2]
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    ax = evec[:, 1]
    u, v = xy @ ax, xy @ evec[:, 0]
    edges = np.linspace(np.percentile(u, 1), np.percentile(u, 99), 11)
    w = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (u >= a) & (u < b)
        w.append(float(np.percentile(v[sel], 97) - np.percentile(v[sel], 3)) if sel.sum() >= 15 else float("nan"))
    return {"c": c, "ax": np.array([ax[0], ax[1], 0.0]), "short": np.array([-ax[1], ax[0], 0.0]), "edges": edges,
            "widths": np.array(w)}


def local_width(prof: Dict[str, Any], p: np.ndarray) -> float:
    u = float((p[:2] - prof["c"][:2]) @ prof["ax"][:2])
    k = int(np.clip(np.searchsorted(prof["edges"], u) - 1, 0, len(prof["widths"]) - 1))
    return float(prof["widths"][k])


def _seg_info12(depth, masks, labels, K, T, top):
    from pipeline.object_height import seg_info_heights
    from pipeline.perceive import segment_geometry

    seg = np.zeros(depth.shape, np.int32)
    for i, m in enumerate(masks):
        seg[m] = i + 1
    si = segment_geometry(depth, seg, K, T, {str(i + 1): (labels[i] if i < len(labels) else "") for i in range(len(masks))})
    return seg_info_heights(si, depth, seg, K, T, top, table_sigma_m=TABLE_SIGMA,
                            known_heights_m=KNOWN_HEIGHTS if KNOWN else {})


def step_reach12() -> None:
    import cv2

    from pipeline import obstacles as ob
    from pipeline.curobo_reach import CuroboReach
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.grasp_sampler import load_T_body_cam, mask_points, sample_mask_analytic, sample_mask_graspgenx
    from pipeline.graspgen import GraspGenX
    from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

    T = load_T_body_cam()
    top = table_top()
    scene, box_default, box_wide, floor = pipeline_boxes(top)
    arms = ("left",) if ARM_MODE == "left" else ("right",) if ARM_MODE == "right" else ("left", "right")
    gms = {a: GravityModel(model=ChainModel(BIMANUAL_URDF, arm=a)) for a in arms}
    homes = {"left": DEFAULT_HOME_XYZ, "right": (DEFAULT_HOME_XYZ[0], -DEFAULT_HOME_XYZ[1], DEFAULT_HOME_XYZ[2])}
    vram = {"before_mib": _gpu_used_mib()}
    t0 = time.time()
    if BF:
        from pipeline.curobo_reach import BranchFirstReach

        RR = {a: BranchFirstReach(a, allow_folded=not NOFOLD) for a in arms}
    else:
        RR = {a: CuroboReach(a, variant=VARIANT) for a in arms}
    startup = time.time() - t0
    for a in arms:
        RR[a].set_world(table_top_z=top)
    hh = {a: safe_home(RR[a], gms[a], homes[a]) for a in arms}
    q_home = {a: hh[a]["q"] for a in arms}
    out: Dict[str, Any] = {"variant": VARIANT, "known_height_floor": KNOWN, "arm_mode": ARM_MODE, "table_top_z": top,
                           "floor_z": floor, "home": {a: {**{k: v for k, v in hh[a].items() if k != "q"},
                                                          "q": None if hh[a]["q"] is None else hh[a]["q"].tolist(),
                                                          "xyz": homes[a]} for a in arms},
                           "curobo_startup_s": startup, "per": [], "hybrid": [], "heights": {}}
    vram["curobo_left+right_mib"] = _gpu_used_mib()
    methods = ("cgn", "analytic", "graspgenx_pytorch", "graspgenx_trt") + (("reach_aware",) if BF else ())
    for run in CAPS:
        L, depth, K, masks, labels, _ = load_capture(run)
        si = _seg_info12(depth, masks, labels, K, T, top)
        mask_by_sid = {str(i + 1): m for i, m in enumerate(masks)}
        out["heights"][run] = {k: {"label": v.get("label"), "top_z": v["top_z"], "top_z_median": v.get("top_z_median"),
                                   **{kk: v["height_estimate"].get(kk) for kk in ("height_m", "height_raw_m", "resolved",
                                                                                 "known_height_floor", "noise_floor_m")}}
                               for k, v in si.items()}
        pts = ob.backproject_body(depth, K, T)
        bodies = {i + 1: mask_points(depth, m, K, T)[0] for i, m in enumerate(masks)}
        dil = [mask_points(depth, cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, K, T)[0] for m in masks]
        # each arm's world leaves out only the objects that arm grasps; the other object stays an obstacle
        arm_of = {oid: arm_for(float(b[:, 1].mean())) for oid, b in bodies.items() if len(b)}
        for a in RR:
            ex = [dil[oid - 1] for oid, aa in arm_of.items() if aa == a]
            out.setdefault("world", {})[f"{run}|{a}"] = RR[a].set_world(
                table_top_z=top, points_body=pts, exclude_points=np.concatenate(ex) if ex else None)
        for method in methods:
            f = RUNS / run / "grasp_compare" / f"{method}{TAG}.json"
            if not f.exists():
                continue
            segs = json.loads(f.read_text())["segments"]
            for sid, payload in segs.items():
                oid = int(sid)
                body = bodies.get(oid)
                if body is None or len(body) < 30:
                    continue
                prof = object_profile(body)
                arm = arm_for(float(prof["c"][1]))
                R, gm = RR[arm], gms[arm]
                kd, _ = guard_chain12({sid: payload}, T, top, si, scene, box_default)
                kw, reasons = guard_chain12({sid: payload}, T, top, si, scene, box_wide)
                jaw_rej = []
                if BF:
                    from pipeline.grasp_guards import jaw_width_guard

                    kd, _ = jaw_width_guard(kd, depth=depth, masks=mask_by_sid, K=K, T_body_cam=T)
                    kw, jaw_rej = jaw_width_guard(kw, depth=depth, masks=mask_by_sid, K=K, T_body_cam=T)
                    if jaw_rej:
                        reasons["jaw width"] = len(jaw_rej)
                rec: Dict[str, Any] = {"run": run, "method": method, "object_id": oid,
                                       "label": labels[oid - 1] if oid - 1 < len(labels) else "", "arm": arm,
                                       "n_candidates": len(payload.get("grasps", [])), "guard_default_box": len(kd),
                                       "guard_wide_box": len(kw), "guard_rejections_wide": reasons,
                                       "jaw_guard_rejected": len(jaw_rej),
                                       "object_top_used": si.get(sid, {}).get("top_z")}
                if kw:
                    Tb = np.stack([c.T_base for c in kw])
                    t1 = time.perf_counter()
                    rr = R.reach(Tb, gm, symmetric=SYMMETRIC)
                    rec["curobo_ms"] = (time.perf_counter() - t1) * 1e3
                    rec["feasible_only_as_jaw_twin"] = int(sum(rr.feasible[i] and rr.flipped[i] for i in range(len(Tb)))) if SYMMETRIC else 0
                    rec.update({"ik_feasible": int(rr.ik_free.sum()), "ik_world_feasible": int(rr.ik_world.sum()),
                                "droop_compensated": int(rr.compensated.sum()), "collision_free": int(rr.feasible.sum()),
                                "in_default_box_and_feasible": int(sum(rr.feasible[i] for i, c in enumerate(kw)
                                                                       if any(c.key() == d.key() for d in kd)))})
                    rs: Dict[str, int] = {}
                    for x in rr.reason:
                        k = x.split(" (")[0] if x else "ok"
                        rs[k] = rs.get(k, 0) + 1
                    rec["curobo_reasons"] = rs
                    dev = [jaw_deviation_deg(t, prof["short"]) for t in Tb]
                    lw = [local_width(prof, t[:3, 3]) for t in Tb]
                    rec["jaw_dev_median_deg"] = float(np.median(dev))
                    rec["jaw_within_15deg_share"] = float(np.mean(np.asarray(dev) <= 15))
                    from pipeline.grasp_sampler import FINGER_MAX_GAP_M

                    wide = [i for i in range(len(kw)) if kw[i].width_m is not None and kw[i].width_m > FINGER_MAX_GAP_M]
                    rec["wider_than_jaw"] = len(wide)
                    rec["feasible_wider_than_jaw"] = int(sum(rr.feasible[i] for i in wide))
                    # rank order of the guard chain; a pose that would have to close wider than the jaws is skipped
                    feas = [i for i in range(len(kw)) if rr.feasible[i] and i not in wide]
                    rec["feasible_within_jaw"] = len(feas)
                    lab = getattr(rr, "branch", None) or ["normal" if rr.feasible[i] else "" for i in range(len(kw))]
                    rec["feasible_normal_branch"] = int(sum(lab[i] == "normal" for i in feas))
                    rec["feasible_folded_branch"] = int(sum(lab[i] == "folded" for i in feas))
                    if BF:  # normal branch first, in rank order; the folded branch only as a labelled fallback
                        feas = [i for i in feas if lab[i] == "normal"] + [i for i in feas if lab[i] != "normal"]
                    if feas and q_home.get(arm) is not None:
                        i0 = feas[0]
                        c0 = kw[i0]
                        solver = (rr.solver[i0] if getattr(rr, "solver", None) else None) or "branch"
                        pl = (R.plan_grasp(q_home[arm], R.fk(rr.q_cmd[i0][None]), solver=solver) if BF
                              else R.plan_grasp(q_home[arm], R.fk(rr.q_cmd[i0][None])))
                        rec["executed"] = {
                            "rank": i0, "score": c0.score, "tcp_xyz": [round(float(v), 4) for v in Tb[i0][:3, 3]],
                            "approach": [round(float(v), 3) for v in Tb[i0][:3, 2]],
                            "tilt_deg": round(math.degrees(math.acos(min(1.0, -float(Tb[i0][2, 2])))), 1),
                            "closing_width_mm": None if c0.width_m is None else round(c0.width_m * 1e3, 1),
                            "object_width_here_mm": round(lw[i0] * 1e3, 1),
                            "part": "handle" if lw[i0] < 0.025 else "body/head",
                            "jaw_dev_deg": round(dev[i0], 1), "residual_mm": round(float(rr.residual_mm[i0]), 2),
                            "jaw_twin_used": bool(rr.flipped[i0]) if rr.flipped is not None else False,
                            "branch": lab[i0], "solver": solver,
                            "fallback_folded": lab[i0] == "folded",
                            "source_reason": getattr(c0, "reason", "") if hasattr(c0, "reason") else "",
                            "q_cmd": [round(float(v), 4) for v in rr.q_cmd[i0]],
                            "plan": {k: pl.get(k) for k in ("success", "approach_success", "grasp_success", "lift_success",
                                                            "ms", "status", "n_waypoints")}}
                        same = [i for i in feas if ((rr.solver[i] if getattr(rr, "solver", None) else None) or "branch") == solver][:8]
                        Gc = R.fk(np.stack([rr.q_cmd[i] for i in same]))
                        pg = R.plan_grasp(q_home[arm], Gc, solver=solver) if BF else R.plan_grasp(q_home[arm], Gc)
                        rec["goalset_plan"] = {k: pg.get(k) for k in ("success", "ms", "goalset_index", "status")}
                        rec["feasible_widths_mm"] = [None if kw[i].width_m is None else round(kw[i].width_m * 1e3, 1)
                                                     for i in feas]
                        rec["feasible_jaw_dev_deg"] = [round(dev[i], 1) for i in feas]
                        rec["feasible_parts"] = ["handle" if lw[i] < 0.025 else "body/head" for i in feas]
                out["per"].append(rec)
                ex = rec.get("executed") or {}
                print(run, method, oid, rec["label"], arm, {k: rec.get(k) for k in (
                    "n_candidates", "guard_default_box", "guard_wide_box", "ik_feasible", "ik_world_feasible",
                    "droop_compensated", "collision_free")}, "exec", ex.get("tcp_xyz"), (ex.get("plan") or {}).get("success"),
                    flush=True)
    vram["after_reach_mib"] = _gpu_used_mib()
    # hybrid: per object, analytic first; GraspGen-X TRT only when no cuRobo-feasible analytic grasp in its top 10
    client = GraspGenX(runtime="trt")
    vram["curobo_x2+graspgenx_trt_mib"] = _gpu_used_mib()
    caps = {r: load_capture(r) for r in CAPS}

    def hybrid_frame(run, phase, rep):
        L, depth, K, masks, labels, _ = caps[run]
        si = _seg_info12(depth, masks, labels, K, T, top)
        t0 = time.perf_counter()
        per = []
        for i, m in enumerate(masks):
            ts = time.perf_counter()
            body = mask_points(depth, m, K, T)[0]
            arm = arm_for(float(body[:, 1].mean()))
            c = sample_mask_analytic(depth, m, K, T)
            kw, _ = guard_chain12({str(i + 1): _cand_payload(c)}, T, top, si, scene, box_wide)
            kw = kw[:10]
            ok = int(RR[arm].reach(np.stack([k.T_base for k in kw]), gms[arm], symmetric=SYMMETRIC).feasible.sum()) if kw else 0
            used, ok2 = "analytic", ok
            if ok == 0 and BF:
                from pipeline.reach_aware_sampler import sample_reachable_long

                c3, _inf = sample_reachable_long(depth, m, K, T, RR[arm], gms[arm], table_top_z=top, floor_z=floor)
                kw3, _ = guard_chain12({str(i + 1): _cand_payload(c3)}, T, top, si, scene, box_wide)
                if kw3:
                    ok = ok2 = int(RR[arm].reach(np.stack([k.T_base for k in kw3[:10]]), gms[arm],
                                                 symmetric=SYMMETRIC).feasible.sum())
                    used = "reach_aware"
            if ok == 0:
                c2 = sample_mask_graspgenx(depth, m, K, T, client=client)
                kw2, _ = guard_chain12({str(i + 1): _cand_payload(c2)}, T, top, si, scene, box_wide)
                kw2 = kw2[:10]
                ok2 = int(RR[arm].reach(np.stack([k.T_base for k in kw2]), gms[arm], symmetric=SYMMETRIC).feasible.sum()) if kw2 else 0
                used = "graspgenx_trt"
            per.append({"object_id": i + 1, "label": labels[i] if i < len(labels) else "", "arm": arm, "used": used,
                        "analytic_feasible_top10": ok, "final_feasible_top10": ok2,
                        "object_ms": (time.perf_counter() - ts) * 1e3})
        out["hybrid"].append({"run": run, "phase": phase, "rep": rep, "frame_ms": (time.perf_counter() - t0) * 1e3,
                              "objects": per})

    for i in range(WARMUP):
        hybrid_frame(CAPS[0], "warmup", i)
    for rep in range(REPEATS):
        for run in CAPS:
            hybrid_frame(run, "timed", rep)
    client.close()
    out["vram"] = vram
    for R in RR.values():
        R.close()
    (TMP / f"rows_reach12{TAG}{VTAG}.json").write_text(json.dumps(out, default=float))
    print("reach12 done; hybrid frame ms", _stats([h["frame_ms"] for h in out["hybrid"] if h["phase"] == "timed"]))


def step_envelope() -> None:
    """Where a straight-down grasp at the guard floor is feasible (cuRobo reach incl. droop + table + head),
    per arm, for the "branch" (§11) and "free" variants: how much reach dropping the branch limit adds."""
    from pipeline.curobo_reach import CuroboReach
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel

    top = table_top()
    _scene, _bd, _bw, floor = pipeline_boxes(top)
    xs = np.round(np.arange(0.05, 0.551, 0.02), 3)
    ys = np.round(np.arange(-0.40, 0.401, 0.02), 3)
    yaws = [0.0, 45.0, 90.0, 135.0]
    out: Dict[str, Any] = {"floor_z": floor, "x": xs.tolist(), "y": ys.tolist(), "jaw_yaws_deg": yaws, "grid": {}}
    for arm in ("left", "right"):
        gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm=arm))
        for variant in ("branch", "free"):
            R = CuroboReach(arm, variant=variant)
            R.set_world(table_top_z=top)
            poses, keys = [], []
            for ix, x in enumerate(xs):
                for iy, y in enumerate(ys):
                    for w in yaws:
                        a = math.radians(w)
                        poses.append(_tcp_pose([x, y, floor], (math.cos(a), math.sin(a)), 0.0))
                        keys.append((ix, iy))
            t0 = time.perf_counter()
            rr = R.reach(np.stack(poses), gm)
            G = np.zeros((len(xs), len(ys)), int)
            for (ix, iy), f in zip(keys, rr.feasible):
                G[ix, iy] += int(f)
            out["grid"][f"{arm}|{variant}"] = {"feasible_yaws": G.tolist(), "n_feasible": int(rr.feasible.sum()),
                                               "n_poses": len(poses), "ms": (time.perf_counter() - t0) * 1e3,
                                               "ik_free": int(rr.ik_free.sum())}
            R.close()
            cells = np.argwhere(G > 0)
            xr = (float(xs[cells[:, 0]].min()), float(xs[cells[:, 0]].max())) if len(cells) else None
            print(arm, variant, "feasible", int(rr.feasible.sum()), "/", len(poses), "cells", len(cells), "x range", xr, flush=True)
    (TMP / f"rows_envelope{TAG}.json").write_text(json.dumps(out))


def step_probe12() -> None:
    """Along each object's long axis: which straight-down / 15 deg grasps across it are feasible, and plans."""
    from pipeline import obstacles as ob
    from pipeline.curobo_reach import CuroboReach
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.grasp_sampler import load_T_body_cam, mask_points
    from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

    T = load_T_body_cam()
    top = table_top()
    _scene, _bd, _bw, floor = pipeline_boxes(top)
    run = CAPS[0]
    L, depth, K, masks, labels, _ = load_capture(run)
    allpts = np.concatenate([mask_points(depth, m, K, T)[0] for m in masks])
    out: Dict[str, Any] = {"run": run, "floor_z": floor, "variant": VARIANT, "objects": []}
    for i, m in enumerate(masks):
        body = mask_points(depth, m, K, T)[0]
        prof = object_profile(body)
        arm = arm_for(float(prof["c"][1]))
        gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm=arm))
        home = DEFAULT_HOME_XYZ if arm == "left" else (DEFAULT_HOME_XYZ[0], -DEFAULT_HOME_XYZ[1], DEFAULT_HOME_XYZ[2])
        R = CuroboReach(arm, variant=VARIANT)
        R.set_world(table_top_z=top)
        q_home = safe_home(R, gm, home)["q"]
        others = [mask_points(depth, mm, K, T)[0] for j, mm in enumerate(masks) if j != i]
        R.set_world(table_top_z=top, points_body=ob.backproject_body(depth, K, T), exclude_points=body)
        u0, u1 = prof["edges"][0], prof["edges"][-1]
        poses, meta = [], []
        for u in np.arange(u0 + 0.005, u1 - 0.004, 0.01):
            p = prof["c"][:2] + u * prof["ax"][:2]
            # both jaw directions: the jaw is symmetric, but a 180 deg turn of the hand is a different J7
            # (limited to +-88 deg), so either sign can be the only reachable one
            for flip in (0.0, 180.0):
                for dj in (-15.0, 0.0, 15.0):
                    a = math.atan2(prof["short"][1], prof["short"][0]) + math.radians(dj + flip)
                    for tilt in (0.0, 15.0):
                        poses.append(_tcp_pose([p[0], p[1], floor], (math.cos(a), math.sin(a)), tilt))
                        lw = local_width(prof, np.array([p[0], p[1], floor]))
                        meta.append({"u_mm": round(float(u) * 1e3, 1), "x": round(float(p[0]), 4), "y": round(float(p[1]), 4),
                                     "jaw_offset_deg": dj, "jaw_flip_deg": flip, "tilt_deg": tilt,
                                     "object_width_mm": round(lw * 1e3, 1)})
        rr = R.reach(np.stack(poses), gm)
        rr = R.reach(np.stack(poses), gm)
        feas = [k for k in range(len(poses)) if rr.feasible[k]]
        plans = []
        for k in (feas[:8] if q_home is not None else []):
            pl = R.plan_grasp(q_home, R.fk(rr.q_cmd[k][None]))
            plans.append({"i": k, **meta[k], **{kk: pl.get(kk) for kk in ("success", "ms", "status")}})
        out["objects"].append({"object_id": i + 1, "label": labels[i] if i < len(labels) else "", "arm": arm,
                               "n": len(poses), "feasible": len(feas), "timing_ms": rr.timing_ms,
                               "rows": [{**mm, "feasible": bool(rr.feasible[k]), "reason": rr.reason[k]}
                                        for k, mm in enumerate(meta)], "plans": plans})
        R.close()
        print(labels[i], arm, "feasible", len(feas), "/", len(poses), "plans", [(p["success"], round(p["ms"] or 0)) for p in plans], flush=True)
    (TMP / f"rows_probe12{TAG}{VTAG}.json").write_text(json.dumps(out, default=float))


def step_pose12() -> None:
    """FoundationPose: the remote (box mesh from pose.py, 114 x 34 x 11 mm) and the approximate brush mesh."""
    from pipeline.grasp_sampler import load_T_body_cam, mask_points
    from pipeline.pose import FoundationPoseTracker, box_mesh_path, rot_deg

    T = load_T_body_cam()
    meshes = {"brush": str(brush_mesh_path()), "remote control": str(box_mesh_path("remote"))}
    out: Dict[str, Any] = {"meshes": meshes, "rows": [], "poses": {}, "checks": []}
    n_track = int(os.environ.get("BENCH11_TRACK_N", 30))
    for rt in ("pytorch", "trt"):
        for lab, mesh in meshes.items():
            fp = FoundationPoseTracker(mesh, runtime=rt)
            ext = np.asarray(fp.mesh_extents) / 2
            for run in CAPS:
                L, depth, K, masks, labels, _ = load_capture(run)
                if lab not in labels:
                    continue
                m = masks[labels.index(lab)]
                for i in range(WARMUP + REPEATS):
                    Tc = fp.register(L, depth, m, K)
                    out["rows"].append({"runtime": rt, "object": lab, "run": run, "op": "register", "ms": fp.last_ms,
                                        "phase": "warmup" if (i < WARMUP and run == CAPS[0]) else "timed"})
                out["poses"][f"{rt}|{lab}|{run}"] = Tc.tolist()
                tr = []
                for i in range(WARMUP + n_track):
                    Tt = fp.track(L, depth, K)
                    if i >= WARMUP:
                        tr.append(Tt)
                    out["rows"].append({"runtime": rt, "object": lab, "run": run, "op": "track", "ms": fp.last_ms,
                                        "phase": "warmup" if i < WARMUP else "timed"})
                P = np.array([t[:3, 3] for t in tr])
                Tb = T @ Tc
                body = mask_points(depth, m, K, T)[0]
                prof = object_profile(body)
                ax = Tb[:3, int(np.argmax(ext))]
                yaw_fp = math.degrees(math.atan2(ax[1], ax[0]))
                yaw_pca = math.degrees(math.atan2(prof["ax"][1], prof["ax"][0]))
                corners = np.array([[sx * ext[0], sy * ext[1], sz * ext[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                zc = (Tb[:3, :3] @ corners.T).T[:, 2] + Tb[2, 3]
                # footprint check (remote only: its 114 x 34 mm footprint is the one known dimension)
                proj = (body[:, :2] - Tb[:2, 3]) @ np.stack([Tb[:2, int(np.argmax(ext))] /
                                                             np.linalg.norm(Tb[:2, int(np.argmax(ext))]),
                                                             np.array([-1, 1]) * Tb[:2, int(np.argmax(ext))][::-1] /
                                                             np.linalg.norm(Tb[:2, int(np.argmax(ext))])], 1)
                out["checks"].append({"runtime": rt, "object": lab, "run": run,
                                      "track_jitter_mm": float(np.linalg.norm(P - P.mean(0), axis=1).max() * 1e3),
                                      "track_jitter_deg": float(max(rot_deg(tr[0][:3, :3], t[:3, :3]) for t in tr)),
                                      "yaw_diff_vs_mask_deg": abs(((yaw_fp - yaw_pca) + 90) % 180 - 90),
                                      "centre_vs_mask_centroid_mm": float(np.linalg.norm(Tb[:2, 3] - body[:, :2].mean(0)) * 1e3),
                                      "bottom_minus_table_mm": float((zc.min() - table_top()) * 1e3),
                                      "tilt_from_table_deg": math.degrees(math.acos(min(1.0, abs(float(Tb[2, int(np.argmin(ext))]))))),
                                      "mask_extent_along_mesh_axes_mm": [float(np.percentile(proj[:, 0], 99) - np.percentile(proj[:, 0], 1)) * 1e3,
                                                                         float(np.percentile(proj[:, 1], 99) - np.percentile(proj[:, 1], 1)) * 1e3],
                                      "mask_centre_offset_along_mesh_axes_mm": [float(np.median(proj[:, 0])) * 1e3,
                                                                                float(np.median(proj[:, 1])) * 1e3]})
            out[f"peak_mib_{rt}_{lab}"] = fp.peak_mib
            fp.close()
    for k in list(out["poses"]):
        if k.startswith("pytorch|"):
            a = np.asarray(out["poses"][k])
            b = np.asarray(out["poses"].get("trt|" + k.split("|", 1)[1], a))
            out.setdefault("parity", []).append({"key": k.split("|", 1)[1], "dt_mm": float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1e3),
                                                 "dR_deg": rot_deg(a[:3, :3], b[:3, :3])})
    (TMP / f"rows_pose12{TAG}.json").write_text(json.dumps(out, default=float))
    for rt in ("pytorch", "trt"):
        for lab in meshes:
            sel = lambda op: [r["ms"] for r in out["rows"] if r["runtime"] == rt and r["object"] == lab and r["op"] == op and r["phase"] == "timed"]  # noqa: E731
            print(rt, lab, "register", _stats(sel("register")).get("median"), "track", _stats(sel("track")).get("median"))
    print("parity", out.get("parity"))


def step_analyse12() -> None:
    """§12 raw rows -> docs/grasp_pose_{timing,quality}{TAG}.csv + docs/grasp_pose_curobo{TAG}.json."""
    import csv
    import glob

    def load(name):
        f = TMP / f"{name}{TAG}.json"
        return json.loads(f.read_text()) if f.exists() else None

    timing = []
    for r in (load("rows_grasps") or {"rows": []})["rows"]:
        timing.append({"stage": "grasp_only", "method": r["method"], "run": r["run"], "phase": r["phase"], "rep": r["rep"],
                       "ms": r["grasp_ms"], "n_objects": r.get("n_objects", "")})
    cg = load("rows_cgn") or {"rows": []}
    for r in cg["rows"]:
        timing.append({"stage": "grasp_only", "method": "cgn", "run": r["run"], "phase": r["phase"], "rep": r["rep"], "ms": r["grasp_ms"]})
    for r in (load("rows_reachaware") or {"rows": []})["rows"]:
        timing.append({"stage": "grasp_only_incl_curobo", "method": "reach_aware", "run": r["run"], "phase": r["phase"],
                       "rep": r["rep"], "ms": r["grasp_ms"], "n_objects": r.get("n_objects", "")})
    e2e = load("rows_e2e") or {"rows": []}
    for r in e2e["rows"]:
        timing.append({"stage": "end_to_end", "method": r["method"], "run": r["run"], "phase": r["phase"], "rep": r["rep"],
                       "ms": r["e2e_ms"], "segment_ms": r["segment_ms"], "depth_ms": r["depth_ms"], "grasp_ms": r["grasp_ms"]})
    configs = {}
    for f in sorted(glob.glob(str(TMP / f"rows_reach12{TAG}*.json"))):
        cfg = Path(f).stem.replace(f"rows_reach12{TAG}", "") or "_main"
        configs[cfg[1:]] = json.loads(Path(f).read_text())
    for cfg, d in configs.items():
        for h in d["hybrid"]:
            timing.append({"stage": "hybrid_with_curobo", "method": f"hybrid[{cfg}]", "run": h["run"], "phase": h["phase"],
                           "rep": h["rep"], "ms": h["frame_ms"], "used": ";".join(f"{o['label']}:{o['used']}" for o in h["objects"])})
    pz = load("rows_pose12") or {"rows": []}
    for r in pz["rows"]:
        timing.append({"stage": f"pose_{r['op']}", "method": f"foundationpose_{r['runtime']}|{r['object']}", "run": r["run"],
                       "phase": r["phase"], "rep": "", "ms": r["ms"]})
    cols = ["stage", "method", "run", "phase", "rep", "ms", "n_objects", "segment_ms", "depth_ms", "grasp_ms", "used"]
    with (DOCS / f"grasp_pose_timing{TAG}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in timing:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    summary = {f"{st}|{m}": _stats([r["ms"] for r in timing if r["stage"] == st and r["method"] == m and r["phase"] == "timed"])
               for st, m in sorted({(r["stage"], r["method"]) for r in timing})}
    quality = []
    for cfg, d in configs.items():
        for r in d["per"]:
            e = r.get("executed") or {}
            pl = e.get("plan") or {}
            quality.append({"config": cfg, "run": r["run"], "label": r["label"], "method": r["method"], "arm": r["arm"],
                            "n_candidates": r["n_candidates"], "guard_default_box": r["guard_default_box"],
                            "guard_wide_box": r["guard_wide_box"], "ik_feasible": r.get("ik_feasible", 0),
                            "ik_world_feasible": r.get("ik_world_feasible", 0), "droop_compensated": r.get("droop_compensated", 0),
                            "collision_free": r.get("collision_free", 0), "feasible_within_jaw": r.get("feasible_within_jaw", 0),
                            "wider_than_jaw": r.get("wider_than_jaw", 0),
                            "feasible_only_as_jaw_twin": r.get("feasible_only_as_jaw_twin", 0),
                            "jaw_guard_rejected": r.get("jaw_guard_rejected", ""),
                            "feasible_normal_branch": r.get("feasible_normal_branch", ""),
                            "feasible_folded_branch": r.get("feasible_folded_branch", ""),
                            "exec_branch": e.get("branch", ""), "exec_solver": e.get("solver", ""),
                            "exec_fallback_folded": e.get("fallback_folded", ""),
                            "exec_q_cmd": json.dumps(e.get("q_cmd")) if e else "",
                            "jaw_dev_median_deg": r.get("jaw_dev_median_deg"), "curobo_ms": r.get("curobo_ms"),
                            "object_top_used_m": r.get("object_top_used"),
                            "exec_tcp_xyz": json.dumps(e.get("tcp_xyz")) if e else "", "exec_tilt_deg": e.get("tilt_deg"),
                            "exec_closing_width_mm": e.get("closing_width_mm"), "exec_object_width_mm": e.get("object_width_here_mm"),
                            "exec_part": e.get("part"), "exec_jaw_dev_deg": e.get("jaw_dev_deg"),
                            "exec_jaw_twin": e.get("jaw_twin_used"), "exec_planned": pl.get("success") if e else "",
                            "exec_plan_ms": pl.get("ms") if e else "", "exec_plan_status": pl.get("status", "") if e else "",
                            "goalset_planned": (r.get("goalset_plan") or {}).get("success", ""),
                            "guard_rejections": json.dumps(r.get("guard_rejections_wide", {})),
                            "curobo_reasons": json.dumps(r.get("curobo_reasons", {}))})
    with (DOCS / f"grasp_pose_quality{TAG}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(quality[0].keys()))
        w.writeheader()
        for r in quality:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    env = load("rows_envelope")
    env_sum = {}
    if env:
        xs, ys = np.array(env["x"]), np.array(env["y"])
        for k, g in env["grid"].items():
            G = np.array(g["feasible_yaws"]) > 0
            per_y = [[round(float(y), 2), float(xs[G[:, j]].min()), float(xs[G[:, j]].max())] for j, y in enumerate(ys) if G[:, j].any()]
            env_sum[k] = {"feasible": g["n_feasible"], "poses": g["n_poses"], "cells": int(G.sum()), "per_y_x_range": per_y,
                          "y_range": [per_y[0][0], per_y[-1][0]] if per_y else None}
    probes = {Path(f).stem.replace(f"rows_probe12{TAG}", "") or "_main": json.loads(Path(f).read_text())
              for f in sorted(glob.glob(str(TMP / f"rows_probe12{TAG}*.json")))}
    out = {"captures": CAPS, "prompt": PROMPT, "table_top_z_used": table_top(), "warmup_frames": WARMUP, "repeats": REPEATS,
           "timing_summary_ms": summary, "e2e_vram_mib": e2e.get("vram"), "cgn_peak_mib": cg.get("peak_mib"),
           "envelope": env_sum, "probe": {k[1:]: {"run": v["run"], "objects": [{kk: o[kk] for kk in ("label", "arm", "n", "feasible", "plans")}
                                                                       for o in v["objects"]]} for k, v in probes.items()},
           "reach_configs": {cfg: {"home": d.get("home"), "variant": d.get("variant"), "known": d.get("known_height_floor"),
                                   "arm_mode": d.get("arm_mode"), "heights": d.get("heights"), "vram": d.get("vram")}
                             for cfg, d in configs.items()},
           "pose": {k: v for k, v in (pz or {}).items() if k != "rows"}}
    (DOCS / f"grasp_pose_curobo{TAG}.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in summary.items():
        print(f"{k:60s} n={v.get('n')} med={v.get('median', 0):.1f} mean={v.get('mean', 0):.1f} std={v.get('std', 0):.1f} "
              f"min={v.get('min', 0):.1f} max={v.get('max', 0):.1f}")


def step_reachaware() -> None:
    """Reach-aware sampler (pipeline/reach_aware_sampler.py) on every object, left arm, branch-first cuRobo
    world per capture (target excluded). Timing includes its cuRobo reach call; writes grasp_compare/reach_aware."""
    import cv2

    from pipeline import obstacles as ob
    from pipeline.curobo_reach import BranchFirstReach
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.grasp_sampler import load_T_body_cam, mask_points
    from pipeline.reach_aware_sampler import sample_reachable_long

    T = load_T_body_cam()
    top = table_top()
    _scene, _bd, _bw, floor = pipeline_boxes(top)
    gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm="left"))
    R = BranchFirstReach("left")
    rows, info = [], {}
    caps = {r: load_capture(r) for r in CAPS}

    def frame(run, keep):
        L, depth, K, masks, labels, _ = caps[run]
        pts = ob.backproject_body(depth, K, T)
        segs, per = {}, []
        for i, m in enumerate(masks):
            body = mask_points(depth, cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, K, T)[0]
            R.set_world(table_top_z=top, points_body=pts, exclude_points=body)
            ts = time.perf_counter()
            c, inf = sample_reachable_long(depth, m, K, T, R, gm, table_top_z=top, floor_z=floor)
            per.append((time.perf_counter() - ts) * 1e3)
            segs[str(i + 1)] = _cand_payload(c)
            segs[str(i + 1)]["label"] = labels[i] if i < len(labels) else ""
            if keep:
                info[f"{run}|{i + 1}"] = {k: v for k, v in inf.items() if k != "timing_ms"}
        return per, segs

    for i in range(WARMUP):
        per, _ = frame(CAPS[0], False)
        rows.append({"method": "reach_aware", "run": CAPS[0], "phase": "warmup", "rep": i, "grasp_ms": sum(per)})
    for rep in range(REPEATS):
        for run in CAPS:
            per, segs = frame(run, rep == 0)
            rows.append({"method": "reach_aware", "run": run, "phase": "timed", "rep": rep, "grasp_ms": sum(per),
                         "n_objects": len(per), "n_grasps": sum(len(v["grasps"]) for v in segs.values())})
            if rep == 0:
                (RUNS / run / "grasp_compare" / f"reach_aware{TAG}.json").write_text(json.dumps({"segments": segs}))
    R.close()
    (TMP / f"rows_reachaware{TAG}.json").write_text(json.dumps({"rows": rows, "info": info}, default=float))
    print("reach_aware done", _stats([r["grasp_ms"] for r in rows if r["phase"] == "timed"]))
    for k, v in info.items():
        print(k, {kk: v.get(kk) for kk in ("elongation", "stations", "poses", "feasible", "skipped")}, v.get("best", [])[:1])

STEPS = {"geometry": step_geometry, "grasps": step_grasps, "cgn": step_cgn, "e2e": step_e2e,
         "reach": step_reach, "probe": step_probe, "pose": step_pose,
         "vram": step_vram, "analyse": step_analyse, "reach12": step_reach12, "envelope": step_envelope,
         "probe12": step_probe12, "pose12": step_pose12, "analyse12": step_analyse12,
         "reachaware": step_reachaware}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=sorted(STEPS), required=True)
    a = ap.parse_args()
    STEPS[a.step]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
