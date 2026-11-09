#!/usr/bin/env python3
"""TensorRT vs PyTorch: Fast-FoundationStereo and SAM 3.1, timing, parity, memory.

Every configuration runs in its own subprocess (so its GPU memory is measured alone):
  ffs:pytorch | ffs:trt                       FFS only (perception venv client -> FFS worker)
  e2e:<sam>:<ffs>  sam, ffs in {pytorch, trt}   SAM 3.1 -> FFS -> per-mask depth -> grasp sampler
  loop:<ffs>                                   YOLOE-26m conveyor step (sam3 venv), FFS concurrent
Warm-up frames (on the first capture) are excluded and logged. Outputs: docs/tensorrt_timing.{csv,json},
docs/tensorrt_parity.json, docs/tensorrt_mask_depth.csv; per capture <run>/trt_compare/.

  python3 scripts/bench_trt.py --all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bench_perception as BP  # noqa: E402  (scenes, ground-truth matching, mask I/O)

GSM_PY = ROOT / "Grounded-SAM-2" / ".venv" / "bin" / "python"
SAM3_PY = ROOT / "sam3" / ".venv" / "bin" / "python"
DOCS = ROOT / "docs"
RUNS = ROOT / "outputs" / "grasp_runs"

# fresh live captures of 2026-11-09 09:05 (new desk: glass cup + boxed LED pack)
BP.SCENES["desk_C"] = {"prompt": "cup. box.", "objects": [("cup", 510, 236), ("box", 298, 135)]}
BP.SCENES["desk_C_box_in_hand"] = {"prompt": "cup. box.", "objects": [("cup", 510, 236)]}
FRESH_TRT = {"20261109_090556": "desk_C", "20261109_090617": "desk_C", "20261109_090638": "desk_C_box_in_hand"}
BP.CAPTURES.update(FRESH_TRT)
CAPS = list(BP.CAPTURES)


def load_masks_path(path: Path):
    z = np.load(path, allow_pickle=True)
    shp = tuple(int(v) for v in z["shape"])
    masks = (np.unpackbits(z["masks"])[: int(np.prod(shp))].reshape(shp).astype(bool) if shp[0]
             else np.zeros(shp, bool))
    return list(z["labels"]), z["scores"], z["boxes"], masks


def _sync():
    import torch
    torch.cuda.synchronize()


def _out(run: str) -> Path:
    d = RUNS / run / "trt_compare"
    d.mkdir(exist_ok=True)
    return d


# --- configurations -------------------------------------------------------------------------

def cfg_ffs(rt: str, warmup: int, repeats: int) -> Dict[str, Any]:
    from pipeline.stereo_depth import FFSDepth

    ffs = FFSDepth(runtime=rt)
    assert ffs.runtime == rt, f"asked for {rt}, worker loaded {ffs.runtime}"
    frames = {r: BP._load(r) for r in CAPS}
    rows = []

    def one(run, phase, rep):
        L, R, P = frames[run]
        _sync(); t = time.perf_counter()
        depth, disp = ffs.depth(L, R, P)
        e2e = (time.perf_counter() - t) * 1e3
        rows.append({"cfg": f"ffs:{rt}", "run": run, "phase": phase, "rep": rep, "depth_e2e_ms": e2e,
                     "depth_inference_ms": float(ffs.last_ms)})
        if phase == "timed" and rep == 0:
            np.save(_out(run) / f"ffs_{rt}_disp.npy", disp.astype(np.float32))
            np.save(_out(run) / f"ffs_{rt}_depth.npy", depth.astype(np.float32))

    for i in range(warmup):
        one(CAPS[0], "warmup", i)
    for rep in range(repeats):
        for r in CAPS:
            one(r, "timed", rep)
    res = {"rows": rows, "worker_peak_mib": ffs.peak_mib, "model": ffs.model_path, "runtime": ffs.runtime}
    ffs.close()
    return res


def cfg_e2e(sam_rt: str, ffs_rt: str, warmup: int, repeats: int) -> Dict[str, Any]:
    from pipeline import calib as calib_mod
    from pipeline.grasp_sampler import load_T_body_cam, sample_mask
    from pipeline.mask_depth import camera_points, mask_depth
    from pipeline.segment import Sam31Segmenter
    from pipeline.stereo_depth import FFSDepth

    T = load_T_body_cam()
    seg = Sam31Segmenter(runtime=sam_rt)
    assert seg.runtime == sam_rt, f"asked for SAM {sam_rt}, worker loaded {seg.runtime}"
    ffs = FFSDepth(runtime=ffs_rt)
    assert ffs.runtime == ffs_rt
    frames = {r: BP._load(r) for r in CAPS}
    rows = []

    def one(run, phase, rep):
        L, R, P = frames[run]
        prompt = BP.SCENES[BP.CAPTURES[run]]["prompt"]
        K = calib_mod.get_rectified_K(P)
        t0 = time.perf_counter()
        segmap, labels, boxes, masks, scores = seg.run(L, prompt)
        t1 = time.perf_counter()
        depth, _ = ffs.depth(L, R, P)
        t2 = time.perf_counter()
        masks = np.asarray(masks, bool).reshape(-1, *L.shape[:2])
        C = camera_points(depth, K)
        union = masks.any(axis=0) if len(masks) else None
        for m in masks:
            mask_depth(depth, m, K, T, all_masks=union, C=C)
        t3 = time.perf_counter()
        for m in masks:
            sample_mask(depth, m, K, T, stride=2)
        t4 = time.perf_counter()
        rows.append({"cfg": f"e2e:{sam_rt}:{ffs_rt}", "run": run, "phase": phase, "rep": rep,
                     "segment_ms": (t1 - t0) * 1e3, "sam_image_ms": seg.last_ms.get("image"),
                     "sam_prompts_ms": seg.last_ms.get("prompts"), "sam_worker_ms": seg.last_ms.get("total"),
                     "depth_e2e_ms": (t2 - t1) * 1e3, "depth_inference_ms": float(ffs.last_ms),
                     "mask_depth_ms": (t3 - t2) * 1e3, "grasp_ms": (t4 - t3) * 1e3, "e2e_ms": (t4 - t0) * 1e3,
                     "n_masks": len(labels)})
        if phase == "timed" and rep == 0 and ffs_rt == "trt":
            BP._save_masks(run, "_tmp", labels, scores, boxes, masks)
            (RUNS / run / "seg_compare" / "_tmp.npz").replace(_out(run) / f"sam31_{sam_rt}.npz")

    for i in range(warmup):
        one(CAPS[0], "warmup", i)
    for rep in range(repeats):
        for r in CAPS:
            one(r, "timed", rep)
    res = {"rows": rows, "sam_worker_peak_mib": seg.peak_mib, "ffs_worker_peak_mib": ffs.peak_mib,
           "sam_model": seg.model}
    seg.close()
    ffs.close()
    return res


def cfg_loop(ffs_rt: str, warmup: int, repeats: int) -> Dict[str, Any]:
    os.environ["OPENARM_FFS_RUNTIME"] = ffs_rt
    from pipeline.conveyor_loop import ConveyorPerception

    frames = {r: BP._load(r) for r in CAPS}
    cps: Dict[str, Any] = {}
    shared = None
    rows = []

    def get(prompt):
        nonlocal shared
        if prompt not in cps:
            cp = ConveyorPerception(classes=[c.strip() for c in prompt.split(".") if c.strip()],
                                    depth=shared is None)
            if shared is None:
                shared = cp.depth_model
            cp.depth_model = shared
            cps[prompt] = cp
        return cps[prompt]

    def one(run, phase, rep):
        L, R, P = frames[run]
        cp = get(BP.SCENES[BP.CAPTURES[run]]["prompt"])
        _sync(); t = time.perf_counter()
        out = cp.process(L, R, P)
        _sync()
        tm = out.timings_ms
        rows.append({"cfg": f"loop:{ffs_rt}", "run": run, "phase": phase, "rep": rep, "segment_ms": tm["segment"],
                     "depth_e2e_ms": tm["depth"], "depth_inference_ms": tm["depth_inference"],
                     "mask_depth_ms": tm["mask_depth"], "e2e_ms": (time.perf_counter() - t) * 1e3,
                     "n_masks": len(out.detections)})

    for i in range(warmup):
        one(CAPS[0], "warmup", i)
    for rep in range(repeats):
        for r in CAPS:
            one(r, "timed", rep)
    assert shared.runtime == ffs_rt
    res = {"rows": rows, "ffs_worker_peak_mib": shared.peak_mib}
    for cp in cps.values():
        cp.depth_model = None
    shared.close()
    return res


def cfg_feat(warmup: int, repeats: int) -> Dict[str, Any]:
    """SAM 3.1 image trunk: PyTorch (production, bf16) vs the TensorRT engine, same input."""
    import cv2
    import torch
    from PIL import Image

    sys.path.insert(0, str(ROOT / "pipeline"))
    from seg_worker import SAM31_ENGINE, Sam31Runner
    from trt_runner import TrtEngine

    r = Sam31Runner(runtime="pytorch", dtype="bf16")
    trunk = r.model.backbone.vision_backbone.trunk
    eng = TrtEngine(SAM31_ENGINE)
    xs = {}
    for run in CAPS:
        img = Image.fromarray(cv2.imread(str(RUNS / run / "left.png"))[:, :, ::-1].copy())
        cap: Dict[str, Any] = {}
        h = trunk.register_forward_hook(lambda m, i, o: cap.update(x=i[0].detach().clone()))
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            r.proc.set_image(img)
        h.remove()
        xs[run] = cap["x"]
    rows, feats = [], {}

    def one(run, phase, rep):
        x = xs[run]
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            y = trunk(x)[-1].float()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        z = eng({eng.inputs[0]: x.float()})[eng.outputs[0]].float()
        torch.cuda.synchronize(); t2 = time.perf_counter()
        rows.append({"cfg": "feat", "run": run, "phase": phase, "rep": rep,
                     "trunk_pytorch_ms": (t1 - t) * 1e3, "trunk_trt_ms": (t2 - t1) * 1e3})
        if phase == "timed" and rep == 0:
            feats[run] = {"cosine": float(torch.nn.functional.cosine_similarity(z.flatten(), y.flatten(), dim=0)),
                          "rel_l2": float((z - y).norm() / y.norm()), "max_abs": float((z - y).abs().max())}

    for i in range(warmup):
        one(CAPS[0], "warmup", i)
    for rep in range(repeats):
        for run in CAPS:
            one(run, "timed", rep)
    return {"rows": rows, "features": feats, "engine": str(SAM31_ENGINE),
            "engine_device_mib": eng.device_memory_mib()}


CONFIGS = {"feat": SAM3_PY, "ffs:pytorch": GSM_PY, "ffs:trt": GSM_PY,
           "e2e:pytorch:pytorch": GSM_PY, "e2e:pytorch:trt": GSM_PY, "e2e:trt:trt": GSM_PY,
           "loop:pytorch": SAM3_PY, "loop:trt": SAM3_PY}


def run_cfg(name: str, warmup: int, repeats: int) -> Dict[str, Any]:
    kind, *a = name.split(":")
    if kind == "feat":
        return cfg_feat(warmup, repeats)
    if kind == "ffs":
        return cfg_ffs(a[0], warmup, repeats)
    if kind == "e2e":
        return cfg_e2e(a[0], a[1], warmup, repeats)
    return cfg_loop(a[0], warmup, repeats)


# --- GPU memory sampling --------------------------------------------------------------------

def _gpu_used() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def _others() -> str:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    return "; ".join(ln for ln in out.strip().splitlines() if "robot-integration" not in ln and ln)


def drive(warmup: int, repeats: int, configs: List[str]) -> Dict[str, Any]:
    res: Dict[str, Any] = {"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "captures": CAPS, "warmup": warmup,
                           "repeats": repeats, "configs": {}}
    for name in configs:
        py = CONFIGS[name]
        base = _gpu_used()
        others_before = _others()
        samples: List[int] = []
        stop = threading.Event()

        def poll():
            while not stop.is_set():
                try:
                    samples.append(_gpu_used())
                except Exception:  # noqa: BLE001
                    pass
                stop.wait(0.2)

        th = threading.Thread(target=poll, daemon=True)
        th.start()
        tmp = Path(f"/tmp/bench_trt_{name.replace(':', '_')}.json")
        t = time.time()
        p = subprocess.run([str(py), str(Path(__file__).resolve()), "--cfg", name, "--out", str(tmp),
                            "--warmup", str(warmup), "--repeats", str(repeats)], cwd=str(ROOT),
                           capture_output=True, text=True)
        stop.set()
        th.join()
        if p.returncode != 0:
            raise RuntimeError(f"{name} failed:\n{p.stderr[-3000:]}")
        r = json.loads(tmp.read_text())
        r.update({"gpu_baseline_mib": base, "gpu_peak_mib": max(samples) if samples else None,
                  "gpu_peak_over_baseline_mib": (max(samples) - base) if samples else None,
                  "wall_s": time.time() - t, "other_gpu_processes_before": others_before,
                  "other_gpu_processes_after": _others()})
        res["configs"][name] = r
        print(f"{name}: done in {r['wall_s']:.0f} s, peak {r['gpu_peak_mib']} MiB "
              f"(+{r['gpu_peak_over_baseline_mib']} over {base})", flush=True)
    return res


# --- analysis -------------------------------------------------------------------------------

def _stats(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v),
            "std": statistics.stdev(v) if len(v) > 1 else 0.0, "min": min(v), "max": max(v)} if v else {"n": 0}


def analyse(res: Dict[str, Any], tag: str = "") -> None:
    import cv2

    from pipeline import calib as calib_mod
    from pipeline.grasp_sampler import load_T_body_cam
    from pipeline.mask_depth import camera_points, mask_depth

    T = load_T_body_cam()
    # timing stats
    stats: Dict[str, Any] = {}
    allrows = []
    for name, r in res["configs"].items():
        rows = r["rows"]
        allrows += rows
        tr = [x for x in rows if x["phase"] == "timed"]
        keys = [k for k in tr[0] if k.endswith("_ms")]
        if name == "feat":
            res["feature_parity"] = r.get("features")
        stats[name] = {k: _stats([x.get(k) for x in tr]) for k in keys}
        stats[name]["warmup_e2e_ms"] = [x.get("e2e_ms", x.get("depth_e2e_ms", x.get("trunk_trt_ms"))) for x in rows
                                        if x["phase"] == "warmup"]
    res["stats"] = stats
    (DOCS / f"tensorrt{tag}_timing.json").write_text(json.dumps(res, indent=2, default=float))
    keys = sorted({k for x in allrows for k in x})
    with (DOCS / f"tensorrt{tag}_timing.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cfg", "run", "phase", "rep"] + [k for k in keys if k not in ("cfg", "run", "phase", "rep")])
        w.writeheader()
        for x in allrows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in x.items()})

    # parity
    par: Dict[str, Any] = {"ffs": {}, "sam31": {}}
    disp_all, med_px, p95_px, max_px, agree = [], [], [], [], []
    depth_rows: List[Dict[str, Any]] = []
    sam_depth: List[Dict[str, Any]] = []
    sam_rec = {"pytorch": [0, 0], "trt": [0, 0]}
    ious, sdiff, n_mismatch = [], [], 0
    for run in CAPS:
        d = RUNS / run / "trt_compare"
        P = json.loads((RUNS / run / "params.json").read_text())
        K = calib_mod.get_rectified_K(P)
        a, b = np.load(d / "ffs_trt_disp.npy"), np.load(d / "ffs_pytorch_disp.npy")
        va, vb = a > 0, b > 0
        both = va & vb
        diff = np.abs(a - b)[both]
        rec = {"median_px": float(np.median(diff)), "p95_px": float(np.percentile(diff, 95)),
               "p99_px": float(np.percentile(diff, 99)), "max_px": float(diff.max()),
               "frac_gt_1px": float((diff > 1).mean()), "valid_agreement": float((va == vb).mean())}
        par["ffs"][run] = rec
        med_px.append(rec["median_px"]); p95_px.append(rec["p95_px"]); max_px.append(rec["max_px"]); agree.append(rec["valid_agreement"])
        disp_all.append(diff)
        # SAM 3.1 trt vs pytorch, and per-mask FFS depth trt vs pytorch on the PyTorch SAM masks
        segs = {rt: load_masks_path(d / f"sam31_{rt}.npz") for rt in ("pytorch", "trt")}
        mt = {rt: BP.match(run, segs[rt][0], segs[rt][3]) for rt in segs}
        for rt in segs:
            sam_rec[rt][0] += mt[rt]["tp"]
            sam_rec[rt][1] += mt[rt]["n_gt"]
        cap_iou = []
        for j, (hp, ht) in enumerate(zip(mt["pytorch"]["hits"], mt["trt"]["hits"])):
            if hp is None or ht is None:
                continue
            mp, mtr = segs["pytorch"][3][hp], segs["trt"][3][ht]
            cap_iou.append(float((mp & mtr).sum() / max((mp | mtr).sum(), 1)))
            sdiff.append(float(segs["trt"][1][ht] - segs["pytorch"][1][hp]))
        ious += cap_iou
        n_mismatch += abs(len(segs["trt"][0]) - len(segs["pytorch"][0]))
        par["sam31"][run] = {"n_pytorch": len(segs["pytorch"][0]), "n_trt": len(segs["trt"][0]),
                             "tp_pytorch": mt["pytorch"]["tp"], "tp_trt": mt["trt"]["tp"], "n_gt": mt["pytorch"]["n_gt"],
                             "fp_pytorch": len(mt["pytorch"]["fp_idx"]), "fp_trt": len(mt["trt"]["fp_idx"]),
                             "iou_matched": cap_iou}
        dt, dp = np.load(d / "ffs_trt_depth.npy"), np.load(d / "ffs_pytorch_depth.npy")
        Cs = camera_points(dt, K)
        for j, (hp, ht) in enumerate(zip(mt["pytorch"]["hits"], mt["trt"]["hits"])):
            if hp is None or ht is None:
                continue
            up = segs["pytorch"][3].any(axis=0)
            ut = segs["trt"][3].any(axis=0)
            a_ = mask_depth(dt, segs["pytorch"][3][hp], K, T, all_masks=up, C=Cs)
            b_ = mask_depth(dt, segs["trt"][3][ht], K, T, all_masks=ut, C=Cs)
            sam_depth.append({"run": run, "gt": mt["pytorch"]["gt"][j],
                              "z_pytorch_mask_mm": a_.get("depth_eroded_median_mm"),
                              "z_trt_mask_mm": b_.get("depth_eroded_median_mm"),
                              "z_diff_mm": (b_.get("depth_eroded_median_mm") or 0) - (a_.get("depth_eroded_median_mm") or 0),
                              "h_diff_mm": ((b_.get("height_median_mm") - a_.get("height_median_mm"))
                                            if a_.get("height_valid") and b_.get("height_valid") else None)})
        Ct, Cp = camera_points(dt, K), camera_points(dp, K)
        labels, scores, boxes, masks = segs["pytorch"]
        union = masks.any(axis=0) if len(masks) else None
        for i in range(len(labels)):
            rt_ = mask_depth(dt, masks[i], K, T, all_masks=union, C=Ct)
            rp_ = mask_depth(dp, masks[i], K, T, all_masks=union, C=Cp)
            row = {"run": run, "object_id": i + 1, "label": str(labels[i]), "score": float(scores[i]),
                   "mask_px": rp_["mask_px"], "erosion": rp_["erosion"],
                   "valid_frac_pytorch": rp_["valid_frac_full"], "valid_frac_trt": rt_["valid_frac_full"]}
            for k in ("depth_eroded_median_mm", "depth_eroded_mean_mm", "depth_eroded_std_mm",
                      "depth_eroded_p5_mm", "depth_eroded_p95_mm", "depth_full_median_mm",
                      "centroid_cam_x_mm", "centroid_cam_y_mm", "centroid_cam_z_mm", "height_median_mm",
                      "height_p95_mm"):
                row[f"{k}_pytorch"] = rp_.get(k)
                row[f"{k}_trt"] = rt_.get(k)
                if rp_.get(k) is not None and rt_.get(k) is not None:
                    row[f"{k}_diff"] = rt_[k] - rp_[k]
            row["height_valid_both"] = bool(rp_.get("height_valid") and rt_.get("height_valid"))
            depth_rows.append(row)
    alld = np.concatenate(disp_all)
    par["ffs_summary"] = {"frames": len(CAPS), "pixels": int(alld.size), "median_px": float(np.median(alld)),
                          "p95_px": float(np.percentile(alld, 95)), "p99_px": float(np.percentile(alld, 99)),
                          "max_px": float(alld.max()), "frac_gt_1px": float((alld > 1).mean()),
                          "per_frame_median_px_max": max(med_px), "per_frame_p95_px_max": max(p95_px),
                          "valid_agreement_min": min(agree)}
    dz = [r["depth_eroded_median_mm_diff"] for r in depth_rows if "depth_eroded_median_mm_diff" in r]
    dh = [r["height_median_mm_diff"] for r in depth_rows if r["height_valid_both"] and "height_median_mm_diff" in r]
    par["ffs_mask_depth_summary"] = {"objects": len(dz), "abs_median_mm": float(np.median(np.abs(dz))),
                                     "abs_p95_mm": float(np.percentile(np.abs(dz), 95)), "abs_max_mm": float(np.max(np.abs(dz))),
                                     "height_objects": len(dh), "height_abs_median_mm": float(np.median(np.abs(dh))),
                                     "height_abs_max_mm": float(np.max(np.abs(dh)))}
    par["sam31_summary"] = {"gt_objects": sam_rec["pytorch"][1], "recall_pytorch": sam_rec["pytorch"][0],
                            "recall_trt": sam_rec["trt"][0], "matched_pairs": len(ious),
                            "iou_median": float(np.median(ious)) if ious else None,
                            "iou_min": float(np.min(ious)) if ious else None,
                            "score_diff_abs_median": float(np.median(np.abs(sdiff))) if sdiff else None,
                            "score_diff_abs_max": float(np.max(np.abs(sdiff))) if sdiff else None,
                            "detection_count_mismatches": n_mismatch}
    zd = [abs(r["z_diff_mm"]) for r in sam_depth]
    hd = [abs(r["h_diff_mm"]) for r in sam_depth if r["h_diff_mm"] is not None]
    par["sam31_mask_depth"] = {"objects": len(zd), "z_abs_median_mm": float(np.median(zd)) if zd else None,
                               "z_abs_max_mm": float(np.max(zd)) if zd else None,
                               "height_objects": len(hd), "h_abs_median_mm": float(np.median(hd)) if hd else None,
                               "h_abs_max_mm": float(np.max(hd)) if hd else None, "rows": sam_depth}
    if res.get("feature_parity"):
        fp = res["feature_parity"]
        par["sam31_feature_parity"] = {"frames": len(fp), "cosine_min": min(v["cosine"] for v in fp.values()),
                                       "cosine_median": float(np.median([v["cosine"] for v in fp.values()])),
                                       "rel_l2_median": float(np.median([v["rel_l2"] for v in fp.values()])),
                                       "per_frame": fp}
    (DOCS / f"tensorrt{tag}_parity.json").write_text(json.dumps(par, indent=2, default=float))
    cols = sorted({k for r in depth_rows for k in r}, key=lambda k: (k not in ("run", "object_id", "label", "score", "mask_px", "erosion"), k))
    with (DOCS / f"tensorrt{tag}_mask_depth.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in depth_rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cfg", choices=list(CONFIGS))
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--configs", nargs="+", default=[c for c in CONFIGS if c != "feat"])
    ap.add_argument("--tag", default="", help="suffix for the docs/tensorrt<tag>_* outputs")
    a = ap.parse_args()
    if a.cfg:
        a.out.write_text(json.dumps(run_cfg(a.cfg, a.warmup, a.repeats), default=float))
        return 0
    if a.all:
        res = drive(a.warmup, a.repeats, a.configs)
        Path(f"/tmp/bench_trt_all{a.tag}.json").write_text(json.dumps(res, default=float))
        return subprocess.run([str(GSM_PY), str(Path(__file__).resolve()), "--analyse", "--tag", a.tag],
                              cwd=str(ROOT)).returncode
    if a.analyse:
        analyse(json.loads(Path(f"/tmp/bench_trt_all{a.tag}.json").read_text()), a.tag)
        print("analysis written")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
