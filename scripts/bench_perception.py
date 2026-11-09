#!/usr/bin/env python3
"""SAM 3.1 vs GroundingDINO+SAM2 vs YOLOE-26, each feeding FFS depth: masks, timing, depth.

Parts (``--all`` runs them in the right venvs, then ``--analyse``):
  --part gsm   (Grounded-SAM-2/.venv) GDINO+SAM2 in-process, SAM 3.1 through its worker,
               FFS through its worker; per-stage and end-to-end timing of the two
               open-vocabulary pipelines (segment -> FFS -> per-mask depth -> grasp sampler)
  --part yolo  (sam3/.venv) YOLOE-26 segmentation timing, and the conveyor loop step
               (YOLOE concurrently with FFS -> per-mask depth) on the same frames
  --analyse    recall / false positives against hand-checked object points, mask IoU,
               remote footprint, per-mask depth CSV, timing statistics

Each part saves masks to <run>/seg_compare/{sam31,gdino_sam2,yoloe}.npz and FFS depth
to <run>/seg_compare/ffs_depth.npy. Timed frames: every capture x --repeats, after
--warmup frames on the first capture (excluded, but logged).

Outputs: docs/sam31_yolo26_timing.{csv,json}, docs/sam31_yolo26_masks.csv,
docs/sam31_yolo26_detection.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GSM_PY = ROOT / "Grounded-SAM-2" / ".venv" / "bin" / "python"
SAM3_PY = ROOT / "sam3" / ".venv" / "bin" / "python"
DOCS = ROOT / "docs"
RUNS = ROOT / "outputs" / "grasp_runs"

# Hand-checked object points (u, v) per scene: one pixel on each real object of the prompted
# classes. Checked on the images (crops in the report), independent of the models under test.
SCENES: Dict[str, Dict[str, Any]] = {
    "remote_tape": {"prompt": "remote control. tape.",
                    "objects": [("remote control", 203, 293), ("tape", 343, 261)]},
    "box_remote": {"prompt": "remote control. cardboard box.",
                   "objects": [("remote control", 253, 288), ("cardboard box", 350, 320)]},
    # 06:55-07:01: four red cups, scissors
    "desk_A": {"prompt": "scissors. red flower.",
               "objects": [("scissors", 491, 205), ("red flower", 414, 133), ("red flower", 451, 179),
                           ("red flower", 469, 240), ("red flower", 504, 239)]},
    # 07:28 on: one red cup moved from (469,240) to (444,205); an orange cup took its place
    "desk_B": {"prompt": "scissors. red flower.",
               "objects": [("scissors", 491, 205), ("red flower", 414, 133), ("red flower", 451, 179),
                           ("red flower", 444, 205), ("red flower", 504, 239)]},
}
CAPTURES: Dict[str, str] = {
    "20261105_020554": "remote_tape", "20261101_075536": "box_remote",
    "20261109_065510": "desk_A", "20261109_065539": "desk_A", "20261109_065558": "desk_A",
    "20261109_065617": "desk_A", "20261109_065656": "desk_A", "20261109_065714": "desk_A",
    "20261109_065731": "desk_A", "20261109_070119": "desk_A", "20261109_070139": "desk_A",
    "20261109_072823": "desk_B", "20261109_073304": "desk_B", "20261109_073328": "desk_B",
    "20261109_073350": "desk_B",
}
RECORDED = {"20261105_020554", "20261101_075536"}
FRESH = {"20261109_072823", "20261109_073304", "20261109_073328", "20261109_073350"}
REMOTE_GT_MM = (114.0, 34.0)


def _load(run: str):
    import cv2

    d = RUNS / run
    return (cv2.imread(str(d / "left.png")), cv2.imread(str(d / "right.png")),
            json.loads((d / "params.json").read_text()))


def _save_masks(run: str, name: str, labels, scores, boxes, masks) -> None:
    d = RUNS / run / "seg_compare"
    d.mkdir(exist_ok=True)
    m = np.asarray(masks, bool)
    np.savez_compressed(d / f"{name}.npz", labels=np.asarray(labels, dtype=object), scores=np.asarray(scores, np.float32),
                        boxes=np.asarray(boxes, np.float32).reshape(-1, 4),
                        masks=np.packbits(m.reshape(-1)) if m.size else np.zeros(0, np.uint8),
                        shape=np.asarray(m.shape if m.size else (0, 400, 640)))


def load_masks(run: str, name: str):
    z = np.load(RUNS / run / "seg_compare" / f"{name}.npz", allow_pickle=True)
    shp = tuple(int(v) for v in z["shape"])
    n = shp[0]
    masks = (np.unpackbits(z["masks"])[: int(np.prod(shp))].reshape(shp).astype(bool) if n
             else np.zeros(shp, bool))
    return list(z["labels"]), z["scores"], z["boxes"], masks


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


# --- part: gsm --------------------------------------------------------------------------

def part_gsm(runs: List[str], warmup: int, repeats: int) -> Dict[str, Any]:
    import torch

    from pipeline import calib as calib_mod
    from pipeline.grasp_sampler import load_T_body_cam, sample_mask
    from pipeline.mask_depth import camera_points, mask_depth
    from pipeline.segment import Sam31Segmenter, Segmenter
    from pipeline.stereo_depth import FFSDepth

    T = load_T_body_cam()
    ffs = FFSDepth()
    gd = Segmenter()
    s31 = Sam31Segmenter()
    frames = {r: _load(r) for r in runs}

    def gdino_only(left, prompt):
        import cv2
        rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        return gd._pipe.detect_and_segment(rgb, prompt=prompt if prompt.endswith(".") else prompt + ".",
                                           box_threshold=gd.box_threshold, text_threshold=gd.text_threshold,
                                           segment=False)

    rows: List[Dict[str, Any]] = []

    def one(run: str, phase: str, rep: int) -> None:
        left, right, params = frames[run]
        prompt = SCENES[CAPTURES[run]]["prompt"]
        K = calib_mod.get_rectified_K(params)
        # FFS once per frame (shared by both pipelines' depth stage timing)
        _sync(); t = time.perf_counter()
        depth, _ = ffs.depth(left, right, params)
        _sync(); ffs_e2e = (time.perf_counter() - t) * 1e3
        ffs_inf = float(ffs.last_ms)
        for name, seg in (("gdino_sam2", gd), ("sam31", s31)):
            rec: Dict[str, Any] = {"run": run, "phase": phase, "rep": rep, "pipeline": name}
            _sync(); t0 = time.perf_counter()
            segmap, labels, boxes, masks, scores = seg.run(left, prompt)
            _sync(); t1 = time.perf_counter()
            if masks is None or len(labels) == 0:
                masks = np.zeros((0, *left.shape[:2]), bool)
                boxes, scores = np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
            masks = np.asarray(masks).astype(bool).reshape(-1, *left.shape[:2])
            # depth stage: a fresh FFS call so the e2e wall time is real, not reused
            depth_i, _ = ffs.depth(left, right, params)
            _sync(); t2 = time.perf_counter()
            C = camera_points(depth_i, K)
            union = np.asarray(masks).any(axis=0) if len(labels) else None
            for i in range(len(labels)):
                mask_depth(depth_i, np.asarray(masks[i]), K, T, all_masks=union, C=C)
            t3 = time.perf_counter()
            n_g = 0
            for i in range(len(labels)):
                n_g += len(sample_mask(depth_i, np.asarray(masks[i]), K, T, stride=2))
            t4 = time.perf_counter()
            rec.update({"segment_ms": (t1 - t0) * 1e3, "depth_ms": (t2 - t1) * 1e3,
                        "depth_inference_ms": float(ffs.last_ms), "mask_depth_ms": (t3 - t2) * 1e3,
                        "grasp_ms": (t4 - t3) * 1e3, "e2e_ms": (t4 - t0) * 1e3, "n_masks": len(labels),
                        "n_grasps": n_g})
            if name == "sam31":
                rec["sam31_image_ms"] = s31.last_ms.get("image")
                rec["sam31_prompts_ms"] = s31.last_ms.get("prompts")
                rec["sam31_worker_ms"] = s31.last_ms.get("total")
            else:
                _sync(); td = time.perf_counter()
                gdino_only(left, prompt)
                _sync()
                rec["gdino_ms"] = (time.perf_counter() - td) * 1e3
                rec["sam2_ms_derived"] = rec["segment_ms"] - rec["gdino_ms"]
            rows.append(rec)
            if phase == "timed" and rep == 0:
                _save_masks(run, name, labels, scores, boxes, masks)
        if phase == "timed" and rep == 0:
            (RUNS / run / "seg_compare").mkdir(exist_ok=True)
            np.save(RUNS / run / "seg_compare" / "ffs_depth.npy", depth.astype(np.float32))
        rows.append({"run": run, "phase": phase, "rep": rep, "pipeline": "ffs_alone",
                     "depth_ms": ffs_e2e, "depth_inference_ms": ffs_inf})

    for i in range(warmup):
        one(runs[0], "warmup", i)
    for rep in range(repeats):
        for r in runs:
            one(r, "timed", rep)
    out = {"rows": rows, "sam31_model": s31.model, "sam31_dtype": s31.dtype,
           "sam31_threshold": s31.threshold, "gdino": "IDEA-Research/grounding-dino-tiny, box 0.35 text 0.25",
           "sam2": "sam2.1_hiera_tiny", "ffs_model": ffs.model_path, "torch_gsm": torch.__version__,
           "sam31_worker_peak_mib": s31.peak_mib, "ffs_worker_peak_mib": ffs.peak_mib,
           "gsm_process_peak_mib": torch.cuda.max_memory_allocated() / 2 ** 20}
    s31.close()
    ffs.close()
    return out


# --- part: yolo -------------------------------------------------------------------------

def part_yolo(runs: List[str], warmup: int, repeats: int, model: str) -> Dict[str, Any]:
    import torch

    from pipeline.conveyor_loop import ConveyorPerception

    frames = {r: _load(r) for r in runs}
    cps: Dict[str, Any] = {}
    shared_depth = None

    def get_cp(prompt: str):
        nonlocal shared_depth
        if prompt not in cps:
            classes = [c.strip() for c in prompt.split(".") if c.strip()]
            cp = ConveyorPerception(model, classes, depth=shared_depth is None, grasps=True)
            if shared_depth is None:
                shared_depth = cp.depth_model
            else:
                cp.depth_model = shared_depth
            cps[prompt] = cp
        return cps[prompt]

    rows: List[Dict[str, Any]] = []

    def one(run: str, phase: str, rep: int) -> None:
        left, right, params = frames[run]
        cp = get_cp(SCENES[CAPTURES[run]]["prompt"])
        _sync(); t = time.perf_counter()
        labels, scores, boxes, masks = cp.segment(left)
        _sync(); seg_alone = (time.perf_counter() - t) * 1e3
        _sync(); t = time.perf_counter()
        out = cp.process(left, right, params)
        _sync(); step = (time.perf_counter() - t) * 1e3
        tm = out.timings_ms
        rows.append({"run": run, "phase": phase, "rep": rep, "pipeline": "yoloe_loop",
                     "segment_alone_ms": seg_alone, "segment_ms": tm["segment"], "depth_ms": tm["depth"],
                     "depth_inference_ms": tm["depth_inference"], "mask_depth_ms": tm["mask_depth"],
                     "grasp_ms": tm["grasp"], "e2e_ms": step, "n_masks": len(out.detections),
                     "n_grasps": sum(len(d.grasps) for d in out.detections)})
        if phase == "timed" and rep == 0:
            _save_masks(run, "yoloe", [d.label for d in out.detections], [d.score for d in out.detections],
                        [d.box for d in out.detections], [d.mask for d in out.detections])

    for i in range(warmup):
        one(runs[0], "warmup", i)
    for rep in range(repeats):
        for r in runs:
            one(r, "timed", rep)
    res = {"rows": rows, "yolo_model": model, "torch_sam3": torch.__version__,
           "yolo_process_peak_mib": torch.cuda.max_memory_allocated() / 2 ** 20}
    for cp in cps.values():
        cp.depth_model = None
    if shared_depth is not None:
        shared_depth.close()
    return res


# --- analysis -----------------------------------------------------------------------------

def _stats(v: List[float]) -> Dict[str, float]:
    v = [x for x in v if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v),
            "std": statistics.stdev(v) if len(v) > 1 else 0.0, "min": min(v), "max": max(v)}


def _label_ok(det_label: str, gt_label: str) -> bool:
    a, b = set(str(det_label).lower().split()), set(gt_label.lower().split())
    return bool(a & b)


def match(run: str, labels, masks) -> Dict[str, Any]:
    """GT point inside a mask (dilated 3 px) with a compatible label = true positive."""
    import cv2

    objs = SCENES[CAPTURES[run]]["objects"]
    used = set()
    gt_hits: List[Optional[int]] = []
    for lab, u, v in objs:
        hit = None
        for i, m in enumerate(masks):
            if i in used or not _label_ok(labels[i], lab):
                continue
            md = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            if md[v, u]:
                hit = i
                break
        if hit is not None:
            used.add(hit)
        gt_hits.append(hit)
    fps = [i for i in range(len(labels)) if i not in used]
    return {"gt": [o[0] for o in objs], "hits": gt_hits, "tp": sum(h is not None for h in gt_hits),
            "n_gt": len(objs), "fp_idx": fps, "fp_labels": [str(labels[i]) for i in fps]}


def analyse(runs: List[str], timing: Dict[str, Any]) -> None:
    from pipeline import calib as calib_mod
    from pipeline.grasp_sampler import load_T_body_cam
    from pipeline.mask_depth import camera_points, footprint_mm, local_plane, mask_depth

    T = load_T_body_cam()
    det: Dict[str, Any] = {"scenes": SCENES, "captures": {}}
    mask_rows: List[Dict[str, Any]] = []
    per_obj: Dict[str, List[int]] = {}
    for run in runs:
        params = json.loads((RUNS / run / "params.json").read_text())
        K = calib_mod.get_rectified_K(params)
        depth = np.load(RUNS / run / "seg_compare" / "ffs_depth.npy")
        C = camera_points(depth, K)
        segs = {n: load_masks(run, n) for n in ("sam31", "gdino_sam2", "yoloe")
                if (RUNS / run / "seg_compare" / f"{n}.npz").exists()}
        cap: Dict[str, Any] = {"scene": CAPTURES[run], "kind": "recorded" if run in RECORDED else
                               ("live (fresh, SAM 3.1 era)" if run in FRESH else "live"), "per_segmenter": {}}
        for name, (labels, scores, boxes, masks) in segs.items():
            mt = match(run, labels, masks)
            cap["per_segmenter"][name] = {"labels": [str(x) for x in labels],
                                          "scores": [round(float(s), 3) for s in scores], **mt}
            for j, (gl, h) in enumerate(zip(mt["gt"], mt["hits"])):
                per_obj.setdefault(f"{name}|{CAPTURES[run]}|{gl}#{j}", []).append(int(h is not None))
            union = masks.any(axis=0) if len(masks) else None
            for i in range(len(labels)):
                r = {"run": run, "capture": cap["kind"], "segmenter": name, "object_id": i + 1,
                     "label": str(labels[i]), "score": float(scores[i]),
                     "gt_match": next((mt["gt"][j] for j, h in enumerate(mt["hits"]) if h == i), "")}
                r.update(mask_depth(depth, masks[i], K, T, all_masks=union, C=C))
                r["body_frame_valid"] = run in RECORDED
                mask_rows.append(r)
        # mask IoU (SAM 3.1 vs GDINO+SAM2, YOLOE vs SAM 3.1) on matched objects
        ious: Dict[str, List[Optional[float]]] = {}
        for a, b in (("sam31", "gdino_sam2"), ("yoloe", "sam31")):
            if a in segs and b in segs:
                ha, hb = cap["per_segmenter"][a]["hits"], cap["per_segmenter"][b]["hits"]
                vals = []
                for ia, ib in zip(ha, hb):
                    if ia is None or ib is None:
                        vals.append(None)
                        continue
                    ma, mb = segs[a][3][ia], segs[b][3][ib]
                    vals.append(float((ma & mb).sum() / max((ma | mb).sum(), 1)))
                ious[f"{a}_vs_{b}"] = vals
        cap["mask_iou"] = ious
        # remote footprint
        fp = {}
        for name, (labels, scores, boxes, masks) in segs.items():
            mt = cap["per_segmenter"][name]
            for j, g in enumerate(mt["gt"]):
                if g == "remote control" and mt["hits"][j] is not None:
                    m = masks[mt["hits"][j]]
                    import cv2
                    m8 = m.astype(np.uint8)
                    others = cv2.dilate((masks.any(axis=0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    ring = (cv2.dilate(m8, np.ones((41, 41), np.uint8)) > 0) & \
                        ~(cv2.dilate(m8, np.ones((9, 9), np.uint8)) > 0) & ~others
                    lp = local_plane(C[ring])
                    if lp is not None:
                        f = footprint_mm(depth, m, K, lp["n"], C=C)
                        f["mask_px"] = int(m.sum())
                        f["err_length_mm"] = f["length_mm"] - REMOTE_GT_MM[0]
                        f["err_width_mm"] = f["width_mm"] - REMOTE_GT_MM[1]
                        fp[name] = f
        cap["remote_footprint"] = fp
        det["captures"][run] = cap
    # recall summary
    summ: Dict[str, Any] = {}
    for name in ("sam31", "gdino_sam2", "yoloe"):
        caps = [c["per_segmenter"][name] for c in det["captures"].values() if name in c["per_segmenter"]]
        tp = sum(c["tp"] for c in caps)
        ngt = sum(c["n_gt"] for c in caps)
        nfp = sum(len(c["fp_idx"]) for c in caps)
        summ[name] = {"captures": len(caps), "gt_objects": ngt, "tp": tp, "recall": tp / ngt if ngt else None,
                      "false_positives": nfp,
                      "per_class": {}}
        for cls in ("remote control", "tape", "cardboard box", "scissors", "red flower"):
            t = sum(sum(1 for g, h in zip(c["gt"], c["hits"]) if g == cls and h is not None) for c in caps)
            n = sum(sum(1 for g in c["gt"] if g == cls) for c in caps)
            if n:
                summ[name]["per_class"][cls] = {"tp": t, "n": n, "recall": t / n}
    det["summary"] = summ
    det["per_object_hits"] = per_obj
    (DOCS / "sam31_yolo26_detection.json").write_text(json.dumps(det, indent=2, default=float))

    cols = ["run", "capture", "segmenter", "object_id", "label", "score", "gt_match", "mask_px", "mask_px_eroded",
            "erosion", "valid_frac_full", "valid_frac_eroded",
            "depth_eroded_median_mm", "depth_eroded_mean_mm", "depth_eroded_std_mm", "depth_eroded_min_mm",
            "depth_eroded_max_mm", "depth_eroded_p5_mm", "depth_eroded_p95_mm",
            "depth_full_median_mm", "depth_full_mean_mm", "depth_full_std_mm", "depth_full_min_mm",
            "depth_full_max_mm", "depth_full_p5_mm", "depth_full_p95_mm",
            "centroid_cam_x_mm", "centroid_cam_y_mm", "centroid_cam_z_mm",
            "centroid_body_x_mm", "centroid_body_y_mm", "centroid_body_z_mm", "centroid_pixels", "body_frame_valid",
            "height_median_mm", "height_p95_mm", "height_max_mm", "support_plane_rms_mm",
            "support_plane_inlier_frac", "height_valid"]
    with (DOCS / "sam31_yolo26_masks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in mask_rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    # timing statistics
    if timing:
        allrows = timing.get("gsm", {}).get("rows", []) + timing.get("yolo", {}).get("rows", [])
        stats: Dict[str, Any] = {}
        for pipe in ("gdino_sam2", "sam31", "yoloe_loop", "ffs_alone"):
            tr = [r for r in allrows if r["pipeline"] == pipe and r["phase"] == "timed"]
            if not tr:
                continue
            keys = [k for k in tr[0] if k.endswith("_ms")]
            stats[pipe] = {k: _stats([r.get(k) for r in tr]) for k in keys}
        timing["stats"] = stats
        (DOCS / "sam31_yolo26_timing.json").write_text(json.dumps(timing, indent=2, default=float))
        keys = sorted({k for r in allrows for k in r})
        with (DOCS / "sam31_yolo26_timing.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["pipeline", "run", "phase", "rep"] + [k for k in keys if k not in
                                                                                   ("pipeline", "run", "phase", "rep")])
            w.writeheader()
            for r in allrows:
                w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--part", choices=("gsm", "yolo"))
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--runs", nargs="+", default=list(CAPTURES))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--yolo-model", default="yoloe-26m-seg.pt")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.part == "gsm":
        a.out.write_text(json.dumps(part_gsm(a.runs, a.warmup, a.repeats), default=float))
        return 0
    if a.part == "yolo":
        a.out.write_text(json.dumps(part_yolo(a.runs, a.warmup, a.repeats, a.yolo_model), default=float))
        return 0
    if a.all:
        timing: Dict[str, Any] = {"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "runs": a.runs,
                                  "warmup_frames": a.warmup, "repeats": a.repeats}
        for part, py in (("gsm", GSM_PY), ("yolo", SAM3_PY)):
            tmp = Path(f"/tmp/bench_perception_{part}.json")
            cmd = [str(py), str(Path(__file__).resolve()), "--part", part, "--out", str(tmp), "--runs", *a.runs,
                   "--warmup", str(a.warmup), "--repeats", str(a.repeats), "--yolo-model", a.yolo_model]
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            if p.returncode != 0:
                print(p.stderr[-3000:])
                return p.returncode
            timing[part] = json.loads(tmp.read_text())
            print(f"part {part} done", flush=True)
        Path("/tmp/bench_perception_timing.json").write_text(json.dumps(timing, default=float))
        p = subprocess.run([str(GSM_PY), str(Path(__file__).resolve()), "--analyse", "--runs", *a.runs],
                           cwd=str(ROOT))
        return p.returncode
    if a.analyse:
        tp = Path("/tmp/bench_perception_timing.json")
        analyse(a.runs, json.loads(tp.read_text()) if tp.exists() else {})
        print("analysis written")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
