#!/usr/bin/env python3
"""Fast-FoundationStereo vs CREStereo on the same rectified pairs.

Runs both networks on each run directory's left.png/right.png (never overwrites
the run's own depth.npy) and writes ``<run>/depth_compare/``:
  metrics.json, disp_sbs.png, depth_sbs.png, height_sbs.png, edges_sbs.png,
  ffs_depth.npy, ffs_disp.npy, crestereo_depth.npy, crestereo_disp.npy

Metrics (body frame, openarm_body_link0, hand-eye from pipeline/calib):
  * runtime_ms         network time per frame, median of --repeats after warm-up
  * peak_vram_mib      torch peak allocation in the process that runs the network
  * table_rms_mm       pipeline fit (table_guard.fit_table on 2 cm voxels, same as
                       the 10.7 mm figure in the docs) and a pixel-level plane fit:
                       all non-object pixels within +/-30 mm of the table, and only
                       those within 0.20 m (xy) of the objects ("local")
                       (body-frame table numbers are only meaningful at the head pose
                       the hand-eye was validated at)
  * objects[*].top_mm  95th percentile of height over the SAM2 mask eroded 3 px, above a
                       support plane fitted (RANSAC, camera frame) to the ring 4..20 px
                       around that mask; independent of the hand-eye. median_mm likewise;
                       support_rms_mm is that ring plane's rms (local flatness + noise)
  * --static-group     per-pixel frame-to-frame depth std and per-object height spread
                       over repeated captures of one unchanged scene
  * invalid_frac       depth <= 0 or non-finite, whole frame and inside masks
  * edges              per object: bleed_px = object-height pixels outside the mask
                       (within 8 px) per boundary pixel; shrink_px = table-height
                       pixels inside the mask (within 3 px of the border) per boundary
                       pixel; flying_frac = pixels within +/-4 px of the border whose
                       height is between 20 % and 80 % of the object top

Usage (perception venv; FFS runs in its own venv through the worker):
  Grounded-SAM-2/.venv/bin/python scripts/compare_depth.py outputs/grasp_runs/20261105_020554 [...]
  Grounded-SAM-2/.venv/bin/python scripts/compare_depth.py RUN1 RUN2 RUN3 --static-group
  ... --with-segmenter   # also load GDINO+SAM2 and print nvidia-smi memory with everything resident
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import calib as calib_mod  # noqa: E402
from pipeline import obstacles as ob  # noqa: E402
from pipeline.table_guard import fit_table  # noqa: E402

REF_TOP_Z = 0.2240
BAND_M = 0.03
LOCAL_R_M = 0.20


def _labels(run: Path) -> List[str]:
    try:
        return list(json.loads((run / "meta.json").read_text())["labels"])
    except Exception:  # noqa: BLE001
        return []


def _heights_body(depth: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """HxWx3 body-frame points (NaN where depth invalid)."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = depth.astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    P = np.stack([x, y, z], axis=-1)
    B = P @ T[:3, :3].T + T[:3, 3]
    B[~ok] = np.nan
    return B


def _plane_fit(P: np.ndarray) -> Optional[Dict[str, Any]]:
    """z = a x + b y + c least squares, one 3-sigma trim. Residuals are perpendicular."""
    if len(P) < 200:
        return None
    sel = np.ones(len(P), bool)
    for _ in range(2):
        A = np.c_[P[sel, 0], P[sel, 1], np.ones(sel.sum())]
        coef, *_ = np.linalg.lstsq(A, P[sel, 2], rcond=None)
        r = (P[:, 2] - (P[:, 0] * coef[0] + P[:, 1] * coef[1] + coef[2])) / np.sqrt(1 + coef[0] ** 2 + coef[1] ** 2)
        rms = float(np.sqrt(np.mean(r[sel] ** 2)))
        sel = np.abs(r) < 3 * rms
    return {"coef": coef.tolist(), "rms_mm": rms * 1e3, "rms_untrimmed_mm": float(np.sqrt(np.mean(r ** 2))) * 1e3,
            "n": int(sel.sum()), "n_band": int(len(P)),
            "tilt_deg": float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))}


def _plane_z(coef, x, y):
    return coef[0] * x + coef[1] * y + coef[2]


def _local_plane(P: np.ndarray, *, thresh: float = 0.004, iters: int = 400,
                 seed: int = 0) -> Optional[Dict[str, Any]]:
    """RANSAC plane in the camera frame, LSQ refit on inliers, 3-sigma trim.

    Returns unit normal n and offset d (n.p + d = 0) with n pointing towards the camera,
    so ``n.p + d`` is the height above the plane.
    """
    if len(P) < 100:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        inl = np.abs((P - a) @ n) < thresh
        k = int(inl.sum())
        if k > best_n:
            best, best_n = inl, k
    sel = best
    for _ in range(3):
        Q = P[sel]
        c = Q.mean(axis=0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
        r = (P - c) @ n
        rms = float(np.sqrt(np.mean(r[sel] ** 2)))
        sel = np.abs(r) < max(3 * rms, 1e-4)
    d = -float(n @ c)
    if d < 0:  # camera (origin) must be on the positive side
        n, d = -n, -d
    return {"n": n, "d": d, "rms_mm": rms * 1e3, "inlier_frac": float(sel.mean()), "n_ring": int(len(P))}


def analyse(depth: np.ndarray, K: np.ndarray, T: np.ndarray, segmap: Optional[np.ndarray],
            labels: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    bad = ~np.isfinite(depth) | (depth <= 0)
    out["invalid_frac"] = float(bad.mean())

    # pipeline-equivalent table fit (voxelised; matches docs' rms numbers)
    pts = ob.backproject_body(depth, K, T)
    pts = pts[ob.workspace_mask(pts, ob.WORKSPACE)]
    centres, _ = ob.voxel_downsample(pts, ob.VOXEL_M)
    tf = fit_table(centres, REF_TOP_Z)
    out["table_pipeline"] = None if tf is None else tf.to_dict()

    B = _heights_body(depth, K, T)
    seg = segmap if segmap is not None else np.zeros(depth.shape, np.int32)
    obj_any = cv2.dilate((seg > 0).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    top0 = tf.top_z if tf is not None else REF_TOP_Z
    zb = B[..., 2]
    band = np.isfinite(zb) & (np.abs(zb - top0) < BAND_M) & ~obj_any
    Pt = B[band]
    out["table_plane_full"] = _plane_fit(Pt)

    ids = [int(i) for i in np.unique(seg) if i > 0]
    if ids:
        cen = np.nanmean(B[seg > 0][:, :2], axis=0)
        near = np.hypot(Pt[:, 0] - cen[0], Pt[:, 1] - cen[1]) < LOCAL_R_M
        out["table_plane_local"] = _plane_fit(Pt[near])
    else:
        out["table_plane_local"] = None
    # Heights are measured against a LOCAL support plane fitted in the CAMERA frame
    # from the ring of pixels 4..20 px around each mask (other masks excluded). This
    # needs no hand-eye, so it stays valid when the head pose differs from the one
    # the hand-eye was validated at.
    C = _heights_body(depth, K, np.eye(4))  # camera-frame XYZ
    finC = np.isfinite(C[..., 2])
    all_m = cv2.dilate((seg > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    H_all = np.full(depth.shape, np.nan)

    objs = []
    for i in ids:
        m = seg == i
        m8_ = m.astype(np.uint8)
        ring = (cv2.dilate(m8_, np.ones((41, 41), np.uint8)) > 0) & \
               ~(cv2.dilate(m8_, np.ones((9, 9), np.uint8)) > 0) & ~all_m & finC
        lp = _local_plane(C[ring])
        if lp is None:
            objs.append({"id": i, "label": labels[i - 1] if i - 1 < len(labels) else f"obj{i}",
                         "top_mm": None, "reason": "too few support pixels around the mask"})
            continue
        H = C @ lp["n"] + lp["d"]
        win = cv2.dilate(m8_, np.ones((41, 41), np.uint8)) > 0
        H_all[win & finC] = H[win & finC]
        name = labels[i - 1] if i - 1 < len(labels) else f"obj{i}"
        m8 = m.astype(np.uint8)
        er = cv2.erode(m8, np.ones((7, 7), np.uint8)) > 0
        hv = H[er & np.isfinite(H)]
        xy = np.nanmedian(B[m][:, :2], axis=0)
        rec: Dict[str, Any] = {"id": i, "label": name, "mask_px": int(m.sum()),
                               "xy_m": [round(float(v), 4) for v in xy],
                               "support_rms_mm": lp["rms_mm"], "support_inlier_frac": lp["inlier_frac"],
                               "invalid_frac_in_mask": float((bad & m).mean() / max(m.mean(), 1e-12))}
        if len(hv) < 20:
            rec["top_mm"] = None
            objs.append(rec)
            continue
        top = float(np.percentile(hv, 95))
        rec["top_mm"] = top * 1e3
        rec["median_mm"] = float(np.median(hv)) * 1e3
        rec["p05_mm"] = float(np.percentile(hv, 5)) * 1e3
        # edges
        boundary = (m8 - cv2.erode(m8, np.ones((3, 3), np.uint8))) > 0
        perim = max(int(boundary.sum()), 1)
        out8 = (cv2.dilate(m8, np.ones((17, 17), np.uint8)) > 0) & ~m
        in3 = m & ~(cv2.erode(m8, np.ones((7, 7), np.uint8)) > 0)
        ring4 = (cv2.dilate(m8, np.ones((9, 9), np.uint8)) > 0) & ~(cv2.erode(m8, np.ones((9, 9), np.uint8)) > 0)
        fin = np.isfinite(H)
        objlike = fin & (H > 0.5 * top)
        tablelike = fin & (H < 0.5 * top)
        flying = fin & (H > 0.2 * top) & (H < 0.8 * top)
        rec["edges"] = {
            "perimeter_px": perim,
            "bleed_px": float((out8 & objlike).sum()) / perim,
            "shrink_px": float((in3 & tablelike).sum()) / perim,
            "flying_frac": float((ring4 & flying).sum()) / max(int((ring4 & fin).sum()), 1),
            "invalid_ring_frac": float((ring4 & ~fin).sum()) / max(int(ring4.sum()), 1),
        }
        objs.append(rec)
    out["objects"] = objs
    rms = [o["support_rms_mm"] for o in objs if o.get("support_rms_mm") is not None]
    out["support_rms_mm_median"] = float(np.median(rms)) if rms else None
    out["_H"] = H_all
    return out


def _cmap(x: np.ndarray, lo: float, hi: float, cmap=cv2.COLORMAP_TURBO) -> np.ndarray:
    """Colour map; invalid pixels black (non-finite, or <= 0 when the range is positive)."""
    v = np.clip((np.nan_to_num(x, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cmap)
    invalid = ~np.isfinite(x)
    if lo > 0:
        invalid |= x <= 0
    img[invalid] = 0
    return img


def _label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _crop_box(segmap: Optional[np.ndarray], shape, pad: int = 30):
    if segmap is None or not (segmap > 0).any():
        return 0, shape[0], 0, shape[1]
    ys, xs = np.nonzero(segmap > 0)
    return (max(ys.min() - pad, 0), min(ys.max() + pad, shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad, shape[1]))


def save_images(d: Path, left: np.ndarray, segmap, res: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    cre, ffs = res["crestereo"], res["ffs"]
    paths = {}
    dv = np.concatenate([cre["disp"].ravel(), ffs["disp"].ravel()])
    lo, hi = np.percentile(dv[dv > 0], [1, 99])
    row = [_label(left, "left (rectified)"), _label(_cmap(cre["disp"], lo, hi), "CREStereo disparity"),
           _label(_cmap(ffs["disp"], lo, hi), "FFS disparity")]
    cv2.imwrite(str(d / "disp_sbs.png"), np.hstack(row)); paths["disp_sbs"] = str(d / "disp_sbs.png")

    zv = np.concatenate([cre["depth"].ravel(), ffs["depth"].ravel()])
    zlo, zhi = np.percentile(zv[zv > 0], [1, 99])
    diff = (ffs["depth"] - cre["depth"]) * 1e3
    dimg = _cmap(np.clip(diff, -20, 20), -20, 20, cv2.COLORMAP_JET)
    dimg[(cre["depth"] <= 0) | (ffs["depth"] <= 0)] = 0
    row = [_label(_cmap(cre["depth"], zlo, zhi), f"CREStereo depth {zlo:.2f}-{zhi:.2f} m"),
           _label(_cmap(ffs["depth"], zlo, zhi), "FFS depth"),
           _label(dimg, "FFS - CRE, +/-20 mm")]
    cv2.imwrite(str(d / "depth_sbs.png"), np.hstack(row)); paths["depth_sbs"] = str(d / "depth_sbs.png")

    # height above the table (the quantity grasping uses), 0..80 mm
    row = [_label(left, "left")]
    for name in ("crestereo", "ffs"):
        H = res[name]["metrics"].get("_H")
        img = _cmap(H * 1e3 if H is not None else np.full(left.shape[:2], np.nan), -10, 80)
        row.append(_label(img, f"{name}: height above table -10..80 mm"))
    cv2.imwrite(str(d / "height_sbs.png"), np.hstack(row)); paths["height_sbs"] = str(d / "height_sbs.png")

    # zoomed crop around the objects with the SAM2 outline, 3x nearest
    y0, y1, x0, x1 = _crop_box(segmap, left.shape)
    crops = []
    for name, img in (("left", left),
                      ("crestereo", _cmap(res["crestereo"]["metrics"].get("_H", np.zeros(left.shape[:2])) * 1e3, -10, 80)),
                      ("ffs", _cmap(res["ffs"]["metrics"].get("_H", np.zeros(left.shape[:2])) * 1e3, -10, 80))):
        c = img[y0:y1, x0:x1].copy()
        if segmap is not None:
            cnts, _ = cv2.findContours((segmap[y0:y1, x0:x1] > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(c, cnts, -1, (255, 255, 255), 1)
        c = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        crops.append(_label(c, f"{name} (mask outline, 3x)"))
    cv2.imwrite(str(d / "edges_sbs.png"), np.hstack(crops)); paths["edges_sbs"] = str(d / "edges_sbs.png")
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--static-group", action="store_true",
                    help="the runs are repeated captures of one static scene: also report per-pixel "
                         "frame-to-frame depth noise and per-object height spread")
    ap.add_argument("--with-segmenter", action="store_true",
                    help="also load GroundingDINO+SAM2 here and report total GPU memory with all three resident")
    a = ap.parse_args()

    import torch
    from pipeline.stereo_depth import CREStereoDepth, FFSDepth

    models: Dict[str, Any] = {}
    t = time.perf_counter(); models["ffs"] = FFSDepth(); ffs_start = time.perf_counter() - t
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); models["crestereo"] = CREStereoDepth(); cre_start = time.perf_counter() - t
    print(f"start-up: ffs {ffs_start:.1f} s (incl. warm-up), crestereo {cre_start:.1f} s", flush=True)
    seg = None
    if a.with_segmenter:
        from pipeline.segment import Segmenter
        seg = Segmenter()

    summary = []
    for run in a.runs:
        run = run.resolve()
        left = cv2.imread(str(run / "left.png"))
        right = cv2.imread(str(run / "right.png"))
        params = json.loads((run / "params.json").read_text())
        K = calib_mod.get_rectified_K(params)
        T = ob.load_T_body_cam()
        segp = run / "sam2" / "segmap.npy"
        segmap = np.load(segp) if segp.exists() else None
        labels = _labels(run)
        if seg is not None:
            seg.run(left, "remote control. tape.")
        res: Dict[str, Dict[str, Any]] = {}
        for name in ("crestereo", "ffs"):
            m = models[name]
            m.depth(left, right, params)  # warm-up at this size
            times, rts = [], []
            if name == "crestereo":
                torch.cuda.reset_peak_memory_stats()
            for _ in range(a.repeats):
                if name == "crestereo":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                depth, disp = m.depth(left, right, params)
                if name == "crestereo":
                    torch.cuda.synchronize()
                rt = (time.perf_counter() - t0) * 1e3
                rts.append(rt)
                times.append(m.last_ms if name == "ffs" else rt)
            peak = m.peak_mib if name == "ffs" else torch.cuda.max_memory_allocated() / 2 ** 20
            met = analyse(depth, K, T, segmap, labels)
            res[name] = {"depth": depth, "disp": disp, "metrics": met,
                         "runtime_ms": float(np.median(times)), "roundtrip_ms": float(np.median(rts)),
                         "peak_vram_mib": float(peak)}
        d = run / "depth_compare"
        d.mkdir(exist_ok=True)
        for name in ("crestereo", "ffs"):
            np.save(d / f"{name}_depth.npy", res[name]["depth"].astype(np.float32))
            np.save(d / f"{name}_disp.npy", res[name]["disp"].astype(np.float32))
        imgs = save_images(d, left, segmap, res)
        both = (res["ffs"]["depth"] > 0) & (res["crestereo"]["depth"] > 0)
        rec = {"run": str(run), "labels": labels, "images": imgs,
               "median_abs_diff_mm": float(np.median(np.abs(res["ffs"]["depth"][both] - res["crestereo"]["depth"][both]))) * 1e3}
        for name in ("crestereo", "ffs"):
            met = {k: v for k, v in res[name]["metrics"].items() if not k.startswith("_")}
            rec[name] = {"runtime_ms": res[name]["runtime_ms"], "roundtrip_ms": res[name]["roundtrip_ms"],
                         "peak_vram_mib": res[name]["peak_vram_mib"], **met}
        (d / "metrics.json").write_text(json.dumps(rec, indent=2))
        summary.append(rec)
        _print(rec)
    if a.static_group and len(summary) >= 2:
        rep = repeatability([Path(r["run"]) for r in summary], summary)
        print("\nrepeatability over", len(summary), "captures:", json.dumps(rep, indent=1))
        (Path(summary[-1]["run"]) / "depth_compare" / "repeatability.json").write_text(json.dumps(rep, indent=2))
    if seg is not None:
        import subprocess
        smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        tot = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        print(f"\nGPU with GDINO+SAM2+CREStereo (pid {__import__('os').getpid()}) and FFS worker "
              f"(pid {models['ffs']._proc.pid if models['ffs']._proc else '-'}) resident:\n{smi}total: {tot}")
    models["ffs"].close()
    return 0


def repeatability(runs: List[Path], summary: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Frame-to-frame depth noise and object-height spread over captures of one static scene."""
    out: Dict[str, Any] = {"runs": [r.name for r in runs]}
    for name in ("crestereo", "ffs"):
        D = np.stack([np.load(r / "depth_compare" / f"{name}_depth.npy") for r in runs])
        ok = np.all(D > 0, axis=0)
        sd = D.std(axis=0)
        segs = [np.load(r / "sam2" / "segmap.npy") for r in runs if (r / "sam2" / "segmap.npy").exists()]
        objpx = np.any(np.stack(segs) > 0, axis=0) if segs else np.zeros(ok.shape, bool)
        near = ok & (D.mean(axis=0) < 0.9)  # the work surface, not the far walls
        objs: List[Dict[str, Any]] = []
        for rec in summary:
            for o in rec[name].get("objects", []):
                if o.get("top_mm") is None:
                    continue
                for g in objs:
                    if np.hypot(g["xy"][0] - o["xy_m"][0], g["xy"][1] - o["xy_m"][1]) < 0.02:
                        g["tops"].append(o["top_mm"]); break
                else:
                    objs.append({"label": o["label"], "xy": o["xy_m"], "tops": [o["top_mm"]]})
        out[name] = {
            "pixel_std_mm_median_near": float(np.median(sd[near])) * 1e3,
            "pixel_std_mm_p90_near": float(np.percentile(sd[near], 90)) * 1e3,
            "pixel_std_mm_median_objects": float(np.median(sd[ok & objpx])) * 1e3 if (ok & objpx).any() else None,
            "objects": [{"label": g["label"], "xy": g["xy"], "n": len(g["tops"]),
                         "top_mean_mm": float(np.mean(g["tops"])), "top_std_mm": float(np.std(g["tops"])),
                         "tops_mm": [round(t, 1) for t in g["tops"]]} for g in objs],
        }
    return out


def _print(rec: Dict[str, Any]) -> None:
    print(f"\n== {rec['run']}  median |FFS-CRE| {rec['median_abs_diff_mm']:.1f} mm")
    for name in ("crestereo", "ffs"):
        r = rec[name]
        tp = r.get("table_pipeline") or {}
        tf, tl = r.get("table_plane_full") or {}, r.get("table_plane_local") or {}
        print(f"  {name:9s} net {r['runtime_ms']:6.1f} ms  rt {r['roundtrip_ms']:6.1f} ms  peak {r['peak_vram_mib']:6.0f} MiB  "
              f"invalid {r['invalid_frac']*100:5.2f} %  table(pipeline) top {tp.get('top_z')} rms {tp.get('rms_mm')}  "
              f"pixel-plane full {tf.get('rms_mm', float('nan')):.2f} mm local {tl.get('rms_mm', float('nan')):.2f} mm  "
              f"support(ring) rms median {r.get('support_rms_mm_median') or float('nan'):.2f} mm")
        for o in r.get("objects", []):
            e = o.get("edges", {})
            top = o.get("top_mm")
            print(f"     {o['label']:16s} xy {o.get('xy_m')} sup {o.get('support_rms_mm', float('nan')):.1f} mm  top {top if top is None else round(top, 1)} mm  median "
                  f"{o.get('median_mm', float('nan')):.1f}  bleed {e.get('bleed_px', float('nan')):.2f} px  "
                  f"shrink {e.get('shrink_px', float('nan')):.2f} px  flying {e.get('flying_frac', float('nan'))*100:.1f} %  "
                  f"inval-in-mask {o['invalid_frac_in_mask']*100:.1f} %")


if __name__ == "__main__":
    sys.exit(main())
