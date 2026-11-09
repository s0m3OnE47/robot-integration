#!/usr/bin/env python3
"""Per-frame timing benchmark and depth-in-mm report: FFS vs CREStereo.

Three engines, each timed on the same rectified pairs:
  crestereo   CREStereoDepth in-process (perception venv), n_iter 20, two-scale, fp32
  ffs         FFSDepth in-process in the FFS venv: the network alone, no IPC
  ffs-worker  FFSDepth from the perception venv through pipeline/ffs_worker.py
              (the production path: adds pipe transfer of the images and disparity)

Per frame it records
  inference_ms  the network forward(s) only, bracketed by torch.cuda.synchronize()
                (CREStereo: both scales summed; FFS: model.forward). For ffs-worker it is
                the worker's own synchronized forward+unpad time.
  e2e_ms        wall time of ``model.depth(left_bgr, right_bgr, params)``: colour
                conversion, upload, padding, inference, unpad, download,
                invalid-pixel masking and disparity_to_depth.

Usage:
  # everything: timing in the right venv for each engine, GPU state sampled, depth report
  python3 scripts/bench_depth.py --all
  # one engine (what --all runs as a subprocess)
  <venv>/bin/python scripts/bench_depth.py --engine crestereo --out /tmp/x.json
  # depth-in-mm report only, from depths saved by a previous run (perception venv)
  Grounded-SAM-2/.venv/bin/python scripts/bench_depth.py --analyse

Outputs (docs/): ffs_vs_crestereo_timing.json, ffs_vs_crestereo_timing.csv,
ffs_vs_crestereo_depth.json, ffs_vs_crestereo_masks.csv (one row per detected object and
algorithm: depth inside the SAM2 mask, centroid, height; ``--masks-md`` prints it as tables). Depth maps: <run>/depth_compare/{crestereo,ffs}_depth.npy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GSM_PY = ROOT / "Grounded-SAM-2" / ".venv" / "bin" / "python"
FFS_PY = ROOT / "Fast-FoundationStereo" / ".venv" / "bin" / "python"
DOCS = ROOT / "docs"
RUNS_DIR = ROOT / "outputs" / "grasp_runs"

# recorded first, then the live captures of 2026-11-09 (Jetson 192.168.50.168 over UDP)
RECORDED = ["20261105_020554", "20261101_075536"]
LIVE = ["20261109_065510", "20261109_065539", "20261109_065558", "20261109_065617",
        "20261109_065656", "20261109_065714", "20261109_065731", "20261109_070119",
        "20261109_070139"]
DEFAULT_RUNS = RECORDED + LIVE

GPU_FIELDS = ["pstate", "clocks.sm", "clocks.mem", "clocks.max.sm", "power.draw", "power.limit",
              "temperature.gpu", "utilization.gpu", "memory.used"]


# --- GPU state ------------------------------------------------------------------------

def gpu_state() -> Dict[str, str]:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    vals = [v.strip() for v in out.strip().split(",")]
    return dict(zip(GPU_FIELDS, vals))


class GpuPoller(threading.Thread):
    def __init__(self, period_s: float = 0.25):
        super().__init__(daemon=True)
        self.period_s = period_s
        self.rows: List[Dict[str, str]] = []
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                self.rows.append(gpu_state())
            except Exception:  # noqa: BLE001
                pass
            self._halt.wait(self.period_s)

    def stop(self) -> Dict[str, Any]:
        self._halt.set()
        self.join(timeout=2)
        busy = [r for r in self.rows if r.get("utilization.gpu", "0").isdigit() and int(r["utilization.gpu"]) >= 50]
        summ: Dict[str, Any] = {"samples": len(self.rows), "samples_util_ge_50": len(busy)}
        for k in ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "utilization.gpu", "memory.used"):
            v = [float(r[k]) for r in (busy or self.rows) if _isnum(r.get(k))]
            if v:
                summ[k] = {"min": min(v), "median": statistics.median(v), "max": max(v)}
        summ["pstates"] = sorted({r.get("pstate", "") for r in (busy or self.rows)})
        return summ


def _isnum(s: Optional[str]) -> bool:
    try:
        float(s)  # type: ignore[arg-type]
        return True
    except Exception:  # noqa: BLE001
        return False


# --- one engine -------------------------------------------------------------------------

class _SyncTimer:
    """Wraps a callable; brackets each call with cuda.synchronize and accumulates ms."""

    def __init__(self, fn, torch):
        self.fn, self.torch, self.acc_ms, self.calls = fn, torch, 0.0, 0

    def __call__(self, *a, **k):
        self.torch.cuda.synchronize()
        t = time.perf_counter()
        out = self.fn(*a, **k)
        self.torch.cuda.synchronize()
        self.acc_ms += (time.perf_counter() - t) * 1e3
        self.calls += 1
        return out

    def take(self) -> float:
        v, self.acc_ms = self.acc_ms, 0.0
        return v


def run_engine(engine: str, runs: List[str], warmup: int, repeats: int, save_depth: bool) -> Dict[str, Any]:
    import cv2
    import torch

    from pipeline.stereo_depth import CREStereoDepth, FFSDepth

    frames = []
    for r in runs:
        d = RUNS_DIR / r
        frames.append((r, cv2.imread(str(d / "left.png")), cv2.imread(str(d / "right.png")),
                       json.loads((d / "params.json").read_text())))

    t = time.perf_counter()
    timer: Optional[_SyncTimer] = None
    settings: Dict[str, Any] = {"engine": engine}
    if engine == "crestereo":
        m = CREStereoDepth()
        timer = _SyncTimer(m.model, torch)
        m.model = timer  # CREStereoDepth.disparity calls self.model(...) twice (half + full scale)
        settings.update({"model": "CREStereo-Pytorch crestereo_eth3d.pth", "n_iter": m.n_iter,
                         "scales": "two-scale: 1/2 res (320x200) then full res with flow init",
                         "precision": "fp32 (mixed_precision=False)", "max_disp": 256,
                         "input": "640x400, padded to a multiple of 8 (no padding needed)"})
    elif engine == "ffs":
        m = FFSDepth(inprocess=True)
        runner = m._runner
        timer = _SyncTimer(runner.model.forward, torch)
        runner.model.forward = timer
        settings.update({"model": f"Fast-FoundationStereo {Path(m.model_path).parent.name}",
                         "valid_iters": runner.valid_iters, "max_disp": int(runner.model.args.max_disp),
                         "precision": f"torch.autocast {runner.amp_dtype}",
                         "input": "640x400 RGB, padded to 640x416 (divisible by 32)",
                         "remove_invisible": m.remove_invisible})
    elif engine == "ffs-worker":
        m = FFSDepth(inprocess=False)
        settings.update({"model": f"Fast-FoundationStereo {Path(m.model_path).parent.name}",
                         "valid_iters": m.valid_iters, "max_disp": m.max_disp,
                         "transport": "subprocess pipe, ~1.5 MB per frame (2 RGB images + float32 disparity)"})
    else:
        raise ValueError(engine)
    settings["load_s"] = time.perf_counter() - t
    settings["torch"] = torch.__version__
    settings["cuda_runtime"] = torch.version.cuda
    settings["device"] = torch.cuda.get_device_name(0)
    settings["python"] = platform.python_version()

    def one(L, R, P):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        depth, disp = m.depth(L, R, P)
        torch.cuda.synchronize()
        e2e = (time.perf_counter() - t0) * 1e3
        inf = timer.take() if timer is not None else float(m.last_ms)
        return depth, e2e, inf

    warm = []
    for i in range(warmup):
        _, e2e, inf = one(*frames[0][1:])
        warm.append({"i": i, "run": frames[0][0], "e2e_ms": e2e, "inference_ms": inf})

    torch.cuda.reset_peak_memory_stats()
    rows = []
    for rep in range(repeats):
        for run, L, R, P in frames:
            depth, e2e, inf = one(L, R, P)
            rows.append({"engine": engine, "run": run, "rep": rep, "e2e_ms": e2e, "inference_ms": inf,
                         "overhead_ms": e2e - inf})
            if save_depth and rep == repeats - 1:
                out = RUNS_DIR / run / "depth_compare"
                out.mkdir(exist_ok=True)
                np.save(out / f"{'crestereo' if engine == 'crestereo' else 'ffs'}_depth.npy", depth.astype(np.float32))
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if engine != "ffs-worker" else float(m.peak_mib)
    if hasattr(m, "close"):
        m.close()
    return {"settings": settings, "warmup": warm, "rows": rows, "peak_torch_mib": peak}


# --- driver -----------------------------------------------------------------------------

def _stats(v: List[float]) -> Dict[str, float]:
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v),
            "std": statistics.stdev(v) if len(v) > 1 else 0.0, "min": min(v), "max": max(v)}


def run_all(runs: List[str], warmup: int, repeats: int) -> Dict[str, Any]:
    plan = [("crestereo", GSM_PY), ("ffs", FFS_PY), ("ffs-worker", GSM_PY)]
    result: Dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host_cpu": _cpu(),
        "gpu_idle_before": gpu_state(), "runs": runs, "warmup_frames": warmup, "repeats": repeats,
        "engines": {},
    }
    for engine, py in plan:
        tmp = Path(f"/tmp/bench_depth_{engine}.json")
        poll = GpuPoller()
        poll.start()
        cmd = [str(py), str(Path(__file__).resolve()), "--engine", engine, "--out", str(tmp),
               "--warmup", str(warmup), "--repeats", str(repeats), "--runs", *runs]
        if engine != "ffs-worker":
            cmd.append("--save-depth")
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        gpu = poll.stop()
        if p.returncode != 0:
            raise RuntimeError(f"{engine} failed:\n{p.stderr[-2000:]}")
        r = json.loads(tmp.read_text())
        r["gpu_during"] = gpu
        r["stats"] = {k: _stats([row[k] for row in r["rows"]]) for k in ("inference_ms", "e2e_ms", "overhead_ms")}
        result["engines"][engine] = r
        s = r["stats"]
        print(f"{engine:10s} N={s['e2e_ms']['n']}  inference mean {s['inference_ms']['mean']:.1f} "
              f"median {s['inference_ms']['median']:.1f} std {s['inference_ms']['std']:.1f} "
              f"min {s['inference_ms']['min']:.1f} max {s['inference_ms']['max']:.1f} ms | e2e mean "
              f"{s['e2e_ms']['mean']:.1f} median {s['e2e_ms']['median']:.1f} std {s['e2e_ms']['std']:.1f} "
              f"min {s['e2e_ms']['min']:.1f} max {s['e2e_ms']['max']:.1f} ms", flush=True)
    result["gpu_idle_after"] = gpu_state()
    DOCS.mkdir(exist_ok=True)
    (DOCS / "ffs_vs_crestereo_timing.json").write_text(json.dumps(result, indent=2))
    with (DOCS / "ffs_vs_crestereo_timing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "run", "rep", "phase", "inference_ms", "e2e_ms", "overhead_ms"])
        for engine, r in result["engines"].items():
            for row in r["warmup"]:
                w.writerow([engine, row["run"], row["i"], "warmup_excluded", f"{row['inference_ms']:.3f}",
                            f"{row['e2e_ms']:.3f}", f"{row['e2e_ms'] - row['inference_ms']:.3f}"])
            for row in r["rows"]:
                w.writerow([engine, row["run"], row["rep"], "timed", f"{row['inference_ms']:.3f}",
                            f"{row['e2e_ms']:.3f}", f"{row['overhead_ms']:.3f}"])
    return result


def _cpu() -> str:
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor()


# --- depth in mm ------------------------------------------------------------------------

REMOTE_GT = {"height_mm": 11.0, "length_mm": 114.0, "width_mm": 34.0}  # from the user, via Bunty
TAPE_TOP_REF_MM = 35.0                                                # unconfirmed (Bunty: "if you can confirm")
TABLE_TAPED_Z = {"20261101_075536": 0.2123}                           # docs/TABLE_AND_CALIBRATION.md:39


def _interior_point(mask: np.ndarray):
    import cv2
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    v, u = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return int(u), int(v), float(dt[v, u])


def _table_patch(seg: np.ndarray, valid: np.ndarray, near_uv, half: int = 7):
    """15x15 patch whose every pixel is 14..24 px from any mask, nearest to ``near_uv``."""
    import cv2
    free = (seg == 0).astype(np.uint8)
    dt = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    cand = (dt >= 2 * half) & (dt <= 24)
    cand &= cv2.erode(valid.astype(np.uint8), np.ones((2 * half + 1, 2 * half + 1), np.uint8)) > 0
    h, w = seg.shape
    cand[:half + 1] = cand[-half - 1:] = False
    cand[:, :half + 1] = cand[:, -half - 1:] = False
    vs, us = np.nonzero(cand)
    if len(us) == 0:
        return None
    k = int(np.argmin((us - near_uv[0]) ** 2 + (vs - near_uv[1]) ** 2))
    return int(us[k]), int(vs[k])


def _win(a: np.ndarray, u: int, v: int, half: int, mask: Optional[np.ndarray] = None) -> np.ndarray:
    sl = (slice(max(v - half, 0), v + half + 1), slice(max(u - half, 0), u + half + 1))
    x = a[sl]
    sel = np.isfinite(x) & (x > 0)
    if mask is not None:
        sel &= mask[sl]
    return x[sel]


def _zstats(z: np.ndarray) -> Dict[str, Any]:
    if len(z) == 0:
        return {"n": 0}
    q1, q3 = np.percentile(z, [25, 75])
    return {"n": int(len(z)), "median_mm": float(np.median(z)) * 1e3, "std_mm": float(np.std(z)) * 1e3,
            "iqr_mm": float(q3 - q1) * 1e3}


def _footprint(C: np.ndarray, mask: np.ndarray, n: np.ndarray) -> Dict[str, float]:
    """Length/width of the mask's 3D points projected on the support plane (p1..p99 extent)."""
    P = C[mask & np.isfinite(C[..., 2])]
    if len(P) < 30:
        return {}
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    Q = np.c_[P @ e1, P @ e2]
    Q -= Q.mean(axis=0)
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    A = Q @ Vt.T
    ext = np.percentile(A, 99, axis=0) - np.percentile(A, 1, axis=0)
    return {"length_mm": float(ext[0]) * 1e3, "width_mm": float(ext[1]) * 1e3}


MASK_ERODE_PX = 2  # eroded mask = 5x5 box erosion (2 px off every side) of the segmap region


def _dstats(z_m: np.ndarray) -> Dict[str, Any]:
    if len(z_m) == 0:
        return {"n_valid": 0}
    z = z_m * 1e3
    return {"n_valid": int(len(z)), "median_mm": float(np.median(z)), "mean_mm": float(np.mean(z)),
            "std_mm": float(np.std(z)), "min_mm": float(np.min(z)), "max_mm": float(np.max(z)),
            "p5_mm": float(np.percentile(z, 5)), "p95_mm": float(np.percentile(z, 95))}


def mask_rows(run: str, kind: str, depths: Dict[str, np.ndarray], seg: np.ndarray, labels: List[str],
              confs: List[float], raw_px: Dict[int, int], K: np.ndarray, T: np.ndarray,
              body_valid: bool) -> List[Dict[str, Any]]:
    """One row per (detected object, algorithm): depth inside the mask, centroid, height."""
    import cv2

    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_depth as CD  # noqa: E402

    rows: List[Dict[str, Any]] = []
    ids = [int(i) for i in np.unique(seg) if i > 0]
    all_m = cv2.dilate((seg > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    k_er = 2 * MASK_ERODE_PX + 1
    for i in ids:
        m = seg == i
        m8 = m.astype(np.uint8)
        er = cv2.erode(m8, np.ones((k_er, k_er), np.uint8)) > 0
        ring_geom = (cv2.dilate(m8, np.ones((41, 41), np.uint8)) > 0) & \
            ~(cv2.dilate(m8, np.ones((9, 9), np.uint8)) > 0) & ~all_m
        med = {}
        for algo, z in depths.items():
            valid = np.isfinite(z) & (z > 0)
            C = CD._heights_body(z, K, np.eye(4))
            row: Dict[str, Any] = {
                "run": run, "capture": kind, "algorithm": algo, "object_id": i,
                "label": labels[i - 1] if i - 1 < len(labels) else f"obj{i}",
                "score": float(confs[i - 1]) if i - 1 < len(confs) else None,
                "mask_px_sam2": raw_px.get(i), "mask_px": int(m.sum()), "mask_px_eroded": int(er.sum()),
                "erosion": f"{MASK_ERODE_PX} px ({k_er}x{k_er} box)",
                "valid_frac_full": float(valid[m].mean()) if m.any() else None,
                "valid_frac_eroded": float(valid[er].mean()) if er.any() else None,
            }
            for tag, mm in (("full", m), ("eroded", er)):
                for kk, v in _dstats(z[mm & valid]).items():
                    row[f"depth_{tag}_{kk}"] = v
            sel = er & valid if (er & valid).sum() >= 10 else m & valid
            if sel.any():
                c = np.median(C[sel], axis=0)
                b = T[:3, :3] @ c + T[:3, 3]
                row.update({"centroid_cam_x_mm": float(c[0]) * 1e3, "centroid_cam_y_mm": float(c[1]) * 1e3,
                            "centroid_cam_z_mm": float(c[2]) * 1e3,
                            "centroid_body_x_mm": float(b[0]) * 1e3, "centroid_body_y_mm": float(b[1]) * 1e3,
                            "centroid_body_z_mm": float(b[2]) * 1e3,
                            "centroid_pixels": "eroded" if (er & valid).sum() >= 10 else "full"})
            row["body_frame_valid"] = body_valid
            lp = CD._local_plane(C[ring_geom & valid])
            if lp is not None and sel.any():
                H = (C[sel] @ lp["n"] + lp["d"]) * 1e3
                row.update({"height_median_mm": float(np.median(H)), "height_p95_mm": float(np.percentile(H, 95)),
                            "height_max_mm": float(np.max(H)), "support_plane_rms_mm": lp["rms_mm"],
                            "support_plane_ring_px": lp["n_ring"]})
            med[algo] = row.get("depth_eroded_median_mm")
            rows.append(row)
        both = er & np.all([np.isfinite(z) & (z > 0) for z in depths.values()], axis=0)
        pix = float(np.median(depths["ffs"][both] - depths["crestereo"][both])) * 1e3 if both.any() else None
        dmed = (med["ffs"] - med["crestereo"]) if None not in (med.get("ffs"), med.get("crestereo")) else None
        for r in rows[-len(depths):]:
            r["ffs_minus_cre_median_depth_mm"] = dmed
            r["ffs_minus_cre_pixelwise_median_mm"] = pix
    return rows


MASK_CSV_COLS = [
    "run", "capture", "algorithm", "object_id", "label", "score", "mask_px_sam2", "mask_px", "mask_px_eroded",
    "erosion", "valid_frac_full", "valid_frac_eroded",
    "depth_eroded_median_mm", "depth_eroded_mean_mm", "depth_eroded_std_mm", "depth_eroded_min_mm",
    "depth_eroded_max_mm", "depth_eroded_p5_mm", "depth_eroded_p95_mm",
    "depth_full_median_mm", "depth_full_mean_mm", "depth_full_std_mm", "depth_full_min_mm",
    "depth_full_max_mm", "depth_full_p5_mm", "depth_full_p95_mm",
    "centroid_cam_x_mm", "centroid_cam_y_mm", "centroid_cam_z_mm",
    "centroid_body_x_mm", "centroid_body_y_mm", "centroid_body_z_mm", "centroid_pixels", "body_frame_valid",
    "height_median_mm", "height_p95_mm", "height_max_mm", "support_plane_rms_mm",
    "ffs_minus_cre_median_depth_mm", "ffs_minus_cre_pixelwise_median_mm",
]


def write_mask_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MASK_CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def masks_markdown(rows: List[Dict[str, Any]]) -> str:
    """The report's per-mask tables (regenerate with --masks-md)."""
    f = lambda x, d=1: "—" if x is None else f"{x:.{d}f}"  # noqa: E731
    out = ["| run | object (score, mask px) | algo | valid % | eroded mask Z: median / mean ± std (p5–p95) | "
           "full mask Z: median / mean ± std (min–max) | height above support median / p95 | FFS − CRE median Z |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(
            f"| {r['run']} | {r['label']} #{r['object_id']} ({f(r['score'], 2)}, {r['mask_px']}) | "
            f"{'CRE' if r['algorithm'] == 'crestereo' else 'FFS'} | {f(100 * r['valid_frac_full'] if r['valid_frac_full'] is not None else None, 0)} | "
            f"{f(r.get('depth_eroded_median_mm'))} / {f(r.get('depth_eroded_mean_mm'))} ± {f(r.get('depth_eroded_std_mm'))} "
            f"({f(r.get('depth_eroded_p5_mm'))}–{f(r.get('depth_eroded_p95_mm'))}) | "
            f"{f(r.get('depth_full_median_mm'))} / {f(r.get('depth_full_mean_mm'))} ± {f(r.get('depth_full_std_mm'))} "
            f"({f(r.get('depth_full_min_mm'))}–{f(r.get('depth_full_max_mm'))}) | "
            f"{f(r.get('height_median_mm'))} / {f(r.get('height_p95_mm'))} | {f(r.get('ffs_minus_cre_median_depth_mm'))} |")
    out += ["", "Mask centroids (median of the eroded mask's 3D points, mm):", "",
            "| run | object | algo | camera X, Y, Z | body X, Y, Z | body frame valid? |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(
            f"| {r['run']} | {r['label']} #{r['object_id']} | {'CRE' if r['algorithm'] == 'crestereo' else 'FFS'} | "
            f"{f(r.get('centroid_cam_x_mm'))}, {f(r.get('centroid_cam_y_mm'))}, {f(r.get('centroid_cam_z_mm'))} | "
            f"{f(r.get('centroid_body_x_mm'))}, {f(r.get('centroid_body_y_mm'))}, {f(r.get('centroid_body_z_mm'))} | "
            f"{'yes' if r['body_frame_valid'] else 'no (live pose not calibrated)'} |")
    return "\n".join(out)


def analyse(runs: List[str]) -> Dict[str, Any]:
    import cv2

    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_depth as CD  # noqa: E402
    from pipeline import calib as calib_mod
    from pipeline import obstacles as ob
    from pipeline.table_guard import fit_table

    T = ob.load_T_body_cam()
    all_mask_rows: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {"remote_gt": REMOTE_GT, "tape_top_reference_mm_unconfirmed": TAPE_TOP_REF_MM,
                              "table_taped_z_m": TABLE_TAPED_Z, "captures": []}
    for run in runs:
        d = RUNS_DIR / run
        dc = d / "depth_compare"
        if not (dc / "ffs_depth.npy").exists() or not (dc / "crestereo_depth.npy").exists():
            continue
        params = json.loads((d / "params.json").read_text())
        K = calib_mod.get_rectified_K(params)
        seg = np.load(d / "sam2" / "segmap.npy") if (d / "sam2" / "segmap.npy").exists() else np.zeros((400, 640), int)
        meta = json.loads((d / "meta.json").read_text())
        labels = meta.get("labels", [])
        depths = {k: np.load(dc / f"{k}_depth.npy") for k in ("crestereo", "ffs")}
        valid_both = np.all([(z > 0) & np.isfinite(z) for z in depths.values()], axis=0)
        cap: Dict[str, Any] = {"run": run, "kind": "recorded" if run in RECORDED else "live",
                               "depth_backend_at_capture": meta.get("depth_backend", "crestereo"),
                               "labels": labels,
                               "images": {"left": str(d / "left.png"), "right": str(d / "right.png"),
                                          "sam2_overlay": str(d / "sam2" / "overlay.png"),
                                          "compare": str(dc)},
                               "points": [], "objects": [], "table": {}}
        ids = [int(i) for i in np.unique(seg) if i > 0]
        # named points: the most interior pixel of each mask (backend-independent), 9x9 window inside the mask
        pts = []
        for i in ids:
            m = seg == i
            u, v, r = _interior_point(m)
            name = labels[i - 1] if i - 1 < len(labels) else f"obj{i}"
            pts.append({"name": f"{name} #{i} interior", "u": u, "v": v, "mask_id": i})
        anchor = (pts[0]["u"], pts[0]["v"]) if pts else (320, 300)
        tp = _table_patch(seg, valid_both, anchor)
        if tp is not None:
            pts.append({"name": "table patch 15x15", "u": tp[0], "v": tp[1], "mask_id": 0})
        for p in pts:
            rec = dict(p)
            for k, z in depths.items():
                if p["mask_id"]:
                    m = cv2.erode((seg == p["mask_id"]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    rec[k] = _zstats(_win(z, p["u"], p["v"], 4, m))
                else:
                    rec[k] = _zstats(_win(z, p["u"], p["v"], 7))
            if rec["crestereo"].get("n") and rec["ffs"].get("n"):
                rec["ffs_minus_cre_mm"] = rec["ffs"]["median_mm"] - rec["crestereo"]["median_mm"]
            cap["points"].append(rec)

        # per object: support plane, heights, footprint, FFS-CRE over the whole mask
        for k, z in depths.items():
            met = CD.analyse(z, K, T, seg if ids else None, labels)
            pts_b = ob.backproject_body(z, K, T)
            pts_b = pts_b[ob.workspace_mask(pts_b, ob.WORKSPACE)]
            cen, _ = ob.voxel_downsample(pts_b, ob.VOXEL_M)
            ref = TABLE_TAPED_Z.get(run, 0.224)
            tf = fit_table(cen, ref)
            cap["table"][k] = {"pipeline_fit": None if tf is None else tf.to_dict(),
                               "pixel_plane_local_rms_mm": (met.get("table_plane_local") or {}).get("rms_mm"),
                               "support_ring_rms_mm_median": met.get("support_rms_mm_median")}
            if run in TABLE_TAPED_Z and tf is not None:
                cap["table"][k]["taped_top_z_m"] = TABLE_TAPED_Z[run]
                cap["table"][k]["error_vs_taped_mm"] = (tf.top_z - TABLE_TAPED_Z[run]) * 1e3
            C = CD._heights_body(z, K, np.eye(4))
            for o in met.get("objects", []):
                if o.get("top_mm") is None:
                    continue
                i = o["id"]
                m = seg == i
                # recompute the ring plane to get its normal for the footprint
                m8 = m.astype(np.uint8)
                all_m = cv2.dilate((seg > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                ring = (cv2.dilate(m8, np.ones((41, 41), np.uint8)) > 0) & \
                       ~(cv2.dilate(m8, np.ones((9, 9), np.uint8)) > 0) & ~all_m & np.isfinite(C[..., 2])
                lp = CD._local_plane(C[ring])
                fp = _footprint(C, m, lp["n"]) if lp else {}
                entry = next((e for e in cap["objects"] if e["id"] == i), None)
                if entry is None:
                    entry = {"id": i, "label": o["label"], "xy_body_m": o.get("xy_m")}
                    both = m & valid_both
                    entry["ffs_minus_cre_mask_median_mm"] = float(np.median(depths["ffs"][both] - depths["crestereo"][both])) * 1e3
                    cap["objects"].append(entry)
                entry[k] = {"top_p95_mm": o["top_mm"], "top_median_mm": o.get("median_mm"),
                            "support_rms_mm": o.get("support_rms_mm"), **fp}
        if tp is not None:
            sl = (slice(tp[1] - 7, tp[1] + 8), slice(tp[0] - 7, tp[0] + 8))
            cap["table"]["ffs_minus_cre_patch_median_mm"] = float(np.median(depths["ffs"][sl] - depths["crestereo"][sl])) * 1e3
        cap["ffs_minus_cre_frame_median_abs_mm"] = float(np.median(np.abs(depths["ffs"][valid_both] - depths["crestereo"][valid_both]))) * 1e3
        raw_px: Dict[int, int] = {}
        if (d / "sam2" / "masks.npy").exists():
            mk = np.load(d / "sam2" / "masks.npy")
            mk = mk.reshape(-1, *mk.shape[-2:]) if mk.ndim >= 3 else mk[None]
            raw_px = {j + 1: int(np.asarray(x).astype(bool).sum()) for j, x in enumerate(mk)}
        cap["masks"] = mask_rows(run, cap["kind"], depths, seg, labels, meta.get("confidences", []), raw_px,
                                 K, T, body_valid=run in RECORDED)
        all_mask_rows.extend(cap["masks"])
        report["captures"].append(cap)
    report["mask_method"] = {
        "erosion": f"{MASK_ERODE_PX} px ({2 * MASK_ERODE_PX + 1}x{2 * MASK_ERODE_PX + 1} box) on the SAM2 segmap region",
        "invalid_pixels": "depth <= 0 or non-finite are excluded from every statistic; valid_frac reports how many remained",
        "depth": "camera-frame Z (along the optical axis), from each algorithm's disparity via the same Q matrix",
        "centroid": "per-axis median of the 3D points of the valid eroded mask (full mask if < 10 valid eroded px)",
        "body_frame": "T_body_cam from pipeline/calib/hand_eye.yaml; valid only for the recorded captures",
        "height": "distance to a RANSAC plane fitted in the camera frame to the ring 4..20 px around the mask (other masks excluded), over the eroded mask",
        "mask_px": "segmap pixels (later SAM2 masks overwrite earlier ones where they overlap); mask_px_sam2 is the raw SAM2 mask",
    }
    (DOCS / "ffs_vs_crestereo_depth.json").write_text(json.dumps(report, indent=2))
    write_mask_csv(all_mask_rows, DOCS / "ffs_vs_crestereo_masks.csv")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="time every engine in its venv, then --analyse")
    ap.add_argument("--engine", choices=("crestereo", "ffs", "ffs-worker"))
    ap.add_argument("--analyse", action="store_true", help="depth-in-mm report from saved depths")
    ap.add_argument("--masks-md", action="store_true", help="print the report's per-mask tables from the depth JSON")
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--save-depth", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.engine:
        r = run_engine(a.engine, a.runs, a.warmup, a.repeats, a.save_depth)
        a.out.write_text(json.dumps(r, indent=2))
        return 0
    if a.all:
        run_all(a.runs, a.warmup, a.repeats)
        p = subprocess.run([str(GSM_PY), str(Path(__file__).resolve()), "--analyse", "--runs", *a.runs],
                           cwd=str(ROOT))
        return p.returncode
    if a.masks_md:
        rep = json.loads((DOCS / "ffs_vs_crestereo_depth.json").read_text())
        print(masks_markdown([r for c in rep["captures"] for r in c.get("masks", [])]))
        return 0
    if a.analyse:
        analyse(a.runs)
        print(f"wrote {DOCS / 'ffs_vs_crestereo_depth.json'}")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
