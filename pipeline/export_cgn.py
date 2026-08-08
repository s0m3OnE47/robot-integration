"""Export Contact-GraspNet inputs and launch inference in a separate TF env."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CGN_ROOT = ROOT / "contact_graspnet"
CGN_RUNNER = Path(__file__).resolve().parent / "cgn_runner.py"
DEFAULT_CKPT = "checkpoints/scene_test_2048_bs3_hor_sigma_001"

# Upstream / TF noise lines to drop from subprocess output.
_CGN_NOISE = re.compile(
    r"(?i)("
    r"tensorflow|tf\.|keras|deprecat|warning:|userwarning|"
    r"yamlloadwarning|numa node|bfc_allocator|onednn|"
    r"stream_executor|cuda_gpu_executor|cuda_dnn|"
    r"pointnet2/tf_ops|--- get model|^\('loading '|"
    r"extracted region cube|instructions for updating|"
    r"colocations handled|garbage collection"
    r")"
)


def _filter_cgn_output(text: str) -> str:
    keep = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if _CGN_NOISE.search(s):
            continue
        keep.append(line)
    return "\n".join(keep)


def clean_object_depth(
    depth: np.ndarray,
    segmap: np.ndarray,
    *,
    z_slack: float = 0.04,
) -> np.ndarray:
    """Zero depth outliers on each instance (glossy/stereo failures)."""
    depth = np.asarray(depth, dtype=np.float32).copy()
    seg = np.asarray(segmap)
    for sid in np.unique(seg):
        if sid <= 0:
            continue
        m = seg == sid
        z = depth[m]
        z = z[z > 0]
        if z.size == 0:
            continue
        med = float(np.median(z))
        bad = m & ((depth <= 0) | (depth < med - z_slack) | (depth > med + z_slack))
        depth[bad] = 0.0
    return depth


def mask_depth_to_objects(
    depth: np.ndarray,
    segmap: np.ndarray,
    *,
    dilate_px: int = 2,
    z_slack: float = 0.04,
) -> np.ndarray:
    """Keep only object depth so CGN cannot grasp nearby clutter or background.

    Contact-GraspNet's local region is a ≥0.3 m cube. For a phone that cube
    includes arm/torso unless the scene cloud is restricted to the mask.

    Important: do **not** keep raw depth in a dilated ring — that ring often
    sees the floor *behind* a hand-held object (~1.5 m) and CGN happily
    grasps those ghost points (they still project near the silhouette).
    Dilated pixels are filled with the object's median depth instead.
    """
    depth = clean_object_depth(depth, segmap, z_slack=z_slack)
    seg = np.asarray(segmap)
    out = np.zeros_like(depth, dtype=np.float32)
    for sid in np.unique(seg):
        if sid <= 0:
            continue
        core = (seg == sid) & (depth > 0)
        if not np.any(core):
            continue
        med = float(np.median(depth[core]))
        region = core
        if dilate_px > 0:
            k = 2 * int(dilate_px) + 1
            region = cv2.dilate(
                core.astype(np.uint8), np.ones((k, k), np.uint8), 1
            ).astype(bool)
        out[core] = depth[core]
        ring = region & ~core
        out[ring] = med
    return out


def refine_grasps_on_mask(
    grasps: Dict[str, Any],
    *,
    K: np.ndarray,
    masks: Optional[np.ndarray] = None,
    segmap: Optional[np.ndarray] = None,
    erode_px: int = 2,
    max_centroid_dist_px: Optional[float] = None,
) -> Dict[str, Any]:
    """Prefer contacts on the eroded object mask (phone body, not fingertips).

    Re-ranks remaining grasps by ``score / (1 + dist_to_mask_centroid_px)``.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if masks is not None and len(masks) > 0:
        inst_masks = [np.asarray(m).astype(bool) for m in masks]
    elif segmap is not None:
        seg = np.asarray(segmap)
        ids = [i for i in np.unique(seg) if i > 0]
        inst_masks = [(seg == i) for i in ids]
    else:
        return grasps

    kernel = None
    if erode_px > 0:
        k = 2 * int(erode_px) + 1
        kernel = np.ones((k, k), dtype=np.uint8)

    out_segments: Dict[str, Any] = {}
    segments = grasps.get("segments", {})
    for seg_key, payload in segments.items():
        Ts = np.asarray(payload.get("grasps", []), dtype=np.float64)
        scores = np.asarray(payload.get("scores", []), dtype=np.float64)
        cps = payload.get("contact_pts")
        if Ts.ndim != 3 or len(Ts) == 0 or cps is None:
            out_segments[seg_key] = payload
            continue
        cps_a = np.asarray(cps, dtype=np.float64)

        # Map segment id "1" → mask index 0
        try:
            mi = int(seg_key) - 1
        except Exception:
            mi = 0
        if mi < 0 or mi >= len(inst_masks):
            mi = 0
        m = inst_masks[mi]
        if kernel is not None:
            m = cv2.erode(m.astype(np.uint8), kernel, 1).astype(bool)
        if not np.any(m):
            m = inst_masks[mi]
        ys, xs = np.where(m)
        if len(xs) == 0:
            out_segments[seg_key] = payload
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        h, w = m.shape

        keep_T, keep_s, keep_c, keep_rank = [], [], [], []
        for T, s, c in zip(Ts, scores, cps_a):
            u = K[0, 0] * c[0] / c[2] + K[0, 2]
            v = K[1, 1] * c[1] / c[2] + K[1, 2]
            ui, vi = int(round(u)), int(round(v))
            if not (0 <= ui < w and 0 <= vi < h and m[vi, ui]):
                continue
            dist = float(np.hypot(u - cx, v - cy))
            if max_centroid_dist_px is not None and dist > max_centroid_dist_px:
                continue
            keep_T.append(T)
            keep_s.append(float(s))
            keep_c.append(c)
            keep_rank.append(float(s) / (1.0 + dist / 20.0))

        if not keep_T:
            # Fall back to un-eroded mask if erosion wiped everything.
            m = inst_masks[mi]
            ys, xs = np.where(m)
            cx, cy = float(xs.mean()), float(ys.mean())
            for T, s, c in zip(Ts, scores, cps_a):
                u = K[0, 0] * c[0] / c[2] + K[0, 2]
                v = K[1, 1] * c[1] / c[2] + K[1, 2]
                ui, vi = int(round(u)), int(round(v))
                if not (0 <= ui < w and 0 <= vi < h and m[vi, ui]):
                    continue
                dist = float(np.hypot(u - cx, v - cy))
                keep_T.append(T)
                keep_s.append(float(s))
                keep_c.append(c)
                keep_rank.append(float(s) / (1.0 + dist / 20.0))

        if not keep_T:
            out_segments[seg_key] = payload
            continue

        order = np.argsort(-np.asarray(keep_rank))
        out_segments[seg_key] = {
            "grasps": [keep_T[i].tolist() for i in order],
            "scores": [keep_s[i] for i in order],
            "contact_pts": [keep_c[i].tolist() for i in order],
        }

    result = dict(grasps)
    result["segments"] = out_segments
    return result


def export_scene_npy(
    path: Union[str, Path],
    *,
    depth: np.ndarray,
    K: np.ndarray,
    segmap: np.ndarray,
    rgb_bgr: np.ndarray,
    mask_depth: bool = True,
    depth_mask_dilate_px: int = 2,
) -> Path:
    """Write a .npz compatible with contact_graspnet.data.load_available_input_data.

    Uses ``.npz`` (not pickled ``.npy``) so NumPy 1.x TF envs can load files
    written by NumPy 2.x PyTorch envs. RGB is stored as BGR because CGN converts
    BGR→RGB on load.
    """
    path = Path(path)
    if path.suffix.lower() == ".npy":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    depth_out = np.asarray(depth, dtype=np.float32)
    if mask_depth:
        depth_out = mask_depth_to_objects(
            depth_out, segmap, dilate_px=depth_mask_dilate_px
        )
    np.savez(
        str(path),
        depth=depth_out,
        K=np.asarray(K, dtype=np.float64).reshape(3, 3),
        segmap=np.asarray(segmap, dtype=np.int32),
        rgb=np.asarray(rgb_bgr, dtype=np.uint8),
    )
    return path


def run_contact_graspnet(
    scene_npy: Union[str, Path],
    *,
    cgn_python: Union[str, Path],
    ckpt_dir: Optional[Union[str, Path]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    local_regions: bool = True,
    filter_grasps: bool = True,
    skip_border_objects: bool = False,
    forward_passes: int = 1,
    z_range: Optional[List[float]] = None,
    filter_thres: float = 0.01,
    first_thres: Optional[float] = 0.15,
    second_thres: Optional[float] = 0.1,
    visualize: bool = False,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Subprocess Contact-GraspNet via pipeline/cgn_runner.py (separate TF env)."""
    scene_npy = Path(scene_npy).resolve()
    out_dir = Path(out_dir or scene_npy.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    grasps_json = out_dir / "grasps.json"
    ckpt = Path(ckpt_dir or (CGN_ROOT / DEFAULT_CKPT))
    if not ckpt.is_absolute():
        ckpt = (CGN_ROOT / ckpt).resolve()

    cmd = [
        str(cgn_python),
        str(CGN_RUNNER),
        "--np_path",
        str(scene_npy),
        "--ckpt_dir",
        str(ckpt),
        "--out_json",
        str(grasps_json),
        "--cgn_root",
        str(CGN_ROOT),
        "--forward_passes",
        str(int(forward_passes)),
        "--z_range",
        json.dumps(z_range or [0.2, 1.8]),
        "--filter_thres",
        str(float(filter_thres)),
    ]
    if first_thres is not None:
        cmd.extend(["--first_thres", str(float(first_thres))])
    if second_thres is not None:
        cmd.extend(["--second_thres", str(float(second_thres))])
    if local_regions:
        cmd.append("--local_regions")
    if filter_grasps:
        cmd.append("--filter_grasps")
    if skip_border_objects:
        cmd.append("--skip_border_objects")
    if visualize:
        cmd.append("--visualize")

    env = os.environ.copy()
    # TF custom ops need the CGN env's CUDA/cuDNN libs on LD_LIBRARY_PATH.
    cgn_lib = str(Path(cgn_python).resolve().parent.parent / "lib")
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = cgn_lib + (os.pathsep + prev if prev else "")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    env.setdefault("TF_ENABLE_GPU_GARBAGE_COLLECTION", "false")
    env.setdefault("PYTHONWARNINGS", "ignore")

    proc = subprocess.run(
        cmd,
        cwd=str(CGN_ROOT),
        env=env,
        timeout=timeout,
        check=False,
        capture_output=True,
        text=True,
    )
    filtered = _filter_cgn_output((proc.stdout or "") + "\n" + (proc.stderr or ""))
    if filtered:
        print(filtered)
    if proc.returncode != 0:
        # On failure, surface raw stderr so real errors are not lost.
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"Contact-GraspNet failed (exit {proc.returncode}). "
            f"Ensure --cgn-python points at the TF conda env.\n{detail}"
        )
    if not grasps_json.is_file():
        raise FileNotFoundError(f"expected grasps JSON at {grasps_json}")
    with grasps_json.open("r", encoding="utf-8") as f:
        return json.load(f)
