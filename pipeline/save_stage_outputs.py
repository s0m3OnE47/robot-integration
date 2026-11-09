"""Persist GroundingDINO / SAM2 / CREStereo stage outputs into a run directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np


def _colormap_float(img: np.ndarray, *, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Normalize float map → JET/INFERNO BGR uint8."""
    x = np.asarray(img, dtype=np.float32)
    if valid is None:
        valid = np.isfinite(x) & (x > 0)
    vis = np.zeros(x.shape, dtype=np.uint8)
    if np.any(valid):
        lo, hi = np.percentile(x[valid], [2, 98])
        hi = max(float(hi), float(lo) + 1e-6)
        norm = np.clip((x - lo) / (hi - lo), 0, 1)
        vis = (norm * 255).astype(np.uint8)
    return cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)


def _draw_boxes(
    image_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: Sequence[str],
    confidences: np.ndarray,
) -> np.ndarray:
    out = image_bgr.copy()
    for i, (box, label, score) in enumerate(zip(boxes_xyxy, labels, confidences)):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = (
            int(37 * (i + 1) % 255),
            int(17 * (i + 3) % 255),
            int(29 * (i + 5) % 255),
        )
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {float(score):.2f}"
        cv2.putText(
            out,
            text,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return out


def _colorize_masks(
    image_bgr: np.ndarray,
    masks: Optional[np.ndarray],
    alpha: float = 0.45,
) -> np.ndarray:
    out = image_bgr.copy()
    if masks is None or len(masks) == 0:
        return out
    overlay = out.copy()
    for i, m in enumerate(masks):
        color = np.array(
            [
                int(37 * (i + 1) % 255),
                int(17 * (i + 3) % 255),
                int(29 * (i + 5) % 255),
            ],
            dtype=np.uint8,
        )
        overlay[m.astype(bool)] = color
    return cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)


def save_grounding_dino(
    run_dir: Union[str, Path],
    *,
    image_bgr: np.ndarray,
    prompt: str,
    boxes_xyxy: np.ndarray,
    labels: List[str],
    confidences: np.ndarray,
    stage: str = "grounding_dino",
) -> Path:
    """Detection stage outputs under ``run_dir/<stage>/`` (``grounding_dino`` or ``sam31``)."""
    d = Path(run_dir) / stage
    d.mkdir(parents=True, exist_ok=True)
    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    scores = np.asarray(confidences, dtype=np.float32)
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "box_format": "xyxy",
        "detections": [
            {
                "id": i + 1,
                "label": labels[i],
                "score": float(scores[i]),
                "bbox_xyxy": boxes[i].tolist(),
            }
            for i in range(len(labels))
        ],
    }
    with (d / "detections.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    np.savez(d / "detections.npz", boxes_xyxy=boxes, labels=np.asarray(labels), scores=scores)
    cv2.imwrite(str(d / "boxes.png"), _draw_boxes(image_bgr, boxes, labels, scores))
    return d


def save_sam2(
    run_dir: Union[str, Path],
    *,
    image_bgr: np.ndarray,
    masks: Optional[np.ndarray],
    segmap: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: List[str],
    confidences: np.ndarray,
    annotate_fn,
) -> Path:
    d = Path(run_dir) / "sam2"
    d.mkdir(parents=True, exist_ok=True)
    if masks is not None:
        np.save(d / "masks.npy", np.asarray(masks, dtype=bool))
    np.save(d / "segmap.npy", np.asarray(segmap, dtype=np.int32))
    seg_vis = (segmap.astype(np.float32) * (255.0 / max(int(segmap.max()), 1))).astype(np.uint8)
    cv2.imwrite(str(d / "segmap.png"), seg_vis)
    cv2.imwrite(str(d / "masks_overlay.png"), _colorize_masks(image_bgr, masks))
    overlay = annotate_fn(image_bgr, masks, boxes_xyxy, labels, confidences)
    cv2.imwrite(str(d / "overlay.png"), overlay)
    # Per-instance binary masks for convenience
    if masks is not None:
        inst = d / "instances"
        inst.mkdir(exist_ok=True)
        for i, m in enumerate(masks):
            name = labels[i] if i < len(labels) else f"obj{i+1}"
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "obj"
            cv2.imwrite(str(inst / f"{i+1:02d}_{safe}.png"), (m.astype(np.uint8) * 255))
    return d


def save_crestereo(
    run_dir: Union[str, Path],
    *,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    disp: np.ndarray,
    depth: np.ndarray,
    stage: str = "crestereo",
) -> Path:
    """Depth stage outputs under ``run_dir/<stage>/`` (``crestereo`` or ``ffs``)."""
    d = Path(run_dir) / stage
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "left.png"), left_bgr)
    cv2.imwrite(str(d / "right.png"), right_bgr)
    np.save(d / "disp.npy", np.asarray(disp, dtype=np.float32))
    np.save(d / "depth.npy", np.asarray(depth, dtype=np.float32))
    cv2.imwrite(str(d / "disp.png"), _colormap_float(disp))
    cv2.imwrite(str(d / "depth.png"), _colormap_float(depth))
    # Side-by-side preview: left | depth
    depth_vis = _colormap_float(depth)
    h = min(left_bgr.shape[0], depth_vis.shape[0])
    preview = np.hstack([left_bgr[:h], depth_vis[:h]])
    cv2.imwrite(str(d / "left_depth_preview.png"), preview)
    return d
