"""Grounded-SAM-2 wrapper for left-eye detection + segmentation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GSAM_ROOT = ROOT / "Grounded-SAM-2"


def _ensure_gsam_path() -> None:
    p = str(GSAM_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)


def masks_to_segmap(
    masks: Optional[np.ndarray],
    height: int,
    width: int,
    *,
    dilate_px: int = 0,
) -> np.ndarray:
    """Convert (N,H,W) bool masks to int32 segmap (0=background, 1..=objects)."""
    seg = np.zeros((height, width), dtype=np.int32)
    if masks is None or len(masks) == 0:
        return seg
    kernel = None
    if dilate_px > 0:
        k = 2 * int(dilate_px) + 1
        kernel = np.ones((k, k), dtype=np.uint8)
    for i, m in enumerate(masks):
        mi = m.astype(bool)
        if kernel is not None:
            mi = cv2.dilate(mi.astype(np.uint8), kernel, iterations=1).astype(bool)
        seg[mi] = i + 1
    return seg


class Segmenter:
    """Lazy-load GroundedSAM2Pipeline against the Grounded-SAM-2 tree."""

    def __init__(
        self,
        *,
        sam2_checkpoint: Optional[str] = None,
        sam2_model_config: str = "configs/sam2.1/sam2.1_hiera_t.yaml",
        grounding_model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: Optional[str] = None,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ):
        _ensure_gsam_path()
        import logging
        import os
        import warnings

        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        warnings.filterwarnings("ignore")
        logging.getLogger("transformers").setLevel(logging.ERROR)
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

        from desktop_demo.pipeline import GroundedSAM2Pipeline

        ckpt = sam2_checkpoint or str(GSAM_ROOT / "checkpoints" / "sam2.1_hiera_tiny.pt")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self._pipe = GroundedSAM2Pipeline(
            sam2_checkpoint=ckpt,
            sam2_model_config=sam2_model_config,
            grounding_model_id=grounding_model_id,
            device=device,
            multimask_output=False,
            load_sam2=True,
        )

    def run(
        self,
        left_bgr: np.ndarray,
        prompt: str,
    ) -> Tuple[np.ndarray, List[str], np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Detect+segment.

        Returns:
            segmap, labels, boxes_xyxy, masks, confidences
        """
        if not prompt.endswith("."):
            prompt = prompt.strip() + "."
        left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
        result = self._pipe.detect_and_segment(
            left_rgb,
            prompt=prompt,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            segment=True,
        )
        h, w = left_bgr.shape[:2]
        # Keep mask tight — dilation pulls CGN contacts onto fingers/hand.
        segmap = masks_to_segmap(result.masks, h, w, dilate_px=0)
        return (
            segmap,
            result.labels,
            result.boxes_xyxy,
            result.masks,
            result.confidences,
        )

    def annotate(self, left_bgr: np.ndarray, masks, boxes, labels, confidences=None) -> np.ndarray:
        from desktop_demo.pipeline import DetectionResult, annotate_detection

        left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
        if confidences is None:
            confidences = np.ones((len(labels),), dtype=np.float32)
        det = DetectionResult(
            boxes_xyxy=boxes,
            labels=list(labels),
            confidences=np.asarray(confidences, dtype=np.float32),
            masks=masks,
        )
        return cv2.cvtColor(annotate_detection(left_rgb, det), cv2.COLOR_RGB2BGR)
