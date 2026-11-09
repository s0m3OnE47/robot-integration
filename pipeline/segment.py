"""Left-eye open-vocabulary detection + segmentation.

Backends, one interface (``run(left_bgr, prompt) -> segmap, labels, boxes, masks, scores``
and ``annotate``):
  * ``Sam31Segmenter``  SAM 3.1 text-prompted segmentation (Meta), the default on this
                        branch. Runs in sam3/.venv through pipeline/seg_worker.py.
  * ``Segmenter``       GroundingDINO -> SAM 2 (Grounded-SAM-2/.venv), the fallback.
Pick with ``make_segmenter(backend)`` or env ``OPENARM_SEG_BACKEND=sam3.1|gdino-sam2``.
"""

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


# --- SAM 3.1 -------------------------------------------------------------------------

SAM3_PYTHON = Path(__import__("os").environ.get("OPENARM_SAM3_PYTHON", ROOT / "sam3" / ".venv" / "bin" / "python"))
SEG_WORKER = Path(__file__).resolve().parent / "seg_worker.py"
SEG_BACKENDS = ("sam3.1", "gdino-sam2")
DEFAULT_SEG_BACKEND = "sam3.1"


def split_prompt(prompt: str) -> List[str]:
    """GroundingDINO-style ``"remote control. tape."`` -> ``["remote control", "tape"]``."""
    return [p.strip() for p in str(prompt).split(".") if p.strip()]


def annotate_masks(left_bgr: np.ndarray, masks, boxes, labels, confidences=None) -> np.ndarray:
    """Coloured masks, boxes and ``label score`` text (no extra dependencies)."""
    out = left_bgr.copy()
    rng = np.random.default_rng(7)
    over = out.copy()
    for i, lab in enumerate(labels):
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        if masks is not None and i < len(masks):
            over[np.asarray(masks[i]).astype(bool)] = col
        if boxes is not None and i < len(boxes):
            x0, y0, x1, y1 = [int(round(float(v))) for v in boxes[i]]
            cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
            txt = f"{lab} {float(confidences[i]):.2f}" if confidences is not None and i < len(confidences) else str(lab)
            cv2.putText(out, txt, (x0, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, txt, (x0, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return cv2.addWeighted(over, 0.45, out, 0.55, 0)


class Sam31Segmenter:
    """SAM 3.1 text-prompted instance segmentation through a persistent worker process.

    Each ``.``-separated phrase of the prompt is one SAM 3.1 text query on the same image
    encoding; every instance above ``threshold`` becomes one detection labelled with its
    phrase. Instances are ordered by phrase, then by score, so segmap id i = labels[i-1].
    """

    backend = "sam3.1"

    def __init__(self, *, threshold: Optional[float] = None, dtype: Optional[str] = None,
                 python: Optional[str] = None, device: Optional[str] = None, startup_timeout_s: float = 300.0,
                 runtime: Optional[str] = None):
        import json as _json
        import os
        import subprocess
        import threading

        self._json = _json
        self.threshold = float(threshold if threshold is not None else os.environ.get("OPENARM_SAM31_THRESH", 0.5))
        self.dtype = dtype or os.environ.get("OPENARM_SAM31_DTYPE", "bf16")
        # "pytorch" (default) or "trt" (ViT trunk on TensorRT, opt-in: slower, see seg_worker);
        # env OPENARM_SAM31_RUNTIME
        self.requested_runtime = (runtime or os.environ.get("OPENARM_SAM31_RUNTIME") or "pytorch").lower()
        self.last_ms: dict = {}
        self.peak_mib = float("nan")
        self._lock = threading.Lock()
        py = Path(python) if python else SAM3_PYTHON
        if not py.exists():
            raise FileNotFoundError(f"sam3 venv python not found at {py}; see docs/SAM31_YOLO26_TEST_REPORT.md "
                                    "or use OPENARM_SEG_BACKEND=gdino-sam2")
        self._proc = subprocess.Popen([str(py), "-I", str(SEG_WORKER), "--dtype", self.dtype,
                                       "--runtime", self.requested_runtime],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
                                      cwd=str(ROOT / "sam3"))
        box: dict = {}

        def _wait() -> None:
            try:
                box["hdr"] = self._recv_header()
            except Exception as e:  # noqa: BLE001
                box["err"] = e

        t = threading.Thread(target=_wait, daemon=True)
        t.start()
        t.join(startup_timeout_s)
        if t.is_alive() or "err" in box or not box.get("hdr", {}).get("ok"):
            err = box.get("err") or box.get("hdr", {}).get("error") or "timeout"
            self.close()
            raise RuntimeError(f"SAM 3.1 worker failed to start: {err}")
        self.model = box["hdr"].get("model", "SAM 3.1")
        self.runtime = box["hdr"].get("runtime", "pytorch")
        if self.runtime != "pytorch":
            self.model += f" [{self.runtime}: {box['hdr'].get('engine')}]"

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError(f"SAM 3.1 worker closed its output (exit {self._proc.poll()})")
            buf.extend(chunk)
        return bytes(buf)

    def _recv_header(self) -> dict:
        import struct

        (n,) = struct.unpack("<I", self._recv_exact(4))
        return self._json.loads(self._recv_exact(n).decode("utf-8"))

    def _send(self, header: dict, payload: bytes = b"") -> None:
        import struct

        hb = self._json.dumps(header).encode("utf-8")
        self._proc.stdin.write(struct.pack("<I", len(hb)) + hb + payload)
        self._proc.stdin.flush()

    def close(self) -> None:
        p, self._proc = getattr(self, "_proc", None), None
        if p is None:
            return
        try:
            if p.poll() is None:
                import struct

                hb = self._json.dumps({"cmd": "quit"}).encode("utf-8")
                p.stdin.write(struct.pack("<I", len(hb)) + hb)
                p.stdin.flush()
            p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            p.kill()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def segment(self, left_bgr: np.ndarray, prompts: List[str]):
        rgb = np.ascontiguousarray(left_bgr[:, :, 2::-1])
        h, w = rgb.shape[:2]
        with self._lock:
            self._send({"cmd": "segment", "h": h, "w": w, "prompts": list(prompts), "threshold": self.threshold},
                       rgb.tobytes())
            hdr = self._recv_header()
            if not hdr.get("ok"):
                raise RuntimeError(f"SAM 3.1 worker error: {hdr.get('error')}")
            payload = self._recv_exact(int(hdr.get("nbytes", 0)))
        n = int(hdr["n"])
        masks = (np.unpackbits(np.frombuffer(payload, np.uint8))[: n * h * w].reshape(n, h, w).astype(bool)
                 if n else np.zeros((0, h, w), bool))
        self.last_ms = hdr.get("ms", {})
        self.peak_mib = float(hdr.get("peak_mib", float("nan")))
        return list(hdr["labels"]), np.asarray(hdr["scores"], np.float32), \
            np.asarray(hdr["boxes"], np.float32).reshape(-1, 4), masks

    def run(self, left_bgr: np.ndarray, prompt: str):
        labels, scores, boxes, masks = self.segment(left_bgr, split_prompt(prompt))
        # phrase order (as prompted), then score: stable segmap ids
        phrases = split_prompt(prompt)
        order = sorted(range(len(labels)), key=lambda i: (phrases.index(labels[i]) if labels[i] in phrases else 99,
                                                          -float(scores[i])))
        labels = [labels[i] for i in order]
        scores, boxes, masks = scores[order], boxes[order], masks[order]
        h, w = left_bgr.shape[:2]
        segmap = masks_to_segmap(masks if len(masks) else None, h, w, dilate_px=0)
        return segmap, labels, boxes, masks, scores

    def annotate(self, left_bgr: np.ndarray, masks, boxes, labels, confidences=None) -> np.ndarray:
        return annotate_masks(left_bgr, masks, boxes, labels, confidences)


def resolve_seg_backend(backend: Optional[str] = None) -> str:
    import os

    b = (backend or os.environ.get("OPENARM_SEG_BACKEND") or DEFAULT_SEG_BACKEND).strip().lower()
    if b in ("sam3.1", "sam31", "sam3"):
        return "sam3.1"
    if b in ("gdino-sam2", "gdino", "sam2", "grounded-sam2"):
        return "gdino-sam2"
    raise ValueError(f"unknown segmentation backend {b!r}; choose one of {SEG_BACKENDS}")


def make_segmenter(backend: Optional[str] = None, device: Optional[str] = None):
    """Segmenter by name (``sam3.1`` | ``gdino-sam2``); default env OPENARM_SEG_BACKEND, else sam3.1."""
    b = resolve_seg_backend(backend)
    if b == "gdino-sam2":
        seg = Segmenter(device=device)
        seg.backend = "gdino-sam2"
        return seg
    return Sam31Segmenter(device=device)
