#!/usr/bin/env python3
"""Fast conveyor perception: YOLOE-26 text-prompted segmentation + FFS depth per mask.

Perception only. Nothing here moves the robot or talks to ros2_control.

Why YOLOE-26 and not YOLO26-seg: YOLO26-seg is closed-set (80 COCO classes, no
"box"/"package"/"parcel" class), while YOLOE-26 takes text prompts and keeps the same
YOLO26 speed. On the recorded box frame (20261101_075536), yolo26n-seg finds only the person;
yoloe-26m-seg (the default) finds the box ("cardboard box" 0.54) and the remote in ~14 ms.
26s misses more small objects, 26l at 640 px misses the desk objects. Measurements:
docs/SAM31_YOLO26_TEST_REPORT.md.

Runs in sam3/.venv (torch 2.10 + ultralytics). FFS depth runs in its own venv through
pipeline/ffs_worker.py, concurrently with YOLO on the GPU, so a frame costs about
max(YOLO, FFS) rather than their sum.

API:
    cp = ConveyorPerception(classes=["cardboard box", "package", "parcel"])
    out = cp.process(left_bgr, right_bgr, params)   # ConveyorFrame
    for d in out.detections: d.label, d.score, d.box, d.mask, d.depth["depth_eroded_median_mm"], d.grasps

CLI (live on the UDP :5000 rectified stream, logs FPS):
    sam3/.venv/bin/python -m pipeline.conveyor_loop --jetson 192.168.50.168 --duration 30 \
        --classes "cardboard box. package. parcel." --log outputs/conveyor/live.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import calib as calib_mod  # noqa: E402
from pipeline.mask_depth import camera_points, mask_depth  # noqa: E402
from pipeline.pose import PoseEstimationError  # noqa: E402

WEIGHTS = ROOT / "weights" / "ultralytics"
DEFAULT_MODEL = os.environ.get("OPENARM_CONVEYOR_MODEL", "yoloe-26m-seg.pt")
DEFAULT_CLASSES = ["cardboard box", "package", "parcel"]
LOGGER = logging.getLogger(__name__)


@dataclass
class ConveyorDetection:
    label: str
    score: float
    box: List[float]
    mask: np.ndarray
    depth: Dict[str, Any] = field(default_factory=dict)
    grasps: List[Any] = field(default_factory=list)


@dataclass
class ConveyorFrame:
    stamp: float
    detections: List[ConveyorDetection]
    timings_ms: Dict[str, float]
    depth: Optional[np.ndarray] = None
    pose_cam: Optional[np.ndarray] = None  # FoundationPose object-in-camera, when tracking is on


class ConveyorPerception:
    """Frame in -> masks, labels, scores, per-mask FFS depth (and optional grasp candidates) out."""

    def __init__(self, model: str = DEFAULT_MODEL, classes: Sequence[str] = DEFAULT_CLASSES, *,
                 conf: float = 0.25, imgsz: int = 640, depth_backend: Optional[str] = None,
                 hand_eye: Optional[Path] = None, grasps: bool = False, depth: bool = True,
                 device: str = "cuda", track_object: Optional[str] = None,
                 track_class: Optional[str] = None, grasp_source: str = "analytic"):
        import torch
        from ultralytics import YOLO, YOLOE

        self.torch = torch
        path = Path(model)
        if not path.exists():
            path = WEIGHTS / model
        self.model_name = path.name
        self.promptable = path.name.startswith("yoloe")
        cwd = os.getcwd()
        os.chdir(WEIGHTS)  # YOLOE fetches its MobileCLIP text encoder next to the weights
        try:
            if self.promptable:
                self.yolo = YOLOE(str(path))
                self.yolo.set_classes(list(classes))
            else:
                self.yolo = YOLO(str(path))
        finally:
            os.chdir(cwd)
        self.classes = list(classes)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.want_grasps = grasps
        # the conveyor needs per-frame speed: the analytic sampler (~10-150 ms) by default, not
        # sample_mask's GraspGen-X default (~0.4-1.8 s per object)
        self.grasp_source = grasp_source
        self.tracker = None
        # FoundationPose registers its mesh on the detection with this label (best score);
        # without one it takes the best-scoring detection of any class
        self.track_class = track_class
        if track_object:
            from pipeline.pose import FoundationPoseTracker

            self.tracker = FoundationPoseTracker(track_object)
        self.depth_model = None
        if depth:
            from pipeline.stereo_depth import make_depth_model

            self.depth_model = make_depth_model(depth_backend)
        self.T_body_cam = None
        if hand_eye is not False:
            try:
                from pipeline.grasp_sampler import load_T_body_cam

                self.T_body_cam = load_T_body_cam(hand_eye)
            except Exception:  # noqa: BLE001
                self.T_body_cam = None

    def close(self) -> None:
        for m in (self.depth_model, self.tracker):
            if m is not None and hasattr(m, "close"):
                m.close()

    def track_target(self, dets: Sequence[ConveyorDetection]) -> Optional[ConveyorDetection]:
        """Detection to register the tracked mesh on: best score among ``track_class``, else best overall."""
        pool = [d for d in dets if self.track_class is None or d.label == self.track_class]
        return max(pool, key=lambda d: d.score) if pool else None

    def _estimate_pose(self, left_bgr, depth, K, dets):
        if self.tracker.pose is not None:
            try:
                return self.tracker.track(left_bgr, depth, K)
            except PoseEstimationError as exc:
                self.tracker.pose = None
                LOGGER.warning("Lost object track: %s", exc)

        target = self.track_target(dets)
        if target is not None:
            target_depth = depth[target.mask]
            if np.count_nonzero(np.isfinite(target_depth) & (target_depth >= .001)) >= 4:
                try:
                    return self.tracker.register(left_bgr, depth, target.mask, K)
                except PoseEstimationError as exc:
                    LOGGER.warning("Object registration failed: %s", exc)
        return None

    def segment(self, left_bgr: np.ndarray):
        r = self.yolo.predict(left_bgr, conf=self.conf, imgsz=self.imgsz, retina_masks=True,
                              verbose=False, device=self.device)[0]
        n = 0 if r.boxes is None else len(r.boxes)
        h, w = left_bgr.shape[:2]
        if n == 0 or r.masks is None:
            return [], np.zeros(0, np.float32), np.zeros((0, 4), np.float32), np.zeros((0, h, w), bool)
        masks = r.masks.data.cpu().numpy() > 0.5
        if masks.shape[1:] != (h, w):
            masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                              for m in masks])
        labels = [r.names[int(c)] for c in r.boxes.cls]
        return labels, r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy(), masks

    def process(self, left_bgr: np.ndarray, right_bgr: np.ndarray, params: Dict[str, Any]) -> ConveyorFrame:
        t0 = time.perf_counter()
        box: Dict[str, Any] = {}

        def _depth() -> None:
            t = time.perf_counter()
            try:
                box["depth"], _ = self.depth_model.depth(left_bgr, right_bgr, params)
            except Exception as e:  # noqa: BLE001
                box["err"] = e
            box["ms"] = (time.perf_counter() - t) * 1e3

        th = None
        if self.depth_model is not None:
            th = threading.Thread(target=_depth, daemon=True)
            th.start()
        ts = time.perf_counter()
        labels, scores, boxes, masks = self.segment(left_bgr)
        seg_ms = (time.perf_counter() - ts) * 1e3
        if th is not None:
            th.join()
            if "err" in box:
                raise box["err"]
        depth = box.get("depth")
        tm = time.perf_counter()
        dets: List[ConveyorDetection] = []
        K = calib_mod.get_rectified_K(params)
        C = camera_points(depth, K) if depth is not None else None
        union = masks.any(axis=0) if len(masks) else None
        for i, lab in enumerate(labels):
            d = ConveyorDetection(lab, float(scores[i]), [float(v) for v in boxes[i]], masks[i])
            if depth is not None:
                d.depth = mask_depth(depth, masks[i], K, self.T_body_cam, all_masks=union, C=C)
            dets.append(d)
        md_ms = (time.perf_counter() - tm) * 1e3
        tg = time.perf_counter()
        if self.want_grasps and depth is not None and self.T_body_cam is not None:
            from pipeline.grasp_sampler import sample_mask

            for d in dets:
                d.grasps = sample_mask(depth, d.mask, K, self.T_body_cam, stride=2, source=self.grasp_source)
        g_ms = (time.perf_counter() - tg) * 1e3
        pose, p_ms = None, 0.0
        if self.tracker is not None and depth is not None:
            tp = time.perf_counter()
            pose = self._estimate_pose(left_bgr, depth, K, dets)
            p_ms = (time.perf_counter() - tp) * 1e3
        return ConveyorFrame(time.time(), dets, {"segment": seg_ms, "depth": box.get("ms", 0.0),
                                                 "mask_depth": md_ms, "grasp": g_ms, "pose": p_ms,
                                                 "depth_inference": float(getattr(self.depth_model, "last_ms", 0.0) or 0.0),
                                                 "total": (time.perf_counter() - t0) * 1e3}, depth, pose)


def annotate(left_bgr: np.ndarray, frame: ConveyorFrame) -> np.ndarray:
    from pipeline.segment import annotate_masks

    labels = [f"{d.label} {d.depth.get('depth_eroded_median_mm', float('nan')):.0f}mm" for d in frame.detections]
    return annotate_masks(left_bgr, [d.mask for d in frame.detections], [d.box for d in frame.detections],
                          labels, [d.score for d in frame.detections])


def run_live(a: argparse.Namespace) -> int:
    from pipeline.stereo_source import StereoSource

    classes = [c.strip() for c in a.classes.split(".") if c.strip()]
    cp = ConveyorPerception(a.model, classes, conf=a.conf, imgsz=a.imgsz, depth_backend=a.depth_backend,
                            grasps=a.grasps, depth=not a.no_depth, track_object=a.track_object,
                            track_class=a.track_class, grasp_source=a.grasp_source)
    src = StereoSource(jetson=a.jetson, port=a.port, matrix_port=a.matrix_port)
    src.start()
    out_dir = Path(a.log).parent if a.log else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    f = open(a.log, "w", newline="") if a.log else None
    w = csv.writer(f) if f else None
    if w:
        w.writerow(["i", "wall_s", "frame_ts", "n_det", "segment_ms", "depth_ms", "depth_inference_ms",
                    "mask_depth_ms", "grasp_ms", "total_ms", "loop_ms", "detections"])
    last_ts, i, t_start = None, 0, time.time()
    loop_ms: List[float] = []
    try:
        t_prev = time.perf_counter()
        while time.time() - t_start < a.duration and (a.max_frames <= 0 or i < a.max_frames):
            fr = src.get_latest(timeout=5.0)
            if fr.timestamp == last_ts:  # wait for a new frame from the stream
                time.sleep(0.002)
                continue
            last_ts = fr.timestamp
            out = cp.process(fr.left_bgr, fr.right_bgr, src.params)
            now = time.perf_counter()
            lm = (now - t_prev) * 1e3
            t_prev = now
            if i >= a.warmup:
                loop_ms.append(lm)
            desc = [{"label": d.label, "score": round(d.score, 3),
                     "z_mm": round(d.depth.get("depth_eroded_median_mm", float("nan")), 1),
                     "h_mm": round(d.depth.get("height_median_mm", float("nan")), 1),
                     "n_grasps": len(d.grasps)} for d in out.detections]
            if out.pose_cam is not None:
                desc.append({"pose_cam_mm": [round(float(v) * 1e3, 1) for v in out.pose_cam[:3, 3]]})
            if w:
                t = out.timings_ms
                w.writerow([i, round(time.time() - t_start, 3), fr.timestamp, len(out.detections),
                            *(round(t[k], 2) for k in ("segment", "depth", "depth_inference", "mask_depth",
                                                        "grasp", "total")), round(lm, 2), json.dumps(desc)])
            if a.save_every and i % a.save_every == 0 and out_dir:
                cv2.imwrite(str(out_dir / f"frame_{i:05d}.png"), annotate(fr.left_bgr, out))
            if i % 15 == 0:
                fps = 1000.0 / np.mean(loop_ms[-15:]) if loop_ms else float("nan")
                print(f"[{i:5d}] {fps:5.1f} FPS  seg {out.timings_ms['segment']:.1f} ms  depth "
                      f"{out.timings_ms['depth']:.1f} ms  total {out.timings_ms['total']:.1f} ms  {desc}", flush=True)
            i += 1
    finally:
        src.stop()
        cp.close()
        if f:
            f.close()
    if loop_ms:
        arr = np.asarray(loop_ms)
        print(f"loop: N={len(arr)} frames (first {a.warmup} excluded), mean {arr.mean():.1f} ms "
              f"({1000 / arr.mean():.1f} FPS), median {np.median(arr):.1f}, std {arr.std():.1f}, "
              f"min {arr.min():.1f}, max {arr.max():.1f} ms")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jetson", default="192.168.50.168")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--matrix-port", type=int, default=5001)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="yoloe-26m-seg.pt (default) | yoloe-26s-seg.pt | yoloe-26l-seg.pt | yolo26n-seg.pt")
    ap.add_argument("--classes", default=". ".join(DEFAULT_CLASSES) + ".",
                    help="YOLOE text prompts, '.'-separated (ignored by closed-set YOLO26-seg)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--depth-backend", choices=("ffs", "crestereo"), default=None)
    ap.add_argument("--no-depth", action="store_true", help="segmentation only")
    ap.add_argument("--grasps", action="store_true", help="also run the grasp source per mask")
    ap.add_argument("--track-object", default=None,
                    help="FoundationPose 6D tracking of the first detection: remote | box:LxWxH (mm) | mesh path")
    ap.add_argument("--track-class", default=None,
                    help="register the tracked mesh on detections of this class only (default: best detection)")
    ap.add_argument("--grasp-source", choices=("analytic", "graspgenx"), default="analytic",
                    help="grasp source for --grasps (default analytic: per-frame speed)")
    ap.add_argument("--duration", type=float, default=30.0, help="seconds")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5, help="frames excluded from the FPS statistics")
    ap.add_argument("--log", default=str(ROOT / "outputs" / "conveyor" / "live.csv"))
    ap.add_argument("--save-every", type=int, default=0, help="write an annotated PNG every N frames")
    return run_live(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
