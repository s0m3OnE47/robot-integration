"""On-demand grasp orchestration for robot intelligence."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

from . import calib as calib_mod
from .export_cgn import export_scene_npy, refine_grasps_on_mask, run_contact_graspnet
from .save_stage_outputs import save_crestereo, save_grounding_dino, save_sam2
import time

from .segment import make_segmenter, resolve_seg_backend
from .stereo_depth import make_depth_model, resolve_backend
from .stereo_source import DEFAULT_JETSON_IP, StereoFrame, StereoSource
from .viz_grasps import save_grasp_maps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "grasp_runs"


@dataclass
class GraspResult:
    run_dir: Path
    prompt: str
    labels: List[str]
    scene_npy: Path
    grasps: Dict[str, Any]
    depth_path: Path
    segmap_path: Path
    left_path: Path
    meta: Dict[str, Any] = field(default_factory=dict)


class GraspPipeline:
    """Load models once; call compute_grasp(prompt) when robot intelligence decides."""

    def __init__(
        self,
        *,
        jetson: str = DEFAULT_JETSON_IP,
        port: int = 5000,
        matrix_port: int = 5001,
        cgn_python: Optional[Union[str, Path]] = None,
        cgn_ckpt: Optional[Union[str, Path]] = None,
        ssh_calib: bool = False,
        calib_yaml: Optional[str] = None,
        skip_tcp_matrices: bool = False,
        device: Optional[str] = None,
        start_stream: bool = True,
        out_root: Optional[Union[str, Path]] = None,
        depth_backend: Optional[str] = None,
        seg_backend: Optional[str] = None,
        grasp_source: Optional[str] = None,
    ):
        self.cgn_python = Path(cgn_python) if cgn_python else None
        self.cgn_ckpt = cgn_ckpt
        self.out_root = Path(out_root or DEFAULT_OUT)
        self.device = device
        # "ffs" (default on this branch) or "crestereo"; env OPENARM_DEPTH_BACKEND
        self.depth_backend = resolve_backend(depth_backend)
        # "sam3.1" (default on this branch) or "gdino-sam2"; env OPENARM_SEG_BACKEND
        self.seg_backend = resolve_seg_backend(seg_backend)
        self._det_stage = "sam31" if self.seg_backend == "sam3.1" else "grounding_dino"
        # grasps written by compute_grasp when Contact-GraspNet is not run:
        # "graspgenx" (default), "analytic", or "none"; env OPENARM_GRASP_SOURCE
        self.grasp_source = (grasp_source or os.environ.get("OPENARM_GRASP_SOURCE") or "graspgenx").lower()

        self.source = StereoSource(
            jetson=jetson,
            port=port,
            matrix_port=matrix_port,
            skip_tcp_matrices=skip_tcp_matrices,
            ssh_calib=ssh_calib,
            calib_yaml=calib_yaml,
        )
        self.segmenter = None  # Sam31Segmenter | Segmenter
        self.depth_model = None  # FFSDepth | CREStereoDepth
        self._started = False
        if start_stream:
            self.start()

    def start(self) -> None:
        if self._started:
            return
        self.source.start()
        # Warm a frame so params match eye size when loaded from YAML.
        try:
            self.source.get_latest(timeout=10.0)
        except TimeoutError:
            pass
        self.segmenter = make_segmenter(self.seg_backend, device=self.device)
        self.depth_model = make_depth_model(self.depth_backend, device=self.device)
        self._started = True

    def stop(self) -> None:
        self.source.stop()
        for m in (self.depth_model, self.segmenter):
            close = getattr(m, "close", None)
            if close is not None:
                close()
        self._started = False

    def __enter__(self) -> "GraspPipeline":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def compute_grasp(
        self,
        prompt: str,
        *,
        frame: Optional[StereoFrame] = None,
        run_cgn: bool = True,
        visualize_cgn: bool = False,
        z_range: Optional[List[float]] = None,
        forward_passes: int = 1,
        local_regions: bool = True,
        filter_grasps: bool = True,
    ) -> GraspResult:
        if not self._started:
            self.start()
        assert self.segmenter is not None and self.depth_model is not None

        stereo = frame or self.source.get_latest(timeout=10.0)
        params = self.source.params
        if not params or not any(k in params for k in ("P1", "Q", "K1")):
            raise RuntimeError(
                "Camera matrices unavailable. Start Jetson stream (TCP :5001) "
                "or pass --ssh-calib / --calib-yaml."
            )

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.out_root / stamp
        run_dir.mkdir(parents=True, exist_ok=True)

        left, right = stereo.left_bgr, stereo.right_bgr
        t_seg = time.perf_counter()
        segmap, labels, boxes, masks, confidences = self.segmenter.run(left, prompt)
        t_seg = (time.perf_counter() - t_seg) * 1e3
        if len(labels) == 0:
            raise RuntimeError(f"No detections for prompt {prompt!r}")

        t_depth = time.perf_counter()
        depth, disp = self.depth_model.depth(left, right, params)
        t_depth = (time.perf_counter() - t_depth) * 1e3
        # Rectified intrinsics: the stream is already rectified and the depth
        # came from Q, so CGN and every back-projection must use P1, not K1.
        K_rect = calib_mod.get_rectified_K(params)

        # Stage outputs (GroundingDINO / SAM2 / depth backend)
        save_grounding_dino(
            run_dir,
            image_bgr=left,
            prompt=prompt,
            boxes_xyxy=boxes,
            labels=labels,
            confidences=confidences,
            stage=self._det_stage,
        )
        save_sam2(
            run_dir,
            image_bgr=left,
            masks=masks,
            segmap=segmap,
            boxes_xyxy=boxes,
            labels=labels,
            confidences=confidences,
            annotate_fn=self.segmenter.annotate,
        )
        save_crestereo(
            run_dir,
            left_bgr=left,
            right_bgr=right,
            disp=disp,
            depth=depth,
            stage=self.depth_backend,
        )

        # Root-level convenience copies (backward compatible)
        left_path = run_dir / "left.png"
        right_path = run_dir / "right.png"
        depth_path = run_dir / "depth.npy"
        disp_path = run_dir / "disp.npy"
        segmap_path = run_dir / "sam2" / "segmap.png"
        overlay_path = run_dir / "sam2" / "overlay.png"
        params_path = run_dir / "params.json"
        scene_npy = run_dir / "scene.npz"

        cv2.imwrite(str(left_path), left)
        cv2.imwrite(str(right_path), right)
        np.save(str(depth_path), depth)
        np.save(str(disp_path), disp)
        with params_path.open("w", encoding="utf-8") as f:
            json.dump(params, f, indent=2, default=lambda x: np.asarray(x).tolist())

        export_scene_npy(scene_npy, depth=depth, K=K_rect, segmap=segmap, rgb_bgr=left)

        grasps: Dict[str, Any] = {}
        if run_cgn:
            if self.cgn_python is None:
                raise ValueError("cgn_python is required when run_cgn=True")
            grasps = run_contact_graspnet(
                scene_npy,
                cgn_python=self.cgn_python,
                ckpt_dir=self.cgn_ckpt,
                out_dir=run_dir,
                visualize=visualize_cgn,
                z_range=z_range,
                forward_passes=forward_passes,
                local_regions=local_regions,
                filter_grasps=filter_grasps,
            )
            grasps = refine_grasps_on_mask(
                grasps, K=K_rect, masks=masks, segmap=segmap, erode_px=2
            )
            with (run_dir / "grasps.json").open("w", encoding="utf-8") as f:
                json.dump(grasps, f, indent=2)
            maps = save_grasp_maps(
                run_dir,
                rgb_bgr=left,
                K=K_rect,
                grasps=grasps,
                depth=depth,
                top_k=40,
            )
            print(f"Grasp map: {maps['grasp_map']}")
        elif self.grasp_source != "none":
            from .grasp_sampler import load_T_body_cam, sample_mask, to_cgn_json

            T_body_cam = load_T_body_cam()
            t_g = time.perf_counter()
            grasps = {"segments": {}}
            n_fallback = 0
            for sid in [int(v) for v in np.unique(segmap) if int(v) > 0]:
                lab = labels[sid - 1] if sid - 1 < len(labels) else ""
                cands = sample_mask(depth, segmap == sid, K_rect, T_body_cam, source=self.grasp_source)
                n_fallback += int(any(c.reason.startswith("fallback:") for c in cands))
                if cands:
                    grasps["segments"][str(sid)] = to_cgn_json(cands, seg_id=str(sid), label=lab)["segments"][str(sid)]
            self._grasp_ms = (time.perf_counter() - t_g) * 1e3
            # record what actually produced the grasps, not only what was asked for
            self._grasp_source_used = self.grasp_source if not n_fallback else f"{self.grasp_source}->analytic fallback ({n_fallback} segments)"
            with (run_dir / "grasps.json").open("w", encoding="utf-8") as f:
                json.dump(grasps, f, indent=2)
            n = sum(len(v["grasps"]) for v in grasps["segments"].values())
            print(f"grasps: {n} from {self.grasp_source} in {self._grasp_ms:.0f} ms")

        meta = {
            "prompt": prompt,
            "labels": labels,
            "confidences": np.asarray(confidences).tolist(),
            "boxes_xyxy": np.asarray(boxes).tolist(),
            "eye_size": [int(left.shape[1]), int(left.shape[0])],
            "baseline_m": calib_mod.get_baseline_m(params),
            "timestamp": stereo.timestamp,
            "depth_backend": self.depth_backend,
            "seg_backend": self.seg_backend,
            "seg_runtime": getattr(self.segmenter, "runtime", "pytorch"),
            "depth_runtime": getattr(self.depth_model, "runtime", "pytorch"),
            "seg_model": getattr(self.segmenter, "model", "GroundingDINO tiny + SAM 2.1 hiera tiny"),
            "grasp_source": "cgn" if run_cgn else getattr(self, "_grasp_source_used", self.grasp_source),
            "timing_ms": {"segment": t_seg, "depth": t_depth, "grasps": getattr(self, "_grasp_ms", None),
                          "segment_detail": getattr(self.segmenter, "last_ms", {}),
                          "depth_inference": getattr(self.depth_model, "last_ms", None)},
            "stages": {
                self._det_stage: f"{self._det_stage}/",
                "sam2": "sam2/",  # segmentation stage; folder name kept for downstream readers
                self.depth_backend: f"{self.depth_backend}/",
                "grasp_map": "grasp_map.png",
            },
        }
        with (run_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return GraspResult(
            run_dir=run_dir,
            prompt=prompt,
            labels=labels,
            scene_npy=scene_npy,
            grasps=grasps,
            depth_path=depth_path,
            segmap_path=segmap_path,
            left_path=left_path,
            meta=meta,
        )
