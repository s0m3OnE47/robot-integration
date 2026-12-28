#!/usr/bin/env python3
"""The real Perceiver: stereo capture -> masks -> grasp candidates -> Perception.

``pipeline.autonomy`` and ``pipeline.skills.RealBackend`` take a ``perceive``
callable but nothing implemented it for hardware. This does, in two halves so
the expensive half stays in the environment that has the models:

* :func:`capture` runs ``pipeline.compute_grasp --no-cgn`` in the
  Grounded-SAM-2 venv (GroundingDINO -> SAM2 -> CREStereo on the RTX 3080) and
  returns the run directory. Same contract ``scripts/transfer_pipeline.py``
  already uses.
* :func:`perception_from_run` is numpy-only: rectified back-projection,
  analytic antipodal sampling per mask (``grasp_sampler``), ranking with the
  workspace box (``autonomy.rank_candidates``) and the mask centroid. It runs in
  the ROS interpreter and in the tests, on recorded runs.

Prompts: the planner names objects ``<label>_<seg>`` (e.g. ``package_1``); the
detector wants ``"package."``. :func:`detector_prompt` converts.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from . import calib as calib_mod
from .autonomy import (DEFAULT_WORKSPACE, Perception, WorkspaceBox, mask_centroid_base, rank_candidates,
                       top_down_same_closing)
from .grasp_sampler import SamplingConfig, sample_mask, to_cgn_json

ROOT = Path(__file__).resolve().parents[1]
GSM_PY = ROOT / "Grounded-SAM-2" / ".venv" / "bin" / "python"
DEFAULT_SCAN_PROMPT = "package. box. parcel. shipping label."
LABEL_WORDS = ("label", "sticker")
TABLE_SIGMA_M = 0.00145  # FFS table-plane fit rms (report §12.3): noise floor of the height rule


def detector_prompt(name: str, default: str = DEFAULT_SCAN_PROMPT) -> str:
    """``package_1`` -> ``package.``; ``"red box"`` -> ``red box.``; '' -> default."""
    name = (name or "").strip()
    if not name:
        return default
    if name.endswith("."):
        return name
    name = re.sub(r"_\d+$", "", name).replace("_", " ").strip()
    return f"{name}."


def capture(prompt: str, *, jetson: str = "192.168.50.168", python: Path = GSM_PY,
            timeout_s: float = 600.0) -> Path:
    """Fresh stereo capture + detection + segmentation + depth. Returns run_dir."""
    out = subprocess.run([str(python), "-m", "pipeline.compute_grasp", "--prompt", prompt,
                          "--jetson", jetson, "--no-cgn"],
                         cwd=str(ROOT), capture_output=True, text=True, timeout=timeout_s)
    line = next((ln for ln in out.stdout.splitlines() if "Grasp run:" in ln), None)
    if line is None:
        tail = (out.stdout[-600:] + "\n" + out.stderr[-600:]).strip()
        if "No detections" in tail:
            raise LookupError(f"no detections for {prompt!r}")
        raise RuntimeError(f"capture failed for {prompt!r}:\n{tail}")
    return Path(line.split("Grasp run:", 1)[1].strip())


def segment_labels(run_dir: Path) -> Dict[str, str]:
    """seg id (str) -> detector label, from meta.json (seg ids are 1-based, label order)."""
    meta = Path(run_dir) / "meta.json"
    if not meta.is_file():
        return {}
    labels = json.loads(meta.read_text()).get("labels") or []
    return {str(i + 1): str(lb) for i, lb in enumerate(labels)}


def perception_from_run(
    run_dir: Path,
    T_base_cam: np.ndarray,
    *,
    box: WorkspaceBox = DEFAULT_WORKSPACE,
    cfg: Optional[SamplingConfig] = None,
    stride: int = 1,
    only_label: Optional[str] = None,
    table_top_z: Optional[float] = None,
    min_object_height_m: float = 0.008,
    scene: Any = None,
    height_rule: Optional[str] = None,
    skip_grasp_labels: Sequence[str] = (),
    grasp_source: Optional[str] = None,
) -> Perception:
    """Recorded/just-captured run directory -> :class:`autonomy.Perception`.

    ``skip_grasp_labels``: label words (e.g. ``("box",)``) whose segments keep their geometry in
    ``segments`` but get no grasp candidates: a container is a place target, and sampling the 23k-pixel box
    mask costs about 220 ms of a 450 ms call (GraspGen-X worker, warm)."""
    run_dir = Path(run_dir)
    # "table" (default): object_height above the measured table; "median": segment_geometry's median
    height_rule = (height_rule or os.environ.get("OPENARM_HEIGHT_RULE") or "table").lower()
    depth, params = calib_mod.load_capture_depth(run_dir)
    K = calib_mod.get_rectified_K(params)
    seg = np.load(run_dir / "sam2" / "segmap.npy")
    labels = segment_labels(run_dir)
    grasps: Dict[str, Any] = {"segments": {}}
    notes: List[str] = []
    sizes: Dict[str, int] = {}
    seg_info = segment_geometry(depth, seg, K, T_base_cam, labels)
    if table_top_z is not None and height_rule == "table":
        # thin-object rule input: height above the measured table from the eroded mask core, with
        # measured-object floors (object_height.KNOWN_OBJECT_HEIGHTS_M, e.g. the calipered remote);
        # segment_geometry's median reads thin objects 1-2 mm tall (report §12.3)
        from .object_height import seg_info_heights

        seg_info = seg_info_heights(seg_info, depth, seg, K, T_base_cam, table_top_z, table_sigma_m=TABLE_SIGMA_M)
    for sid in [int(v) for v in np.unique(seg) if int(v) > 0]:
        lab = labels.get(str(sid), "")
        if any(w in lab.lower() for w in LABEL_WORDS):
            continue   # a label is a feature of a package, not something to grasp
        if only_label and only_label.rstrip(".").lower() not in lab.lower():
            continue
        if any(w and w.lower() in lab.lower() for w in skip_grasp_labels):
            notes.append(f"seg {sid} ({lab}): no grasp sampling (skip_grasp_labels)")
            continue
        m = seg == sid
        sizes[str(sid)] = int(m.sum())
        cands = sample_mask(depth, m, K, T_base_cam, cfg=cfg, stride=stride,
                            **({"source": grasp_source} if grasp_source else {}))
        notes.append(f"seg {sid} ({lab or '?'}): {int(m.sum())} px -> {len(cands)} candidates")
        if cands:
            grasps["segments"][str(sid)] = to_cgn_json(cands, seg_id=str(sid), label=lab)["segments"][str(sid)]
    if table_top_z is None:
        kept, rejected = rank_candidates(grasps, T_base_cam, box=box)
    else:
        kept, rejected = raise_thin_grasps(grasps, T_base_cam, box, seg_info, table_top_z,
                                           min_object_height_m=min_object_height_m, scene=scene)
    # the jaws open 84 mm: refuse a grasp that needs more (or whose opening is unknown) (report §12.11)
    from .grasp_guards import jaw_width_guard

    kept, jaw_rej = jaw_width_guard(kept, depth=depth, K=K, T_body_cam=T_base_cam,
                                    masks={str(int(v)): seg == int(v) for v in np.unique(seg) if int(v) > 0})
    rejected = list(rejected) + jaw_rej
    centroid = None
    target_seg = kept[0].seg_id if kept else (max(sizes, key=sizes.get) if sizes else None)
    if target_seg is not None:
        centroid = mask_centroid_base(depth, seg == int(target_seg), K, T_base_cam)
    return Perception(candidates=kept, object_centroid_base=centroid, run_dir=run_dir,
                      rejections=rejected, notes=notes, segments=seg_info)


# The floor is exactly the pad clearance; the droop fixed point settles within a
# fraction of a millimetre of its target, so a grasp on the floor lands either side.
GRASP_ABOVE_FLOOR_M = 0.0005


MIN_OVERLAP_M = 0.003       # less finger than this on the object and it slips out


def finger_overlap_m(T: np.ndarray, object_top_z: float) -> float:
    """How far the fingers reach below the top of the object in grasp ``T``."""
    pad_bottom = float(T[2, 3]) - 0.0085 * (-float(T[2, 2]))   # (FINGERTIP_Z + TIP_RADIUS) along the tool
    return object_top_z - pad_bottom


def raise_thin_grasps(grasps: Dict[str, Any], T_base_cam: np.ndarray, box: WorkspaceBox,
                      seg_info: Dict[str, Dict[str, Any]], table_top_z: float, *,
                      min_object_height_m: float = 0.008, max_tilt_cos: float = 0.90,
                      scene: Any = None, min_overlap_m: float = MIN_OVERLAP_M,
                      thin_object_m: float = 0.030, max_jaw_pitch_deg: float = 0.0) -> tuple:
    """Rank grasps, lifting too-low straight-down grasps on thin objects to ``box.zmin``.

    The sampler puts the TCP at the object's mid-height. For an 11 mm remote
    that would drive the fingertip pads into the table. ``box.zmin`` is the
    lowest TCP height at which the pads keep the table clearance
    (``table_guard.workspace_zmin``). A near-vertical candidate below it is
    raised to it when the object stands at least ``min_object_height_m`` above
    the table (measured top, 80th percentile of its mask points), so the pads
    still overlap it; otherwise it is rejected as too thin. Tilted candidates
    below the floor are rejected (raising them would change the contact).

    Objects lower than ``thin_object_m`` are always grasped AT the floor (also
    lowered to it from a higher mid-height guess): stereo depth over-reads thin
    objects, and the lowest table-safe height maximises finger overlap.

    ``max_jaw_pitch_deg`` (default 0: off, every thin grasp is straightened): a thin-object grasp tilted
    only about its jaw axis (the closing line stays horizontal, so both jaws stay level) and by at most
    this much keeps its tilt. Such a tilt reaches further from the robot. Its TCP is set at the lowest
    height where every pad sample, pad ends included (``table_guard.PAD_HALF_X``), keeps the table
    clearance, and the finger overlap is measured at the pad centre, as for a straight grasp.
    """
    from dataclasses import replace as dc_replace

    floor = float(box.zmin)
    relaxed = WorkspaceBox(xmin=box.xmin, xmax=box.xmax, ymin=box.ymin, ymax=box.ymax,
                           zmin=table_top_z + 0.002, zmax=box.zmax, frame=box.frame)
    cands, rejected = rank_candidates(grasps, T_base_cam, box=relaxed)
    kept = []
    for c in cands:
        z = float(c.T_base[2, 3])
        approach = c.T_base[:3, 2]
        height = float((seg_info.get(str(c.seg_id)) or {}).get("top_z", table_top_z)) - table_top_z
        entry = {"seg_id": c.seg_id, "index": c.index, "score": c.score}
        thin = height < thin_object_m and -float(approach[2]) >= max_tilt_cos
        jaw = c.T_base[:3, 1]
        tilt_deg = math.degrees(math.acos(min(1.0, max(-1.0, -float(approach[2])))))
        keep_pitch = (thin and scene is not None and max_jaw_pitch_deg > 0
                      and abs(float(jaw[2])) < math.sin(math.radians(3.0))
                      and tilt_deg <= max_jaw_pitch_deg)
        if z >= floor and not thin:
            kept.append(c)
            continue
        if -float(approach[2]) < max_tilt_cos:
            rejected.append({**entry, "reason": f"tilted grasp at z={z:.4f} below the floor {floor:.4f}"})
            continue
        if height < min_object_height_m:
            rejected.append({**entry, "reason": f"object only {height * 1000:.0f} mm above the table: too thin "
                                                f"to grasp without the fingertips touching the table"})
            continue
        # Pads on a thin object: a tilted tool puts one jaw lower and loses overlap.
        # Same closing line, straight down; reachable_candidate picks the wrist.
        T = top_down_same_closing(c.T_base) if (thin and not keep_pitch) else c.T_base.copy()
        T[2, 3] = floor + GRASP_ABOVE_FLOOR_M
        if scene is not None:
            # tilted grasps dip one fingertip lower: raise until the table guard
            # (the same check the executor applies) is satisfied
            from .table_guard import check_target

            for _ in range(40):
                rep = check_target(scene, T)
                if rep.ok:
                    break
                T[2, 3] += (rep.required_m - rep.min_clearance_m) + 0.0005
        overlap = finger_overlap_m(T, table_top_z + height)
        if overlap < min_overlap_m:
            rejected.append({**entry, "reason": f"raised grasp leaves only {overlap * 1000:.0f} mm "
                                                f"of finger overlap on the object"})
            continue
        kept.append(dc_replace(c, T_base=T))
    return kept, rejected


def segment_geometry(depth: np.ndarray, seg: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray,
                     labels: Dict[str, str], *, min_points: int = 30) -> Dict[str, Dict[str, Any]]:
    """Per segment: body-frame centroid, in-plane yaw (PCA), extent; label direction.

    ``yaw_rad`` is the direction of the segment's longest horizontal axis, in
    (-pi/2, pi/2]. ``label_yaw_rad`` (packages only) is the direction from the
    package centroid to the centroid of a label segment that lies inside it --
    i.e. which side of the top face the label sits on. ``orient`` rotates the
    held package about the tool axis until that direction matches the goal.
    """
    from .grasp_sampler import mask_points

    out: Dict[str, Dict[str, Any]] = {}
    for sid in [int(v) for v in np.unique(seg) if int(v) > 0]:
        body, _cam, _uv = mask_points(depth, seg == sid, K, T_base_cam, stride=2)
        if len(body) < min_points:
            continue
        c = np.median(body, axis=0)
        xy = body[:, :2] - c[:2]
        w, v = np.linalg.eigh(np.cov(xy.T))
        major = v[:, int(np.argmax(w))]
        yaw = float(np.arctan2(major[1], major[0]))
        if yaw <= -np.pi / 2:
            yaw += np.pi
        elif yaw > np.pi / 2:
            yaw -= np.pi
        proj = xy @ np.stack([major, [-major[1], major[0]]], 1)
        ext = np.percentile(proj, 95, axis=0) - np.percentile(proj, 5, axis=0)
        out[str(sid)] = {"label": labels.get(str(sid), ""), "xyz": [float(x) for x in c],
                         # seen from above, most mask points ARE the top surface; the
                         # median is the robust estimate. (80th percentile was tried
                         # first: with ~14 mm stereo noise it read the 11 mm remote as
                         # 21 mm tall and a flat tape roll as 50 mm, field run 20261105_012004.)
                         "top_z": round(float(np.median(body[:, 2])), 4),
                         "yaw_rad": round(yaw, 4),
                         "extent_m": [round(float(e), 4) for e in ext],
                         "pixels": int((seg == sid).sum())}
    label_ids = [k for k, v in out.items() if any(w in v["label"].lower() for w in LABEL_WORDS)]
    for k, v in out.items():
        if k in label_ids:
            continue
        m = seg == int(k)
        best, best_overlap = None, 0.0
        for lk in label_ids:
            lm = seg == int(lk)
            # SAM2 segmaps are exclusive, so test containment by the dilated package mask
            ys, xs = np.nonzero(lm)
            if len(ys) == 0:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            pys, pxs = np.nonzero(m)
            if len(pys) == 0:
                continue
            inside = (pys.min() - 3 <= y0) and (y1 <= pys.max() + 3) and (pxs.min() - 3 <= x0) and (x1 <= pxs.max() + 3)
            overlap = 1.0 if inside else 0.0
            if overlap > best_overlap:
                best, best_overlap = lk, overlap
        if best is not None:
            d = np.asarray(out[best]["xyz"][:2]) - np.asarray(v["xyz"][:2])
            if np.linalg.norm(d) > 0.005:
                v["label_yaw_rad"] = round(float(np.arctan2(d[1], d[0])), 4)
                v["label_segment"] = best
    return out


class StereoPerceiver:
    """``perceive(prompt, attempt=, purpose=)`` for the autonomy loop and the skills."""

    def __init__(
        self,
        T_base_cam: np.ndarray,
        *,
        box: WorkspaceBox = DEFAULT_WORKSPACE,
        jetson: str = "192.168.50.168",
        scan_prompt: str = DEFAULT_SCAN_PROMPT,
        capture_fn: Optional[Callable[[str], Path]] = None,
        log: Callable[[str], None] = print,
        scene: Any = None,
    ) -> None:
        # StaticScene or LiveScene: enables raising thin-object grasps to the
        # lowest table-safe height instead of rejecting them
        self.scene = scene
        self.T_base_cam = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)
        self.box = box
        self.jetson = jetson
        self.scan_prompt = scan_prompt or DEFAULT_SCAN_PROMPT
        self.capture_fn = capture_fn or (lambda p: capture(p, jetson=self.jetson))
        self.log = log
        self.last_run: Optional[Path] = None
        self.last_labels: Dict[str, str] = {}
        # label words whose segments get no grasp candidates (containers: a place target, never grasped)
        self.skip_grasp_labels: tuple = ()

    def __call__(self, prompt: str, *, attempt: int, purpose: str) -> Perception:
        dp = detector_prompt(prompt, self.scan_prompt)
        self.log(f"  perceive[{purpose} #{attempt}]: {dp!r}")
        try:
            run_dir = self.capture_fn(dp)
        except LookupError:
            return Perception(candidates=[], notes=[f"no detections for {dp!r}"])
        self.last_run = run_dir
        self.last_labels = segment_labels(run_dir)
        sc = None if self.scene is None else (self.scene.get() if hasattr(self.scene, "get") else self.scene)
        # one named object (e.g. "brush."): keep only its segments, so a capture that also shows
        # other objects (or a recorded one, whatever the prompt) yields candidates for this object only
        only = dp.rstrip(".").strip() if prompt and dp.count(".") == 1 else None
        p = perception_from_run(run_dir, self.T_base_cam, box=self.box, only_label=only,
                                table_top_z=None if sc is None else sc.table_top_z, scene=sc,
                                skip_grasp_labels=self.skip_grasp_labels)
        for n in p.notes:
            self.log(f"    {n}")
        self.log(f"    {len(p.candidates)} candidate(s) kept, {len(p.rejections)} rejected -> {run_dir}")
        return p

    def labeller(self, seg_id: str, _cands: Any) -> str:
        """Object id for the world state: ``<label>_<seg>`` (``package_1``)."""
        lab = self.last_labels.get(str(seg_id), "obj")
        return f"{re.sub(r'[^a-z0-9]+', '_', lab.lower()).strip('_') or 'obj'}_{seg_id}"


__all__ = ["GSM_PY", "DEFAULT_SCAN_PROMPT", "detector_prompt", "capture", "segment_labels",
           "perception_from_run", "StereoPerceiver"]
