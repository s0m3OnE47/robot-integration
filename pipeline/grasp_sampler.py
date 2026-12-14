#!/usr/bin/env python3
"""Analytic antipodal grasp sampling from depth + a SAM2 mask.

Contact-GraspNet cannot run on this machine (see docs/DECISIONS.md D1): its
PointNet2 ops are built for TF 2.2 / CUDA 10.1, the `cgn` env is TF 2.8 /
CUDA 11.2, `libcudart.so.11.0` is gone and the only toolkit here is CUDA 13.1,
so there is nothing to rebuild against. This module is the D1 fallback, and it
also fixes two things CGN never gave us:

* **width** - every candidate carries the object's extent along its closing
  axis, so the gripper can close on the object instead of on a fixed 4 mm
  (`autonomy.close_position_for_width`);
* **volume of candidates** - dozens are emitted per object, because pose
  feasibility is the bottleneck (8/100 reachable straight-down without
  obstacles, 4/100 with) and the filter is cheap (cuRobo 1.7-7.7 ms/pose).

What it does, per mask:

1. back-project the masked pixels with the **rectified** intrinsics;
2. for each approach direction, take a slab through the object's mid-height,
   compute the extent along a set of closing axes, and keep the axes whose two
   antipodal contacts both land on the object;
3. emit a grasp frame at the object's mid-height: +Z = approach (wrist to
   fingertips, same convention as Contact-GraspNet, see
   `grasp_select.apply_gripper_frame`), +X = closing axis;
4. score, sort, and write the same JSON shape CGN produced, plus ``widths``.

Honest limits: the mask gives the *visible* surface, so the height and the
width along a vertical axis are estimates; a concave object taken side-on is
scored as if it were convex. It is still a far better fit for this task than a
network that emits one confident pose we then throw away for being unreachable.

CLI
    python3 -m pipeline.grasp_sampler --run-dir outputs/grasp_runs/<ts> \
        --segment 1 --out grasps_analytic.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import calib as calib_mod

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HAND_EYE = Path(__file__).resolve().parent / "calib" / "hand_eye.yaml"

# Gripper limits, from pipeline/autonomy.py (measured mapping on this robot).
FINGER_MIN_GAP_M = 0.004
FINGER_MAX_GAP_M = 0.080

# Approaches are the grasp frame's +Z: from the wrist INTO the object.
# Straight down first (most reachable and the least constrained by the torso),
# then ±20 deg about body X and Y to give the feasibility filter something to
# choose from.
DEFAULT_APPROACHES: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 0.0, -1.0),
    (math.sin(math.radians(20)), 0.0, -math.cos(math.radians(20))),
    (-math.sin(math.radians(20)), 0.0, -math.cos(math.radians(20))),
    (0.0, math.sin(math.radians(20)), -math.cos(math.radians(20))),
    (0.0, -math.sin(math.radians(20)), -math.cos(math.radians(20))),
)


# Filled by sample_mask so a CLI can explain an empty result.
last_stats_holder: List[Dict[str, int]] = []


def load_T_body_cam(path: Optional[Path] = None) -> np.ndarray:
    from .obstacles import load_T_body_cam as _load

    return _load(path)


@dataclass
class SamplingConfig:
    approaches: Sequence[Tuple[float, float, float]] = DEFAULT_APPROACHES
    angles_deg: Sequence[float] = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
    slab_m: float = 0.015            # finger-closing slab half-thickness
    min_width_m: float = FINGER_MIN_GAP_M
    max_width_m: float = FINGER_MAX_GAP_M
    max_candidates: int = 60
    height_fractions: Sequence[float] = (0.25, 0.5, 0.75)
    min_points: int = 40
    min_antipodal_fraction: float = 0.10   # of the slab, on each side
    approach_tilt_penalty: float = 0.25


@dataclass
class Candidate:
    T_cam: np.ndarray                # grasp frame in the left camera
    T_base: np.ndarray               # grasp frame in openarm_body_link0
    width_m: float
    score: float
    approach: Tuple[float, float, float]
    closing_axis: Tuple[float, float, float]
    contacts_cam: Tuple[np.ndarray, np.ndarray]
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(float(self.score), 4),
            "width_m": round(float(self.width_m), 4),
            "approach": [round(float(v), 3) for v in self.approach],
            "closing_axis": [round(float(v), 3) for v in self.closing_axis],
            "contacts_cam": [np.round(c, 4).tolist() for c in self.contacts_cam],
            "xyz_base": [round(float(v), 4) for v in self.T_base[:3, 3]],
        }


# ---------------------------------------------------------------- geometry
def mask_points(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_body_cam: np.ndarray,
    *,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masked pixels -> (points in body frame, points in camera frame, pixel uv)."""
    depth = np.asarray(depth, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if m.shape != depth.shape:
        raise ValueError(f"mask {m.shape} != depth {depth.shape}")
    vs, us = np.nonzero(m)
    if stride > 1:
        vs, us = vs[::stride], us[::stride]
    z = depth[vs, us]
    ok = np.isfinite(z) & (z > 0.0)
    vs, us, z = vs[ok], us[ok], z[ok]
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    X = (us - K[0, 2]) * z / K[0, 0]
    Y = (vs - K[1, 2]) * z / K[1, 1]
    cam = np.stack([X, Y, z], 1)
    T = np.asarray(T_body_cam, dtype=np.float64).reshape(4, 4)
    body = cam @ T[:3, :3].T + T[:3, 3]
    return body, cam, np.stack([us, vs], 1)


def estimate_support_z(body: np.ndarray, *, floor_frac: float = 0.10) -> Optional[float]:
    """Lowest z-quantile of the object's own points, a crude contact plane.

    Only used to place the grasp at the object's mid-height; when it is wrong
    the grasp is a few millimetres high or low, which the antipodal check on
    the slab does not depend on.
    """
    if len(body) < 20:
        return None
    return float(np.percentile(body[:, 2], floor_frac))


def perpendicular_basis(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float64)
    a = a / np.linalg.norm(a)
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(a @ helper)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(a, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return e1, e2


def frame_from_axes(approach: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """4x4 with +Z = approach, +X = closing (orthogonalised), +Y = Z x X."""
    z = np.asarray(approach, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.asarray(closing, dtype=np.float64)
    x = x - z * float(x @ z)
    nx = np.linalg.norm(x)
    if nx < 1e-9:
        raise ValueError("closing axis is parallel to the approach")
    x = x / nx
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    return T


# ---------------------------------------------------------------- sampling
def sample_mask(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_body_cam: np.ndarray,
    *,
    cfg: Optional[SamplingConfig] = None,
    stride: int = 1,
    source: Optional[str] = None,
) -> List[Candidate]:
    """Grasp candidates for one mask from the selected source, best first.

    ``source`` (default env ``OPENARM_GRASP_SOURCE``, else ``graspgenx``):
      * ``graspgenx`` - GraspGen-X (NVlabs, CVPR 2026) on the mask's point cloud, through
        pipeline/graspgen.py; falls back to ``analytic`` (logged) if its venv is missing;
      * ``analytic``  - the antipodal sampler below (:func:`sample_mask_analytic`).
    Both return :class:`Candidate` in the same frame convention, so callers such as
    ``perceive.perception_from_run`` and ``to_cgn_json`` are unchanged.
    """
    from .graspgen import resolve_source

    src = resolve_source(source)
    if src == "graspgenx":
        try:
            return sample_mask_graspgenx(depth, mask, K, T_body_cam)
        except (FileNotFoundError, RuntimeError, EOFError, BrokenPipeError) as e:
            import sys as _sys

            print(f"[grasp_sampler] GraspGen-X unavailable ({type(e).__name__}: {e}); FALLING BACK to the "
                  "analytic sampler", file=_sys.stderr, flush=True)
            # marked on every candidate so a run record can say which source produced its grasps
            out = sample_mask_analytic(depth, mask, K, T_body_cam, cfg=cfg, stride=stride)
            for c in out:
                c.reason = f"fallback:analytic {c.reason}".strip()
            return out
    return sample_mask_analytic(depth, mask, K, T_body_cam, cfg=cfg, stride=stride)


def sample_mask_graspgenx(depth: np.ndarray, mask: np.ndarray, K: np.ndarray,
                          T_body_cam: np.ndarray, *, client: Any = None) -> List[Candidate]:
    """GraspGen-X grasps for one mask as :class:`Candidate` (TCP origin, +Z approach, +X closing)."""
    from .graspgen import graspgenx_segment

    p = graspgenx_segment(depth, mask, K, T_body_cam, client=client)
    if not p:
        return []
    T = np.asarray(T_body_cam, dtype=np.float64).reshape(4, 4)
    out: List[Candidate] = []
    for Tc, sc, w, br in zip(p["grasps"], p["scores"], p["widths"], p.get("branches", [])):
        if w is None:
            continue  # no object points in the jaw slab: the pose is off the object
        Tc = np.asarray(Tc, dtype=np.float64)
        Tb = T @ Tc
        half = 0.5 * w
        c0 = Tc[:3, 3] + Tc[:3, 0] * half
        c1 = Tc[:3, 3] - Tc[:3, 0] * half
        out.append(Candidate(T_cam=Tc, T_base=Tb, width_m=float(w),
                             score=float(sc), approach=tuple(np.round(Tb[:3, 2], 4)),
                             closing_axis=tuple(np.round(Tb[:3, 0], 4)), contacts_cam=(c0, c1),
                             reason=f"graspgenx:{br}"))
    return out


def sample_mask_analytic(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_body_cam: np.ndarray,
    *,
    cfg: Optional[SamplingConfig] = None,
    stride: int = 1,
) -> List[Candidate]:
    """Analytic antipodal candidates for one mask, best first."""
    cfg = cfg or SamplingConfig()
    body, _, _ = mask_points(depth, mask, K, T_body_cam, stride=stride)
    stats = {"points": int(len(body)), "flat": 0, "slab_empty": 0,
             "too_wide": 0, "too_narrow": 0, "one_sided": 0}
    last_stats_holder.clear()
    last_stats_holder.append(stats)
    if len(body) < cfg.min_points:
        return []
    T = np.asarray(T_body_cam, dtype=np.float64).reshape(4, 4)
    T_inv = np.linalg.inv(T)
    out: List[Candidate] = []

    for appr in cfg.approaches:
        a = np.asarray(appr, dtype=np.float64)
        a = a / np.linalg.norm(a)
        e1, e2 = perpendicular_basis(a)
        along = body @ a
        lo, hi = float(along.min()), float(along.max())
        span_along = hi - lo
        if span_along < 0.02:
            stats["flat"] += 1          # a sticker, not something to grab
            continue

        slab_half = max(cfg.slab_m, 0.12 * span_along)
        # cross-sections at several heights: the widest one is what the jaws
        # have to clear, and the middle one places the grasp
        slabs = {f: np.abs(along - (lo + float(f) * span_along)) <= slab_half
                 for f in cfg.height_fractions}
        slabs[0.0] = np.abs(along - lo) <= slab_half      # the near face
        mid_key = min(cfg.height_fractions, key=lambda f: abs(float(f) - 0.5))
        mid_slab = slabs[mid_key]
        if int(mid_slab.sum()) < max(10, cfg.min_points // 4):
            stats["slab_empty"] += 1
            continue

        # The perpendicular centre is the bbox centre of ALL the object's points,
        # not of one slab: a slice through the middle of a solid box only meets
        # its vertical faces, whose centre sits half a box toward the camera
        # (measured 45 mm on a 90 mm box). The union of the visible faces does
        # span the footprint, so its bbox centre is the cross-section centre.
        rel = body - a * along[:, None]
        p1 = rel @ e1
        p2 = rel @ e2
        c1 = 0.5 * (float(p1.min()) + float(p1.max()))
        c2 = 0.5 * (float(p2.min()) + float(p2.max()))
        origin = c1 * e1 + c2 * e2 + a * (lo + float(mid_key) * span_along)

        for ang in cfg.angles_deg:
            th = math.radians(float(ang))
            c = math.cos(th) * e1 + math.sin(th) * e2
            widths = []
            for f, slab in slabs.items():
                if int(slab.sum()) < 10:
                    continue
                u = (body[slab] - origin) @ c
                widths.append(float(np.percentile(u, 99.5) - np.percentile(u, 0.5)))
            if not widths:
                stats["slab_empty"] += 1
                continue
            width = max(widths)
            if not (cfg.min_width_m <= width <= cfg.max_width_m):
                stats["too_wide" if width > cfg.max_width_m else "too_narrow"] += 1
                continue

            u_mid = (body[mid_slab] - origin) @ c
            half = width / 2.0
            left = int((u_mid > 0.6 * half).sum())
            right = int((u_mid < -0.6 * half).sum())
            frac = min(left, right) / max(1, int(mid_slab.sum()))
            if frac < cfg.min_antipodal_fraction:
                stats["one_sided"] += 1
                continue          # one finger would close on air

            Tb = frame_from_axes(a, c)
            Tb[:3, 3] = origin
            p_lo = origin - Tb[:3, 0] * half
            p_hi = origin + Tb[:3, 0] * half

            mid_w = 0.5 * (cfg.min_width_m + cfg.max_width_m)
            span_w = 0.5 * (cfg.max_width_m - cfg.min_width_m)
            width_score = max(0.0, 1.0 - abs(width - mid_w) / span_w)
            antipodal_score = min(1.0, frac / (3.0 * cfg.min_antipodal_fraction))
            down = max(0.0, float(a @ np.array([0.0, 0.0, -1.0])))
            score = 0.45 * width_score + 0.30 * antipodal_score + 0.25 * down

            out.append(Candidate(
                T_cam=T_inv @ Tb,
                T_base=Tb,
                width_m=float(width),
                score=float(score),
                approach=tuple(float(v) for v in a),
                closing_axis=tuple(float(v) for v in Tb[:3, 0]),
                contacts_cam=(T_inv[:3, :3] @ p_lo + T_inv[:3, 3],
                              T_inv[:3, :3] @ p_hi + T_inv[:3, 3]),
            ))

    # de-duplicate: same pose within 8 mm and 15 deg is the same grasp
    kept: List[Candidate] = []
    for cand in sorted(out, key=lambda c: -c.score):
        if any(np.linalg.norm(cand.T_base[:3, 3] - o.T_base[:3, 3]) < 0.008
               and float(cand.T_base[:3, 2] @ o.T_base[:3, 2]) > 0.966
               for o in kept):
            continue
        kept.append(cand)
        if len(kept) >= cfg.max_candidates:
            break
    stats["candidates"] = len(kept)
    return kept


def estimate_width_for_pose(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_body_cam: np.ndarray,
    T_cam_grasp: np.ndarray,
    *,
    slab_m: float = 0.015,
    percentile: Tuple[float, float] = (0.5, 99.5),
) -> Optional[float]:
    """Object extent along an existing grasp's closing axis (for CGN poses).

    Contact-GraspNet's export carries no width, so a pose imported from it can
    still be given one: measure the masked points inside a slab through the
    grasp origin, perpendicular to the approach.
    """
    body, _, _ = mask_points(depth, mask, K, T_body_cam)
    if len(body) < 20:
        return None
    T = np.asarray(T_body_cam, dtype=np.float64).reshape(4, 4)
    Tg = T @ np.asarray(T_cam_grasp, dtype=np.float64).reshape(4, 4)
    a, c, o = Tg[:3, 2], Tg[:3, 0], Tg[:3, 3]
    rel = body - o
    slab = np.abs(rel @ a) <= slab_m
    if int(slab.sum()) < 10:
        return None
    u = rel[slab] @ c
    return float(np.percentile(u, percentile[1]) - np.percentile(u, percentile[0]))


# ---------------------------------------------------------------- output
def to_cgn_json(
    candidates: Sequence[Candidate],
    *,
    seg_id: str = "1",
    label: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The same shape Contact-GraspNet wrote, plus ``widths``.

    ``pipeline.autonomy.rank_candidates`` consumes this unchanged and picks up
    the width per candidate, so nothing downstream has to know the poses came
    from a different sampler.
    """
    payload = {
        "grasps": [np.round(c.T_cam, 6).tolist() for c in candidates],
        "scores": [round(float(c.score), 4) for c in candidates],
        "widths": [round(float(c.width_m), 4) for c in candidates],
        "contact_pts": [np.round(c.contacts_cam[0], 6).tolist() for c in candidates],
        "source": "analytic_antipodal",
    }
    if label:
        payload["label"] = label
    if extra:
        payload.update(extra)
    return {"segments": {str(seg_id): payload}}


# ---------------------------------------------------------------- CLI
def _load_run(run_dir: Path, hand_eye: Optional[Path]):
    depth = np.load(run_dir / "depth.npy").astype(np.float64)
    params = json.loads((run_dir / "params.json").read_text())
    K = calib_mod.get_rectified_K(params)
    T = load_T_body_cam(hand_eye, params=params)
    seg_path = run_dir / "sam2" / "segmap.npy"
    seg = np.load(seg_path) if seg_path.is_file() else None
    return depth, K, T, seg


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--segment", type=int, default=None,
                   help="segmap id to sample (default: every nonzero id)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--hand-eye", type=Path, default=None)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-candidates", type=int, default=60)
    p.add_argument("--min-width", type=float, default=FINGER_MIN_GAP_M)
    p.add_argument("--max-width", type=float, default=FINGER_MAX_GAP_M)
    p.add_argument("--seed-width", type=float, default=None,
                   help="also estimate the width of grasps.json poses in the run")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    depth, K, T, seg = _load_run(args.run_dir, args.hand_eye)
    if seg is None:
        print(f"{args.run_dir}/sam2/segmap.npy missing - nothing to sample")
        return 2
    ids = [args.segment] if args.segment is not None else [
        int(v) for v in np.unique(seg) if int(v) > 0]
    cfg = SamplingConfig(max_candidates=args.max_candidates,
                         min_width_m=args.min_width, max_width_m=args.max_width)
    merged: Dict[str, Any] = {"segments": {}}
    for sid in ids:
        m = seg == sid
        cands = sample_mask(depth, m, K, T, cfg=cfg, stride=args.stride)
        rej = last_stats_holder[0] if last_stats_holder else {}
        print(f"segment {sid}: {int(m.sum())} px -> {len(cands)} candidates "
              f"(rejected: {', '.join(f'{k}={v}' for k, v in rej.items() if v) or 'none'})")
        for c in cands[:5]:
            d = c.to_dict()
            print(f"   score {d['score']:.3f} width {d['width_m']*1000:5.1f} mm "
                  f"approach {d['approach']} xyz_base {d['xyz_base']}")
        if cands:
            merged["segments"][str(sid)] = to_cgn_json(
                cands, seg_id=str(sid))["segments"][str(sid)]

    if args.seed_width is not None:
        gp = args.run_dir / "grasps.json"
        if gp.is_file():
            g = json.loads(gp.read_text())
            segs = g.get("segments", g)
            for sid, payload in segs.items():
                widths = []
                for Tcg in payload.get("grasps") or []:
                    p = args.run_dir / "sam2" / "segmap.npy"
                    lseg = np.load(p)
                    mask = (lseg == int(sid)) if int(sid) in np.unique(lseg) else (lseg > 0)
                    widths.append(estimate_width_for_pose(
                        depth, mask, K, T, np.asarray(Tcg, dtype=np.float64)))
                payload["widths"] = widths
            merged["from_cgn"] = segs
            print(f"widths estimated for grasps.json ({sum(1 for s in segs.values() for w in s.get('widths', []) if w)})")

    out = args.out or (args.run_dir / "grasps_analytic.json")
    out.write_text(json.dumps(merged, indent=2))
    print(f"wrote {out}")
    return 0 if merged["segments"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
