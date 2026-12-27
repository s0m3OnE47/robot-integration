#!/usr/bin/env python3
"""Pick-and-place trial harness: "pick up the remote and put it in the box", N trials, logged.

DRY RUN ONLY (this version refuses ``--live``): every stage runs except motion. Each trial:

    1. table init      per-run table top from the capture (perception API, else the local fit), and a
                       check: spread <= 3 mm, |top - config| <= 15 mm. The trial's scene uses that top.
    2. the instruction through the real planner + backend (``run_instruction.build_dry_backend``,
       ``planner.TemplateProposer``): scan -> grasp (cuRobo select + plan + guards) -> verify_hold
       -> place_in (cuRobo place plan + guards) -> verify_placed -> home. Nothing is sent: the
       executor records every leg it would run.
    3. table watch     before each descent (grasp, place): re-measured; must agree with the init.

Simulated in a dry run, and labelled so in the log: ``verify_hold`` (the encoder/torque verdict on the
predicted finger stop at the object's width) and ``verify_placed`` (the remote's footprint at the
predicted *settled* release pose against the box opening).

Logged per trial (``<out>/<trial>/trial.json``, plus ``<out>/summary.json`` and ``summary.csv``):
success or the failing stage + reason, plan time per phase, guard clearances, table top at init and
at each descent, place clearance to the inner walls, predicted execution time per phase at the speed
scale, grasp error (settled TCP vs target), and the place error (settled release vs box centre).

    # recorded captures (a synthetic box, since no capture has one yet)
    python3 scripts/pick_place_trials.py --captures 20261112_130235,20261112_130259 \\
        --box-spec 0.24,0.27,0,0.18,0.12,0.06,0.005
    # fresh passive captures, one per trial (camera only, no motion)
    python3 scripts/pick_place_trials.py --fresh 10 --perception-api pipeline.tara_api
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import statistics
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DEFAULT_INSTRUCTION = "pick up the remote and put it in the box"
DEFAULT_PROMPT = "remote control. box."
CONFIG_TOP_Z = 0.2385
TABLE_SPREAD_MAX_MM = 3.0
TABLE_DELTA_MAX_MM = 15.0
WATCH_DELTA_MAX_MM = 3.0
PLACE_MARGIN_MIN_MM = 10.0
OUT_ROOT = ROOT / "docs" / "pick_place_trials"


# --------------------------------------------------------------------------- perception API
class LocalPerception:
    """Stand-in for the perception API until it lands: table from the capture, box from a spec.

    Labelled ``source: local`` / ``synthetic`` in every log line it produces."""

    name = "local"

    def __init__(self, box_spec: Optional[str]) -> None:
        self.box_spec = box_spec

    def table_init(self, run_dir: Path) -> Dict[str, Any]:
        from pipeline import obstacles as ob
        from pipeline.table_guard import fit_table

        run = ob.load_run(Path(run_dir))
        pts = ob.backproject_body(run.depth, run.K, run.T_body_cam)
        pts = pts[ob.workspace_mask(pts, ob.WORKSPACE)]
        centres, _ = ob.voxel_downsample(pts, ob.VOXEL_M)
        fit = fit_table(centres, CONFIG_TOP_Z, source=str(run_dir))
        if fit is None:
            return {"ok": False, "top_z": None, "reason": "no table plane within 30 mm of the config", "source": "local"}
        # table points only: every segmented object (dilated 7 px) is cut out first
        seg_p = Path(run_dir) / "sam2" / "segmap.npy"
        tbl = pts
        if seg_p.exists():
            import cv2

            seg = np.load(seg_p)
            objm = cv2.dilate((seg > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            d = run.depth.astype(np.float64).copy()
            d[objm] = 0.0                       # backproject_body drops depth <= 0
            tbl = ob.backproject_body(d, run.K, run.T_body_cam)
            tbl = tbl[ob.workspace_mask(tbl, ob.WORKSPACE)]
        inl = tbl[np.abs(tbl[:, 2] - fit.top_z) < 0.008]
        # spread (single frame, so not frame-to-frame repeatability): the plane's local height over the
        # left arm's work area, 3x3 patches of 30 mm radius. A tilt or warp the flat guard table would
        # miss shows here. Patches covered by objects have too few table points and are skipped.
        patches = {}
        for x in (0.22, 0.28, 0.34):
            for y in (0.0, 0.15, 0.30):
                m = np.hypot(inl[:, 0] - x, inl[:, 1] - y) < 0.03
                if int(m.sum()) >= 200:
                    patches[f"{x:.2f},{y:.2f}"] = float(np.median(inl[m, 2]))
        if len(patches) < 4:
            return {"ok": False, "top_z": round(float(fit.top_z), 4), "source": "local",
                    "reason": f"only {len(patches)} work-area patches see the table"}
        spread = (max(patches.values()) - min(patches.values())) * 1e3
        delta = (fit.top_z - CONFIG_TOP_Z) * 1e3
        ok = spread <= TABLE_SPREAD_MAX_MM and abs(delta) <= TABLE_DELTA_MAX_MM
        return {"ok": bool(ok), "top_z": round(float(fit.top_z), 4), "spread_mm": round(float(spread), 2),
                "spread_kind": "work-area patches, single frame",
                "patch_dz_mm": {k: round((v - fit.top_z) * 1e3, 2) for k, v in patches.items()},
                "delta_vs_config_mm": round(float(delta), 1), "n_points": int(fit.n_points),
                "rms_mm": round(float(fit.rms_mm), 2), "tilt_deg": round(float(fit.tilt_deg), 2), "source": "local",
                "reason": "" if ok else f"spread {spread:.1f} mm (max {TABLE_SPREAD_MAX_MM}) / delta {delta:.1f} mm "
                                        f"(max {TABLE_DELTA_MAX_MM})"}

    def table_watch(self, run_dir: Path, phase: str) -> Dict[str, Any]:
        r = self.table_init(run_dir)
        r["note"] = "dry run: re-measured on the same capture (no new frame without motion)"
        return r

    def box_geometry(self, run_dir: Path, container_id: str, table_top_z: float) -> Optional[Dict[str, Any]]:
        if not self.box_spec:
            return None
        from pipeline.place_box import BoxGeometry

        b = BoxGeometry.from_spec(self.box_spec, table_top_z=table_top_z, box_id=container_id).to_dict()
        b["source"] = "synthetic (--box-spec), not perceived"
        return b


class TaraPerception:
    """``pipeline.pickplace_perception`` (Tara, §13): per-run table from >= 3 captures, watch, box geometry.

    With ``--box-spec`` the box is the synthetic one (recorded captures that have no box); the table is
    still Tara's init on the captures."""

    name = "tara"
    min_captures = 3

    def __init__(self, box_spec: Optional[str]) -> None:
        from pipeline import pickplace_perception as PP

        self.PP = PP
        self.box_spec = box_spec
        self.rt: Optional[Dict[str, Any]] = None

    def table_init(self, run_dirs: Any) -> Dict[str, Any]:
        dirs = [run_dirs] if isinstance(run_dirs, (str, Path)) else list(run_dirs)
        rt = self.PP.table_init([str(d) for d in dirs], log=lambda *_a: None)
        self.rt = rt
        rt = dict(rt)
        rt.pop("fits", None)
        rt["captures"] = [Path(d).name for d in dirs]
        rt["source"] = "pickplace_perception.table_init"
        return rt

    def table_watch(self, run_dir: Path, phase: str) -> Dict[str, Any]:
        w = self.PP.table_watch(str(run_dir), phase, self.rt)
        w["note"] = "dry run: re-measured on the trial's capture (no new frame without motion)"
        return w

    def height_at(self, x: float, y: float) -> float:
        return float(self.PP.table_height_at(self.rt, x, y))

    def box_geometry(self, run_dir: Path, container_id: str, table_top_z: float) -> Optional[Dict[str, Any]]:
        if self.box_spec:
            return LocalPerception(self.box_spec).box_geometry(run_dir, container_id, table_top_z)
        g = self.PP.box_geometry(str(run_dir), container_id if "box" in container_id else "box",
                                 table_z=table_top_z, held_offset_m=0.0125)
        if not g.get("ok"):
            return None
        g["source"] = "pickplace_perception.box_geometry"
        return g


class SessionPerception:
    """Tara's session model (``pipeline.perception_session``) on recorded or live captures.

    Table init ONCE per session from the init frames (5 spaced frames), reused by every trial while
    that trial's table watch passes (the watch runs on the trial's own fresh capture, before each
    descent). The box is measured once (median over the init frames) and reused while the watch passes
    and its mask overlaps the session's (IoU >= 0.85); otherwise it is re-measured on the trial's frame."""

    name = "session"
    min_captures = 1

    def __init__(self, init_dirs: List[Path], container_id: str = "box", held_offset_m: float = 0.0125) -> None:
        from pipeline import pickplace_perception as PP

        self.PP = PP
        self.container_id = container_id
        self.held_offset_m = held_offset_m
        t = time.perf_counter()
        self.rt = PP.table_init([str(d) for d in init_dirs], log=lambda *_a: None)
        self.init_ms = round((time.perf_counter() - t) * 1e3, 1)
        self.box = None
        if self.rt.get("ok"):
            t = time.perf_counter()
            self.box = PP.box_geometry_session([str(d) for d in init_dirs], container_id, table_z=self.rt["top_z"],
                                               held_offset_m=held_offset_m)
            self.box_ms = round((time.perf_counter() - t) * 1e3, 1)
        self.init_dirs = [Path(d).name for d in init_dirs]
        self._watch: Dict[str, Dict[str, Any]] = {}

    def table_init(self, _run_dirs: Any) -> Dict[str, Any]:
        rt = {k: v for k, v in self.rt.items() if k != "fits"}
        rt.update(captures=self.init_dirs, source="session table_init (once per session; reused while the watch passes)",
                  session_init_ms=self.init_ms)
        return rt

    def table_watch(self, run_dir: Path, phase: str) -> Dict[str, Any]:
        key = str(run_dir)
        if key not in self._watch:           # one fresh frame per trial: both descents are watched on it
            self._watch = {key: self.PP.table_watch(str(run_dir), phase, self.rt)}
        w = dict(self._watch[key])
        w["stage"] = phase
        w["note"] = "dry run: watched on the trial's fresh capture (no new frame without motion)"
        return w

    def height_at(self, x: float, y: float) -> float:
        return float(self.PP.table_height_at(self.rt, x, y))

    def box_geometry(self, run_dir: Path, container_id: str, table_top_z: float) -> Optional[Dict[str, Any]]:
        w = self.table_watch(run_dir, "place")
        if self.box is None:
            return None
        g = self.PP.box_geometry_cached(str(run_dir), self.box, w, self.container_id, held_offset_m=self.held_offset_m)
        if not g.get("ok"):
            return None
        g = dict(g)
        g["source"] = "pickplace_perception session box" + (" (cached)" if g.get("cached") else " (re-measured)")
        extra = BOX_EXTRA_CUBOIDS_BY_CAPTURE.get(Path(run_dir).name)
        if extra:
            g["collision_cuboids"] = list(g.get("collision_cuboids") or []) + list(extra)
            g["extra_cuboids_source"] = "rendered push: flap solids at the pushed pose (dry run)"
        return g


def load_api(spec: Optional[str], box_spec: Optional[str]) -> Any:
    if not spec:
        return LocalPerception(box_spec)
    if spec == "tara":
        return TaraPerception(box_spec)
    mod, _, attr = spec.partition(":")
    obj = importlib.import_module(mod)
    return getattr(obj, attr)() if attr else obj


# --------------------------------------------------------------------------- warm planner session
class _SharedReach:
    """The session's planner as seen by one trial: everything passes through, ``close`` does not."""

    def __init__(self, reach: Any) -> None:
        self._r = reach

    def __getattr__(self, item: str) -> Any:
        return getattr(self._r, item)

    def close(self) -> None:          # the session owns the worker
        pass


class WarmSession:
    """cuRobo loaded, compiled and warmed once for many trials (planning only).

    Loads ``BranchFirstReach(arm, allow_folded=False)`` (normal branch only, the same solver a trial
    builds), then builds the grasp planner (goalset 8, the size every ``plan_grasp`` call is padded
    to) and the place planner (fingers closed on ``held_width_m``, the remote's known width) with
    their CUDA graphs, so a trial pays for none of it. Planning inputs, solvers, seeds and every
    guard are the same as a cold trial; only the load and the compile move to session start.
    The world is replaced by every trial (``set_world``), so nothing carries over between trials."""

    def __init__(self, arm: str = "left", log: Callable[[str], None] = print, held_width_m: Optional[float] = None,
                 seeds: int = 32) -> None:
        from pipeline.curobo_reach import BranchFirstReach
        from pipeline.droop import BIMANUAL_URDF, ChainModel
        from pipeline.gripper_check import q_from_gap
        from pipeline.place_box import known_dims
        from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

        self.timing_ms: Dict[str, float] = {}
        self.cache_store: Dict[str, Any] = {"grasp": None, "drop": None}
        from pipeline.droop import GravityModel, SeedPool

        # CPU workers for the droop compensation's DLS seeds: forked first, before any GPU worker exists
        t = time.perf_counter()
        self.gm_ref = GravityModel(model=ChainModel(BIMANUAL_URDF, arm=arm))
        self.seed_pool = SeedPool(self.gm_ref)
        self.timing_ms["seed_pool"] = round((time.perf_counter() - t) * 1e3, 1)
        self.place_prior = {}
        self.grasp_prior = {}
        self.nudge_prior: List[Any] = []
        self.nudge_hover_prior: Dict[Any, Any] = {}
        t = time.perf_counter()
        self.seeds = int(seeds)
        self.reach = BranchFirstReach(arm, allow_folded=False, seeds=self.seeds)
        self.timing_ms["load"] = round((time.perf_counter() - t) * 1e3, 1)
        self.reach.normal.label_failures = False      # failure labels only: skip the world-free re-solve
        q_home = np.asarray(home_joints(ChainModel(BIMANUAL_URDF, arm=arm), DEFAULT_HOME_XYZ), dtype=np.float64)
        r = self.reach.normal
        t = time.perf_counter()
        r.set_world(table_top_z=CONFIG_TOP_Z)
        G = r.fk(q_home[None])
        G[0, 2, 3] -= 0.05
        r.plan_grasp(q_home, G, approach=0.08, lift=0.08)          # builds + warms the goalset-8 planner
        self.timing_ms["grasp_planner_build"] = round((time.perf_counter() - t) * 1e3, 1)
        width = held_width_m if held_width_m is not None else (known_dims("remote") or (0, 0.034, 0))[1]
        self.finger_q = float(q_from_gap(width))
        t = time.perf_counter()
        T_obj = np.eye(4)
        T_obj[2, 3] = 0.01
        r.attach(q_home, (0.114, width, 0.0146), T_obj, finger_q=self.finger_q)   # builds the place planner
        r.plan_cspace(q_home, q_home + 0.05)
        r.detach()
        self.timing_ms["place_planner_build"] = round((time.perf_counter() - t) * 1e3, 1)
        t = time.perf_counter()
        r.plan_cspace(q_home, q_home + 0.05)                        # one more call: the first warm one
        self.timing_ms["warm_check_plan_cspace"] = round((time.perf_counter() - t) * 1e3, 1)
        # GraspGen-X stays loaded next to cuRobo (a cold trial closes it before cuRobo loads)
        self.graspgen = None
        try:
            from pipeline import graspgen

            t = time.perf_counter()
            self.graspgen = graspgen.get_client()
            self.timing_ms["graspgen_load"] = round((time.perf_counter() - t) * 1e3, 1)
        except Exception as exc:  # noqa: BLE001 - the trial then loads it itself
            log(f"warm session: GraspGen-X not preloaded ({type(exc).__name__}: {exc})")
        log(f"warm session: {self.timing_ms}")

    place_prior: Dict[Any, Dict[str, int]]
    grasp_prior: Dict[Any, Dict[str, int]]

    def factory(self) -> Any:
        return _SharedReach(self.reach)

    def attach_pool(self, gm: Any) -> bool:
        """Let ``gm.compensate`` use the session's seed workers (only for the same model and gains)."""
        if np.array_equal(np.asarray(gm.kp), np.asarray(self.gm_ref.kp)) and gm.model.arm == self.gm_ref.model.arm:
            gm.seed_pool = self.seed_pool
            return True
        return False

    def close(self) -> None:
        self.reach.close()
        self.seed_pool.close()
        try:
            from pipeline import graspgen

            graspgen.close_client()
        except Exception:  # noqa: BLE001
            pass


class _TrialGraspCache:
    """Within ONE trial, the grasp sampler's result per (depth, mask) is computed once.

    A dry-run trial perceives the same capture three times (world, scan, pick): identical inputs, so
    the later calls reuse the first answer instead of re-running GraspGen-X. Cleared per trial; a
    new capture has a new depth image and therefore new keys."""

    def __init__(self) -> None:
        import hashlib

        from pipeline import perceive

        self._h = hashlib.blake2b
        self._mod = perceive
        self._orig = perceive.sample_mask
        self.cache: Dict[Any, Any] = {}
        self.hits = 0
        perceive.sample_mask = self._sample

    def _key(self, depth: np.ndarray, mask: np.ndarray, kw: Dict[str, Any]) -> Any:
        return (self._h(np.ascontiguousarray(depth).tobytes(), digest_size=16).hexdigest(),
                self._h(np.packbits(np.ascontiguousarray(mask)).tobytes(), digest_size=16).hexdigest(),
                repr(sorted(kw.items())))

    def _sample(self, depth: np.ndarray, mask: np.ndarray, K: np.ndarray, T: np.ndarray, **kw: Any) -> Any:
        k = self._key(depth, mask, kw) + (np.asarray(K).tobytes(), np.asarray(T).tobytes())
        if k in self.cache:
            self.hits += 1
            return list(self.cache[k])
        out = self._orig(depth, mask, K, T, **kw)
        self.cache[k] = list(out)
        return list(out)

    def close(self) -> None:
        self._mod.sample_mask = self._orig


# --------------------------------------------------------------------------- one trial
class _StaticLive:
    """``LiveScene`` stand-in that serves one in-memory scene (the config file is not touched)."""

    def __init__(self, scene: Any) -> None:
        self.scene = scene

    def get(self) -> Any:
        return self.scene


def scene_with_top(top_z: float) -> Any:
    from pipeline.table_guard import Box, LiveScene

    sc = LiveScene().get()
    t = sc.table
    dz = float(top_z) - t.top_z
    return replace(sc, table=Box(t.id, (t.center[0], t.center[1], t.center[2] + dz), t.size))


def run_trial(trial_id: str, run_dir: Path, api: Any, args: Any, out: Path, log: Callable[[str], None],
              init_dirs: Optional[List[Path]] = None, session: Optional[WarmSession] = None) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"trial": trial_id, "capture": run_dir.name, "dry_run": True, "ok": False,
                           "stage": None, "reason": "", "phases": {}, "table": {}, "timing_ms": {},
                           "warm_session": session is not None}
    t_trial = time.perf_counter()
    gcache = _TrialGraspCache() if session is not None else None
    try:
        return _run_trial(rec, t_trial, trial_id, run_dir, api, args, out, log, init_dirs, session)
    finally:
        if gcache is not None:
            rec["grasp_sampler_cache_hits"] = gcache.hits
            gcache.close()


def _run_trial(rec: Dict[str, Any], t_trial: float, trial_id: str, run_dir: Path, api: Any, args: Any, out: Path,
               log: Callable[[str], None], init_dirs: Optional[List[Path]], session: Optional["WarmSession"]
               ) -> Dict[str, Any]:
    import run_instruction as RI
    from pipeline import planner as P
    from pipeline import skills as S
    from pipeline.gripper_check import close_command, hold_verdict, q_from_gap
    from pipeline.place_box import known_dims

    # 1. table init
    t = time.perf_counter()
    ti = api.table_init(init_dirs if (init_dirs and getattr(api, "min_captures", 1) > 1) else run_dir)
    rec["timing_ms"]["table_init"] = round((time.perf_counter() - t) * 1e3, 1)
    rec["table"]["init"] = ti
    if not ti.get("ok"):
        rec.update(stage="table_init", reason=ti.get("reason", "table init failed"))
        if not getattr(args, "table_advisory", False) or ti.get("top_z") is None:
            return rec
        rec["table_init_failed_but_continued"] = True      # development only: the trial still fails
    top = float(ti["top_z"])
    from pipeline import touchoff as TO

    if TO.FIXED_PLANE_PATH.exists():
        # a touched (robot-frame) table plane exists: the camera's table is only CHECKED against it (2 mm), and the
        # guards use the touched plane's highest point over the work area (conservative for the fingertip clearance)
        fx = json.loads(TO.FIXED_PLANE_PATH.read_text())
        chk = TO.session_check({"top_z": top, "plane": ti.get("plane")}, fx)
        rec["table"]["fixed_plane_check"] = chk
        if not chk["ok"]:
            rec.update(stage="table_init", reason=chk["reason"])
            return rec
        top = max(TO.plane_z(fx["plane"], x, y) for x, y in fx["points_xy"])
        rec["table"]["top_used"] = {"z": round(top, 5), "source": "touched plane (max over the touch points)"}
    live = _StaticLive(scene_with_top(top))
    log(f"  table init: top {top:.4f} m (spread {ti.get('spread_mm')} mm, delta {ti.get('delta_vs_config_mm')} mm)")

    # 2. backend, exactly the run_instruction dry stack, plus the hooks
    pick_zone, place_zone = zones(args)
    # the box is the place target here: its segment keeps its geometry but gets no grasp sampling
    skip = RI.CONTAINER_WORDS if "box" in args.instruction else ()
    world = RI.world_from_capture(run_dir, live.get(), pick_zone=pick_zone, skip_grasp_labels=skip)
    bargs = SimpleNamespace(arm="left", no_droop=False, planner="curobo", speed=args.speed, prompt=args.prompt,
                            jetson=getattr(args, "jetson", None), allow_side_swing=False)
    is_live = bool(getattr(args, "live", False))
    if is_live:
        real, executor, guard = make_live_backend(bargs, world, live, log, pick_zone, place_zone, args.prompt)
        rec["dry_run"] = False
    else:
        real, executor, guard = RI.build_dry_backend(bargs, world, live, run_dir, log,
                                                     reach_factory=None if session is None else session.factory,
                                                     pick_zone=pick_zone, place_zone=place_zone)
        real.dry_full = True
    real.full_set = True          # grasp + lift + carry + drop planned as one set before any motion (as live)
    real.perceive.skip_grasp_labels = tuple(skip)
    # the capture the trial currently perceives: the fresh one, or after a (simulated) nudge its prediction
    cur_run = [run_dir]

    def nudge_simulator(src: Any, obj_seg: int, delta_xy: Any) -> Path:
        from pipeline.nudge import simulate_pushed_capture

        out_dir = Path(src).parent / f"{Path(src).name}_nudgesim_{trial_id}"
        d = simulate_pushed_capture(Path(src), obj_seg, delta_xy, top, out_dir)
        cur_run[0] = d
        real.perceive.capture_fn = lambda _p: d          # the post-push scan sees the predicted scene
        rec["nudge"] = {"label": "nudge simulated", "simulated_capture": d.name,
                        "delta_xy_mm": [round(float(v) * 1e3, 1) for v in delta_xy]}
        log(f"  nudge simulated: {d.name} (object moved {np.round(np.asarray(delta_xy) * 1e3, 1)} mm)")
        return d

    real.nudge_simulator = nudge_simulator
    if session is not None:
        rec["seed_pool"] = session.attach_pool(executor.gm)
        executor.place_prior = session.place_prior          # shared: what planned in earlier trials goes first
        executor.nudge_prior = session.nudge_prior
        executor.nudge_hover_prior = session.nudge_hover_prior
        executor.grasp_prior = session.grasp_prior
    if session is not None:
        executor._cache_store = session.cache_store
    executor.jaw_pitch_thin_deg = float(getattr(args, "jaw_pitch_thin", 0.0) or 0.0)
    executor.batch_place = bool(getattr(args, "batch_place", False))
    executor.time_waypoints = bool(getattr(args, "time_waypoints", False))
    rec["jaw_pitch_thin_deg"] = executor.jaw_pitch_thin_deg
    box_holder: Dict[str, Any] = {}

    orig_scan = real.scan

    def scan() -> Any:
        res = orig_scan()
        if not res.ok:
            return res
        objs = dict(res.outputs.get("objects", {}))
        # the box: from the perception API's geometry (synthetic in the local stand-in)
        cid = next((k for k, v in objs.items() if "box" in str(v.get("label", k)).lower()), "box_900")
        geo = api.box_geometry(cur_run[0], cid, top)
        if geo is None:
            return res
        box_holder[cid] = geo
        objs[cid] = {**objs.get(cid, {}), "label": objs.get(cid, {}).get("label", cid), "xyz": geo["centre_xyz"],
                     "top_z": geo["rim_z"], "container": True, "graspable": False, "visible": True}
        return replace(res, outputs={**res.outputs, "objects": objs})

    real.scan = scan
    real.box_geometry = lambda cid: box_holder.get(cid)

    def hold_check() -> Dict[str, Any]:
        cand = getattr(real, "_grasp_cand", None)
        dims = known_dims("remote")
        cmd = close_command(known_width_m=dims[1] if dims else None,
                            measured_width_m=None if cand is None else cand.width_m)
        # dry run: the fingers are predicted to stop at the object's width
        q_stop = q_from_gap(cmd["object_width_m"])
        v = hold_verdict([q_stop] * 15, q_cmd=cmd["q_cmd"], object_width_m=cmd["object_width_m"])
        v.update(source="simulated (dry run): predicted finger stop at the object's width", close_command=cmd)
        rec["phases"]["verify_hold"] = v
        return v

    def placed_check(obj: str, container: str) -> Dict[str, Any]:
        r = predicted_placement(executor, real)
        rec["phases"]["verify_placed"] = r
        return r

    real.hold_check = hold_check
    real.placed_check = placed_check
    if is_live:
        live_hooks(real, executor, rec, api, args, top, cur_run, log)

    # table watch before each descent: wrap the two descents
    orig_move = executor.move

    def move(name: str, T: Any) -> None:
        if name == "carry" and getattr(getattr(executor, "place_plan", None), "merged_hold", False):
            name = "place_descend"
        if name in ("grasp", "place_descend"):
            if is_live:
                cur_run[0] = fresh_capture(args)             # live: watch the table on a NEW frame
            w = api.table_watch(cur_run[0], name)
            ok = bool(w.get("ok")) and abs((float(w["top_z"]) - top) * 1e3) <= WATCH_DELTA_MAX_MM
            w["delta_vs_init_mm"] = None if w.get("top_z") is None else round((float(w["top_z"]) - top) * 1e3, 2)
            w["ok"] = ok
            rec["table"][f"watch_before_{name}"] = w
            if not ok:
                from pipeline.autonomy import ExecutionError

                raise ExecutionError(f"table watch before {name}: {w}")
        return orig_move(name, T)

    executor.move = move

    # the grasp descent: in a dry run the grasp is planned, not moved, so the watch runs when it is planned
    orig_grasp = real.grasp

    def grasp(object: str) -> Any:  # noqa: A002
        if is_live:
            cur_run[0] = fresh_capture(args)
        w = api.table_watch(cur_run[0], "grasp")
        ok = bool(w.get("ok")) and abs((float(w["top_z"]) - top) * 1e3) <= WATCH_DELTA_MAX_MM
        w["delta_vs_init_mm"] = None if w.get("top_z") is None else round((float(w["top_z"]) - top) * 1e3, 2)
        w["ok"] = ok
        rec["table"]["watch_before_grasp"] = w
        if not ok:
            from pipeline.skills import SkillFailure

            raise SkillFailure("grasp", "table_changed", f"table watch before the grasp descent: {w}", object_id=object)
        return orig_grasp(object)

    real.grasp = grasp

    planner = P.Planner(P.TemplateProposer(None), log=lambda *_a: None)
    runner = P.PlanRunner(planner, real, world, log=log)
    t = time.perf_counter()
    try:
        report = runner.run(args.instruction)
    except S.StagedStop as stop:          # not expected with dry_full; record it
        rec.update(stage="staged_stop", reason=stop.reason)
        report = None
    except Exception as exc:  # noqa: BLE001 - a crash is a failed trial, not a crashed batch
        rec.update(stage="exception", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        report = None
    rec["timing_ms"]["plan_runner"] = round((time.perf_counter() - t) * 1e3, 1)
    if report is not None:
        rec["report"] = report.to_dict()
        rec["skills"] = [{"skill": r["call"]["skill"], "ok": r["result"]["ok"], "code": r["result"]["code"],
                          "detail": r["result"]["detail"][:300], "ms": round(float(r["result"].get("duration_s", 0)) * 1e3, 1)}
                         for r in report.records]
        failed = [s for s in rec["skills"] if not s["ok"]]
        skills_done = [s["skill"] for s in rec["skills"] if s["ok"]]
        need = ["scan", "grasp", "verify_hold", "place_in", "verify_placed", "home"]
        if report and all(n in skills_done for n in need) and not failed:
            rec["ok"] = True
            rec["stage"] = "done"
        else:
            rec["stage"] = failed[0]["skill"] if failed else (rec.get("stage") or "plan")
            rec["reason"] = failed[0]["detail"] if failed else f"{report.status}: {report.reason}"
    if rec.get("table_init_failed_but_continued"):
        rec["downstream_ok"] = rec["ok"]
        rec.update(ok=False, stage="table_init", reason=rec["table"]["init"].get("reason", ""))
    collect_metrics(rec, executor, real, args)
    # criterion checks the planner itself does not make
    pl = rec.get("place") or {}
    if rec["ok"] and (pl.get("settled_margin_mm") is None or pl["settled_margin_mm"] < PLACE_MARGIN_MIN_MM):
        rec.update(ok=False, stage="place_margin",
                   reason=f"settled footprint margin {pl.get('settled_margin_mm')} mm < {PLACE_MARGIN_MIN_MM} mm")
    watched = [k for k in ("watch_before_grasp", "watch_before_place_descend") if k in rec["table"]]
    if rec["ok"] and len(watched) < 2:
        rec.update(ok=False, stage="table_watch", reason=f"table watched only before {watched}")
    if rec["ok"] and rec.get("branches") and any(b != "normal" for b in rec["branches"]):
        rec.update(ok=False, stage="branch", reason=f"non-normal branch used: {rec['branches']}")
    rec["workspace"] = workspace_flags(rec)
    rec["zones"] = {"pick": "approved WorkspaceBox" if pick_zone is None else pick_zone.name,
                    "place": "approved WorkspaceBox" if place_zone is None else place_zone.name}
    rec["timing_ms"]["trial"] = round((time.perf_counter() - t_trial) * 1e3, 1)
    close = getattr(executor, "close", None)
    if callable(close):
        close()
    cache = {}
    for r in (rec.get("report") or {}).get("records") or []:
        ev = (r.get("result") or {}).get("evidence") or {}
        if r["call"]["skill"] == "grasp":
            cache["grasp"] = (ev.get("selection") or {}).get("cache")
        if r["call"]["skill"] == "place_in":
            pp = ev.get("place_plan") or {}
            cache["drop"] = (((pp.get("attach") or {}).get("drop_candidates") or {}) or {}).get("cached")
            dcand = ((pp.get("attach") or {}).get("drop_candidates") or {}) or {}
            cache["drop_map"] = ("cached targets" if dcand.get("cached") else
                                 "hit" if dcand.get("source") == "reach_map" and dcand.get("keyed_map") else
                                 ("miss" if dcand else None))
    rp = getattr(real, "_full_set_refusals", None)
    if rp:
        cache["full_set_refusals_before_motion"] = rp
    if cache:
        rec["cache"] = cache
    if hasattr(executor, "timings"):
        rec["stage_timings"] = {k: round(float(v), 1) for k, v in executor.timings.items()}
    if getattr(executor, "waypoint_result", None):
        rec["waypoints"] = dict(executor.waypoint_result)
    return rec


def zones(args: Any) -> tuple:
    """(pick zone, place zone): None = the approved WorkspaceBox; with --dryrun-zone-ext the named dry-run
    extensions; with --live-zone-1127 the user-approved live extension for the rearranged layout (both)."""
    if getattr(args, "diag_zmax", None):
        from dataclasses import replace as _rep

        from pipeline.autonomy import LIVE_ZONE_1127_REARRANGED as Z

        zd = _rep(Z, zmax=float(args.diag_zmax), dry_run_only=True,
                  name=f"DIAGNOSTIC dry-run zone: live extension with z <= {float(args.diag_zmax):.3f} (not approved)")
        return zd, zd
    if getattr(args, "live_zone_1127", False):
        if getattr(args, "dryrun_zone_ext", False):
            raise SystemExit("--live-zone-1127 and --dryrun-zone-ext are exclusive")
        from pipeline.autonomy import LIVE_ZONE_1127_REARRANGED as Z

        return Z, Z
    if not getattr(args, "dryrun_zone_ext", False):
        return None, None
    from pipeline.autonomy import DRYRUN_PICK_ZONE_1127, DRYRUN_PLACE_ZONE_1127

    return DRYRUN_PICK_ZONE_1127, DRYRUN_PLACE_ZONE_1127


WORKSPACE_FLAG = "outside approved workspace, dry-run extension"
LIVE_EXT_FLAG = "inside the user-approved live extension 2026-11-27 (rearranged layout)"

# Dry-run rearrange scenes: extra collision solids (e.g. a container's flap voxels at the pushed pose)
# keyed by capture name. The rendered image carries the box's walls/floor; the flap is not rendered
# (a 2 cm voxel flap confuses the rim fit), so it is added to the collision world here. Never used live.
BOX_EXTRA_CUBOIDS_BY_CAPTURE: Dict[str, List[Dict[str, Any]]] = {}


def workspace_flags(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Which planned TCP targets are outside the approved WorkspaceBox; those inside the user-approved live
    extension are named as such, anything else relies on a dry-run extension (flagged)."""
    from pipeline.autonomy import DEFAULT_WORKSPACE as W, LIVE_ZONE_1127_REARRANGED as L

    def verdict(ps: List[Any]) -> str:
        if all(W.contains(p) for p in ps):
            return "inside approved workspace"
        if all(L.contains(p) for p in ps):
            return LIVE_EXT_FLAG
        return WORKSPACE_FLAG

    out: Dict[str, Any] = {}
    g = (rec.get("grasp") or {}).get("tcp_xyz")
    if g is not None:
        out["pick"] = verdict([g])
    t = (rec.get("place") or {}).get("target") or {}
    pts = [t.get("pre_tcp"), t.get("release_tcp")]
    if all(p is not None for p in pts):
        out["place"] = verdict(pts)
    out["any_outside"] = any(v == WORKSPACE_FLAG for v in out.values())
    out["any_live_ext"] = any(v == LIVE_EXT_FLAG for v in out.values())
    return out


def tried_summary(tried: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One line per place target the planner tried: where, and the first phase that refused it (or ok)."""
    out = []
    for e in tried or []:
        tg = e.get("target") or {}
        ph = e.get("phases") or {}
        ref = next(((k, v.get("refused")) for k, v in ph.items() if isinstance(v, dict) and v.get("refused")), None)
        out.append({"release_tcp": tg.get("release_tcp"), "pre_tcp": tg.get("pre_tcp"),
                    "margin_mm": tg.get("opening_margin_mm"),
                    "refused_at": None if ref is None else ref[0], "reason": None if ref is None else str(ref[1])[:240],
                    "compensation": e.get("compensation"), "via_tcp": e.get("via_tcp")}
                   if tg else {"refused_at": "targets", "reason": str(e.get("refused"))[:240]})
    return out


def predicted_placement(executor: Any, real: Any) -> Dict[str, Any]:
    """Where the remote would come to rest at release: settled TCP (droop) against the box.

    A drop target uses the fall model (``drop_place.evaluate_drop`` on the settled release pose):
    release projection and settled footprint against the inner walls, lowest point over the rim."""
    pp = getattr(executor, "place_plan", None)
    placed = getattr(real, "_placed", None)
    if pp is None or not pp.ok or placed is None:
        return {"inside": None, "reason": "no place plan", "source": "simulated (dry run)"}
    box, held, tgt = placed["box"], placed["held"], placed["target"]
    q = pp.legs["descend"].q[-1]
    gm = executor.gm
    Ts = gm.model.tcp_pose(q - gm.predict(q).dq)
    T_obj = Ts @ held.T_obj_tcp
    if getattr(tgt, "kind", "top_down") == "drop":
        from pipeline import drop_place as dp

        ev = dp.evaluate_drop(box, T_obj, (held.length, held.width, held.height))
        return {"inside": bool(ev.ok), "kind": "drop", "settled_margin_mm": round(ev.margin_m * 1e3, 1),
                "planned_margin_mm": round(tgt.opening_margin_m * 1e3, 1), "fall": ev.to_dict(),
                "release_object_centre": [round(float(v), 4) for v in T_obj[:3, 3]],
                "landing_centre_xy": [round(float(v), 4) for v in ev.settled_centre_xy],
                "landing_yaw_deg": round(math.degrees(ev.settled_yaw), 1),
                "box_centre_xy": [round(v, 4) for v in box.centre_xyz[:2]],
                "place_error_xy_mm": [round((ev.settled_centre_xy[i] - box.centre_xyz[i]) * 1e3, 1) for i in (0, 1)],
                "drop_mm": round(ev.drop_m * 1e3, 1),
                "object_bottom_above_rim_mm": round(ev.lowest_above_rim_m * 1e3, 1),
                "held_offset_mm": round(float(held.T_obj_tcp[0, 3]) * 1e3, 1),
                "source": "simulated (dry run): settled release pose + fall model vs box opening"}
    yaw = math.atan2(T_obj[1, 0], T_obj[0, 0])
    margin = box.opening_margin(T_obj[:3, 3], yaw, held.length, held.width)
    bottom = float(T_obj[2, 3] - held.height / 2.0)
    ok = margin >= 0.0 and bottom > box.floor_z
    return {"inside": bool(ok), "settled_margin_mm": round(margin * 1e3, 1),
            "planned_margin_mm": round(tgt.opening_margin_m * 1e3, 1),
            "settled_object_centre": [round(float(v), 4) for v in T_obj[:3, 3]],
            "box_centre_xy": [round(v, 4) for v in box.centre_xyz[:2]],
            "place_error_xy_mm": [round((float(T_obj[i, 3]) - box.centre_xyz[i]) * 1e3, 1) for i in (0, 1)],
            "object_bottom_z": round(bottom, 4), "floor_z": round(box.floor_z, 4), "rim_z": round(box.rim_z, 4),
            "drop_mm": round((bottom - box.floor_z) * 1e3, 1),
            "object_bottom_above_rim_mm": round((bottom - box.rim_z) * 1e3, 1),
            "source": "simulated (dry run): settled release pose vs box opening"}


def collect_metrics(rec: Dict[str, Any], executor: Any, real: Any, args: Any) -> None:
    sel = getattr(executor, "last_selection", {}) or {}
    ch = sel.get("chosen") or {}
    if ch:
        rec["grasp"] = {"tcp_xyz": ch.get("tcp_xyz"), "width_mm": ch.get("width_mm"), "source": ch.get("source"),
                        "branch": ch.get("branch"), "plan_ms": ch.get("plan_ms"), "select_ms": sel.get("select_ms"),
                        "candidates_tried": len(sel.get("tried", []))}
        q = sel.get("q_cmd")
        if q is not None:
            gm = executor.gm
            qa = np.asarray(q) - gm.predict(np.asarray(q)).dq
            Ts = gm.model.tcp_pose(qa)
            rec["grasp"]["settled_error_mm"] = [round((float(Ts[i, 3]) - ch["tcp_xyz"][i]) * 1e3, 1) for i in range(3)]
    rec["branches"] = [ch.get("branch")] if ch else []
    legs = {}
    for name, leg in (getattr(executor, "legs", {}) or {}).items():
        legs[name] = {"guard": leg.guard, "points": len(leg.q),
                      "exec_s": round(leg.duration_s(args.speed, args.speed), 2)}
    pp = getattr(executor, "place_plan", None)
    if pp is not None:
        for name, leg in pp.legs.items():
            legs[f"place_{name}"] = {"guard": {k: v for k, v in leg.guard.items() if k != "held_object"},
                                     "held_object": leg.guard.get("held_object"), "points": len(leg.q),
                                     "exec_s": round(leg.duration_s(args.speed, args.speed), 2)}
        rec["place"] = {"ok": pp.ok, "reason": pp.reason, "plan_ms": round(pp.plan_ms, 1),
                        "target": None if pp.target is None else pp.target.to_dict(),
                        "phase_plan_ms": {k: v.get("plan_ms") for t in pp.tried[-1:] for k, v in t.get("phases", {}).items()},
                        "orientations_tried": len(pp.tried), "attach": pp.attach,
                        "tried": tried_summary(pp.tried)}
        if pp.ok:
            rec["place"].update({k: v for k, v in predicted_placement(executor, real).items()
                                 if k not in ("inside", "source")})
    rec["legs"] = legs
    rec["exec_s_total_at_speed"] = round(sum(v["exec_s"] for v in legs.values()), 1)
    rec["speed_scale"] = args.speed
    sent = [h for h in getattr(executor, "history", []) if "move" in h and not h.get("dry_run", True)]
    rec["motion_sent"] = len(sent)       # must be 0 in a dry run


def live_static_refusal(args: Any) -> Optional[str]:
    """Checks that need no camera or robot: live needs fresh captures, ONE trial per run (a person resets the
    remote between trials), a dry-run gate batch, and a zone approved for motion."""
    if not getattr(args, "live_session", None):
        return "live trials need --live-session (fresh frames), not recorded captures"
    if int(args.live_session) != 1:
        return "one live trial per run: a person must put the remote back between trials"
    if not getattr(args, "dry_gate", None):
        return "no --dry-gate batch (10/10 dry run of this layout, every pose >= 5 mm from the zone limits)"
    if getattr(args, "dryrun_zone_ext", False) or getattr(args, "diag_zmax", None):
        return "a dry-run-only zone was requested"
    return None


def fresh_capture(args: Any) -> Path:
    """Live: one new frame from the warm perception server."""
    from pipeline.perception_client import warm_capture

    return warm_capture(args.prompt, n=1)[0]


def make_live_backend(bargs: Any, world: Any, live: Any, log: Callable[[str], None], pick_zone: Any, place_zone: Any,
                      prompt: str) -> Any:
    """The hardware stack (``run_instruction.build_real_backend``: MoveIt + SafeExecutor + cuRobo + guards), with
    this session's zones. Refuses a dry-run-only zone. Plan-before-move is on: the whole pick-and-drop for each
    grasp is planned and guarded before the grasp moves anything (``RealBackend._full_set_check``)."""
    import run_instruction as RI

    for z in (pick_zone, place_zone):
        if z is not None and getattr(z, "dry_run_only", True):
            raise SystemExit(f"REFUSING live: zone {getattr(z, 'name', z)!r} is for dry runs only")
    real, executor, guard = RI.build_real_backend(bargs, world, live, log)
    if pick_zone is not None:
        real.box = RI._pick_box(live.get(), pick_zone)
    if place_zone is not None:
        executor.place_zone, executor.place_zone_name = place_zone, place_zone.name
    real.plan_only = False
    real.full_set = True
    real.perceive.capture_fn = lambda p: fresh_capture(SimpleNamespace(prompt=p or prompt))
    return real, executor, guard


def live_hooks(real: Any, executor: Any, rec: Dict[str, Any], api: Any, args: Any, top: float, cur_run: List[Path],
               log: Callable[[str], None]) -> None:
    """Live replacements for the dry-run's simulated checks."""
    from pipeline import pickplace_perception as PP
    from pipeline.gripper_check import close_command, hold_verdict, read_gripper_torque
    from pipeline.place_box import known_dims
    from pipeline.skills import SkillFailure, SkillResult

    def hold_check() -> Dict[str, Any]:
        cand = getattr(real, "_grasp_cand", None)
        dims = known_dims("remote")
        cmd = close_command(known_width_m=dims[1] if dims else None,
                            measured_width_m=None if cand is None else cand.width_m)
        qs = []
        for _ in range(15):
            qs.append(float(executor.finger_position()))
            time.sleep(0.02)
        try:
            tau = read_gripper_torque()
        except Exception:  # noqa: BLE001 - torque is extra evidence; the encoder decides alone without it
            tau = None
        v = hold_verdict(qs, q_cmd=cmd["q_cmd"], object_width_m=cmd["object_width_m"], torque_nm=tau,
                         predicted_torque_nm=cmd.get("predicted_torque_nm"))
        v.update(source="live: finger encoder" + (" + motor torque" if tau else ""), close_command=cmd)
        rec["phases"]["verify_hold"] = v
        return v

    def placed_check(obj: str, container: str) -> Dict[str, Any]:
        d = fresh_capture(args)
        r = PP.placed_check(d, table_z=top)
        r["capture"] = d.name
        rec["phases"]["verify_placed"] = r
        return r

    def nudge(object: str, away_from: str) -> Any:  # noqa: A002
        gap = getattr(args, "_preflight_gap_m", None)
        if gap is not None and gap >= 0.060:
            return SkillResult(True, "nudge", "not_needed", f"{gap * 1e3:.0f} mm to the box (preflight): no push",
                               {"object": object})
        raise SkillFailure("nudge", "refused_live", f"no push or nudge live (gap {gap}): stop", object_id=object)

    real.hold_check = hold_check
    real.placed_check = placed_check
    real.nudge = nudge


def reset_instruction(meas: Dict[str, Any]) -> str:
    """Where the remote goes back, in user terms, from the session preflight's measurement."""
    r = (meas or {}).get("remote") or {}
    c = r.get("centre_xy")
    e = (meas or {}).get("desk_edge_beyond_remote_m")
    if not c:
        return "put the remote back where it was before the trial (no preflight measurement)"
    return (f"Take the remote out of the box and put it back where it lay: on the desk left of the box, "
            f"{'about %.0f cm from the desk front edge, ' % (e * 100) if e else ''}long side along the desk, buttons up "
            f"(body frame centre ({c[0]:.3f}, {c[1]:.3f}), yaw {r.get('yaw_deg')} deg). Keep 6 cm or more to the box.")


def ensure_drop_map(api: Any, args: Any, log: Callable[[str], None]) -> Dict[str, Any]:
    """Once per session: if no keyed reachable-drop map matches the session box, build one from the session's
    init captures (``scripts/build_drop_map.py``, same box call), so trials reuse it. Timed as cold start."""
    from pipeline import drop_place as DP
    from pipeline.place_box import BoxGeometry

    g = dict(api.box)
    g.pop("collision_cuboids", None)
    box = BoxGeometry.from_dict("box", g)
    info: Dict[str, Any] = {}
    DP._MAP_CACHE.clear()
    DP.load_reach_map(box=box, info=info)
    if info.get("keyed_map"):
        log(f"drop map: hit ({info['keyed_map']})")
        return {"status": "hit", "map": info["keyed_map"], "box_key": DP.box_key(box)}
    import build_drop_map as BDM

    tag = "auto_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    rec = OUT_ROOT.parent / f"pickplace_captures_{tag}_init.json"
    rec.write_text(json.dumps({"init": {"captures": list(api.init_dirs)}, "trials": []}, indent=1))
    zone = "live1127" if getattr(args, "live_zone_1127", False) else "approved"
    t = time.perf_counter()
    rc = BDM.main(["--captures-json", str(rec), "--zone", zone, "--tag", tag])
    ms = round((time.perf_counter() - t) * 1e3, 1)
    DP._MAP_CACHE.clear()
    info = {}
    DP.load_reach_map(box=box, info=info)
    log(f"drop map: miss -> built {tag} in {ms / 1e3:.1f} s (rc {rc}); now {'matches' if info.get('keyed_map') else 'DOES NOT match'}")
    return {"status": "built", "map": info.get("keyed_map"), "build_ms": ms, "box_key": DP.box_key(box)}


def run_preflight(api: Any, args: Any, out: Path, log: Callable[[str], None], session: Any,
                  live_ps: Any) -> Dict[str, Any]:
    """Layout preflight (``pipeline.layout_preflight``): measure the session's last init capture, run ONE
    planning-only trial on it through the existing planners, and give one verdict. Written to preflight.json."""
    from pipeline import layout_preflight as LP
    from pipeline.autonomy import DEFAULT_WORKSPACE, LIVE_ZONE_1127_REARRANGED
    from pipeline.place_box import BoxGeometry

    gr = ROOT / "outputs" / "grasp_runs"
    init = [Path(d) if Path(d).is_absolute() else gr / d for d in (getattr(api, "init_dirs", None) or [])]
    table = dict(getattr(api, "rt", {}) or {})
    t = time.perf_counter()
    meas = LP.measure(init, table, getattr(api, "box", None)) if init else {"dark": "no init capture"}
    rec = None
    box = None
    if getattr(api, "box", None):
        g = dict(api.box)
        g.pop("collision_cuboids", None)
        box = BoxGeometry.from_dict("box", g)
    if not meas.get("dark") and meas.get("table_ok") and meas.get("remote") and meas.get("box"):
        try:
            rec = run_trial("P0", init[-1], api, args, out, log, init_dirs=[init[-1]], session=session)
        except Exception as exc:  # noqa: BLE001
            rec = {"trial": "P0", "ok": False, "stage": "harness", "reason": f"{type(exc).__name__}: {exc}"}
        (out / "P0.json").write_text(json.dumps(rec, indent=1, default=str))
    v = LP.verdict(meas, rec, {"stock": DEFAULT_WORKSPACE, "extension": LIVE_ZONE_1127_REARRANGED}, box=box)
    v["measure"] = meas
    v["ms"] = round((time.perf_counter() - t) * 1e3, 1)
    (out / "preflight.json").write_text(json.dumps(v, indent=1, default=str))
    if v["ok"] and not any("rendered" in str(x) for x in (getattr(api, "init_dirs", None) or []))\
            and not any(k in out.name for k in ("bad", "moved")):
        LP.record_ok(meas, out.name)              # real (not rendered) layouts only
    log(LP.summary_line(v))
    return v


# --------------------------------------------------------------------------- batch
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--captures", help="comma-separated run dirs (names under outputs/grasp_runs or paths)")
    src.add_argument("--fresh", type=int, help="take this many fresh passive captures, one per trial (cold compute_grasp)")
    src.add_argument("--captures-json", help="a perception session record (init + trial captures), e.g. "
                                             "docs/pickplace_captures_1127.json: session table/box, one fresh capture per trial")
    src.add_argument("--live-session", type=int, help="this many trials on fresh passive captures from the warm "
                                                       "perception server (pipeline.perception_session)")
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--perception-api", default=None, help="module[:factory] with table_init/table_watch/box_geometry")
    ap.add_argument("--box-spec", default=None, help="synthetic box for the local stand-in: x,y,yaw_deg,L,W,H,wall")
    ap.add_argument("--speed", type=float, default=0.05)
    ap.add_argument("--jetson", default="192.168.50.168")
    ap.add_argument("--tag", default="")
    ap.add_argument("--repeat", type=int, default=1, help="recorded captures: run each this many times (planning variance)")
    ap.add_argument("--table-advisory", action="store_true",
                    help="development: a failed table init still fails the trial, but the later stages run")
    ap.add_argument("--warm", action="store_true", help="one warm planner session for all trials")
    ap.add_argument("--seeds", type=int, default=16, help="warm session: cuRobo IK seeds per pose")
    ap.add_argument("--dryrun-zone-ext", action="store_true",
                    help="DRY RUN ONLY: plan the pick and place in the named 2026-11-27 workspace extensions "
                         "(autonomy.DRYRUN_PICK_ZONE_1127 / DRYRUN_PLACE_ZONE_1127); every record is flagged")
    ap.add_argument("--preflight", action="store_true",
                    help="layout preflight at session start (one planning-only trial + verdict); NOT OK stops the session")
    ap.add_argument("--preflight-only", action="store_true", help="run the layout preflight and stop")
    ap.add_argument("--build-drop-map", action="store_true",
                    help="live session: build the keyed reachable-drop map once if none matches the session box")
    ap.add_argument("--diag-zmax", type=float, default=None,
                    help="DRY RUN ONLY diagnostic: the live extension with this z max (flagged, dry_run_only)")
    ap.add_argument("--live-zone-1127", action="store_true",
                    help="pick and place in the user-approved live extension for the rearranged 2026-11-27 layout "
                         "(autonomy.LIVE_ZONE_1127_REARRANGED: x <= 0.39, y >= -0.08, z <= 0.475); logged per record")
    ap.add_argument("--jaw-pitch-thin", type=float, default=0.0,
                    help="thin objects: keep reach-aware grasps tilted about the jaw axis up to this (deg); 0 = off")
    ap.add_argument("--max-trials", type=int, default=0, help="run only the first N trials")
    ap.add_argument("--time-waypoints", action="store_true",
                    help="dry run: after each place, also plan one multi-goal trajectory through its waypoints")
    ap.add_argument("--batch-place", action="store_true",
                    help="dry run: plan the holding and the empty return as one guarded leg each (fewer planner calls)")
    ap.add_argument("--retry-grasp", action="store_true",
                    help="dry run: after a grasp no_plan, re-perceive on the next capture once (closed loop)")
    ap.add_argument("--live", action="store_true",
                    help="LIVE: one trial on the robot after the dry-run gate (--dry-gate), plan-before-move, zone refusals")
    ap.add_argument("--dry-gate", default=None, help="live: the dry-run batch dir that proves this layout (10/10, >= 5 mm)")
    args = ap.parse_args(argv)
    from pipeline.pickup_guard import blocked
    if args.live and blocked():
        return 2
    if args.live:
        why = live_static_refusal(args)
        if why:
            print(f"REFUSING live: {why}")
            return 2
        args.preflight = True                   # every live session starts with the layout preflight
        args.build_drop_map = True

    batch = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    out = OUT_ROOT / batch
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    runs: List[Path] = []
    live_ps = None
    session_init: Dict[str, Any] = {}
    gr = ROOT / "outputs" / "grasp_runs"
    if args.captures_json:
        rec0 = json.loads(Path(args.captures_json).read_text())
        init_dirs0 = [gr / c for c in rec0["init"]["captures"]]
        runs = [gr / t["capture"] for t in rec0["trials"]]
        api: Any = SessionPerception(init_dirs0)
        session_init = {"source": args.captures_json, "init_captures": api.init_dirs, "table_init_ms": api.init_ms}
        if (getattr(args, "build_drop_map", False) or getattr(args, "preflight", False)) and api.box:
            session_init["drop_map"] = ensure_drop_map(api, args, log)
    elif args.live_session:
        from pipeline.perception_client import server_available
        from pipeline.perception_session import PerceptionSession

        if not server_available():
            log("REFUSING: no perception server (start: setsid nohup Grounded-SAM-2/.venv/bin/python -m "
                "pipeline.perception_server >outputs/perception_server.log 2>&1 &)")
            return 2
        live_ps = PerceptionSession(args.prompt)
        t = time.perf_counter()
        try:
            ini = live_ps.init()
        except LookupError as exc:          # nothing detected at all (lights off, view blocked)
            ini = {"ok": False, "reason": f"nothing detected: {exc}", "nothing_seen": True}
        session_init = {"live": True, "init_ms": round((time.perf_counter() - t) * 1e3, 1),
                        "server_init": {k: v for k, v in ini.items() if k not in ("box", "table")}}
        if not ini.get("ok"):
            log(f"session init refused: {ini.get('reason')}")
            if getattr(args, "preflight", False):
                from pipeline import layout_preflight as LP

                meas = ({"dark": "nothing detected (no remote, no box, no table): check the room lights and that "
                                 "the camera sees the desk"} if ini.get("nothing_seen")
                        else {"table_ok": False, "table_reason": ini.get("reason")})
                caps = [ROOT / "outputs" / "grasp_runs" / c for c in (ini.get("captures") or [])]
                if caps and not meas.get("dark"):
                    m2 = LP.measure(caps, {"ok": False, "reason": ini.get("reason")}, None)
                    if m2.get("dark"):                      # darkness first: it also breaks the table fit
                        meas = m2
                v = LP.verdict(meas, None, {})
                v["measure"] = meas
                (out / "preflight.json").write_text(json.dumps(v, indent=1, default=str))
                log(LP.summary_line(v))
            return 1
        api = SessionPerception(live_ps.init_runs)
        session_init.update(init_captures=api.init_dirs, harness_table_init_ms=api.init_ms)
        if (getattr(args, "build_drop_map", False) or getattr(args, "preflight", False)) and api.box:
            session_init["drop_map"] = ensure_drop_map(api, args, log)
    else:
        api = load_api(args.perception_api, args.box_spec)
        if args.captures:
            runs = [Path(c) if Path(c).is_absolute() else gr / c for c in args.captures.split(",")]
    n = len(runs) if runs else int(args.fresh or args.live_session or 0)
    if args.repeat > 1 and runs:
        runs = [r for r in runs for _ in range(args.repeat)]
        n = len(runs)
    if args.max_trials:
        n = min(n, int(args.max_trials))
    session = None
    if args.warm:
        t = time.perf_counter()
        session = WarmSession(log=log, seeds=args.seeds)
        session_init["planner_cold_start_ms"] = round((time.perf_counter() - t) * 1e3, 1)
        session_init["planner_cold_start_detail_ms"] = session.timing_ms
    if getattr(args, "preflight", False):
        pf = run_preflight(api, args, out, log, session, live_ps)
        session_init["preflight"] = {k: pf.get(k) for k in ("verdict", "reasons", "moves", "zone_used")}
        (out / "session.json").write_text(json.dumps(session_init, indent=1, default=str))
        if not pf["ok"] or getattr(args, "preflight_only", False):
            return 0 if pf["ok"] else 3
    if getattr(args, "live", False):
        from pipeline.live_gate import check_live_gate

        zp_, _zl = zones(args)
        from pipeline.autonomy import DEFAULT_WORKSPACE

        g = check_live_gate(Path(args.dry_gate), zp_ or DEFAULT_WORKSPACE,
                            (session_init.get("drop_map") or {}).get("box_key"))
        session_init["live_gate"] = g.to_dict()
        (out / "session.json").write_text(json.dumps(session_init, indent=1, default=str))
        if not g.ok:
            log("REFUSING live: " + "; ".join(g.reasons))
            return 2
        args._preflight_gap_m = (pf.get("measure") or {}).get("gap_remote_box_m")
        args._reset_text = reset_instruction(pf.get("measure") or {})
        log(f"live gate passed ({args.dry_gate}): margins {g.evidence.get('min_margin_mm')}")
    zp, zl = zones(args)
    log(f"=== pick/place trials {batch}: {n} trial(s), {'LIVE' if getattr(args, 'live', False) else 'DRY RUN'}, api {getattr(api, 'name', args.perception_api)}, "
        f"{'warm' if session else 'cold'} planner, zones pick={getattr(zp, 'name', 'approved')} "
        f"place={getattr(zl, 'name', 'approved')} ===")
    if session_init:
        log(f"session: {json.dumps(session_init, default=str)[:600]}")
    (out / "session.json").write_text(json.dumps(session_init, indent=1, default=str))
    results: List[Dict[str, Any]] = []
    for i in range(n):
        tid = f"T{i + 1:02d}"
        init_dirs: List[Path] = []
        cap_detail = None
        if args.live_session:
            from pipeline.perception_client import warm_capture_detail

            t = time.perf_counter()
            r = warm_capture_detail(args.prompt, n=1)
            run_dir = Path(r["run_dirs"][0])
            cap_ms = round((time.perf_counter() - t) * 1e3, 1)
            cap_detail = r["timing_ms"][0]
        elif args.fresh:
            from pipeline.perceive import capture, detector_prompt

            t = time.perf_counter()
            k = max(1, getattr(api, "min_captures", 1))
            for _ in range(k):                         # table init needs >= 3 fresh captures; the last is scanned
                init_dirs.append(Path(capture(detector_prompt(args.prompt), jetson=args.jetson)))
            run_dir = init_dirs[-1]
            cap_ms = round((time.perf_counter() - t) * 1e3, 1)
        else:
            run_dir, cap_ms = runs[i], None
            uniq = list(dict.fromkeys(runs))
            init_dirs = [run_dir] + [r for r in uniq if r != run_dir][: max(0, getattr(api, "min_captures", 1) - 1)]
        log(f"\n--- {tid} capture {run_dir.name}")
        try:
            rec = run_trial(tid, run_dir, api, args, out, log, init_dirs=init_dirs, session=session)
        except Exception as exc:  # noqa: BLE001
            rec = {"trial": tid, "capture": run_dir.name, "ok": False, "stage": "harness",
                   "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        if (getattr(args, "retry_grasp", False) and not rec.get("ok") and rec.get("stage") in ("grasp", "place_in")
                and i + 1 < len(runs)):
            nxt = runs[i + 1]
            log(f"  {rec.get('stage')} failed: re-perceiving on {nxt.name} (one retry, dry run)")
            try:
                rec2 = run_trial(tid + "R", nxt, api, args, out, log, init_dirs=[nxt], session=session)
            except Exception as exc:  # noqa: BLE001
                rec2 = {"trial": tid + "R", "capture": nxt.name, "ok": False, "stage": "harness",
                        "reason": f"{type(exc).__name__}: {exc}"}
            rec2["retried_from"] = {"trial": rec.get("trial"), "capture": rec.get("capture"),
                                    "stage": rec.get("stage"), "reason": (rec.get("reason") or "")[:300]}
            (out / f"{tid}R.json").write_text(json.dumps(rec2, indent=1, default=str))
            rec = rec2
        rec.setdefault("timing_ms", {})["capture"] = cap_ms
        if cap_detail is not None:
            rec["capture_timing_ms"] = cap_detail
        if cap_ms is not None and rec["timing_ms"].get("trial") is not None:
            rec["timing_ms"]["end_to_end"] = round(cap_ms + rec["timing_ms"]["trial"], 1)
        (out / f"{tid}.json").write_text(json.dumps(rec, indent=1, default=str))
        results.append(rec)
        log(f"--- {tid}: {'PASS' if rec['ok'] else 'FAIL at ' + str(rec['stage'])} {rec.get('reason', '')[:200]}"
            f"  [{rec['timing_ms'].get('trial')} ms planning"
            + (f", {rec['timing_ms'].get('end_to_end')} ms end to end" if rec['timing_ms'].get('end_to_end') else "") + "]"
            + (f"  [{WORKSPACE_FLAG}]" if (rec.get("workspace") or {}).get("any_outside") else ""))
    summarise(results, out, log)
    if getattr(args, "live", False):
        r0 = results[0] if results else {}
        log("LIVE trial: " + ("PASSED" if r0.get("ok") else f"STOPPED at {r0.get('stage')}: {str(r0.get('reason'))[:200]}"))
        log("PAUSE before the next trial. " + getattr(args, "_reset_text", "put the remote back where it was"))
    if session is not None:
        session.close()
    return 0 if results and all(r["ok"] for r in results) else 1


def summarise(results: List[Dict[str, Any]], out: Path, log: Callable[[str], None]) -> None:
    def med(vals: List[float]) -> Optional[float]:
        v = [x for x in vals if x is not None]
        return round(statistics.median(v), 1) if v else None

    rows = []
    for r in results:
        pl = r.get("place") or {}
        g = r.get("grasp") or {}
        rows.append({"trial": r["trial"], "capture": r["capture"], "ok": r["ok"], "stage": r.get("stage"),
                     "reason": (r.get("reason") or "")[:160],
                     "table_top_z": (r.get("table") or {}).get("init", {}).get("top_z"),
                     "table_spread_mm": (r.get("table") or {}).get("init", {}).get("spread_mm"),
                     "grasp_select_ms": g.get("select_ms"), "grasp_motiongen_ms": g.get("plan_ms"),
                     "place_plan_ms": pl.get("plan_ms"), "place_margin_mm": pl.get("settled_margin_mm"),
                     "place_error_xy_mm": pl.get("place_error_xy_mm"), "drop_mm": pl.get("drop_mm"),
                     "grasp_settled_err_mm": g.get("settled_error_mm"),
                     "exec_s_at_speed": r.get("exec_s_total_at_speed"), "trial_ms": (r.get("timing_ms") or {}).get("trial"),
                     "capture_ms": (r.get("timing_ms") or {}).get("capture"),
                     "end_to_end_ms": (r.get("timing_ms") or {}).get("end_to_end"),
                     "place_kind": (pl.get("target") or {}).get("kind"),
                     "release_tcp": (pl.get("target") or {}).get("release_tcp"),
                     "landing_centre_xy": pl.get("landing_centre_xy"),
                     "watch_dz_mm": ((r.get("table") or {}).get("watch_before_grasp") or {}).get("delta_vs_init_mm"),
                     "workspace": "; ".join(f"{k}: {v}" for k, v in (r.get("workspace") or {}).items() if k != "any_outside"),
                     "motion_sent": r.get("motion_sent")})
    summary = {"n": len(results), "passed": sum(1 for r in results if r["ok"]),
               "consecutive_pass_from_end": next((i for i, r in enumerate(reversed(results)) if not r["ok"]), len(results)),
               "median_grasp_select_ms": med([x["grasp_select_ms"] for x in rows]),
               "median_place_plan_ms": med([x["place_plan_ms"] for x in rows]),
               "median_trial_ms": med([x["trial_ms"] for x in rows]),
               "median_end_to_end_ms": med([x["end_to_end_ms"] for x in rows]),
               "max_trial_ms": max([x["trial_ms"] for x in rows if x["trial_ms"] is not None], default=None),
               "median_exec_s_at_speed": med([x["exec_s_at_speed"] for x in rows]),
               "min_place_margin_mm": min([x["place_margin_mm"] for x in rows if x["place_margin_mm"] is not None], default=None),
               "failures_by_stage": {}, "rows": rows}
    for r in results:
        if not r["ok"]:
            summary["failures_by_stage"][str(r.get("stage"))] = summary["failures_by_stage"].get(str(r.get("stage")), 0) + 1
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    with (out / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["trial"])
        w.writeheader()
        for x in rows:
            w.writerow(x)
    log(f"\n=== {summary['passed']}/{summary['n']} passed; failures by stage {summary['failures_by_stage']}; "
        f"median select {summary['median_grasp_select_ms']} ms, place plan {summary['median_place_plan_ms']} ms, "
        f"trial {summary['median_trial_ms']} ms (max {summary['max_trial_ms']}), end to end {summary['median_end_to_end_ms']} ms; "
        f"min settled place margin {summary['min_place_margin_mm']} mm")
    log(f"wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
