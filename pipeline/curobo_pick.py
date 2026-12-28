"""cuRobo in the live pick path: grasp selection, motion planning and guarded hand-off.

``run_instruction`` (and ``auto_session``, which calls it) builds the hardware stack. With the cuRobo
planner (the default; ``--planner moveit`` or ``OPENARM_PICK_PLANNER=moveit`` restores the old path)
the executor is a :class:`CuroboPickExecutor` around the usual ``SafeExecutor``:

* **grasp selection** (:meth:`CuroboPickExecutor.select_candidate`, called by
  ``autonomy.AutonomyLoop`` instead of its own ``reachable_candidate`` search): the perception
  candidates (already through the guard chain, the table-relative height rule and the jaw-width
  guard in ``perceive.perception_from_run``), plus the reach-aware sampler for long objects; reach
  with ``curobo_reach.BranchFirstReach(allow_folded=False)`` (normal branch only, both jaw signs,
  droop-compensated, settled pose collision-free against table + head + FFS voxels);
* **planning**: cuRobo MotionGen ``plan_grasp`` home/current -> pre-grasp -> grasp -> lift, one call;
* **guards**: every planned phase goes through the same ``table_guard.TrajectoryGuard`` the MoveIt
  path uses (measured joint stops, settled-path table clearance with droop). A refused phase refuses
  the candidate; the next one is tried. Nothing unguarded is ever handed on;
* **hand-off**: ``move(name, T)`` for a planned leg sends that leg's joint trajectory to the inner
  MoveIt executor's ``_run_planned`` (which runs the validator again, then ExecuteTrajectory). With
  ``dry_run=True`` nothing is sent: the leg is recorded and the call returns.

VRAM is used in sequence: perception (capture subprocess; the in-process GraspGen-X worker is
closed by ``select_candidate`` before cuRobo loads), then cuRobo. ``vram_log`` records the card total.
"""

from __future__ import annotations

import functools
import hashlib

import math
import os
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Joint limits MoveIt applies (openarm_bimanual_moveit_config/config/joint_limits.yaml): the base
# the --speed scale multiplies. cuRobo plans at the URDF velocities and 10 rad/s^2, so a cuRobo leg is
# never sent with its own timing: it is stretched until it is inside scale x these limits.
MOVEIT_VEL_LIMITS = (16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946)
MOVEIT_ACC_LIMITS = (5.0,) * 7


def time_scale(q: np.ndarray, dt: float, velocity_scale: float, acceleration_scale: float,
               vel_limits: Sequence[float] = MOVEIT_VEL_LIMITS, acc_limits: Sequence[float] = MOVEIT_ACC_LIMITS) -> float:
    """Factor k >= 1 to stretch a joint path's timing so it stays inside the scaled limits.

    Uniform stretch: velocity falls by 1/k and acceleration by 1/k^2, so the path is unchanged
    and the worst sample decides. Finite differences on the planner's own samples."""
    q = np.asarray(q, dtype=np.float64).reshape(len(q), -1)
    if len(q) < 2 or dt <= 0:
        return 1.0
    v = np.diff(q, axis=0) / dt
    vl = np.asarray(vel_limits, dtype=np.float64)[: q.shape[1]] * float(velocity_scale)
    k = float(np.max(np.abs(v) / vl)) if len(v) else 0.0
    if len(q) >= 3:
        a = np.diff(q, n=2, axis=0) / dt ** 2
        al = np.asarray(acc_limits, dtype=np.float64)[: q.shape[1]] * float(acceleration_scale)
        k = max(k, float(np.sqrt(np.max(np.abs(a) / al))))
    return max(1.0, k)


PLANNERS = ("curobo", "moveit")
DEFAULT_PLANNER = "curobo"
MAX_PLAN_TRIES = 8          # candidates planned (MotionGen + guards) before giving up
LEG_OF_PHASE = {"pregrasp": "approach", "grasp": "grasp", "lift_short": "lift", "lift": "lift",
                "carry_via": "carry_via", "carry": "carry", "place_descend": "descend", "place_retreat": "retreat", "place_exit": "exit",
                "place_home": "home_back"}


def resolve_planner(name: Optional[str] = None) -> str:
    p = (name or os.environ.get("OPENARM_PICK_PLANNER") or DEFAULT_PLANNER).strip().lower()
    if p not in PLANNERS:
        raise ValueError(f"unknown pick planner {p!r}; choose one of {PLANNERS}")
    return p


def gpu_used_mib() -> Optional[float]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return float(out[0]) if out else None
    except Exception:  # noqa: BLE001
        return None


@dataclass
class Leg:
    """One planned phase as a joint path for ``joint_names``."""

    name: str
    joint_names: List[str]
    q: np.ndarray
    dt: float
    guard: Dict[str, Any] = field(default_factory=dict)

    def as_trajectory(self) -> Any:
        """Duck-typed ``trajectory_msgs/JointTrajectory`` for ``table_guard.joint_trajectory_positions``."""
        from types import SimpleNamespace

        return SimpleNamespace(joint_names=list(self.joint_names),
                               points=[SimpleNamespace(positions=[float(v) for v in q]) for q in self.q])

    def duration_s(self, velocity_scale: float = 1.0, acceleration_scale: float = 1.0) -> float:
        """Execution time once retimed to the scaled MoveIt limits (what :meth:`to_ros` sends)."""
        k = time_scale(self.q, self.dt, velocity_scale, acceleration_scale)
        return float(len(self.q) * self.dt * k)

    def to_ros(self, velocity_scale: float, acceleration_scale: float) -> Any:  # pragma: no cover - needs ROS
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        k = time_scale(self.q, self.dt, velocity_scale, acceleration_scale)
        jt = JointTrajectory()
        jt.joint_names = list(self.joint_names)
        for k_i, q in enumerate(self.q):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            t = (k_i + 1) * float(self.dt) * k
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            jt.points.append(pt)
        return jt


@functools.lru_cache(maxsize=1)
def model_key() -> str:
    """Fingerprint of the robot model cuRobo planned on (URDF, robot yml and left-hand correction bytes).

    Cached pick/drop plans are reused only when this matches, so rebuilding the collision
    spheres or editing a joint limit invalidates them instead of replaying a stale model.
    """
    h = hashlib.sha1()
    model_dir = Path(__file__).resolve().parent / "model"
    for path in [model_dir / "openarm_v10_bimanual.urdf", model_dir.parent / "calib" / "left_hand_correction.json",
                 Path(__file__).resolve().parents[1] / "scripts" / "curobo_robot.py",
                 *sorted(model_dir.glob("openarm_*_v10.yml"))]:
        try:
            h.update(Path(path).read_bytes())
        except OSError:
            h.update(str(path).encode())
    return h.hexdigest()[:16]


def moveit_bimanual_check(client: Any, arm: str, *, stride: int = 4, gravity=None
                          ) -> Callable[[str, Any], None]:
    """Bimanual collision check for a cuRobo leg, through MoveIt's ``/check_state_validity``.

    ``client`` is ``moveit_client.MoveItClient``. ``is_diff`` state requests leave every
    other joint as move_group sees it, so each waypoint is tested against the STATIONARY
    arm and against the SRDF collision matrix (40 pairs MoveIt disables, the rest checked).
    cuRobo's own model has neither, which is why this runs on every leg before handoff.

    Raises ``RuntimeError`` on the first waypoint in collision.
    """
    def check(name: str, qs: Any) -> None:
        arr = np.asarray(qs, dtype=np.float64).reshape(-1, 7)
        if arr.size == 0:
            raise RuntimeError(f"{name}: empty joint path")
        if gravity is not None and gravity.model.correction is not None:
            from .table_guard import StaticScene, densify
            dense, _ = densify(arr, StaticScene.load().clearance.max_step_rad)
            for i, q in enumerate(dense):
                read = q - gravity.predict(q).dq
                for fit in gravity.model.correction.fits:
                    if not client.state_valid(arm, gravity.model.link_joints(read, fit)):
                        raise RuntimeError(f"{name} settled waypoint {i}/{len(dense)} collides in fit {fit.name}")
            arr = dense
            covered = range(len(arr))
        else:
            covered = sorted(set(list(range(0, len(arr), max(1, int(stride)))) + [len(arr) - 1]))
        for i in covered:
            if not client.state_valid(arm, arr[i]):
                raise RuntimeError(
                    f"{name} waypoint {i}/{len(arr)} collides with the rest of the robot "
                    f"(other arm or model); q={np.round(arr[i], 3).tolist()}"
                )
    return check


class CuroboPickExecutor:
    """Executor wrapper that selects, plans and guards picks with cuRobo (see module doc)."""

    planner_name = "curobo"

    def __init__(self, inner: Any, scene: Any, *, arm: str = "left", guard: Any = None,
                 dry_run: bool = False, log: Callable[[str], None] = print,
                 bimanual: Optional[Callable[[str, Any], Any]] = None,
                 reach_factory: Optional[Callable[[], Any]] = None, q_home: Optional[Sequence[float]] = None,
                 home_xyz: Optional[Sequence[float]] = None, velocity_scale: float = 0.05,
                 acceleration_scale: float = 0.05, keep_perception_models: bool = False) -> None:
        from .autonomy import check_scales

        check_scales(velocity_scale, acceleration_scale)   # refuses anything over the 0.25 ceiling
        self.timings: Dict[str, float] = {}
        self.scene_key: Any = None
        self._cache_store: Dict[str, Any] = {"grasp": None, "drop": None}
        self.cache_hits = 0
        self.time_waypoints = False
        self.waypoint_result: Dict[str, Any] = {}
        self.velocity_scale = float(velocity_scale)
        self.acceleration_scale = float(acceleration_scale)
        from .droop import BIMANUAL_URDF, ChainModel, GravityModel

        from .pickup_guard import check_executor
        check_executor(inner)
        self.inner = inner
        self.scene = scene
        self.arm = arm
        self.guard = guard
        # cuRobo's own collision model leaves the other arm out and ignores more same-arm
        # pairs than the SRDF, so a leg is only handed on when this check has passed too
        self.bimanual = bimanual
        self.dry_run = bool(dry_run)
        self.log = log
        self.gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm=arm))
        self._reach_factory = reach_factory
        self._reach = None
        self._q_home = None if q_home is None else np.asarray(q_home, dtype=np.float64)
        self._home_xyz = home_xyz
        self.legs: Dict[str, Leg] = {}
        self.place_plan: Any = None
        self.history: List[Dict[str, Any]] = []
        self.vram_log: List[Dict[str, Any]] = []
        self.last_selection: Dict[str, Any] = {}
        # a warm session holds GraspGen-X and cuRobo together (both fit in the 10 GB card); otherwise
        # GraspGen-X is closed before cuRobo loads, so the two never share VRAM
        self.keep_perception_models = bool(keep_perception_models)
        # place targets (pre-place, release, exit TCPs) must lie in this WorkspaceBox; None = the approved
        # autonomy.DEFAULT_WORKSPACE. Anything else is a named extension: dry runs only (plan_place refuses
        # it when motion could follow), and live use needs the user's approval of that extension.
        self.place_zone: Any = None
        self.place_zone_name: str = "approved WorkspaceBox"
        self.allow_drop = True      # "drop from above if it doesn't reach": drop_place targets after top-down ones
        # thin objects: keep reach-aware grasps tilted about the jaw axis up to this many degrees (0 = straighten
        # them, the default); see perceive.raise_thin_grasps(max_jaw_pitch_deg=...)
        self.jaw_pitch_thin_deg = 0.0
        # drop release pose -> {"ok": n, "fail": n} from full planning earlier in this session (ordering only)
        self.place_prior: Dict[Any, Dict[str, int]] = {}
        # reach-aware sampler variant (tilt_deg, jaw_offset_deg) -> {"ok": n}: tried first next trial (ordering only)
        self.grasp_prior: Dict[Any, Dict[str, int]] = {}
        self.capture_joints: Optional[Dict[str, float]] = None     # the arm's joints in a recorded picture
        self.nudge_plan: Any = None
        self.nudge_prior: List[Tuple[str, float, float]] = []      # (face, lean, side lean) that planned before
        self.nudge_hover_prior: Dict[Tuple[str, float, float], Tuple[float, float]] = {}
        self._ra_meta: List[Dict[str, Any]] = []
        self._ra_variant: Dict[int, Any] = {}

    # -- plumbing ------------------------------------------------------------------
    def __getattr__(self, item: str) -> Any:   # open_gripper, retreat, unfold_if_needed, ...
        if item in ("inner",):
            raise AttributeError(item)
        return getattr(self.inner, item)

    def _vram(self, what: str) -> None:
        v = gpu_used_mib()
        self.vram_log.append({"stage": what, "card_mib": v})
        self.log(f"  vram: {what}: {v if v is None else int(v)} MiB card total")

    def reach(self) -> Any:
        if self._reach is None:
            if not self.keep_perception_models:
                try:  # perception first, then free it, then cuRobo
                    from . import graspgen

                    graspgen.close_client()
                except Exception:  # noqa: BLE001
                    pass
            self._vram("perception models closed, before cuRobo")
            t = time.perf_counter()
            if self._reach_factory is not None:
                self._reach = self._reach_factory()
            else:
                from .curobo_reach import BranchFirstReach

                self._reach = BranchFirstReach(self.arm, allow_folded=False)
            self.log(f"  cuRobo: BranchFirstReach({self.arm}, normal branch only) loaded in "
                     f"{time.perf_counter() - t:.1f} s")
            self._vram("cuRobo loaded")
        return self._reach

    def close(self) -> None:
        if self._reach is not None:
            self._reach.close()
            self._reach = None

    def _scene(self) -> Any:
        from .table_guard import resolve_scene

        return resolve_scene(self.scene)

    def q_start(self) -> np.ndarray:
        get = getattr(self.inner, "current_joints", None)
        q = get() if callable(get) else None
        if q is not None:
            return np.asarray(q, dtype=np.float64).reshape(-1)[:7]
        if self._q_home is None:
            from .unfold import DEFAULT_HOME_XYZ, home_joints

            self._q_home = np.asarray(home_joints(self.gm.model, self._home_xyz or DEFAULT_HOME_XYZ), dtype=np.float64)
        return self._q_home

    def _measured_joint_map(self) -> Optional[Dict[str, float]]:
        get = getattr(self.inner, "current_joints", None)
        q = get() if callable(get) else None
        return None if q is None else {f"openarm_{self.arm}_joint{i + 1}": float(v) for i, v in enumerate(q)}

    def _timed(self, key: str, fn: Any, *a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        r = fn(*a, **kw)
        self.timings[key] = self.timings.get(key, 0.0) + (time.perf_counter() - t) * 1e3
        return r

    # -- selection + planning ------------------------------------------------------
    def _world_for(self, run_dir: Optional[Path], target_mask: Optional[np.ndarray]) -> Dict[str, Any]:
        top = float(self._scene().table_top_z)
        if run_dir is None or not (Path(run_dir) / "depth.npy").exists():
            return self._timed("grasp_world_ms", self.reach().set_world, table_top_z=top, solvers=("ik", "checker", "grasp"))
        from . import calib as calib_mod
        from . import obstacles as ob
        from .grasp_sampler import mask_points
        from .obstacles import load_T_body_cam

        run_dir = Path(run_dir)
        depth, params = calib_mod.load_capture_depth(run_dir)
        K = calib_mod.get_rectified_K(params)
        T = load_T_body_cam(None)
        pts = ob.backproject_body(depth, K, T)
        # the raised arm is in the picture: left in, it blocks every grasp under it. In a dry run the
        # joints are assumed, not measured, so there is nothing to cut out with.
        joints = self.capture_joints or (None if self.dry_run else self._measured_joint_map())
        if joints is not None:
            own = ob.own_arm_mask(pts, joints, table_top_z=top)
            if own.any():
                self.log(f"  the robot's own arm is in the picture: {int(own.sum())} points left out of the obstacles")
                pts = pts[~own]
        excl = None
        if target_mask is not None:
            import cv2

            excl = mask_points(depth, cv2.dilate(target_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, K, T)[0]
        return self._timed("grasp_world_ms", self.reach().set_world, table_top_z=top, points_body=pts,
                           exclude_points=excl, solvers=("ik", "checker", "grasp"))

    def _reach_aware(self, run_dir: Path, seg_id: str, seg_info: Dict[str, Any], box: Any,
                     use_prior: bool = True) -> List[Any]:
        """Reach-aware candidates for one long object, through the same guard chain as perception."""
        from . import calib as calib_mod
        from .grasp_guards import jaw_width_guard
        from .grasp_sampler import to_cgn_json
        from .obstacles import load_T_body_cam
        from .perceive import raise_thin_grasps
        from .reach_aware_sampler import sample_reachable_long

        run_dir = Path(run_dir)
        depth, params = calib_mod.load_capture_depth(run_dir)
        K = calib_mod.get_rectified_K(params)
        seg = np.load(run_dir / "sam2" / "segmap.npy")
        T = load_T_body_cam(None)
        m = seg == int(seg_id)
        sc = self._scene()
        from .table_guard import PAD_HALF_X

        tilts = (0.0, 15.0) + ((25.0,) if self.jaw_pitch_thin_deg >= 25.0 else ())
        prefer = [k for k, v in self.grasp_prior.items() if v.get("ok", 0) > 0] if use_prior else []
        # the whole pad on the object: no grasp station within a pad half-length of either end
        cands, info = sample_reachable_long(depth, m, K, T, self.reach(), self.gm, table_top_z=sc.table_top_z,
                                            floor_z=box.zmin, tilts_deg=tilts, end_margin_m=PAD_HALF_X,
                                            prefer_variants=prefer)
        self._ra_meta = list(info.get("meta") or [])
        self.log(f"  reach-aware sampler seg {seg_id}: {len(cands)} reachable grasp(s) "
                 f"({info.get('skipped') or info.get('stage_used')}, elongation {info.get('elongation')})")
        if not cands:
            return []
        payload = to_cgn_json(cands, seg_id=str(seg_id))
        kept, _rej = raise_thin_grasps(payload, T, box, seg_info, sc.table_top_z, scene=sc,
                                       max_jaw_pitch_deg=float(self.jaw_pitch_thin_deg))
        kept, _jr = jaw_width_guard(kept, depth=depth, masks={str(seg_id): m}, K=K, T_body_cam=T)
        # sampler variant of each kept candidate (by its index in the sampler's output), for the session prior
        ids = {id(c): i for i, c in enumerate(cands)}
        out = []
        for c in kept:
            c2 = replace(c, seg_id=str(seg_id))
            # same station (xy), same approach (tool Z) and the same closing line (the sampler's frame closes
            # along X, the TCP frame along Y; the guard chain may convert between them)
            k = next((i for i, c0 in enumerate(cands)
                      if np.allclose(c0.T_base[:2, 3], c.T_base[:2, 3], atol=2e-3)
                      and np.allclose(c0.T_base[:3, 2], c.T_base[:3, 2], atol=2e-3)
                      and max(abs(float(c0.T_base[:3, 0] @ c.T_base[:3, j])) for j in (0, 1)) > 0.999), None)
            self._ra_variant[id(c2)] = self._ra_meta[k] if k is not None and k < len(self._ra_meta) else None
            out.append(c2)
        del ids
        return out

    def _guard_legs(self, legs: Dict[str, Leg]) -> Tuple[bool, str]:
        if self.guard is None:
            return False, "no trajectory guard configured: refusing to hand on an unguarded plan"
        for name in ("approach", "grasp", "lift"):
            leg = legs.get(name)
            if leg is None:
                return False, f"cuRobo produced no {name} phase"
            try:
                rep = self.guard(f"curobo_{name}", leg.as_trajectory())
                leg.guard = {"ok": True, "min_clearance_mm": round(float(rep.min_clearance_m) * 1e3, 1)}
            except Exception as exc:  # noqa: BLE001 - GuardError or anything else: refuse
                leg.guard = {"ok": False, "reason": str(exc)}
                return False, f"{name} refused by the guard: {exc}"
            if self.bimanual is not None:
                try:
                    self.bimanual(f"curobo_{name}", np.asarray(leg.q, dtype=np.float64))
                    leg.guard["bimanual"] = "passed"
                except Exception as exc:  # noqa: BLE001 - any refusal stops the candidate
                    leg.guard = {"ok": False, "reason": f"bimanual check: {exc}"}
                    return False, f"{name} refused by the bimanual collision check: {exc}"
            elif self.dry_run:
                leg.guard["bimanual"] = "not checked (dry run, no move_group)"
            else:
                leg.guard = {"ok": False, "reason": "no bimanual collision check configured"}
                return False, (
                    f"{name}: refusing to hand on a plan without a bimanual collision check "
                    "(cuRobo's model omits the other arm); pass moveit_bimanual_check(...)")
        return True, "all phases pass the joint-stop, table and bimanual checks"

    def _grasp_cache_hit(self, hit: Dict[str, Any], run_dir: Any, mask: Any) -> bool:
        """Re-run the collision and every guard on the current world; a cached plan is never trusted."""
        from .scene_cache import matches

        if not matches(self.scene_key, hit.get("key")):
            return False
        if hit.get("model") != model_key():
            self.log("  grasp cache: the robot model changed since this plan was made; replanning")
            return False
        self._world_for(run_dir, mask)
        for name, leg in (hit.get("legs") or {}).items():
            qs = np.asarray(leg.q, dtype=np.float64)
            sd, cd = self.reach().collide(np.stack([self.gm.resting_links(q) for q in qs]))
            if float(np.max(np.maximum(sd, cd))) > 0.0:
                self.log(f"  grasp cache: {name} collides on the current capture; recomputing")
                return False
        ok, why = self._guard_legs(hit["legs"])
        if not ok:
            self.log(f"  grasp cache: {why}; recomputing")
            return False
        return True

    def _raise_for_lowest_fit(self, Tb: np.ndarray, rr: Any, object_top_z: float) -> np.ndarray:
        """``Tb`` with each reachable grasp lifted until the lowest fit of the left hand clears the table as well.

        The arm aims with one fit of the correction, the guard judges by the lowest one, and the distance between them
        depends on the pose (2 mm in the middle of the table, up to 12 mm at its edges). A grasp that would keep too
        little finger on the object stays where it is, and the guard refuses it. Without the correction there is one
        fit and nothing to lift."""
        from .perceive import MIN_OVERLAP_M, finger_overlap_m
        from .table_guard import check_trajectory

        Tb = Tb.copy()
        if self.gm.model.correction is None:
            return Tb
        for i in np.flatnonzero(rr.feasible):
            rep = check_trajectory(self._scene(), self.gm.model, np.asarray(rr.q_cmd[i])[None], gravity=self.gm)
            T = Tb[i].copy()
            T[2, 3] += rep.required_m - rep.min_clearance_m + 0.0005
            if not rep.ok and finger_overlap_m(T, object_top_z) >= MIN_OVERLAP_M:
                Tb[i] = T
        return Tb

    def select_candidate(self, perception: Any, tried: Sequence[np.ndarray], *, plan_fn: Callable[[Any], Any],
                         box: Any, prompt: str = "") -> Tuple[Optional[Any], Optional[Any], Dict[str, Any]]:
        """First candidate (perception rank, then reach-aware) that is reachable on the normal branch,
        plans home -> pre-grasp -> grasp -> lift with MotionGen, and passes the guards on every phase."""
        from .autonomy import MIN_RETRY_SEPARATION_M, WorkspaceError

        t0 = time.perf_counter()
        info: Dict[str, Any] = {"planner": "curobo", "tried": []}
        run_dir = getattr(perception, "run_dir", None)
        cache = (self._cache_store or {}).get("grasp")
        if cache is not None and self.scene_key is not None:
            sid = str(cache.get("sid"))
            mask = None
            if run_dir is not None and (Path(run_dir) / "sam2" / "segmap.npy").exists():
                mask = np.load(Path(run_dir) / "sam2" / "segmap.npy") == int(sid)
            if self._grasp_cache_hit(cache, run_dir, mask):
                h = dict(cache["info"])
                h["cache"] = "hit"
                h["select_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                self.legs = cache["legs"]
                self.last_selection = h
                self.history.append({"select": h})
                self.cache_hits += 1
                self.log("  grasp cache hit: the cached plan passes the collision and guards on this capture")
                return cache["cand"], cache["plan"], h
        cands = [c for c in perception.candidates
                 if all(np.linalg.norm(c.T_base[:3, 3] - t[:3, 3]) > MIN_RETRY_SEPARATION_M for t in tried)]
        segs = getattr(perception, "segments", {}) or {}
        target_segs = sorted({str(c.seg_id) for c in perception.candidates})
        if not target_segs:  # nothing survived perception: the segments the prompt names (reach-aware only)
            from .perceive import detector_prompt

            want = detector_prompt(prompt, "").rstrip(".").strip().lower() if prompt else ""
            target_segs = sorted(k for k, v in segs.items()
                                 if want and want in str(v.get("label", "")).lower())
        by_seg: Dict[str, List[Any]] = {}
        for c in cands:
            by_seg.setdefault(str(c.seg_id), []).append(c)
        self.log(f"  cuRobo grasp selection: {len(cands)} perception candidate(s) on seg(s) {target_segs}")
        q0 = self.q_start()
        for sid in target_segs:
            mask = None
            if run_dir is not None and (Path(run_dir) / "sam2" / "segmap.npy").exists():
                mask = np.load(Path(run_dir) / "sam2" / "segmap.npy") == int(sid)
            w = self._world_for(run_dir, mask)
            self.log(f"  cuRobo world for seg {sid}: table + {w.get('head_boxes')} head boxes + "
                     f"{w.get('scene_voxels')} FFS voxels (target cut out)")
            # With a session prior the sampler tries the variants that worked before first; if none of those
            # survives the full checks here, the sampler runs again without the prior (nothing else is skipped).
            passes = (True, False) if self.grasp_prior else (False,)
            for use_prior in passes:
                pool = list(by_seg.get(sid, [])) if use_prior == passes[0] else []
                n_perc = len(pool)
                if run_dir is not None and mask is not None:
                    pool += self._reach_aware(run_dir, sid, segs, box, use_prior=use_prior)
                if not pool:
                    continue
                Tb = np.stack([np.asarray(c.T_base, dtype=np.float64) for c in pool])
                rr = self.reach().reach(Tb, self.gm, symmetric=True)
                raised = self._raise_for_lowest_fit(Tb, rr, float((segs.get(sid) or {}).get("top_z", -np.inf))) - Tb
                if raised.any():
                    Tb = Tb + raised
                    rr = self.reach().reach(Tb, self.gm, symmetric=True)
                    self.log(f"  {int(raised.any((1, 2)).sum())} grasp(s) lifted by up to {raised.max() * 1000:.1f} mm: "
                             "the lowest fit of the hand has to clear the table too")
                feas = [i for i in range(len(pool)) if rr.feasible[i] and (rr.branch is None or rr.branch[i] == "normal")]
                self.log(f"  cuRobo reach seg {sid}: {len(feas)}/{len(pool)} feasible on the normal branch "
                         f"({rr.timing_ms.get('total_ms', float('nan')):.0f} ms)")
                for i in feas[:MAX_PLAN_TRIES]:
                    cand = pool[i]
                    if raised[i].any():
                        cand = replace(cand, T_base=Tb[i])
                    if rr.flipped is not None and rr.flipped[i]:
                        cand = replace(cand, T_base=Tb[i] @ np.diag([-1.0, -1.0, 1.0, 1.0]))
                    try:
                        plan = plan_fn(cand)
                    except WorkspaceError as exc:
                        info["tried"].append({"key": cand.key(), "refused": f"workspace: {exc}"})
                        continue
                    standoff = float(np.linalg.norm(plan.pregrasp[:3, 3] - plan.grasp[:3, 3]))
                    lift = float(plan.lift[2, 3] - plan.grasp[2, 3])
                    G = self.reach().fk(np.asarray(rr.q_cmd[i])[None])
                    pl = self.reach().plan_grasp(q0, G, approach=standoff, lift=lift)
                    rec = {"key": cand.key(), "source": "reach_aware" if i >= n_perc else "perception",
                           "tcp_xyz": [round(float(v), 4) for v in cand.T_base[:3, 3]],
                           "width_mm": None if cand.width_m is None else round(cand.width_m * 1e3, 1),
                           "branch": rr.branch[i] if rr.branch else "normal",
                           "plan_ms": round(float(pl.get("ms", 0.0)), 1), "plan_status": pl.get("status")}
                    if not pl.get("success"):
                        rec["refused"] = f"MotionGen: {pl.get('status')}"
                        info["tried"].append(rec)
                        self.log(f"    {cand.key()}: MotionGen failed ({pl.get('status')}, {rec['plan_ms']} ms)")
                        continue
                    names = list(getattr(self.reach(), "joint_names", [])) or [f"openarm_{self.arm}_joint{k}" for k in range(1, 8)]
                    legs = {ph: Leg(ph, names, np.asarray(v["q"], dtype=np.float64), float(v["dt"]))
                            for ph, v in (pl.get("traj") or {}).items()}
                    ok, why = self._guard_legs(legs)
                    rec["guard"] = {k: v.guard for k, v in legs.items()}
                    self.log(f"    {cand.key()} [{rec['source']}] TCP {rec['tcp_xyz']} width {rec['width_mm']} mm: "
                             f"MotionGen ok in {rec['plan_ms']} ms; guards: "
                             + ", ".join(f"{k} " + ("ok" if v.guard.get("ok") else "REFUSED" if v.guard else "not checked")
                                         + (f" ({v.guard.get('min_clearance_mm')} mm)" if v.guard.get("ok") else "")
                                         for k, v in legs.items()))
                    if not ok:
                        rec["refused"] = why
                        info["tried"].append(rec)
                        continue
                    info["tried"].append(rec)
                    var = self._ra_variant.get(id(pool[i]))
                    if var is not None:
                        key = (float(var["tilt_deg"]), float(var["jaw_offset_deg"]))
                        self.grasp_prior.setdefault(key, {"ok": 0})["ok"] += 1
                        rec["sampler_variant"] = {"tilt_deg": key[0], "jaw_offset_deg": key[1]}
                    info.update(chosen=rec, q_cmd=[round(float(v), 4) for v in rr.q_cmd[i]],
                                q_start=[round(float(v), 4) for v in q0], select_ms=round((time.perf_counter() - t0) * 1e3, 1))
                    self.legs = legs
                    self.last_selection = info
                    self.history.append({"select": info})
                    if self.scene_key is not None:
                        self._cache_store["grasp"] = {"key": self.scene_key, "model": model_key(),
                                                      "sid": sid, "cand": cand,
                                                      "plan": plan, "info": dict(info), "legs": legs}
                    return cand, plan, info
        info["reason"] = ("no candidate is reachable on the normal branch, plannable by MotionGen and "
                          "accepted by the guards")
        info["select_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        self.last_selection = info
        self.history.append({"select": info})
        return None, None, info

    # -- place -----------------------------------------------------------------------
    def plan_place(self, box: Any, held: Any, *, q_from: Optional[Sequence[float]] = None,
                   run_dir: Optional[Path] = None, target_mask: Optional[np.ndarray] = None,
                   finger_q: Optional[float] = None) -> Any:
        """Plan ``place_in``: carry, descend, (release), retreat, home; guard every phase.

        ``q_from``: where the carry starts (default: the end of the planned lift). Tries each
        :func:`place_box.place_targets` orientation in turn; the first whose four phases all plan and
        pass the guards wins. Nothing is relaxed: a refused phase refuses that orientation."""
        from . import place_box as pb
        from .table_guard import TrajectoryGuard

        from .autonomy import DEFAULT_WORKSPACE

        t0 = time.perf_counter()
        plan = pb.PlacePlan(ok=False)
        self.place_plan = plan
        batch = bool(getattr(self, "batch_place", False))
        zone = self.place_zone if self.place_zone is not None else DEFAULT_WORKSPACE
        plan.attach["place_zone"] = {"name": self.place_zone_name, **zone.to_dict()}
        # a named dry-run extension (or any zone not marked live-approved) is refused when motion could follow
        if self.place_zone is not None and getattr(self.place_zone, "dry_run_only", True) and not self.dry_run:
            plan.code = "outside_workspace"
            plan.reason = (f"place-zone extension {self.place_zone_name!r} is for dry runs only; live motion "
                           f"there needs the user's approval")
            return plan
        refused: Optional[pb.PlaceRefused] = None
        try:
            targets = pb.place_targets(box, held)
        except pb.PlaceRefused as exc:
            refused = exc
            targets = []
            plan.tried.append({"refused": exc.detail, **exc.evidence})
        if self.allow_drop:
            from . import drop_place as dp
            from .scene_cache import matches

            held_key = (round(float(held.length), 4), round(float(held.width), 4), round(float(held.height), 4),
                        tuple(np.round(np.asarray(held.T_obj_tcp, dtype=np.float64)[:3, 3], 4)))
            dc = (self._cache_store or {}).get("drop")
            if dc is not None and matches(self.scene_key, dc.get("key")) and dc.get("held") == held_key:
                drops = list(dc["drops"])
                plan.attach["drop_candidates"] = {"n": len(drops), "ms": 0, "cached": True}
                self.log("  drop cache hit: the cached targets are reused; every leg is planned and guarded")
            else:
                td = time.perf_counter()
                drops = dp.drop_targets(box, held, prior=self.place_prior, zone=zone)
                plan.attach["drop_candidates"] = {"n": len(drops), "ms": round((time.perf_counter() - td) * 1e3, 1),
                                                  **getattr(dp.drop_targets, "last_info", {})}
                if self.scene_key is not None:
                    self._cache_store["drop"] = {"key": self.scene_key, "model": model_key(),
                                                 "held": held_key, "drops": list(drops)}
            targets = list(targets) + drops
        if not targets:
            plan.code = refused.code if refused is not None else "opening_too_small"
            plan.reason = refused.detail if refused is not None else "no top-down or drop target fits the opening"
            return plan
        if q_from is None:
            lift = self.legs.get("lift")
            if lift is None:
                plan.code, plan.reason = "unreachable", "no planned lift to carry from"
                return plan
            q_from = lift.q[-1]
        q0 = np.asarray(q_from, dtype=np.float64).reshape(-1)[:7]
        q_home = self._q_home if self._q_home is not None else self.q_start()
        if self.guard is None:
            plan.code, plan.reason = "unreachable", "no trajectory guard configured: refusing to plan a place"
            return plan
        top = float(self._scene().table_top_z)
        # world: table + head + camera voxels outside the box (and off the object just picked) + exact box
        pts = None
        if run_dir is not None and (Path(run_dir) / "depth.npy").exists():
            from . import calib as calib_mod
            from . import obstacles as ob
            from .grasp_sampler import mask_points
            from .obstacles import load_T_body_cam

            depth, params = calib_mod.load_capture_depth(run_dir)
            K = calib_mod.get_rectified_K(params)
            T = load_T_body_cam(None)
            pts = ob.backproject_body(depth, K, T)
            pts = pts[~box.outer_contains_xy(pts, pad=0.03)]
            if target_mask is not None:
                import cv2

                from .near_points import within

                excl = mask_points(depth, cv2.dilate(target_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, K, T)[0]
                if len(excl):
                    pts = pts[~within(excl, pts, 0.02)]
        r = self.reach()
        w = self._timed("place_world_ms", r.set_world, table_top_z=top, points_body=pts,
                        extra_cuboids=box.curobo_cuboids(), solvers=("place",))
        plan.attach["world"] = dict(w)
        scene_b = pb.scene_with_box(self.scene, box)
        guard_b = TrajectoryGuard(scene_b, self.arm, droop=True, log=lambda *_: None)
        names = list(getattr(r, "joint_names", [])) or [f"openarm_{self.arm}_joint{k}" for k in range(1, 8)]
        for tgt in targets:
            rec: Dict[str, Any] = {"target": tgt.to_dict(), "phases": {}}
            plan.tried.append(rec)
            out_of_zone = [f"{nm} {zone.reject_reason(T[:3, 3])}" for nm, T in (("pre-place", tgt.T_pre),
                                                                                 ("release", tgt.T_release))
                           if not zone.contains(T[:3, 3])]
            if out_of_zone:
                rec["phases"]["zone"] = {"refused": "; ".join(out_of_zone)}
                plan.reason, plan.code = f"{self.place_zone_name}: " + "; ".join(out_of_zone), "outside_workspace"
                continue
            att = self._timed("place_attach_ms", r.attach, q0, (held.length, held.width, held.height),
                              held.T_obj_tcp, finger_q=finger_q)
            plan.attach.update({"spheres": att.get("spheres"), "sphere_bbox_tcp": att.get("sphere_bbox_tcp"),
                                "finger_q": finger_q})
            legs: Dict[str, Leg] = {}
            q = q0
            ok = True
            # Droop-compensated joint goals, as for the pick: the arm settles tau_g/kp below its command,
            # so the command is the configuration whose SETTLED pose is the target. Planned as joint goals,
            # which also hold the normal branch. Pre-place is solved near the carry start, release near
            # the pre-place (``continuity``), so the descent is a short joint move.
            q_pre, i_pre = self._timed("place_compensate_ms", self.gm.compensate, tgt.T_pre, q0=q0,
                                       orient=True, continuity=True)
            q_rel = i_rel = None
            if q_pre is not None:
                q_rel, i_rel = self._timed("place_compensate_ms", self.gm.compensate, tgt.T_release,
                                           q0=q_pre, orient=True, continuity=True)
            rec["compensation"] = {"pre": None if q_pre is None else {k: i_pre.get(k) for k in
                                                                      ("residual_mm", "margin_rad", "sag_at_solution_mm")},
                                   "release": None if q_rel is None else {k: i_rel.get(k) for k in
                                                                          ("residual_mm", "margin_rad", "sag_at_solution_mm")}}
            if q_pre is None or q_rel is None:
                why = (i_pre if q_pre is None else i_rel).get("reason", "no compensated IK")
                rec["phases"]["compensate"] = {"refused": f"droop compensation: {why}"}
                plan.reason, plan.code = f"droop compensation: {why}", "unreachable"
                r.detach()
                self._note_place(tgt, False)
                continue
            rec["q_pre"] = [round(float(v), 4) for v in q_pre]
            rec["q_release"] = [round(float(v), 4) for v in q_rel]
            # A drop crosses the box's near wall on the way over: first rise straight up above the lift to the
            # pre-place height (turning to the release orientation), then cross at that height. One joint move
            # from the lift end to the pre-place grazes the wall (r13: 6/10 carries refused by the guard).
            carry_steps: Tuple[Tuple[str, str, Any, bool], ...] = ()
            tgt.T_via = None
            if tgt.kind == "drop":
                T_lift = self.gm.model.tcp_pose(q0 - self.gm.predict(q0).dq)
                for R_via in (tgt.T_pre[:3, :3], T_lift[:3, :3]):
                    T_via = np.eye(4)
                    T_via[:3, :3] = R_via
                    T_via[:3, 3] = [T_lift[0, 3], T_lift[1, 3], tgt.T_pre[2, 3]]
                    if not zone.contains(T_via[:3, 3]):
                        continue
                    q_via, i_via = self._timed("place_compensate_ms", self.gm.compensate, T_via, q0=q0,
                                               orient=True, continuity=True)
                    if q_via is not None:
                        tgt.T_via = T_via
                        rec["via_tcp"] = [round(float(v), 4) for v in T_via[:3, 3]]
                        carry_steps = (("carry_via", "cspace", q_via, True),)
                        break
            # Holding phases are planned descend-first (the likeliest to fail: the release sits just over the
            # rim), from the pre-place, then the carry; if the carry does not end exactly at the pre-place the
            # descent is planned again from where it ends. Then, hand empty: retreat -> exit -> home.
            def plan_leg(name: str, q_start: Any, goal: Any, holding: bool) -> Optional[Leg]:
                res = r.plan_cspace(q_start, goal)
                ph = {"plan_ms": round(float(res.get("ms", 0.0)), 1), "success": bool(res.get("success"))}
                rec["phases"][name] = ph
                if not res.get("success") or not res.get("traj"):
                    ph["refused"] = f"cuRobo: no plan ({res.get('status')})"
                    return None
                leg = Leg(name, names, np.asarray(res["traj"]["q"], dtype=np.float64), float(res["traj"]["dt"]))
                try:
                    rep = self._timed("place_guard_ms", guard_b, f"place_{name}", leg.as_trajectory())
                    leg.guard = {"ok": True, "min_clearance_mm": round(float(rep.min_clearance_m) * 1e3, 1),
                                 "worst": f"{rep.worst_point} vs {rep.worst_box}"}
                except Exception as exc:  # noqa: BLE001 - any refusal refuses the orientation
                    leg.guard = {"ok": False, "reason": str(exc)}
                if leg.guard["ok"] and holding:
                    ho = pb.check_held_object(scene_b, self.gm.model, self.gm, held, leg.q, name=f"place_{name}")
                    leg.guard["held_object"] = ho
                    if not ho["ok"]:
                        leg.guard.update(ok=False, reason=ho["reason"])
                ph["guard"] = leg.guard
                ph["duration_s"] = round(leg.duration_s(self.velocity_scale, self.acceleration_scale), 2)
                if not leg.guard["ok"]:
                    ph["refused"] = f"guard: {leg.guard.get('reason')}"
                    return None
                return leg

            planned: Dict[str, Leg] = {}
            ok = False
            leg_d = None
            merged_hold = False
            if batch:
                # one guarded leg home -> release instead of carry_via -> carry -> descend
                lg_all = plan_leg("carry_merged", q0, q_rel, True)
                if lg_all is not None:
                    planned["carry"] = lg_all
                    merged_hold = True
                    ok = True
            if not merged_hold:
                leg_d = plan_leg("descend", q_pre, q_rel, True)
            if not merged_hold and leg_d is not None:
                q = q0
                ok = True
                for name, _kind, goal, holding in carry_steps + (("carry", "cspace", q_pre, True),):
                    lg = plan_leg(name, q, goal, holding)
                    if lg is None:
                        ok = False
                        break
                    planned[name] = lg
                    q = lg.q[-1]
                if ok and float(np.max(np.abs(np.asarray(q) - np.asarray(q_pre)))) > 1e-4:
                    leg_d = plan_leg("descend", q, q_rel, True)          # start exactly where the carry ends
                    ok = leg_d is not None
            if ok:
                # the exit is solved only once the holding phases planned (most refusals happen before it)
                # Leave the box sideways at pre-place height before heading home: home can sit lower than the
                # pre-place, and a straight joint move would bring the hand down across the far wall.
                q_exit = T_exit = None
                i_exit: Dict[str, Any] = {}
                for T_try in pb.exit_poses(box, tgt.T_pre, self.gm.model.tcp_pose(q_home)[:3, 3]):
                    if not zone.contains(T_try[:3, 3]):
                        i_exit = {"reason": f"exit {zone.reject_reason(T_try[:3, 3])}"}
                        continue
                    q_exit, i_exit = self._timed("place_compensate_ms", self.gm.compensate, T_try,
                                                 q0=q_pre, orient=True, continuity=True)
                    if q_exit is not None:
                        T_exit = T_try
                        break
                if q_exit is None:
                    rec["phases"]["compensate"] = {"refused": f"droop compensation (exit): {i_exit.get('reason')}"}
                    plan.reason, plan.code = f"droop compensation (exit): {i_exit.get('reason')}", "unreachable"
                    ok = False
                else:
                    rec["exit_tcp"] = [round(float(v), 4) for v in T_exit[:3, 3]]
            if ok:
                if not merged_hold:
                    planned["descend"] = leg_d
                r.detach()
                rec["detached"] = True
                q = q_rel if merged_hold else leg_d.q[-1]
                # the retreat is the descent retraced (same configurations, reversed): reuse it instead of
                # planning the same path again. The guard is evaluated on the reversed leg, as for any leg.
                if merged_hold:
                    pass                     # no separate descent leg; the merged return starts at the release
                elif leg_d.guard.get("ok"):
                    lg = Leg("retreat", names, np.asarray(leg_d.q, dtype=np.float64)[::-1], leg_d.dt)
                    try:
                        rep = self._timed("place_guard_ms", guard_b, "place_retreat", lg.as_trajectory())
                        lg.guard = {"ok": True, "min_clearance_mm": round(float(rep.min_clearance_m) * 1e3, 1),
                                    "worst": f"{rep.worst_point} vs {rep.worst_box}", "reused_descend": True}
                    except Exception as exc:  # noqa: BLE001
                        lg.guard = {"ok": False, "reason": str(exc)}
                    if lg.guard["ok"]:
                        planned["retreat"] = lg
                        q = lg.q[-1]
                    else:
                        ok = False
                else:
                    ok = False
                merged_return = False
                if batch:
                    lg_home = plan_leg("home_merged", q, q_home, False)
                    if lg_home is not None:
                        planned["home_back"] = lg_home
                        merged_return = True
                if not merged_return:
                    for name, goal in (("exit", q_exit), ("home_back", q_home)):
                        if not ok:
                            break
                        lg = plan_leg(name, q, goal, False)
                        if lg is None:
                            ok = False
                            break
                        planned[name] = lg
                        q = lg.q[-1]
            if ok:
                legs = {k: planned[k] for k in ("carry_via", "carry", "descend", "retreat", "exit", "home_back")
                        if k in planned}
            if "detached" not in rec:
                r.detach()
            self._note_place(tgt, ok)
            if ok:
                plan.ok, plan.target, plan.legs = True, tgt, legs
                plan.merged_hold, plan.merged_return = merged_hold, merged_return
                plan.reason = (f"placed at yaw {math.degrees(tgt.yaw):.0f} deg, all phases guarded"
                               + ("; merged hold/return" if (merged_hold or merged_return) else ""))
                if self.time_waypoints:
                    # multi-goal check: one trajectory through pre -> release -> pre -> exit -> home, same world
                    try:
                        r.attach(q0, (held.length, held.width, held.height), held.T_obj_tcp, finger_q=finger_q)
                        T_home_t = self.gm.model.rigid.tcp_pose(q_home)
                        W = [tgt.T_pre, tgt.T_release, tgt.T_pre, T_exit, T_home_t]
                        res = self._timed("place_waypoints_ms", r.plan_waypoints, q0, W, attempts=10)
                        self.waypoint_result = {"ok": bool(res.get("success")), "ms": res.get("ms"),
                                                "status": res.get("status"),
                                                "points": len((res.get("traj") or {}).get("q") or [])}
                        r.detach()
                    except Exception as exc:  # noqa: BLE001
                        self.waypoint_result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                break
            first = next((v["refused"] for v in rec["phases"].values() if v.get("refused")), "refused")
            plan.reason, plan.code = first, "unreachable"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        self.history.append({"place_plan": plan.to_dict()})
        self.log(f"  place plan: {'OK' if plan.ok else 'REFUSED'} ({plan.reason}) in {plan.plan_ms:.0f} ms")
        return plan

    # -- nudge -----------------------------------------------------------------------
    def plan_nudge(self, run_dir: Path, obj_seg: int, box_seg: int, box: Any, *, zone: Any = None,
                   not_needed_gap_m: Optional[float] = None, object_height_m: Optional[float] = None) -> Any:
        """Plan a push of ``obj_seg`` away from ``box_seg`` (``pipeline.nudge.plan_nudge``); legs kept for move()."""
        from . import calib as calib_mod
        from .autonomy import DEFAULT_WORKSPACE
        from .nudge import plan_nudge
        from .obstacles import load_T_body_cam

        if zone is not None and getattr(zone, "dry_run_only", False) and not self.dry_run:
            from .nudge import NudgePlan

            return NudgePlan(ok=False, code="outside_workspace",
                             reason=f"{getattr(zone, 'name', 'extension')} is for dry runs only")
        run_dir = Path(run_dir)
        depth, params = calib_mod.load_capture_depth(run_dir)
        K = calib_mod.get_rectified_K(params)
        seg = np.load(run_dir / "sam2" / "segmap.npy")
        r = self.reach()
        names = list(getattr(r, "joint_names", [])) or [f"openarm_{self.arm}_joint{k}" for k in range(1, 8)]
        q_home = self._q_home if self._q_home is not None else self.q_start()
        np_ = plan_nudge(r, self.gm, self.scene, box, depth, K, load_T_body_cam(None), seg, obj_seg, box_seg,
                         np.asarray(q_home, dtype=np.float64), zone=zone or DEFAULT_WORKSPACE,
                         table_z=float(self._scene().table_top_z), joint_names=names, log=self.log,
                         prior=self.nudge_prior, not_needed_gap_m=not_needed_gap_m,
                         object_height_m=object_height_m, hover_prior=self.nudge_hover_prior)
        if np_.ok:
            w = np_.checks.get("winner") or {}
            key = (w.get("face"), float(abs(w.get("lean", 0.0))), float(w.get("side_lean", 0.0)))
            if key not in self.nudge_prior:
                self.nudge_prior.insert(0, key)
            h = w.get("hover") or {}
            self.nudge_hover_prior[key] = (h.get("up_mm", 100) / 1e3, h.get("out_mm", 0) / 1e3)
        self.nudge_plan = np_
        self.history.append({"nudge_plan": np_.to_dict()})
        return np_

    def _note_place(self, tgt: Any, ok: bool) -> None:
        """Remember how a drop release pose fared in full planning (orders the next trial's tries)."""
        if getattr(tgt, "kind", "") != "drop":
            return
        from .drop_place import target_key

        st = self.place_prior.setdefault(target_key(tgt.T_release), {"ok": 0, "fail": 0})
        st["ok" if ok else "fail"] += 1

    # -- motion --------------------------------------------------------------------
    def _move_leg(self, name: str, T_base: Any, leg: Optional[Leg]) -> None:
        """A planned, guarded leg that is not part of the pick or place (the nudge)."""
        from .autonomy import ExecutionError

        if leg is None or not leg.guard.get("ok"):
            raise ExecutionError(f"{name}: no planned, guarded leg")
        entry = {"move": name, "leg": name, "points": int(len(leg.q)), "guard": leg.guard, "dry_run": self.dry_run,
                 "duration_s": round(leg.duration_s(self.velocity_scale, self.acceleration_scale), 2)}
        self.history.append(entry)
        if self.dry_run:
            self.log(f"  dry run: {name} ({len(leg.q)} points), guarded, NOT executed")
            return
        runner = getattr(getattr(self.inner, "inner", None), "_run_planned", None)  # pragma: no cover - hardware
        if not callable(runner):
            raise ExecutionError(f"{name}: no executor can run a joint trajectory")
        runner(name, T_base, True, leg.to_ros(self.velocity_scale, self.acceleration_scale), "curobo")

    def move(self, name: str, T_base: np.ndarray) -> None:
        if name.startswith("nudge_"):
            return self._move_leg(name, T_base, (self.nudge_plan.legs if self.nudge_plan is not None
                                                  and self.nudge_plan.ok else {}).get(name))
        phase = LEG_OF_PHASE.get(name)
        if name == "home" and self.place_plan is not None and self.place_plan.ok \
                and "home_back" in self.place_plan.legs and not self.place_plan.legs["home_back"].guard.get("sent"):
            phase = "home_back"          # after a place: the planned, guarded way home from over the box
        legs = self.legs
        if phase in ("carry_via", "carry", "descend", "retreat", "exit", "home_back"):
            legs = self.place_plan.legs if self.place_plan is not None and self.place_plan.ok else {}
        leg = legs.get(phase) if phase else None
        if leg is None:
            if self.dry_run:
                self.history.append({"move": name, "dry_run": True, "planned_by": "none (not part of the cuRobo pick)"})
                self.log(f"  dry run: {name} not sent")
                return
            self.log(f"  {name}: not part of the cuRobo pick plan -> SafeExecutor/MoveIt")
            return self.inner.move(name, T_base)
        if not leg.guard.get("ok"):
            from .autonomy import ExecutionError

            raise ExecutionError(f"{name}: cuRobo leg was refused by the guard: {leg.guard}")
        if not self.dry_run and leg.guard.get("bimanual") != "passed":
            from .autonomy import ExecutionError

            raise ExecutionError(
                f"{name}: no bimanual collision evidence for this leg ({leg.guard.get('bimanual')!r}); "
                "a plan that only passed the table/joint guard is not sent")
        if phase == "home_back":
            leg.guard["sent"] = True
        entry = {"move": name, "leg": phase, "points": int(len(leg.q)), "guard": leg.guard, "dry_run": self.dry_run,
                 "duration_s": round(leg.duration_s(self.velocity_scale, self.acceleration_scale), 2),
                 "velocity_scale": self.velocity_scale}
        self.history.append(entry)
        if self.dry_run:
            self.log(f"  dry run: {name} = cuRobo {phase} leg ({len(leg.q)} points), guarded, NOT executed")
            return
        runner = getattr(getattr(self.inner, "inner", None), "_run_planned", None)  # pragma: no cover - hardware
        if not callable(runner):
            from .autonomy import ExecutionError

            raise ExecutionError(f"{name}: no executor can run a joint trajectory")
        # retimed to the executor's speed scale; the validator runs again inside, then executes
        runner(name, T_base, True, leg.to_ros(self.velocity_scale, self.acceleration_scale), "curobo")
        if name == "lift":
            self.legs = {}


class DryRunInner:
    """Inner executor for plan-only runs: knows no robot, moves nothing, records every request."""

    def __init__(self, q_home: Sequence[float], log: Callable[[str], None] = print) -> None:
        self.q_home = [float(v) for v in q_home]
        self.log = log
        self.requests: List[Dict[str, Any]] = []
        self.client = None
        self.validator = None

    def current_joints(self, timeout_s: float = 0.0) -> List[float]:
        return list(self.q_home)  # the dry run assumes the arm waits at home

    def _rec(self, what: str, **kw: Any) -> Any:
        self.requests.append({"request": what, **kw})
        from types import SimpleNamespace

        return SimpleNamespace(success=True, detail="dry run: not sent")

    def move(self, name: str, T_base: np.ndarray) -> None:
        self._rec("move", name=name)

    def move_to_config(self, name: str, T_base: np.ndarray, q: Sequence[float]) -> None:
        self._rec("move_to_config", name=name)

    def move_joints(self, name: str, positions: Sequence[float]) -> None:
        self._rec("move_joints", name=name)

    def open_gripper(self) -> Any:
        return self._rec("open_gripper")

    def close_gripper(self, position_m: float) -> Any:
        return self._rec("close_gripper", position_m=position_m)

    def retreat(self) -> None:
        self._rec("retreat")

    def finger_position(self) -> float:
        return float("nan")

    def abort(self) -> None:
        self._rec("abort")

    def now(self) -> float:
        return time.monotonic()
