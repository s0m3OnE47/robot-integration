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

import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

PLANNERS = ("curobo", "moveit")
DEFAULT_PLANNER = "curobo"
MAX_PLAN_TRIES = 8          # candidates planned (MotionGen + guards) before giving up
LEG_OF_PHASE = {"pregrasp": "approach", "grasp": "grasp", "lift_short": "lift", "lift": "lift"}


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

    def to_ros(self) -> Any:  # pragma: no cover - needs ROS
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        jt = JointTrajectory()
        jt.joint_names = list(self.joint_names)
        for k, q in enumerate(self.q):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            t = (k + 1) * float(self.dt)
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            jt.points.append(pt)
        return jt


class CuroboPickExecutor:
    """Executor wrapper that selects, plans and guards picks with cuRobo (see module doc)."""

    planner_name = "curobo"

    def __init__(self, inner: Any, scene: Any, *, arm: str = "left", guard: Any = None,
                 dry_run: bool = False, log: Callable[[str], None] = print,
                 reach_factory: Optional[Callable[[], Any]] = None, q_home: Optional[Sequence[float]] = None,
                 home_xyz: Optional[Sequence[float]] = None) -> None:
        from .droop import BIMANUAL_URDF, ChainModel, GravityModel

        self.inner = inner
        self.scene = scene
        self.arm = arm
        self.guard = guard
        self.dry_run = bool(dry_run)
        self.log = log
        self.gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm=arm))
        self._reach_factory = reach_factory
        self._reach = None
        self._q_home = None if q_home is None else np.asarray(q_home, dtype=np.float64)
        self._home_xyz = home_xyz
        self.legs: Dict[str, Leg] = {}
        self.history: List[Dict[str, Any]] = []
        self.vram_log: List[Dict[str, Any]] = []
        self.last_selection: Dict[str, Any] = {}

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

    # -- selection + planning ------------------------------------------------------
    def _world_for(self, run_dir: Optional[Path], target_mask: Optional[np.ndarray]) -> Dict[str, Any]:
        top = float(self._scene().table_top_z)
        if run_dir is None or not (Path(run_dir) / "depth.npy").exists():
            return self.reach().set_world(table_top_z=top)
        from . import calib as calib_mod
        from . import obstacles as ob
        from .grasp_sampler import mask_points
        from .obstacles import load_T_body_cam

        run_dir = Path(run_dir)
        depth = np.load(run_dir / "depth.npy").astype(np.float64)
        K = calib_mod.get_rectified_K(json.loads((run_dir / "params.json").read_text()))
        T = load_T_body_cam(None)
        pts = ob.backproject_body(depth, K, T)
        excl = None
        if target_mask is not None:
            import cv2

            excl = mask_points(depth, cv2.dilate(target_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, K, T)[0]
        return self.reach().set_world(table_top_z=top, points_body=pts, exclude_points=excl)

    def _reach_aware(self, run_dir: Path, seg_id: str, seg_info: Dict[str, Any], box: Any) -> List[Any]:
        """Reach-aware candidates for one long object, through the same guard chain as perception."""
        from . import calib as calib_mod
        from .grasp_guards import jaw_width_guard
        from .grasp_sampler import to_cgn_json
        from .obstacles import load_T_body_cam
        from .perceive import raise_thin_grasps
        from .reach_aware_sampler import sample_reachable_long

        run_dir = Path(run_dir)
        depth = np.load(run_dir / "depth.npy").astype(np.float64)
        K = calib_mod.get_rectified_K(json.loads((run_dir / "params.json").read_text()))
        seg = np.load(run_dir / "sam2" / "segmap.npy")
        T = load_T_body_cam(None)
        m = seg == int(seg_id)
        sc = self._scene()
        cands, info = sample_reachable_long(depth, m, K, T, self.reach(), self.gm, table_top_z=sc.table_top_z,
                                            floor_z=box.zmin)
        self.log(f"  reach-aware sampler seg {seg_id}: {len(cands)} reachable grasp(s) "
                 f"({info.get('skipped') or info.get('stage_used')}, elongation {info.get('elongation')})")
        if not cands:
            return []
        payload = to_cgn_json(cands, seg_id=str(seg_id))
        kept, _rej = raise_thin_grasps(payload, T, box, seg_info, sc.table_top_z, scene=sc)
        kept, _jr = jaw_width_guard(kept, depth=depth, masks={str(seg_id): m}, K=K, T_body_cam=T)
        return [replace(c, seg_id=str(seg_id)) for c in kept]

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
        return True, "all phases pass the joint-stop and table guards"

    def select_candidate(self, perception: Any, tried: Sequence[np.ndarray], *, plan_fn: Callable[[Any], Any],
                         box: Any, prompt: str = "") -> Tuple[Optional[Any], Optional[Any], Dict[str, Any]]:
        """First candidate (perception rank, then reach-aware) that is reachable on the normal branch,
        plans home -> pre-grasp -> grasp -> lift with MotionGen, and passes the guards on every phase."""
        from .autonomy import MIN_RETRY_SEPARATION_M, WorkspaceError

        t0 = time.perf_counter()
        info: Dict[str, Any] = {"planner": "curobo", "tried": []}
        run_dir = getattr(perception, "run_dir", None)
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
            pool = list(by_seg.get(sid, []))
            if run_dir is not None and mask is not None:
                pool += self._reach_aware(run_dir, sid, segs, box)
            if not pool:
                continue
            Tb = np.stack([np.asarray(c.T_base, dtype=np.float64) for c in pool])
            rr = self.reach().reach(Tb, self.gm, symmetric=True)
            feas = [i for i in range(len(pool)) if rr.feasible[i] and (rr.branch is None or rr.branch[i] == "normal")]
            self.log(f"  cuRobo reach seg {sid}: {len(feas)}/{len(pool)} feasible on the normal branch "
                     f"({rr.timing_ms.get('total_ms', float('nan')):.0f} ms)")
            for i in feas[:MAX_PLAN_TRIES]:
                cand = pool[i]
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
                rec = {"key": cand.key(), "source": "reach_aware" if i >= len(by_seg.get(sid, [])) else "perception",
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
                info.update(chosen=rec, q_cmd=[round(float(v), 4) for v in rr.q_cmd[i]],
                            q_start=[round(float(v), 4) for v in q0], select_ms=round((time.perf_counter() - t0) * 1e3, 1))
                self.legs = legs
                self.last_selection = info
                self.history.append({"select": info})
                return cand, plan, info
        info["reason"] = ("no candidate is reachable on the normal branch, plannable by MotionGen and "
                          "accepted by the guards")
        info["select_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        self.last_selection = info
        self.history.append({"select": info})
        return None, None, info

    # -- motion --------------------------------------------------------------------
    def move(self, name: str, T_base: np.ndarray) -> None:
        phase = LEG_OF_PHASE.get(name)
        leg = self.legs.get(phase) if phase else None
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
        entry = {"move": name, "leg": phase, "points": int(len(leg.q)), "guard": leg.guard, "dry_run": self.dry_run}
        self.history.append(entry)
        if self.dry_run:
            self.log(f"  dry run: {name} = cuRobo {phase} leg ({len(leg.q)} points), guarded, NOT executed")
            return
        runner = getattr(getattr(self.inner, "inner", None), "_run_planned", None)  # pragma: no cover - hardware
        if not callable(runner):
            from .autonomy import ExecutionError

            raise ExecutionError(f"{name}: no executor can run a joint trajectory")
        runner(name, T_base, True, leg.to_ros(), "curobo")  # validator runs again inside, then executes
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
