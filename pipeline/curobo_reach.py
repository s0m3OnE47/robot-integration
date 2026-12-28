"""cuRobo reach, collision and grasp planning for grasp candidates (planning only, no execution).

``CuroboReach`` drives pipeline/curobo_worker.py in the cuRobo venv. It replaces the per-pose
droop-compensated DLS IK (``GravityModel.compensate``, ~1.5 s per call) in the reach check with
batched GPU IK, keeps the same droop model and acceptance rules, and adds world collision and
motion planning:

  reach = CuroboReach(arm="left")
  reach.set_world(table_top_z=0.2385, points_body=cloud, exclude=target_points)
  res = reach.reach(T_tcp_list, gravity_model)        # per pose: ik_free / ik_world / droop / collision
  plan = reach.plan_grasp(q_home, [res.q_cmd[i] ...])  # home -> pre-grasp -> grasp -> lift

Droop consistency. The arm settles at FK(q) + e(q) (``GravityModel.predict``). As in
``GravityModel._fixed_point`` (orient=True), the command is solved for T_aim = T_des - e(q) with
the tilt correction, re-solved from the previous q, up to ``max_iters`` times, and accepted only
if the settled pose is within 5 mm (+1 mm per degree of tilt) of the target, the solution is on the
normal branch, and every joint keeps ``MIN_JOINT_MARGIN_RAD`` to its stop. Collision is checked
twice: by the world-aware IK on the commanded pose and on the predicted settled configuration
(q_cmd - dq). Plans run on commanded joints, i.e. the joint trajectory a controller would receive.

The old solver stays available: ``GravityModel.compensate``.

Variants (scripts/curobo_robot.py): ``free`` (default) searches the URDF limits cut by the measured
hard stops of config/static_scene.yaml, minus 0.03 rad, and does not require the droop model's
"normal branch" (the folded, arm-swung-back branch is allowed: nothing is behind the robot);
``branch`` restores the §11 behaviour (normal branch only). The droop model is characterised on
the normal branch only.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hand_correction import require_whole

ROOT = Path(__file__).resolve().parents[1]
CUROBO_HOME = Path(os.environ.get("OPENARM_CUROBO_HOME", Path.home() / "Projects/Work/grasp-candidates/curobo"))
CUROBO_PY = Path(os.environ.get("OPENARM_CUROBO_PYTHON", CUROBO_HOME / ".venv" / "bin" / "python"))
WORKER = Path(__file__).resolve().parent / "curobo_worker.py"
ASSETS = Path(os.environ.get("OPENARM_DESCRIPTION_SHARE",
                             Path.home() / "Projects/Work/openarm_ros2/install/openarm_description/share"))
URDF = ROOT / "pipeline" / "model" / "openarm_v10_bimanual.urdf"


def robot_yml(arm: str, variant: str = "free") -> Path:
    """``free``: URDF limits + measured hard stops (default); ``branch``: also the normal-branch window."""
    return CUROBO_HOME / "robot" / f"openarm_{arm}_v10{'' if variant == 'branch' else '_free'}.yml"


def _stl_vertices(path: Path) -> np.ndarray:
    """Vertices of a binary or ASCII STL (no trimesh needed)."""
    b = path.read_bytes()
    if b[:5].lower() == b"solid" and b"facet" in b[:400]:
        v = [ln.split()[1:4] for ln in b.decode("latin-1").splitlines() if ln.strip().startswith("vertex")]
        return np.asarray(v, dtype=np.float64)
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].reshape(-1, 3).astype(np.float64)


_HEAD_CUBOIDS: Optional[List[Dict[str, Any]]] = None


def head_cuboids() -> List[Dict[str, Any]]:
    """Camera housing, faceplate and exposed stand from the V1 model, in the body frame."""
    global _HEAD_CUBOIDS
    if _HEAD_CUBOIDS is None:
        _HEAD_CUBOIDS = _head_cuboids()
    return [dict(c, dims=list(c["dims"]), pose=list(c["pose"])) for c in _HEAD_CUBOIDS]


def _head_cuboids() -> List[Dict[str, Any]]:
    import xml.etree.ElementTree as ET

    from .obstacles import rpy_to_R

    r = ET.parse(URDF).getroot()
    J = {j.find("child").get("link"): j for j in r.findall("joint")}
    out = []
    stand_parts = []
    for link in r.findall("link"):
        name = link.get("name")
        if name not in ("camera_head", "camera_faceplate", "camera_mount_stand"):
            continue
        T = np.eye(4)
        cur, chain = name, []
        while cur in J:
            j = J[cur]
            o = j.find("origin")
            Tj = np.eye(4)
            Tj[:3, :3] = rpy_to_R([float(v) for v in (o.get("rpy") or "0 0 0").split()])
            Tj[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
            chain.append(Tj)
            cur = j.find("parent").get("link")
        for Tj in reversed(chain):
            T = T @ Tj
        for col in link.findall("collision"):
            g = col.find("geometry")[0]
            fn = g.get("filename", "").replace("package://", "")
            sc = np.array([float(v) for v in (g.get("scale") or "1 1 1").split()])
            V = _stl_vertices(ASSETS / fn) * sc
            o = col.find("origin")
            Tc = np.eye(4)
            if o is not None:
                Tc[:3, :3] = rpy_to_R([float(v) for v in (o.get("rpy") or "0 0 0").split()])
                Tc[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
            Tl = T @ Tc
            if name == "camera_mount_stand":
                stand_parts.append(V @ Tl[:3, :3].T + Tl[:3, 3])
                continue
            lo, hi = V.min(0), V.max(0)
            c = Tl[:3, :3] @ ((lo + hi) / 2) + Tl[:3, 3]
            from .curobo_worker import R_to_quat_wxyz

            q = R_to_quat_wxyz(Tl[:3, :3])
            # Multiple solids can share a link. Each world obstacle needs a unique key.
            key = "jetson_orin_nano_super" if col.get("name") == "jetson_orin_nano_super_collision" else name
            out.append({"name": key, "dims": [float(v) for v in (hi - lo)], "pose": [*map(float, c), *map(float, q)]})
    if stand_parts:
        # The neck goes through the fixed torso. A full world box would hit the
        # robot's own base in every pose. Its highest fitted sphere ends at
        # 0.781494 m across both V1 arms. Leave the 2.5 mm activation band clear.
        vertices = np.vstack(stand_parts)
        lo, hi = vertices.min(0), vertices.max(0)
        lo[2] = max(lo[2], 0.785)
        if hi[2] <= lo[2]:
            raise ValueError("Camera stand lies below the V1 pedestal envelope")
        out.append({"name": "camera_mount_stand", "dims": (hi - lo).tolist(),
                    "pose": [*((lo + hi) / 2).tolist(), 1.0, 0.0, 0.0, 0.0]})
    return out


def voxel_cuboids(points_body: np.ndarray, *, table_top_z: float, voxel: float = 0.02,
                  min_points: int = 4, clearance: float = 0.008,
                  region=((0.10, 0.80), (-0.60, 0.60)), merge: bool = True) -> List[Dict[str, Any]]:
    """Occupied voxels of a body-frame cloud above the table, as cuRobo cuboids."""
    P = np.asarray(points_body, dtype=np.float64).reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    (x0, x1), (y0, y1) = region
    P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
          & (P[:, 2] > table_top_z + clearance) & (P[:, 2] < table_top_z + 0.6)]
    if len(P) == 0:
        return []
    key = np.floor(P / voxel).astype(np.int64)
    uniq, cnt = np.unique(key, axis=0, return_counts=True)
    occ = uniq[cnt >= min_points]
    if merge:
        return merge_voxels(occ, voxel)
    out = []
    for k in occ:
        c = (k + 0.5) * voxel
        out.append({"name": f"vox_{k[0]}_{k[1]}_{k[2]}", "dims": [voxel] * 3,
                    "pose": [float(c[0]), float(c[1]), float(c[2]), 1.0, 0.0, 0.0, 0.0]})
    return out


def merge_voxels(occ: np.ndarray, voxel: float) -> List[Dict[str, Any]]:
    """Occupied voxel indices (N x 3) -> axis-aligned cuboids covering EXACTLY the same cells.

    Greedy: runs along x, identical x-runs stacked along y, identical rectangles stacked along z. Every cuboid is a union of
    occupied cells and every occupied cell is in exactly one cuboid, so the collision world is the same
    solid; cuRobo just has fewer objects to load and test (set_world time scales with the count)."""
    occ = np.asarray(occ, dtype=np.int64).reshape(-1, 3)
    if len(occ) == 0:
        return []
    cells = {tuple(k) for k in occ.tolist()}
    # 1) x runs per (y, z)
    runs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for (y, z) in sorted({(k[1], k[2]) for k in cells}):
        xs = sorted(k[0] for k in cells if k[1] == y and k[2] == z)
        start = prev = xs[0]
        for x in xs[1:]:
            if x == prev + 1:
                prev = x
                continue
            runs.setdefault((y, z), []).append((start, prev))
            start = prev = x
        runs.setdefault((y, z), []).append((start, prev))
    # 2) stack identical runs along y -> rectangles per z layer
    rects: Dict[int, set] = {}
    used = set()
    for (y, z) in sorted(runs):
        for run in runs[(y, z)]:
            if (y, z, run) in used:
                continue
            y1 = y
            while run in runs.get((y1 + 1, z), []) and (y1 + 1, z, run) not in used:
                y1 += 1
                used.add((y1, z, run))
            used.add((y, z, run))
            rects.setdefault(z, set()).add((run[0], run[1], y, y1))
    # 3) stack identical rectangles along z
    out = []
    done = set()
    for z in sorted(rects):
        for rc in sorted(rects[z]):
            if (z, rc) in done:
                continue
            z1 = z
            while rc in rects.get(z1 + 1, set()) and (z1 + 1, rc) not in done:
                z1 += 1
                done.add((z1, rc))
            done.add((z, rc))
            x0, x1, y0, y1 = rc
            lo = np.array([x0, y0, z], dtype=np.float64) * voxel
            hi = (np.array([x1, y1, z1], dtype=np.float64) + 1.0) * voxel
            c = (lo + hi) / 2.0
            out.append({"name": f"vox_{x0}_{x1}_{y0}_{y1}_{z}_{z1}", "dims": [float(v) for v in hi - lo],
                        "pose": [float(c[0]), float(c[1]), float(c[2]), 1.0, 0.0, 0.0, 0.0]})
    return out


@dataclass
class ReachResult:
    n: int
    ik_free: np.ndarray            # bool: kinematically reachable (self-collision only)
    ik_world: np.ndarray           # bool: reachable with the world (table, head, scene voxels)
    q_cmd: List[Optional[np.ndarray]]   # droop-compensated command, None when rejected
    residual_mm: np.ndarray        # settled-pose residual (+1 mm per degree)
    settled_collision_free: np.ndarray  # bool
    reason: List[str]
    timing_ms: Dict[str, float] = field(default_factory=dict)
    flipped: Optional[np.ndarray] = None  # bool: the 180-deg jaw twin was the reachable one (symmetric=True)
    solver: Optional[List[str]] = None    # BranchFirstReach: "branch" or "free" per pose ("" when infeasible)
    branch: Optional[List[str]] = None    # BranchFirstReach: "normal" / "folded" (droop.is_normal_branch), "" infeasible

    @property
    def compensated(self) -> np.ndarray:
        return np.array([q is not None for q in self.q_cmd])

    @property
    def feasible(self) -> np.ndarray:
        return self.compensated & self.settled_collision_free


class CuroboReach:
    def __init__(self, arm: str = "left", *, variant: str = "free", batch: int = 64, seeds: int = 32,
                 activation: float = 0.0025,
                 startup_timeout_s: float = 900.0):
        if not CUROBO_PY.exists():
            raise FileNotFoundError(f"cuRobo venv not found at {CUROBO_PY}; see docs/GRASP_POSE_TEST_REPORT.md §11")
        yml = robot_yml(arm, variant)
        if not yml.exists():
            raise FileNotFoundError(f"{yml} missing: run python3 scripts/curobo_robot.py --arm {arm}")
        require_whole(curobo=CUROBO_HOME)       # cuRobo's own copy of the arm must be the one the guard knows
        self.arm = arm
        self.variant = variant
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")}
        env.setdefault("TMPDIR", str(CUROBO_HOME.parent / "tmp"))
        self._proc = subprocess.Popen([str(CUROBO_PY), "-I", str(WORKER)], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=sys.stderr, cwd=str(CUROBO_HOME), env=env)
        self._lock = threading.Lock()
        cap = os.environ.get("OPENARM_CUROBO_VRAM_MIB")      # shared-GPU budget for the worker's torch allocations
        self._send({"robot": str(yml), "batch": batch, "seeds": seeds, "activation": activation,
                    "vram_cap_mib": float(cap) if cap else 0.0})
        box: Dict[str, Any] = {}

        def _w() -> None:
            try:
                box["h"] = self._recv_header()
            except Exception as e:  # noqa: BLE001
                box["e"] = e

        t = threading.Thread(target=_w, daemon=True)
        t.start()
        t.join(startup_timeout_s)
        h = box.get("h") or {}
        if t.is_alive() or "e" in box or not h.get("ok"):
            self.close()
            raise RuntimeError(f"cuRobo worker failed to start: {box.get('e') or h.get('error') or 'timeout'}")
        self.joint_names = h["joint_names"]
        self.peak_mib = float(h.get("peak_mib", float("nan")))
        self.dof = len(self.joint_names)
        self.last_ms = 0.0
        # re-solve world-IK failures without the world, only to say "unreachable" vs "in collision"
        self.label_failures = True

    # -- framing ---------------------------------------------------------------
    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            c = self._proc.stdout.read(n - len(buf))
            if not c:
                raise EOFError(f"cuRobo worker closed (exit {self._proc.poll()})")
            buf.extend(c)
        return bytes(buf)

    def _recv_header(self) -> Dict[str, Any]:
        (n,) = struct.unpack("<I", self._recv_exact(4))
        return json.loads(self._recv_exact(n).decode("utf-8"))

    def _send(self, header: Dict[str, Any], payload: bytes = b"") -> None:
        hb = json.dumps(header).encode("utf-8")
        self._proc.stdin.write(struct.pack("<I", len(hb)) + hb + payload)
        self._proc.stdin.flush()

    def _call(self, header: Dict[str, Any], payload: bytes = b"") -> Dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("cuRobo worker is not running")
        self._send(header, payload)
        h = self._recv_header()
        if not h.get("ok"):
            raise RuntimeError(f"cuRobo {header.get('cmd')} failed: {h.get('error')}")
        return h

    def close(self) -> None:
        p, self._proc = getattr(self, "_proc", None), None
        if p is None:
            return
        try:
            if p.poll() is None:
                hb = json.dumps({"cmd": "quit"}).encode("utf-8")
                p.stdin.write(struct.pack("<I", len(hb)) + hb)
                p.stdin.flush()
            p.wait(timeout=20)
        except Exception:  # noqa: BLE001
            p.kill()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # -- commands --------------------------------------------------------------
    def set_world(self, *, table_top_z: float, points_body: Optional[np.ndarray] = None,
                  exclude_points: Optional[np.ndarray] = None, exclude_radius: float = 0.02,
                  table: Optional[Dict[str, float]] = None, head: bool = True, voxel: float = 0.02,
                  extra_cuboids: Optional[List[Dict[str, Any]]] = None,
                  solvers: Optional[Sequence[str]] = None) -> Dict[str, int]:
        """Table cuboid (top at ``table_top_z``), camera head boxes, scene voxels minus the target,
        and ``extra_cuboids`` (exact solids such as a box's walls; ``{"name", "dims", "pose"}``)."""
        from .table_guard import desk_table

        t = {k: float(v) for k, v in desk_table().items() if k in ("x_near", "x_far", "y_min", "y_max", "thickness")}
        t.update(table or {})
        cub = [{"name": "table", "dims": [t["x_far"] - t["x_near"], t["y_max"] - t["y_min"], t["thickness"]],
                "pose": [(t["x_near"] + t["x_far"]) / 2, (t["y_min"] + t["y_max"]) / 2,
                         table_top_z - t["thickness"] / 2, 1.0, 0.0, 0.0, 0.0]}]
        n_head = 0
        if head:
            hc = head_cuboids()
            cub += hc
            n_head = len(hc)
        n_vox = 0
        if points_body is not None and len(points_body):
            P = np.asarray(points_body, dtype=np.float64).reshape(-1, 3)
            if exclude_points is not None and len(exclude_points):
                from .near_points import within

                P = P[~within(exclude_points, P, exclude_radius)]
            vc = voxel_cuboids(P, table_top_z=table_top_z, voxel=voxel)
            cub += vc
            n_vox = len(vc)
        extra = list(extra_cuboids or [])
        cub += extra
        # solvers left out are updated lazily in the worker, before their next use
        self._call({"cmd": "world", "cuboids": cub, "meshes": [], **({"solvers": list(solvers)} if solvers else {})})
        self.world_info = {"table": 1, "head_boxes": n_head, "scene_voxels": n_vox, "voxel_m": voxel,
                           "table_top_z": table_top_z, "extra_cuboids": len(extra)}
        return self.world_info

    def ik(self, T: np.ndarray, *, world: bool = True, seeds: Optional[np.ndarray] = None):
        T = np.asarray(T, dtype=np.float32).reshape(-1, 4, 4)
        n = len(T)
        if n == 0:
            return np.zeros((0, self.dof)), np.zeros(0, bool), np.zeros(0), np.zeros(0)
        payload = T.tobytes()
        if seeds is not None:
            payload += np.asarray(seeds, dtype=np.float32).reshape(n, self.dof).tobytes()
        with self._lock:
            h = self._call({"cmd": "ik", "n": n, "world": bool(world), "seeds": seeds is not None}, payload)
            q = np.frombuffer(self._recv_exact(n * self.dof * 4), np.float32).reshape(n, self.dof).astype(np.float64)
            ok = np.frombuffer(self._recv_exact(n), np.uint8).astype(bool)
            pe = np.frombuffer(self._recv_exact(n * 4), np.float32).astype(np.float64)
            re_ = np.frombuffer(self._recv_exact(n * 4), np.float32).astype(np.float64)
        self.last_ms = float(h["ms"])
        self.peak_mib = max(self.peak_mib, float(h.get("peak_mib", 0.0)))
        return q, ok, pe, re_

    def collide(self, q: np.ndarray, finger_q: Optional[float] = None):
        """(scene, self) distance per configuration, > 0 = penetration. ``finger_q``: the fingers welded
        there instead of the solver's open weld (e.g. 0.002, closed, for a push)."""
        q = np.asarray(q, dtype=np.float32).reshape(-1, self.dof)
        n = len(q)
        with self._lock:
            self._call({"cmd": "collide", "n": n, **({} if finger_q is None else {"finger_q": float(finger_q)})},
                       q.tobytes())
            sd = np.frombuffer(self._recv_exact(n * 4), np.float32).astype(np.float64)
            cd = np.frombuffer(self._recv_exact(n * 4), np.float32).astype(np.float64)
        return sd, cd

    def fk(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float32).reshape(-1, self.dof)
        with self._lock:
            self._call({"cmd": "fk", "n": len(q)}, q.tobytes())
            return np.frombuffer(self._recv_exact(len(q) * 64), np.float32).reshape(-1, 4, 4).astype(np.float64)

    def plan_grasp(self, q_start: Sequence[float], G: np.ndarray, *, approach: float = 0.08,
                   lift: float = 0.08, goalset: int = 8) -> Dict[str, Any]:
        """Home -> pre-grasp (``approach`` back along the tool's +Z) -> grasp -> lift (+Z body)."""
        G = np.asarray(G, dtype=np.float32).reshape(-1, 4, 4)
        n = len(G)
        if n == 0 or n > goalset:
            raise ValueError(f"plan_grasp: 1..{goalset} grasps, got {n}")
        # one goalset size for every call: the planner (and its CUDA graphs) is built once
        G = np.concatenate([G, np.repeat(G[-1:], goalset - n, axis=0)])
        q0 = np.asarray(q_start, dtype=np.float32).reshape(self.dof)
        with self._lock:
            h = self._call({"cmd": "plan_grasp", "k": len(G), "approach": approach, "lift": lift},
                           q0.tobytes() + G.tobytes())
        self.peak_mib = max(self.peak_mib, float(h.get("peak_mib", 0.0)))
        if h.get("goalset_index") is not None:
            h["goalset_index"] = min(int(h["goalset_index"]), n - 1)
        return h

    # -- place planning (attached object) ---------------------------------------
    def attach(self, q: Sequence[float], dims: Sequence[float], T_obj_tcp: np.ndarray, spheres: int = 48,
               finger_q: Optional[float] = None) -> Dict[str, Any]:
        """Carry a cuboid ``dims`` held at ``T_obj_tcp`` (object pose in the TCP frame), fixed to the TCP.

        ``finger_q``: each finger's position when closed on it (metres, 0..0.044); the place planner's
        fingers are moved there from the open weld. None keeps them open (conservative)."""
        q0 = np.asarray(q, dtype=np.float32).reshape(self.dof)
        T = np.asarray(T_obj_tcp, dtype=np.float32).reshape(4, 4)
        with self._lock:
            return self._call({"cmd": "attach", "dims": [float(v) for v in dims], "spheres": int(spheres),
                               **({} if finger_q is None else {"finger_q": float(finger_q)})},
                              q0.tobytes() + T.tobytes())

    def detach(self) -> Dict[str, Any]:
        with self._lock:
            return self._call({"cmd": "detach"})

    def plan_pose(self, q_start: Sequence[float], T_goal: np.ndarray, attempts: int = 10) -> Dict[str, Any]:
        """Collision-free plan to one TCP pose, with whatever is attached. Planning only."""
        q0 = np.asarray(q_start, dtype=np.float32).reshape(self.dof)
        G = np.asarray(T_goal, dtype=np.float32).reshape(4, 4)
        with self._lock:
            return self._call({"cmd": "plan_pose", "attempts": int(attempts)}, q0.tobytes() + G.tobytes())

    def plan_cspace(self, q_start: Sequence[float], q_goal: Sequence[float], attempts: int = 10) -> Dict[str, Any]:
        q0 = np.asarray(q_start, dtype=np.float32).reshape(self.dof)
        qg = np.asarray(q_goal, dtype=np.float32).reshape(self.dof)
        with self._lock:
            return self._call({"cmd": "plan_cspace", "attempts": int(attempts)}, q0.tobytes() + qg.tobytes())

    def plan_waypoints(self, q_start: Sequence[float], poses: Sequence[np.ndarray], attempts: int = 10) -> Dict[str, Any]:
        """One trajectory through ordered TCP poses (cuRobo ``plan_pose_waypoints``), world unchanged."""
        q0 = np.asarray(q_start, dtype=np.float32).reshape(self.dof)
        W = np.asarray(poses, dtype=np.float32).reshape(-1, 4, 4)
        with self._lock:
            return self._call({"cmd": "plan_waypoints", "n": int(len(W)), "attempts": int(attempts)},
                              q0.tobytes() + W.tobytes())

    # -- reach with droop ------------------------------------------------------
    def reach(self, T_des: Sequence[np.ndarray], gm: Any, *, max_iters: int = 6, tol_m: float = 5e-4,
              accept_mm: float = 5.0, min_margin_rad: Optional[float] = None,
              normal_branch: Optional[bool] = None, symmetric: bool = False) -> ReachResult:
        """Batched ``GravityModel.compensate(T, orient=True)`` on cuRobo IK, plus collision.

        ``symmetric``: the OpenArm parallel jaw is symmetric, so a grasp and its twin turned 180 deg
        about the approach axis are the same grasp, but a different J7 (+-88 deg). Each pose is tried
        both ways; the original is kept when it is feasible, else the twin (``flipped``)."""
        if symmetric:
            T = np.asarray(T_des, dtype=np.float64).reshape(-1, 4, 4)
            n = len(T)
            Rz = np.diag([-1.0, -1.0, 1.0, 1.0])
            both = self.reach(np.concatenate([T, T @ Rz]), gm, max_iters=max_iters, tol_m=tol_m, accept_mm=accept_mm,
                              min_margin_rad=min_margin_rad, normal_branch=normal_branch, symmetric=False)
            pick = [i if (both.feasible[i] or not both.feasible[i + n]) else i + n for i in range(n)]
            return ReachResult(n, both.ik_free[:n] | both.ik_free[n:], both.ik_world[:n] | both.ik_world[n:],
                               [both.q_cmd[j] for j in pick], both.residual_mm[pick], both.settled_collision_free[pick],
                               [both.reason[j] for j in pick], both.timing_ms, np.array([j >= n for j in pick]))
        from .droop import MIN_JOINT_MARGIN_RAD, _rotvec, is_normal_branch

        min_margin = MIN_JOINT_MARGIN_RAD if min_margin_rad is None else min_margin_rad
        T = np.asarray(T_des, dtype=np.float64).reshape(-1, 4, 4)
        n = len(T)
        tm: Dict[str, float] = {}
        t0 = time.perf_counter()
        q, ok_w, _, _ = self.ik(T, world=True)
        tm["ik_world_ms"] = self.last_ms
        # the world-free solve only labels a failure ("unreachable" vs "in collision"): a pose the
        # world-aware IK solves is kinematically reachable, so only the failures are re-solved
        ok_free = ok_w.copy()
        miss = np.nonzero(~ok_w)[0]
        tm["ik_free_ms"] = 0.0
        if len(miss) and self.label_failures:
            _, okf, _, _ = self.ik(T[miss], world=False)
            ok_free[miss] = okf
            tm["ik_free_ms"] = self.last_ms
        model = gm.model
        best_q = [None] * n
        best_res = np.full(n, np.inf)
        active = ok_w.copy()
        cur = q.copy()
        tm["droop_ik_ms"] = 0.0
        tm["droop_model_ms"] = 0.0
        for _ in range(max_iters):
            idx = np.nonzero(active)[0]
            if len(idx) == 0:
                break
            ta = time.perf_counter()
            aims = []
            for i in idx:
                qi = cur[i]
                pred = gm.predict(qi)
                Tq = model.rigid.tcp_pose(qi)          # the command as cuRobo sees it
                settled = Tq[:3, 3] + pred.tcp_error
                R_set = model.tcp_pose(qi - pred.dq)[:3, :3]
                res = float(np.linalg.norm(settled - T[i][:3, 3]) * 1000.0)
                res += math.degrees(float(np.linalg.norm(_rotvec(T[i][:3, :3] @ R_set.T))))
                if res < best_res[i]:
                    best_res[i], best_q[i] = res, qi.copy()
                Ta = T[i].copy()
                Ta[:3, 3] = T[i][:3, 3] - pred.tcp_error
                Ta[:3, :3] = (R_set @ Tq[:3, :3].T).T @ T[i][:3, :3]
                aims.append(Ta)
                if res <= tol_m * 1000.0:
                    active[i] = False
            tm["droop_model_ms"] += (time.perf_counter() - ta) * 1e3
            idx2 = [i for i in idx if active[i]]
            if not idx2:
                break
            A = np.stack([aims[list(idx).index(i)] for i in idx2])
            qn, okn, _, _ = self.ik(A, world=True, seeds=cur[idx2])
            tm["droop_ik_ms"] += self.last_ms
            for j, i in enumerate(idx2):
                if okn[j]:
                    cur[i] = qn[j]
                else:
                    active[i] = False
        q_cmd: List[Optional[np.ndarray]] = [None] * n
        reason = [""] * n
        settled_q = np.zeros((n, self.dof))
        for i in range(n):
            if not ok_w[i] and not self.label_failures:
                reason[i] = "no IK with the world (unreachable or in collision; not labelled)"
                continue
            if not ok_free[i]:
                reason[i] = "unreachable (no IK even without the world)"
                continue
            if not ok_w[i]:
                reason[i] = "in collision at the target (IK with the world fails)"
                continue
            qi = best_q[i]
            if qi is None or best_res[i] > max(accept_mm, tol_m * 1000.0):
                reason[i] = f"droop not compensable (best residual {best_res[i]:.1f} mm+deg)"
                continue
            if (self.variant == "branch" if normal_branch is None else normal_branch) and not is_normal_branch(qi, model.arm):
                reason[i] = "off the normal branch"
                continue
            if gm.joint_margin(qi) < min_margin:
                reason[i] = f"within {min_margin:.2f} rad of a joint stop"
                continue
            q_cmd[i] = qi
            settled_q[i] = gm.resting_links(qi)
        free = np.zeros(n, bool)
        idx = [i for i in range(n) if q_cmd[i] is not None]
        if idx:
            ta = time.perf_counter()
            sd, cd = self.collide(settled_q[idx])
            if model.correction is not None:
                # cuRobo knows B's constant origins. Test the other two
                # bends as link configurations, never as controller angles.
                for fit in model.correction.fits[1:]:
                    alt = [model.link_joints(q_cmd[i] - gm.predict(q_cmd[i]).dq, fit) for i in idx]
                    world, robot = self.collide(np.asarray(alt))
                    sd, cd = np.maximum(sd, world), np.maximum(cd, robot)
            tm["collide_ms"] = (time.perf_counter() - ta) * 1e3
            for j, i in enumerate(idx):
                free[i] = bool(sd[j] <= 0.0 and cd[j] <= 0.0)
                if not free[i]:
                    reason[i] = f"settled pose collides (scene {sd[j] * 1e3:.1f} mm, self {cd[j] * 1e3:.1f} mm)"
        tm["total_ms"] = (time.perf_counter() - t0) * 1e3
        return ReachResult(n, ok_free, ok_w, q_cmd, best_res, free, reason, tm)


class BranchFirstReach:
    """Reach and plan on the normal branch first; the folded branch only as a labelled fallback.

    Two cuRobo solvers for one arm: ``branch`` (normal-branch window, the configurations the droop
    model is characterised on) and ``free`` (URDF limits + measured stops, arm may swing back). Every
    pose is tried on ``branch``; only the ones it cannot do go to ``free``. Results carry ``solver``
    and ``branch`` labels; plans run on the solver that produced the command, so a branch-solver
    plan cannot end on the folded branch. Costs one extra solver (~1.2 GB VRAM).
    """

    def __init__(self, arm: str = "left", *, allow_folded: bool = True, **kw: Any):
        """``allow_folded=False``: normal branch only (no free solver is loaded; nothing falls back)."""
        self.arm = arm
        self.allow_folded = allow_folded
        self.normal = CuroboReach(arm, variant="branch", **kw)
        self.free = None
        if allow_folded:
            try:
                self.free = CuroboReach(arm, variant="free", **kw)
            except Exception:
                self.normal.close()
                raise
        self.joint_names = self.normal.joint_names

    def set_world(self, **kw: Any) -> Dict[str, int]:
        if self.free is not None:
            self.free.set_world(**kw)
        return self.normal.set_world(**kw)

    def solver_for(self, name: str) -> CuroboReach:
        if name != "branch" and self.free is None:
            raise ValueError("folded-branch solver not loaded (allow_folded=False)")
        return self.normal if name == "branch" else self.free

    def fk(self, q: np.ndarray) -> np.ndarray:
        return self.normal.fk(q)

    def collide(self, q: np.ndarray, finger_q: Optional[float] = None):
        return (self.free or self.normal).collide(q, finger_q)

    def reach(self, T_des: Sequence[np.ndarray], gm: Any, *, symmetric: bool = True, **kw: Any) -> ReachResult:
        from .droop import is_normal_branch

        T = np.asarray(T_des, dtype=np.float64).reshape(-1, 4, 4)
        n = len(T)
        t0 = time.perf_counter()
        rb = self.normal.reach(T, gm, symmetric=symmetric, normal_branch=True, **kw)
        res = ReachResult(n, rb.ik_free.copy(), rb.ik_world.copy(), list(rb.q_cmd), rb.residual_mm.copy(),
                          rb.settled_collision_free.copy(), list(rb.reason), {"branch": rb.timing_ms},
                          None if rb.flipped is None else rb.flipped.copy(),
                          ["branch" if f else "" for f in rb.feasible], ["" for _ in range(n)])
        todo = [i for i in range(n) if not rb.feasible[i]] if self.free is not None else []
        if todo:
            rf = self.free.reach(T[todo], gm, symmetric=symmetric, normal_branch=False, **kw)
            res.timing_ms["free"] = rf.timing_ms
            for j, i in enumerate(todo):
                res.ik_free[i] |= rf.ik_free[j]
                res.ik_world[i] |= rf.ik_world[j]
                if rf.feasible[j]:
                    res.q_cmd[i], res.residual_mm[i] = rf.q_cmd[j], rf.residual_mm[j]
                    res.settled_collision_free[i], res.reason[i] = True, ""
                    res.solver[i] = "free"
                    if res.flipped is not None and rf.flipped is not None:
                        res.flipped[i] = rf.flipped[j]
                elif res.q_cmd[i] is None and rf.q_cmd[j] is not None:
                    res.reason[i] = rf.reason[j]
        for i in range(n):
            if res.solver[i]:
                res.branch[i] = "normal" if is_normal_branch(res.q_cmd[i], self.arm) else "folded"
        res.timing_ms["total_ms"] = (time.perf_counter() - t0) * 1e3
        return res

    def plan_grasp(self, q_start: Sequence[float], G: np.ndarray, *, solver: str = "branch", **kw: Any) -> Dict[str, Any]:
        return self.solver_for(solver).plan_grasp(q_start, G, **kw)

    # place planning runs on the normal-branch solver: the droop model is characterised there
    def attach(self, *a: Any, **kw: Any) -> Dict[str, Any]:
        return self.normal.attach(*a, **kw)

    def detach(self) -> Dict[str, Any]:
        return self.normal.detach()

    def plan_pose(self, *a: Any, **kw: Any) -> Dict[str, Any]:
        return self.normal.plan_pose(*a, **kw)

    def plan_cspace(self, *a: Any, **kw: Any) -> Dict[str, Any]:
        return self.normal.plan_cspace(*a, **kw)

    def plan_waypoints(self, *a: Any, **kw: Any) -> Dict[str, Any]:
        return self.normal.plan_waypoints(*a, **kw)

    @property
    def peak_mib(self) -> float:
        return float(max(self.normal.peak_mib, self.free.peak_mib if self.free is not None else 0.0))

    def close(self) -> None:
        for r in (self.normal, getattr(self, "free", None)):
            if r is not None:
                r.close()
