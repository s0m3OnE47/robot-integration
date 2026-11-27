#!/usr/bin/env python3
"""cuRobo (NVlabs/curobo, Apache-2.0) IK / collision / grasp-planning worker for one OpenArm arm.

Runs in the cuRobo venv outside this repo (default ~/Projects/Work/grasp-candidates/curobo/.venv,
python 3.10, torch 2.11+cu128, nvidia-curobo from source; kernels JIT through Warp, no nvcc build).
``pipeline.curobo_reach.CuroboReach`` starts it and talks over stdin/stdout with the
pipeline/ffs_worker.py framing. Planning only: nothing here talks to the robot.

  {"cmd": "world", "cuboids": [{"name", "dims": [3], "pose": [x,y,z,qw,qx,qy,qz]}],
                   "meshes": [{"name", "file", "pose": [7]}]}              -> {"ok", "n"}
  {"cmd": "ik", "n": N, "world": true, "seeds": bool}
       + f32 N x 4 x 4 TCP poses (body frame) [+ f32 N x 7 seeds]          -> {"ok", "ms"}
       + f32 N x 7 q, u8 N success, f32 N pos_err_m, f32 N rot_err
  {"cmd": "collide", "n": N} + f32 N x 7 q                                -> {"ok", "ms"}
       + f32 N scene_distance (>0 = penetration), f32 N self_distance
  {"cmd": "plan_grasp", "k": K, "approach": 0.08, "lift": 0.08}
       + f32 7 q_start + f32 K x 4 x 4 grasp goalset                       -> {"ok", "success",
         "approach_success", "grasp_success", "lift_success", "goalset_index", "ms", "status",
         "n_waypoints", "q_end": [7]}
  {"cmd": "fk", "n": N} + f32 N x 7                                       -> {"ok"} + f32 N x 4 x 4
  Place planning (a second planner whose robot has an ``attached_object`` link on the TCP):
  {"cmd": "attach", "dims": [3], "finger_q": m} + f32 7 q + f32 4 x 4 object pose in the TCP frame
                                                                           -> {"ok", "spheres", "sphere_bbox_tcp"}
  {"cmd": "detach"}                                                        -> {"ok"}
  {"cmd": "plan_pose"} + f32 7 q_start + f32 4 x 4 goal TCP pose            -> {"ok", "success", "status",
         "ms", "traj": {"q", "dt", "n_full"}, "q_end"}
  {"cmd": "plan_cspace"} + f32 7 q_start + f32 7 q_goal                     -> same as plan_pose
  {"cmd": "plan_waypoints", "n": K} + f32 7 q_start + f32 K x 4 x 4 ordered TCP poses
                                                                           -> same as plan_pose
  {"cmd": "quit"}
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffs_worker import _read_exact, read_msg, write_msg  # noqa: E402


def R_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    q = np.empty(4)
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        q[:] = 0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[i, i] - R[j, j] - R[k, k]))
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Runner:
    def __init__(self, robot_yml: str, batch: int, seeds: int, activation: float):
        import torch
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

        self.torch = torch
        self.robot = robot_yml
        self.batch = batch
        cache = {"cuboid": 1024, "mesh": 4}
        # a scene_model must be given for the scene collision checker to exist; the stock
        # collision_test.yml is replaced by update_world() right after
        common = dict(robot=robot_yml, num_seeds=seeds, max_batch_size=batch, collision_cache=cache,
                      scene_model="collision_test.yml",
                      self_collision_check=True, optimizer_collision_activation_distance=activation)
        # two solvers: kinematic reach (self-collision only) and reach with the world
        self.ik_free = InverseKinematics(InverseKinematicsCfg.create(**common))
        self.ik_world = InverseKinematics(InverseKinematicsCfg.create(**common))
        self.link = self.ik_world.tool_frames[0]
        self.joint_names = list(self.ik_world.joint_names)
        self.dof = len(self.joint_names)
        self.checker = None
        self.planner = None
        self.scene = None
        self.cache = cache
        self.activation = activation
        from curobo.scene import Scene

        self.ik_free.update_world(Scene())
        self.ik_world.update_world(Scene())

    # -- helpers ---------------------------------------------------------------
    def _pose(self, T: np.ndarray):
        from curobo.types import Pose

        torch = self.torch
        pos = torch.tensor(T[:, :3, 3], dtype=torch.float32, device="cuda")
        quat = torch.tensor(np.stack([R_to_quat_wxyz(t[:3, :3]) for t in T]), dtype=torch.float32, device="cuda")
        return Pose(position=pos, quaternion=quat)

    def world(self, cuboids, meshes, solvers=None):
        """Replace the world. ``solvers``: which to update now ("ik", "checker", "grasp", "place"; None = all).
        A solver left out is marked stale and updated before its next use, so none ever plans in an old world."""
        from curobo.scene import Cuboid, Mesh, Scene

        cub = [Cuboid(name=c["name"], dims=[float(v) for v in c["dims"]], pose=[float(v) for v in c["pose"]])
               for c in cuboids]
        msh = [Mesh(name=m["name"], file_path=m["file"], pose=[float(v) for v in m["pose"]]) for m in meshes]
        self.scene = Scene(cuboid=cub, mesh=msh)
        self.world_version = getattr(self, "world_version", 0) + 1
        self.stale = set(("ik", "checker", "grasp", "place"))
        self.sync(set(solvers) if solvers else None)
        return len(cub) + len(msh)

    def sync(self, which=None):
        """Bring the named solvers (default: all stale ones) up to the current world."""
        stale = getattr(self, "stale", set())
        todo = stale if which is None else (stale & set(which))
        if self.scene is None:
            return
        for name in sorted(todo):
            obj = {"ik": self.ik_world, "checker": self.checker, "grasp": self.planner,
                   "place": getattr(self, "place_planner", None)}[name]
            if obj is not None and hasattr(obj, "update_world"):
                obj.update_world(self.scene)
            stale.discard(name)
        self.stale = stale

    def ik(self, T: np.ndarray, world: bool, seeds=None):
        from curobo.types import GoalToolPose

        torch = self.torch
        if world:
            self.sync({"ik"})
        solver = self.ik_world if world else self.ik_free
        n = len(T)
        q = np.zeros((n, self.dof), np.float32)
        ok = np.zeros(n, np.uint8)
        pe = np.full(n, np.nan, np.float32)
        re = np.full(n, np.nan, np.float32)
        for a in range(0, n, self.batch):
            b = min(n, a + self.batch)
            idx = list(range(a, b)) + [b - 1] * (self.batch - (b - a))  # pad: one CUDA graph shape
            goal = GoalToolPose.from_poses({self.link: self._pose(T[idx])}, num_goalset=1)
            kw = {}
            if seeds is not None:
                kw["seed_config"] = torch.tensor(seeds[idx], dtype=torch.float32, device="cuda").reshape(
                    self.batch, 1, self.dof)
            r = solver.solve_pose(goal, **kw)
            m = b - a
            q[a:b] = r.js_solution.position.detach().reshape(self.batch, -1)[:m, :self.dof].cpu().numpy()
            ok[a:b] = r.success.detach().reshape(self.batch, -1)[:m, 0].cpu().numpy().astype(np.uint8)
            pe[a:b] = r.position_error.detach().reshape(self.batch, -1)[:m, 0].cpu().numpy()
            re[a:b] = r.rotation_error.detach().reshape(self.batch, -1)[:m, 0].cpu().numpy()
        return q, ok, pe, re

    def collide(self, q: np.ndarray, finger_q=None):
        torch = self.torch
        if finger_q is not None:
            return self._collide_fingers(q, float(finger_q))
        if self.checker is None:
            import yaml
            from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg

            cfg = RobotCollisionCheckerCfg.load_from_config(
                robot_config=dict(yaml.safe_load(Path(self.robot).read_text())),  # a path is looked up in cuRobo's own configs
                scene_model="collision_test.yml", collision_activation_distance=0.0,
                n_cuboids=self.cache["cuboid"], n_meshes=self.cache["mesh"])
            self.checker = RobotCollisionChecker(cfg)
            if self.scene is not None:
                self.checker.update_world(self.scene)
                getattr(self, "stale", set()).discard("checker")
        self.sync({"checker"})
        qs = torch.tensor(q, dtype=torch.float32, device="cuda").reshape(-1, 1, self.dof)
        sd, cd = self.checker.get_scene_self_collision_distance_from_joints(qs)
        return (sd.detach().reshape(len(q), -1).max(1).values.cpu().numpy().astype(np.float32),
                cd.detach().reshape(len(q), -1).max(1).values.cpu().numpy().astype(np.float32))

    def _collide_fingers(self, q: np.ndarray, finger_q: float):
        """Scene/self distance with the fingers welded at ``finger_q`` (e.g. closed, for a push)."""
        torch = self.torch
        cache = getattr(self, "_finger_checkers", None)
        if cache is None:
            cache = self._finger_checkers = {}
        key = round(finger_q, 4)
        if key not in cache:
            from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg

            d = finger_robot_dict(self.robot, finger_q)
            cfg = RobotCollisionCheckerCfg.load_from_config(
                robot_config=dict(d), scene_model="collision_test.yml", collision_activation_distance=0.0,
                n_cuboids=self.cache["cuboid"], n_meshes=self.cache["mesh"])
            cache[key] = [RobotCollisionChecker(cfg), -1]
        chk, ver = cache[key]
        if self.scene is not None and ver != getattr(self, "world_version", 0):
            chk.update_world(self.scene)
            cache[key][1] = getattr(self, "world_version", 0)
        qs = torch.tensor(q, dtype=torch.float32, device="cuda").reshape(-1, 1, self.dof)
        sd, cd = chk.get_scene_self_collision_distance_from_joints(qs)
        return (sd.detach().reshape(len(q), -1).max(1).values.cpu().numpy().astype(np.float32),
                cd.detach().reshape(len(q), -1).max(1).values.cpu().numpy().astype(np.float32))

    def fk(self, q: np.ndarray) -> np.ndarray:
        from curobo.types import JointState

        torch = self.torch
        st = JointState.from_position(torch.tensor(q, dtype=torch.float32, device="cuda"), joint_names=self.joint_names)
        ks = self.ik_free.compute_kinematics(st)
        tp = ks.tool_poses
        pos = tp.position.reshape(len(q), -1, 3)[:, 0].cpu().numpy()
        quat = tp.quaternion.reshape(len(q), -1, 4)[:, 0].cpu().numpy()
        out = np.tile(np.eye(4, dtype=np.float32), (len(q), 1, 1))
        for i in range(len(q)):
            out[i, :3, :3] = quat_wxyz_to_R(quat[i])
            out[i, :3, 3] = pos[i]
        return out

    def plan_grasp(self, q0: np.ndarray, G: np.ndarray, approach: float, lift: float, max_points: int = 200):
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import GoalToolPose, JointState

        torch = self.torch
        k = len(G)
        if self.planner is None or getattr(self, "_planner_goalset", 0) != k:
            if self.planner is not None:
                self.planner.destroy()
            cfg = MotionPlannerCfg.create(robot=self.robot, collision_cache=self.cache, max_goalset=k,
                                          scene_model="collision_test.yml",
                                          interpolation_dt=0.05, interpolation_buffer_size=1000)
            self.planner = MotionPlanner(cfg)
            if self.scene is not None:
                self.planner.update_world(self.scene)
            self._planner_goalset = k
            self.planner.warmup(enable_graph=True, num_warmup_iterations=3)
            getattr(self, "stale", set()).discard("grasp")
        self.sync({"grasp"})
        pose = self._pose(G)  # flat [k, 3/4]: from_poses splits it into batch 1 x goalset k
        goal = GoalToolPose.from_poses({self.link: pose}, num_goalset=k)
        start = JointState.from_position(torch.tensor(q0[None], dtype=torch.float32, device="cuda"),
                                          joint_names=self.joint_names)
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = self.planner.plan_grasp(goal, start, grasp_approach_axis="z", grasp_approach_offset=-float(approach),
                                    grasp_approach_in_tool_frame=True, grasp_lift_axis="z",
                                    grasp_lift_offset=float(lift), grasp_lift_in_tool_frame=False,
                                    disable_collision_links=[])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1e3

        def flag(x):
            return bool(x.reshape(-1)[0].item()) if x is not None else False

        out = {"success": flag(r.success), "approach_success": flag(r.approach_success),
               "grasp_success": flag(r.grasp_success), "lift_success": flag(r.lift_success),
               "goalset_index": None if r.goalset_index is None else int(r.goalset_index.reshape(-1)[0].item()),
               "ms": ms, "status": str(r.status), "n_waypoints": 0, "q_end": None}
        # every planned phase as a joint path (the interpolation buffer is padded past the last
        # step: trimmed with *_interpolated_last_tstep), at most ``max_points`` per phase, end kept
        out["traj"], out["dt"] = {}, 0.05
        n_total, q_end = 0, None
        for phase in ("approach", "grasp", "lift"):
            tr = getattr(r, f"{phase}_interpolated_trajectory", None)
            if tr is None or not out.get(f"{phase}_success"):
                continue
            p = tr.position.detach().reshape(-1, self.dof).cpu().numpy()
            last = getattr(r, f"{phase}_interpolated_last_tstep", None)
            if last is not None:
                p = p[: int(last.reshape(-1)[0].item()) + 1]
            n_total += len(p)
            q_end = p[-1]
            step = max(1, int(np.ceil(len(p) / max_points)))
            keep = list(range(0, len(p), step))
            if keep[-1] != len(p) - 1:
                keep.append(len(p) - 1)
            out["traj"][phase] = {"q": [[round(float(v), 6) for v in p[k]] for k in keep],
                                  "dt": 0.05 * step, "n_full": int(len(p))}
        out["n_waypoints"] = int(n_total)
        out["q_end"] = None if q_end is None else [float(v) for v in q_end]
        return out


ATTACHED_LINK = "attached_object"
ATTACHED_SPHERES = 48


FINGER_WELD_M = 0.042   # scripts/curobo_robot.py welds each finger at the open command
PLACE_ACTIVATION_M = float(os.environ.get("OPENARM_PLACE_ACTIVATION_M", 0.0025))   # place planner collision cost reach (cuRobo default; 0.03 tried in r13: no gain)


def shift_fingers(k: dict, arm: str, finger_q: float) -> None:
    """Move each welded finger's collision spheres from the open weld (``FINGER_WELD_M``) to ``finger_q``."""
    shift = FINGER_WELD_M - float(finger_q)
    for link, axis_y in ((f"openarm_{arm}_left_finger", 1.0), (f"openarm_{arm}_right_finger", -1.0)):
        for sph in k.get("collision_spheres", {}).get(link, []) or []:
            sph["center"] = [sph["center"][0], sph["center"][1] - axis_y * shift, sph["center"][2]]


def finger_robot_dict(robot_yml: str, finger_q: float) -> dict:
    """The robot config with the fingers welded at ``finger_q`` (a narrower pre-grasp opening)."""
    import copy

    import yaml

    raw = yaml.safe_load(Path(robot_yml).read_text())
    data = copy.deepcopy(raw.get("robot_cfg", raw))
    k = data["kinematics"]
    shift_fingers(k, k["tool_frames"][0].split("_")[1], finger_q)
    return {"robot_cfg": data} if "robot_cfg" in raw else data


def place_robot_dict(robot_yml: str, finger_q: float = FINGER_WELD_M) -> dict:
    """The robot config with an ``attached_object`` link fixed at the TCP, for carrying an object.

    Built in memory from the same yml the grasp planner uses, so the arm model is identical, except:
    the fingers are moved from the open weld (``FINGER_WELD_M`` each, 84 mm apart) to ``finger_q``,
    where they are when closed on the held object. An open hand is 50 mm wider than a closed one
    and would refuse every box narrower than that for no reason. The link holds no spheres until
    :meth:`Runner.attach` fits the held object onto it.
    """
    import copy

    import yaml

    raw = yaml.safe_load(Path(robot_yml).read_text())
    data = copy.deepcopy(raw.get("robot_cfg", raw))
    k = data["kinematics"]
    tcp = k["tool_frames"][0]
    arm = tcp.split("_")[1]
    k["extra_links"] = {ATTACHED_LINK: {
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0], "joint_name": "attach_joint", "joint_type": "FIXED",
        "link_name": ATTACHED_LINK, "parent_link_name": tcp}}
    k["extra_collision_spheres"] = {ATTACHED_LINK: ATTACHED_SPHERES}
    k["collision_link_names"] = list(k["collision_link_names"]) + [ATTACHED_LINK]
    shift_fingers(k, arm, finger_q)
    k.setdefault("self_collision_buffer", {})[ATTACHED_LINK] = 0.0
    # the held object sits between the jaws and against the hand: never a self collision with them
    near = [f"openarm_{arm}_{n}" for n in ("hand", "left_finger", "right_finger", "link7", "link6")]
    ign = k.setdefault("self_collision_ignore", {})
    ign[ATTACHED_LINK] = list(near)
    for n in near:
        ign.setdefault(n, [])
        if ATTACHED_LINK not in ign[n]:
            ign[n].append(ATTACHED_LINK)
    return {"robot_cfg": data} if "robot_cfg" in raw else data


def _place_planner(r: "Runner", finger_q: Optional[float] = None):
    if finger_q is not None and getattr(r, "place_planner", None) is not None \
            and abs(getattr(r, "place_finger_q", FINGER_WELD_M) - float(finger_q)) > 0.0005:
        r.place_planner.destroy()
        r.place_planner = None
    if getattr(r, "place_planner", None) is None:
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

        r.place_finger_q = float(FINGER_WELD_M if finger_q is None else finger_q)
        # The trajectory guard wants 40 mm in transit; with cuRobo's 2.5 mm default activation the carry
        # grazes the box's near wall (planned, then refused by the guard). A wider activation only shapes the
        # optimiser's cost (it keeps paths further off), it accepts nothing the collision check would refuse.
        cfg = MotionPlannerCfg.create(robot=place_robot_dict(r.robot, r.place_finger_q), collision_cache=r.cache,
                                      max_goalset=1,
                                      scene_model="collision_test.yml", interpolation_dt=0.05,
                                      interpolation_buffer_size=1000,
                                      optimizer_collision_activation_distance=PLACE_ACTIVATION_M)
        r.place_planner = MotionPlanner(cfg)
        if r.scene is not None:
            r.place_planner.update_world(r.scene)
        r.place_planner.warmup(enable_graph=True, num_warmup_iterations=3)
        getattr(r, "stale", set()).discard("place")
    r.sync({"place"})
    return r.place_planner


def _traj_out(r: "Runner", res, ms: float, max_points: int = 200) -> dict:
    ok = bool(res is not None and res.success is not None and bool(res.success.reshape(-1)[0].item()))
    out = {"success": ok, "ms": ms, "status": str(getattr(res, "status", None)) if res is not None else "None",
           "traj": None, "q_end": None}
    if not ok or res.interpolated_trajectory is None:
        return out
    p = res.interpolated_trajectory.position.detach().reshape(-1, r.dof).cpu().numpy()
    last = res.interpolated_last_tstep
    if last is not None:
        p = p[: int(last.reshape(-1)[0].item()) + 1]
    step = max(1, int(np.ceil(len(p) / max_points)))
    keep = list(range(0, len(p), step))
    if keep[-1] != len(p) - 1:
        keep.append(len(p) - 1)
    out["traj"] = {"q": [[round(float(v), 6) for v in p[k]] for k in keep], "dt": 0.05 * step, "n_full": int(len(p))}
    out["q_end"] = [float(v) for v in p[-1]]
    return out


def place_cmd(r: "Runner", hdr: dict, proto_in) -> dict:
    """attach / detach / plan_pose / plan_cspace on the place planner."""
    from curobo.scene import Cuboid
    from curobo.types import GoalToolPose, JointState

    torch = r.torch
    cmd = hdr["cmd"]
    pl = _place_planner(r, hdr.get("finger_q") if cmd == "attach" else None)

    def js(q):
        return JointState.from_position(torch.tensor(np.asarray(q, np.float32)[None], device="cuda"),
                                        joint_names=r.joint_names)

    if cmd == "detach":
        pl.attachment_manager.detach(link_name=ATTACHED_LINK)
        return {}
    q0 = np.frombuffer(_read_exact(proto_in, r.dof * 4), np.float32).copy()
    if cmd == "attach":
        T_obj_tcp = np.frombuffer(_read_exact(proto_in, 64), np.float32).reshape(4, 4).astype(np.float64)
        # The link IS the TCP (identity extra link), and with no world offset the fitted spheres are
        # written link-local: so the cuboid is given its pose in the TCP frame, not in the world.
        pose = [float(v) for v in T_obj_tcp[:3, 3]] + [float(v) for v in R_to_quat_wxyz(T_obj_tcp[:3, :3])]
        box = Cuboid(name="held_object", dims=[float(v) for v in hdr["dims"]], pose=pose)
        from curobo._src.geom.sphere_fit.types import SphereFitType

        pl.attachment_manager.attach(js(q0), [box], link_name=ATTACHED_LINK,
                                     num_spheres=int(hdr.get("spheres", ATTACHED_SPHERES)),
                                     sphere_fit_type=SphereFitType.VOXEL)
        fit = pl.attachment_manager._last_fit_result
        kp = pl.attachment_manager.kinematics_params
        idx = kp.get_sphere_index_from_link_name(ATTACHED_LINK)
        sph = kp.link_spheres[0, idx, :].detach().cpu().numpy()
        sph = sph[sph[:, 3] > 0]
        return {"spheres": None if fit is None else int(getattr(fit, "num_spheres", 0)),
                "sphere_bbox_tcp": [[round(float(v), 4) for v in (sph[:, :3] - sph[:, 3:4]).min(0)],
                                    [round(float(v), 4) for v in (sph[:, :3] + sph[:, 3:4]).max(0)]]
                if len(sph) else None}
    torch.cuda.synchronize()
    t = time.perf_counter()
    if cmd == "plan_pose":
        G = np.frombuffer(_read_exact(proto_in, 64), np.float32).reshape(1, 4, 4).astype(np.float64)
        goal = GoalToolPose.from_poses({r.link: r._pose(G)}, num_goalset=1)
        res = pl.plan_pose(goal, js(q0), max_attempts=int(hdr.get("attempts", 10)))
    elif cmd == "plan_cspace":
        qg = np.frombuffer(_read_exact(proto_in, r.dof * 4), np.float32).copy()
        res = pl.plan_cspace(js(qg), js(q0), max_attempts=int(hdr.get("attempts", 10)))
    elif cmd == "plan_waypoints":
        k = int(hdr["n"])
        W = np.frombuffer(_read_exact(proto_in, k * 64), np.float32).reshape(k, 4, 4).astype(np.float64)
        goal = GoalToolPose.from_poses({r.link: r._pose(W)}, num_goalset=k)
        res = pl.plan_pose_waypoints(goal, js(q0), path_tolerance=(0.01, 0.10), final_tolerance=(0.005, 0.05),
                                     max_attempts=int(hdr.get("attempts", 10)))
    else:
        raise ValueError(f"unknown place cmd {cmd}")
    torch.cuda.synchronize()
    return _traj_out(r, res, (time.perf_counter() - t) * 1e3)


def serve() -> int:
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_in = sys.stdin.buffer
    try:
        hdr, _ = read_msg(proto_in)
        cap = float(hdr.get("vram_cap_mib") or 0)
        if cap > 0:       # shared card: this process may not grow past the cap (an allocation beyond it fails here)
            import torch

            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
            torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
        r = Runner(hdr["robot"], int(hdr.get("batch", 64)), int(hdr.get("seeds", 32)),
                   float(hdr.get("activation", 0.0025)))
        r.ik(np.tile(np.eye(4, dtype=np.float32), (1, 1, 1)) + np.array([[0, 0, 0, 0.3], [0, 0, 0, 0.2],
                                                                          [0, 0, 0, 0.3], [0, 0, 0, 0]], np.float32),
             world=True)  # warm-up / CUDA graph capture
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        write_msg(proto_out, {"ok": False, "error": f"load failed: {type(e).__name__}: {e}"})
        return 1
    import torch

    write_msg(proto_out, {"ok": True, "joint_names": r.joint_names, "tool_frame": r.link,
                          "peak_mib": torch.cuda.max_memory_allocated() / 2 ** 20})
    while True:
        try:
            hdr, _ = read_msg(proto_in)
        except EOFError:
            return 0
        cmd = hdr.get("cmd")
        try:
            if cmd == "quit":
                return 0
            if cmd == "world":
                n = r.world(hdr.get("cuboids", []), hdr.get("meshes", []), hdr.get("solvers"))
                write_msg(proto_out, {"ok": True, "n": n})
            elif cmd == "ik":
                n = int(hdr["n"])
                T = np.frombuffer(_read_exact(proto_in, n * 64), np.float32).reshape(n, 4, 4).astype(np.float64)
                seeds = None
                if hdr.get("seeds"):
                    seeds = np.frombuffer(_read_exact(proto_in, n * r.dof * 4), np.float32).reshape(n, r.dof)
                torch.cuda.synchronize()
                t = time.perf_counter()
                q, ok, pe, re_ = r.ik(T, bool(hdr.get("world", True)), seeds)
                torch.cuda.synchronize()
                write_msg(proto_out, {"ok": True, "ms": (time.perf_counter() - t) * 1e3,
                                      "peak_mib": torch.cuda.max_memory_allocated() / 2 ** 20},
                          q.tobytes() + ok.tobytes() + pe.tobytes() + re_.tobytes())
            elif cmd == "collide":
                n = int(hdr["n"])
                q = np.frombuffer(_read_exact(proto_in, n * r.dof * 4), np.float32).reshape(n, r.dof)
                t = time.perf_counter()
                sd, cd = r.collide(q, hdr.get("finger_q"))
                write_msg(proto_out, {"ok": True, "ms": (time.perf_counter() - t) * 1e3}, sd.tobytes() + cd.tobytes())
            elif cmd == "fk":
                n = int(hdr["n"])
                q = np.frombuffer(_read_exact(proto_in, n * r.dof * 4), np.float32).reshape(n, r.dof)
                write_msg(proto_out, {"ok": True}, r.fk(q).astype(np.float32).tobytes())
            elif cmd in ("attach", "detach", "plan_pose", "plan_cspace"):
                res = place_cmd(r, hdr, proto_in)
                res["peak_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
                write_msg(proto_out, {"ok": True, **res})
            elif cmd == "plan_grasp":
                k = int(hdr["k"])
                q0 = np.frombuffer(_read_exact(proto_in, r.dof * 4), np.float32).copy()
                G = np.frombuffer(_read_exact(proto_in, k * 64), np.float32).reshape(k, 4, 4).astype(np.float64)
                res = r.plan_grasp(q0, G, float(hdr.get("approach", 0.08)), float(hdr.get("lift", 0.08)))
                res["peak_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
                write_msg(proto_out, {"ok": True, **res})
            else:
                write_msg(proto_out, {"ok": False, "error": f"unknown cmd {cmd!r}"})
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            write_msg(proto_out, {"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    sys.exit(serve())
