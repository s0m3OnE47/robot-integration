"""Numerical IK for OpenArm v10 (openarm_link0 → openarm_hand_tcp)."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ARM_JOINTS = [
    "openarm_joint1",
    "openarm_joint2",
    "openarm_joint3",
    "openarm_joint4",
    "openarm_joint5",
    "openarm_joint6",
    "openarm_joint7",
]

BASE_LINK = "openarm_link0"
TIP_LINK = "openarm_hand_tcp"

# Fallback rest near wave_hi DEFAULT_REST (slightly folded).
DEFAULT_SEED = np.array(
    [-0.13, -0.5, 0.0, 1.2, 0.0, 0.0, 0.0], dtype=np.float64
)


def _tag(elem: ET.Element) -> str:
    return elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag


def _parse_xyz(s: Optional[str]) -> np.ndarray:
    if not s:
        return np.zeros(3, dtype=np.float64)
    return np.array([float(x) for x in s.split()], dtype=np.float64)


def _parse_rpy(s: Optional[str]) -> np.ndarray:
    return _parse_xyz(s)


def _origin_T(origin: Optional[dict]) -> np.ndarray:
    origin = origin or {}
    xyz = _parse_xyz(origin.get("xyz"))
    rpy = _parse_rpy(origin.get("rpy"))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


@dataclass
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4
    axis: np.ndarray  # 3
    lower: float
    upper: float


def load_urdf_xml(urdf_xml: str) -> List[_Joint]:
    root = ET.fromstring(urdf_xml)
    joints_by_child = {}
    for e in root:
        if _tag(e) != "joint":
            continue
        name = e.attrib["name"]
        typ = e.attrib.get("type", "fixed")
        parent = child = None
        origin_attr = {}
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        lower, upper = -np.pi, np.pi
        for c in e:
            ct = _tag(c)
            if ct == "parent":
                parent = c.attrib["link"]
            elif ct == "child":
                child = c.attrib["link"]
            elif ct == "origin":
                origin_attr = dict(c.attrib)
            elif ct == "axis":
                axis = _parse_xyz(c.attrib.get("xyz"))
                n = np.linalg.norm(axis)
                axis = axis / n if n > 1e-9 else axis
            elif ct == "limit":
                lower = float(c.attrib.get("lower", lower))
                upper = float(c.attrib.get("upper", upper))
        if parent is None or child is None:
            continue
        joints_by_child[child] = _Joint(
            name=name,
            type=typ,
            parent=parent,
            child=child,
            origin=_origin_T(origin_attr),
            axis=axis,
            lower=lower,
            upper=upper,
        )

    # Walk tip → base
    chain_rev: List[_Joint] = []
    cur = TIP_LINK
    while cur != BASE_LINK:
        if cur not in joints_by_child:
            raise RuntimeError(f"URDF chain broken at {cur} (missing parent joint)")
        j = joints_by_child[cur]
        chain_rev.append(j)
        cur = j.parent
    chain_rev.reverse()
    return chain_rev


def process_openarm_urdf(
    *,
    arm_type: str = "v10",
    use_fake_hardware: bool = True,
) -> str:
    """Return unimanual OpenArm URDF XML via xacro + ament."""
    try:
        import xacro
        from ament_index_python.packages import get_package_share_directory
    except ImportError as e:
        raise ImportError(
            "OpenArm IK needs ROS 2 + openarm_description (xacro). Source first:\n"
            "  source /opt/ros/lyrical/setup.zsh\n"
            "  source ~/Projects/Work/openarm_ros2/install/setup.zsh\n"
            f"Original error: {e}"
        ) from e

    try:
        share = get_package_share_directory("openarm_description")
    except Exception as e:
        raise RuntimeError(
            "Package openarm_description not found. Source the workspace:\n"
            "  source ~/Projects/Work/openarm_ros2/install/setup.zsh"
        ) from e

    path = os.path.join(share, "urdf", "robot", f"{arm_type}.urdf.xacro")
    return xacro.process_file(
        path,
        mappings={
            "arm_type": arm_type,
            "bimanual": "false",
            "use_fake_hardware": "true" if use_fake_hardware else "false",
            "ros2_control": "false",
            "can_interface": "can0",
            "arm_prefix": "",
            "can_fd": "false",
        },
    ).toxml()

class OpenArmIK:
    """FK/IK for the 7-DOF OpenArm chain ending at hand_tcp."""

    def __init__(self, urdf_xml: Optional[str] = None):
        xml = urdf_xml or process_openarm_urdf()
        self.chain = load_urdf_xml(xml)
        self.arm_joints = [j for j in self.chain if j.type == "revolute"]
        if len(self.arm_joints) != 7:
            raise RuntimeError(
                f"expected 7 revolute joints, got {[j.name for j in self.arm_joints]}"
            )
        self.joint_names = [j.name for j in self.arm_joints]
        self.lower = np.array([j.lower for j in self.arm_joints], dtype=np.float64)
        self.upper = np.array([j.upper for j in self.arm_joints], dtype=np.float64)

    def _joint_motion(self, j: _Joint, q: float) -> np.ndarray:
        if j.type == "fixed":
            return np.eye(4, dtype=np.float64)
        if j.type == "revolute":
            Rm = Rotation.from_rotvec(j.axis * q).as_matrix()
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rm
            return T
        if j.type == "prismatic":
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = j.axis * q
            return T
        return np.eye(4, dtype=np.float64)

    def fk(self, q: Sequence[float]) -> np.ndarray:
        """Return 4x4 tip pose in base for 7 arm joint angles."""
        q = np.asarray(q, dtype=np.float64).reshape(7)
        T = np.eye(4, dtype=np.float64)
        qi = 0
        for j in self.chain:
            T = T @ j.origin
            if j.type == "revolute":
                T = T @ self._joint_motion(j, float(q[qi]))
                qi += 1
            elif j.type != "fixed":
                T = T @ self._joint_motion(j, 0.0)
        return T

    def _pose_error(self, q: np.ndarray, T_des: np.ndarray) -> np.ndarray:
        T = self.fk(q)
        dp = T[:3, 3] - T_des[:3, 3]
        R_err = T_des[:3, :3].T @ T[:3, :3]
        # rotvec of residual orientation
        try:
            rw = Rotation.from_matrix(R_err).as_rotvec()
        except ValueError:
            rw = np.zeros(3)
        # weight rotation slightly less than position (meters vs radians)
        return np.concatenate([dp, 0.3 * rw])

    def ik(
        self,
        T_des: np.ndarray,
        *,
        seed: Optional[Sequence[float]] = None,
        max_joint_jump: float = 1.5,
        n_random: int = 16,
        pos_tol: float = 0.01,
        rot_tol: float = 0.15,
    ) -> np.ndarray:
        """Solve IK. Raises RuntimeError on failure."""
        T_des = np.asarray(T_des, dtype=np.float64).reshape(4, 4)
        seeds: List[np.ndarray] = []
        if seed is not None:
            seeds.append(np.asarray(seed, dtype=np.float64).reshape(7))
        seeds.append(DEFAULT_SEED.copy())
        seeds.append(0.5 * (self.lower + self.upper))
        rng = np.random.default_rng(0)
        for _ in range(n_random):
            seeds.append(rng.uniform(self.lower, self.upper))

        best_q = None
        best_cost = np.inf
        ref = seeds[0]

        for s0 in seeds:
            s0 = np.clip(s0, self.lower, self.upper)

            def fun(q: np.ndarray) -> np.ndarray:
                return self._pose_error(q, T_des)

            res = least_squares(
                fun,
                s0,
                bounds=(self.lower, self.upper),
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
                max_nfev=400,
            )
            err = res.fun
            pos_err = float(np.linalg.norm(err[:3]))
            rot_err = float(np.linalg.norm(err[3:]) / 0.3)
            cost = pos_err + rot_err
            if cost < best_cost:
                best_cost = cost
                best_q = res.x.copy()
            if pos_err <= pos_tol and rot_err <= rot_tol:
                q = res.x
                if float(np.max(np.abs(q - ref))) > max_joint_jump:
                    # Acceptable pose but huge jump — keep searching unless best
                    if best_q is None or cost < best_cost:
                        best_q = q.copy()
                        best_cost = cost
                    continue
                return q

        if best_q is None:
            raise RuntimeError("IK failed: no solution")
        # Validate best
        err = self._pose_error(best_q, T_des)
        pos_err = float(np.linalg.norm(err[:3]))
        rot_err = float(np.linalg.norm(err[3:]) / 0.3)
        if pos_err > pos_tol * 2 or rot_err > rot_tol * 2:
            raise RuntimeError(
                f"IK failed: best pos_err={pos_err:.4f}m rot_err={rot_err:.4f}rad"
            )
        if float(np.max(np.abs(best_q - ref))) > max_joint_jump:
            raise RuntimeError(
                f"IK solution exceeds max_joint_jump={max_joint_jump} rad from seed"
            )
        return best_q
