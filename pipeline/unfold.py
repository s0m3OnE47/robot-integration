#!/usr/bin/env python3
"""Guarded unfold: hanging -> via(s) -> above home -> home, in joint space, through the guards.

Why this exists
---------------
The left arm parks hanging about 15 cm below the table top and 15 cm behind the
near edge (q ~ [0.84, -0.01, -0.07, 0.02, 0.06, 0.00, -0.01], TCP
~(0.033, 0.159, 0.072)). From there a straight joint move to any work pose
sweeps the hand *up through the table plane*: measured -77 mm against a 40 mm
guard. A pose goal does not help either, because MoveIt is free to return the
folded IK branch (J1 ~ -3.3, J2 ~ -2.5) and the hand is then behind the robot.

The unfold fixes that with joint goals through via points: get the hand up past
the near edge without crossing it, then bring it in over the table to home. A
joint goal has no IK freedom, so the configuration cannot flip; the vias decide
*where* the swing happens, and the guards check every point of it, droop included.

Two families of route. The back routes swing the upper arm toward its back stop
and bend the elbow, using the free space behind the robot; they are tried first
because the side-swing reaches y 0.63 m, toward an unmodelled door and wall on the
robot's left. The side-swing stays as the fallback.

Nothing here bypasses a guard: :func:`plan_unfold` plans each leg with
``plan_joints`` and hands the trajectory to the same ``TrajectoryGuard`` the
executor uses. A leg that fails the guard is reported, not retried with slacker
limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .droop import BIMANUAL_URDF, ChainModel, GravityModel, solve_ik

# config/world_conveyor.json "home": the arm can hold it. The earlier
# (0.35, 0.30, 0.36) cannot be compensated: its command has no IK in the limits.
DEFAULT_HOME_XYZ: Tuple[float, float, float] = (0.30, 0.30, 0.30)

# J7 in every via below was negated on 2026-12-25 with the left wrist's direction in the URDF
# (docs/DECISIONS.md D15): the hand poses are the ones the searches found, and now also the
# ones the real wrist takes.

# Side-swing vias, outermost first, from an offline random search (2026-11-05) that
# found two-leg joint paths clearing +55..+63 mm; the TCP column is what that search
# measured. Starting points, not truths: every one is re-planned and re-guarded here.
DEFAULT_VIAS: Tuple[Tuple[float, ...], ...] = (
    (1.15, -1.16, -0.53, 1.21, 1.26, -0.07, -0.82),   # TCP ~ (0.213, 0.617, 0.728)
    (0.88, -1.77, 0.79, 0.56, -1.26, -0.74, -1.30),   # TCP ~ (-0.05, 0.632, 0.576)
)

# Back routes (J1 toward the 1.20 rad stop, elbow bent), from the same kind of search
# with J1 >= 0.75, then re-checked in MoveIt for the body and the other arm. Only the
# first is on the default path: its space behind the robot is the space the user
# cleared. Name the other with only=("back_one_via",) to use it.
BACK_ROUTES: Tuple[Tuple[str, Tuple[Tuple[float, ...], ...]], ...] = (
    ("back_two_via", ((1.127, -0.434, -1.146, 0.473, 0.942, -0.065, -1.431),
                      (0.991, 0.112, -0.370, 1.969, 0.583, -0.106, -1.443))),
    ("back_one_via", ((1.001, -0.898, -1.049, 0.935, -0.690, 0.443, -1.360),)),
)

# The unfold ends straight above home and then comes down. Going from the last via to
# home directly sagged to 33.4 mm from the table (40 needed) once the table was measured
# at 0.2404 m instead of the 0.224 m the vias were searched for (2026-12-25).
UNFOLD_ABOVE_HOME_M = 0.07


# The back route's via over the table edge, flown this much higher (its sag included): 53 mm over the edge
# instead of 36 on the way up, 57 instead of 39 on the way down (plan-only on the robot, table 0.2498 m,
# 2026-12-27). The plain via stays as the last try. 0.03 has no solution inside the joint limits.
EDGE_VIA_RAISE_M: Tuple[float, ...] = (0.02, 0.0)


@dataclass
class UnfoldLeg:
    name: str
    q_from: List[float]
    q_to: List[float]
    planned: bool
    clearance_mm: Optional[float] = None
    waypoints: int = 0
    reason: str = ""
    trajectory: Any = None


@dataclass
class UnfoldPlan:
    """Result of planning (and optionally executing) the unfold."""

    ok: bool
    reason: str = ""
    skipped: bool = False
    route: Optional[str] = None
    q_start: Optional[List[float]] = None
    q_home: Optional[List[float]] = None
    via_index: Optional[int] = None
    legs: List[UnfoldLeg] = field(default_factory=list)
    outermost_xyz: Optional[List[float]] = None
    j1_range: Optional[List[float]] = None
    j2_range: Optional[List[float]] = None

    @property
    def worst_clearance_mm(self) -> Optional[float]:
        vals = [l.clearance_mm for l in self.legs if l.clearance_mm is not None]
        return min(vals) if vals else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "skipped": self.skipped,
            "route": self.route,
            "via_index": self.via_index,
            "worst_clearance_mm": self.worst_clearance_mm,
            "outermost_xyz": self.outermost_xyz,
            "j1_range": self.j1_range,
            "j2_range": self.j2_range,
            "legs": [
                {"name": l.name, "planned": l.planned, "clearance_mm": l.clearance_mm,
                 "waypoints": l.waypoints, "reason": l.reason}
                for l in self.legs
            ],
        }


def arm_model(arm: str = "left") -> ChainModel:
    return ChainModel(BIMANUAL_URDF, arm=arm)


def lowest_hand_z(model: ChainModel, q: Sequence[float]) -> float:
    """Lowest point of the hand/fingers at q - what the table can hit."""
    frames = model.fk(np.asarray(q, dtype=float).reshape(7))
    zs = []
    for name in ("openarm_left_hand", "openarm_left_hand_tcp",
                 "openarm_left_left_finger", "openarm_left_right_finger"):
        if name in frames:
            zs.append(float(frames[name][2, 3]))
    for name in ("openarm_left_link7",):
        if name in frames:
            zs.append(float(frames[name][2, 3]))
    return min(zs) if zs else float("nan")


def is_below_table(model: ChainModel, q: Sequence[float], top_z: float,
                   margin: float = 0.02) -> bool:
    """True when the hand is at or under the table top: the unfold is needed."""
    return lowest_hand_z(model, q) < float(top_z) + float(margin)


def home_joints(model: ChainModel, home_xyz: Sequence[float],
                q_seed: Optional[Sequence[float]] = None) -> Optional[np.ndarray]:
    """Joint command that settles at a top-down home pose, in the normal branch.

    Tool +Z straight down (the convention ``skills._T`` uses). Droop compensated,
    so the first work move does not start with a 70 mm correction, and chosen by
    joint margin, so home is not pinned against the J7 stop.
    """
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [float(v) for v in home_xyz]
    q, _info = GravityModel(model=model).compensate(T, q0=q_seed, orient=True)
    return q


def above_home_joints(model: ChainModel, home_xyz: Sequence[float], q_home: Sequence[float]) -> Optional[np.ndarray]:
    """Joint command that settles ``UNFOLD_ABOVE_HOME_M`` over home, in home's own configuration."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [float(v) for v in home_xyz]
    T[2, 3] += UNFOLD_ABOVE_HOME_M
    q, _info = GravityModel(model=model).compensate(T, q0=np.asarray(q_home, dtype=float), orient=True, continuity=True)
    return q


def _routes(model: ChainModel, vias: Optional[Sequence[Sequence[float]]],
            only: Optional[Sequence[str]], allow_side_swing: bool = False,
            ) -> List[Tuple[str, int, List[np.ndarray]]]:
    """(route name, index, via configurations) in the order to try them.

    The back route, and nothing else unless asked: the side-swing goes toward an
    unmodelled door and wall and the user cleared only the space behind the robot.
    With ``allow_side_swing`` its vias follow, smallest excursion first.
    """
    side = []
    for i, v in enumerate(list(vias or DEFAULT_VIAS)):
        q_v = np.asarray(v, dtype=float).reshape(7)
        xyz = model.tcp_pose(q_v)[:3, 3]
        side.append((float(abs(xyz[1])) + abs(float(xyz[0])), i, q_v))
    side.sort(key=lambda item: item[:2])
    backs = [] if vias else [(name, -1, [np.asarray(v, dtype=float).reshape(7) for v in qs])
                             for name, qs in BACK_ROUTES]
    sides = [(f"side_{i}", i, [q_v]) for _s, i, q_v in side]
    if only:
        return [r for r in backs + sides if any(r[0].startswith(p) for p in only)]
    return backs[:1] + (sides if allow_side_swing or vias else [])


def _over_the_edge(gravity: GravityModel, routes: Sequence[Tuple[str, int, List[np.ndarray]]]
                   ) -> List[Tuple[str, int, List[np.ndarray]]]:
    """Each back route with its last via raised first, then as it is. The side vias stay as measured."""
    out = []
    for name, idx, vias in routes:
        if idx < 0:
            high = [_raised(gravity, vias[-1], dz) for dz in EDGE_VIA_RAISE_M]
            out += [(name, idx, list(vias[:-1]) + [v]) for v in high if v is not None]
        out.append((name, idx, vias))
    return out


def settled(model: ChainModel, q: Sequence[float]) -> np.ndarray:
    """Where the arm rests under the command ``q``: what /joint_states reads there."""
    v = np.asarray(q, dtype=float).reshape(7)
    return v - GravityModel(model=model).predict(v).dq


def _plan_chain(plan: UnfoldPlan, client: Any, guard: Any, model: ChainModel, arm: str,
                q_first: Optional[np.ndarray], legs: Sequence[Tuple[str, np.ndarray]],
                q_held: Optional[Sequence[float]] = None) -> bool:
    """Plan legs in order, each from where the last one really leaves the arm.

    On the robot every leg is planned from the measured pose, which is the previous
    command minus its sag, and sent joined to the command still held there
    (``pipeline/hold_start.py``). The same two poses are used here, so the guard sees
    the path the arm will follow. ``q_held`` is the held command at ``q_first``.
    """
    q_from = q_first
    for name, q_to in legs:
        leg = _plan_joint_leg(client, guard, model, name, q_from, q_to, arm=arm, q_held=q_held)
        plan.legs.append(leg)
        if not leg.planned:
            return False
        q_from, q_held = settled(model, q_to), q_to
    return True


def _via_names(prefix: str, n: int) -> List[str]:
    return [f"{prefix}_to_via"] if n == 1 else [f"{prefix}_to_via{i + 1}" for i in range(n)]


def _plan_route(plan: UnfoldPlan, routes: Sequence[Tuple[str, int, List[np.ndarray]]], client: Any, guard: Any,
                model: ChainModel, arm: str, q_first: Optional[np.ndarray],
                last_legs: Sequence[Tuple[str, np.ndarray]], prefix: str, reverse: bool,
                q_held: Optional[Sequence[float]] = None) -> UnfoldPlan:
    """Try the routes in order; the first whose every leg plans and passes the guard wins.

    ``last_legs`` are the (name, goal) pairs flown after the route's vias.
    """
    for route, idx, vias in routes:
        plan.route, plan.via_index = route, idx if idx >= 0 else None
        plan.legs = []
        ordered = list(reversed(vias)) if reverse else list(vias)
        names = _via_names(prefix, len(ordered))
        if reverse and len(ordered) > 1:
            names = list(reversed(names))
        ok = _plan_chain(plan, client, guard, model, arm, q_first,
                         list(zip(names, ordered)) + list(last_legs), q_held)
        plan.j1_range, plan.j2_range = _ranges(plan.legs)
        if ok:
            tcps = [model.tcp_pose(v)[:3, 3] for v in vias]
            xyz = max(tcps, key=lambda p: float(abs(p[1])))
            plan.ok = True
            plan.reason = f"route {route} clears"
            plan.outermost_xyz = [round(float(v), 3) for v in xyz]
            return plan
        plan.reason = f"{route}: {plan.legs[-1].reason}" if plan.legs else "no legs planned"
    return plan


def plan_unfold(
    client: Any,
    guard: Any,
    *,
    arm: str = "left",
    q_start: Optional[Sequence[float]] = None,
    home_xyz: Sequence[float] = DEFAULT_HOME_XYZ,
    top_z: float = 0.2240,
    vias: Optional[Sequence[Sequence[float]]] = None,
    model: Optional[ChainModel] = None,
    force: bool = False,
    only: Optional[Sequence[str]] = None,
    allow_side_swing: bool = False,
    q_held: Optional[Sequence[float]] = None,
) -> UnfoldPlan:
    """Hanging -> via(s) -> above home -> home, chained joint goals, every leg guarded.

    ``force`` plans the motion even when the arm is already above the table
    (used by the evaluation); without it an arm that is already clear is
    reported ``skipped=True`` and nothing is planned. ``only`` restricts the
    routes by name prefix, e.g. ``("side",)``; ``vias`` replaces them. The side-swing
    is never a silent fallback: it needs ``allow_side_swing`` or naming in ``only``.
    """
    model = model or arm_model(arm)
    q_start = None if q_start is None else np.asarray(q_start, dtype=float).reshape(7)

    if q_start is not None and not force and not is_below_table(model, q_start, top_z):
        return UnfoldPlan(ok=True, skipped=True,
                          reason=f"hand already above {top_z:.3f} m; no unfold needed",
                          q_start=q_start.tolist())

    q_home = home_joints(model, home_xyz, q_seed=q_start)
    if q_home is None:
        return UnfoldPlan(ok=False, reason="home pose has no IK inside the joint limits",
                          q_start=None if q_start is None else q_start.tolist())

    plan = UnfoldPlan(ok=False, q_start=None if q_start is None else q_start.tolist(),
                      q_home=q_home.tolist())
    last_legs = [("unfold_to_home", q_home)]
    q_above = above_home_joints(model, home_xyz, q_home)
    if q_above is not None:
        last_legs.insert(0, ("unfold_above_home", q_above))
    routes = _over_the_edge(GravityModel(model=model), _routes(model, vias, only, allow_side_swing))
    plan = _plan_route(plan, routes, client, guard, model, arm, q_start, last_legs, "unfold", reverse=False, q_held=q_held)
    if not plan.ok and not allow_side_swing and not only and not vias:
        plan.reason += " (no fallback: the side-swing needs --allow-side-swing)"
    return plan


def plan_fold(
    client: Any,
    guard: Any,
    *,
    arm: str = "left",
    q_start: Optional[Sequence[float]] = None,
    home_xyz: Sequence[float] = DEFAULT_HOME_XYZ,
    vias: Optional[Sequence[Sequence[float]]] = None,
    model: Optional[ChainModel] = None,
    only: Optional[Sequence[str]] = None,
    allow_side_swing: bool = False,
) -> UnfoldPlan:
    """The reverse: home -> via(s) -> hanging, planned the same way.

    Reversal is not automatic - a joint path that is safe upwards is not
    necessarily safe downwards, because the droop is different - so it is
    planned and guarded on its own, in reverse order.
    """
    model = model or arm_model(arm)
    q_home = None if q_start is None else np.asarray(q_start, dtype=float).reshape(7)
    if q_home is None:
        q_home = home_joints(model, home_xyz)
        if q_home is None:
            return UnfoldPlan(ok=False, reason="home pose has no IK")
    plan = UnfoldPlan(ok=False, q_start=q_home.tolist(), q_home=q_home.tolist())
    return _plan_route(plan, _routes(model, vias, only, allow_side_swing), client, guard, model, arm, q_home,
                       [("fold_to_hanging", fold_goal(model))], "fold", reverse=True)


# How far to lift before leaving. Leaving straight comes last: on the way sideways the hand first sinks a
# few mm, and the real fingertips were 2-3 cm lower than modelled on 2026-12-27.
FOLD_RAISE_M: Tuple[float, ...] = (0.06, 0.12, 0.0)
AT_HANGING_RAD = 0.10           # all joints together: the arm is already down


def plan_fold_from(
    client: Any,
    guard: Any,
    q_measured: Sequence[float],
    *,
    arm: str = "left",
    top_z: float = 0.2240,
    model: Optional[ChainModel] = None,
    allow_side_swing: bool = False,
    q_held: Optional[Sequence[float]] = None,
) -> UnfoldPlan:
    """From wherever the arm is above the table, back to hanging. Every leg guarded.

    Lifts by ``FOLD_RAISE_M`` first, then leaves for the route's last via (raised by
    ``EDGE_VIA_RAISE_M``). It does not go through home: home -> via 2 from the
    sagged pose comes 28.8 mm from the table against 39 needed (plan-only, 2026-11-05),
    so that way never completes. A refusal is reported; nothing is relaxed.
    """
    model = model or arm_model(arm)
    q = np.asarray(q_measured, dtype=float).reshape(7)
    if float(np.linalg.norm(q - _hanging(model))) < AT_HANGING_RAD:
        return UnfoldPlan(ok=True, skipped=True, reason="already hanging; nothing to do", q_start=q.tolist())
    if is_below_table(model, q, top_z):
        return UnfoldPlan(ok=False, q_start=q.tolist(),
                          reason=f"hand is below the table top {top_z:.3f} m and not at hanging: "
                                 "no fold is planned from there")
    plan = UnfoldPlan(ok=False, q_start=q.tolist())
    gravity = GravityModel(model=model)
    last_reason = ""
    for route, idx, vias in _over_the_edge(gravity, _routes(model, None, None, allow_side_swing)):
        plan.route, plan.via_index = route, idx if idx >= 0 else None
        ordered = list(reversed(vias))
        names = _via_names("fold", len(ordered))
        if len(ordered) > 1:
            names = list(reversed(names))
        tail = list(zip(names, ordered)) + [("fold_to_hanging", fold_goal(model))]
        for raise_m in FOLD_RAISE_M:
            plan.legs = []
            entry: List[Tuple[str, np.ndarray]] = []
            if raise_m:
                # keep the tool as it is; the measured pose is where it really is now
                q_up = _raised(gravity, q, raise_m)
                if q_up is None:
                    last_reason = f"a lift of {raise_m:.2f} m has no solution inside the joint limits"
                    continue
                entry = [("fold_raise", q_up)]
            ok = _plan_chain(plan, client, guard, model, arm, q, entry + tail, q_held)
            plan.j1_range, plan.j2_range = _ranges(plan.legs)
            if ok:
                plan.ok = True
                plan.reason = f"route {route}, " + (f"lifting {raise_m:.2f} m first" if raise_m else "leaving straight")
                return plan
            last_reason = plan.legs[-1].reason if plan.legs else last_reason
    plan.reason = f"no fold clears from here: {last_reason}"
    if not allow_side_swing:
        plan.reason += " (the side-swing needs --allow-side-swing)"
    return plan


def _raised(gravity: GravityModel, q: np.ndarray, dz: float) -> Optional[np.ndarray]:
    """Command that settles ``dz`` over the tool pose of ``q``, same tool direction and configuration."""
    T = gravity.model.tcp_pose(q)
    T[2, 3] += dz
    return gravity.compensate(T, q0=q, orient=True, continuity=True)[0]


def _hanging(model: ChainModel) -> np.ndarray:
    """The measured hanging pose (2026-11-05), clipped to the URDF limits."""
    lo, hi = model.joint_limits()
    return np.clip(np.array([0.842, -0.008, -0.074, 0.021, 0.063, 0.003, -0.012]), lo, hi)


# The measured hanging pose has J4 at 0.021 rad, under the 0.040 rad bound the joint-limit
# guard has used since 2026-12-14, so a fold aimed there was always refused and a raised
# arm could not be lowered. This bends the elbow 2 deg more; sagged it rests at 0.053.
FOLD_J4_RAD = 0.06


def fold_goal(model: ChainModel) -> np.ndarray:
    """Where the fold ends: hanging, with the elbow inside its usable range."""
    q = _hanging(model)
    q[3] = max(float(q[3]), FOLD_J4_RAD)
    return q


def _robot_state(arm: str, q: Optional[Sequence[float]]) -> Any:
    """moveit_msgs/RobotState for a chained start, or None without ROS (tests)."""
    if q is None:
        return None
    try:
        from moveit_msgs.msg import RobotState
        from sensor_msgs.msg import JointState as _JS

        from .moveit_client import ARM_GROUPS
    except ImportError:
        return None
    rs = RobotState()
    rs.joint_state = _JS()
    rs.joint_state.name = list(ARM_GROUPS[arm]["joints"])
    rs.joint_state.position = [float(v) for v in np.asarray(q).reshape(7)]
    return rs


def _plan_joint_leg(client: Any, guard: Any, model: ChainModel, name: str,
                    q_from: Optional[np.ndarray], q_to: np.ndarray,
                    *, arm: str, q_held: Optional[Sequence[float]] = None) -> UnfoldLeg:
    """Plan one joint goal from ``q_from``, join it to ``q_held`` and run the guard on the result."""
    from .droop import LEFT_JOINTS
    from .hold_start import held_or_plan

    start = _robot_state(arm, q_from)

    ok, traj, msg = client.plan_joints(arm, [float(v) for v in q_to], start_state=start)
    leg = UnfoldLeg(name=name,
                    q_from=[] if q_from is None else [float(v) for v in q_from],
                    q_to=[float(v) for v in q_to], planned=bool(ok and traj is not None),
                    reason="" if ok else str(msg))
    if not ok or traj is None:
        return leg
    traj = held_or_plan(traj, [j.replace("_left_", f"_{arm}_") for j in LEFT_JOINTS], q_held)
    leg.waypoints = len(traj.points)
    if guard is not None:
        try:
            rep = guard(name, traj)
            leg.clearance_mm = round(float(rep.min_clearance_m) * 1000.0, 1)
            if not rep.ok:
                leg.planned = False
                leg.reason = f"guard refused: {rep.reason}"
        except Exception as exc:  # noqa: BLE001 - a guard error is a refusal
            leg.planned = False
            leg.reason = f"guard error: {exc}"
    leg.trajectory = traj
    return leg


def _ranges(legs: Sequence[UnfoldLeg]) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    js = [l.q_to for l in legs if l.q_to]
    if not js:
        return None, None
    arr = np.asarray(js, dtype=float)
    # include the start of the first leg when it is known
    if legs and legs[0].q_from:
        arr = np.vstack([np.asarray(legs[0].q_from, dtype=float).reshape(1, 7), arr])
    return ([round(float(arr[:, 0].min()), 3), round(float(arr[:, 0].max()), 3)],
            [round(float(arr[:, 1].min()), 3), round(float(arr[:, 1].max()), 3)])


def execute_unfold(executor: Any, plan: UnfoldPlan) -> None:
    """Send a planned unfold, leg by leg, in order. Planner-only runs never call this."""
    if plan.skipped:
        return
    if not plan.ok:
        raise RuntimeError(f"unfold is not cleared: {plan.reason}")
    for leg in plan.legs:
        if not leg.planned:
            raise RuntimeError(f"{leg.name}: {leg.reason}")
        executor.move_joints(leg.name, leg.q_to)
