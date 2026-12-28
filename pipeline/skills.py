#!/usr/bin/env python3
"""Typed atomic-skill contract for the OpenArm task layer.

Why this exists
---------------
The planner's only job is to *choose and order* skills. Everything that could
injure the robot or the operator -- where to move, how wide to open, how far to
lift -- belongs to the skill implementation, not to the model. This module is
the boundary that makes that split enforceable:

* every skill declares its argument types **and bounds**, so a hallucinated
  argument is rejected before anything moves;
* every skill declares its preconditions, so an order that cannot physically
  work (``place`` before ``grasp``) is rejected at plan time;
* every skill declares its failure modes and whether a retry can help, so the
  planner is told what a failure means instead of inventing a story about it;
* backends are injected, so the whole layer runs against fakes with no CAN,
  no ROS and no hardware.

There is deliberately **no pose argument anywhere**. A pose the planner cannot
know is a pose the planner must not type. Targets are symbolic (object ids,
named regions) and are resolved by the backend from the world state, which is
produced by perception. This is the hard line: the LLM picks *what* and *in
what order*, never *where*.

Units are metres and radians. Poses live in ``openarm_body_link0``.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# --- bounds -----------------------------------------------------------------

SCAN_TTL_S = 5.0            # a world observation older than this is not trusted
MIN_LIFT_DZ_M = 0.005
MAX_LIFT_DZ_M = 0.150
MIN_SPEED = 0.01
MAX_SPEED = 0.25            # same ceiling as autonomy.MAX_VELOCITY_SCALE
DEFAULT_SPEED = 0.05


# --- world state ------------------------------------------------------------


@dataclass(frozen=True)
class ObjectState:
    """One perceived object, in the body frame.

    ``label_yaw_rad`` is the yaw of the label pattern about the body Z axis, as
    reported by perception. It is ``None`` when the label has not been located;
    ``orient`` then has nothing to aim at and must fail rather than guess.
    ``label_up_possible`` is perception's verdict on whether a tool-axis
    rotation is enough to put the label on the top face. A package lying on
    its side needs a regrasp, which this skill set does not have.
    """

    id: str
    label: str = ""
    xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_rad: float = 0.0
    width_m: Optional[float] = None
    visible: bool = True
    graspable: bool = True
    label_yaw_rad: Optional[float] = None
    label_up_possible: Optional[bool] = None
    top_z: Optional[float] = None      # highest point seen by the camera (body frame, m)
    # perception's verdict that this is an open container (a box you can put
    # things in). None = not classified; False refuses place_in into it.
    container: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "top_z": None if self.top_z is None else round(float(self.top_z), 4),
            "label": self.label,
            "xyz": [round(float(v), 4) for v in self.xyz],
            "yaw_rad": round(float(self.yaw_rad), 4),
            "width_m": self.width_m,
            "visible": self.visible,
            "graspable": self.graspable,
            "label_yaw_rad": self.label_yaw_rad,
            "label_up_possible": self.label_up_possible,
            "container": self.container,
        }

    @classmethod
    def from_dict(cls, oid: str, raw: Mapping[str, Any]) -> "ObjectState":
        return cls(
            id=oid,
            label=str(raw.get("label", oid)),
            xyz=tuple(float(v) for v in raw.get("xyz", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            yaw_rad=float(raw.get("yaw_rad", 0.0)),
            width_m=None if raw.get("width_m") is None else float(raw["width_m"]),
            visible=bool(raw.get("visible", True)),
            graspable=bool(raw.get("graspable", True)),
            label_yaw_rad=None if raw.get("label_yaw_rad") is None else float(raw["label_yaw_rad"]),
            label_up_possible=raw.get("label_up_possible"),
            top_z=None if raw.get("top_z") is None else float(raw["top_z"]),
            container=None if raw.get("container") is None else bool(raw["container"]),
        )


@dataclass(frozen=True)
class RegionState:
    """A named place or approach pose known to the cell (not perceived)."""

    name: str
    xyz: Tuple[float, float, float]
    yaw_rad: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"xyz": [round(float(v), 4) for v in self.xyz], "yaw_rad": round(float(self.yaw_rad), 4)}

    @classmethod
    def from_dict(cls, name: str, raw: Mapping[str, Any]) -> "RegionState":
        return cls(
            name=name,
            xyz=tuple(float(v) for v in raw.get("xyz", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            yaw_rad=float(raw.get("yaw_rad", 0.0)),
        )


@dataclass
class WorldState:
    """What the task layer believes, and how old that belief is."""

    frame: str = "openarm_body_link0"
    objects: Dict[str, ObjectState] = field(default_factory=dict)
    regions: Dict[str, RegionState] = field(default_factory=dict)
    held: Optional[str] = None
    scan_age_s: float = float("inf")
    hold_verified: bool = False                  # verify_hold() passed since the last grasp
    placed: Optional[Tuple[str, str]] = None     # (object, container) of the last place_in
    stale_objects: Tuple[str, ...] = ()          # moved by nudge(); pose untrusted until scan()

    def is_fresh(self, ttl_s: float = SCAN_TTL_S) -> bool:
        return float(self.scan_age_s) <= float(ttl_s)

    def context(self, ttl_s: float = SCAN_TTL_S) -> "PlanContext":
        return PlanContext(
            held=self.held,
            objects=dict(self.objects),
            regions=dict(self.regions),
            scanned=False,
            fresh=self.is_fresh(ttl_s),
            hold_verified=self.hold_verified,
            placed=self.placed,
            stale_objects=set(self.stale_objects),
        )

    def to_dict(self, ttl_s: float = SCAN_TTL_S) -> Dict[str, Any]:
        return {
            "frame": self.frame,
            "scan_age_s": None if math.isinf(self.scan_age_s) else round(float(self.scan_age_s), 3),
            "fresh": self.is_fresh(ttl_s),
            "held": self.held,
            "hold_verified": self.hold_verified,
            "placed": None if self.placed is None else list(self.placed),
            "stale_objects": sorted(self.stale_objects),
            "objects": {k: v.to_dict() for k, v in self.objects.items()},
            "regions": {k: v.to_dict() for k, v in self.regions.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "WorldState":
        age = raw.get("scan_age_s")
        return cls(
            frame=str(raw.get("frame", "openarm_body_link0")),
            objects={k: ObjectState.from_dict(k, v) for k, v in (raw.get("objects") or {}).items()},
            regions={k: RegionState.from_dict(k, v) for k, v in (raw.get("regions") or {}).items()},
            held=raw.get("held"),
            scan_age_s=float("inf") if age is None else float(age),
            hold_verified=bool(raw.get("hold_verified", False)),
            placed=None if not raw.get("placed") else (str(raw["placed"][0]), str(raw["placed"][1])),
            stale_objects=tuple(str(o) for o in (raw.get("stale_objects") or ())),
        )


@dataclass
class PlanContext:
    """Plan-time or run-time state used to check preconditions.

    ``scanned`` means a ``scan()`` appears earlier *in this plan*, so an object
    id that is not in the stale snapshot may legitimately appear after it.
    ``fresh`` means motion is allowed: a recent observation exists, either from
    the world snapshot or from a scan earlier in the plan.
    """

    held: Optional[str] = None
    objects: Dict[str, ObjectState] = field(default_factory=dict)
    regions: Dict[str, RegionState] = field(default_factory=dict)
    scanned: bool = False
    fresh: bool = False
    hold_verified: bool = False
    placed: Optional[Tuple[str, str]] = None
    stale_objects: set = field(default_factory=set)

    def copy(self) -> "PlanContext":
        return replace(self, objects=dict(self.objects), regions=dict(self.regions),
                       stale_objects=set(self.stale_objects))


# --- skill declarations -----------------------------------------------------


KINDS = ("object", "region", "float", "int", "enum", "bool")


@dataclass(frozen=True)
class ArgSpec:
    name: str
    kind: str
    description: str = ""
    required: bool = True
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Tuple[str, ...] = ()
    default: Any = None
    unit: str = ""

    def describe(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"type": self.kind, "description": self.description}
        if not self.required:
            out["required"] = False
            out["default"] = self.default
        if self.minimum is not None:
            out["min"] = self.minimum
        if self.maximum is not None:
            out["max"] = self.maximum
        if self.choices:
            out["choices"] = list(self.choices)
        if self.unit:
            out["unit"] = self.unit
        return out


@dataclass(frozen=True)
class Skill:
    name: str
    summary: str
    args: Tuple[ArgSpec, ...]
    preconditions: Tuple[str, ...]
    failure_modes: Tuple[str, ...]
    retryable: bool
    effect: str
    # Plan-level retry after new evidence: a call of this skill that failed with
    # one of ``rescan_retry_codes`` may be issued again ``rescan_retries`` times,
    # and only behind a scan() earlier in the same plan. 0 = never.
    rescan_retries: int = 0
    rescan_retry_codes: Tuple[str, ...] = ()
    # Codes that mean "nothing to do": the call counts as done, with no effect,
    # and the plan carries on (e.g. nudge -> not_needed).
    benign_codes: Tuple[str, ...] = ()

    def arg(self, name: str) -> Optional[ArgSpec]:
        for spec in self.args:
            if spec.name == name:
                return spec
        return None


def _a(*args: Any, **kw: Any) -> ArgSpec:
    return ArgSpec(*args, **kw)  # type: ignore[arg-type]


SKILLS: Dict[str, Skill] = {
    "scan": Skill(
        name="scan",
        summary="Refresh perception; return recognised objects with body-frame poses.",
        args=(),
        preconditions=("none",),
        failure_modes=("camera_unavailable", "timeout", "no_objects_found"),
        retryable=True,
        effect="world.objects and scan_age_s are replaced by the observation",
    ),
    "move_to": Skill(
        name="move_to",
        summary="Collision-free motion to a named region (not a raw pose).",
        args=(
            _a("target", "region", "Named region from the world state, e.g. left_pad."),
            _a("speed", "float", "Velocity/acceleration scale.", required=False,
               minimum=MIN_SPEED, maximum=MAX_SPEED, default=DEFAULT_SPEED),
        ),
        preconditions=("world observation is fresh", "named region exists",
                       "target is reachable and collision-free (checked by the planner stack)"),
        failure_modes=("unknown_region", "unreachable", "no_plan", "motion_timeout",
                       "stale_world"),
        retryable=True,
        effect="TCP moves; held object moves with it",
    ),
    "nudge": Skill(
        name="nudge",
        summary="Push an object a short way clear of a container wall with the closed "
                "gripper, so it can be grasped. Direction and distance are the backend's.",
        # Deliberately no distance / direction / clearance argument: the planner
        # can never tune a push.
        args=(_a("object", "object", "Object id to push."),
              _a("away_from", "object", "Container id to push it away from.")),
        preconditions=("world observation is fresh", "hand is empty",
                       "object is visible and graspable", "away_from is a different, visible "
                       "container with measured geometry (backend)",
                       "object pose is not stale from an earlier nudge"),
        failure_modes=("not_needed", "no_push_plan", "contact_risk", "outside_workspace",
                       "no_container_geometry", "push_failed", "not_implemented"),
        retryable=False,   # a push is never repeated blind; any real failure -> home, abort
        effect="object pose becomes stale: scan() is required before grasp; hand stays empty",
        benign_codes=("not_needed",),
    ),
    "grasp": Skill(
        name="grasp",
        summary="Approach, close and verify a grasp on one object (delegates to the "
                "closed-loop pick in pipeline/autonomy.py).",
        args=(_a("object", "object", "Object id from the world state."),),
        preconditions=("world observation is fresh", "hand is empty",
                       "object is visible", "object is graspable",
                       "a reachable grasp pose exists (IK filter)"),
        failure_modes=("object_not_in_view", "no_reachable_grasp", "close_failed",
                       "grasp_not_verified", "lift_not_verified", "hand_not_empty"),
        retryable=False,   # the autonomy loop already retries poses; a plan-level
                           # repeat must come with a new observation instead
        effect="hand holds the object (held=object); the hold is not yet verified",
        rescan_retries=1,  # re-perceive and retry the pick once, never blind
        rescan_retry_codes=("object_not_in_view", "no_reachable_grasp", "close_failed",
                            "grasp_not_verified", "lift_not_verified"),
    ),
    "verify_hold": Skill(
        name="verify_hold",
        summary="Check, without moving, that the gripper really holds the object "
                "(jaw width / effort). Required before place_in.",
        args=(_a("object", "object", "Object id the hand should hold."),),
        preconditions=("hand is holding this object",),
        failure_modes=("not_held", "hold_uncertain"),
        retryable=True,    # a pure read; re-reading cannot move anything
        effect="hold is verified; not_held empties the hand in the world model",
        rescan_retries=1,  # not_held: the hand is provably empty, re-perceive and re-pick once
        rescan_retry_codes=("not_held",),
    ),
    "lift": Skill(
        name="lift",
        summary="Vertical transfer of the held object.",
        args=(_a("dz", "float", "Lift height.", minimum=MIN_LIFT_DZ_M,
                 maximum=MAX_LIFT_DZ_M, unit="m"),),
        preconditions=("hand is holding an object", "world observation is fresh"),
        failure_modes=("nothing_held", "lift_not_verified", "motion_timeout", "stale_world"),
        retryable=True,
        effect="held object is dz higher",
    ),
    "place": Skill(
        name="place",
        summary="Move to a named region, lower, and release.",
        args=(_a("target", "region", "Named region to place on, e.g. left_pad."),),
        preconditions=("hand is holding an object", "world observation is fresh",
                       "named region exists"),
        failure_modes=("nothing_held", "unknown_region", "unreachable", "release_failed",
                       "place_not_verified"),
        retryable=True,
        effect="hand is empty; object rests at the target region",
    ),
    "place_on": Skill(
        name="place_on",
        summary="Put the held object down ON TOP of another perceived object "
                "(e.g. the remote on the tape roll), then release and retreat upward.",
        args=(_a("support", "object", "Object id of the object to place onto."),),
        preconditions=("hand is holding an object", "world observation is fresh",
                       "support is a different, visible object with a measured top"),
        failure_modes=("nothing_held", "unknown_object", "same_object", "no_support_geometry",
                       "unreachable", "release_failed"),
        retryable=True,
        effect="hand is empty; the held object rests on the support",
    ),
    "place_in": Skill(
        name="place_in",
        summary="Put the held object down INSIDE a perceived open container (e.g. the "
                "remote into the box): approach above the opening, lower, release, "
                "retreat up. Clearances are the backend's, not the plan's.",
        # Deliberately no clearance / height / drop argument: a failed place must
        # never come back as the same place with less clearance.
        args=(_a("container", "object", "Object id of the container (box) to place into."),),
        preconditions=("hand is holding an object", "the hold was verified by verify_hold",
                       "world observation is fresh",
                       "container is a different, visible object, not classified as non-container",
                       "container rim/opening is measured (backend)"),
        failure_modes=("nothing_held", "hold_not_verified", "unknown_object", "same_object",
                       "not_a_container", "no_container_geometry", "opening_too_small",
                       "unreachable", "release_failed", "not_implemented"),
        retryable=False,   # never retried, neither in the backend nor after a rescan
        effect="hand is empty; the held object rests inside the container",
    ),
    "verify_placed": Skill(
        name="verify_placed",
        summary="Re-perceive without moving and check the object is inside the container.",
        args=(_a("object", "object", "Object id that was placed."),
              _a("container", "object", "Container it should be in.")),
        preconditions=("hand is empty", "place_in(container) of this object was the last place"),
        failure_modes=("not_in_container", "not_observed", "no_verifier"),
        retryable=True,    # a pure read
        effect="none (observation only)",
    ),
    "orient": Skill(
        name="orient",
        summary="Rotate the held object about the tool axis to a target label yaw.",
        args=(
            _a("object", "object", "Held object id."),
            _a("goal", "enum", "Orientation goal, resolved by the backend from perception.",
               choices=("label_up", "label_left", "label_right", "label_down"),
               default="label_up", required=False),
        ),
        preconditions=("hand is holding this object", "world observation is fresh",
                       "the label pose is known", "a tool-axis rotation can reach the goal"),
        failure_modes=("not_held", "no_label_pose", "goal_needs_regrasp",
                       "joint_limit", "motion_timeout", "orientation_not_verified"),
        retryable=False,
        effect="held object is rotated about the tool axis",
    ),
    "home": Skill(
        name="home",
        summary="Retreat to the known safe pose.",
        args=(),
        preconditions=("hand is empty",),
        failure_modes=("unreachable", "motion_timeout"),
        retryable=True,
        effect="TCP at the home pose",
    ),
    "abort": Skill(
        name="abort",
        summary="Stop everything. Terminal: nothing after it is executed.",
        args=(),
        preconditions=("none",),
        failure_modes=("none",),
        retryable=False,
        effect="motion stopped",
    ),
}


# --- calls and failures -----------------------------------------------------


@dataclass(frozen=True)
class SkillCall:
    skill: str
    args: Mapping[str, Any] = field(default_factory=dict)

    def key(self) -> str:
        return json.dumps(
            {"skill": self.skill, "args": dict(self.args)},
            sort_keys=True, separators=(",", ":"), default=str,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"skill": self.skill, "args": dict(self.args)}

    def render(self) -> str:
        if not self.args:
            return f"{self.skill}()"
        parts = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"{self.skill}({parts})"


class SkillFailure(Exception):
    """A skill ran and did not achieve its postcondition."""

    def __init__(self, skill: str, code: str, detail: str, *,
                 retryable: bool = False, evidence: Optional[Mapping[str, Any]] = None,
                 object_id: Optional[str] = None) -> None:
        super().__init__(f"{skill}: {code}: {detail}")
        self.skill = skill
        self.code = code
        self.detail = detail
        self.retryable = bool(retryable)
        self.evidence: Dict[str, Any] = dict(evidence or {})
        self.object_id = object_id


@dataclass(frozen=True)
class SkillResult:
    ok: bool
    skill: str
    code: str = "ok"
    detail: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    outputs: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.ok)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "skill": self.skill,
            "code": self.code,
            "detail": self.detail,
            "duration_s": round(float(self.duration_s), 4),
            "evidence": self.evidence,
            "outputs": self.outputs,
        }


# --- argument and precondition checking --------------------------------------


def _check_arg(spec: ArgSpec, value: Any, ctx: PlanContext) -> List[str]:
    """Validate one argument value. Returns human-readable violations."""
    where = f"arg {spec.name!r}"
    if spec.kind == "object":
        if not isinstance(value, str) or not value:
            return [f"{where} must be an object id (string), got {type(value).__name__}"]
        if value in ctx.objects:
            return []
        if ctx.scanned:
            # A scan earlier in this plan may reveal it; runtime will resolve it.
            return []
        return [f"{where}: unknown object {value!r}; available: {sorted(ctx.objects)}"]
    if spec.kind == "region":
        if not isinstance(value, str) or not value:
            return [f"{where} must be a region name (string), got {type(value).__name__}"]
        if value in ctx.regions:
            return []
        return [f"{where}: unknown region {value!r}; available: {sorted(ctx.regions)}"]
    if spec.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [f"{where} must be a number, got {type(value).__name__}"]
        if not math.isfinite(float(value)):
            return [f"{where} must be finite"]
        if spec.minimum is not None and float(value) < spec.minimum:
            return [f"{where}={value} below minimum {spec.minimum}"]
        if spec.maximum is not None and float(value) > spec.maximum:
            return [f"{where}={value} above maximum {spec.maximum}"]
        return []
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"{where} must be an integer, got {type(value).__name__}"]
        return []
    if spec.kind == "enum":
        if value not in spec.choices:
            return [f"{where}={value!r} not in {list(spec.choices)}"]
        return []
    if spec.kind == "bool":
        if not isinstance(value, bool):
            return [f"{where} must be true/false"]
        return []
    return [f"{where} has unknown kind {spec.kind!r}"]


def normalise_call(skill: str, args: Optional[Mapping[str, Any]]) -> Tuple[SkillCall, List[str]]:
    """Coerce raw planner output into a canonical call, filling defaults.

    Unknown argument names are rejected here and nowhere else: a misspelt or
    invented argument must not survive to execution where it would be silently
    ignored by ``fn(**args)``.
    """
    decl = SKILLS.get(skill)
    if decl is None:
        return SkillCall(skill=skill, args=dict(args or {})), [
            f"unknown skill {skill!r}; available: {sorted(SKILLS)}"
        ]
    raw = dict(args or {})
    violations: List[str] = []
    for name in raw:
        if decl.arg(name) is None:
            known = [a.name for a in decl.args]
            violations.append(f"{skill}: unknown argument {name!r}; expected {known}")
    out: Dict[str, Any] = {}
    for spec in decl.args:
        if spec.name in raw:
            out[spec.name] = raw[spec.name]
        elif spec.required:
            violations.append(f"{skill}: missing required argument {spec.name!r}")
        else:
            out[spec.name] = spec.default
    return SkillCall(skill=skill, args=out), violations


def check_call(call: SkillCall, ctx: PlanContext,
               ttl_s: float = SCAN_TTL_S) -> List[str]:
    """Check argument types, preconditions and physical ordering.

    This is the single gate used both when a plan is built (all checks) and
    when a call is about to execute (same checks, against the live world). It
    never mutates ``ctx``: the caller decides when to apply the effect, so a
    rejected plan leaves the world untouched.
    """
    decl = SKILLS.get(call.skill)
    if decl is None:
        return [f"unknown skill {call.skill!r}"]
    v: List[str] = []
    for spec in decl.args:
        if spec.name not in call.args:
            v.append(f"{call.skill}: missing argument {spec.name!r}")
            continue
        v.extend(_check_arg(spec, call.args[spec.name], ctx))
    if v:
        return v

    # Motion needs a trusted observation, unless the skill does not move.
    if call.skill in ("move_to", "nudge", "grasp", "lift", "place", "place_on", "place_in", "orient"):
        if not ctx.fresh:
            v.append(
                f"{call.skill}: world observation is stale or empty; a scan() must "
                "precede any motion"
            )

    if call.skill == "nudge":
        oid, away = call.args["object"], call.args["away_from"]
        if ctx.held is not None:
            v.append(f"nudge: hand holds {ctx.held!r}; a push needs an empty, closed gripper")
        if oid == away:
            v.append(f"nudge: cannot push {oid!r} away from itself")
        if oid in ctx.stale_objects:
            v.append(f"nudge: {oid!r} was already pushed and not re-perceived; scan() first")
        obj = ctx.objects.get(oid)
        if obj is not None:
            if not obj.visible:
                v.append(f"nudge: object {oid!r} is not visible")
            if not obj.graspable:
                v.append(f"nudge: object {oid!r} is marked not graspable")
        cont = ctx.objects.get(away)
        if cont is not None:
            if not cont.visible:
                v.append(f"nudge: container {away!r} is not visible")
            if cont.container is False:
                v.append(f"nudge: {away!r} is not a container")
    elif call.skill == "grasp":
        oid = call.args["object"]
        if ctx.held is not None:
            v.append(f"grasp: hand already holds {ctx.held!r}; place it first")
        if oid in ctx.stale_objects:
            v.append(f"grasp: {oid!r} was moved by nudge(); scan() must come before the grasp")
        obj = ctx.objects.get(oid)
        if obj is not None:
            if not obj.visible:
                v.append(f"grasp: object {oid!r} is not visible")
            if not obj.graspable:
                v.append(f"grasp: object {oid!r} is marked not graspable")
    elif call.skill == "lift":
        if ctx.held is None:
            v.append("lift: nothing is held")
    elif call.skill == "place":
        if ctx.held is None:
            v.append("place: nothing is held")
        region = ctx.regions.get(call.args.get("target"))
        if region is not None:
            # The place pose is the region; the backend adds approach geometry.
            if not all(math.isfinite(float(x)) for x in region.xyz):
                v.append(f"place: region {call.args['target']!r} has a non-finite pose")
    elif call.skill == "place_on":
        if ctx.held is None:
            v.append("place_on: nothing is held")
        sup = call.args["support"]
        if ctx.held is not None and sup == ctx.held:
            v.append(f"place_on: cannot place {sup!r} on itself")
        obj = ctx.objects.get(sup)
        if obj is not None and not obj.visible:
            v.append(f"place_on: support {sup!r} is not visible")
    elif call.skill == "verify_hold":
        oid = call.args["object"]
        if ctx.held != oid:
            v.append(f"verify_hold: {oid!r} is not the held object (held={ctx.held!r})")
    elif call.skill == "place_in":
        cont = call.args["container"]
        if ctx.held is None:
            v.append("place_in: nothing is held")
        elif cont == ctx.held:
            v.append(f"place_in: cannot place {cont!r} inside itself")
        elif not ctx.hold_verified:
            v.append(f"place_in: the hold on {ctx.held!r} is not verified; verify_hold "
                     "must come between grasp and place_in")
        obj = ctx.objects.get(cont)
        if obj is not None:
            if not obj.visible:
                v.append(f"place_in: container {cont!r} is not visible")
            if obj.container is False:
                v.append(f"place_in: {cont!r} is not a container")
    elif call.skill == "verify_placed":
        oid, cont = call.args["object"], call.args["container"]
        if ctx.held is not None:
            v.append(f"verify_placed: still holding {ctx.held!r}; nothing was placed")
        elif ctx.placed != (oid, cont):
            v.append(f"verify_placed: the last place_in was {ctx.placed!r}, not "
                     f"{oid!r} into {cont!r}")
    elif call.skill == "orient":
        oid = call.args["object"]
        if ctx.held != oid:
            v.append(f"orient: {oid!r} is not the held object (held={ctx.held!r})")
        obj = ctx.objects.get(oid)
        if obj is not None:
            if obj.label_yaw_rad is None:
                v.append(f"orient: label pose for {oid!r} is unknown; cannot aim at it")
            if call.args.get("goal") == "label_up" and obj.label_up_possible is False:
                v.append(
                    f"orient: {oid!r} needs a regrasp to put its label on top; a "
                    "tool-axis rotation cannot do it"
                )
    elif call.skill == "home":
        if ctx.held is not None:
            v.append(f"home: still holding {ctx.held!r}; place it first")
    return v


def apply_effect(call: SkillCall, result: SkillResult, ctx: PlanContext,
                 ttl_s: float = SCAN_TTL_S) -> None:
    """Advance the simulated state after a *successful* call."""
    if not result.ok:
        return
    if call.skill == "scan":
        ctx.fresh = True
        ctx.scanned = True
        ctx.stale_objects = set()
        for oid, raw in (result.outputs.get("objects") or {}).items():
            ctx.objects[oid] = raw if isinstance(raw, ObjectState) else ObjectState.from_dict(oid, raw)
    elif call.skill == "nudge":
        if result.code != "not_needed":
            ctx.stale_objects = set(ctx.stale_objects) | {str(call.args["object"])}
    elif call.skill == "grasp":
        ctx.held = str(call.args["object"])
        ctx.hold_verified = False
        ctx.placed = None
    elif call.skill == "verify_hold":
        ctx.hold_verified = True
    elif call.skill in ("place", "place_on"):
        ctx.held = None
        ctx.hold_verified = False
        ctx.placed = None
    elif call.skill == "place_in":
        ctx.placed = (str(ctx.held), str(call.args["container"]))
        ctx.held = None
        ctx.hold_verified = False


def apply_failure(call: SkillCall, result: SkillResult, ctx: PlanContext) -> None:
    """What a *failed* call proves about the world.

    Only one failure changes the model: ``verify_hold`` -> ``not_held`` means the
    jaws closed on nothing, so the hand is empty. Every other failure leaves the
    belief as it was (a failed place_in still counts as holding: no auto-release).
    """
    if result.ok:
        return
    if call.skill == "verify_hold" and result.code == "not_held":
        ctx.held = None
        ctx.hold_verified = False


def apply_effect_world(call: SkillCall, result: SkillResult, world: WorldState,
                       ttl_s: float = SCAN_TTL_S) -> None:
    """Advance the real world model after a successful call (used by the runner)."""
    ctx = world.context(ttl_s)
    apply_effect(call, result, ctx, ttl_s)
    if not result.ok:
        apply_failure(call, result, ctx)
    world.objects = ctx.objects
    world.held = ctx.held
    world.hold_verified = ctx.hold_verified
    world.placed = ctx.placed
    world.stale_objects = tuple(sorted(ctx.stale_objects))
    if call.skill == "scan" and result.ok:
        world.scan_age_s = 0.0


# --- prompt contract --------------------------------------------------------


def contract_text() -> str:
    """The skill registry as text for the planner prompt."""
    lines: List[str] = []
    for name, s in SKILLS.items():
        lines.append(f"- {name}: {s.summary}")
        if s.args:
            for a in s.args:
                bits = [f"    {a.name} ({a.kind})"]
                if a.description:
                    bits.append(f"- {a.description}")
                if a.minimum is not None or a.maximum is not None:
                    bits.append(f"[{a.minimum}, {a.maximum}]")
                if a.choices:
                    bits.append(f"one of {list(a.choices)}")
                if not a.required:
                    bits.append(f"default {a.default!r}")
                lines.append(" ".join(bits))
        else:
            lines.append("    (no arguments)")
        lines.append(f"    preconditions: {'; '.join(s.preconditions)}")
        lines.append(f"    failure modes: {', '.join(s.failure_modes)}")
        lines.append(f"    retryable: {'yes' if s.retryable else 'no -- needs a new observation or a different plan'}")
        if s.rescan_retries:
            lines.append(f"    after a scan() it may be re-issued {s.rescan_retries}x, only after "
                         f"failure codes: {', '.join(s.rescan_retry_codes)}")
    return "\n".join(lines)


def contract_json() -> Dict[str, Any]:
    """The registry as JSON, for tool-style prompts and tests."""
    return {
        name: {
            "summary": s.summary,
            "args": {a.name: a.describe() for a in s.args},
            "preconditions": list(s.preconditions),
            "failure_modes": list(s.failure_modes),
            "retryable": s.retryable,
            "rescan_retries": s.rescan_retries,
            "rescan_retry_codes": list(s.rescan_retry_codes),
        }
        for name, s in SKILLS.items()
    }


# --- backends ---------------------------------------------------------------


ORIENT_TARGET_YAW = {
    # Yaw of the label's reading direction in the body frame. "Up" means the
    # label reads away from the robot, which is what the head camera sees as
    # upright. This is the backend's geometry, not the planner's.
    "label_up": 0.0,
    "label_left": math.pi / 2.0,
    "label_right": -math.pi / 2.0,
    "label_down": math.pi,
}


class SkillBackend:
    """Interface every backend implements. One method per skill, typed.

    ``execute`` is the only entry point the runner uses: it checks
    preconditions against the live context, dispatches to the typed method,
    times it, and converts exceptions into a failed :class:`SkillResult` so a
    single bad skill cannot take down the run loop.
    """

    name = "base"

    def scan(self) -> SkillResult:  # pragma: no cover - interface
        raise NotImplementedError

    def move_to(self, target: str, speed: float = DEFAULT_SPEED) -> SkillResult:  # pragma: no cover
        raise NotImplementedError

    def grasp(self, object: str) -> SkillResult:  # noqa: A002 - matches skill arg  # pragma: no cover
        raise NotImplementedError

    def lift(self, dz: float) -> SkillResult:  # pragma: no cover
        raise NotImplementedError

    def place(self, target: str) -> SkillResult:  # pragma: no cover
        raise NotImplementedError

    def place_on(self, support: str) -> SkillResult:  # pragma: no cover
        raise NotImplementedError

    def place_in(self, container: str) -> SkillResult:  # pragma: no cover
        raise NotImplementedError

    def nudge(self, object: str, away_from: str) -> SkillResult:  # noqa: A002  # pragma: no cover
        raise NotImplementedError

    def verify_hold(self, object: str) -> SkillResult:  # noqa: A002  # pragma: no cover
        raise NotImplementedError

    def verify_placed(self, object: str, container: str) -> SkillResult:  # noqa: A002  # pragma: no cover
        raise NotImplementedError

    def orient(self, object: str, goal: str = "label_up") -> SkillResult:  # noqa: A002  # pragma: no cover
        raise NotImplementedError

    def home(self) -> SkillResult:  # pragma: no cover
        raise NotImplementedError

    def abort(self) -> SkillResult:  # pragma: no cover
        raise NotImplementedError

    def execute(self, call: SkillCall, ctx: PlanContext,
                ttl_s: float = SCAN_TTL_S) -> SkillResult:
        violations = check_call(call, ctx, ttl_s)
        if violations:
            return SkillResult(
                ok=False, skill=call.skill, code="precondition_failed",
                detail="; ".join(violations), evidence={"violations": violations},
            )
        fn = getattr(self, call.skill, None)
        if fn is None:
            return SkillResult(False, call.skill, "not_implemented",
                               f"{type(self).__name__} has no {call.skill}()")
        t0 = time.monotonic()
        try:
            result = fn(**dict(call.args))
        except SkillFailure as exc:
            result = SkillResult(False, call.skill, exc.code, exc.detail,
                                 dict(exc.evidence))
        except Exception as exc:  # noqa: BLE001 - a backend bug is a failed call
            result = SkillResult(False, call.skill, "exception",
                                 f"{type(exc).__name__}: {exc}")
        decl = SKILLS.get(call.skill)
        if not result.ok and decl is not None and result.code in decl.benign_codes:
            result = replace(result, ok=True)   # e.g. nudge not_needed: done, no effect
        return replace(result, duration_s=time.monotonic() - t0)


class FakeBackend(SkillBackend):
    """Scripted backend: no hardware, no ROS, deterministic.

    ``script`` maps a skill name to a queue of ``(ok, code, detail)`` tuples
    consumed in order; once a queue is empty the skill succeeds. ``scan``
    returns ``scan_objects`` if given, otherwise an empty observation.
    """

    name = "fake"

    def __init__(
        self,
        script: Optional[Dict[str, List[Tuple[bool, str, str]]]] = None,
        scan_objects: Optional[Dict[str, Dict[str, Any]]] = None,
        log: Optional[Any] = None,
    ) -> None:
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.scan_objects = scan_objects
        self.calls: List[SkillCall] = []
        self.events: List[Tuple[str, str, str]] = []
        self.log = log or (lambda _msg: None)

    def _record(self, skill: str) -> Optional[Tuple[bool, str, str]]:
        self.calls.append(SkillCall(skill, {}))
        queue = self.script.get(skill) or []
        if queue:
            ok, code, detail = queue.pop(0)
            self.events.append((skill, code, detail))
            return ok, code, detail
        return None

    def _ok(self, skill: str, detail: str = "", **evidence: Any) -> SkillResult:
        self.events.append((skill, "ok", detail))
        return SkillResult(True, skill, "ok", detail, evidence)

    def scan(self) -> SkillResult:
        scripted = self._record("scan")
        if scripted and not scripted[0]:
            return SkillResult(False, "scan", scripted[1], scripted[2])
        result = self._ok("scan", "observed", objects=dict(self.scan_objects or {}))
        return replace(result, outputs={"objects": dict(self.scan_objects or {})})

    def move_to(self, target: str, speed: float = DEFAULT_SPEED) -> SkillResult:
        scripted = self._record("move_to")
        if scripted and not scripted[0]:
            return SkillResult(False, "move_to", scripted[1], scripted[2])
        return self._ok("move_to", f"at {target}", target=target, speed=speed)

    def grasp(self, object: str) -> SkillResult:  # noqa: A002
        scripted = self._record("grasp")
        if scripted and not scripted[0]:
            return SkillResult(False, "grasp", scripted[1], scripted[2],
                               {"object": object})
        return self._ok("grasp", f"holding {object}", **{"object": object})

    def lift(self, dz: float) -> SkillResult:
        scripted = self._record("lift")
        if scripted and not scripted[0]:
            return SkillResult(False, "lift", scripted[1], scripted[2], {"dz": dz})
        return self._ok("lift", f"+{dz:.3f} m", dz=dz)

    def place(self, target: str) -> SkillResult:
        scripted = self._record("place")
        if scripted and not scripted[0]:
            return SkillResult(False, "place", scripted[1], scripted[2], {"target": target})
        return self._ok("place", f"released at {target}", target=target)

    def place_on(self, support: str) -> SkillResult:
        scripted = self._record("place_on")
        if scripted and not scripted[0]:
            return SkillResult(False, "place_on", scripted[1], scripted[2], {"support": support})
        return self._ok("place_on", f"released on {support}", support=support)

    def place_in(self, container: str) -> SkillResult:
        scripted = self._record("place_in")
        if scripted and not scripted[0]:
            return SkillResult(False, "place_in", scripted[1], scripted[2], {"container": container})
        return self._ok("place_in", f"released inside {container}", container=container)

    def nudge(self, object: str, away_from: str) -> SkillResult:  # noqa: A002
        scripted = self._record("nudge")
        if scripted and not scripted[0]:
            # not_needed is turned into a success by execute() (benign code)
            return SkillResult(False, "nudge", scripted[1], scripted[2],
                               {"object": object, "away_from": away_from})
        return self._ok("nudge", f"pushed {object} away from {away_from}", object=object,
                        away_from=away_from, simulated=True)

    def verify_hold(self, object: str) -> SkillResult:  # noqa: A002
        scripted = self._record("verify_hold")
        if scripted and not scripted[0]:
            return SkillResult(False, "verify_hold", scripted[1], scripted[2], {"object": object})
        return self._ok("verify_hold", f"holding {object}", object=object)

    def verify_placed(self, object: str, container: str) -> SkillResult:  # noqa: A002
        scripted = self._record("verify_placed")
        if scripted and not scripted[0]:
            return SkillResult(False, "verify_placed", scripted[1], scripted[2],
                               {"object": object, "container": container})
        return self._ok("verify_placed", f"{object} inside {container}", object=object,
                        container=container)

    def orient(self, object: str, goal: str = "label_up") -> SkillResult:  # noqa: A002
        scripted = self._record("orient")
        if scripted and not scripted[0]:
            return SkillResult(False, "orient", scripted[1], scripted[2], {"goal": goal})
        return self._ok("orient", f"{object} at {goal}", goal=goal)

    def home(self) -> SkillResult:
        scripted = self._record("home")
        if scripted and not scripted[0]:
            return SkillResult(False, "home", scripted[1], scripted[2])
        return self._ok("home", "at home")

    def abort(self) -> SkillResult:
        scripted = self._record("abort")
        if scripted and not scripted[0]:
            return SkillResult(False, "abort", scripted[1], scripted[2])
        return self._ok("abort", "stopped")

    def approach_only(self, object: str) -> Dict[str, Any]:  # noqa: A002
        scripted = self._record("approach_only")
        if scripted and not scripted[0]:
            raise SkillFailure("grasp", scripted[1], scripted[2], object_id=object)
        self.events.append(("approach_only", "ok", object))
        return {"object": object, "simulated": True}


def release_poses(T_current: Any, support_xyz: Sequence[float], support_top_z: float, held_offset_m: float,
                  *, drop_m: float = 0.010, approach_m: float = 0.06) -> Tuple[Any, Any]:
    """(release, above-release) TCP poses for place_on, in the current tool orientation."""
    import numpy as np

    T = np.asarray(T_current, dtype=np.float64).copy()
    T[0, 3], T[1, 3] = float(support_xyz[0]), float(support_xyz[1])
    T[2, 3] = float(support_top_z) + float(held_offset_m) + float(drop_m)
    above = T.copy()
    above[2, 3] += float(approach_m)
    return T, above


# an object at least this far from a container needs no nudge before its grasp (palm 20 mm + hand half-width)
NUDGE_NOT_NEEDED_GAP_M = 0.060


class RealBackend(SkillBackend):
    """Hardware-facing backend. Untested on the robot (no CAN adapters fitted).

    This is also the required composition point: ``grasp`` is **not**
    reimplemented here, it runs the existing closed-loop pick from
    :mod:`pipeline.autonomy` (perceive -> plan -> close -> verify grasp ->
    verify lift -> retry). The plan layer adds ordering and recovery; it does
    not add a second definition of what a grasp is.

    Poses are resolved here, from world-state regions, never accepted from the
    planner. ``orient`` rotates about the body Z axis at the current TCP, which
    is only correct for a top-down grasp; it refuses otherwise.
    """

    name = "real"

    def __init__(
        self,
        *,
        executor: Any,
        perceive: Any,
        hand_eye: Dict[str, Any],
        world: WorldState,
        arm: str = "left",
        velocity_scale: float = DEFAULT_SPEED,
        acceleration_scale: float = DEFAULT_SPEED,
        labeller: Optional[Any] = None,
        log: Any = print,
        box: Optional[Any] = None,
        T_place: Optional[Any] = None,
        support_z: Optional[Any] = None,
        plan_only: bool = False,
        hold_check: Optional[Any] = None,
        placed_check: Optional[Any] = None,
        box_geometry: Optional[Any] = None,
    ) -> None:
        from .pickup_guard import check_executor
        check_executor(executor)
        self.executor = executor
        # () -> {"held": bool, ...}: gripper width/effort read (motion stack)
        self.hold_check = hold_check
        # (object, container) -> {"inside": bool, ...}: perception after release
        self.placed_check = placed_check
        # container_id -> {"centre_xyz", "yaw_rad", "inner_l_m", "inner_w_m", "wall_m",
        # "floor_z", "rim_z"} from box perception; None/missing -> no_container_geometry
        self.box_geometry = box_geometry
        # dry run: grasp() chooses and plans the pick (cuRobo + guards with a CuroboPickExecutor),
        # records it and stops the plan there; nothing is sent to the arm
        self.plan_only = bool(plan_only)
        if box is not None and getattr(box, "dry_run_only", False) and not self.plan_only:
            raise ValueError(f"workspace {getattr(box, 'name', box)!r} is a dry-run extension: it needs the user's "
                             f"approval before any motion (use the approved WorkspaceBox)")
        # callable -> table top z (m); needed to know how far above its bottom an
        # object was gripped, which sets the release height for place_on
        self.support_z = support_z
        self._held_offset: Optional[float] = None
        # Workspace for grasp ranking; pass one derived from the static table
        # (table_guard.workspace_zmin) so candidates under the table are dropped
        # before planning rather than refused after.
        self.box = box
        self.perceive = perceive
        self.hand_eye = hand_eye
        self.world = world
        self.arm = arm
        self.velocity_scale = float(velocity_scale)
        self.acceleration_scale = float(acceleration_scale)
        self.labeller = labeller or (lambda seg_id, cands: f"obj_{seg_id}")
        self.log = log
        self._last_pose: Optional[Any] = None  # 4x4, numpy
        # Studio pickup safety: on an uncertain hold, never open, retreat or retry.
        self.hold_on_uncertain = False
        self.studio_target: Optional[Dict[str, Any]] = None
        self.held_record_path: Optional[Any] = None
        self._pending_held: Optional[Dict[str, Any]] = None
        self._hold_uncertain = False
        self.held_record: Optional[Dict[str, Any]] = None

    # -- helpers -----------------------------------------------------------

    def _T(self, xyz: Sequence[float], yaw: float = 0.0) -> Any:
        import numpy as np

        c, s = math.cos(float(yaw)), math.sin(float(yaw))
        T = np.eye(4)
        T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = np.asarray(xyz, dtype=np.float64)
        return T

    def _region_T(self, name: str) -> Any:
        region = self.world.regions.get(name)
        if region is None:
            raise SkillFailure("move_to", "unknown_region",
                               f"{name!r} is not a known region: {sorted(self.world.regions)}")
        return self._T(region.xyz, region.yaw_rad)

    def _prompt_for(self, oid: str) -> str:
        obj = self.world.objects.get(oid)
        return obj.label if obj is not None and obj.label else oid

    # -- skills ------------------------------------------------------------

    def scan(self) -> SkillResult:
        perception = self.perceive("", attempt=1, purpose="scan")
        import numpy as np

        objects: Dict[str, Dict[str, Any]] = {}
        by_seg: Dict[str, List[Any]] = {}
        for cand in getattr(perception, "candidates", []) or []:
            by_seg.setdefault(str(cand.seg_id), []).append(cand)
        segments = getattr(perception, "segments", None) or {}
        for seg_id, cands in by_seg.items():
            pts = np.stack([np.asarray(c.T_base, dtype=np.float64)[:3, 3] for c in cands])
            centroid = np.median(pts, axis=0)
            oid = self.labeller(seg_id, cands)
            seg = segments.get(str(seg_id), {})
            objects[oid] = {
                "label": oid,
                "xyz": [float(v) for v in seg.get("xyz", centroid)],
                "yaw_rad": float(seg.get("yaw_rad", 0.0)),
                "width_m": cands[0].width_m,
                "visible": True,
                "graspable": True,
                "label_yaw_rad": seg.get("label_yaw_rad"),
                "top_z": seg.get("top_z"),
                # a label seen from the head camera is on the top face; a
                # tool-axis rotation can then aim it. Not seen -> unknown.
                "label_up_possible": True if seg.get("label_yaw_rad") is not None else None,
            }
        # Seen but not graspable (e.g. a tape roll wider than the jaws): still part
        # of the world, so it can be a place_on support or an obstacle to reason about.
        for seg_id, seg in segments.items():
            if seg_id in by_seg or any(w in str(seg.get("label", "")).lower() for w in ("label", "sticker")):
                continue
            oid = self.labeller(seg_id, [])
            objects[oid] = {
                "label": oid,
                "xyz": [float(v) for v in seg.get("xyz", (0.0, 0.0, 0.0))],
                "yaw_rad": float(seg.get("yaw_rad", 0.0)),
                "width_m": None,
                "visible": True,
                "graspable": False,
                "top_z": seg.get("top_z"),
            }
        if not objects:
            return SkillResult(False, "scan", "no_objects_found",
                               "perception returned no candidates",
                               {"run_dir": str(getattr(perception, "run_dir", ""))})
        self.world.scan_age_s = 0.0
        return SkillResult(True, "scan", "ok", f"{len(objects)} object(s)",
                           {"run_dir": str(getattr(perception, "run_dir", ""))},
                           outputs={"objects": objects})

    def _unfold_if_hanging(self) -> None:
        """From hanging the hand is under the table top and every work move would
        sweep it up through the desk. A no-op once the arm is up."""
        unfold = getattr(self.executor, "unfold_if_needed", None)
        if callable(unfold):
            home = self.world.regions.get("home")
            unfold(home.xyz) if home is not None else unfold()

    def _refuse_uncertain_motion(self, skill: str) -> None:
        if self._hold_uncertain:
            raise SkillFailure(skill, "hold_uncertain",
                               "The hand may hold something. Hold position; only a supported unload or abort is allowed")

    def move_to(self, target: str, speed: float = DEFAULT_SPEED) -> SkillResult:
        self._refuse_uncertain_motion("move_to")
        self._unfold_if_hanging()
        T = self._region_T(target)
        self.executor.move("move_to", T)
        self._last_pose = T
        return SkillResult(True, "move_to", "ok", f"at {target}", {"target": target})

    def grasp(self, object: str) -> SkillResult:  # noqa: A002
        from pipeline import autonomy

        if self._hold_uncertain:
            raise SkillFailure("grasp", "hold_uncertain",
                               "The hand may still hold something. No further grasp, opening or retry",
                               object_id=object)
        if object not in self.world.objects and self.world.objects:
            raise SkillFailure("grasp", "object_not_in_view",
                               f"{object!r} is not in the world state",
                               evidence={"known": sorted(self.world.objects)},
                               object_id=object)
        extra = {} if self.box is None else {"box": self.box}
        try:
            from pipeline.scene_cache import scene_key
            self.executor.scene_key = scene_key(self.world.objects)
        except Exception:  # noqa: BLE001 - a cache key is optional; the plan is not
            self.executor.scene_key = None
        self._preplanned_place = None
        if self.full_set_container() is not None:
            # the whole task is planned before the grasp moves anything (lift, carry, drop for THIS grasp)
            extra["pre_motion_check"] = self._full_set_check(object)
        if self.plan_only:
            loop = autonomy.AutonomyLoop(perceive=self.perceive, execute=self.executor, hand_eye=self.hand_eye,
                                         place=False, velocity_scale=self.velocity_scale,
                                         acceleration_scale=self.acceleration_scale, log=self.log, **extra)
            cand, plan, how = loop.plan_only(self._prompt_for(object))
            evidence = {"object": object, "planner": getattr(self.executor, "planner_name", "moveit"),
                        "selection": how}
            if cand is not None:
                evidence["grasp_tcp_xyz"] = [round(float(v), 4) for v in plan.grasp[:3, 3]]
                evidence["width_mm"] = None if cand.width_m is None else round(float(cand.width_m) * 1e3, 1)
            if getattr(self, "dry_full", False):
                # whole-task dry run (scripts/pick_place_trials.py): the grasp is planned, not executed,
                # and the plan carries on so place_in and home are planned too
                if cand is None:
                    raise SkillFailure("grasp", "no_plan", f"dry run: no plannable grasp for {object}: "
                                       f"{how.get('reason')}", evidence=evidence, object_id=object)
                self._grasp_plan, self._grasp_cand, self._grasp_object = plan, cand, object
                self._last_pose = plan.named()["lift"]
                if self.support_z is not None:
                    self._held_offset = float(plan.grasp[2, 3]) - float(self.support_z())
                return SkillResult(True, "grasp", "ok", f"dry run: grasp of {object} planned, not executed",
                                   evidence)
            raise StagedStop(cand is not None,
                             (f"dry run: grasp of {object} planned, nothing executed" if cand is not None
                              else f"dry run: no plannable grasp for {object}: {how.get('reason')}"), evidence)
        self._unfold_if_hanging()
        loop = autonomy.AutonomyLoop(
            perceive=self.perceive,
            execute=self.executor,
            hand_eye=self.hand_eye,
            place=False,
            velocity_scale=self.velocity_scale,
            acceleration_scale=self.acceleration_scale,
            log=self.log,
            hold_on_uncertain=self.hold_on_uncertain,
            **extra,
        )
        result = loop.run(prompt=self._prompt_for(object))
        payload = result.to_dict()
        if not result:
            if result.reason == "hold_uncertain":
                self._hold_uncertain = True       # sticky: no later skill call may retry or open
                self._last_pose = None
            raise SkillFailure("grasp", result.reason or "grasp_failed",
                               f"autonomy loop: {result.reason}",
                               evidence=payload, object_id=object)
        # The loop's last successful attempt carries the committed lift pose;
        # that is the only pose this layer can trust without its own FK.
        try:
            plan = result.attempts[-1].plan
            cand = result.attempts[-1].candidate
            self._grasp_plan, self._grasp_cand, self._grasp_object = plan, cand, object
            self._last_pose = plan.named()["lift"]
            if self.support_z is not None:
                self._held_offset = float(plan.grasp[2, 3]) - float(self.support_z())
            self._pending_held = None
            if self.studio_target is not None and not self.plan_only:
                self._pending_held = self._bind_held(plan, cand, loop.selected_perception)
        except Exception as exc:  # noqa: BLE001 - pose is optional; lift will refuse
            self._last_pose = None
            self._pending_held = None
            self.log(f"held geometry not recorded: {exc}")
        return SkillResult(True, "grasp", "ok", f"holding {object}", payload)

    def _bind_held(self, plan: Any, cand: Any, perception: Any) -> Optional[Dict[str, Any]]:
        """Envelope bound to the confirmed target, measured in the capture of the executed grasp."""
        from .pick_target import held_record
        t = self.studio_target
        if not isinstance(t, dict) or perception is None or cand is None:
            return None
        if str(cand.seg_id) != str(int(t["segment"]) - 1):
            raise ValueError("Executed grasp is not the confirmed segment")
        seg = (getattr(perception, "segments", None) or {}).get(str(cand.seg_id))
        if seg is None:
            raise ValueError("No measured segment for the confirmed object")
        table_top_z = float(self.support_z()) if callable(self.support_z) else float(self.support_z)
        rec = held_record(t, seg, plan.grasp, table_top_z)
        self.log(f"confirmed object measured: {rec['size_m']} in TCP {rec['centre_tcp_m']}")
        return rec

    def approach_only(self, object: str) -> Dict[str, Any]:  # noqa: A002
        """Go to the pregrasp above ``object``, measure the sag there, send nothing more."""
        from pipeline import autonomy

        if object not in self.world.objects and self.world.objects:
            raise SkillFailure("grasp", "object_not_in_view",
                               f"{object!r} is not in the world state", object_id=object)
        self._unfold_if_hanging()
        extra = {} if self.box is None else {"box": self.box}
        loop = autonomy.AutonomyLoop(
            perceive=self.perceive, execute=self.executor, hand_eye=self.hand_eye, place=False,
            velocity_scale=self.velocity_scale, acceleration_scale=self.acceleration_scale,
            log=self.log, **extra)
        candidate, plan, how = loop.approach(self._prompt_for(object))
        evidence: Dict[str, Any] = {"object": object, "grasp_variant": how.get("variant"),
                                    "joint_margin_rad": how.get("margin_rad")}
        obj = self.world.objects.get(object)
        measure = getattr(self.executor, "sag_report", None)
        if callable(measure):
            evidence["sag"] = measure(plan.grasp, object_top_z=None if obj is None else obj.top_z)
        return evidence

    def lift(self, dz: float) -> SkillResult:
        import numpy as np

        self._refuse_uncertain_motion("lift")
        if self._last_pose is None:
            raise SkillFailure("lift", "no_pose",
                               "current TCP pose is unknown; cannot lift relative to it")
        T = np.asarray(self._last_pose, dtype=np.float64).copy()
        T[2, 3] += float(dz)
        self.executor.move("lift", T)
        self._last_pose = T
        extra: Dict[str, Any] = {"dz": dz}
        if self._pending_held is not None:
            try:
                rec = dict(self._pending_held)
                finger = self.executor.finger_position()
                f = float(finger)
                if not np.isfinite(f):
                    raise ValueError("finger position is not finite")
                rec["finger_m"] = round(f, 5)
                from .pick_target import valid_held
                if not valid_held(rec, self.studio_target, self.studio_target["name"]):
                    raise ValueError("held envelope does not match the confirmed object")
                self.held_record = rec
                if self.held_record_path is not None:
                    from pathlib import Path
                    import json
                    p = Path(self.held_record_path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_suffix(".tmp")
                    tmp.write_text(json.dumps(rec, allow_nan=False))
                    tmp.replace(p)
                extra["held"] = True
            except Exception as exc:  # noqa: BLE001 - the lift itself succeeded; Studio will refuse weighing
                self.held_record = None
                self.log(f"held geometry not written: {exc}")
        return SkillResult(True, "lift", "ok", f"+{dz:.3f} m", extra)

    def place(self, target: str) -> SkillResult:
        self._refuse_uncertain_motion("place")
        T = self._region_T(target)
        self.executor.move("place", T)
        opened = self.executor.open_gripper()
        if not opened:
            raise SkillFailure("place", "release_failed",
                               f"gripper did not confirm release: {opened!r}")
        self._last_pose = T
        return SkillResult(True, "place", "ok", f"released at {target}",
                           {"target": target, "verified": False})

    def place_on(self, support: str, *, drop_m: float = 0.010, approach_m: float = 0.06) -> SkillResult:
        self._refuse_uncertain_motion("place_on")
        """Release the held object just above the support's measured top.

        TCP z = support top + (grasp TCP z - table top) + drop: the held object's
        bottom ends ``drop_m`` above the support. Approach and retreat are
        vertical, ``approach_m`` above the release pose. Orientation: the current
        tool orientation (the object keeps the yaw it was picked with).
        """
        import numpy as np

        sup = self.world.objects.get(support)
        if sup is None:
            raise SkillFailure("place_on", "unknown_object", f"{support!r} is not in the world state",
                               evidence={"known": sorted(self.world.objects)}, object_id=support)
        if sup.top_z is None or self._held_offset is None:
            raise SkillFailure("place_on", "no_support_geometry",
                               f"support top ({sup.top_z}) or grip height ({self._held_offset}) unknown",
                               object_id=support)
        current = self._T(sup.xyz, 0.0) if self._last_pose is None else self._last_pose
        T, above = release_poses(current, sup.xyz, sup.top_z, self._held_offset,
                                 drop_m=drop_m, approach_m=approach_m)
        self.executor.move("place_above", above)
        self.executor.move("place", T)
        opened = self.executor.open_gripper()
        if not opened:
            raise SkillFailure("place_on", "release_failed", f"gripper did not confirm release: {opened!r}")
        self.executor.move("retreat_up", above)
        self._last_pose = above
        return SkillResult(True, "place_on", "ok", f"released on {support}",
                           {"support": support, "release_z": round(float(T[2, 3]), 4),
                            "support_top_z": round(float(sup.top_z), 4),
                            "grip_height_m": round(self._held_offset, 4), "verified": False})

    def _plan_place_for(self, container: str, plan: Any, cand: Any, object_id: str) -> Tuple[Any, Any, Any, Any]:
        """Plan (never execute) the drop of ``object_id`` held by grasp ``plan`` into ``container``:
        (box, held, held_info, place plan). Raises SkillFailure when the box or the hold cannot be modelled."""
        from .gripper_check import q_from_gap
        from .place_box import BoxGeometry, HeldObject

        if self.box_geometry is None:
            raise SkillFailure("place_in", "no_container_geometry", "no box_geometry hook is configured",
                               object_id=container)
        geo = self.box_geometry(container)
        if not geo:
            raise SkillFailure("place_in", "no_container_geometry", f"no geometry for {container!r}",
                               object_id=container)
        try:
            box = BoxGeometry.from_dict(container, dict(geo))
        except ValueError as exc:
            raise SkillFailure("place_in", "no_container_geometry", str(exc), object_id=container) from exc
        try:
            from pipeline.scene_cache import scene_key
            self.executor.scene_key = scene_key(self.world.objects)
        except Exception:  # noqa: BLE001
            self.executor.scene_key = None
        planner = getattr(self.executor, "plan_place", None)
        if not callable(planner):
            raise SkillFailure("place_in", "unreachable", "place_in needs the cuRobo planner (--planner curobo)",
                               object_id=container)
        label = self._prompt_for(object_id)
        top = float(self.support_z()) if self.support_z is not None else float(plan.grasp[2, 3])
        try:
            held = HeldObject.from_grasp(label, plan.grasp, top, width_m=None if cand is None else cand.width_m)
        except ValueError as exc:
            raise SkillFailure("place_in", "unreachable", str(exc), object_id=container) from exc
        held_info = self._held_middle_offset(plan.grasp, cand, held)
        widths = [w for w in (held.width, None if cand is None else cand.width_m) if w]
        pp = planner(box, held, run_dir=getattr(self.perceive, "last_run", None),
                     finger_q=q_from_gap(min(widths)) if widths else None)
        return box, held, held_info, pp

    def full_set_container(self) -> Optional[str]:
        """The container the current task drops into (``full_set_target``), if it is in the world state."""
        c = getattr(self, "full_set_target", None)
        if c and (not self.world.objects or c in self.world.objects):
            return c
        if getattr(self, "full_set", False):
            for oid in self.world.objects:
                if any(w in oid for w in ("box", "bin", "tray", "crate")):   # run_instruction.CONTAINER_WORDS
                    return oid
        return None

    def _full_set_check(self, object_id: str) -> Any:
        """``AutonomyLoop.pre_motion_check`` for a pick that ends in ``place_in``: plan the drop for this grasp
        before the grasp moves anything. Refused -> the cached grasp is dropped so the loop re-plans it."""
        import numpy as np

        container = self.full_set_container()

        def check(cand: Any, plan: Any) -> Tuple[bool, str]:
            if container is None:
                return True, "no container: grasp only"
            try:
                box, held, held_info, pp = self._plan_place_for(container, plan, cand, object_id)
            except SkillFailure as exc:
                pp, why = None, f"{exc.code}: {exc}"
            if pp is not None and pp.ok:
                self._preplanned_place = {"container": container, "grasp_T": np.asarray(plan.grasp).copy(),
                                          "box": box, "held": held, "held_info": held_info, "pp": pp}
                return True, "drop planned and guarded for this grasp"
            why = why if pp is None else f"{pp.code}: {pp.reason}"
            self._full_set_refusals = getattr(self, "_full_set_refusals", []) + [why[:200]]
            store = getattr(self.executor, "_cache_store", None)
            if isinstance(store, dict):
                store["grasp"] = None                   # a cached grasp is not offered again
            return False, f"drop refused for this grasp ({why[:160]})"

        return check

    def place_in(self, container: str) -> SkillResult:
        self._refuse_uncertain_motion("place_in")
        """Release the held object inside ``container`` (``pipeline/place_box.py``, cuRobo planner).

        carry -> pre-place over the opening -> descend -> open -> retreat over the opening. Every
        phase is planned before anything moves, with the object attached in cuRobo and the box in
        the world, and every phase passes the trajectory guard with the box walls added and the
        held object's own clearance. The clearances are fixed here; nothing in the plan can lower
        them. A refusal happens before motion, with the object still held."""
        import math

        from .place_box import BoxGeometry, HeldObject

        plan = getattr(self, "_grasp_plan", None)
        if plan is None:
            raise SkillFailure("place_in", "nothing_held", "no grasp was made by this backend", object_id=container)
        import numpy as np

        pre = getattr(self, "_preplanned_place", None)
        if pre is not None and pre.get("container") == container and np.allclose(pre["grasp_T"], plan.grasp):
            # planned and guarded with the grasp, before the grasp moved anything (full set); reused as is
            box, held, held_info, pp = pre["box"], pre["held"], pre["held_info"], pre["pp"]
            self.executor.place_plan = pp
            self._preplanned_place = None
        else:
            box, held, held_info, pp = self._plan_place_for(container, plan, getattr(self, "_grasp_cand", None),
                                                            getattr(self, "_grasp_object", "") or "")
        evidence = {"box": box.to_dict(), "held": {**held.to_dict(), "offset": held_info}, "place_plan": pp.to_dict()}
        if not pp.ok:
            raise SkillFailure("place_in", pp.code or "unreachable", pp.reason, evidence=evidence,
                               object_id=container)
        tgt = pp.target
        evidence.update(release_z=round(float(tgt.T_release[2, 3]), 4),
                        release_object_bottom_z=round(tgt.release_bottom_z, 4),
                        clearance_m=round(tgt.opening_margin_m, 4), box_id=box.box_id,
                        yaw_deg=round(math.degrees(tgt.yaw), 1), plan_ms=round(pp.plan_ms, 1))
        if getattr(pp, "merged_hold", False):
            self.executor.move("carry", tgt.T_release)          # one guarded leg home -> release
        else:
            if getattr(tgt, "T_via", None) is not None and "carry_via" in pp.legs:
                self.executor.move("carry_via", tgt.T_via)
            self.executor.move("carry", tgt.T_pre)
            self.executor.move("place_descend", tgt.T_release)
        opened = self.executor.open_gripper()
        if not opened:
            raise SkillFailure("place_in", "release_failed", f"gripper did not confirm the release: {opened!r}",
                               evidence=evidence, object_id=container)
        if not getattr(pp, "merged_return", False):
            self.executor.move("place_retreat", tgt.T_pre)
            self.executor.move("place_exit", tgt.T_pre)
        self._last_pose = tgt.T_pre
        self._grasp_plan = None
        self._placed = {"box": box, "held": held, "target": tgt, "plan": pp}
        return SkillResult(True, "place_in", "ok", f"released in {container}", evidence)

    def _held_middle_offset(self, T_grasp: Any, cand: Any, held: Any) -> Dict[str, Any]:
        """Move the held object's middle off the TCP to where it was gripped (along tool X).

        A long object is often gripped near one end (the remote at its near end, ~55 mm from the
        middle); a centred model would put the dropped object that far from where it really lands.
        From the grasped segment's points in the capture; no change if they are not available."""
        import numpy as np

        run_dir = getattr(self.perceive, "last_run", None)
        sid = getattr(cand, "seg_id", None)
        if run_dir is None or sid is None:
            return {"applied": False, "reason": "no capture or segment for the grasp"}
        try:
            from pathlib import Path as _P

            from . import calib as calib_mod
            from .grasp_sampler import mask_points
            from .obstacles import load_T_body_cam
            from .place_box import held_offset_along_tool

            rd = _P(run_dir)
            depth, params = calib_mod.load_capture_depth(rd)
            K = calib_mod.get_rectified_K(params)
            seg = np.load(rd / "sam2" / "segmap.npy")
            body = mask_points(depth, seg == int(sid), K, load_T_body_cam(None), stride=2)[0]
            if len(body) < 30:
                return {"applied": False, "reason": f"only {len(body)} segment points"}
            info = held_offset_along_tool(T_grasp, body, held.length)
        except Exception as exc:  # noqa: BLE001 - the centred model stays; say so
            return {"applied": False, "reason": f"{type(exc).__name__}: {exc}"}
        # the middle, clipped to the object (a grasp is never past its end), and its length along the segment axis
        tx = np.asarray(T_grasp, dtype=np.float64)[:2, 0]
        tx = tx / max(1e-9, float(np.linalg.norm(tx)))
        mid = np.asarray(T_grasp, dtype=np.float64)[:2, 3] + np.asarray(info["major_xy"]) * info["offset_m"] \
            if abs(info["raw_offset_m"] - info["offset_m"]) > 1e-9 else np.asarray(info["middle_xy"])
        held.reanchor(T_grasp, mid, info["major_xy"])
        held.dims_source += (f"; middle {info['offset_m'] * 1e3:+.0f} mm from the grasp, length axis "
                             f"{info['major_vs_tool_x_deg']:.0f} deg from tool X (segment)")
        return {"applied": True, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}}

    def nudge(self, object: str, away_from: str) -> SkillResult:  # noqa: A002
        self._refuse_uncertain_motion("nudge")
        """Push ``object`` clear of ``away_from``'s wall with the closed gripper (motion stack).

        Direction and distance are chosen here (``pipeline.nudge``), never by the plan. ``not_needed``
        when the object already has ``NUDGE_NOT_NEEDED_GAP_M`` to the container. The plan is checked
        completely before anything moves (``CuroboPickExecutor.plan_nudge``): approach, descend, push,
        lift and the way home are collision-free (closed fingers) and guarded. After a real push the plan
        must scan again: the object's pose comes from perception, never from the push model. In a dry
        run the ``nudge_simulator`` hook (if set) provides the predicted post-push capture."""
        import numpy as np

        from .nudge import PUSH_DISTANCE_M

        planner = getattr(self.executor, "plan_nudge", None)
        if not callable(planner):
            raise SkillFailure("nudge", "not_implemented", "nudge needs the cuRobo planner (--planner curobo)",
                               object_id=object)
        run_dir = getattr(self.perceive, "last_run", None)
        labels = dict(getattr(self.perceive, "last_labels", {}) or {})
        lab = getattr(self.perceive, "labeller", None)

        def seg_of(oid: str) -> Optional[int]:
            for sid in labels:
                if callable(lab) and lab(sid, None) == oid:
                    return int(sid)
            tail = str(oid).rsplit("_", 1)[-1]
            return int(tail) if tail.isdigit() and tail in labels else None

        obj_seg, box_seg = seg_of(object), seg_of(away_from)
        if run_dir is None or obj_seg is None or box_seg is None:
            raise SkillFailure("nudge", "no_push_plan", f"no segment for {object!r} or {away_from!r} in the last capture",
                               object_id=object)
        geo = self.box_geometry(away_from) if self.box_geometry is not None else None
        if not geo:
            raise SkillFailure("nudge", "no_container_geometry", f"no geometry for {away_from!r}", object_id=object)
        from .place_box import BoxGeometry

        box = BoxGeometry.from_dict(away_from, dict(geo))
        from .place_box import known_dims

        dims = known_dims(self._prompt_for(object))
        pp = planner(run_dir, obj_seg, box_seg, box, zone=self.box, not_needed_gap_m=NUDGE_NOT_NEEDED_GAP_M,
                     object_height_m=None if dims is None else dims[2])
        evidence = {"nudge_plan": pp.to_dict()}
        if pp.code == "not_needed":
            return SkillResult(False, "nudge", "not_needed", f"{object}: {pp.reason}; no push needed", evidence)
        if not pp.ok:
            raise SkillFailure("nudge", pp.code or "no_push_plan", pp.reason, evidence=evidence, object_id=object)
        close = getattr(self.executor, "close_gripper", None)
        if callable(close):
            close(0.0)                                   # fully closed: the fingertips push, nothing is held
        for name in ("nudge_approach", "nudge_descend", "nudge_push", "nudge_lift", "nudge_home"):
            self.executor.move(name, None)
        push = pp.push
        evidence.update(direction=[round(float(v), 4) for v in push.direction], distance_m=push.distance_m,
                        predicted_centre_xy=[round(float(v), 4) for v in push.predicted_centre],
                        predicted_yaw_deg=round(math.degrees(push.predicted_yaw), 1), simulated=bool(self.plan_only))
        sim = getattr(self, "nudge_simulator", None)
        if self.plan_only and callable(sim):
            evidence["simulated_capture"] = str(sim(run_dir, obj_seg, np.asarray(push.predicted_centre) -
                                                    np.asarray(pp.checks["object"]["centre_xy"])))
            evidence["label"] = "nudge simulated"
        self._last_pose = None
        return SkillResult(True, "nudge", "ok", f"pushed {object} {push.distance_m * 1e3:.0f} mm away from {away_from}"
                           + (" (nudge simulated)" if self.plan_only else ""), evidence)

    def verify_hold(self, object: str) -> SkillResult:  # noqa: A002
        if self.hold_check is None:
            raise SkillFailure("verify_hold", "hold_uncertain",
                               "no hold_check is configured; cannot prove the hold", object_id=object)
        reading = dict(self.hold_check() or {})
        held = reading.get("held")
        if held is True:
            return SkillResult(True, "verify_hold", "ok", f"holding {object}", reading)
        if held is False and reading.get("empty_certain", True):
            raise SkillFailure("verify_hold", "not_held", f"the jaws closed on nothing: {reading}",
                               evidence=reading, object_id=object)
        raise SkillFailure("verify_hold", "hold_uncertain", f"hold not proven: {reading}",
                           evidence=reading, object_id=object)

    def verify_placed(self, object: str, container: str) -> SkillResult:  # noqa: A002
        if self.placed_check is None:
            raise SkillFailure("verify_placed", "no_verifier",
                               "no placed_check is configured; the place is unverified",
                               object_id=object)
        reading = dict(self.placed_check(object, container) or {})
        if reading.get("inside") is True:
            return SkillResult(True, "verify_placed", "ok", f"{object} inside {container}", reading)
        code = "not_observed" if reading.get("inside") is None else "not_in_container"
        raise SkillFailure("verify_placed", code, f"{object} not confirmed inside {container}: {reading}",
                           evidence=reading, object_id=object)

    def orient(self, object: str, goal: str = "label_up") -> SkillResult:  # noqa: A002
        self._refuse_uncertain_motion("orient")
        import numpy as np

        obj = self.world.objects.get(object)
        if obj is None or obj.label_yaw_rad is None:
            raise SkillFailure("orient", "no_label_pose",
                               f"label pose for {object!r} is unknown",
                               object_id=object)
        if self._last_pose is None:
            raise SkillFailure("orient", "no_pose", "current TCP pose is unknown")
        R = np.asarray(self._last_pose, dtype=np.float64)[:3, :3]
        approach = R[:, 2]
        if float(-approach[2]) < 0.7:
            raise SkillFailure("orient", "goal_needs_regrasp",
                               "tool axis is not vertical; a body-Z rotation would "
                               "not rotate the object as intended",
                               object_id=object)
        target_yaw = ORIENT_TARGET_YAW.get(goal)
        if target_yaw is None:
            raise SkillFailure("orient", "unsupported_goal", f"unknown goal {goal!r}")
        delta = math.atan2(math.sin(target_yaw - obj.label_yaw_rad),
                           math.cos(target_yaw - obj.label_yaw_rad))
        c, s = math.cos(delta), math.sin(delta)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        T = np.asarray(self._last_pose, dtype=np.float64).copy()
        T[:3, :3] = Rz @ R
        self.executor.move("orient", T)
        self._last_pose = T
        return SkillResult(True, "orient", "ok",
                           f"rotated {math.degrees(delta):.1f} deg about tool axis",
                           {"delta_rad": delta, "goal": goal, "verified": False})

    def home(self) -> SkillResult:
        if self._hold_uncertain:
            return SkillResult(False, "home", "hold_uncertain",
                               "The hand may hold something. Holding position for a supported unload")
        self._unfold_if_hanging()
        if "home" in self.world.regions:
            T = self._region_T("home")
            self.executor.move("home", T)
            self._last_pose = T
            return SkillResult(True, "home", "ok", "at home")
        self.executor.retreat()
        self._last_pose = None
        return SkillResult(True, "home", "ok", "retreated along the approach axis")

    def abort(self) -> SkillResult:
        self.executor.abort()
        return SkillResult(True, "abort", "ok", "stopped")


class OperatorStop(Exception):
    """The operator declined a step. Propagates out of the runner on purpose."""


RAISED_ARM_WARNING = ("WARNING: do not stop bring-up while the arm is raised: the motors go limp and it falls. "
                      "Bring it down first with: python3 scripts/fold_arm.py")


NO_UNASKED_HOME = "not sent: after a failure the arm holds where it is, the operator decides the next move"


class StagedStop(BaseException):
    """A run ending where it was told to, or short of it. Not a failure to recover from.

    A BaseException so that nothing on the way out takes it for one: not
    ``SkillBackend.execute``, the retrying backend, or the plan runner, whose
    recovery re-plans and sends the arm home. The arm stays where it is.
    """

    def __init__(self, reached: bool, reason: str, evidence: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(reason)
        self.reached = bool(reached)
        self.reason = reason
        self.evidence = dict(evidence or {})


class StopAtPregrasp(SkillBackend):
    """First-run mode: run the plan up to the pregrasp of its grasp, then stop for good.

    ``scan`` and ``home`` pass through, ``grasp`` becomes ``approach_only``, and
    any other skill or any failure ends the run where the arm is. Every exit is a
    :class:`StagedStop`, so no later skill, retry, re-plan or stop-path motion can follow.
    """

    name = "stop_at_pregrasp"
    PASS_THROUGH = ("scan", "home")

    def __init__(self, inner: SkillBackend, *, log: Any = print) -> None:
        self.inner = inner
        self.log = log

    def execute(self, call: SkillCall, ctx: PlanContext,
                ttl_s: float = SCAN_TTL_S) -> SkillResult:
        if call.skill in self.PASS_THROUGH:
            result = self.inner.execute(call, ctx, ttl_s)
            if not result.ok:
                raise StagedStop(False, f"{call.render()} failed before the pregrasp: "
                                        f"{result.code}: {result.detail}")
            return result
        if call.skill != "grasp":
            raise StagedStop(False, f"the plan reached {call.render()} before a grasp; "
                                    "first-run mode sends nothing else")
        violations = check_call(call, ctx, ttl_s)
        if violations:
            raise StagedStop(False, f"{call.render()} refused: {'; '.join(violations)}")
        try:
            evidence = self.inner.approach_only(object=call.args["object"])
        except Exception as exc:  # noqa: BLE001 - any failure ends the run where the arm is
            raise StagedStop(False, f"approach failed: {type(exc).__name__}: {exc}") from exc
        raise StagedStop(True, "at pregrasp; nothing further was sent", evidence)

    def abort(self) -> SkillResult:
        return self.inner.abort()

    def __getattr__(self, item: str) -> Any:
        return getattr(self.inner, item)


class ConfirmingBackend(SkillBackend):
    """Ask the operator before every skill call (hardware runs only).

    Declining raises :class:`OperatorStop` instead of returning a failure: a
    "no" from the human must stop the run, not trigger a re-plan that asks the
    same human a slightly different question.
    """

    name = "confirming"

    def __init__(self, inner: SkillBackend, *, ask: Any = input, log: Any = print) -> None:
        self.inner = inner
        self.ask = ask
        self.log = log

    def execute(self, call: SkillCall, ctx: PlanContext,
                ttl_s: float = SCAN_TTL_S) -> SkillResult:
        answer = str(self.ask(f"  next: {call.render()}  -- execute? [y/N] ")).strip().lower()
        if answer not in ("y", "yes"):
            raise OperatorStop(f"operator declined {call.render()}")
        return self.inner.execute(call, ctx, ttl_s)

    def abort(self) -> SkillResult:
        return self.inner.abort()

    def home(self) -> SkillResult:
        raise SkillFailure("home", "not_sent", NO_UNASKED_HOME)

    def __getattr__(self, item: str) -> Any:
        return getattr(self.inner, item)


class RetryingBackend(SkillBackend):
    """Retry only the skills the registry declares safe to retry.

    This is what keeps the planner's rule ("never re-issue the failing call")
    from throwing away ordinary transient faults. A ``move_to`` timeout is
    retried here, in-process, against the same fresh world; a failed ``grasp``
    is not, because the autonomy loop has already exhausted its pose retries
    and a blind repeat would reproduce the failure.
    """

    name = "retrying"

    def __init__(self, inner: SkillBackend, *, retries: int = 1, log: Any = None) -> None:
        self.inner = inner
        self.retries = max(0, int(retries))
        self.log = log or (lambda _msg: None)
        self.attempts: List[Tuple[str, str]] = []

    def execute(self, call: SkillCall, ctx: PlanContext,
                ttl_s: float = SCAN_TTL_S) -> SkillResult:
        result = self.inner.execute(call, ctx, ttl_s)
        self.attempts.append((call.key(), result.code))
        decl = SKILLS.get(call.skill)
        if result.ok or decl is None or not decl.retryable:
            return result
        for attempt in range(1, self.retries + 1):
            self.log(f"  retry {attempt}/{self.retries} {call.render()} "
                     f"after {result.code}")
            result = self.inner.execute(call, ctx, ttl_s)
            self.attempts.append((call.key(), result.code))
            if result.ok:
                break
        return result

    # The runner's stop path calls these two directly. SkillBackend defines both, so
    # __getattr__ never saw them: the stop crashed before it reached the arm.
    def abort(self) -> SkillResult:
        return self.inner.abort()

    def home(self) -> SkillResult:
        raise SkillFailure("home", "not_sent", NO_UNASKED_HOME)

    def __getattr__(self, item: str) -> Any:
        return getattr(self.inner, item)
