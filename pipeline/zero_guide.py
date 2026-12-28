"""Vision-free V1 calibration checks and offline position kinematics.

Each sample holds seven arm angles and an independent raw gripper motor angle.
Kinematics and arm offsets still use seven angles. This module has no I/O to the robot.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time

import numpy as np

from . import joint_calib as jc
from .droop import BIMANUAL_URDF, ChainModel, solve_ik
from .hand_correction import NOMINAL_URDF
from .table_guard import StaticScene

D = np.pi / 180
NAMES = ("Shoulder swing", "Shoulder lift", "Upper arm twist", "Elbow",
         "Forearm twist", "Wrist sideways", "Wrist bend")
TWOSIDED = (3, 5, 6, 7)
FIXTURE_JOINTS = (1, 2, 4)
REPORT_FORMAT = 2
GRIPPER_OPEN_RAD = -1.0472  # Nominal V1 ROS hardware mapping, not a physical stop measurement.
GRIPPER_REPEAT_RAD = .02
GRIPPER_RANGE_TOL_RAD = .15
SETTLES = ("base", "rest0", "rest1", "rest3")
GRIPPER_KEYS = ("close8", "open8", "reclose8", "reopen8")

# Gravity pulls the hanging shoulder back with about 0.2 Nm per degree, and the
# limp motor resists with about 1 Nm. A 5° swing just stays where it is put.
# The straight arm meets the desk about 14° forward (12° with the elbow 2° bent),
# so 10° is the useful swing. Both sides use the same one: friction cancels.
SWING_DEG = 10
SWING_RANGE_DEG = {"move0": (8, 12), "move1": (8, 16)}  # forward, back
HANGING_DEG = 8

# Each motor has its own encoder, so a step looks at its own motor only. These are the
# readings one motor's result is made from. Hanging also needs a straight elbow: with a
# bent one, the arm's weight sits elsewhere and the shoulder settles at another angle.
RESULT_KEYS = {1: ("rest0", "rest1"), 2: ("base", "rest3"),
               **{j: (f"low{j}", f"high{j}") for j in range(3, 8)}}
BEFORE = {"rest0": "move0", "rest1": "move1", "move2": "base", "move3": "move2",
          "rest3": "move3", "straight": "bend"}

# The full J1, J2 and J4 sweeps are done by hand on the mounted robot. These poses, in left-arm
# degrees J1 to J4, keep the hand off the desk, stand and head for the whole sweep. The last
# pose is held. The ones before it show a clear way there from hanging.
# scripts/check_zero_clearance.py checks both arms, ways included.
_TUCKED = ((49, -20, 0, 0), (60, -20, -90, 0), (60, -20, -90, 100))
FULL_RANGE_WAY = {
    1: _TUCKED,
    2: (*_TUCKED, (-15, -20, -90, 100), (-15, -20, 0, 100), (-15, -20, 0, 30)),
    4: ((60, -10, 0, 0), (60, -10, -90, 0), (60, -10, -90, 20)),
}
FULL_RANGE_POSE = {
    1: "Arm a little out to the side, elbow bent outward by about 100°.",
    2: "Arm raised about 65° forward, elbow bent about 30°. Keep the elbow bent outward on the way there, "
       "so the hand clears the desk.",
    4: "Arm hanging about 10° back, upper arm turned so the elbow bends outward.",
}
FULL_RANGE_MOVE = {
    (1, "forward"): "forward, up and over the top",
    (1, "back"): "back past hanging",
    (2, "outward"): "out to the side, up and just past vertical",
    (2, "inward"): "in, just past straight ahead",
    (4, "straight"): "until it is straight",
    (4, "bent"): "until it is fully bent",
}

# Recorded physical stops from config/static_scene.yaml:56–64. A missing
# endpoint uses the URDF design reference, never a measured operating cap.
_LEFT_PHYSICAL_STOPS = {
    1: (None, 1.2274),
    3: (-1.5814, 1.5631),
    4: (.0097, 2.4466),
    5: (-1.5681, 1.5684),
    6: (-.7876, .7799),
    7: (-1.5753, 1.5745),
}


def load_model(side):
    if side not in ("left", "right"):
        raise ValueError("Choose left or right.")
    manifest = BIMANUAL_URDF.parents[1] / "calib/openarm_v10_chain.json"
    if json.loads(manifest.read_text()).get("expanded_sha256") != hashlib.sha256(BIMANUAL_URDF.read_bytes()).hexdigest():
        raise ValueError("URDF and reference disagree. Regenerate the kinematics chain first.")
    m = ChainModel(NOMINAL_URDF, arm=side)  # The encoder zeros are checked against the arm as designed.
    m.guide_hash = hashlib.sha256(NOMINAL_URDF.read_bytes()).hexdigest()
    # Keep calibration on the design geometry. Screen permission to power a
    # movement separately against the currently installed arm and stand.
    m.movement_model = ChainModel(BIMANUAL_URDF, arm=side)
    m.guide_rest = jc.rest_pose(m)
    return m


def angles(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all() or np.abs(q).max() > 2*np.pi:
        raise ValueError("Expected seven finite angles in radians. Check the encoder readings.")
    return q


def sample(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (8,) or not np.isfinite(q[7]) or abs(q[7]) > 12.5:
        raise ValueError("Expected seven arm angles and one raw gripper motor angle in radians.")
    angles(q[:7])
    return q


def hanging(model):
    """The display pose. A bent elbow changes gravity balance. This is not the zero vector."""
    return np.array([.878 if model.arm == "left" else -.878, 0., 0., .050, 0., 0., 0.])


@dataclass(frozen=True)
class Step:
    key: str
    joint: int
    title: str
    cue: str
    target: np.ndarray
    kind: str
    gripper_rad: float = 0.
    fixture: bool = False
    confirmation: str = ""
    start: np.ndarray | None = None  # Default: the previous example
    via: tuple = ()  # Poses between start and target that keep the way clear


def along(points, fraction):
    """A pose on the way through these poses, at an even joint speed."""
    lengths = np.array([np.max(abs(b-a)) for a, b in zip(points, points[1:])])
    left = float(np.clip(fraction, 0, 1))*lengths.sum()
    for a, b, length in zip(points, points[1:], lengths):
        if left <= length and length:
            return a + (b-a)*left/length
        left -= length
    return points[-1].copy()


def full_range_way(model, joint):
    """Poses from hanging to where the arm is held for this joint's full sweep."""
    side = 1 if model.arm == "left" else -1
    return [model.guide_rest.copy()] + [np.array([a*side, b*side, c*side, d, 0, 0, 0])*D
                                        for a, b, c, d in FULL_RANGE_WAY[joint]]


def endpoint_references(model):
    """Plausibility references in encoder coordinates, never command targets."""
    lo, hi = (np.array(a, copy=True) for a in model.joint_limits())
    if model.arm == "left":
        for j, (lower, upper) in _LEFT_PHYSICAL_STOPS.items():
            if lower is not None:
                lo[j-1] = lower
            hi[j-1] = upper
    return lo, hi


def known_stop(model, joint, high):
    return model.arm == "left" and _LEFT_PHYSICAL_STOPS.get(joint, (None, None))[int(high)] is not None


def hand_direction(model, joint, pose, change):
    """Where this joint takes the hand, in words. Read from the model, so text and picture agree."""
    if joint in (3, 5):  # The hand hangs, so its twist is seen from above.
        up = model.joint_axes_world(pose)[0][joint-1][2]
        return "counterclockwise" if up*change > 0 else "clockwise"
    x, y = model.tcp_jacobian(pose)[:2, joint-1]*change
    if joint == 2:
        return "outward" if (y > 0) == (model.arm == "left") else "inward"
    if joint == 6:
        return "robot left" if y > 0 else "robot right"
    return "forward" if x > 0 else "back"


def steps(model):
    """Small supported checks first, then the full-range checks of J1, J2 and J4 by hand."""
    rest = model.guide_rest
    lo, hi = endpoint_references(model)
    rows = [Step("base", 1, "Find the relaxed pose",
                 "Start with the arm hanging clear. Let it settle with the wrist centred. "
                 "Keep the elbow nearly straight. Leave the empty gripper steady.", rest.copy(), "base")]
    outward = jc.expected_sign(model, 2, rest)
    for n, (j, direction, sign) in enumerate([
        (1, "forward", 1), (1, "back", -1), (2, "outward", 1), (2, "inward", -1),
    ]):
        target = rest.copy()
        target[j-1] += jc.expected_sign(model, j, rest) * sign * SWING_DEG*D
        cue = (f"Support the forearm and swing the straight arm {direction} by about {SWING_DEG}°. "
               + ("Stop before the hand reaches the desk. " if n == 0 else "Stop before the stand. ")
               + "Hold it there. Skip if there is no space.")
        if j == 2:
            # A 4° inward excursion past hanging contacts the V1 stand with
            # either hand. Use a single outward swing and measure its return.
            target[1] = rest[1] + outward * (6 if n == 2 else 3)*D
            cue = ("Support the forearm and guide it slightly away from the stand. "
                   "Pause there for the inward check. Skip if space is tight." if n == 2 else
                   "From the previous position, move halfway back toward the body. "
                   "Pause while the hand is still clear of the stand. Do not cross vertical.")
        rows.append(Step(f"move{n}", j, f"Swing a little {direction}", cue, target, "move"))
        if n == 2:
            continue
        rows.append(Step(f"rest{n}", j, "Let it settle",
                         "Lower the arm slowly and let go when it stops by itself. Do not push it to "
                         "vertical. If it sticks, tap the upper arm lightly so it drops. It may stop a few "
                         "degrees short: the forward and back stops are averaged." if j == 1 else
                         "Ease the arm back toward the body and let go where it stays by itself. "
                         "Do not let it swing into the stand.", rest.copy(), "rest"))

    bent = rest.copy()
    bent[3] = 9*D
    rows.append(Step("bend", 4, "Bend the elbow slightly",
                     "Support the wrist. Bring the forearm forward a little only if clear.",
                     bent, "bend"))
    rows.append(Step("straight", 4, "Check the straight elbow",
                     "Support the wrist and align the forearm with the upper arm. Ease off at "
                     "first resistance. This is a straight reference, separate from the full-range check.",
                     rest.copy(), "straight"))

    for key, is_open in zip(GRIPPER_KEYS, (False, True, False, True)):
        position = "open" if is_open else "closed"
        prefix = "Repeat" if key.startswith("re") else "Check"
        rows.append(Step(key, 8, f"{prefix} gripper {position}",
                         "Keep the supported arm still and the jaws empty. Keep fingers out of the "
                         "gap. Check the endpoint by hand only if freely accessible. Skip if it "
                         "binds, needs force, or the jaws cannot be handled safely.",
                         rest.copy(), "gripper", GRIPPER_OPEN_RAD if is_open else 0.,
                         confirmation=f"I verified the empty gripper is fully {position}."))
    # Keep the collision-checked mounted wrist route and exercise one joint at a time.
    pose = rest.copy()
    mount_lo, mount_hi = model.joint_limits()
    for j in TWOSIDED:
        if j == 6:  # Only an example that the model check found clear. Any clear pose will do.
            pose[1] += outward * 22*D
            pose[0] -= jc.expected_sign(model, 1, rest) * 14*D
        action = {
            3: "Turn the upper arm. Keep the forearm aligned.",
            5: "Hold the elbow steady. Turn only the forearm.",
            6: "Support the wrist and tilt the hand sideways.",
            7: "Bend only the wrist.",
        }[j]
        if j in (3, 5):
            action += " Look down from the shoulder."
        else:
            action += (" Hold the arm anywhere the hand clears the desk and the stand, such as "
                       "a little out and back.")
        for kind, value in (("low", mount_lo[j-1]), ("high", mount_hi[j-1])):
            label = hand_direction(model, j, pose, value)
            target = pose.copy()
            target[j-1] = value
            rows.append(Step(f"{kind}{j}", j, f"Check J{j} toward {label}",
                             f"{action} Use a tape witness mark across the adjacent parts. "
                             "Record the first clear natural stop, without forcing it. "
                             "Skip if the arc is obstructed or the stop is uncertain.",
                             target, kind, GRIPPER_OPEN_RAD,
                             confirmation=f"I verified the physical J{j} stop independently.",
                             start=pose.copy() if (kind, j) == ("low", 6) else None))
        rows.append(Step(f"centre{j}", j, "Return to centre",
                         "Line up the witness marks or the joint's centre reference.",
                         pose.copy(), "centre", GRIPPER_OPEN_RAD,
                         confirmation="I rechecked the same centre mark."))
    rows.append(Step("finish", 2, "Finish the in-place checks",
                     "Let the arm hang or rest it on its support. The full-range J1, J2 and J4 "
                     "checks come next. You move the supported arm by hand. Skip them if nobody can help.",
                     rest.copy(), "finish", GRIPPER_OPEN_RAD, start=rest.copy()))

    for j in FIXTURE_JOINTS:
        way = full_range_way(model, j)
        neutral = way[-1]
        name = NAMES[j-1].lower()
        # Named with the straight arm. A bent elbow puts the hand level with the J1 axis, where it
        # goes neither forward nor back.
        low_direction, high_direction = ("straight", "bent") if j == 4 else (
            hand_direction(model, j, rest, change) for change in (-1, 1))
        rows.append(Step(f"fixture{j}", j, f"J{j} full range · Set your mark",
                         f"{FULL_RANGE_POSE[j]} The motors are off, so the arm falls if you let go. Hold the "
                         f"upper arm and the wrist. Then put tape across the {name} joint. Any angle "
                         "works. You return to this mark at the end.",
                         neutral.copy(), "fixture", fixture=True, start=way[0], via=tuple(way[1:-1]),
                         confirmation="The arm is supported and the whole way is clear."))
        for kind, direction, value in (("low", low_direction, lo[j-1]), ("high", high_direction, hi[j-1])):
            target = neutral.copy()
            target[j-1] = value
            rows.append(Step(f"{kind}{j}", j, f"J{j} {kind} stop · {direction}",
                             f"Keep that pose. Move only the {name} {FULL_RANGE_MOVE[j, direction]}. "
                             "End where the joint itself stops, at first resistance. Watch the desk, the head "
                             "and the cables: contact with them is not the stop. Skip if the way is blocked.",
                             target, kind, fixture=True,
                             confirmation=f"I independently identified the {direction} stop."))
        rows.append(Step(f"centre{j}", j, f"J{j} full range · Return to your mark",
                         "Keep supporting the arm. Move the joint back until your tape lines up again.",
                         neutral.copy(), "centre", fixture=True,
                         confirmation="I rechecked the same reference mark."))
    return rows


def channels(row):
    """The readings that must be steady: only those of the motor being checked."""
    return [0, 1] if row.kind == "base" else [row.joint-1]


def _stop_problem(row, q, captured, model):
    """A stop, centre or reference mark, judged by its own motor alone."""
    j, i = row.joint, row.joint-1
    ends = endpoint_references(model)
    # The unmeasured shoulder stops can differ from nominal more than the other joints.
    tolerances = [(15 if j in (1, 2) and not known_stop(model, j, high) else 4)*D for high in (False, True)]
    if row.kind == "fixture":
        # The mark is the user's own. It only has to be repeatable, so any angle will do.
        if not ends[0][i] - tolerances[0] <= q[i] <= ends[1][i] + tolerances[1]:
            return (f"J{j} reads {q[i]/D:+.1f}°, outside its travel of {ends[0][i]/D:+.0f}° to "
                    f"{ends[1][i]/D:+.0f}°. The motor zero needs a check first.")
        return ""
    mark = captured.get(f"fixture{j}")
    if j in FIXTURE_JOINTS and mark is None:
        return f"Record the J{j} reference mark first."
    low, high = captured.get(f"low{j}"), captured.get(f"high{j}")
    if row.kind == "centre":
        if low is None or high is None:
            return f"Record both J{j} stops before rechecking the centre."
        if mark is not None and abs(q[i] - mark[i]) > 4*D:
            return (f"J{j} is {abs(q[i] - mark[i])/D:.1f}° from its first reference reading. "
                    "Line up the same marks within 4°.")
        if j in TWOSIDED:
            midpoint = (low[i] + high[i])/2
            if abs(q[i] - midpoint) > 5*D:
                return (f"J{j} is {abs(q[i]-midpoint)/D:.1f}° from the middle of its two stops. "
                        "Check the marks and both stops.")
        return ""

    is_high = row.kind == "high"
    endpoint = ends[int(is_high)][i]
    short = False
    if mark is not None:
        # A mark on the stop itself, such as a straight elbow, leaves nothing to travel.
        way = 1 if is_high else -1
        gap, travel = (endpoint - mark[i])*way, (q[i] - mark[i])*way
        short = gap > 5*D and travel < .6*gap
    if short or abs(q[i] - endpoint) > tolerances[int(is_high)]:
        return (f"J{j} reads {q[i]/D:+.1f}°, but this stop is expected near {endpoint/D:+.1f}°. "
                "Turn it to the stop without forcing it, or skip and review the reference.")
    if is_high and low is not None and q[i] <= low[i]:
        return "The recorded endpoints are reversed."
    if j == 4 and not is_high and "straight" in captured:
        if abs(q[i] - sample(captured["straight"])[i]) > 2*D:
            return "The fixture stop and in-place straight reference disagree by over 2°."
    return ""


def _gripper_problem(row, q, captured):
    """Only J8 matters here. The jaws read the same wherever the arm drifts."""
    n = GRIPPER_KEYS.index(row.key)
    # Practice can jump directly to a repeat. A partial replay must also
    # keep the missing observations visible instead of looking them up.
    if any(key not in captured for key in GRIPPER_KEYS[:n]):
        return "Record the earlier gripper readings first."
    millimetres = 44/abs(GRIPPER_OPEN_RAD)
    if n:
        travel = (sample(captured[GRIPPER_KEYS[n-1]])[7] - q[7]) * (1 if n % 2 else -1)
        if abs(travel - abs(GRIPPER_OPEN_RAD)) > GRIPPER_RANGE_TOL_RAD:
            way = "opened" if n % 2 else "closed"
            return (f"Each finger {way} {travel*millimetres:.0f} mm. Expected about 44 mm. "
                    "Move the jaws all the way. Stop if they bind.")
    if n >= 2:
        error = abs(q[7] - sample(captured[GRIPPER_KEYS[n-2]])[7])
        if error > GRIPPER_REPEAT_RAD:
            return (f"The fingers are {error*millimetres:.1f} mm from the first reading. "
                    f"Repeat it within {GRIPPER_REPEAT_RAD*millimetres:.1f} mm.")
    return ""


def sample_problem(row, q, captured, model, *, confirmed=False):
    """Reject reversed, unconfirmed or incomplete captures. Other motors never block a step."""
    q = sample(q)
    if row.confirmation and not confirmed:
        return row.confirmation + " Confirm this before recording."
    if row.kind == "gripper":
        return _gripper_problem(row, q, captured)
    if row.kind in ("low", "high", "centre", "fixture"):
        return _stop_problem(row, q, captured, model)
    if row.kind == "finish":
        return ""

    i, key = row.joint-1, row.key
    if row.kind in ("base", "rest"):
        if abs(q[3]) > 5*D:
            return (f"The elbow is bent {abs(q[3])/D:.0f}°, which changes where the shoulder hangs. "
                    "Straighten it to under 5°.")
        for k in channels(row):
            gap = abs(q[k] - row.target[k])/D
            if gap > HANGING_DEG:
                if key in ("rest0", "rest1"):
                    return f"J1 is still {gap:.0f}° from hanging. Tap the upper arm lightly so it drops."
                return (f"J{k+1} is {gap:.0f}° from its expected angle. Let the arm hang clear. "
                        "If it does, stop: the motor zero or the mounting needs a check.")
    if row.kind == "base":
        return ""
    sign = -1 if key in ("rest0", "move1", "move3", "rest3", "straight") else 1
    if row.joint != 4:
        sign *= jc.expected_sign(model, row.joint, model.guide_rest)
    if key in SWING_RANGE_DEG:  # Counted from hanging, not from where friction left the arm.
        low, high = SWING_RANGE_DEG[key]
        swing = sign*(q[0] - model.guide_rest[0])/D
        way = "forward" if key == "move0" else "back"
        if swing < low:
            return (f"J1 is {max(swing, 0):.0f}° {way} of hanging. "
                    f"Go to about {SWING_DEG}° so gravity can pull it back.")
        if swing > high:
            return f"J1 is {swing:.0f}° {way} of hanging. Come back to about {SWING_DEG}°."
        return ""
    if key == "move3" and -sign*(q[1] - model.guide_rest[1]) < 1*D:
        return "Stop short of hanging. Keep the arm clear of the body."

    before = BEFORE.get(key)
    if before and before not in captured:
        return f"The J{row.joint} step before this one is missing. Go back to record it, or skip."
    delta = q[i] - (sample(captured[before])[i] if before else 0.)
    needed = {"move": 2, "rest": 1 if row.joint == 2 else 2}.get(row.kind, 5)
    if sign*delta < needed*D:
        if key in ("rest0", "rest1"):
            return "J1 has not dropped back yet. Let go, then tap the upper arm lightly."
        return ((f"J{row.joint} moved in the wrong direction. " if sign*delta < -.5*D else
                 f"J{row.joint} moved only {abs(delta)/D:.1f}°. It needs at least {needed}°. ")
                + "Check the highlighted joint. Do not force it.")
    if key in ("move2", "move3") and abs(delta) > 14*D:
        return f"J2 moved {abs(delta)/D:.0f}°. Use a smaller swing."
    if row.kind == "bend" and delta > 13*D:
        return "Use a smaller elbow bend."
    if row.kind == "straight" and abs(q[i]) > 5*D:
        return "Straight elbow differs by over 5°. Check the reference. Never press harder."
    return ""


def live_hint(row, q, model):
    """How far the highlighted joint has moved, for steps that ask for an amount."""
    if row.kind not in ("move", "bend"):
        return ""
    i = row.joint-1
    aim = (row.target[i] - model.guide_rest[i])/D
    now = (sample(q)[i] - model.guide_rest[i])/D * np.sign(aim)
    return f"J{row.joint}: {now:.0f}° now, aim for about {abs(aim):.0f}°. Then hold still."


def pose_note(row, q):
    """For a full-range sweep: which held joint is far from the pose that was checked for clearance."""
    if not row.fixture:
        return ""
    gaps = [0 if i == row.joint-1 else abs(q[i] - row.target[i])/D for i in range(4)]
    i = int(np.argmax(gaps))
    if gaps[i] <= 15:
        return ""
    return (f"J{i+1} is at {q[i]/D:+.0f}°. The clear way shown has it near {row.target[i]/D:+.0f}°. "
            "Watch the desk, stand and head.")


TEST_DEG = 5  # How far the movement test drives each motor, each way
# Where the arm may hang when a motor is switched on, in degrees from the relaxed pose:
# J1 back and forward, J2 inward and outward, then J3 to J7 either way. The clearance check
# covers this whole region plus the movement itself.
START_SLACK = ((8, 1), (-1.5, 8), (8, 8), (3, 2), (10, 10), (7, 7), (13, 1.5))
START_OPEN_RAD = .25  # The gripper starts closed, or open by at most 11 mm per finger
OVERRUN_DEG = 2  # A motor is switched off this far past its 5°


@dataclass(frozen=True)
class Movement:
    """One motor's movement test, from where the arm hangs and back."""
    joint: int
    ways: tuple  # ((word, sign of the motor angle), ...) in the order they are driven
    pose: np.ndarray
    turns: tuple  # Motor angles: start, end of the first way, other end or start again (, start)

    @property
    def legs(self):
        """Waypoints in radians from the start, for the motor."""
        return tuple(float(v-self.turns[0]) for v in self.turns[1:])


def movements(model):
    """5° each way for every motor, from hanging. J2, J4 and J8 have room on one side only."""
    result, rest = [], model.guide_rest
    for j in range(1, 9):
        if j == 8:
            words = {-1: "open", 1: "close"}
        elif j == 4:
            words = {1: "bend", -1: "straighten"}
        else:
            words = {sign: hand_direction(model, j, rest, sign) for sign in (1, -1)}
        first = next((sign for sign, word in words.items() if word in ("forward", "outward", "bend", "open")), 1)
        at = 0. if j == 8 else rest[j-1]
        out, other = at + first*TEST_DEG*D, at - first*TEST_DEG*D
        turns = (at, out, at) if j in (2, 4, 8) else (at, out, other, at)  # J2 meets the stand inward.
        result.append(Movement(j, ((words[first], first), (words[-first], -first)), rest.copy(), turns))
    return result


def start_box(model):
    """Lowest and highest arm angles from which the movement test may switch a motor on."""
    ends = []
    for j, (less, more) in enumerate(START_SLACK, 1):
        sign = 1
        if j == 2 and getattr(getattr(model, "movement_model", None), "correction", None) is not None:
            # The inward corner of the old start box can put the hand into
            # the stand during J6/J7. A 3 degree minimum still fails fit A.
            less = -4
        if j in (1, 2):
            sign = 1 if hand_direction(model, j, model.guide_rest, 1) in ("forward", "outward") else -1
        ends.append(sorted((model.guide_rest[j-1] - sign*less*D, model.guide_rest[j-1] + sign*more*D)))
    return tuple(np.array(ends).T)


def power_problem(model, q):
    """Why no motor may be switched on now. Empty when the arm hangs as it should."""
    q = sample(q)
    lo, hi = start_box(model)
    for i in (0, 1, 3, 2, 4, 5, 6):
        if not lo[i] <= q[i] <= hi[i]:
            sign = 1 if q[i] < lo[i] else -1
            gap = max(1, int(np.ceil(abs(q[i] - (lo[i] if sign > 0 else hi[i]))/D)))
            way = ("so it bends" if sign > 0 else "straight") if i == 3 else hand_direction(
                model, i+1, model.guide_rest, sign)
            return f"The arm must hang straight and clear first. Move J{i+1} about {gap}° {way}, then let go."
    if not -START_OPEN_RAD <= q[7] <= .1:
        return "Close the gripper by hand first. Open fingers come close to the stand."
    return ""


def example(model):
    """Synthetic, slightly different settles. Never eligible as measured offsets."""
    data = {}
    for row in steps(model):
        q = row.target.copy()
        if row.key in SETTLES:
            q[:2] += D*np.array([[.18, .05], [-.18, -.05], [.04, .16], [-.04, -.16]])[SETTLES.index(row.key)]
        data[row.key] = [*q.tolist(), row.gripper_rad]
    return data


def _gripper_report(captured, issues, practice):
    result = dict(status="INCOMPLETE", issues=list(issues), closed_raw_rad=None, open_raw_rad=None,
                  travel_rad=None, repeat_error_rad=None, software_offset_rad=None)
    if any(key not in captured for key in GRIPPER_KEYS):
        return result
    closed, opened, reclosed, reopened = (float(sample(captured[key])[7]) for key in GRIPPER_KEYS)
    result.update(closed_raw_rad=(closed + reclosed)/2, open_raw_rad=(opened + reopened)/2,
                  travel_rad=((closed - opened) + (reclosed - reopened))/2,
                  repeat_error_rad=max(abs(closed - reclosed), abs(opened - reopened)))
    if issues:
        return result
    if abs(result["closed_raw_rad"]) > .06:
        result["issues"].append("J8 closed reading differs from nominal zero by over 0.06 motor radians.")
        result["status"] = "REVIEW"
    elif practice:
        result["status"] = "PRACTICE"
    else:
        result["status"] = "MEASURED"
        result["software_offset_rad"] = result["closed_raw_rad"]
    return result


def report(model, captured, *, practice, source_hash, confirmed_endpoints=()):
    """Recheck every sample on replay. Never edit motor or model zeros.

    Every motor gets its own result from its own readings, even while others are missing.
    The combined offset still needs all of them.
    """
    rows = steps(model)
    if not isinstance(practice, bool) or not isinstance(captured, dict):
        raise ValueError("Invalid session format.")
    if not isinstance(confirmed_endpoints, (tuple, list, set, frozenset)) or not all(
        isinstance(key, str) for key in confirmed_endpoints
    ):
        raise ValueError("Invalid endpoint confirmations.")
    confirmed = set(confirmed_endpoints)
    result = dict(format=REPORT_FORMAT, arm=model.arm, urdf_sha256=source_hash, practice=practice,
                  samples_rad=captured, confirmed_endpoints=sorted(confirmed), status="INCOMPLETE",
                  issues=[], motors={}, findings={}, estimates_deg={}, software_offset_rad=None,
                  arm_endpoints={},
                  gripper=_gripper_report({}, [], practice))
    if source_hash != model.guide_hash:
        result["issues"].append("The saved robot model differs. Repeat with this URDF.")
        return result

    for value in captured.values():
        sample(value)
    bad, own = set(), {j: [] for j in range(1, 8)}
    for row in rows:
        if row.key not in captured:
            where = "" if row.kind == "finish" else f"J{row.joint} · "
            issue = f"{where}{row.title} was skipped."
        else:
            problem = sample_problem(row, captured[row.key], captured, model,
                                     confirmed=practice or row.key in confirmed)
            issue = f"{row.key} · {problem}" if problem else ""
            if problem:
                bad.add(row.key)
        if issue:
            result["issues"].append(issue)
            if row.joint == 8:
                result["gripper"]["issues"].append(issue)
            elif row.kind != "finish":
                own[row.joint].append(issue)
    result["gripper"] = _gripper_report(captured, result["gripper"]["issues"], practice)
    lo, hi = endpoint_references(model)
    for j in range(1, 8):
        low, high = (captured.get(f"{side}{j}") for side in ("low", "high"))
        measured = _LEFT_PHYSICAL_STOPS.get(j, (None, None)) if model.arm == "left" else (None, None)
        result["arm_endpoints"][f"J{j}"] = dict(
            low_raw_rad=None if low is None else float(low[j-1]),
            high_raw_rad=None if high is None else float(high[j-1]),
            reference_low_rad=float(lo[j-1]), reference_high_rad=float(hi[j-1]),
            reference_low_measured=measured[0] is not None, reference_high_measured=measured[1] is not None,
            fixture=j in FIXTURE_JOINTS,
        )
    incomplete = bool(result["issues"])
    if not incomplete:
        result["issues"].extend(result["gripper"]["issues"])
    result["motors"]["J8"] = {key: result["gripper"][key] for key in ("status", "issues")}

    checked = {row.key: row.joint for row in rows if row.kind not in ("base", "finish")}
    ready = [j for j, keys in RESULT_KEYS.items() if all(key in captured and key not in bad for key in keys)
             and not any(checked.get(key) == j for key in bad)]
    corrections = np.zeros(7)
    for j in (3, 4, 5, 6, 7, 1, 2):  # Correct the elbow and wrist before inferring gravity.
        name = f"J{j}"
        if j not in ready:
            result["motors"][name] = dict(status="INCOMPLETE", issues=own[j])
            continue
        # J1 pairs the forward with the back swing, J2 the first with the last settle, so
        # opposite friction cancels. Each pair is analysed alone.
        pair = np.array([sample(captured[key])[:7] for key in RESULT_KEYS[j]]) - corrections
        issues = []
        if j in (1, 2):
            finding = next(f for f in jc.analyse_gravity(model, pair) if f.joint == j)
            if abs(pair[1, j-1] - pair[0, j-1]) < .04*D:
                issues.append(f"{name} never changed between settles. Repeat its gravity checks.")
        else:
            pair[1, np.arange(7) != j-1] = pair[0, np.arange(7) != j-1]  # Drift elsewhere is harmless.
            finding = jc.analyse_sweep(model, j, pair)
            if finding.delta_rad is not None:
                corrections[j-1] = finding.delta_rad
        result["findings"][name] = finding.to_dict()
        result["estimates_deg"][name] = finding.delta_deg
        issues.extend(f"{name} · {flag}" for flag in finding.flags)
        if finding.verdict != "OK":
            issues.append(f"{name} needs review. Repeat the physical reference check.")
        result["motors"][name] = dict(
            status="REVIEW" if issues else "PRACTICE" if practice else "MEASURED", issues=issues)
        result["issues"].extend(issues)
    for key in ("motors", "findings", "estimates_deg"):
        result[key] = dict(sorted(result[key].items()))
    if incomplete:
        return result
    if result["issues"]:
        result["status"] = "REVIEW"
    elif practice:
        result["status"] = "PRACTICE"
    else:
        result["status"] = "MEASURED"
        result["software_offset_rad"] = [float(result["estimates_deg"][f"J{i}"]*D) for i in range(1, 8)]
    return result


def last_session(model, folder, max_age_hours=24):
    """The latest measurement of this arm: (time saved, samples, confirmed keys)."""
    for path in sorted(folder.glob(f"*_{model.arm}_readings.json"), reverse=True):
        saved = path.stat().st_mtime
        if time.time() - saved > max_age_hours*3600:
            break
        try:
            old = json.loads(path.read_text())
            if (old["format"] != REPORT_FORMAT or old["urdf_sha256"] != model.guide_hash
                    or old["practice"] or old["arm"] != model.arm):
                continue
            data, confirmed = {}, set(old["confirmed_endpoints"])
            for row in steps(model):  # Older sessions can hold steps that no longer exist.
                q = old["samples_rad"].get(row.key)
                if q is not None and not sample_problem(row, q, data, model, confirmed=row.key in confirmed):
                    data[row.key] = q
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if data:
            return saved, data, confirmed & set(data)
    return None


def limits(model):
    lo, hi = (np.array(a, copy=True) for a in model.joint_limits())
    measured = StaticScene.load().joint_limits
    for i, name in enumerate(model.joint_names):
        a, b = measured.get(name, (None, None))
        if a is not None:
            lo[i] = max(a, lo[i])
        if b is not None:
            hi[i] = min(b, hi[i])
    if np.any(lo >= hi):
        raise ValueError("Inconsistent robot and operating limits.")
    return lo, hi


def inverse(model, seed, xyz_mm, *, lock_orientation=False):
    """Bounded local IK, optionally with fixed orientation. Never returns a failed iterate."""
    seed = angles(seed)
    target = np.asarray(xyz_mm, dtype=float) / 1000
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Provide three finite Cartesian coordinates.")
    lo, hi = limits(model)
    q = seed.clip(lo, hi)
    if lock_orientation:
        T = model.tcp_pose(q).copy()
        T[:3, 3] = target
        # A nearly straight elbow is poorly conditioned. Give small locked
        # Cartesian moves time to converge and independently validate both errors.
        q = solve_ik(model, T, q0=q, iters=180, tol=2e-5, damping=.005)
        if q is None or np.any(q < lo) or np.any(q > hi):
            return None
        actual = model.tcp_pose(q)
        if np.linalg.norm(actual[:3, :3]-T[:3, :3]) > .001:
            return None
    else:
        for _ in range(120):
            diff = target-model.tcp_pose(q)[:3, 3]
            if np.linalg.norm(diff) < .0001:
                break
            J = model.tcp_jacobian(q)
            dq = J.T @ np.linalg.solve(J@J.T + .0004*np.eye(3), diff)
            q = (q+dq.clip(-.12, .12)).clip(lo, hi)
    if np.isfinite(q).all() and np.linalg.norm(model.tcp_pose(q)[:3, 3]-target) < .0001:
        return q
    return None
