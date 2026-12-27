"""Vision-free V1 calibration checks and offline position kinematics.

Each sample holds seven arm angles and an independent raw gripper motor angle.
Kinematics and arm offsets still use seven angles. This module has no I/O to the robot.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from . import joint_calib as jc
from .droop import BIMANUAL_URDF, ChainModel, solve_ik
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
OTHER_JOINT_DEG = 8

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
    digest = hashlib.sha256(BIMANUAL_URDF.read_bytes()).hexdigest()
    manifest = BIMANUAL_URDF.parents[1] / "calib/openarm_v10_chain.json"
    if json.loads(manifest.read_text()).get("expanded_sha256") != digest:
        raise ValueError("URDF and reference disagree. Regenerate the kinematics chain first.")
    m = ChainModel(BIMANUAL_URDF, arm=side)
    m.guide_hash = digest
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


def steps(model):
    """Small supported checks first, then separate fixture-only endpoint checks."""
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
        if j == 6:
            pose[1] += outward * 22*D
            rows.append(Step("out", 2, "Make room for the wrist",
                             "With a helper supporting the straight arm, move it outward by about "
                             "22° if clear. Skip the wrist checks if clearance is uncertain.",
                             pose.copy(), "clear", GRIPPER_OPEN_RAD))
            pose[0] -= jc.expected_sign(model, 1, rest) * 14*D
            rows.append(Step("back", 1, "Clear the desk",
                             "Keep the arm out. With support, guide it about 14° back if clear. "
                             "Check the full wrist arc by eye. Skip if unsure.",
                             pose.copy(), "clear", GRIPPER_OPEN_RAD))
        directions = {
            3: ("counterclockwise", "clockwise", "Turn the upper arm. Keep the forearm aligned."),
            5: ("counterclockwise", "clockwise", "Hold the elbow steady. Turn only the forearm."),
            6: ("robot right", "robot left", "Support the wrist and tilt the hand sideways."),
            7: (("forward" if model.arm == "left" else "back"),
                ("back" if model.arm == "left" else "forward"), "Bend only the wrist."),
        }
        low_label, high_label, action = directions[j]
        if j in (3, 5):
            action += " Look down from the shoulder."
        for kind, label, value in (("low", low_label, mount_lo[j-1]),
                                   ("high", high_label, mount_hi[j-1])):
            target = pose.copy()
            target[j-1] = value
            rows.append(Step(f"{kind}{j}", j, f"Check J{j} toward {label}",
                             f"{action} Use a tape witness mark across the adjacent parts. "
                             "Record the first clear natural stop, without forcing it. "
                             "Skip if the arc is obstructed or the stop is uncertain.",
                             target, kind, GRIPPER_OPEN_RAD,
                             confirmation=f"I verified the physical J{j} stop independently."))
        rows.append(Step(f"centre{j}", j, "Return to centre",
                         "Line up the witness marks or the joint's centre reference.",
                         pose.copy(), "centre", GRIPPER_OPEN_RAD,
                         confirmation="I rechecked the same centre mark."))
    pose[0] = rest[0]
    rows.append(Step("unback", 1, "Bring the shoulder forward",
                     "Centre the wrist and keep the arm out. With your helper, undo only "
                     "the backward shoulder swing if clear.", pose, "clear", GRIPPER_OPEN_RAD))
    rows.append(Step("finish", 2, "Finish the in-place checks",
                     "Leave the arm supported at its starting pose. Full-range J1, J2 and J4 "
                     "checks require a separate approved fixture. Skip them if unavailable.",
                     rest.copy(), "finish", GRIPPER_OPEN_RAD))

    for j in FIXTURE_JOINTS:
        neutral = rest.copy()
        if j == 4:
            neutral[3] = 20*D  # Reference inside the elbow span for the separate fixture.
        name = NAMES[j-1]
        fixture_cue = ("Off-stand check only. A fixture is a sturdy support jig or test stand that "
                       "carries the arm's weight and lets this joint move through its full range. "
                       "Use only an approved setup that keeps the joint reference and exposes both stops. "
                       "Keep clear of gaps. ")
        low_direction, high_direction = {
            1: ("forward", "back") if model.arm == "left" else ("back", "forward"),
            2: ("outward", "inward") if model.arm == "left" else ("inward", "outward"),
            4: ("straight", "bent"),
        }[j]
        rows.append(Step(f"fixture{j}", j, f"Fixture J{j} · Set the reference",
                         fixture_cue + f"Secure the other links and put {name.lower()} at its "
                         "independent reference mark. Skip if the fixture or mark is unavailable.",
                         neutral.copy(), "fixture", fixture=True,
                         confirmation="This joint is supported in an approved off-rig fixture."))
        for kind, direction, value in (("low", low_direction, lo[j-1]), ("high", high_direction, hi[j-1])):
            target = neutral.copy()
            target[j-1] = value
            rows.append(Step(f"{kind}{j}", j, f"J{j} {kind} stop · {direction}",
                             fixture_cue + "Keep the other links still. Observe the actual end of "
                             "travel, separate from an obstruction or a software limit. Stop at "
                             "first resistance. The model angle is a plausibility reference. "
                             "Skip if the physical stop cannot be identified safely.",
                             target, kind, fixture=True,
                             confirmation=f"I independently identified the {direction} stop."))
        rows.append(Step(f"centre{j}", j, f"Fixture J{j} · Recheck the reference",
                         fixture_cue + "With support, return to the same independent reference mark.",
                         neutral.copy(), "centre", fixture=True,
                         confirmation="I rechecked the same reference mark on the fixture."))
    return rows


def _wrong_joint(delta, i):
    """Catch a mixed-up joint. Each motor has its own encoder, so a small drift elsewhere is harmless."""
    other = np.abs(delta[:7])
    other[i] = 0
    k = int(np.argmax(other))
    if other[k] > max(OTHER_JOINT_DEG*D, min(20*D, .5*abs(delta[i]))):
        return f"J{k+1} moved {other[k]/D:.0f}°. Hold it, move only J{i+1}, and try again."
    return ""


def _hanging_shoulder(captured):
    """J1 from both sides of vertical, so its friction cancels. J2 only settles from outside."""
    ref = sample(captured["rest3"])[:2].copy()
    if "rest0" in captured and "rest1" in captured:
        ref[0] = (sample(captured["rest0"])[0] + sample(captured["rest1"])[0])/2
    return ref


def _endpoint_problem(row, q, captured, model, neutral_key):
    j = row.joint
    i = j-1
    if row.kind == "fixture":
        if np.max(abs(q[:7] - row.target)) > 5*D:
            return "Fixture reference differs by over 5°. Check the model and independent mark."
        return ""
    initial = captured.get(neutral_key)
    if initial is None:
        return "Record the preceding neutral reference first."
    initial = sample(initial)
    delta = q - initial
    if row.kind == "centre":
        if f"low{j}" not in captured or f"high{j}" not in captured:
            return "Record both physical endpoints before rechecking the reference."
        if abs(delta[i]) > 4*D:
            return (f"J{j} is {abs(delta[i])/D:.1f}° from where it was centred before. "
                    "Line up the same marks within 4°.")
        if j in TWOSIDED:
            midpoint = (captured[f"low{j}"][i] + captured[f"high{j}"][i])/2
            if abs(q[i] - midpoint) > 5*D:
                return (f"J{j} is {abs(q[i]-midpoint)/D:.1f}° from the middle of its two stops. "
                        "Check the marks and both stops.")
        return ""

    is_high = row.kind == "high"
    sign = 1 if is_high else -1
    if is_high and f"low{j}" not in captured:
        return "Record the lower physical endpoint first."
    # The unmeasured shoulder stops can differ from nominal more than the other joints.
    known = known_stop(model, j, is_high)
    tolerance = (15 if j in (1, 2) and not known else 4)*D
    lower, upper = endpoint_references(model)
    endpoint = upper[i] if is_high else lower[i]
    from_reference = abs(endpoint - initial[i])
    if sign*delta[i] < max(2*D, .6*from_reference) or abs(q[i] - endpoint) > tolerance:
        return (f"J{j} reads {q[i]/D:+.1f}°, but this stop is expected near {endpoint/D:+.1f}°. "
                "Turn it to the stop without forcing it, or skip and review the reference.")
    other = _wrong_joint(delta, i)
    if other:
        return other
    if is_high and q[i] <= sample(captured[f"low{j}"])[i]:
        return "The recorded endpoints are reversed."
    if j == 4 and row.kind == "low" and "straight" in captured:
        if abs(q[i] - sample(captured["straight"])[i]) > 2*D:
            return "The fixture stop and in-place straight reference disagree by over 2°."
    return ""


def _wrist_clearance_problem(row, arm, captured, model):
    required = {"back": ("out",), "unback": ("out", "back")}.get(row.key, ("out", "back"))
    if row.key != "out" and any(key not in captured for key in required):
        return "Record the earlier clearance checks first. Skip if unsure."
    if "rest3" not in captured:
        return "Record the relaxed shoulder reference first."
    # Checked against the desk, stand and other arm for J2 12-40° out and J1 11-18°
    # back, with full wrist sweeps, 10° of elbow bend and 8° of twist.
    moved = (arm[:2] - _hanging_shoulder(captured)) / D
    out = moved[1] * jc.expected_sign(model, 2, model.guide_rest)
    back = -moved[0] * jc.expected_sign(model, 1, model.guide_rest)
    if not 14 <= out <= 34:
        return f"The arm is {out:.0f}° out to the side. Hold it at about 22° (14° to 34°)."
    if row.key in ("out", "unback"):
        if abs(back) > OTHER_JOINT_DEG:
            return f"The arm is {abs(back):.0f}° {'back' if back > 0 else 'forward'}. Let J1 hang straight down."
    elif not 11 <= back <= 17:
        return f"The arm is {back:.0f}° back. Hold it at about 14° (11° to 17°), clear of the desk."
    if abs(arm[3]) > 8*D:
        return f"The elbow is bent {abs(arm[3])/D:.0f}°. Straighten it to under 8°."
    centred = (2, 4) if row.kind != "clear" else (2, 4, 5, 6)
    k = max(centred, key=lambda n: abs(arm[n]))
    if abs(arm[k]) > 8*D:
        return f"J{k+1} is {abs(arm[k])/D:.0f}° from centre. Centre it to within 8°."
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
    """Reject reversed, coupled, unconfirmed, or incomplete captures."""
    q = sample(q)
    if row.confirmation and not confirmed:
        return row.confirmation + " Confirm this before recording."
    if row.fixture:
        return _endpoint_problem(row, q, captured, model, f"fixture{row.joint}")
    if row.kind == "gripper":
        return _gripper_problem(row, q, captured)

    arm = q[:7]
    i, key = row.joint-1, row.key
    if row.joint in (6, 7) or row.kind == "clear":
        problem = _wrist_clearance_problem(row, arm, captured, model)
        if problem or row.kind == "clear":
            return problem
    if row.kind in ("low", "high", "centre"):
        neutral_key = {3: "reopen8", 5: "centre3", 6: "back", 7: "centre6"}[row.joint]
        return _endpoint_problem(row, q, captured, model, neutral_key)
    if row.kind in ("base", "rest", "move"):
        if abs(arm[3]) > 5*D:
            return f"The elbow is bent {abs(arm[3])/D:.0f}°. Straighten it to under 5°."
        k = max((2, 4, 5, 6), key=lambda n: abs(arm[n]))
        if abs(arm[k]) > 8*D:
            return f"J{k+1} is {abs(arm[k])/D:.0f}° from centre. Centre the twists and wrist."
        gap = (arm[:2] - row.target[:2])/D
        if row.kind == "move":  # The swing itself has its own range below.
            gap[i] = 0
        k = int(np.argmax(abs(gap)))
        if abs(gap[k]) > 8:
            if key in ("rest0", "rest1") and k == 0:
                return f"J1 is still {abs(gap[0]):.0f}° from hanging. Tap the upper arm lightly so it drops."
            return (f"J{k+1} is {abs(gap[k]):.0f}° from its expected angle. Let the arm hang clear. "
                    "If it does, stop: the motor zero or the mounting needs a check.")
    if row.kind == "base":
        return ""
    if row.kind == "finish":
        if "base" not in captured:
            return "The first relaxed reading is missing."
        change = abs(arm - sample(captured["base"])[:7])/D
        k = int(np.argmax(change))
        if change[k] > OTHER_JOINT_DEG:
            return f"J{k+1} is {change[k]:.0f}° from where it started. Relax and centre the arm."
        return ""
    if key in ("move3", "rest3"):
        before = "move2" if key == "move3" else "move3"
        sign = -jc.expected_sign(model, 2, model.guide_rest)
        outward = -sign * (arm[1] - model.guide_rest[1])
        if key == "move3" and outward < 1*D:
            return "Stop short of hanging. Keep the arm clear of the body."
    elif row.kind in ("move", "rest"):
        n = int(key[-1])
        before = ("base" if n == 0 else f"rest{n-1}") if row.kind == "move" else f"move{n}"
        sign = jc.expected_sign(model, row.joint, model.guide_rest) * (-1 if n == 1 else 1)
        if row.kind == "rest":
            sign *= -1
    else:
        before, sign = ("rest3", 1) if key == "bend" else ("bend", -1)
    if before not in captured:
        return "Missing the preceding reference. Go back to record it, or skip."

    delta = q - sample(captured[before])
    if key in SWING_RANGE_DEG:
        low, high = SWING_RANGE_DEG[key]
        swing = sign*(arm[0] - model.guide_rest[0])/D
        way = "forward" if key == "move0" else "back"
        if swing < low:
            return (f"J1 is {max(swing, 0):.0f}° {way} of hanging. "
                    f"Go to about {SWING_DEG}° so gravity can pull it back.")
        if swing > high:
            return f"J1 is {swing:.0f}° {way} of hanging. Come back to about {SWING_DEG}°."
    needed = {"move": 2, "rest": 1 if row.joint == 2 else 2}.get(row.kind, 5)
    if sign*delta[i] < needed*D:
        if key in ("rest0", "rest1"):
            return "J1 has not dropped back yet. Let go, then tap the upper arm lightly."
        return ((f"J{row.joint} moved in the wrong direction. " if sign*delta[i] < -.5*D else
                 f"J{row.joint} moved only {abs(delta[i])/D:.1f}°. It needs at least {needed}°. ")
                + "Check the highlighted joint. Do not force it.")
    if row.kind != "rest":  # Settling starts from a supported pose, so only its end counts.
        other = _wrong_joint(delta, i)
        if other:
            return other
    if key in ("move2", "move3") and abs(delta[i]) > 14*D:
        return f"J2 moved {abs(delta[i])/D:.0f}°. Use a smaller swing."
    if row.kind == "bend" and abs(delta[i]) > 12*D:
        return "Use a smaller elbow bend."
    if row.kind == "straight" and abs(arm[i]) > 5*D:
        return "Straight elbow differs by over 5°. Check the reference. Never press harder."
    return ""


def live_hint(row, q, model):
    """How far the highlighted joint has moved, for steps that ask for an amount."""
    if row.kind not in ("move", "clear", "bend") or row.key == "unback":
        return ""
    i = row.joint-1
    aim = (row.target[i] - model.guide_rest[i])/D
    now = (sample(q)[i] - model.guide_rest[i])/D * np.sign(aim)
    return f"J{row.joint}: {now:.0f}° now, aim for about {abs(aim):.0f}°. Then hold still."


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
    """Recheck every sample on replay. Never edit motor or model zeros."""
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
                  issues=[], estimates_deg={}, software_offset_rad=None, arm_endpoints={},
                  gripper=_gripper_report({}, [], practice))
    if source_hash != model.guide_hash:
        result["issues"].append("The saved robot model differs. Repeat with this URDF.")
        return result

    for value in captured.values():
        sample(value)
    for row in rows:
        if row.key not in captured:
            issue = f"J{row.joint} · {row.title} was skipped."
        else:
            problem = sample_problem(row, captured[row.key], captured, model,
                                     confirmed=practice or row.key in confirmed)
            issue = f"{row.key} · {problem}" if problem else ""
        if issue:
            result["issues"].append(issue)
            if row.joint == 8:
                result["gripper"]["issues"].append(issue)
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
    if result["issues"]:
        return result
    if result["gripper"]["issues"]:
        result["issues"].extend(result["gripper"]["issues"])

    settles = np.array([sample(captured[key])[:7] for key in SETTLES])
    findings = [jc.analyse_sweep(model, j, [sample(captured[f"low{j}"])[:7],
                                            sample(captured[f"high{j}"])[:7]])
                for j in (4, *TWOSIDED)]
    # Correct the measured elbow and wrist before inferring gravity at the shoulders.
    for finding in findings:
        if finding.delta_rad is not None:
            settles[:, finding.joint-1] -= finding.delta_rad
    # Pair opposite approaches: J1 from the forward and the back swing, J2 from the first
    # and the last settle. Counting every settle would weigh one side of the friction more.
    pairs = np.repeat(settles.mean(axis=0)[None], 2, axis=0)
    pairs[:, 0] = settles[[1, 2], 0]
    pairs[:, 1] = settles[[0, 3], 1]
    findings += jc.analyse_gravity(model, pairs)
    if np.any(np.ptp(pairs[:, :2], axis=0) < .04*D):
        result["issues"].append("One shoulder never changed between settles. Repeat the gravity checks.")
    result["findings"] = {}
    for finding in sorted(findings, key=lambda item: item.joint):
        name = f"J{finding.joint}"
        result["findings"][name] = finding.to_dict()
        result["estimates_deg"][name] = finding.delta_deg
        result["issues"].extend(f"{name} · {flag}" for flag in finding.flags)
        if finding.verdict != "OK":
            result["issues"].append(f"{name} needs review. Repeat the physical reference check.")
    if result["issues"]:
        result["status"] = "REVIEW"
    elif practice:
        result["status"] = "PRACTICE"
    else:
        result["status"] = "MEASURED"
        result["software_offset_rad"] = [float(result["estimates_deg"][f"J{i}"]*D) for i in range(1, 8)]
    return result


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
