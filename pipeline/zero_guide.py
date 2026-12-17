"""Vision-free V1 calibration checks and offline position kinematics.

All samples and offsets are seven angles in radians. Display values use
degrees and millimetres. No ROS, camera, CAN, or motor interface in this file.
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


def steps(model):
    """Build a new list per arm. All directions refer to the robot's own body."""
    rest = model.guide_rest.copy()
    lo, hi = model.joint_limits()
    rows = []

    def add(key, j, title, cue, kind, value=None):
        target = rest.copy()
        if value is not None:
            target[j-1] = value
        rows.append(Step(key, j, title, cue, target, kind))

    add("base", 1, "Find the relaxed pose",
        "Start with the arm already hanging clear. Keep the elbow nearly straight and centre the wrist. "
        "Stay ready to support the arm. Never pull it to all zeros.", "base")
    for index, (j, direction, sign) in enumerate([
        (1, "forward", 1), (1, "back", -1), (2, "outward", 1), (2, "outward again", 1)
    ]):
        expected = jc.expected_sign(model, j, rest) * sign
        add(f"move{index}", j, f"Swing a little {direction}",
            f"Support the forearm. Move the whole arm {direction} a few degrees from rest. "
            "Keep the elbow straight. Stop if the stand or desk is close.", "move",
            rest[j-1] + expected * 5*D)
        add(f"rest{index}", j, "Let it settle",
            "Guide the arm back toward vertical. Let it settle under gravity without pushing. "
            "Keep a hand ready to catch it. Record only once it is still.", "rest")
    add("bend", 4, "Bend the elbow slightly",
        "Keep the upper arm hanging. Support the wrist and bring the forearm a little forward. "
        "Keep clear of the desk.", "bend", 9*D)
    add("straight", 4, "Check the straight elbow",
        "Support the wrist. Ease the elbow back until the forearm lines up with the upper arm. "
        "Stop at the first natural resistance. This is the physical straight reference, near 0 deg; "
        "it is not the 0.04 rad command floor or the 0.05 rad hanging display. Never push through a stop.",
        "straight", 0.)
    for j in TWOSIDED:
        if j == 6:
            # In a vertical posture, J6 can hit the pedestal and J7 can hit the desk.
            # Provide space before inviting either wrist check.
            mirror = 1 if model.arm == "left" else -1
            rest[1] -= mirror*22*D
            add("out", 2, "Make room for the wrist",
                "Support the straight arm. Move it outward by about 22° if clear. "
                "Use a helper to hold the upper arm for the wrist checks.", "clear")
            rest[0] += mirror*14*D
            add("back", 1, "Clear the desk",
                "Keep the arm out. With support, guide it about 14° back if clear. "
                "Check the full wrist arc by eye. Skip the wrist checks if clearance is uncertain.", "clear")
        directions = {
            3: ("counterclockwise", "clockwise", "Turn the upper arm. Keep the forearm aligned."),
            5: ("counterclockwise", "clockwise", "Hold the elbow steady. Turn only the forearm."),
            6: ("robot right", "robot left", "Support the wrist and tilt the hand sideways."),
            7: (("forward" if model.arm == "left" else "back"),
                ("back" if model.arm == "left" else "forward"), "Bend only the wrist."),
        }
        a, b, action = directions[j]
        if j in (3, 5):
            action += " Look down from the shoulder."
        for kind, label, value in [("low", a, lo[j-1]), ("high", b, hi[j-1])]:
            title = f"Turn {label}" if j in (3, 5) else (
                f"Tilt toward {label}" if j == 6 else f"Bend the wrist {label}")
            add(f"{kind}{j}", j, title,
                f"{action} Put a tape witness mark across the joint on both moving parts and watch "
                "the marks separate. Feel for the first natural limit. Never force the angle shown. "
                "Skip if anything is in the way.", kind, value)
        add(f"centre{j}", j, "Return to centre",
            "Line up the two witness marks, the joint's centre marks, or a straight reference. "
            "Keep the other joints steady. If you cannot identify centre, skip this check.",
            "centre", 0.)
    rest[0] = model.guide_rest[0]
    add("unback", 1, "Bring the shoulder forward",
        "Centre the wrist. Keep the arm out to the side. With your helper, undo only the backward "
        "shoulder swing. Stop if the desk is close.", "clear")
    rest = model.guide_rest.copy()
    add("finish", 2, "Support the return",
        "With support, slowly bring the arm back to your starting position if clear. "
        "Keep fingers away from the stand and joint gaps.", "finish")
    return rows


def sample_problem(row, q, captured, model):
    """Reject implausible, reversed, coupled, or incomplete motion before advancing."""
    q = angles(q)
    i, key = row.joint-1, row.key
    if row.kind in ("base", "rest", "move"):
        if abs(q[3]) > 5*D:
            return "Elbow too bent for gravity. Check the straight reference or skip."
        if max(abs(q[[2, 4, 5, 6]])) > 8*D:
            return "Start with the twists and wrist centred. Check their references."
        if max(abs(q[:2] - row.target[:2])) > 8*D:
            return "Large shoulder mismatch. Verify the arm, mounting and encoder zeros."
    if row.joint in (6, 7) or row.kind == "clear":
        if (row.joint in (6, 7) or key == "unback") and ("out" not in captured or "back" not in captured):
            return "Both wrist clearance checks are required. Skip the wrist."
        if key == "back" and "out" not in captured:
            return "Check the outward clearance first."
        ref = angles(captured.get("rest3", model.guide_rest))
        deviation = (q[:2] - ref[:2]) - (row.target[:2] - model.guide_rest[:2])
        if np.max(abs(deviation)) > 3*D or abs(q[3]) > 5*D:
            return "Support the arm out to the side, clear of the desk. Skip if unsure."
        if row.kind == "clear":
            if np.max(abs(q[2:])) > 6*D:
                return "Keep the elbow straight and wrist centred. Skip if unsure."
            return ""
    if row.kind == "finish":
        if "base" in captured and np.max(abs(q - angles(captured["base"]))) > 4*D:
            return "Return differs from the start. Check that all joints are relaxed and centred."
        return ""
    if row.kind == "base":
        return ""
    if row.kind in ("move", "rest"):
        n = int(key[-1])
        before = ("base" if n == 0 else f"rest{n-1}") if row.kind == "move" else f"move{n}"
        sign = jc.expected_sign(model, row.joint, model.guide_rest) * (-1 if n == 1 else 1)
        if row.kind == "rest":
            sign *= -1
    elif row.kind in ("bend", "straight"):
        before, sign = ("rest3", 1) if key == "bend" else ("bend", -1)
    else:
        prior = {3: "straight", 5: "centre3", 6: "back", 7: "centre6"}
        before, sign = {"low": (prior[row.joint], -1), "high": (f"low{row.joint}", 1),
                        "centre": (f"high{row.joint}", -1)}[row.kind]
    if before not in captured:
        if row.kind in ("move", "low", "bend"):
            # An unrelated skipped check cannot validate a session. Still allow
            # collection of later independent measurements from their own neutral.
            return ""
        return "Missing the preceding reference. Go back to record it, or skip."
    delta = q - angles(captured[before])
    other = np.abs(np.delete(delta, i))
    if other.max() > max(2*D, min(6*D, .6*abs(delta[i]))):
        return "Another joint moved too far. Support the adjacent link and try again."
    if sign*delta[i] < (2 if row.kind in ("move", "rest") else 5)*D:
        return "Too little motion or wrong direction. Check the highlighted joint. Do not force it."
    if row.kind in ("move", "rest") and abs(delta[i]) > 7*D:
        return "Use a smaller swing with clear space on both sides."
    if row.kind == "bend" and abs(delta[i]) > 12*D:
        return "Use a smaller elbow bend."
    if row.kind == "straight" and abs(q[i]) > 5*D:
        return "Straight elbow differs by over 5°. Check the reference. Never press harder."
    if row.kind == "high":
        lo, hi = model.joint_limits()
        if abs(delta[i] - (hi[i]-lo[i])) > 6*D:
            return "Travel differs from the model by over 6°. Check obstructions. Skip if unsure."
    if row.kind == "centre":
        mid = (captured[f"low{row.joint}"][i] + captured[f"high{row.joint}"][i])/2
        if abs(q[i] - mid) > 3*D:
            return "Centre differs from the measured midpoint by over 3°. Check the reference."
    return ""


def example(model):
    """Synthetic, slightly different settles. Never eligible as measured offsets."""
    data = {}
    for row in steps(model):
        q = row.target.copy()
        if row.kind == "rest":
            q[:2] += D*np.array([[.18, .05], [-.18, -.05], [.04, .16], [-.04, -.16]])[int(row.key[-1])]
        data[row.key] = q.tolist()
    return data


def report(model, captured, *, practice, source_hash):
    """Recheck every sample on replay as well as capture. Never edit motor or model zeros."""
    rows = steps(model)
    result = dict(format=1, arm=model.arm, urdf_sha256=source_hash, practice=practice,
                  samples_rad=captured, status="INCOMPLETE", issues=[], estimates_deg={},
                  software_offset_rad=None)
    if source_hash != model.guide_hash:
        result["issues"].append("The saved robot model differs. Repeat with this URDF.")
        return result
    if not isinstance(practice, bool) or not isinstance(captured, dict):
        raise ValueError("Invalid session format.")
    for value in captured.values():
        angles(value)
    for row in rows:
        if row.key not in captured:
            result["issues"].append(f"J{row.joint} · {row.title} was skipped.")
            continue
        issue = sample_problem(row, captured[row.key], captured, model)
        if issue:
            result["issues"].append(f"{row.key} · {issue}")
    if result["issues"]:
        return result

    settles = np.array([captured[f"rest{i}"] for i in range(4)], dtype=float)
    findings = [jc.analyse_sweep(model, 4, [captured["bend"], captured["straight"]], rest=model.guide_rest)]
    for j in TWOSIDED:
        findings.append(jc.analyse_sweep(model, j, [captured[f"low{j}"], captured[f"high{j}"]]))
    # Correct the measured elbow and wrist before inferring gravity at the shoulders.
    # Preview J4=.05 would otherwise shift J1 by about a degree.
    for f in findings:
        if f.delta_rad is not None:
            settles[:, f.joint-1] -= f.delta_rad
    findings += jc.analyse_gravity(model, settles)
    if np.any(np.ptp(settles[:, :2], axis=0) < .04*D):
        result["issues"].append("One shoulder never changed between settles. Repeat the gravity checks.")
    result["findings"] = {}
    for f in sorted(findings, key=lambda x: x.joint):
        j = f"J{f.joint}"
        result["findings"][j] = f.to_dict()
        result["estimates_deg"][j] = f.delta_deg
        result["issues"].extend(f"{j} · {flag}" for flag in f.flags)
        if f.verdict != "OK":
            result["issues"].append(f"{j} needs review. Repeat the physical reference check.")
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
        q = solve_ik(model, T, q0=q)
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
