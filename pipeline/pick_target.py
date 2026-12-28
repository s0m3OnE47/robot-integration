"""Bind Studio's single object to the highlighted instance, including later re-scans."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np


def object_name(value: str) -> str:
    if (not isinstance(value, str) or len(value) > 80 or
            not re.fullmatch(r"[A-Za-z0-9 -]+", value) or not value.strip(" -") or
            value.lstrip().startswith("-")):
        raise ValueError("Enter one object name using up to 80 letters, digits, spaces or hyphens")
    return " ".join(value.split())


def matches(meta, name):
    return [i for i, label in enumerate(meta["labels"])
            if label.strip().casefold() == name.casefold()]


def preview(run: Path, out: Path, name: str, candidates) -> dict:
    """Show exactly the graspable segment proposed by this session, before GO."""
    import cv2

    meta = json.loads((run / "meta.json").read_text())
    ids = matches(meta, name)
    idx = next((int(c.seg_id) - 1 for c in candidates if int(c.seg_id) - 1 in ids), None)
    if idx is None:
        raise ValueError(f"No graspable {name} in the new capture")
    score = float(meta["confidences"][idx])
    image = cv2.imread(str(run / "left.png"))
    mask = (np.load(run / "sam2/segmap.npy") == idx + 1).astype("uint8")
    if image is None or not mask.any() or image.shape[:2] != mask.shape or not 0 <= score <= 1:
        raise ValueError(f"Missing outline or score for {name}")
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(image, contours, -1, (0, 0, 0), 4)
    cv2.drawContours(image, contours, -1, (0, 255, 255), 2)
    if not cv2.imwrite(str(out / "target.png"), image):
        raise ValueError("Could not save the confirmation image")
    return dict(name=name, count=len(ids), segment=idx + 1, score=score,
                box=meta["boxes_xyxy"][idx], token=out.name)


class ConfirmedTarget:
    """Refuse if another object's grasp could replace the one the operator saw."""
    def __init__(self, perceive, target):
        self.source, self.target = perceive, target

    def __getattr__(self, key):
        return getattr(self.source, key)

    def __call__(self, prompt, *, attempt, purpose):
        t = self.target
        p = self.source(t["name"] + ".", attempt=attempt, purpose=purpose)
        if purpose == "verify":  # the object should have moved, leave the lift check intact
            return p
        if not p.run_dir:
            raise ValueError("Lost the confirmed object")
        meta = json.loads((p.run_dir / "meta.json").read_text())
        ids, i = matches(meta, t["name"]), t["segment"] - 1
        old = np.asarray(t["box"])
        def overlaps(j):
            box = np.asarray(meta["boxes_xyxy"][j])
            inter = np.maximum(0, np.minimum(old[2:], box[2:]) - np.maximum(old[:2], box[:2])).prod()
            return inter > 0.5 * ((old[2:] - old[:2]).prod() + (box[2:] - box[:2]).prod() - inter)
        if [j for j in ids if overlaps(j)] != [i]:
            raise ValueError("The confirmed outline changed or is ambiguous. Start again")
        sid = str(i + 1)
        p.candidates = [c for c in p.candidates if str(c.seg_id) == sid]
        if not p.candidates or sid not in p.segments:
            raise ValueError("The confirmed object has no grasp")
        p.object_centroid_base = np.asarray(p.segments[sid]["xyz"])
        return p


# Two same-name objects can be swapped in segment order between captures, and a mask centroid
# can shift when fingers cover a different part. Lift verification therefore identifies the
# object by where the confirmed pre-grasp centroid is predicted to be after the commanded
# lift, using the same segment centroid definition before and after, and refuses when that
# is ambiguous (two matches), hidden (none), or when another same-name object still sits
# where the target was.
LIFT_MATCH_M = 0.014
LIFT_STILL_M = 0.010


def _segments(p):
    segs = getattr(p, "segments", None) or {}
    out = []
    for sid, v in segs.items():
        if not isinstance(v, dict):
            continue
        try:
            xyz = np.asarray(v.get("xyz"), dtype=float).reshape(3)
        except (TypeError, ValueError):
            continue
        if np.isfinite(xyz).all():
            out.append((str(sid), str(v.get("label", "")), xyz))
    return out


def lift_centroid(after, pre, tcp_delta, name=None, *, strict=False):
    """Centroid of the confirmed object after the short lift, or None when it cannot be told.

    ``strict`` is the Studio rule: unique match near the predicted lifted place, with no other
    same-name object left at the old place. Non-strict keeps the old fallback for captures
    without segment geometry, but still uses the predicted place when segments are present."""
    fallback = getattr(after, "object_centroid_base", None)
    segs = _segments(after)
    if pre is None or tcp_delta is None or not segs:
        return None if strict else fallback
    pre = np.asarray(pre, dtype=float).reshape(3)
    delta = np.asarray(tcp_delta, dtype=float).reshape(3)
    expected = pre + delta
    moved = float(np.linalg.norm(delta))
    rows = [(sid, xyz) for sid, lab, xyz in segs
            if name is None or lab.strip().casefold() == str(name).casefold()]
    close = [(sid, xyz) for sid, xyz in rows if np.linalg.norm(xyz - expected) <= LIFT_MATCH_M]
    if strict:
        if len(close) != 1:
            return None
        sid, xyz = close[0]
        if moved > LIFT_MATCH_M:
            if np.linalg.norm(xyz - pre) <= LIFT_MATCH_M:
                return None
            others = [(j, q) for j, q in rows if j != sid and np.linalg.norm(q - pre) <= LIFT_STILL_M]
            if others:
                return None
        return xyz
    if len(close) == 1:
        return close[0][1]
    if len(close) > 1:
        # Ambiguous near the predicted place: fail verification rather than guess.
        return None
    # Nothing near the predicted place: nearest same-name object is not evidence of a lift.
    return None


def _obj_pose(xyz, yaw, z_mid):
    T = np.eye(4)
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    T[:3, 0], T[:3, 2] = axis, z
    T[:3, 1] = np.cross(z, axis)
    T[:3, 3] = (float(xyz[0]), float(xyz[1]), float(z_mid))
    return T


def held_record(target, segment, grasp_T, table_top_z, finger_m=None):
    """Envelope of the confirmed, actually grasped object in the tool frame of the grasp.

    ``segment`` is the perception segment of the confirmed target from the pickup capture;
    ``grasp_T`` is the base-frame tool pose of the grasp that was commanded and verified."""
    if not isinstance(target, dict) or not isinstance(segment, dict):
        raise ValueError("Missing confirmed target geometry")
    ext = np.asarray(segment.get("extent_m"), dtype=float).reshape(-1)
    if ext.size < 2 or not np.isfinite(ext[:2]).all() or np.min(ext[:2]) <= 0:
        raise ValueError("Missing measured object footprint")
    L, W = float(ext[0]), float(ext[1])   # x along the segment's major (yaw) axis, y across it
    yaw = float(segment.get("yaw_rad", 0.0))
    top = float(segment.get("top_z", segment["xyz"][2]))
    H = top - float(table_top_z)
    if not np.isfinite(H) or H <= 0.001:
        raise ValueError("Missing measured object height")
    obj_xy = segment["xyz"]
    # Extent is along (major, minor): rotate the box axes to match the major axis.
    T_obj = _obj_pose(obj_xy, yaw, float(table_top_z) + H / 2)
    T_grasp = np.asarray(grasp_T, dtype=float).reshape(4, 4)
    if not np.isfinite(T_grasp).all() or abs(np.linalg.det(T_grasp[:3, :3]) - 1) > 1e-3:
        raise ValueError("Invalid executed grasp pose")
    rel = np.linalg.inv(T_grasp) @ T_obj
    rec = {
        "token": str(target["token"]),
        "name": str(target["name"]),
        "segment": int(target["segment"]),
        "size_m": [L, W, float(H)],
        "T_tcp_obj": [[round(float(v), 6) for v in row] for row in rel],
        "centre_tcp_m": [round(float(v), 6) for v in rel[:3, 3]],
    }
    if finger_m is not None:
        f = float(finger_m)
        if not np.isfinite(f):
            raise ValueError("Missing finger position")
        rec["finger_m"] = round(f, 5)
    return rec


def valid_held(rec, target, name):
    """True only for an envelope bound to this confirmed target and object."""
    try:
        if not isinstance(rec, dict) or not isinstance(target, dict):
            return False
        if (rec.get("token") != target.get("token") or rec.get("name") != name
                or target.get("name") != name or rec.get("name") != target.get("name")
                or int(rec.get("segment")) != int(target.get("segment"))):
            return False
        size = np.asarray(rec.get("size_m"), dtype=float).reshape(3)
        T = np.asarray(rec.get("T_tcp_obj"), dtype=float).reshape(4, 4)
        f = float(rec.get("finger_m"))
        if not (np.isfinite(size).all() and np.isfinite(T).all() and np.isfinite(f)):
            return False
        if np.min(size) <= 0 or np.min(size) > .5 or not 0 < f < .04:
            return False
        if T.shape != (4, 4) or not np.allclose(T[3], (0, 0, 0, 1), atol=1e-6):
            return False
        R = T[:3, :3]
        return bool(abs(np.linalg.det(R) - 1) < 1e-3 and np.max(abs(R @ R.T - np.eye(3))) < 1e-3)
    except (TypeError, ValueError, KeyError):
        return False


def _lift_method(self, after, pre, tcp_delta):
    return lift_centroid(after, pre, tcp_delta, self.target.get("name"), strict=True)


ConfirmedTarget.lift_centroid = _lift_method
