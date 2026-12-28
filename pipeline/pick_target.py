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
