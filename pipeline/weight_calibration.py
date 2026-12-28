"""Per-arm scale calibration. Separate raw, locked evidence from the user's scale entry."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from .held_weight import CAP_KG
from .pick_target import object_name


def _fit(pairs):
    x = np.array([p["raw_g"] for p in pairs])
    y = np.array([p["scale_g"] for p in pairs])
    if len(x) < 2 or np.ptp(x) < 25 or np.ptp(y) < 25:
        return None
    a, b = np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]
    if not .5 <= a <= 1.5 or abs(b) > 250:
        return None
    return dict(gain=float(a), offset_g=float(b), low_g=float(min(y)), high_g=float(max(y)))


def _group(pairs):
    if len(pairs) < 3 or not (fit := _fit(pairs)):
        return None
    # Leave out every replicate of this object together. A fit on two other
    # distinct weights suffices for the first three-object validation.
    holdout = {}
    for name in {p["name"].casefold() for p in pairs}:
        other = _fit([p for p in pairs if p["name"].casefold() != name])
        if other:
            for p in pairs:
                if p["name"].casefold() == name:
                    holdout[p["id"]] = other["gain"] * p["raw_g"] + other["offset_g"] - p["scale_g"]
    if len({p["name"].casefold() for p in pairs}) < 3 or len(holdout) < 2:
        return None
    errors = np.array(list(holdout.values()))
    return dict(fit, holdout=holdout, mae_g=float(np.mean(abs(errors))),
                error_g=float(np.sqrt(np.mean(errors**2))), n=len(pairs))


def fits(pairs):
    group = _group(pairs)
    out = {"all": group} if group else {}
    if len(pairs) >= 5:
        for pose in CAP_KG:
            sub = [p for p in pairs if p["pose"] == pose]
            if f := _group(sub):
                out[pose] = f
    return out


def suggest(pairs, pose):
    cap = int(CAP_KG[pose] * 1000)
    points = sorted([0, cap] + [p["scale_g"] for p in pairs if p["pose"] == pose and p["scale_g"] <= cap])
    a, b = max(zip(points, points[1:]), key=lambda ab: ab[1] - ab[0])
    return round((a + b) / 2)


def now():
    return datetime.now(timezone.utc).isoformat()


class Calibration:
    """One writer (the Studio session lock). Atomic replacements include every older version."""

    def __init__(self, root: Path, arm: str):
        if arm not in ("left", "right"):
            raise ValueError("Choose left or right")
        self.arm = arm
        self.path = root / f"{arm}.json"
        self.events = json.loads(self.path.read_text()) if self.path.exists() else []
        self.pending = None

    @property
    def current(self):
        return self.events[-1] if self.events else {"pairs": [], "active": {}, "previous": -1}

    def fit(self, pose):
        active = self.current["active"]
        return active.get(pose, active.get("all"))

    def view(self, pose):
        c = self.current
        return dict(pairs=c["pairs"], active=c["active"], proposed=fits(c["pairs"]),
                    pending=self.pending, next_g=suggest(c["pairs"], pose),
                    can_undo=c["previous"] >= -1 and bool(self.events), revision=len(self.events))

    def _save(self, action, pairs, active, previous=None):
        event = dict(date=now(), action=action, pairs=pairs, active=active,
                     previous=len(self.events)-1 if previous is None else previous)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([*self.events, event], allow_nan=False, indent=1))
        os.replace(tmp, self.path)
        self.events.append(event)

    def lock(self, reading, name):
        if self.pending:
            raise ValueError("Enter the scale value for the locked object or discard it")
        if (reading["state"] not in ("ok", "heavy", "too light to weigh") or
                not reading.get("precise") or not reading.get("referenced")):
            raise ValueError("A fresh two-direction weighing is required")
        self.pending = dict(id=uuid4().hex, date=now(), arm=self.arm, name=object_name(name),
                            **{k: reading[k] for k in ("pose", "raw_g", "grams", "plus_minus_g", "temperature_c")})

    def enter(self, token, scale_g):
        if not self.pending or self.pending["id"] != token:
            raise ValueError("This is not the locked reading")
        if type(scale_g) not in (float, int) or not math.isfinite(scale_g) or not 0 < scale_g <= 6000:
            raise ValueError("Enter the scale value in grams (above 0 and at most 6000)")
        c = self.current
        self._save("pair", [*c["pairs"], dict(self.pending, scale_g=scale_g)], c["active"])
        self.pending = None

    def edit(self, action, revision, pair_id=None):
        if revision != len(self.events) or self.pending:
            raise ValueError("Refresh the pairs and finish any locked reading first")
        c = self.current
        if action == "apply":
            proposed = fits(c["pairs"])
            if "all" not in proposed:
                raise ValueError("Use at least three distinct objects with a good spread of weights")
            self._save(action, c["pairs"], proposed)
        elif action == "remove":
            remaining = [p for p in c["pairs"] if p["id"] != pair_id]
            if len(remaining) == len(c["pairs"]):
                raise ValueError("Unknown pair")
            # Never continue using a fit that may contain the rejected measurement.
            self._save(action, remaining, {})
        elif action == "undo" and self.events and c["previous"] >= -1:
            idx = c["previous"]
            prev = self.events[idx] if idx >= 0 else dict(pairs=[], active={}, previous=-2)
            self._save(action, prev["pairs"], prev["active"], prev["previous"])
        else:
            raise ValueError("No such change")
