"""Quasi-static payload estimator. Pure model / feedback code, no robot clients.

Angles and torques are measured, in joint order. Positive effort supports gravity.
An empty and loaded pair must be at the same commanded pose. Account for the
change of arm gravity at the *actual* sagged angles before estimating mass.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .droop import G, NOMINAL_KP
from .motor_specs import RATED, STEP, motor_rows

# Nm, from repeated rests and the spread of 38 settled observations on 28 Dec.
FRICTION = np.array([.65, .66, .63, 1.29, .10, .11, .12])
CAP_KG = {"level": .8, "down": 2.0}
MAX_AGE_S = 2.0


@dataclass(frozen=True)
class Sample:
    q: np.ndarray
    tau: np.ndarray
    stamp: float                   # monotonic clock
    command: np.ndarray | None = None
    temperature: np.ndarray | None = None
    finger: float | None = None
    moving: bool = False
    slipping: bool = False
    frozen: bool = False
    fault: bool = False

    def problem(self, now):
        if self.fault:
            return "Motor fault or disabled motor"
        if self.frozen:
            return "Frozen joint feedback"
        if self.moving:
            return "Arm still moving"
        if self.slipping:
            return "Grip changed. The object may be slipping"
        for a in (self.q, self.tau, self.temperature, self.command):
            if a is not None and (np.shape(a) != (7,) or not np.isfinite(a).all()):
                return "Missing or invalid joint data"
        if not np.isfinite(self.stamp) or (now is not None and not 0 <= now - self.stamp <= MAX_AGE_S):
            return "Old reading"
        return ""


def load_vector(model, q, centre=(0, 0, 0)):
    """Nm/kg of a mass at ``centre`` in the tool frame: how much it rises per radian of each joint.

    Taken from the joint axes where the links really are. Small steps of the joint readings would also contain
    the change of the arm's own bend, which is no lever of a motor, and they take ten times longer.
    """
    frames = model.fk(q)
    axes, origins = model.joint_axes_world(q, frames)
    T = frames[model.tcp_link]
    d = T[:3, :3] @ np.asarray(centre, dtype=float) + T[:3, 3] - origins
    return G * (axes[:, 0] * d[:, 1] - axes[:, 1] * d[:, 0])


def equilibrium(model, command, kg, centre=(0, 0, 0)):
    """Find q where Kp(command-q) supports both arm and object. Fail on divergence."""
    q = np.array(command, dtype=float)
    for _ in range(96):
        load = model.gravity_torques(q) + kg * load_vector(model, q, centre)
        new = command - load / NOMINAL_KP
        if np.max(abs(new - q)) < 1e-6:
            return new
        q = .8 * new + .2 * q
    raise ValueError("No steady pose for this load")


def sag_mm(model, q, kg, centre=(0, 0, 0)):
    """Extra fingertip drop from the object, excluding the arm's own sag. With the bend of a corrected arm."""
    load = kg * load_vector(model, q, centre)
    cmd = q + (model.gravity_torques(q) + load) / NOMINAL_KP
    empty = equilibrium(model, cmd, 0)
    loaded = next(iter(model.fk_fits(q, load).values()))     # the fit the arm aims with
    return float(1000 * (model.tcp_pose(empty)[2, 3] - loaded[model.tcp_link][2, 3]))


def unavailable(state, reason):
    return dict(state=state, reason=reason, grams=None, plus_minus_g=None, extra_sag_mm=None,
                motors=[], used=[], raw_g=None)


def _solve(model, q, centre, residual, lever, precise, referenced):
    # Treat a centre error as one common unknown force moment, not seven
    # independent errors. Otherwise a vertical wrist with a tiny lever can
    # dominate the answer. Use the shoulders for an initial mass estimate.
    axes, _ = model.joint_axes_world(q)
    moment = G * np.column_stack((-axes[:, 1], axes[:, 0]))
    sd = FRICTION * (.16 if precise else (1.42 if referenced else 1.65))
    base = sd**2 + STEP**2 / 6
    if not referenced:
        base += (.1 * model.gravity_torques(q))**2
    m = float(lever[:4] @ residual[:4] / max(.1, lever[:4] @ lever[:4]))
    for _ in range(3):
        # +/- 3 cm unknown centre, +/-10% torque gain. Approximate rectangular
        # errors with their standard deviations, including a common scale term.
        cov = np.diag(base + (.058 * m * lever)**2) + (.0173 * max(.10, abs(m)))**2 * (moment @ moment.T)
        w = np.linalg.solve(cov, lever)
        info = float(w @ lever)
        if info < 1:
            raise ValueError("Too little leverage in this pose")
        m = float(w @ residual / info)
    diff = residual - m * lever
    if diff @ np.linalg.solve(cov, diff) > 24 or m < -3 / np.sqrt(info):
        raise ValueError("Joint readings disagree. Check torque sign and the empty reading")
    sigma = float(np.hypot(1 / np.sqrt(info), .035 * m))
    used = [f"J{i+1}" for i, x in enumerate(w * lever / info) if abs(x) > .001]
    return m, sigma, used


def held_weight(model, loaded, empty=None, *, pose, centre=(0, 0, 0), fit=None, now=None, holding=True):
    """Return weight, 95% half-width, extra sag and motor evidence in one call.

    Single Sample = quick reading. A tuple (approached from below, from above)
    at one command and matching tare = precise reading. Tare is session-local.
    Missing tare is allowed only for a clearly marked, model-only quick reading.
    """
    if loaded is None:
        return unavailable("robot off", "No motor feedback")
    now = time.monotonic() if now is None else now
    rows = loaded if isinstance(loaded, tuple) else (loaded,)
    refs = empty if isinstance(empty, tuple) else (empty,)
    precise = len(rows) == 2
    if pose not in CAP_KG or len(rows) not in (1, 2) or len(refs) != len(rows):
        return unavailable("no reading", "Take an empty reading in this pose first")
    if precise and (None is rows[0] or None is rows[1] or any(r is None for r in refs)):
        return unavailable("no reading", "Both directions and the empty run are required")
    if np.shape(centre) != (3,) or not np.isfinite(centre).all():
        return unavailable("unreliable", "Invalid object centre")
    sample = rows[-1]
    delta, levers = [], []
    for data, tare in zip(rows, refs):
        bad = data.problem(now if data is sample else None)
        if bad:
            return unavailable("old reading" if bad == "Old reading" else "unreliable", bad)
        g = model.gravity_torques(data.q)
        residual = data.tau - g
        if tare is not None:
            if why := tare.problem(None):
                return unavailable("unreliable", "Bad empty reading. " + why)
            if data.temperature is not None and tare.temperature is not None:
                if np.max(data.temperature - tare.temperature) > 10:
                    return unavailable("unreliable", "Motor warmed by over 10 °C. Repeat the empty reading")
            if precise and (data.temperature is None or tare.temperature is None):
                return unavailable("unreliable", "Missing motor temperature")
            if data.command is not None and tare.command is not None:
                if np.max(abs(data.command - tare.command)) > .005:
                    return unavailable("unreliable", "Empty reading at a different command")
            elif precise or np.max(abs(data.q - tare.q)) > .30:
                return unavailable("unreliable", "Empty pose does not match")
            residual = residual - (tare.tau - model.gravity_torques(tare.q))
        delta.append(residual)
        levers.append(load_vector(model, data.q, centre))
    if precise:
        if (np.max(abs(rows[0].command - sample.command)) > .005 or
                not 0 < sample.stamp - rows[0].stamp < 120 or
                (sample.finger is not None and rows[0].finger is not None and
                 abs(sample.finger - rows[0].finger) > .001)):
            return unavailable("unreliable", "Pose, time or grip changed across the two passes")
    try:
        m, sd, used = _solve(model, sample.q, centre, np.mean(delta, axis=0),
                             np.mean(levers, axis=0), precise, empty is not None)
    except ValueError as exc:
        return unavailable("unreliable", str(exc))
    raw = m * 1000
    gain, offset, error = (fit["gain"], fit["offset_g"], fit["error_g"]) if fit else (1, 0, 0)
    value = max(0., raw * gain + offset)
    half = int(np.ceil(1.96 * np.hypot(1000 * sd * gain, error)))
    kg = value / 1000
    lever = levers[-1]
    need = g + kg * lever
    ratio = abs(sample.tau) / RATED
    tight = int(np.argmax(ratio))
    caps = np.divide(RATED - np.sign(lever) * g, abs(lever), out=np.full(7, np.inf), where=abs(lever) > .05)
    capacity = max(0., float(np.min(caps)))
    limit = min(CAP_KG[pose], capacity)
    # Calibration can never make an unsafe raw reading safe.
    upper = max(raw + 1960 * sd, value + half) / 1000
    if ratio.max() >= 1 or max(kg, m) > limit:
        state, why = "too heavy", "Above the weighing limit. No weighing sweep"
    elif not holding and abs(raw) <= half:
        state, why = "empty", "Empty reference"
    elif not holding:
        return unavailable("unreliable", "Unexpected load on the empty hand")
    elif upper >= limit or ratio.max() >= .8 or kg >= .8:
        state, why = "heavy", "Keep the hand down. Check the upper estimate before moving"
    elif value <= half:
        state, why = "too light to weigh", "The uncertainty includes zero"
    else:
        state, why = "ok", "Two directions averaged" if precise else "Quick estimate"
    if empty is None:
        why += " · arm model only, no matching empty reading"
    try:
        sink = sag_mm(model, sample.q, kg, centre)
    except ValueError:
        return unavailable("unreliable", "Unstable sag prediction")
    # An empty hand or an over-limit reading is not a calibrated weight, so the
    # calibration range does not apply to it.
    outside = bool(fit and state in ("ok", "heavy", "too light to weigh")
                   and not fit["low_g"] <= value <= fit["high_g"])
    return dict(state=state, reason=why, grams=round(value), plus_minus_g=half, raw_g=raw,
                upper_g=int(np.ceil(upper * 1000)), extra_sag_mm=round(sink, 1),
                used=used, pose=pose, precise=precise, referenced=empty is not None,
                temperature_c=None if sample.temperature is None else float(max(sample.temperature)),
                calibrated=bool(fit), outside_range=outside,
                motors=motor_rows(sample.tau, need, sample.temperature), most_loaded=f"J{tight+1}",
                rated_limit_kg=capacity, limiting=f"J{np.argmin(caps)+1}", limit_kg=limit)
