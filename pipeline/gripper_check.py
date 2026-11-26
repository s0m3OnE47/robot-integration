#!/usr/bin/env python3
"""Close to a width, and prove a hold: finger encoder plus the gripper motor's own torque.

**Why the close needs changing.** ``autonomy.close_position_for_width`` closes to the *measured*
width minus 2 mm. For the TV remote the stereo width is 36.5-37.6 mm and the grasp width 38.9-40 mm
(docs/GRASP_POSE_TEST_REPORT.md 12.6), but the remote is 34 mm wide: closing to 37-38 mm stops the
jaws 1.5-2 mm short of each side, nothing is squeezed, and the shortfall test then reads "no grasp".
Stereo widens a dark object's edges by 3-6 mm, so the command must be set from the smaller of the
known and measured width, minus a squeeze that is larger than that error.

**Signals, both read-only:**

* finger encoder (``/joint_states`` ``openarm_<arm>_finger_joint1``, metres per finger; jaw gap
  ``2 * (q - 0.002)``, measured on this robot): where the jaws stopped;
* gripper motor torque, Damiao feedback frame 0x18 on the arm's CAN bus, read by a *passive*
  socket (``dm_can``; nothing is written). The hardware interface reports gripper effort as 0
  (``v10_simple_hardware.cpp:322``), so the bus is the only source. With the MIT position servo
  (kp_hand 30 Nm/rad in motor radians, ``control_gains.yaml``; 0.044 m of finger = 1.0472 rad),
  a jaw held open by the object by ``e`` metres of finger travel pushes back with about
  ``30 * 23.8 * e`` Nm. Contact: torque near that; empty: near zero.

The verdicts map onto the plan's ``verify_hold`` contract: ``held`` True / False, and
``empty_certain`` False when the reading cannot rule out a hold.
"""

from __future__ import annotations

import socket
import struct
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

FINGER_ZERO_M = 0.002            # autonomy.FINGER_ZERO_M: jaw gap = 2 * (q - FINGER_ZERO_M)
FINGER_MAX_M = 0.044
MOTOR_RAD_PER_M = 1.0472 / 0.044    # v10_simple_hardware.hpp GRIPPER_MOTOR_1_RADIANS / joint stroke
KP_HAND = 30.0                   # control_gains.yaml hand.kp (MIT, motor radians)
SQUEEZE_GAP_M = 0.006            # jaw gap commanded below the object's width: > stereo widening (3-6 mm)
HELD_TOL_M = 0.003               # achieved gap this close to the object's width (or wider): held
EMPTY_TOL_M = 0.0015             # achieved gap within this of the command: closed on nothing
MIN_CONTACT_TORQUE_FRAC = 0.4    # measured torque >= this x predicted: contact confirmed
GRIPPER_CAN_ID = 0x18
LEFT_ARM_CAN = "can0"            # scripts/openarm_pick.zsh: can0 = robot left (verified 2026-11-01)


def gap_from_q(q: float) -> float:
    return max(0.0, 2.0 * (float(q) - FINGER_ZERO_M))


def q_from_gap(gap: float) -> float:
    return float(np.clip(gap / 2.0 + FINGER_ZERO_M, 0.0, FINGER_MAX_M))


def close_command(*, known_width_m: Optional[float], measured_width_m: Optional[float],
                  squeeze_gap_m: float = SQUEEZE_GAP_M) -> Dict[str, Any]:
    """Finger command for a closing grasp, and what to expect from it."""
    widths = [w for w in (known_width_m, measured_width_m) if w is not None and w > 0]
    if not widths:
        raise ValueError("no width to close to: refusing an unbounded close")
    w = min(widths)
    gap_cmd = max(0.0, w - squeeze_gap_m)
    q_cmd = q_from_gap(gap_cmd)
    e = (w - gap_cmd) / 2.0                     # finger travel the object holds back
    return {"q_cmd": round(q_cmd, 5), "gap_cmd_m": round(gap_cmd, 4), "object_width_m": round(w, 4),
            "width_source": "known" if known_width_m is not None and w == known_width_m else "measured",
            "predicted_torque_nm": round(KP_HAND * MOTOR_RAD_PER_M * e, 2)}


def hold_verdict(finger_q: Sequence[float], *, q_cmd: float, object_width_m: float,
                 torque_nm: Optional[Sequence[float]] = None, predicted_torque_nm: Optional[float] = None,
                 plateau_band_m: float = 0.0005, min_samples: int = 5) -> Dict[str, Any]:
    """``{"held", "empty_certain", "width_m", "jaw_gap_m", "source", "reason", ...}`` from samples."""
    qs = [float(v) for v in finger_q if v is not None and np.isfinite(v)]
    out: Dict[str, Any] = {"held": None, "empty_certain": False, "width_m": None, "jaw_gap_m": None,
                           "source": "finger_encoder", "samples": len(qs)}
    if len(qs) < min_samples:
        out["reason"] = f"only {len(qs)} finger samples"
        return out
    q = float(np.median(qs))
    gap = gap_from_q(q)
    gap_cmd = gap_from_q(q_cmd)
    span = float(max(qs) - min(qs))
    out.update(width_m=round(gap, 4), jaw_gap_m=round(gap, 4), gap_cmd_m=round(gap_cmd, 4),
               plateau_mm=round(span * 1e3, 2))
    tau = None
    if torque_nm:
        tvals = [abs(float(t)) for t in torque_nm if t is not None and np.isfinite(t)]
        if tvals:
            tau = float(np.median(tvals))
            out["source"] = "finger_encoder+motor_torque"
            out["torque_nm"] = round(tau, 2)
            out["predicted_torque_nm"] = predicted_torque_nm
    if span > plateau_band_m:
        out["reason"] = f"fingers still moving ({span * 1e3:.2f} mm over the window)"
        return out
    if gap <= gap_cmd + EMPTY_TOL_M:
        out.update(held=False, empty_certain=tau is None or predicted_torque_nm is None
                   or tau < MIN_CONTACT_TORQUE_FRAC * predicted_torque_nm,
                   reason=f"jaws reached the command ({gap * 1e3:.1f} mm vs {gap_cmd * 1e3:.1f} mm): closed on nothing")
        return out
    if gap >= object_width_m - HELD_TOL_M:
        if tau is not None and predicted_torque_nm and tau < MIN_CONTACT_TORQUE_FRAC * predicted_torque_nm:
            out["reason"] = (f"jaws stopped at {gap * 1e3:.1f} mm, the object's width, but the motor pushes "
                             f"{tau:.2f} Nm against {predicted_torque_nm:.2f} predicted: no contact force")
            return out
        out.update(held=True, reason=f"jaws stopped at {gap * 1e3:.1f} mm against {object_width_m * 1e3:.1f} mm "
                                     f"(command {gap_cmd * 1e3:.1f} mm)" + ("" if tau is None else f", {tau:.2f} Nm"))
        return out
    out["reason"] = (f"jaws stopped at {gap * 1e3:.1f} mm: between the command ({gap_cmd * 1e3:.1f}) and the "
                     f"object ({object_width_m * 1e3:.1f}): partial or slipping hold")
    return out


def read_gripper_torque(iface: str = LEFT_ARM_CAN, seconds: float = 0.3) -> List[float]:
    """Gripper motor torque samples (Nm) from a passive CAN socket. Never writes. Empty when silent."""
    from .dm_can import decode_feedback

    out: List[float] = []
    try:
        s = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    except (AttributeError, OSError):
        return out
    try:
        s.bind((iface,))
        s.settimeout(0.05)
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            try:
                frame = s.recv(16)
            except socket.timeout:
                continue
            can_id, dlc, data = struct.unpack("=IB3x8s", frame)
            if (can_id & socket.CAN_SFF_MASK) == GRIPPER_CAN_ID and dlc == 8:
                fb = decode_feedback(GRIPPER_CAN_ID, data, "DM4310")
                if fb is not None:
                    out.append(float(fb.torque))
    except OSError:
        pass
    finally:
        s.close()
    return out


def make_hold_check(executor: Any, *, command: Dict[str, Any], iface: str = LEFT_ARM_CAN,
                    window_s: float = 0.3, read_torque: Any = read_gripper_torque) -> Any:
    """``RealBackend.hold_check``: samples the finger encoder and the motor torque, returns the verdict."""
    def check() -> Dict[str, Any]:
        qs: List[float] = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < window_s:
            try:
                qs.append(float(executor.finger_position()))
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.02)
        tau = read_torque(iface, window_s)
        return hold_verdict(qs, q_cmd=command["q_cmd"], object_width_m=command["object_width_m"],
                            torque_nm=tau, predicted_torque_nm=command.get("predicted_torque_nm"))
    return check


__all__ = ["close_command", "hold_verdict", "read_gripper_torque", "make_hold_check", "gap_from_q", "q_from_gap"]
