#!/usr/bin/env python3
"""Damiao (DM-J4310 / DM-J4340 / DM-J8009) CAN feedback decoding, read-only.

Why this exists
---------------
Two questions keep coming back and neither can be answered from ROS alone:

* *Are the motors alive, and are any of them in a fault state?* ros2_control
  reports joint positions, not the Damiao status nibble (over-temperature,
  under-voltage, lost communication, overload ...).
* *Does /joint_states equal the raw motor position?* If the hardware interface
  applies a sign flip or an offset per joint, the URDF and the encoder disagree
  in a way RViz shows as "the model does not match the arm".

Both are answered by **listening** to the bus. ros2_control polls every motor
at ~100-1000 Hz and each reply is broadcast on the wire; a second SocketCAN
socket sees every frame without sending anything. Nothing in this module ever
writes to the bus.

Frame layout (Damiao MIT feedback, classical CAN, 8 bytes), CAN id = master id
(OpenArm: 0x11..0x18 for joints 1..7 + gripper)::

    d0      = (state << 4) | (motor_id & 0x0F)
    d1..d2  = position, uint16 over [-P_MAX, P_MAX]
    d3..d4h = velocity, uint12 over [-V_MAX, V_MAX]
    d4l..d5 = torque,   uint12 over [-T_MAX, T_MAX]
    d6      = MOS temperature   (deg C)
    d7      = rotor temperature (deg C)

Limits are the vendor defaults that ``openarm_can`` also uses. P_MAX = 12.5 rad
for all three motor types; if a motor was re-configured with a different P_MAX
the positions here scale wrongly while the *zero* stays right, which is why the
comparison tool reports both offset and scale.
"""

from __future__ import annotations

import math
import socket
import struct
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# motor type -> (P_MAX rad, V_MAX rad/s, T_MAX Nm)
LIMITS: Dict[str, Tuple[float, float, float]] = {
    "DM4310": (12.5, 30.0, 10.0),
    "DM4340": (12.5, 8.0, 28.0),
    "DM8009": (12.5, 45.0, 54.0),
}

# OpenArm v10 arm layout: joint index -> (motor type, send id, recv/master id)
OPENARM_MOTORS: Tuple[Tuple[str, int, int], ...] = (
    ("DM8009", 0x01, 0x11),
    ("DM8009", 0x02, 0x12),
    ("DM4340", 0x03, 0x13),
    ("DM4340", 0x04, 0x14),
    ("DM4310", 0x05, 0x15),
    ("DM4310", 0x06, 0x16),
    ("DM4310", 0x07, 0x17),
    ("DM4310", 0x08, 0x18),   # gripper
)

STATE_NAMES = {
    0x0: "disabled",
    0x1: "enabled",
    0x8: "over-voltage",
    0x9: "under-voltage",
    0xA: "over-current",
    0xB: "MOS over-temperature",
    0xC: "rotor over-temperature",
    0xD: "communication lost",
    0xE: "overload",
}
FAULT_STATES = {0x8, 0x9, 0xA, 0xB, 0xC, 0xD, 0xE}


def _uint_to_float(x: int, lo: float, hi: float, bits: int) -> float:
    span = hi - lo
    return float(x) * span / float((1 << bits) - 1) + lo


@dataclass(frozen=True)
class Feedback:
    can_id: int
    motor_id: int
    state: int
    position: float
    velocity: float
    torque: float
    t_mos: int
    t_rotor: int
    stamp: float = 0.0

    @property
    def state_name(self) -> str:
        return STATE_NAMES.get(self.state, f"unknown(0x{self.state:X})")

    @property
    def is_fault(self) -> bool:
        return self.state in FAULT_STATES


def decode_feedback(can_id: int, data: bytes, motor_type: str = "DM4310",
                    stamp: float = 0.0) -> Optional[Feedback]:
    """Decode one Damiao MIT feedback frame. Returns None for non-feedback frames."""
    if len(data) < 8:
        return None
    pmax, vmax, tmax = LIMITS[motor_type]
    d = bytes(data[:8])
    state = (d[0] >> 4) & 0x0F
    motor_id = d[0] & 0x0F
    p_int = (d[1] << 8) | d[2]
    v_int = (d[3] << 4) | (d[4] >> 4)
    t_int = ((d[4] & 0x0F) << 8) | d[5]
    return Feedback(
        can_id=can_id,
        motor_id=motor_id,
        state=state,
        position=_uint_to_float(p_int, -pmax, pmax, 16),
        velocity=_uint_to_float(v_int, -vmax, vmax, 12),
        torque=_uint_to_float(t_int, -tmax, tmax, 12),
        t_mos=int(d[6]),
        t_rotor=int(d[7]),
        stamp=stamp,
    )


def encode_feedback(motor_id: int, state: int, position: float, velocity: float = 0.0,
                    torque: float = 0.0, t_mos: int = 30, t_rotor: int = 30,
                    motor_type: str = "DM4310") -> bytes:
    """Inverse of :func:`decode_feedback`. Used by the tests only."""
    pmax, vmax, tmax = LIMITS[motor_type]

    def f2u(x: float, lo: float, hi: float, bits: int) -> int:
        x = min(max(x, lo), hi)
        return int(round((x - lo) * ((1 << bits) - 1) / (hi - lo)))

    p = f2u(position, -pmax, pmax, 16)
    v = f2u(velocity, -vmax, vmax, 12)
    t = f2u(torque, -tmax, tmax, 12)
    return bytes([
        ((state & 0x0F) << 4) | (motor_id & 0x0F),
        (p >> 8) & 0xFF, p & 0xFF,
        (v >> 4) & 0xFF, ((v & 0x0F) << 4) | ((t >> 8) & 0x0F),
        t & 0xFF, t_mos & 0xFF, t_rotor & 0xFF,
    ])


def master_id_table() -> Dict[int, Tuple[int, str]]:
    """CAN id -> (joint index 0..7, motor type) for one OpenArm arm."""
    return {recv: (i, mtype) for i, (mtype, _send, recv) in enumerate(OPENARM_MOTORS)}


@dataclass
class BusSnapshot:
    """Latest feedback per joint on one interface, plus traffic statistics."""

    iface: str
    frames: int = 0
    other_frames: int = 0
    duration_s: float = 0.0
    latest: Dict[int, Feedback] = field(default_factory=dict)   # joint index -> fb
    seen_ids: Dict[int, int] = field(default_factory=dict)      # can id -> count
    error: Optional[str] = None

    def positions(self) -> List[Optional[float]]:
        return [self.latest[i].position if i in self.latest else None for i in range(8)]

    def faults(self) -> List[Tuple[int, str]]:
        return [(i, fb.state_name) for i, fb in sorted(self.latest.items()) if fb.is_fault]

    def summary_lines(self) -> List[str]:
        if self.error:
            return [f"{self.iface}: {self.error}"]
        out = [f"{self.iface}: {self.frames} feedback frames, {self.other_frames} other, "
               f"{self.duration_s:.1f} s"]
        names = ["J1", "J2", "J3", "J4", "J5", "J6", "J7", "grip"]
        for i in range(8):
            fb = self.latest.get(i)
            if fb is None:
                out.append(f"  {names[i]:>4}  (no feedback seen)")
                continue
            out.append(
                f"  {names[i]:>4}  {fb.state_name:<22} pos {fb.position:+8.4f} rad "
                f"({math.degrees(fb.position):+8.2f} deg)  vel {fb.velocity:+6.2f}  "
                f"tau {fb.torque:+6.2f} Nm  T_mos {fb.t_mos:3d}C  T_rotor {fb.t_rotor:3d}C"
            )
        return out


def sniff(iface: str, seconds: float = 1.0) -> BusSnapshot:
    """Passively read OpenArm feedback frames from a SocketCAN interface.

    Opens a raw CAN socket, never writes. If nothing is polling the motors (no
    ros2_control running) the snapshot is simply empty -- that is a valid
    answer ("bus up, silent"), not an error.
    """
    snap = BusSnapshot(iface=iface)
    table = master_id_table()
    try:
        s = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    except (AttributeError, OSError) as exc:
        snap.error = f"cannot open CAN socket: {exc}"
        return snap
    try:
        s.bind((iface,))
        s.settimeout(0.05)
        fmt = "=IB3x8s"
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            try:
                frame = s.recv(16)
            except socket.timeout:
                continue
            can_id, dlc, data = struct.unpack(fmt, frame)
            can_id &= socket.CAN_EFF_MASK if can_id & socket.CAN_EFF_FLAG else socket.CAN_SFF_MASK
            snap.seen_ids[can_id] = snap.seen_ids.get(can_id, 0) + 1
            if can_id in table and dlc == 8:
                idx, mtype = table[can_id]
                fb = decode_feedback(can_id, data[:dlc], mtype, stamp=time.monotonic())
                if fb is not None:
                    snap.latest[idx] = fb
                    snap.frames += 1
                    continue
            snap.other_frames += 1
        snap.duration_s = time.monotonic() - t0
    except OSError as exc:
        snap.error = f"{iface}: {exc}"
    finally:
        s.close()
    return snap


def compare_with_joint_states(
    raw: Sequence[Optional[float]], joint_states: Sequence[Optional[float]]
) -> List[Dict[str, object]]:
    """Per-joint raw-motor vs /joint_states comparison (joints 1..7).

    ``delta`` is joint_state - raw. A non-zero constant delta means the hardware
    interface applies an offset; ``joint_state ~= -raw`` means a sign flip.
    """
    rows = []
    for i in range(7):
        r = raw[i] if i < len(raw) else None
        j = joint_states[i] if i < len(joint_states) else None
        row: Dict[str, object] = {"joint": i + 1, "raw": r, "joint_state": j}
        if r is not None and j is not None:
            row["delta"] = j - r
            row["sign_flip_suspect"] = abs(j + r) < 0.02 and abs(r) > 0.05
            row["match"] = abs(j - r) < 0.01
        rows.append(row)
    return rows


__all__ = [
    "LIMITS", "OPENARM_MOTORS", "STATE_NAMES", "FAULT_STATES", "Feedback",
    "decode_feedback", "encode_feedback", "master_id_table", "BusSnapshot",
    "sniff", "compare_with_joint_states",
]
