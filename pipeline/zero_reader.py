"""Disabled V1 encoder sampling. Only Damiao status queries are transmitted."""
from __future__ import annotations

import socket
import struct
import subprocess
import time

import numpy as np

from . import dm_can

DEFAULT_IFACE = {"left": "can0", "right": "can1"}
_FRAME = struct.Struct("=IB3x8s")


def bus_is_owned() -> bool:
    """Fail closed when process inspection is unavailable. This cannot detect every other bus client."""
    try:
        return subprocess.run(
            ["pgrep", "-f", r"(^|[[:space:]/])ros2_control_node([[:space:]]|$)"],
            capture_output=True, timeout=1, check=False,
        ).returncode != 1
    except (OSError, subprocess.TimeoutExpired):
        return True


class LimpReader:
    """Use a fresh complete set of status packets for each reading.

    Closing releases only our socket. Never take control, disable a motor,
    send a setpoint or issue a flash/zero command, including on exceptions.
    """

    backend = "status-only"

    def __init__(self, iface: str):
        if iface not in DEFAULT_IFACE.values():
            raise ValueError("Select the configured left or right bus.")
        if bus_is_owned():
            raise RuntimeError("The robot bring-up (ROS control) is still running, or this could not be checked. "
                               "Keep the arm supported, stop it with: zsh scripts/teardown.sh")
        self.iface = iface
        self._sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            self._sock.bind((iface,))
        except Exception:
            self.close()
            raise

    def read(self) -> list[float]:
        """Seven joint angles for joint_audit and other arm-only consumers."""
        return self.read_all()[:7]

    def read_all(self) -> list[float]:
        """Return J1–J7 and the raw J8 motor angle, all in radians."""
        if bus_is_owned():
            raise RuntimeError("Controller detected or status unknown. Stop the check.")
        # Packets already queued cannot count toward this observation.
        self._sock.setblocking(False)
        for _ in range(256):
            try:
                self._sock.recv(_FRAME.size)
            except BlockingIOError:
                break
        else:
            raise RuntimeError("Bus busy. Check for another controller.")
        self._sock.settimeout(0.004)
        table = dm_can.master_id_table()
        positions = {}
        start = time.monotonic()
        for _, tx, _ in dm_can.OPENARM_MOTORS:
            query = _FRAME.pack(0x7FF, 8, bytes([tx, 0, 0xCC, 0, 0, 0, 0, 0]))
            if self._sock.send(query) != len(query):
                raise RuntimeError("Incomplete status request.")
        while time.monotonic() - start < 0.035:
            try:
                can_id, dlc, raw = _FRAME.unpack(self._sock.recv(_FRAME.size))
            except socket.timeout:
                continue
            if can_id not in table:
                continue
            idx, motor_type = table[can_id]
            fb = dm_can.decode_feedback(can_id, raw, motor_type) if dlc == 8 else None
            if fb is None or fb.motor_id != dm_can.OPENARM_MOTORS[idx][1] or idx in positions:
                raise RuntimeError(f"Unexpected reply for motor {idx + 1}. Check wiring and bus use.")
            if fb.state != 0:
                hint = ("It was left switched on. With the arm hanging or held, turn the arm power off and on."
                        if fb.state == 1 else "Stop the check.")
                raise RuntimeError(f"Motor {idx + 1} reports {fb.state_name}. {hint}")
            positions[idx] = fb.position
            if len(positions) == len(table) and time.monotonic() - start < 0.035:
                return [positions[i] for i in range(len(table))]
        missing = [i + 1 for i in range(len(table)) if i not in positions]
        raise RuntimeError(f"{self.iface} status timed out. Missing motors {missing}. Check power and wiring.")

    def read_avg(self, seconds: float = 1.0, hz: float = 50.0) -> np.ndarray:
        rows = []
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            rows.append(self.read())
            time.sleep(1 / hz)
        return np.median(rows, axis=0)

    def close(self):
        self._sock.close()
