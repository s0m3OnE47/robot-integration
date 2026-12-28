"""Listen only. Never poll the motors or request a register. Require fresh frames."""
from __future__ import annotations

import time
import numpy as np

from . import dm_can
from .gripper_check import MOTOR_RAD_PER_M
from .held_weight import Sample


def window(frames, command=None, *, now=None, initial_finger=None):
    """Reject partial, frozen and delayed data, including a fresh stamp on stale values."""
    now = time.monotonic() if now is None else now
    if not frames or not any(f.frames for f in frames):
        return None
    if len(frames) < 4 or any(f.error or set(f.latest) != set(range(8)) for f in frames):
        raise ValueError("Missing joint feedback")
    obs = [[f.latest[j] for j in range(8)] for f in frames]
    stamps = np.array([[x.stamp for x in row] for row in obs])
    pos = np.array([[x.position for x in row] for row in obs])
    tau = np.array([[x.torque for x in row] for row in obs])
    finger = -pos[:, 7] / MOTOR_RAD_PER_M
    if (not np.isfinite([pos, tau, stamps]).all() or now - stamps[-1].min() > .25
            or stamps[-1].max() > now or np.any(np.diff(stamps, axis=0) <= 0)):
        raise ValueError("Old or out-of-order feedback")
    return Sample(q=np.median(pos[:, :7], axis=0), tau=np.median(tau[:, :7], axis=0),
                  stamp=float(stamps[-1].min()), command=command,
                  temperature=np.array([max(x.t_rotor, x.t_mos) for x in obs[-1][:7]]),
                  finger=float(np.median(finger)),
                  moving=bool(np.ptp(pos[:, :7], axis=0).max() > .004 or
                              max(abs(x.velocity) for row in obs for x in row[:7]) > .06),
                  frozen=bool(not np.ptp(pos[:, :7], axis=0).any() and not np.ptp(tau[:, :7], axis=0).any()),
                  slipping=bool(np.ptp(finger) > .001 or (initial_finger is not None and
                                np.max(abs(finger - initial_finger)) > .001)),
                  fault=any(x.state != 1 for row in obs for x in row))


def passive(arm, command=None, initial_finger=None):
    iface = {"left": "can0", "right": "can1"}[arm]
    frames = [dm_can.sniff(iface, .06) for _ in range(6)]
    return window(frames, command, initial_finger=initial_finger)
