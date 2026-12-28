"""OpenArm v1.0 motor ratings, separate from the feedback encoding ranges.

https://docs.openarm.dev/1.0/hardware/specifications/motor/
"""
from dataclasses import dataclass
import numpy as np

from pipeline.dm_can import LIMITS, OPENARM_MOTORS


@dataclass(frozen=True)
class Motor:
    name: str
    rated_nm: float
    peak_nm: float
    rated_a: float
    peak_a: float


MOTORS = ((Motor("DM-J8009P", 20, 40, 20, 50),) * 2 +
          (Motor("DM4340", 9, 27, 2.5, 8),) * 2 +
          (Motor("DM-J4310", 3, 7, 2.5, 7.5),) * 3)
RATED = np.array([m.rated_nm for m in MOTORS])
PEAK = np.array([m.peak_nm for m in MOTORS])
STEP = np.array([2 * LIMITS[m][2] / 4095 for m, _, _ in OPENARM_MOTORS[:7]])


def motor_rows(tau, required, temps):
    return [dict(joint=f"J{i+1}", model=m.name, torque_nm=float(tau[i]),
                 needed_nm=float(required[i]), rated=float(abs(tau[i]) / m.rated_nm),
                 peak=float(abs(tau[i]) / m.peak_nm),
                 calculated_a=float(abs(tau[i]) * m.rated_a / m.rated_nm),
                 temperature_c=None if temps is None else float(temps[i]))
            for i, m in enumerate(MOTORS)]
