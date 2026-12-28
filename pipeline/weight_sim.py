"""Offline test instrument. No ROS, CAN, clocks tied to hardware or motion requests."""
from __future__ import annotations

from dataclasses import replace
import time

import numpy as np

from .droop import BIMANUAL_URDF, ChainModel, G, NOMINAL_KP
from .held_weight import Sample, held_weight
from .motor_specs import STEP
from .weighing import weigh_pose


class Arm:
    def __init__(self, arm="left", seed=7):
        self.model = ChainModel(BIMANUAL_URDF, arm=arm)
        self.rng = np.random.default_rng(seed)
        self.scale = self.rng.uniform(.90, 1.10, 7)
        self.bias = self.rng.uniform(-.05, .05, 7)
        self.empty = {pose: self.pair(pose, 0) for pose in ("level", "down")}

    def pair(self, pose, grams, *, command=None, centre=None, temperature=32):
        """Drive torque includes signed friction with independent hysteresis on each pass."""
        rng = self.rng
        cmd = weigh_pose(self.model, pose) if command is None else command
        if centre is None:
            axis = rng.normal(size=3)
            centre = axis / np.linalg.norm(axis) * rng.uniform(0, .030)
        # Independently compute each joint's gravity moment about its world axis.
        friction = np.r_[rng.uniform(.3, 1.3, 4), [.1]*3] * rng.choice([-1, 1], 7)
        stamp = time.monotonic()
        def read(direction):
            drag = friction * direction * (1 + rng.normal(0, .12, 7))
            q = cmd.copy()
            for _ in range(96):
                f = self.model.fk(q)
                axes, origins = self.model.joint_axes_world(q, f)
                T = f[self.model.tcp_link]
                point = T[:3, 3] + T[:3, :3] @ centre
                moments = np.cross(point - origins, [0, 0, G * grams / 1000])
                tau = self.model.gravity_torques(q) + (axes * moments).sum(axis=1) + drag
                new = cmd - tau / NOMINAL_KP
                if np.max(abs(new-q)) < 1e-7:
                    break
                q = .8 * new + .2 * q
            else:
                raise ValueError("Simulated arm did not settle")
            torque = tau * self.scale + self.bias
            measured = np.round(torque / STEP - .5) * STEP + .5 * STEP
            return Sample(q.copy(), measured, stamp + min(direction, 0), cmd.copy(),
                          np.full(7, temperature), .016 if grams else .044)
        return read(-1), read(1)

    def weigh(self, pose, grams, *, precise=True, fit=None, fault=None):
        pair = self.pair(pose, grams, temperature=44 if fault == "warm" else 34)
        if fault in ("moving", "slipping", "frozen"):
            pair = pair[0], replace(pair[1], **{fault: True})
        elif fault == "old":
            pair = tuple(replace(r, stamp=r.stamp-10) for r in pair)
        elif fault == "disagree":
            pair[1].tau[2] += 5
        empty = self.empty[pose]
        return held_weight(self.model, pair if precise else pair[-1], empty if precise else empty[-1],
                           pose=pose, fit=fit, holding=grams > 0)
