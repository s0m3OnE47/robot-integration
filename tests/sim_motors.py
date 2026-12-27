"""A simulated arm on a CAN bus: friction, gravity and the Damiao control law. No hardware."""
import time

import numpy as np

from pipeline import dm_can, motor_move as mm

INERTIA = np.array([.35, .35, .02, .08, .01, .01, .01, .005])
FRICTION = np.array([1., 1., .6, .6, .25, .25, .25, .4])     # Nm. J1, J2 as seen on the real arm
GRAVITY = np.array([11.5, 11.5, 0, 3., 0, 1., 1., 0])        # Nm per rad from hanging


class SimBus:
    def __init__(self, model, start=None, *, real_time=False, **faults):
        self.t, self.real_time, self.faults = 0., real_time, faults
        self.zero = np.r_[model.guide_rest, 0.]
        self.q = np.array(self.zero if start is None else start, float)
        self.v, self.on, self.cmd = np.zeros(8), np.zeros(8, bool), [None]*8
        self.queue, self.sent, self.log = [], [], []
        self.wall = time.monotonic()

    def now(self):
        return self.t

    def send(self, can_id, data):
        self.sent.append((self.t, can_id, bytes(data)))
        if self.faults.get("send_fails", 1e9) < self.t:
            raise OSError("No buffer space available")
        if can_id == 0x7FF:
            i = data[0]-1
        else:
            i = can_id-1
            if data == mm.ENABLE:
                self.on[i] = True
            elif data == mm.DISABLE:
                self.on[i] = self.faults.get("stuck_on", False)
            else:
                self.cmd[i] = self.unpack(i, data)
        if self.faults.get("mute") == (i+1) and self.t > 2:
            return
        state = self.faults.get("fault") if self.faults.get("fault") and self.on[i] and self.t > 2 else int(self.on[i])
        kind, tx, rx = dm_can.OPENARM_MOTORS[i]
        self.queue.append((rx, dm_can.encode_feedback(tx, state, self.q[i], self.v[i], self.torque(i),
                                                      self.faults.get("heat", 30), motor_type=kind)))

    @staticmethod
    def unpack(i, d):
        pmax, vmax, tmax = dm_can.LIMITS[dm_can.OPENARM_MOTORS[i][0]]
        def f(x, lo, hi, bits): return lo + x*(hi-lo)/((1 << bits)-1)
        return (f((d[3] & 15) << 8 | d[4], 0, 500, 12), f(d[5] << 4 | d[6] >> 4, 0, 5, 12),
                f(d[0] << 8 | d[1], -pmax, pmax, 16), f(d[2] << 4 | d[3] >> 4, -vmax, vmax, 12),
                f((d[6] & 15) << 8 | d[7], -tmax, tmax, 12))

    def torque(self, i):
        if not self.on[i] or self.cmd[i] is None:
            return 0.
        kp, kd, q, v, tau = self.cmd[i]
        return kp*(q-self.q[i]) + kd*(v-self.v[i]) + tau

    def step(self, dt=.0005):
        self.t += dt
        for i in range(8):
            force = self.torque(i) - GRAVITY[i]*(self.q[i]-self.zero[i])
            wall = self.faults.get("wall")       # something in the way
            if wall and wall[0] == i+1 and (self.q[i]-self.zero[i])*np.sign(wall[1]) > abs(wall[1]):
                force -= 3000*(self.q[i]-self.zero[i]-wall[1])
            friction = FRICTION[i]*self.faults.get("friction", 1)
            if abs(self.v[i]) < 1e-3 and abs(force) < friction:
                self.v[i] = 0
                continue
            self.v[i] += (force - friction*np.sign(self.v[i] or force))*dt/INERTIA[i]
            self.q[i] += self.v[i]*dt
        if self.faults.get("drag") and self.t > 2:
            self.q[self.faults["drag"]-1] += .1*dt
        if self.t > 2 and self.faults.pop("foreign", None):
            self.queue.append((1, mm.ENABLE))
        self.log.append((self.t, *self.q, *map(self.torque, range(8))))

    def recv(self, timeout):
        if self.queue:
            return self.queue.pop(0)
        for _ in range(max(1, int(round(timeout/.0005)))):
            self.step()
        if self.real_time:
            time.sleep(max(0, self.t - (time.monotonic()-self.wall)))
        return None
