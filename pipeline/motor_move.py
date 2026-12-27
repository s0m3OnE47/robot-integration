"""Drive ONE motor a few degrees out and back, for the zero guide's movement test.

The only part of the guide that switches a motor on. The window starts it as a separate program
after the user presses the button, so a busy or crashed window cannot keep a motor running:

    window  --"k" at least once a second, "s" to stop-->  this program  --JSON lines-->  window

The arm hangs, one motor is on and the other seven stay off. Every exit switches the motor off
and checks that it reports "disabled". The gains are the robot driver's own
(openarm_hardware/v10_simple_hardware.hpp), with a low limit on the torque.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import dm_can, zero_guide as guide  # noqa: E402
from pipeline.zero_reader import DEFAULT_IFACE, bus_is_owned  # noqa: E402

D = guide.D
KP = (70., 70., 70., 60., 10., 10., 10., 40.)
KD = (2.75, 2.5, 2., 2., .7, .6, .5, .3)
TORQUE_NM = (6., 6., 4., 4., 1.5, 1.5, 1.5, 1.5)  # Most the position control may ask for
CYCLE = .01
SPEED = 2.*D                 # rad/s on average, about twice that at the fastest point
SOFT_START, SOFT_END = .5, .4
SETTLE, CLOSE = 3., .3*D     # Wait this long for the motor to come this close to its target
GOOD_DEG = 1.                # A way counts when the motor got within this of 5°
FAST = 20*D                  # rad/s
OTHERS = 6*D                 # Another joint moved this much: the arm touches something
SILENT = .06                 # s without an answer from the driven motor
HEARTBEAT = 1.               # s without a sign of life from the window
TOO_HOT = 65                 # °C
ENABLE, DISABLE = b"\xff"*7 + b"\xfc", b"\xff"*7 + b"\xfd"
_FRAME = struct.Struct("=IB3x8s")


class Stop(Exception):
    """End the movement now. The text says why, in plain words."""


def mit(motor_type, kp, kd, q, dq, tau):
    """A Damiao MIT command, packed as openarm_can does."""
    pmax, vmax, tmax = dm_can.LIMITS[motor_type]

    def pack(x, lo, hi, bits):
        return int((min(max(x, lo), hi)-lo)/(hi-lo)*((1 << bits)-1))
    p, v, t = pack(q, -pmax, pmax, 16), pack(dq, -vmax, vmax, 12), pack(tau, -tmax, tmax, 12)
    a, b = pack(kp, 0, 500, 12), pack(kd, 0, 5, 12)
    return bytes([p >> 8, p & 255, v >> 4, (v & 15) << 4 | a >> 8, a & 255, b >> 4, (b & 15) << 4 | t >> 8, t & 255])


class Bus:
    """One arm's CAN bus."""

    def __init__(self, iface):
        if os.environ.get("OPENARM_NO_MOTION"):
            raise Stop("Motor movement is blocked here (OPENARM_NO_MOTION).")
        if iface not in DEFAULT_IFACE.values():
            raise Stop("Unknown arm connection.")
        if bus_is_owned():
            raise Stop("The robot software is running, or this could not be checked.")
        self.sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind((iface,))

    now = staticmethod(time.monotonic)

    def send(self, can_id, data):
        self.sock.send(_FRAME.pack(can_id, 8, data))

    def recv(self, timeout):
        """(CAN id, data), or None after the timeout."""
        self.sock.settimeout(max(timeout, 1e-4))
        try:
            can_id, dlc, data = _FRAME.unpack(self.sock.recv(_FRAME.size))
        except (socket.timeout, BlockingIOError):
            return None
        return can_id, data[:dlc]


class Motors:
    """The latest status of all eight motors. Another sender on the bus ends the movement."""

    def __init__(self, bus):
        self.bus, self.table, self.latest = bus, dm_can.master_id_table(), {}

    def ask(self, i):
        self.bus.send(0x7FF, bytes([dm_can.OPENARM_MOTORS[i][1], 0, 0xCC, 0, 0, 0, 0, 0]))

    def listen(self, until):
        while (left := until - self.bus.now()) > 0:
            frame = self.bus.recv(left)
            if frame is None:
                continue
            can_id, data = frame
            if can_id not in self.table:
                raise Stop("Another program is using the arm connection. Close it first.")
            i, motor_type = self.table[can_id]
            fb = dm_can.decode_feedback(can_id, data, motor_type, self.bus.now())
            if fb is not None and fb.motor_id == dm_can.OPENARM_MOTORS[i][1]:
                self.latest[i] = fb

    def angles(self):
        return np.array([self.latest[i].position for i in range(8)])


def switch_off(motors, i):
    """True once the motor itself says it is off."""
    for _ in range(40):
        try:
            motors.latest.pop(i, None)
            motors.bus.send(dm_can.OPENARM_MOTORS[i][1], DISABLE)
            motors.listen(motors.bus.now()+.012)
        except Stop:
            pass                                 # another sender does not matter now
        except OSError:
            time.sleep(.01)
        if i in motors.latest and motors.latest[i].state != 1:
            return True
    return False


def ready(motors, model):
    """All motors off, cool, still and hanging. Returns the eight start angles."""
    seen = []
    for _ in range(12):
        motors.latest.clear()
        for i in range(8):
            motors.ask(i)
        motors.listen(motors.bus.now()+.04)
        missing = [f"J{i+1}" for i in range(8) if i not in motors.latest]
        if missing:
            raise Stop(f"No answer from {', '.join(missing)}. Check the arm power and the cable.")
        for i, fb in motors.latest.items():
            if fb.state != 0:
                raise Stop(f"J{i+1} reports {fb.state_name}. Nothing was switched on.")
            if max(fb.t_mos, fb.t_rotor) > TOO_HOT:
                raise Stop(f"J{i+1} is too hot. Let it cool down.")
        seen.append(motors.angles())
    if np.ptp(seen, axis=0).max() > .5*D:
        raise Stop("The arm is still moving. Let it hang still first.")
    start = np.median(seen, axis=0)
    problem = guide.power_problem(model, start)
    if problem:
        raise Stop(problem)
    return start


def drive(bus, model, joint, tell=lambda **kw: None, alive=lambda: ""):
    """Move one joint through its movement test. ``alive`` returns a reason to stop, or nothing."""
    i = joint-1
    move = guide.movements(model)[i]
    kind, tx, _ = dm_can.OPENARM_MOTORS[i]
    kp, kd, cap = KP[i], KD[i], TORQUE_NM[i]
    motors, reached, peak = Motors(bus), [], 0.
    problem, off, tried = "", True, False
    try:
        start = ready(motors, model)
        if alive():
            raise Stop(alive())
        tried, off = True, False
        bus.send(tx, mit(kind, 0, 0, 0, 0, 0))   # no force from an old command when it switches on
        motors.listen(bus.now()+CYCLE)
        bus.send(tx, ENABLE)
        motors.listen(bus.now()+.05)
        low = min(0., *move.legs) - guide.OVERRUN_DEG*D
        high = max(0., *move.legs) + guide.OVERRUN_DEG*D
        integral, fast, near, other, told = 0., 0, 0, 0, 0.
        leg, a, b, begin = -1, 0., 0., bus.now()  # leg -1: the motor takes hold where it is
        motors.latest[i] = dm_can.Feedback(0, tx, 1, start[i], 0, 0, 0, 0, bus.now())
        end = None
        while True:
            now = bus.now()
            fb = motors.latest[i]
            at = fb.position - start[i]
            reason = alive()
            if reason:
                raise Stop(reason)
            if now - fb.stamp > SILENT:
                raise Stop(f"J{joint} stopped answering.")
            if fb.state != 1:
                raise Stop(f"J{joint} switched itself off: {fb.state_name}.")
            if max(fb.t_mos, fb.t_rotor) > TOO_HOT:
                raise Stop(f"J{joint} is too hot.")
            if not low <= at <= high:
                raise Stop(f"J{joint} went further than asked.")
            fast = fast+1 if abs(fb.velocity) > FAST else 0
            if fast >= 3:
                raise Stop(f"J{joint} moved too fast.")
            for k in range(8):
                if k == i:
                    continue
                if now - motors.latest[k].stamp > .5:
                    raise Stop(f"J{k+1} stopped answering.")
                if motors.latest[k].state != 0:
                    raise Stop(f"J{k+1} reports {motors.latest[k].state_name}.")
                if abs(motors.latest[k].position - start[k]) > OTHERS:
                    raise Stop(f"J{k+1} moved too. The arm may touch something.")
            peak = max(peak, abs(fb.torque))

            length = abs(b-a)/SPEED if leg >= 0 else SOFT_START
            u = min(1., (now-begin)/length)
            want = a + (b-a)*(3*u*u-2*u**3)
            speed = (b-a)*6*u*(1-u)/length
            hold = min(1., (now-begin)/SOFT_START) if leg < 0 else 1.
            if end is not None:
                hold = max(0., 1 - (now-end)/SOFT_END)
                if hold == 0:
                    break
            error = want - at
            if leg >= 0 and end is None and abs(error) > CLOSE/2:
                integral = float(np.clip(integral + 2*kp*error*CYCLE, -cap, cap))
            extra = integral*hold
            spring = float(np.clip(kp*hold*error, -cap-extra, cap-extra))
            stiff = kp*hold
            target = fb.position + (spring/stiff if stiff > 1e-3 else 0.)
            bus.send(tx, mit(kind, stiff, kd, target, speed, extra))
            other = (other+1) % 8
            if other != i:
                motors.ask(other)                # the others stay off, but are watched
            motors.listen(now+CYCLE)

            if u >= 1 and end is None:
                near = near+1 if abs(b-at) < CLOSE else 0
                if leg < 0 or near >= 20 or now-begin > length+SETTLE:
                    if leg >= 0:
                        reached.append(at/D)
                    leg, near = leg+1, 0
                    if leg == len(move.legs):
                        end = bus.now()
                    else:
                        a, b, begin = b, move.legs[leg], bus.now()
            if now-told >= .1:
                told = now
                tell(q=motors.angles().tolist(), leg=max(0, min(leg, len(move.legs)-1)))
    except Stop as stop:
        problem = str(stop)
    except Exception as error:                   # a lost adapter, for example
        problem = f"The arm connection failed. {error}"
    finally:
        if tried:
            off = switch_off(motors, i)
    asked = [v/D for v in move.legs]
    ok = not problem and len(reached) == len(asked) and all(
        abs(got-want) <= GOOD_DEG for got, want in zip(reached, asked))
    if not problem and not ok:
        problem = f"J{joint} did not reach 5° with the small force allowed."
    return dict(done=True, ok=ok, off=off, switched_on=tried, asked_deg=asked,
                reached_deg=[round(v, 2) for v in reached], peak_torque_nm=round(peak, 2), problem=problem)


class Window:
    """This program's side of the pipe to the window."""

    def __init__(self, stdin=0, stdout=1):
        self.stdin, self.stdout, self.last, self.reason = stdin, stdout, time.monotonic(), ""
        os.set_blocking(stdin, False)
        os.set_blocking(stdout, False)           # a stuck window must never hold up the motor
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *a: setattr(self, "reason", self.reason or "Stopped."))

    def alive(self):
        try:
            data = os.read(self.stdin, 4096)
            if not data:
                self.reason = self.reason or "The calibration window closed."
            elif b"s" in data:
                self.reason = self.reason or "You pressed Stop."
            else:
                self.last = time.monotonic()
        except BlockingIOError:
            pass
        if time.monotonic()-self.last > HEARTBEAT:
            self.reason = self.reason or "The calibration window stopped responding."
        return self.reason

    def tell(self, **message):
        try:
            os.write(self.stdout, (json.dumps(message)+"\n").encode())
        except (BlockingIOError, BrokenPipeError):
            pass


def main(argv=None, bus=Bus):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=list(DEFAULT_IFACE), required=True)
    parser.add_argument("--joint", type=int, choices=range(1, 9), required=True)
    args = parser.parse_args(argv)
    model = guide.load_model(args.arm)
    window = Window()
    try:
        result = drive(bus(DEFAULT_IFACE[args.arm]), model, args.joint, window.tell, window.alive)
    except (Stop, OSError) as error:
        result = dict(done=True, ok=False, off=True, switched_on=False, asked_deg=[], reached_deg=[],
                      peak_torque_nm=0., problem=str(error))
    window.tell(**result)
    return 0 if result["ok"] else 1


class Mover:
    """The window's side: start one movement, keep it alive, stop it."""

    command = [sys.executable, str(Path(__file__).resolve())]

    def __init__(self, arm, joint):
        self.program = subprocess.Popen([*self.command, "--arm", arm, "--joint", str(joint)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        bufsize=0, start_new_session=True)  # Ctrl-C reaches it as a closed pipe
        os.set_blocking(self.program.stdout.fileno(), False)
        self.text = b""

    def _write(self, data):
        try:
            self.program.stdin.write(data)
        except (OSError, ValueError):
            pass

    def poll(self):
        """Say that the window is alive. Return new messages; the last one has ``done``."""
        self._write(b"k")
        ended = self.program.poll() is not None
        self.text += self.program.stdout.read() or b""
        *lines, self.text = self.text.split(b"\n")
        messages = [json.loads(line) for line in lines]
        if ended and not any(m.get("done") for m in messages):
            messages.append(dict(done=True, ok=False, off=False, switched_on=True, asked_deg=[], reached_deg=[],
                                 peak_torque_nm=0., problem="The movement program ended unexpectedly."))
        return messages

    def stop(self):
        self._write(b"s")


if __name__ == "__main__":
    raise SystemExit(main())
