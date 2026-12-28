"""Cancel-only observer in its own systemd scope. Never trust a vanished owner to finish a Stop.

Protocol: JSON lines on stdin/stdout with Studio. Every request carries an ``id``; the
answer repeats it. Beats are sent every 0.3 s with the helper's health. A closed pipe,
a frozen Studio or a busy-looping Studio trips the helper and it keeps cancelling every
registered move, however late it is accepted, until standstill is proven.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.stop_proof import QUIET_S, Stopper

BEAT_S = .3
LOST_PARENT_S = 1.5


def packets():
    try:
        return [int(Path(f"/sys/class/net/can{i}/statistics/rx_packets").read_text()) for i in range(2)]
    except (OSError, ValueError):
        return [-1, -1]


class Watchdog:
    """Poll even when the web service freezes or its whole process group disappears."""

    def __init__(self, stopper, counters=packets):
        self.stopper, self.counters = stopper, counters
        self.armed = self.tripped = self.orphan = self.done = False
        self.last_parent = self.last_can = self.stopper.clock()
        self.previous = counters()
        self.good_since = self.next_beat = None
        self.trouble = ""
        self.proven = False

    def trip(self, why):
        if not self.tripped:
            self.trouble, self.tripped, self.proven = why, True, False
            self.stopper.stop(None)

    def lost(self):
        self.orphan = True
        if self.armed or self.tripped or self.stopper.evidence.open():
            self.trip("Studio disconnected")
        else:
            self.done = True

    def health(self):
        if self.good_since is None or self.stopper.clock() - self.good_since < QUIET_S:
            return "No continuous traffic from both motor buses"
        return self.stopper.healthy()

    def receive(self, request):
        op, now = request["op"], self.stopper.clock()
        if op == "beat":
            self.last_parent = now
            return None
        if op == "stop":
            for move in request.get("goals", []):
                self.stopper.watch(move)
            self.tripped, self.proven = True, False
            if not self.trouble:
                self.trouble = "Stop requested"
            self.stopper.stop(request["id"])
            return None
        if op == "quit":
            if not self.armed or self.proven:
                self.done = True
            else:
                self.lost()
            return None
        if self.tripped:
            if op == "rest":
                return dict(answer=request["id"], kind="rest", confirmed=False,
                            why="Stop requested", at=now)
            return dict(answer=request["id"], kind=op, ok=False, why=self.trouble or "Stop requested", at=now)
        if op == "rest":
            if why := self.health():
                return dict(answer=request["id"], kind="rest", confirmed=False, why=why, at=now)
            self.stopper.look(request["id"])
            return None
        if op in ("arm", "watch"):
            if why := self.health():
                return dict(answer=request["id"], kind=op, ok=False, why=why, at=now)
            self.armed, self.proven = True, False
            if op == "watch":
                try:
                    self.stopper.watch(request["move"])
                except ValueError as exc:
                    return dict(answer=request["id"], kind=op, ok=False, why=str(exc), at=now)
            return dict(answer=request["id"], kind=op, ok=True, why="", at=now)
        raise ValueError("unknown request")

    def tick(self):
        now = self.stopper.clock()
        if now - self.last_can >= .1:
            counts = self.counters()
            if now - self.last_can > .35 or not all(y > x >= 0 for x, y in zip(self.previous, counts)):
                self.good_since = None
            elif self.good_since is None:
                self.good_since = now
            self.previous, self.last_can = counts, now
        if now - self.last_parent > LOST_PARENT_S:
            self.lost()
        if self.armed and not self.tripped and (why := self.health()):
            self.trip(why)
        messages = []
        for reply in self.stopper.poll():
            if (self.health() or (self.tripped and reply["kind"] != "stop")):
                reply.update(confirmed=False, why=self.health() or self.trouble or "Stop requested")
            if reply["confirmed"] and reply["kind"] == "stop":
                self.proven = True
            if reply["answer"] is not None:
                messages.append(reply)
        if self.tripped and not self.stopper.asks and not self.proven:
            # No age limit on a lost acceptance. Keep looking and cancelling.
            self.stopper.stop(None)
        elif self.tripped and self.proven and self.orphan:
            self.done = True
        if self.next_beat is None or now >= self.next_beat:
            messages.append(dict(beat=now, health=self.health(), tripped=self.tripped,
                                 armed=self.armed, proven=self.proven, reason=self.trouble))
            self.next_beat = now + BEAT_S
        return messages


def serve(watch, spin, read, write):
    buf = b""
    while not watch.done:
        spin()
        out = []
        if not watch.orphan:
            try:
                data = read()
                if not data:
                    watch.lost()
                else:
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        reply = watch.receive(json.loads(line))
                        if reply:
                            out.append(reply)
                    if len(buf) > 4096:
                        watch.lost()
            except BlockingIOError:
                pass
            except (OSError, ValueError, KeyError, TypeError):
                watch.lost()
        out.extend(watch.tick())
        if not watch.orphan:
            for msg in out:
                try:
                    data = (json.dumps(msg, allow_nan=False) + "\n").encode()
                    if write(data) != len(data):
                        watch.lost()
                        break
                except OSError:
                    watch.lost()
                    break


def scope_error(parent: int) -> str:
    try:
        group = Path("/proc/self/cgroup").read_text()
        parent_group = Path(f"/proc/{parent}/cgroup").read_text()
    except OSError:
        return "Cannot check the Stop helper's service scope"
    if ".scope" not in group or group == parent_group:
        return "Independent Stop scope required"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--studio-pid", type=int, default=None)
    args = ap.parse_args()
    if args.studio_pid is not None:
        # start_new_session alone still belongs to Studio's KillMode=mixed cgroup.
        if why := scope_error(args.studio_pid):
            raise SystemExit(why)
    import rclpy

    rclpy.init()
    node = rclpy.create_node("studio_stop")
    try:
        os.set_blocking(0, False)
        os.set_blocking(1, False)
        watch = Watchdog(Stopper(node))
        serve(watch, lambda: rclpy.spin_once(node, timeout_sec=.02),
              lambda: os.read(0, 4096), lambda b: os.write(1, b))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
