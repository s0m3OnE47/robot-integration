"""Status-only V1 inventory. Run with python -m benchmarks.arm_health.inventory."""
import argparse
import csv
import gzip
import json
import select
import socket
import struct
import subprocess
import time
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from pipeline.dm_can import OPENARM_MOTORS, decode_feedback
from pipeline.zero_reader import bus_is_owned

FRAME = struct.Struct("=IB3x8s")
BUSES = ("can0", "can1")
KEYS = tuple((bus, motor) for motor in range(1, 9) for bus in BUSES)
PERIOD = 20_000_000
TIMEOUT = 15_000_000


class Sample(NamedTuple):
    cycle: int
    bus: str
    motor: int
    send_ns: int
    read_ns: int
    address: int
    data: str


def request(j):
    if j not in range(1, 9):
        raise ValueError("unknown ID")
    return FRAME.pack(0x7FF, 8, bytes([j, 0, 0xCC, 0, 0, 0, 0, 0]))


def feedback(row):
    key = row.bus, row.motor
    data = bytes.fromhex(row.data)
    if key not in KEYS or len(data) != 8 or row.address != 16 + row.motor:
        raise ValueError(f"{key} unexpected frame")
    fb = decode_feedback(row.address, data, OPENARM_MOTORS[row.motor-1][0])
    if fb.motor_id != row.motor or fb.state != 0:
        raise ValueError(f"{key} got motor {fb.motor_id} in state {fb.state_name}")
    if not 0 <= row.send_ns < row.read_ns <= row.send_ns + TIMEOUT:
        raise ValueError(f"{key} timestamp or timeout")
    return fb


def inventory(rows, cycles):
    if cycles < 1 or len(rows) != cycles * len(KEYS):
        raise ValueError("incomplete run")
    if any(a.read_ns > b.read_ns for a,b in zip(rows, rows[1:])):
        raise ValueError("out-of-order receive times")
    result = {}
    previous = -1
    for i in range(cycles):
        frame = rows[i*16:(i+1)*16]
        if {(r.bus, r.motor) for r in frame} != set(KEYS):
            raise ValueError("missing or duplicate motor")
        if min(r.send_ns for r in frame) <= previous or any(r.cycle != i for r in frame):
            raise ValueError("overlap or wrong cycle")
        previous = max(r.read_ns for r in frame)
        for row in frame:
            f = feedback(row)
            group = result.setdefault(f"{row.bus}/J{row.motor}", [])
            group.append(f)
    return {key: {"disabled": len(group),
                  "mos_C": [min(f.t_mos for f in group), max(f.t_mos for f in group)],
                  "rotor_C": [min(f.t_rotor for f in group), max(f.t_rotor for f in group)]}
            for key, group in sorted(result.items())}


def counters(bus):
    link = json.loads(subprocess.check_output(
        ["ip", "-j", "-s", "-d", "link", "show", bus], timeout=2))[0]
    can = link["linkinfo"]["info_data"]
    if ("UP" not in link["flags"] or link["mtu"] != 16 or
            can["state"] != "ERROR-ACTIVE" or can["bittiming"]["bitrate"] != 1000000
            or can["bittiming_const"]["name"] != "gs_usb"):
        raise RuntimeError(f"unexpected {bus} configuration or error state")
    counts = dict(link["linkinfo"]["info_xstats"])
    for direction in ("rx", "tx"):
        for field in ("errors", "dropped"):
            counts[direction + "_" + field] = link["stats64"][direction][field]
    return counts


def check_owner(pending):
    if not pending.done() or pending.result():
        raise RuntimeError("controller check late or controller present")


def capture(cycles, observer=None):
    if bus_is_owned():
        raise RuntimeError("controller present or process check unavailable")
    with ExitStack() as stack:
        sockets = {}
        for bus in BUSES:
            s = stack.enter_context(socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
            s.setsockopt(socket.SOL_SOCKET, 40, 1)  # Linux SO_RXQ_OVFL
            s.bind((bus,))
            s.setblocking(False)
            sockets[s] = bus
        before = {bus: counters(bus) for bus in BUSES}
        rows = []
        if select.select(sockets, [], [], .6)[0]:
            raise RuntimeError("existing traffic")
        worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        owner = None
        if bus_is_owned():
            raise RuntimeError("controller detected before capture")
        epoch = time.monotonic_ns()
        due = epoch
        for i in range(cycles):
            if owner is not None and (owner.done() or i % 50 == 0):
                check_owner(owner)
                owner = None
            if i % 50 == 0 and cycles > 1:
                owner = worker.submit(bus_is_owned)
            time.sleep(max(0, due-time.monotonic_ns()) / 1e9)
            if owner is not None and owner.done():
                check_owner(owner)
                owner = None
            if select.select(sockets, [], [], 0)[0]:
                raise RuntimeError("unexpected traffic")
            start = time.monotonic_ns()
            due = start + PERIOD
            pending = {}
            for j in range(1, 9):
                for s in sockets:
                    pending[s, j] = time.monotonic_ns() - epoch
                    if s.send(request(j)) != FRAME.size:
                        raise RuntimeError("short send")
            while pending:
                remaining = start + TIMEOUT - time.monotonic_ns()
                if remaining <= 0:
                    raise TimeoutError([(sockets[s], j) for s, j in pending])
                for s in select.select(sockets, [], [], remaining/1e9)[0]:
                    raw, ancillary, flags, _ = s.recvmsg(FRAME.size, 64)
                    now = time.monotonic_ns() - epoch
                    addr, size, data = FRAME.unpack(raw)
                    j = addr - 16
                    if ancillary or flags or size != 8 or (s, j) not in pending:
                        raise RuntimeError(f"{sockets[s]} unexpected frame or socket loss")
                    row = Sample(i, sockets[s], j, pending.pop((s, j)), now, addr, data.hex())
                    feedback(row)
                    rows.append(row)
                    if observer is not None:
                        observer(row)
        if owner is not None:
            check_owner(owner)
        if select.select(sockets, [], [], .04)[0] or bus_is_owned():
            raise RuntimeError("traffic after final round or controller present")
        if before != {bus: counters(bus) for bus in BUSES}:
            raise RuntimeError("interface counters changed")
    return rows


def load(path):
    with gzip.open(path, "rt") as f:
        source = csv.reader(f)
        if tuple(next(source)) != Sample._fields:
            raise ValueError("unexpected schema")
        return [Sample(int(i), b, int(j), int(t), int(u), int(a), d)
                for i, b, j, t, u, a, d in source]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture-disabled", type=Path, help="new .csv.gz, exclusive quiet rig only")
    group.add_argument("--replay", type=Path)
    p.add_argument("--cycles", type=int, choices=(1, 50, 500), default=500)
    args = p.parse_args()
    if args.capture_disabled and args.capture_disabled.exists():
        p.error("choose a new file")
    data = capture(args.cycles) if args.capture_disabled else load(args.replay)
    summary = inventory(data, args.cycles)
    if args.capture_disabled:
        with gzip.open(args.capture_disabled, "xt") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(Sample._fields)
            writer.writerows(data)
    print(json.dumps(summary, indent=2))
