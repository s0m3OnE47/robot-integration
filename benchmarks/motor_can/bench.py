"""OpenArm motor timing. The only transmitting mode requires isolated vcan."""
import argparse
import csv
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import select
import socket
import struct
import subprocess
import sys
from time import monotonic_ns as clock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.dm_can import decode_feedback, FAULT_STATES, OPENARM_MOTORS

IDS = range(1, 9)
VIRTUAL = "vcanbench"
FRAME = struct.Struct("=IB3x8s")
NS = 1_000_000_000
# Linux SO_RXQ_OVFL (asm-generic/socket.h), cumulative per receive socket.
OVERFLOW = getattr(socket, "SO_RXQ_OVFL", 40)


def quantiles(values):
    """Nearest-rank percentiles, nanoseconds in, microseconds out."""
    a = sorted(values)
    return {k: round(a[math.ceil(len(a)*p)-1]/1000, 3) if a else None
            for k, p in [('p50', .50), ('p95', .95), ('p99', .99), ('max', 1)]}


def feedback(cid, data):
    j = cid - 16
    if j not in IDS or len(data) != 8 or data[0] & 15 != j:
        return None
    return decode_feedback(cid, data, OPENARM_MOTORS[j-1][0])


class Watch:
    """Independent silence and device alarms. Times are actual check times."""
    def __init__(self, period, start=0):
        self.period = period
        self.last = dict.fromkeys(IDS, start)
        self.alarms = {}
        self.events = []

    def tick(self, t):
        for j in IDS:
            if t-self.last[j] >= 3*self.period:
                self.raise_alarm(t, j, 'silence')
                if (j, 'status') in self.alarms:
                    self.alarms[j, 'status'] = 0

    def raise_alarm(self, t, j, reason):
        if (j, reason) not in self.alarms:
            self.events.append((t, j, reason, 'alarm'))
        self.alarms[j, reason] = 0

    def update(self, t, j, state):
        self.last[j] = t
        if state in FAULT_STATES:
            self.raise_alarm(t, j, 'status')
        for reason in ('silence', 'status'):
            key = j, reason
            if key not in self.alarms:
                continue
            # Disabled, unknown and faulty states cannot confirm recovery.
            self.alarms[key] = self.alarms[key]+1 if state == 1 else 0
            if self.alarms[key] == 3:
                self.events.append((t, j, reason, 'clear'))
                del self.alarms[key]


def simulated_state(j, seq, hz):
    """Sequence numbers are zero-based. Only the simulator calls this."""
    if j == 2 and seq in (hz//2, hz+hz//2, 2*hz+hz//2, 3*hz+hz//2):
        return None
    if j == 4 and hz <= seq < hz+8:
        return None
    return 11 if j == 6 and 2*hz <= seq < 2*hz+5 else 1


def require_virtual():
    links = json.loads(subprocess.check_output(['ip', '-j', '-d', 'link', 'show']))
    other = [x for x in links if x['ifname'] != 'lo']
    if (len(other) != 1 or other[0]['ifname'] != VIRTUAL or
            other[0].get('linkinfo', {}).get('info_kind') != 'vcan'):
        raise RuntimeError('Run run.sh in its private network namespace')


def bus(name, ids):
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    s.setsockopt(socket.SOL_SOCKET, OVERFLOW, 1)
    filters = b''.join(struct.pack('=II', i, 0xc00007ff) for i in ids)
    s.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
    s.bind((name,))
    return s


def motor(hz, ready, stop, stats):
    require_virtual()
    seen = sent = 0
    with bus(VIRTUAL, IDS) as s:
        ready.set()
        while not stop.is_set():
            if not select.select([s], [], [], .05)[0]:
                continue
            j, size, data = FRAME.unpack(s.recv(16))
            if size != 8 or data[:4] != b'BEN1':
                continue
            seen += 1
            state = simulated_state(j, int.from_bytes(data[4:], 'big'), hz)
            if state is None:
                continue
            # Synthetic sequence tag replaces non-status fields on vcan only.
            payload = bytes([state*16+j, 128, 0, 128])+data[4:]
            s.send(FRAME.pack(j+16, 8, payload))
            sent += 1
    stats.put((seen, sent))


def capture(name, hz, seconds, virtual):
    period = round(NS/hz)
    if virtual:
        require_virtual()
        if name != VIRTUAL:
            raise ValueError("simulation requires vcanbench")
        ctx = mp.get_context('spawn')
        ready, stop, stats = ctx.Event(), ctx.Event(), ctx.Queue()
        proc = ctx.Process(target=motor, args=(hz, ready, stop, stats), daemon=True)
        proc.start()
    rows = []
    drops = seq = 0
    try:
        if virtual and not ready.wait(5):
            raise RuntimeError('simulator startup failed')
        with bus(name, range(17, 25) if virtual else [*IDS, *range(17, 25)]) as s:
            start = clock()
            watch = Watch(period)
            deadline = seconds*NS
            count = seconds*hz
            while True:
                now = clock()-start
                if virtual and seq < count and now >= seq*period:
                    for j in IDS:
                        data = b'BEN1'+seq.to_bytes(4, 'big')
                        packed = FRAME.pack(j, 8, data)
                        stamp = clock()-start
                        s.send(packed)
                        rows.append((stamp, j, data))
                    seq += 1
                now = clock()-start
                if now >= deadline:
                    if not virtual or seq >= count:
                        break
                    raise RuntimeError('scheduler overrun, trial invalid')
                wake = min(deadline, now+period, seq*period if virtual and seq<count else deadline)
                for j in IDS:
                    if (j, 'silence') not in watch.alarms:
                        wake = min(wake, watch.last[j]+3*period)
                if select.select([s], [], [], max(0, wake-now)/NS)[0]:
                    frame, anc, _, _ = s.recvmsg(16, socket.CMSG_SPACE(4))
                    t = clock()-start
                    cid, size, payload = FRAME.unpack(frame)
                    data = payload[:size]
                    for level, kind, val in anc:
                        if (level, kind) == (socket.SOL_SOCKET, OVERFLOW):
                            drops = struct.unpack('=I', val)[0]
                else:
                    t, cid, data = clock()-start, 0, b''
                rows.append((t, cid, data))
                before = len(watch.events)
                watch.tick(t)
                f = feedback(cid, data)
                if f:
                    watch.update(t, f.motor_id, f.state)
                if not virtual:
                    for ev in watch.events[before:]:
                        print(*ev, flush=True)
            end = clock()-start
            watch.tick(end)
            rows.append((end, 0, b''))
    finally:
        if virtual:
            stop.set()
            proc.join(3)
    meta = dict(mode='vcan' if virtual else 'passive', interface=name, hz=hz,
                period_ns=period, duration_ns=end, rx_queue_drops=drops,
                python=platform.python_version(), kernel=platform.release())
    if virtual:
        meta['requests_seen'], meta['replies_sent'] = stats.get(timeout=2)
    return meta, rows, watch.events


def save(path, meta, rows):
    with gzip.open(path, 'xt', newline='') as out:
        out.write(json.dumps(meta)+'\n')
        wr = csv.writer(out)
        wr.writerow(['ns', 'id', 'data_hex'])
        wr.writerows((t, cid, data.hex()) for t, cid, data in rows)


def load(path):
    with gzip.open(path, 'rt') as src:
        meta = json.loads(src.readline())
        rows = [(int(r['ns']), int(r['id']), bytes.fromhex(r['data_hex']))
                for r in csv.DictReader(src)]
    return meta, rows


def analyse(meta, rows):
    virtual = meta['mode'] == 'vcan'
    period = meta['period_ns']
    watch = Watch(period)
    tx, rx, pending = {}, {}, {}
    times = {j: [] for j in IDS}
    latency = {j: [] for j in IDS}
    invalid = overlap = orphan = duplicates = 0
    prev = 0
    for t, cid, data in rows:
        if t < prev:
            raise ValueError('trace timestamps out of order')
        prev = t
        if not virtual or cid not in IDS:
            watch.tick(t)
        if cid in IDS:
            if len(data) != 8:
                invalid += 1
                continue
            if virtual:
                key = cid, int.from_bytes(data[4:], 'big')
                if key in tx:
                    raise ValueError('duplicate request')
                tx[key] = t
                continue  # virtual send did not poll the watchdog
            overlap += int(cid in pending)
            pending[cid] = t
        if cid <= 8:
            continue
        f = feedback(cid, data)
        if not f:
            invalid += 1
            continue
        j = f.motor_id
        if virtual:
            key = j, int.from_bytes(data[4:], 'big')
            if key not in tx:
                orphan += 1
                continue
            if key in rx:
                duplicates += 1
                continue
            rx[key] = t
            latency[j].append(t-tx[key])
        elif j in pending:
            latency[j].append(t-pending.pop(j))
        else:
            orphan += 1
        times[j].append(t)
        watch.update(t, j, f.state)
    stats = {}
    for j in IDS:
        gaps = [b-a for a, b in zip(times[j], times[j][1:])]
        stats[j] = dict(frames=len(times[j]), pairs=len(latency[j]),
                        latency_us=quantiles(latency[j]), interval_us=quantiles(gaps),
                        abs_jitter_us=quantiles([abs(g-period) for g in gaps]),
                        gap_slots_est=sum(max(0, (g+period//2)//period-1) for g in gaps))
    out = dict(meta=meta, motors=stats, invalid=invalid, superseded=overlap,
               orphan=orphan, duplicates=duplicates, pending=len(pending),
               latency_us=quantiles(sum(latency.values(), [])),
               abs_jitter_us=quantiles([abs(b-a-period) for ts in times.values()
                                       for a,b in zip(ts, ts[1:])]),
               alarms=watch.events, missing=None)
    if virtual:
        hz = meta['hz']
        lost = set(tx)-set(rx)
        intended = {k for k in tx if simulated_state(*k, hz) is None}
        out.update(requests=len(tx), replies=len(rx), missing=len(lost),
                   missing_keys=sorted(lost), unexpected_missing=len(lost-intended),
                   unexpected_received=len(intended-lost))
        out['faults'] = {}
        for j, reason, first, length in [(4, 'silence', hz, 8), (6, 'status', 2*hz, 5)]:
            if (j, first+length) not in tx:
                continue
            onset, back = tx[j, first], tx[j, first+length]
            alarms = [(t, event) for t, motor_id, why, event in watch.events
                      if motor_id == j and why == reason and t >= onset]
            raise_at = next((t for t, e in alarms if e == 'alarm' and t < back), None)
            clear_at = next((t for t, e in alarms if e == 'clear' and t >= back), None)
            out['faults'][reason] = dict(
                detect_us=(raise_at-onset)/1000 if raise_at is not None else None,
                recover_us=(clear_at-back)/1000 if clear_at is not None and raise_at is not None else None)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('virtual', 'listen', 'replay'))
    p.add_argument('trace', type=Path)
    p.add_argument('--iface', choices=('can0','can1'))
    p.add_argument('--hz', type=int, choices=range(1, 1001), metavar='1..1000')
    p.add_argument('--seconds', type=int, default=4)
    args = p.parse_args()
    if args.mode == 'replay':
        result = analyse(*load(args.trace))
    else:
        sim = args.mode == 'virtual'
        if not args.hz or not 1 <= args.seconds <= 120 or sim == bool(args.iface):
            p.error('choose --hz, 1..120 seconds and --iface only for listen')
        if sim and (args.hz not in (100,250,500) or args.seconds != 4):
            p.error('virtual trials require 100, 250 or 500 Hz and four seconds')
        meta, rows, events = capture(VIRTUAL if sim else args.iface, args.hz, args.seconds, sim)
        save(args.trace, meta, rows)
        result = analyse(meta, rows)
        if events != result['alarms']:
            raise RuntimeError('online and replay alarms differ')
    if args.mode == "virtual" and (not result["replies"] or not result["meta"]["requests_seen"]):
        raise RuntimeError("vcan exchange failed")
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
