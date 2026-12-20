"""Feed the C++ monitor from a status capture or a recorded run."""
import argparse
import csv
import gzip
import subprocess
from pathlib import Path
from .inventory import BUSES, Sample, capture, inventory, load


def emit(stream, row):
    print(row.read_ns, BUSES.index(row.bus)*8 + row.motor-1, file=stream, flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("monitor", help="path to compiled monitor")
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replay")
    modes.add_argument("--capture-disabled")
    args = p.parse_args()
    if args.capture_disabled and Path(args.capture_disabled).exists():
        p.error("choose a new file")
    if args.replay:
        rows = load(args.replay)
        inventory(rows, 500)
    with subprocess.Popen([args.monitor], stdin=subprocess.PIPE, text=True) as monitor:
        with monitor.stdin as stream:
            if args.replay:
                for row in rows:
                    emit(stream, row)
            else:
                rows = capture(500, lambda r: emit(stream, r))
        status = monitor.wait()
    if args.capture_disabled:
        inventory(rows, 500)
        with gzip.open(args.capture_disabled, "xt") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(Sample._fields)
            writer.writerows(rows)
    return status


if __name__ == "__main__":
    raise SystemExit(run())
