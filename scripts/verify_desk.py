"""Offline replay by default. Explicit --live reads Studio files and Jetson controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.desk_verification import Session, measure, summarize
from pipeline.hand_eye import load_hand_eye


def controls():
    text = subprocess.check_output([
        'ssh', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes', 'jetson',
        'v4l2-ctl -d /dev/video0 --get-ctrl=exposure,brightness,gain,contrast'
    ], text=True, timeout=6)
    data = {k.strip(): int(v) for k, v in (row.split(':') for row in text.splitlines())}
    if set(data) != {'exposure', 'brightness', 'gain', 'contrast'} or data['exposure'] != 0:
        raise ValueError('fixed exposure and known controls required')
    return data


def capture(session, transforms, xy):
    scene = Path(os.environ.get('OPENARM_STUDIO_LIVE', '/dev/shm/openarm_studio')) / 'scene.npz'
    settings = controls()
    after = time.time_ns()
    deadline = time.monotonic() + 45
    frames = []
    warmup = True  # discard first publication in case inference was in flight
    while len(frames) < 5:
        if time.monotonic() > deadline:
            raise TimeoutError('need five fresh Studio depth frames, keep live 3D visible')
        time.sleep(.35)
        item = session.read(scene, after, settings)
        if item is None:
            continue
        d, p, meta = item
        if controls() != settings:
            raise ValueError('controls changed during capture')
        if warmup:
            warmup = False
            after = time.time_ns()
            continue
        frames.append(dict(meta, **{k: measure(d, p, t, xy) for k, t in transforms.items()}))
        after = time.time_ns()
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay', type=Path, help='one saved grasp run, diagnostic only')
    mode.add_argument('--live', type=Path, help='new output directory')
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--xy', type=float, nargs=2, default=[450, 0])
    args = parser.parse_args()
    transforms = {'stored': np.asarray(load_hand_eye()['T_base_cam'])}
    if args.candidate:
        model = json.loads(args.candidate.read_text())['models']['AB_exploratory']
        transforms['experimental'] = np.asarray(model['T_body_cam_m'])
    if args.replay:
        from pipeline.calib import load_capture_depth
        d, params = load_capture_depth(args.replay)
        print(json.dumps({k: measure(d, np.asarray(params['P1']), t, args.xy)
                          for k, t in transforms.items()}, indent=2))
        return
    args.live.mkdir(parents=True, exist_ok=False)
    session = Session()
    start = {}
    heights = []
    while True:
        h = float(input('Stationary desk, measured height mm (finish at starting height): '))
        if not np.isfinite(h) or (heights and (h > heights[0] or h == heights[-1])):
            raise ValueError('expected different lower height or return to start')
        heights.append(h)
        shift = h - heights[0]
        frames = capture(session, transforms, args.xy)
        stats = {k: summarize([f[k] for f in frames], shift, start.get(k)) for k in transforms}
        report = dict(height_mm=h, physical_change_mm=shift, xy_mm=args.xy, frames=frames,
                      settings_shape_P1=session.settings, summary=stats,
                      transforms={k: t.tolist() for k, t in transforms.items()})
        (args.live / f'stop-{len(heights):02}.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(stats, indent=2))
        if len(heights) > 1 and shift == 0:
            break
        if not start:
            start = stats


if __name__ == '__main__':
    main()
