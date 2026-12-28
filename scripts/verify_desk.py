"""Offline replay by default. Explicit --live reads Studio files and Jetson controls.

``--live`` is camera-only and commands no robot motion.  The operator stays clear of
the robot and desk sweep and only enters the standing desk's own displayed height
at the keyboard; no ruler, hand or instrument needs to enter the arm reach or
camera patch.  The run must start at the normal height, visit at least one lower
stop, and return to the starting height.  Its single-session verification report
is written to ``verification.json``.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import scene_guard
from pipeline.desk_verification import Session, measure, report_digest, summarize, verify_session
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


def capture(session, transforms, xy, tick=None):
    """Five fresh frames. ``tick`` runs on every poll and may raise to abandon the capture."""
    scene = Path(os.environ.get('OPENARM_STUDIO_LIVE', '/dev/shm/openarm_studio')) / 'scene.npz'
    settings = controls()
    after = time.time_ns()
    deadline = time.monotonic() + 45
    frames = []
    warmup = True  # discard first publication in case inference was in flight
    while len(frames) < 5:
        if tick is not None:
            tick()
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


def _transform_digest(T):
    raw = json.dumps(np.asarray(T, float).reshape(4, 4).tolist(), separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


def stop_report(session, session_id, height_mm, reports, frames, transforms, xy, candidate_used=False):
    """One hash-chained stop report; ``reports`` are the earlier stops of the same session."""
    shift = height_mm - (reports[0]['height_mm'] if reports else height_mm)
    start = reports[0]['summary'] if reports else {}
    return dict(
        session_id=session_id,
        stop=len(reports) + 1,
        timestamp_ns=time.time_ns(),
        height_mm=height_mm,
        physical_change_mm=shift,
        xy_mm=list(xy),
        frames=frames,
        settings_shape_P1=session.settings,
        summary={k: summarize([f[k] for f in frames], shift, start.get(k)) for k in transforms},
        transforms={k: np.asarray(t).tolist() for k, t in transforms.items()},
        calibration_sha256=session.expected.calib_sha256,
        model_sha256=session.expected.model_sha256,
        T_body_cam_sha256=_transform_digest(transforms['stored']),
        candidate_used=candidate_used,
        previous_report_sha256=report_digest(reports[-1]) if reports else None,
    )


def _load_reports(directory):
    reports = []
    for path in sorted(Path(directory).glob('stop-*.json')):
        reports.append(json.loads(path.read_text()))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay', type=Path, help='one saved grasp run, diagnostic only')
    mode.add_argument('--live', type=Path, help='new output directory for one camera-only session')
    mode.add_argument('--verify', type=Path, help='read-only verification of saved stop-*.json in one directory')
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--xy', type=float, nargs=2, default=[450, 0])
    args = parser.parse_args()

    expected = scene_guard.load_expected_camera()
    stored = np.asarray(load_hand_eye()['T_base_cam'], float).reshape(4, 4)
    if np.max(np.abs(stored - expected.T_body_cam)) > scene_guard.MODEL_TOL:
        raise scene_guard.CameraError('stored hand-eye pose does not match the expected camera model')

    if args.verify:
        result = verify_session(_load_reports(args.verify), expected=expected)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result['passed'] else 1

    transforms = {'stored': stored}
    if args.candidate:
        model = json.loads(args.candidate.read_text())['models']['AB_exploratory']
        transforms['experimental'] = np.asarray(model['T_body_cam_m'])
    if args.replay:
        from pipeline.calib import load_capture_depth
        d, params = load_capture_depth(args.replay)
        scene_guard.verify_capture_params(params, expected, T_body_cam=stored)
        print(json.dumps({k: measure(d, np.asarray(params['P1']), t, args.xy)
                          for k, t in transforms.items()}, indent=2))
        return 0

    args.live.mkdir(parents=True, exist_ok=False)
    print('Camera-only desk check. Keep the robot stationary and stay clear of the robot and desk sweep. '
          'Read the standing desk height from its own display/remote outside the sweep and type it here; '
          'do not place a ruler, hand or other object under the arms or in the camera patch.', flush=True)
    session = Session(expected=expected)
    session_id = time.strftime('%Y%m%dT%H%M%S', time.localtime()) + '-' + secrets.token_hex(4)
    heights = []
    reports = []
    while True:
        h = float(input('Stationary desk, standing-desk display height mm '
                        '(stay clear; finish at starting height): '))
        if not np.isfinite(h) or (heights and (h > heights[0] or h == heights[-1])):
            raise ValueError('expected different lower height or return to start')
        heights.append(h)
        shift = h - heights[0]
        frames = capture(session, transforms, args.xy)
        report = stop_report(session, session_id, h, reports, frames, transforms, args.xy,
                             candidate_used=args.candidate is not None)
        path = args.live / f'stop-{len(heights):02}.json'
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
        reports.append(report)
        print(json.dumps(report['summary'], indent=2))
        if len(heights) > 1 and shift == 0:
            break

    verification = verify_session(reports, expected=expected)
    verification['candidate_diagnostic_only'] = bool(args.candidate)
    verification['session_id'] = session_id
    (args.live / 'verification.json').write_text(json.dumps(verification, indent=2, allow_nan=False))
    print(json.dumps(verification, indent=2, allow_nan=False))
    if not verification['passed']:
        print('DESK VERIFICATION REFUSED: ' + '; '.join(verification['reasons']), file=sys.stderr)
        return 1
    print('DESK VERIFICATION PASSED for this one stationary camera-only session.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
