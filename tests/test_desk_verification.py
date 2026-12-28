import hashlib
import json
import os
import time
from dataclasses import replace

import numpy as np
import pytest

from types import SimpleNamespace as NS

from pipeline import calib, scene_guard
from pipeline.desk_verification import (CameraError, Session, measure, report_digest, summarize,
                                        verify_session)
from pipeline.scene_guard import ExpectedCamera, calibration_digest
from scripts import verify_desk as cli

P = np.array([[300., 0, 160, 0], [0, 300, 120, 0], [0, 0, 1, 0]])
T = np.diag([1., -1., -1., 1.])
T[:3, 3] = [.45, 0, .8]
P2 = P.copy()
P2[0, 3] = -P[0, 0] * 0.07916
Q = np.array([[1., 0, 0, -160], [0, 1., 0, -120], [0, 0, 0, 300.], [0, 0, 12.63, 0]])


def synth_expected():
    digest = calibration_digest(P, P2, Q, (240, 320), 0.07916)
    return ExpectedCamera((240, 320), P, P2, Q, 0.07916, digest, T.copy(), "model-" + digest[:8], "corrected")


def write_scene(path, depth, bgr, expected, seq, ts, *, p1=None, p2=None, q=None, digest=None,
                source="studio.camera_worker"):
    p1 = expected.P1 if p1 is None else p1
    p2 = expected.P2 if p2 is None else p2
    q = expected.Q if q is None else q
    if digest is None:
        digest = calibration_digest(p1, p2, q, depth.shape, expected.baseline_m)
    np.savez(path, depth=depth, bgr=bgr, P1=p1, P2=p2, Q=q, frame_seq=seq, frame_ts=ts,
             source=source, calib_sha256=digest, baseline_m=expected.baseline_m)


def scene_depth(seq=0, base=0.553):
    v, u = np.indices((240, 320), dtype=np.float32)
    return (base + 0.08 * (u / 320.0) + 0.04 * (v / 240.0) + seq * 0.003).astype(np.float32)


def scene_bgr(seq=0):
    v, u = np.indices((240, 320))
    return np.stack([(u + seq) % 256, (v + seq) % 256, ((u + v + seq) % 256)], axis=-1).astype(np.uint8)


def test_known_drop_and_return():
    def stop(drop, start=None):
        frames = [measure(np.full((240, 320), (.553 + (drop+i)/1000)), P, T)
                  for i in range(-2, 3)]
        return summarize(frames, -drop, start)
    start = stop(0)
    for drop in (20, 50, 0):
        report = stop(drop, start)
        for k in ('table_mm', 'local_mm'):
            assert report[k]['change'] == pytest.approx(-drop)
            assert report[k]['error'] == pytest.approx(0)
            assert report[k]['observed_uncertainty'] == pytest.approx(4)
        assert report['normal_change_deg'] == pytest.approx(0)


def test_tilt_and_missing_patch():
    x = (np.indices((240, 320))[1]-160)/300
    d = .553/(1+.02*x)
    assert measure(d, P, T)['tilt_deg'] == pytest.approx(np.degrees(np.arctan(.02)))
    d[:, 110:210] = np.nan
    with pytest.raises(ValueError):
        measure(d, P, T)


def test_local_obstacle_covering_half_patch_is_refused():
    d = np.full((240, 320), .553)
    # 60 mm high object hiding one half of the 80 mm central patch (body x > 0.45
    # maps to u > 160 at the patch centre).
    d[100:141, 160:181] -= .060
    with pytest.raises(ValueError, match='local desk patch'):
        measure(d, P, T)
    # An object that returns no depth hides the same half instead of becoming outliers.
    d2 = np.full((240, 320), .553)
    d2[100:141, 160:181] = np.nan
    with pytest.raises(ValueError, match='local desk patch'):
        measure(d2, P, T)
    # A 60 mm square missing from the middle leaves corners in every quadrant but
    # empties a block of the 10 mm cell grid.
    d3 = np.full((240, 320), .553)
    d3[106:136, 145:175] = np.nan
    with pytest.raises(ValueError, match='local desk patch'):
        measure(d3, P, T)


def test_session_strict_freshness_and_identity(tmp_path):
    expected = synth_expected()
    s = Session(expected=expected)
    path = tmp_path/'scene.npz'
    t0 = time.time() - 0.5

    def write(seq, *, depth=None, bgr=None, p1=None, ts=None, source="studio.camera_worker", extra=None):
        write_scene(path, scene_depth(seq) if depth is None else depth,
                    scene_bgr(seq) if bgr is None else bgr, expected, seq,
                    t0 + seq * .02 if ts is None else ts, p1=p1, source=source)
        time.sleep(.004)

    write(1)
    assert s.read(path, time.time_ns(), {'gain': 2}) is None        # older than after
    os.utime(path, (1, 1))
    assert s.read(path, 0, {'gain': 2}) is None                     # stale file
    write(2)
    got = s.read(path, 0, {'gain': 2})
    assert got is not None and got[2]['frame_seq'] == 2 and got[2]['calibration_sha256'] == expected.calib_sha256
    # New sequence but identical depth/image is a repeated publication.
    write(3, depth=scene_depth(2), bgr=scene_bgr(2))
    assert s.read(path, 0, {'gain': 2}) is None
    # Next accepted frame.
    write(4)
    assert s.read(path, 0, {'gain': 2}) is not None
    # Non-advancing sequence or source time is refused.
    write(4)
    with pytest.raises(CameraError, match='sequence did not advance'):
        s.read(path, 0, {'gain': 2})
    write(5)
    assert s.read(path, 0, {'gain': 2}) is not None
    # A frame with an old source time is refused even with a fresh file time.
    s2 = Session(expected=expected)
    write(6, ts=t0 - 20)
    with pytest.raises(CameraError, match='stale'):
        s2.read(path, 0, {'gain': 2})
    # Missing frame identity or wrong camera calibration is refused.
    write(7)
    np.savez(path, depth=scene_depth(7), bgr=scene_bgr(7), P1=P, P2=P2, Q=Q)
    time.sleep(.004)
    with pytest.raises(CameraError, match='identity|calibration'):
        s.read(path, 0, {'gain': 2})
    write(8, p1=P * 2)
    with pytest.raises(CameraError, match='projection|P1|baseline'):
        s.read(path, 0, {'gain': 2})
    write(9)
    with pytest.raises(CameraError, match='settings changed'):
        s.read(path, 0, {'gain': 3})
    with pytest.raises(CameraError, match='controls'):
        s.read(path, 0, {})


def test_auto_rejected(monkeypatch):
    monkeypatch.setattr(cli.subprocess, 'check_output',
                        lambda *a, **kw: 'brightness: 1\ncontrast: 0\ngain: 2\nexposure: 1')
    with pytest.raises(ValueError):
        cli.controls()


# ---------------------------------------------------------------- single-session verifier

def build_session(heights, expected=None, session_id="s-1", *, jitter=0.0,
                  start_depth_add=0.0, return_depth_add=0.0, low_depth_add=0.0):
    expected = expected or synth_expected()
    reports = []
    prev = None
    start_metrics = None
    seq0 = 1
    written = 0
    for i, h in enumerate(heights):
        shift = h - heights[0]
        depth_add = offset = 0.0
        if i == 0:
            depth_add += start_depth_add
        elif i < len(heights) - 1:
            depth_add += low_depth_add
        if i == len(heights) - 1:
            depth_add += return_depth_add
        frames = []
        for j in range(5):
            # Lower desk -> larger camera depth -> body Z lower by drop.
            offset = (-shift / 1000.0) + depth_add + (jitter * (j - 2) / 2.0) / 1000.0
            metrics = measure(np.full((240, 320), .553 + offset), P, T)
            meta = dict(
                written_ns=1_800_000_000_000_000_000 + i * 10_000_000 + written + j * 100_000,
                frame_seq=seq0 + j,
                frame_ts=1_800_000_000.0 + i * 10 + j * 0.1,
                depth_sha256=hashlib.sha256(f"{session_id}-{i}-{j}-d".encode()).hexdigest(),
                image_sha256=hashlib.sha256(f"{session_id}-{i}-{j}-i".encode()).hexdigest(),
                calibration_sha256=expected.calib_sha256,
                baseline_m=expected.baseline_m,
                source="studio.camera_worker",
            )
            frames.append(dict(meta, stored=metrics))
        summary = summarize([f["stored"] for f in frames], shift, start_metrics)
        report = dict(
            session_id=session_id, stop=i + 1, timestamp_ns=time.time_ns(),
            height_mm=float(h), physical_change_mm=float(shift), xy_mm=[450.0, 0.0],
            frames=frames, settings_shape_P1=[{'exposure': 0}, [240, 320], P.tolist()],
            summary={'stored': summary},
            transforms={'stored': T.tolist()},
            calibration_sha256=expected.calib_sha256,
            model_sha256=expected.model_sha256,
            T_body_cam_sha256='t-hash',
            candidate_used=False,
            previous_report_sha256=prev,
        )
        prev = report_digest(report)
        reports.append(report)
        if i == 0:
            start_metrics = summary
        seq0 += 5
        written += 1_000_000
    return reports, expected


def test_single_session_pass_and_refusals():
    expected = synth_expected()
    reports, _ = build_session([946, 846, 946], expected)
    result = verify_session(reports, expected=expected)
    assert result['passed'], result['reasons']
    assert result['stops'][1]['valid_low_stop'] and result['operator']['enters_reach'] is False
    assert result['stops'][1]['camera_change_table_mm'] == pytest.approx(-100)

    # 50 mm is inadequate travel (the old desk recording is only this).
    short, _ = build_session([896, 846, 896], expected, session_id='short')
    r = verify_session(short, expected=expected)
    assert not r['passed'] and any('80 to 120' in x for x in r['reasons']), r['reasons']

    # Starting desk is not at the fitted normal 247 mm height.
    wrong, _ = build_session([946, 846, 946], expected, session_id='wrong', start_depth_add=0.0504)
    r = verify_session(wrong, expected=expected)
    assert not r['passed'] and any('Normal desk height' in x for x in r['reasons']), r['reasons']

    # Papers from two different sessions cannot be combined.
    a, _ = build_session([946, 846, 946], expected, session_id='a')
    b, _ = build_session([946, 846, 946], expected, session_id='b')
    r = verify_session([a[0], a[1], b[2]], expected=expected)
    assert not r['passed'] and any('different desk session' in x or 'chain is broken' in x
                                   for x in r['reasons'])

    # Editing a stored summary is refused (chain and re-gating disagree).
    edited = json.loads(json.dumps(a))
    edited[1]['summary']['stored']['table_mm']['median'] += 0.5
    assert not verify_session(edited, expected=expected)['passed']

    # Wrong calibration identity than the local expected camera is refused.
    other = replace(expected, calib_sha256='0' * 64)
    r = verify_session(build_session([946, 846, 946], expected)[0], expected=other)
    assert not r['passed'] and any('calibration identity' in x for x in r['reasons'])

    # Return stop 10 mm below its start height is refused.
    bad_return, _ = build_session([946, 846, 946], expected, session_id='ret', return_depth_add=0.010)
    r = verify_session(bad_return, expected=expected)
    assert not r['passed'] and any('return height' in x for x in r['reasons']), r['reasons']

    # Reused depth/image hash across stops is refused.
    dup = json.loads(json.dumps(a))
    dup[2]['frames'][0]['depth_sha256'] = dup[0]['frames'][0]['depth_sha256']
    r = verify_session(dup, expected=expected)
    assert not r['passed'] and any('repeated image or depth' in x for x in r['reasons'])

    # Scatter counts: an exact 80 mm drop with +/-4 mm at both stops fails 80-8 = 72.
    scat, _ = build_session([946, 866, 946], expected, session_id='scat', jitter=8.0)
    r = verify_session(scat, expected=expected)
    assert not r['passed'], r['reasons']

    # Lowering beyond 120 mm or camera/physical disagreement beyond scatter + 5 mm is refused.
    too_far, _ = build_session([946, 816, 946], expected, session_id='far')
    r = verify_session(too_far, expected=expected)
    assert not r['passed'] and any('more than 120' in x for x in r['reasons']), r['reasons']
    disagree, _ = build_session([946, 846, 946], expected, session_id='disagree', low_depth_add=.015)
    r = verify_session(disagree, expected=expected)
    assert not r['passed'] and any('disagrees with entered physical change' in x for x in r['reasons'])


# ---------------------------------------------------------------- live script with fake camera

def run_live(monkeypatch, tmp_path, heights, *, depth_for_height, expected):
    directory = tmp_path / f"check-{time.time_ns()}"
    prompts = iter([str(h) for h in heights])
    state = {'h': None, 'count': 0, 't': time.time_ns()}

    def fake_input(prompt):
        state['h'] = float(next(prompts))
        return str(state['h'])

    monkeypatch.setattr('builtins.input', fake_input)
    monkeypatch.setattr(cli.sys, 'argv', ['verify_desk', '--live', str(directory)])
    monkeypatch.setattr(cli, 'controls', lambda: {'exposure': 0, 'brightness': 33000, 'gain': 2, 'contrast': 0})
    monkeypatch.setattr(cli.time, 'sleep', lambda _: None)
    monkeypatch.setattr(cli.scene_guard, 'load_expected_camera', lambda: expected)
    monkeypatch.setattr(cli, 'load_hand_eye', lambda: {'T_base_cam': expected.T_body_cam})

    def read(self, path, after, controls):
        state['count'] += 1
        i = state['count']
        state['t'] += 1_000_000
        meta = dict(
            written_ns=state['t'], frame_seq=i, frame_ts=1_800_000_000.0 + i * 0.1,
            depth_sha256=hashlib.sha256(f'd{i}'.encode()).hexdigest(),
            image_sha256=hashlib.sha256(f'i{i}'.encode()).hexdigest(),
            calibration_sha256=expected.calib_sha256,
            baseline_m=expected.baseline_m,
        )
        return depth_for_height(state['h']), expected.P1, meta

    monkeypatch.setattr(Session, 'read', read)
    rc = cli.main()
    reports = [json.loads(p.read_text()) for p in sorted(directory.glob('stop-*.json'))]
    verification = json.loads((directory / 'verification.json').read_text())
    return rc, reports, verification, directory


def test_live_sequence_without_camera(monkeypatch, tmp_path):
    expected = synth_expected()
    rc, reports, verification, _ = run_live(
        monkeypatch, tmp_path, [946, 846, 946],
        depth_for_height=lambda h: np.full((240, 320), .553 + (946 - h) / 1000.0),
        expected=expected)
    assert rc == 0 and verification['passed'], verification['reasons']
    assert [r['physical_change_mm'] for r in reports] == [0, -100, 0]
    assert len(reports) == 3 and reports[0]['session_id'] == reports[-1]['session_id']
    assert reports[1]['summary']['stored']['table_mm']['change'] == pytest.approx(-100)
    # The workflow only reads files/controls and asks for displayed heights; it imports
    # no robot motion or ROS code and requests no ruler placement under the arms.
    src = open(cli.__file__).read()
    assert 'rclpy' not in src and 'pipeline.autonomy' not in src and 'pipeline.air_path' not in src
    assert 'enters_reach' in verification['operator'] and verification['operator']['enters_reach'] is False


def test_live_refuses_inadequate_travel_and_wrong_start(monkeypatch, tmp_path):
    expected = synth_expected()
    rc, reports, verification, _ = run_live(
        monkeypatch, tmp_path, [946, 896, 946],
        depth_for_height=lambda h: np.full((240, 320), .553 + (946 - h) / 1000.0),
        expected=expected)
    assert rc == 1 and not verification['passed']
    assert any('80 to 120' in x for x in verification['reasons'])

    # Start depth corresponds to 196.6 mm table, not the fitted 247 mm normal height.
    rc, reports, verification, _ = run_live(
        monkeypatch, tmp_path, [946, 846, 946],
        depth_for_height=lambda h: np.full((240, 320), .6034 + (946 - h) / 1000.0),
        expected=expected)
    assert rc == 1 and not verification['passed']
    assert any('Normal desk height' in x for x in verification['reasons'])


def test_live_workflow_with_real_calibration_and_scene_files(monkeypatch, tmp_path):
    """End to end: published scene.npz -> SceneWatch -> Session -> desk verifier."""
    real_sleep, real_now = time.sleep, time.time
    expected = scene_guard.load_expected_camera()
    raw = calib.load_yaml('pipeline/calib/stereo_params.yaml')
    params = calib.scale_stereo_params(raw, 640, 400)
    P1 = expected.P1
    T = expected.T_body_cam
    R, c = T[:3, :3], T[:3, 3]
    v, u = np.indices((400, 640))
    rays = np.stack([(u - P1[0, 2]) / P1[0, 0], (v - P1[1, 2]) / P1[1, 1], np.ones_like(u, float)], axis=-1)
    dz = (R @ rays[..., None])[..., 2, 0]

    def plane_depth(z_mm, seq):
        base = ((z_mm / 1000.0 - c[2]) / dz).astype(np.float32)
        noise = np.random.default_rng(seq).normal(0, 0.00015, base.shape).astype(np.float32)
        return base + noise

    def bgr(seq):
        return np.stack([(u + seq) % 256, (v + seq) % 256, ((u + v + seq) % 256)], axis=-1).astype(np.uint8)

    directory = tmp_path / 'real-check'
    prompts = iter(['946', '846', '946'])
    state = {'h': None, 'seq': 0, 'path': tmp_path / 'scene.npz'}

    def fake_input(prompt):
        state['h'] = float(next(prompts))
        return str(state['h'])

    def fake_sleep(_):
        real_sleep(.002)
        state['seq'] += 1
        seq = state['seq']
        z_mm = 247.0 + (state['h'] - 946.0)
        depth = plane_depth(z_mm, seq)
        ts = real_now()
        meta = scene_guard.scene_metadata(NS(sequence=seq, timestamp=ts), params, depth.shape)
        tmp = state['path'].with_name(f"{state['path'].name}.{time.time_ns()}.tmp")
        with tmp.open('wb') as fh:
            np.savez(fh, depth=depth, bgr=bgr(seq), P1=P1, **meta)
        tmp.replace(state['path'])

    monkeypatch.setattr('builtins.input', fake_input)
    monkeypatch.setattr(cli.sys, 'argv', ['verify_desk', '--live', str(directory)])
    monkeypatch.setattr(cli, 'controls', lambda: {'exposure': 0, 'brightness': 33000, 'gain': 2, 'contrast': 0})
    monkeypatch.setattr(cli.time, 'sleep', fake_sleep)
    monkeypatch.setenv('OPENARM_STUDIO_LIVE', str(tmp_path))
    rc = cli.main()
    verification = json.loads((directory / 'verification.json').read_text())
    assert rc == 0 and verification['passed'], verification['reasons']
    reports = [json.loads(p.read_text()) for p in sorted(directory.glob('stop-*.json'))]
    assert reports[1]['summary']['stored']['table_mm']['change'] == pytest.approx(-100, abs=.2)
    assert reports[1]['summary']['stored']['local_mm']['change'] == pytest.approx(-100, abs=.2)
    # The saved report chain verifies after reloading from JSON too.
    monkeypatch.setattr(cli.sys, 'argv', ['verify_desk', '--verify', str(directory)])
    assert cli.main() == 0
    # A corrupt publication mid-capture stops the camera-only run with a camera error.
    state['seq'] = 0
    prompts2 = iter(['946'])
    monkeypatch.setattr('builtins.input', lambda p: str(float(next(prompts2))))
    def corrupt_sleep(_):
        real_sleep(.002)
        state['seq'] += 1
        if state['seq'] == 4:
            tmp = state['path'].with_name(f"{state['path'].name}.{time.time_ns()}.tmp")
            tmp.write_bytes(b'x')
            tmp.replace(state['path'])
            return
        seq = state['seq']
        depth = plane_depth(247.0, seq)
        meta = scene_guard.scene_metadata(NS(sequence=seq, timestamp=real_now()), params, depth.shape)
        tmp = state['path'].with_name(f"{state['path'].name}.{time.time_ns()}.tmp")
        with tmp.open('wb') as fh:
            np.savez(fh, depth=depth, bgr=bgr(seq), P1=P1, **meta)
        tmp.replace(state['path'])
    monkeypatch.setattr(cli.time, 'sleep', corrupt_sleep)
    monkeypatch.setattr(cli.sys, 'argv', ['verify_desk', '--live', str(tmp_path / 'broken-check')])
    with pytest.raises(CameraError, match='corrupt|incomplete|unreadable'):
        cli.main()


def test_verify_saved_reports_and_legacy_refused(monkeypatch, tmp_path):
    expected = synth_expected()
    rc, reports, verification, directory = run_live(
        monkeypatch, tmp_path, [946, 846, 946],
        depth_for_height=lambda h: np.full((240, 320), .553 + (946 - h) / 1000.0),
        expected=expected)
    assert rc == 0
    monkeypatch.setattr(cli.sys, 'argv', ['verify_desk', '--verify', str(directory)])
    monkeypatch.setattr(cli.scene_guard, 'load_expected_camera', lambda: expected)
    monkeypatch.setattr(cli, 'load_hand_eye', lambda: {'T_base_cam': expected.T_body_cam})
    assert cli.main() == 0
    # Legacy stop files without frame identity/session hashes are refused.
    legacy = tmp_path / 'legacy'
    legacy.mkdir()
    old = json.loads((directory / 'stop-01.json').read_text())
    for k in ('session_id', 'previous_report_sha256', 'calibration_sha256', 'model_sha256',
              'T_body_cam_sha256'):
        old.pop(k, None)
    (legacy / 'stop-01.json').write_text(json.dumps(old))
    monkeypatch.setattr(cli.sys, 'argv', ['verify_desk', '--verify', str(legacy)])
    assert cli.main() == 1
