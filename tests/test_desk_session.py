"""Desk initialisation with synthetic scene.npz files. No camera, SSH, desk or saved Studio state."""
import copy
import json
import os
import threading
import time
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import calib, scene_guard
from pipeline.desk_verification import check_low_frame, gate_frames, report_digest
from scripts import verify_desk
from studio import desk_session as ds
from studio.desk_session import DeskError, DeskSession

REAL_SLEEP = time.sleep
CONTROLS = {'exposure': 0, 'brightness': 33000, 'gain': 2, 'contrast': 0}


class Camera:
    """Publishes one real-format frame on every poll of the capture loop."""

    def __init__(self, live):
        self.live, self.expected = live, scene_guard.load_expected_camera()
        self.params = calib.scale_stereo_params(calib.load_yaml('pipeline/calib/stereo_params.yaml'), 640, 400)
        P1, T = self.expected.P1, self.expected.T_body_cam
        self.v, self.u = np.indices((400, 640))
        rays = np.stack([(self.u-P1[0, 2])/P1[0, 0], (self.v-P1[1, 2])/P1[1, 1], np.ones((400, 640))], -1)
        self.dz, self.cz = rays @ T[2, :3], T[2, 3]
        self.display, self.offset_mm, self.seq = 946., 0., 0
        self.controls = dict(CONTROLS)
        self.hook = lambda: None
        self.others = set(threading.enumerate()) - {threading.current_thread()}
        live.mkdir()
        self.alive()

    def alive(self):
        (self.live / 'info.json').write_text('{}')

    def publish(self, seconds=0):
        """In place of every time.sleep. Threads that an earlier test left behind just sleep."""
        if threading.current_thread() in self.others:
            return REAL_SLEEP(seconds)
        self.hook()
        REAL_SLEEP(.002)
        self.seq += 1
        z = (247. + self.display - 946. + self.offset_mm) / 1000
        depth = ((z - self.cz) / self.dz).astype(np.float32)
        depth += np.random.default_rng(self.seq).normal(0, .00015, depth.shape).astype(np.float32)
        bgr = np.stack([(self.u+self.seq) % 256, (self.v+self.seq) % 256, (self.u+self.v) % 256], -1).astype(np.uint8)
        meta = scene_guard.scene_metadata(NS(sequence=self.seq, timestamp=time.time()), self.params, depth.shape)
        tmp = self.live / 'scene.tmp'
        with tmp.open('wb') as f:
            np.savez(f, depth=depth, bgr=bgr, P1=self.expected.P1, **meta)
        tmp.replace(self.live / 'scene.npz')
        self.alive()


@pytest.fixture
def cam(monkeypatch, tmp_path):
    live = tmp_path / 'studio_live'
    assert os.environ['OPENARM_STUDIO_LIVE'] == str(live)       # conftest isolation is in force
    assert ds.default_root() == tmp_path / 'desk_state'
    c = Camera(live)
    monkeypatch.setattr(verify_desk.time, 'sleep', c.publish)
    monkeypatch.setattr(verify_desk, 'controls', lambda: dict(c.controls))
    return c


def step(d, cam, display):
    cam.display = display
    cam.alive()
    return d.capture(display)


def run(d, cam, heights=(946, 846, 946)):
    cam.alive()
    d.start()
    for h in heights:
        s = step(d, cam, h)
    return s


@pytest.fixture
def done(cam):
    d = DeskSession()
    run(d, cam)
    return d


def test_full_session_restart_and_use(cam, monkeypatch):
    d = DeskSession()
    s = d.status()
    assert (s['state'], s['active'], s['next_height_mm'], s['initialised']) == ('idle', False, None, False)
    assert not d.root.exists()
    assert d.start()['next_height_mm'] == 946
    with pytest.raises(DeskError, match='already running'):
        d.start()
    s = step(d, cam, 946)
    assert (s['state'], s['next_height_mm'], s['step']) == ('waiting', 846, 2)
    s = step(d, cam, 846)                                       # one press, both low batches
    assert (s['state'], s['next_height_mm'], s['step']) == ('waiting', 946, 4)
    assert not (d.root / 'profile.json').exists()               # nothing usable before the return stop
    s = step(d, cam, 946)
    assert (s['state'], s['active'], s['initialised']) == ('verified', False, True)
    json.dumps(s)

    # A new process needs no camera at all to reuse it.
    monkeypatch.setattr(verify_desk, 'capture', lambda *a, **k: pytest.fail('restart must not measure again'))
    for f in cam.live.iterdir():
        f.unlink()
    again = DeskSession()
    p = again.verified_profile()
    json.dumps(p)
    assert again.status()['initialised'] and again.verified_profile(dict(CONTROLS)) == p
    assert (p['normal_display_mm'], p['low_display_mm']) == (946, 846)
    assert p['live_clearance'] is False and p['releases_interlocks'] is False
    assert p['normal']['table_mm']['median'] == pytest.approx(247, abs=.3)
    assert p['low']['table_mm']['median'] == pytest.approx(147, abs=.3)
    with pytest.raises(DeskError, match='settings changed'):
        again.verified_profile(dict(CONTROLS, gain=3))

    # The windows fit the live gates, and history does not pass for a raised desk.
    reports = json.loads((d.root / 'profile.json').read_text())['reports']
    assert [r['height_mm'] for r in reports] == [946, 846, 846, 946]
    hashes = [f['depth_sha256'] for r in reports for f in r['frames']]
    assert len(set(hashes)) == 20
    low = [f['stored'] for f in reports[1]['frames']]
    gate_frames(low, p['normal'], p['low'])
    check_low_frame(low[0], p['low'])
    with pytest.raises(DeskError, match='height changed'):
        check_low_frame(reports[0]['frames'][0]['stored'], p['low'])


def test_wrong_heights_measure_nothing(cam):
    d = DeskSession()
    with pytest.raises(DeskError, match='Start'):
        d.capture(946)
    d.start()
    for bad in (846, 945.9, float('nan'), True, '946', None):
        with pytest.raises(DeskError, match='946'):
            d.capture(bad)
    assert cam.seq == 0 and d.status()['state'] == 'waiting'
    step(d, cam, 946)
    with pytest.raises(DeskError, match='846'):
        d.capture(946)
    assert d.status()['next_height_mm'] == 846


@pytest.mark.parametrize('display,offset,stop', [
    (946, 8, 0), (946, -50, 0), (896, 0, 1), (816, 0, 1), (946, 0, 1), (936, 0, 2), (846, 0, 2)])
def test_desk_not_where_the_operator_says(cam, display, offset, stop):
    d = DeskSession()
    d.start()
    for h in (946, 846)[:stop]:
        step(d, cam, h)
    cam.display, cam.offset_mm = display, offset
    with pytest.raises(DeskError):
        d.capture((946, 846, 946)[stop])
    s = d.status()
    assert s['state'] == 'failed' and s['error'] and not s['initialised'] and not s['active']
    assert not (d.root / 'profile.json').exists()


def test_desk_moving_between_the_two_low_batches(cam):
    d = DeskSession()
    d.start()
    step(d, cam, 946)
    n = cam.seq
    cam.hook = lambda: setattr(cam, 'offset_mm', 7. if cam.seq - n >= 6 else 0.)
    with pytest.raises(DeskError, match='height changed'):
        step(d, cam, 846)


@pytest.mark.parametrize('fault,match', [
    ('controls', 'controls|settings'), ('corrupt', 'corrupt'), ('camera_restart', 'sequence'),
    ('model', 'model changed'), ('stale', 'five fresh'), ('error', 'OSError|gone')])
def test_camera_faults_end_the_session(cam, monkeypatch, fault, match):
    d = DeskSession()
    d.start()
    step(d, cam, 946)
    if fault == 'controls':
        cam.controls['gain'] = 3
    elif fault == 'corrupt':
        monkeypatch.setattr(verify_desk.time, 'sleep', lambda _: (cam.live / 'scene.npz').write_bytes(b'x'))
    elif fault == 'camera_restart':
        cam.seq = 0
    elif fault == 'model':
        other = replace(cam.expected, model_sha256='0'*64)
        monkeypatch.setattr(scene_guard, 'load_expected_camera', lambda: other)
    elif fault == 'stale':                                      # old file stays, no new frames arrive
        ticks = iter(range(0, 10_000, 10))
        monkeypatch.setattr(verify_desk, 'time', NS(time_ns=time.time_ns, sleep=lambda _: cam.alive(),
                                                    monotonic=lambda: next(ticks)))
    else:
        monkeypatch.setattr(verify_desk, 'controls', lambda: (_ for _ in ()).throw(OSError('gone')))
    with pytest.raises(DeskError, match=match):
        step(d, cam, 846)
    assert d.status()['state'] == 'failed' and not (d.root / 'profile.json').exists()
    with pytest.raises(DeskError, match='Start'):
        d.capture(846)                                          # no resuming half a session


def test_cancel_discards_a_late_result(cam):
    d = DeskSession()
    d.start()
    step(d, cam, 946)
    step(d, cam, 846)
    inside, go, errors = threading.Event(), threading.Event(), []
    n = cam.seq

    def hold():
        if cam.seq == n + 5:                                    # just before the very last frame
            inside.set()
            go.wait(10)
    cam.hook, cam.display = hold, 946.

    def work():
        try:
            d.capture(946)
        except DeskError as exc:
            errors.append(str(exc))
    t = threading.Thread(target=work)
    t.start()
    assert inside.wait(10)
    assert d.status()['state'] == 'capturing'
    with pytest.raises(DeskError, match='already running'):
        d.capture(946)
    assert d.cancel()['state'] == 'cancelled'
    cam.alive()
    assert d.start()['step'] == 1                               # a new session can start at once
    go.set()
    t.join(10)
    assert errors and 'discarded' in errors[0]
    s = d.status()
    assert s['state'] == 'waiting' and s['step'] == 1           # the old thread did not touch it
    assert not (d.root / 'profile.json').exists()
    d.cancel()


def test_retest_retires_the_old_result_only_when_it_measures(cam, done):
    done.start()
    with pytest.raises(DeskError, match='running'):
        done.verified_profile()
    done.cancel()
    done.verified_profile()                                     # opened and closed: still initialised
    done.start()
    step(done, cam, 946)
    with pytest.raises(DeskError, match='not initialised'):
        DeskSession().verified_profile()                        # also after a crash right here
    done.cancel()
    assert not done.status()['initialised'] and len(list(done.root.glob('retired-*.json'))) == 1
    assert run(done, cam)['initialised']


def test_second_studio_is_refused_and_a_crash_leaves_nothing(cam):
    a, b = DeskSession(), DeskSession()
    a.start()
    with pytest.raises(DeskError, match='Another Studio'):
        b.start()
    (a.root / '.profile-old.tmp').write_text('half')
    a.cancel()
    b.start()
    assert not list(b.root.glob('*.tmp'))
    b.cancel()


def test_camera_silence_and_idle_time_end_the_session(cam, monkeypatch):
    monkeypatch.setattr(ds, 'POLL_S', .01)

    def ends(d, why):
        for _ in range(300):
            if not d.status()['active']:
                break
            REAL_SLEEP(.01)
        assert d.status()['state'] == 'failed' and why in d.status()['error']
    d = DeskSession()
    d.start()
    step(d, cam, 946)
    os.utime(cam.live / 'info.json', (time.time() - 6,) * 2)
    ends(d, 'stopped')
    with pytest.raises(DeskError, match='stopped'):
        d.start()
    cam.alive()
    monkeypatch.setattr(ds, 'STEP_TIMEOUT_S', 0)
    d.start()
    ends(d, 'too long')
    (cam.live / 'info.json').unlink()
    with pytest.raises(DeskError, match='not running'):
        d.start()


def reseal(payload):
    """What a careful editor would do: repair every hash after a change."""
    for i, r in enumerate(payload['reports']):
        r['previous_report_sha256'] = report_digest(payload['reports'][i-1]) if i else None
    payload['sha256'] = report_digest({k: v for k, v in payload.items() if k != 'sha256'})


def edits():
    def frame(r, f, k, v): return lambda p: p['reports'][r]['frames'][f].__setitem__(k, v)
    def report(r, k, v): return lambda p: p['reports'][r].__setitem__(k, v)
    def repeat(p): p['reports'][2]['frames'] = copy.deepcopy(p['reports'][1]['frames'])
    def one_low(p):
        del p['reports'][2]
        p['reports'][2]['stop'] = 3
    def auto(p):
        for r in p['reports']:
            r['settings_shape_P1'][0]['exposure'] = 1
            for f in r['frames']:
                f['controls']['exposure'] = 1
    def shift(p):
        for r in p['reports']:
            r['settings_shape_P1'][2][0][2] += 20
    def pose(p):
        for r in p['reports']:
            r['transforms']['stored'][0][3] += .01
    def gap(p):
        for r in p['reports'][2:]:
            for f in r['frames']:
                f['frame_ts'] += 90
                f['written_ns'] += 90 * 10**9
    return dict(repeat=repeat, one_low=one_low, auto=auto, shift=shift, pose=pose, gap=gap,
                measure=lambda p: p['reports'][1]['frames'][0]['stored'].__setitem__('table_mm', 160.),
                source=frame(0, 0, 'source', 'other'), model=frame(0, 0, 'camera_model_sha256', 'x'),
                controls=frame(3, 0, 'controls', {}), stale=frame(0, 0, 'frame_ts', 1.),
                height=report(1, 'height_mm', 850.), candidate=report(0, 'candidate_used', True),
                session=report(1, 'session_id', 'other'), no_frames=report(1, 'frames', None),
                reports=lambda p: p.update(reports=None), empty=lambda p: p.update(reports=[{}] * 4),
                schema=lambda p: p.update(schema=2), extra=lambda p: p.update(passed=True))


def test_changed_evidence_is_refused(done):
    path = done.root / 'profile.json'
    good = path.read_text()
    for name, edit in edits().items():
        p = json.loads(good)
        edit(p)
        reseal(p) if isinstance(p['reports'], list) and name != 'empty' else p.update(
            sha256=report_digest({k: v for k, v in p.items() if k != 'sha256'}))
        path.write_text(json.dumps(p))
        with pytest.raises(DeskError):
            done.verified_profile()
            pytest.fail(name)
    for raw in ('', 'null', '[]', good[:-40], good.replace('"rms_mm": ', '"rms_mm": NaN, "x": ', 1),
                good.replace('"created_ns": 1', '"created_ns": 2', 1)):
        path.write_text(raw)
        with pytest.raises(DeskError):
            done.verified_profile()
    path.write_text(good)
    done.verified_profile()
    os.chmod(path, 0o666)
    with pytest.raises(DeskError, match='permissions'):
        done.verified_profile()
    os.chmod(path, 0o600)
    path.rename(done.root / 'real.json')
    path.symlink_to(done.root / 'real.json')
    with pytest.raises(DeskError):
        done.verified_profile()


@pytest.mark.parametrize('days, ok', [(-365, True), (1/24, False), (365, False)])
def test_no_age_limit_but_a_date_in_the_future_is_refused(done, days, ok):
    path = DeskSession().root / 'profile.json'
    payload = json.loads(path.read_text())
    payload['created_ns'] = time.time_ns() + int(days * 86400e9)
    reseal(payload)
    path.write_text(json.dumps(payload))
    if ok:
        assert DeskSession().verified_profile()['created_ns'] == payload['created_ns']
    else:
        with pytest.raises(DeskError, match='dated in the future'):
            DeskSession().verified_profile()


def test_new_calibration_or_model_needs_a_new_session(cam, done, monkeypatch):
    e, T = cam.expected, cam.expected.T_body_cam.copy()
    T[0, 3] += .001
    for other in (replace(e, model_sha256='0'*64), replace(e, calib_sha256='0'*64), replace(e, T_body_cam=T),
                  replace(e, P1=e.P1 + .01)):
        monkeypatch.setattr(scene_guard, 'load_expected_camera', lambda o=other: o)
        with pytest.raises(DeskError):
            DeskSession().verified_profile()
    monkeypatch.setattr(scene_guard, 'load_expected_camera',
                        lambda: (_ for _ in ()).throw(scene_guard.CameraError('mixed')))
    with pytest.raises(DeskError, match='mixed'):
        DeskSession().verified_profile()


@pytest.mark.parametrize('broken', ['replace', '_sync_dir'])
def test_failed_save_is_not_initialised(cam, monkeypatch, broken):
    d = DeskSession()
    d.start()
    step(d, cam, 946)
    step(d, cam, 846)

    def fail(*a):
        raise OSError('disk full')
    if broken == 'replace':                                     # only this module's: the camera publishes too
        monkeypatch.setattr(ds, 'os', NS(**{**vars(os), 'replace': fail}))
    else:
        monkeypatch.setattr(ds, broken, fail)
    with pytest.raises(DeskError, match='disk full'):
        step(d, cam, 946)
    assert d.status()['state'] == 'failed' and not list(d.root.glob('*profile*'))


def test_folder_must_be_durable_and_outside_git(cam, tmp_path):
    (tmp_path / 'repo' / '.git').mkdir(parents=True)
    for bad in (cam.live / 'desk', tmp_path / 'repo' / 'outputs', '/dev/shm/openarm-desk-test', scene_guard.ROOT):
        with pytest.raises(DeskError, match='folder must'):
            DeskSession(bad).start()
    assert not (cam.live / 'desk').exists()


def test_module_has_no_robot_code():
    src = open(ds.__file__).read()
    assert not any(x in src for x in ('rclpy', 'autonomy', 'air_path', 'subprocess', 'stop_latch'))
