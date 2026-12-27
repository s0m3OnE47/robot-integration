import os
import time

import numpy as np
import pytest

from pipeline.desk_verification import Session, measure, summarize
from scripts import verify_desk as cli

P = np.array([[300., 0, 160, 0], [0, 300, 120, 0], [0, 0, 1, 0]])
T = np.diag([1., -1., -1., 1.])
T[:3, 3] = [.45, 0, .8]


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


def test_stale_duplicate_and_mixed(tmp_path):
    s = Session()
    path = tmp_path/'scene.npz'
    def write(i, j, p=P):
        np.savez(path, depth=np.full((2, 2), i), P1=p, bgr=np.full((2, 2, 3), j))
        time.sleep(.004)
    write(1, 1)
    assert s.read(path, time.time_ns(), {}) is None
    os.utime(path, (1, 1))
    assert s.read(path, 0, {}) is None
    write(1, 1)
    assert s.read(path, 0, {}) is not None
    for i, j in [(1, 2), (2, 1)]:
        write(i, j)
        assert s.read(path, 0, {}) is None
    write(3, 3)
    with pytest.raises(ValueError):
        s.read(path, 0, {'gain': 2})
    write(4, 4, P*2)
    with pytest.raises(ValueError):
        s.read(path, 0, {})


def test_auto_rejected(monkeypatch):
    monkeypatch.setattr(cli.subprocess, 'check_output',
                        lambda *a, **kw: 'brightness: 1\ncontrast: 0\ngain: 2\nexposure: 1')
    with pytest.raises(ValueError):
        cli.controls()


def test_live_sequence_without_camera(monkeypatch, tmp_path):
    heights = iter(['760', '740', '710', '760'])
    monkeypatch.setattr('builtins.input', lambda _: next(heights))
    monkeypatch.setattr(cli.sys, 'argv', ['verify_desk', '--live', str(tmp_path/'check')])
    monkeypatch.setattr(cli, 'controls', lambda: {'gain': 2})
    monkeypatch.setattr(cli.time, 'sleep', lambda _: None)
    count = iter(range(24))
    def read(self, *args):
        i = next(count)
        return np.full((240, 320), .553), P, {'seq': i}
    monkeypatch.setattr(Session, 'read', read)
    monkeypatch.setattr(cli, 'load_hand_eye', lambda: {'T_base_cam': T})
    cli.main()
    reports = [cli.json.loads(p.read_text()) for p in sorted((tmp_path/'check').glob('*.json'))]
    assert [r['physical_change_mm'] for r in reports] == [0, -20, -50, 0]
    assert reports[-1]['frames'][0]['seq'] == 19
    assert reports[1]['summary']['stored']['table_mm']['error'] == pytest.approx(20)
