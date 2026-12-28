"""The unconfirmed-Stop record survives a camera restart, and no test or simulation reaches the real one."""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from studio import engine as E
from studio import real_pick

ROOT = Path(__file__).resolve().parents[1]
RECORD = {"latch": True, "reason": "Stop not confirmed", "since": 1.0, "goals": ["b" * 32]}


def studio():
    return real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [])


@pytest.mark.parametrize("worker_starts", [True, False])
def test_camera_restart_removes_old_pictures_only(tmp_path, monkeypatch, worker_starts):
    live = tmp_path / "live"
    live.mkdir()
    monkeypatch.setattr(E, "LIVE", live)
    monkeypatch.setenv("OPENARM_STUDIO_LIVE", str(live))
    keep = {"stop_latch.json": json.dumps(RECORD), "stop_latch.tmp": "half", "recovery.json": "{}",
            "desk.json": "{}", "something_new": "x"}
    for name, text in keep.items():
        (live / name).write_text(text)
    (live / "folder").mkdir()
    for name in E.CAMERA_FILES:
        (live / name).write_text("old")
        (live / f"{name}.tmp").write_text("old")

    class Worker:
        log = tmp_path / "camera.log"

        def __init__(self, *_):
            assert not (live / "left.jpg").exists()          # gone before the new worker can write
            self.log.write_text('{"listening": 1}')

        def alive(self):
            return worker_starts

        def stop(self):
            pass

    class Port:
        def __init__(self, *_): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def bind(self, *_): pass

    monkeypatch.setattr(E, "Child", Worker)
    monkeypatch.setattr(socket, "socket", Port)
    eng = object.__new__(E.Engine)
    eng.camera, said = None, []
    eng.service = lambda *a: said.append(a)
    eng._ensure_stream = lambda: None
    for _ in range(2):
        eng._start_camera()
    assert said[-1][1:] == (("ready", "SAM 3.1 + Fast-FoundationStereo loaded") if worker_starts else
                            ("error", "camera worker stopped (outputs/studio/camera.log)"))
    assert {p.name for p in live.iterdir()} == {*keep, "folder"}
    assert {n: (live / n).read_text() for n in keep} == keep
    rp = studio()                                            # and a Studio started after it still refuses to move
    assert rp.state["latch"] and rp.watched_open == {"b" * 32}
    assert "previous Stop is not confirmed" in rp.refusal("air", dict.fromkeys(real_pick.CONFIRM, True), {})


def test_camera_files_are_all_the_worker_writes():
    src = (ROOT / "studio" / "camera_worker.py").read_text()
    names = set(re.findall(r'LIVE / "([^"]+)"', src)) | {"left.jpg", "right.jpg"}
    assert 'LIVE / f"{name}.jpg"' in src and names == set(E.CAMERA_FILES)


def test_late_thread_keeps_the_folder_it_started_with(tmp_path, monkeypatch):
    mine, real = tmp_path / "mine", tmp_path / "real"
    real.mkdir()
    (real / "stop_latch.json").write_text(json.dumps(RECORD))
    before = (real / "stop_latch.json").stat()
    monkeypatch.setenv("OPENARM_STUDIO_LIVE", str(mine))
    rp = studio()
    monkeypatch.setenv("OPENARM_STUDIO_LIVE", str(real))     # the test is over, its threads are not
    rp._set_latch("test motion")
    assert json.loads((mine / "stop_latch.json").read_text())["reason"] == "test motion"
    rp._clear_latch()
    after = (real / "stop_latch.json").stat()
    assert not (mine / "stop_latch.json").exists()
    assert (before.st_mtime_ns, before.st_ino) == (after.st_mtime_ns, after.st_ino)
    assert json.loads((real / "stop_latch.json").read_text()) == RECORD


def test_the_real_folder_is_refused_in_tests(tmp_path, monkeypatch, live_guard):
    """With a stand-in for the real folder: reading, writing, renaming and deleting are all refused and noted."""
    real = tmp_path / "real"
    real.mkdir()
    f = real / "stop_latch.json"
    f.write_text(json.dumps(RECORD))
    noted = []
    monkeypatch.setattr(live_guard, "REAL_LIVE", str(real))
    monkeypatch.setattr(live_guard, "TOUCHED", noted)
    (tmp_path / "x").write_text("x")
    for act in (f.read_text, f.unlink, f.touch, lambda: f.write_text("x"), lambda: (tmp_path / "x").replace(f),
                lambda: list(real.iterdir())):
        with pytest.raises(PermissionError, match="running Studio"):
            act()
    monkeypatch.setenv("OPENARM_STUDIO_LIVE", str(real))
    rp = studio()                                            # even a Studio pointed at it cannot change it
    rp._set_latch("test motion")
    rp._clear_latch()
    assert len(noted) >= 8
    monkeypatch.undo()
    assert json.loads(f.read_text()) == RECORD


def test_nothing_falls_back_to_the_real_folder(monkeypatch, live_guard):
    assert not live_guard.in_real_live(E.LIVE)                 # read when the module was imported
    monkeypatch.undo()                                       # what a leftover thread sees after its test
    assert not live_guard.in_real_live(os.environ["OPENARM_STUDIO_LIVE"])
    assert not live_guard.in_real_live(studio()._latch_file()) and os.environ["OPENARM_NO_MOTION"] == "1"


@pytest.mark.parametrize("own", [False, True])
def test_weight_demo_has_its_own_stop_record(tmp_path, own):
    """The simulator also runs next to the real Studio, and closing it calls Stop."""
    code = """
import sys, types
from studio import app
seen = []
class Stop(Exception): pass
def engine():
    import os
    seen.append(os.environ["OPENARM_STUDIO_LIVE"]); raise Stop
app.Engine = engine
sys.argv = ["app", "--weight-demo"]
try: app.main()
except Stop: print(seen[0])
"""
    env = {k: v for k, v in os.environ.items() if k != "OPENARM_STUDIO_LIVE"}
    env["TMPDIR"] = str(tmp_path)
    if own:
        env["OPENARM_STUDIO_LIVE"] = str(tmp_path / "chosen")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    where = Path(r.stdout.strip())
    assert where == tmp_path / "chosen" if own else where.parent == tmp_path
