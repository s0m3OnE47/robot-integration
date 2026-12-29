"""No test may stop the robot software, switch a CAN bus or drive a motor.

2026-12-27: a window test had no stand-in for the clean-up before Connect. With can1 down,
it really switched can1 on. With a bring-up running, it could have made the arms go limp.

No test may touch the files of the running Studio either. 2026-12-28: a thread of a fake Stop outlived its test,
looked up the folder again after the test's own setting was gone, and wrote "test motion" over the real Stop record.
So the setting below is made before any test module is imported and stays for the whole run, and every attempt to open,
create, rename or delete something in the real folder is refused and fails the run.
"""
import atexit
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import pytest

REAL = re.compile(r"\bsudo\b|teardown\.sh|openarm_pick\.zsh|\bsystemd-run\b|\bsystemctl\b|openarm-can-|\bip link set\b|\bcan(send|gen|play)\b|(^|/)ssh ")

REAL_LIVE = "/dev/shm/openarm_studio"
REAL_DESK = os.path.expanduser("~/.local/state/openarm-studio")     # the saved desk setup
TOUCHED = []
WATCHED = {"open", "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.utime", "os.truncate", "os.link", "os.symlink",
           "os.chmod", "os.listdir", "os.scandir", "shutil.rmtree"}


def in_real_live(path):
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    path = os.path.abspath(os.fsdecode(path))
    return any(path == real or path.startswith(real + "/") for real in (REAL_LIVE, REAL_DESK))


def _guard_live(event, args):
    if event in WATCHED and any(in_real_live(a) for a in args[:2]):
        TOUCHED.append(f"{event} {args[:2]}")
        raise PermissionError(f"A test tried to use the files of the running Studio: {event} {args[:2]}")


os.environ["OPENARM_NO_MOTION"] = "1"
os.environ["OPENARM_STUDIO_LIVE"] = tempfile.mkdtemp(prefix="openarm-tests-live-")
os.environ["OPENARM_DESK_STATE"] = tempfile.mkdtemp(prefix="openarm-tests-desk-")
for _tmp in ("OPENARM_STUDIO_LIVE", "OPENARM_DESK_STATE"):
    atexit.register(shutil.rmtree, os.environ[_tmp], ignore_errors=True)
sys.addaudithook(_guard_live)


def pytest_sessionfinish(session):
    if TOUCHED:                                   # also from a thread, where the refusal itself fails no test
        print("\nTests tried to use the files of the running Studio:", *TOUCHED, sep="\n  ")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture
def live_guard():
    return sys.modules[__name__]


@pytest.fixture(autouse=True)
def no_threads_left_behind():
    """End what a fake run started. 2026-12-29: page, helper and GO-timer threads of one test outlived it and drove the
    fake clock of a later one. It is set up before monkeypatch, so it cleans up after every stand-in is gone."""
    before = set(threading.enumerate())
    yield
    new = [t for t in threading.enumerate() if t not in before]
    for t in new:
        if isinstance(t, threading.Timer):
            t.cancel()
        run = getattr(getattr(t, "_target", None), "__self__", None)
        if hasattr(run, "_discard_helper"):                  # a RealPick: its helper and page watchers end by themselves
            run.stopped = True
            run._discard_helper()
        for p in getattr(t, "_args", ()):                    # a reader of a helper process that nobody ended
            if isinstance(p, subprocess.Popen) and p.poll() is None:
                p.kill()
                p.wait(timeout=3)
    end = time.monotonic() + 3
    for t in new:
        if t is not threading.current_thread():
            t.join(max(0., end - time.monotonic()))


@pytest.fixture(autouse=True)
def no_real_robot_commands(no_threads_left_behind, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")  # motor_move refuses, also in its own process
    monkeypatch.setenv("OPENARM_STUDIO_LIVE", str(tmp_path / "studio_live"))  # never touch the live Studio files
    monkeypatch.setenv("OPENARM_DESK_STATE", str(tmp_path / "desk_state"))  # nor the saved desk initialisation
    start = subprocess.Popen.__init__

    def guarded(self, args, *more, **kw):
        text = args if isinstance(args, str) else " ".join(map(str, args))
        if REAL.search(text):
            pytest.fail(f"A test tried to run a real robot command: {text}")
        start(self, args, *more, **kw)

    monkeypatch.setattr(subprocess.Popen, "__init__", guarded)
    before = len(TOUCHED)
    yield
    assert TOUCHED[before:] == [], "A test tried to use the files of the running Studio"
