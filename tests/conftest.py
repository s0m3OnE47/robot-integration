"""No test may stop the robot software, switch a CAN bus or drive a motor.

2026-12-27: a window test had no stand-in for the clean-up before Connect. With can1 down,
it really switched can1 on. With a bring-up running, it could have made the arms go limp.
"""
import re
import subprocess

import pytest

REAL = re.compile(r"\bsudo\b|teardown\.sh|openarm_pick\.zsh|\bsystemd-run\b|\bsystemctl\b|openarm-can-|\bip link set\b|\bcan(send|gen|play)\b")


@pytest.fixture(autouse=True)
def no_real_robot_commands(monkeypatch, tmp_path):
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
