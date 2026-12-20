import subprocess
from pathlib import Path
import pytest


@pytest.fixture(scope="session")
def exe(tmp_path_factory):
    out = tmp_path_factory.mktemp("build") / "monitor"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    str(Path(__file__).with_name("monitor.cpp")), "-o", out], check=True)
    return out


def run(exe, events, expected):
    result = subprocess.run([exe], input="".join(f"{t*1000000} {slot}\n" for t, slot in events),
                            text=True, capture_output=True)
    assert result.returncode == expected
    return result.stdout.splitlines()


def regular(omit=None):
    return [(t, i) for t in range(1, 142, 20) for i in range(16)
            if i != omit or t == 1]


def test_healthy(exe):
    assert run(exe, regular(), 0) == []


@pytest.mark.parametrize("slot", range(16))
def test_isolation(exe, slot):
    assert run(exe, regular(slot), 1) == [f"can{slot//8}/J{slot%8+1} 61000000 stale"]


def test_no_frames(exe):
    assert not run(exe, [(59,-1)],1)
    assert len(run(exe, [(60,-1), (800,-1)], 1)) == 16


def test_recovery(exe):
    bad = regular(8)+[(142,8),(143,8),(144,8)]
    assert run(exe,bad,1) == ['can1/J1 61000000 stale']
    assert run(exe,bad+[(164,8),(184,8)],0)[-1] == 'can1/J1 184000000 recovered'


@pytest.mark.parametrize("events", [[(1,0),(1,0)],[(2,0),(1,1)],[(0,0)],[(1,16)],[(1,-2)]])
def test_reject(exe,events):
    run(exe,events,2)
