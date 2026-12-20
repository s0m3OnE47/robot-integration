import subprocess
from pathlib import Path
import pytest
from benchmarks.arm_health.inventory import load
from benchmarks.arm_health.pose import describe
from benchmarks.arm_health.test_freshness import exe

HERE = Path(__file__).parent / "traces"


def replay(exe, rows):
    text = "".join(f"{r.read_ns} {int(r.bus[-1])*8+r.motor-1}\n" for r in rows)
    return subprocess.run([exe], input=text, text=True, capture_output=True,
                          check=True).stdout.splitlines()


@pytest.mark.parametrize("name", ["first", "second", "third"])
def test_recordings(name, exe):
    rows = load(HERE/(name+".csv.gz"))
    summary = describe(rows)
    assert summary["samples"] == 8000
    assert len(summary["inventory"]) == 16
    alerts = replay(exe, rows)
    if name == "first":
        assert len(alerts) == 60
        assert sum("stale" in s for s in alerts) == sum("recovered" in s for s in alerts)
    else:
        assert alerts == []
        assert summary["max_motor_gap_ms"] < 60
        for arm in ("left","right"):
            assert summary[arm]["max_model_deviation_mm"] < 1


def test_only_right_gripper_disappears(exe):
    rows = load(HERE/"second.csv.gz")
    masked = [r for r in rows if not (r.bus=="can1" and r.motor==8 and 100<=r.cycle<105)]
    alerts = replay(exe, masked)
    assert [(line.split()[0],line.split()[2]) for line in alerts] == [
        ("can1/J8","stale"),("can1/J8","recovered")]
    with pytest.raises(ValueError):
        describe(masked)


def test_one_bad_sample_is_not_averaged_away():
    rows = load(HERE/"second.csv.gz")
    i = next(i for i,r in enumerate(rows) if r.bus=="can0" and r.motor==1)
    # 1.25 rad lies above the measured operating cap but inside the URDF range.
    rows[i] = rows[i]._replace(data="018ccc"+rows[i].data[6:])
    with pytest.raises(ValueError, match="left out of bounds"):
        describe(rows)


def test_gripper_is_not_an_arm_joint():
    rows = load(HERE/"third.csv.gz")
    other = [r._replace(data="088888"+r.data[6:]) if r.motor==8 and r.cycle==1
             else r for r in rows]
    a, b = describe(rows), describe(other)
    for arm in ("left","right"):
        assert a[arm]["gripper_span_rad"] != b[arm]["gripper_span_rad"]
        assert a[arm]["max_model_deviation_mm"] == b[arm]["max_model_deviation_mm"]
