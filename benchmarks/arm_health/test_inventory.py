import pytest
from benchmarks.arm_health.inventory import KEYS, Sample, FRAME, request, inventory


def sample():
    return [Sample(0, bus, j, 0, 10, 16+j, bytes([j,128,0,0,0,0,30,31]).hex())
            for bus, j in KEYS]


def test_layout():
    for j in range(1,9):
        assert FRAME.unpack(request(j)) == (2047, 8, bytes([j,0,204,0,0,0,0,0]))
    with pytest.raises(ValueError):
        request(0)
    out = inventory(sample(), 1)
    assert len(out) == 16 and out['can1/J8']['rotor_C'] == [31,31]


@pytest.mark.parametrize("change", [dict(data=x+"00000000000000") for x in
                         ("11", "81", "02", "f1")] +
                         [dict(data="01"),dict(address=18),dict(motor=4),dict(bus="can1"),
                          dict(cycle=1),dict(read_ns=0),dict(read_ns=15000001)])
def test_corrupt(change):
    rows = sample()
    rows[0] = rows[0]._replace(**change)
    with pytest.raises(ValueError):
        inventory(rows,1)


def test_partial_and_reordered():
    with pytest.raises(ValueError):
        inventory(sample()[:-1],1)
    with pytest.raises(ValueError):
        inventory(sample()+[r._replace(cycle=1) for r in sample()],2)


def test_late_or_owned():
    from concurrent.futures import Future
    from benchmarks.arm_health.inventory import check_owner
    f = Future()
    with pytest.raises(RuntimeError):
        check_owner(f)
    f.set_result(True)
    with pytest.raises(RuntimeError):
        check_owner(f)
    f = Future()
    f.set_result(False)
    check_owner(f)


def test_time_order():
    rows = sample()
    rows[0] = rows[0]._replace(read_ns=20)
    with pytest.raises(ValueError, match="out-of-order"):
        inventory(rows,1)
