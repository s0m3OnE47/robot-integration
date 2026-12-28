"""The small elbow bend before a pickup, with a stand-in for the arm. No ROS, no robot."""
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import zero_guide
from scripts import bend_elbow as be

LIMITS = {n: (None, None) for n in be.NAMES} | {be.NAMES[3]: (.04, 2.416)}
BOX = zero_guide.start_box(zero_guide.load_model("left"))
HANG = [.889, -.085, .028, .0124, -.009, -.008, -.004]       # 27 Dec pose, J2 5 deg outward as the start box now needs


class Arm:
    def __init__(self, q=HANG, ref=None, end=.075, bump=0.):
        self.q, self.ref, self.end, self.bump = list(q), list(ref or q), end, bump
        self.sent = None

    def read(self):
        return self.q and (self.q, self.ref)

    def cancel(self):
        pass

    def move(self, points, watch):
        self.sent = points
        self.q = [*self.q[:3], self.end, *self.q[4:]]
        self.q[0] += self.bump
        return watch(self.q)


def go(arm, answer="GO", clear=True, **kw):
    out = []
    code = be.run(arm, LIMITS, BOX, lambda qs: SimpleNamespace(ok=clear, reason="hand too close to the table"),
                  ask=lambda _: answer, log=out.append, **kw)
    return code, "\n".join(out)


def test_bends_only_the_elbow_slowly_and_only_after_go():
    for answer in ("", "no"):
        arm = Arm()
        assert go(arm, answer)[0] == be.DECLINED and arm.sent is None
    arm = Arm()
    code, out = go(arm)
    assert code == be.OK and "Type GO and press Enter" in out and "elbow will bend" in out
    t, q, v = (np.array(x) for x in zip(*arm.sent))
    others = [0, 1, 2, 4, 5, 6]
    assert np.allclose(q[:, others], np.array(HANG)[others]) and not v[:, others].any()
    assert q[-1, 3] == pytest.approx(be.TARGET) and abs(v[-1, 3]) < 1e-9
    assert (np.diff(q[:, 3]) > 0).all() and v[:, 3].max() < 4 * be.D and t[-1] >= 2


def test_nothing_to_do_when_the_elbow_is_in_range():
    arm = Arm([*HANG[:3], .06, *HANG[4:]])
    code, out = go(arm)
    assert code == be.OK and arm.sent is None and "Type GO" not in out
    raised = Arm([1., .1, -.4, 1.9, .6, -.1, -1.4])
    assert go(raised)[0] == be.OK and raised.sent is None


@pytest.mark.parametrize("arm,clear,why", [
    (Arm([.2, *HANG[1:]]), True, "does not hang"),
    (Arm(ref=[*HANG[:3], .1, *HANG[4:]]), True, "not where its controller"),
    (Arm(), False, "too close to the table"),
])
def test_refusals_send_nothing(arm, clear, why):
    code, out = go(arm, clear=clear)
    assert code == be.REFUSED and why in out and "Nothing was sent" in out and arm.sent is None


def test_no_readings_and_dry_run():
    arm = Arm()
    arm.q = None
    assert go(arm)[0] == be.NO_STATE
    arm = Arm()
    assert go(arm, dry_run=True)[0] == be.OK and arm.sent is None


def test_contact_and_a_short_bend_are_failures():
    code, out = go(Arm(bump=.1))
    assert code == be.FAILED and "joint 1 moved too" in out
    code, out = go(Arm(end=.03))
    assert code == be.FAILED and "did not reach" in out
