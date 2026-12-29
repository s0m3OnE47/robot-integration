"""Offline acceptance tests for the combined Studio (air checks + weighing) and safe recovery.

No arm, CAN, ROS, camera or port is used. All timing is virtual.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import pytest

from pipeline import autonomy as A
from pipeline.pick_target import ConfirmedTarget, held_record, lift_centroid, valid_held
from pipeline.held_weight import Sample
from scripts import weigh_object
from studio import real_pick
from studio.weight import Weights

YES = {"clear": True, "beside": True, "power": True}
REL = {"stationary": True, "support": True}


# -- B2: lift identity by prediction, not nearest same-name -------------------------------

def seg(x, y, z, label="mouse"):
    return {"label": label, "xyz": [x, y, z], "extent_m": [.1, .05], "top_z": z + .02, "yaw_rad": 0.}


def test_lift_centroid_swapped_order_and_centroid_definition():
    pre = np.array([.30, .10, .22])
    delta = np.array([0., 0., .025])
    # segment ids swapped between pick and verify; the mask centroid (object_centroid_base) is a
    # different definition and points at the unmoved object. Segment medians are the same definition.
    after = A.Perception(candidates=[], object_centroid_base=np.array([.05, .50, .22]), segments={
        "1": seg(.05, .50, .22),          # other mouse, now first
        "2": seg(.30, .10, .245),         # the lifted mouse, now second
    })
    got = lift_centroid(after, pre, delta, "mouse", strict=True)
    np.testing.assert_allclose(got, [.30, .10, .245])
    got = lift_centroid(after, pre, delta, "mouse", strict=False)
    np.testing.assert_allclose(got, [.30, .10, .245])


def test_lift_centroid_occlusion_is_refused_not_nearest():
    pre, delta = np.array([.30, .10, .22]), np.array([0., 0., .025])
    # target hidden, another same-name object visible on the table: nearest same-name is not a lift
    after = A.Perception(candidates=[], object_centroid_base=np.array([.28, .10, .22]),
                         segments={"7": seg(.28, .10, .22)})
    assert lift_centroid(after, pre, delta, "mouse", strict=True) is None
    assert lift_centroid(after, pre, delta, "mouse", strict=False) is None


def test_lift_centroid_ambiguity_and_other_object_left_behind():
    pre, delta = np.array([.30, .10, .22]), np.array([0., 0., .025])
    # two same-name regions at the predicted lifted place: ambiguous -> refuse
    two = A.Perception(candidates=[], segments={
        "1": seg(.30, .10, .245), "2": seg(.305, .10, .246)})
    assert lift_centroid(two, pre, delta, "mouse", strict=True) is None
    # target moved, but another same-name object still sits where the target was: cannot tell which
    behind = A.Perception(candidates=[], segments={
        "1": seg(.30, .10, .245), "2": seg(.30, .10, .220)})
    assert lift_centroid(behind, pre, delta, "mouse", strict=True) is None
    # different label at the predicted place is not the confirmed object
    other = A.Perception(candidates=[], segments={"1": seg(.30, .10, .245, "cup")})
    assert lift_centroid(other, pre, delta, "mouse", strict=True) is None


def test_lift_centroid_without_segment_geometry_keeps_old_fallback_only_when_not_strict():
    after = A.Perception(candidates=[], object_centroid_base=np.array([.30, .10, .245]))
    assert lift_centroid(after, np.array([.30, .10, .22]), np.array([0, 0, .025]), "mouse",
                         strict=True) is None
    np.testing.assert_allclose(lift_centroid(after, np.array([.30, .10, .22]), np.array([0, 0, .025]),
                                             "mouse", strict=False), [.30, .10, .245])


def test_confirmed_target_lift_method_is_strict():
    target = {"name": "mouse", "segment": 2, "token": "20261228_120000"}
    seen = A.Perception(candidates=[], object_centroid_base=np.array([.05, .5, .22]),
                        segments={"1": seg(.05, .5, .22), "2": seg(.30, .10, .245)})
    ct = ConfirmedTarget(lambda *a, **k: seen, target)
    np.testing.assert_allclose(ct.lift_centroid(seen, np.array([.30, .10, .22]), np.array([0, 0, .025])),
                               [.30, .10, .245])


# -- Studio pickup: never open, retreat or retry if the hand may hold something -----------

class RecExec:
    def __init__(self, trace=None, ramp=False):
        self.calls, self.clock, self.closed, self.ticks = [], 0.0, 0, 0
        self.trace, self.ramp = trace or [.030], ramp

    def now(self):
        return self.clock

    def sleep(self, dt):
        self.clock += dt

    def move(self, name, T):
        self.calls.append(("move", name))

    def retreat(self):
        self.calls.append(("retreat",))

    def open_gripper(self):
        self.calls.append(("open",))
        return True

    def close_gripper(self, q):
        self.calls.append(("close", round(float(q), 5)))
        self.closed += 1
        return True

    def finger_position(self):
        if self.ramp:
            self.ticks += 1
            return .015 + .0002 * self.ticks                 # creeping: not settled
        return self.trace[min(self.closed - 1, len(self.trace) - 1)]

    def abort(self):
        self.calls.append(("abort",))

    def names(self):
        return [c[0] if c[0] != "move" else f"move:{c[1]}" for c in self.calls]


class P:
    def __init__(self, pick, verify):
        self.pick, self.verify, self.i = pick, verify, 0

    def __call__(self, prompt, *, attempt, purpose):
        if purpose == "pick":
            return self.pick
        return self.verify


def cand(x=.30, y=.10, z=.22, seg_id="2"):
    T = np.eye(4)
    T[:3, :3] = np.diag([1., -1., -1.])
    T[:3, 3] = [x, y, z]
    return A.GraspCandidate(seg_id=seg_id, index=0, score=.9, T_cam=T, T_base=T)


def place_pose(x=.33, y=0., z=.20):
    T = cand(x, y, z).T_base
    return T


def loop(pc, ex, **kw):
    return A.AutonomyLoop(perceive=pc, execute=ex,
                          hand_eye={"placeholder": False, "path": "test-hand-eye.yaml"},
                          T_base_place=place_pose(), commanded_close_m=.004, sleep=ex.sleep,
                          log=lambda *_: None, **kw)


def test_uncertain_lift_leaves_arm_holding_without_open_retreat_or_retry():
    pick = A.Perception(candidates=[cand()], object_centroid_base=np.array([.30, .10, .22]))
    only_other = A.Perception(candidates=[], segments={"9": seg(.28, .10, .22)})
    ex = RecExec([.030])
    res = loop(P(pick, only_other), ex, hold_on_uncertain=True).run("mouse.")
    assert not res and res.reason == "hold_uncertain" and len(res.attempts) == 1
    assert res.attempts[0].outcome == "hold_uncertain"
    assert ex.names().count("open") == 1           # only the initial open before approach
    assert "retreat" not in ex.names()
    assert ex.names().count("close") == 1          # no retry
    assert ex.names()[-1] == "move:lift_short" or "move:lift_short" in ex.names()
    assert "move:lift" not in ex.names()


def test_unsettled_close_in_studio_does_not_release_or_retry():
    pick = A.Perception(candidates=[cand()], object_centroid_base=np.array([.30, .10, .22]))
    ex = RecExec(ramp=True)
    res = loop(P(pick, pick), ex, hold_on_uncertain=True).run("mouse.")
    assert not res and res.reason == "hold_uncertain"
    assert res.attempts[0].outcome == "hold_uncertain"
    assert ex.names().count("open") == 1 and "retreat" not in ex.names()
    assert "move:lift_short" not in ex.names()


def test_clearly_empty_close_still_releases_retreats_and_retries():
    pick = A.Perception(candidates=[cand()], object_centroid_base=np.array([.30, .10, .22]))
    ex = RecExec([.004])                            # fingers reached the command: jaws closed empty
    res = loop(P(pick, pick), ex, hold_on_uncertain=True).run("mouse.")
    assert not res and res.reason == "no_candidates_left"
    assert res.attempts[0].outcome == "grasp_not_verified"
    assert ex.names().count("open") == 2 and "retreat" in ex.names()


def test_default_non_studio_loop_keeps_release_on_lift_failure():
    pick = A.Perception(candidates=[cand()], object_centroid_base=np.array([.30, .10, .22]))
    ex = RecExec([.030])
    res = loop(P(pick, pick), ex).run("mouse.")
    assert not res and res.attempts[0].outcome == "lift_not_verified"
    assert "retreat" in ex.names() and ex.names().count("open") >= 2


# -- B1: envelope binding, validation and record parsing ---------------------------------

def test_held_record_is_bound_and_validated():
    target = {"name": "mouse", "segment": 2, "token": "20261228_120000"}
    s = seg(.30, .10, .24)
    G = np.eye(4)
    G[:3, 3] = [.30, .10, .23]
    rec = held_record(target, s, G, .222, finger_m=.0215)
    assert np.allclose(rec["size_m"], [.1, .05, .038]) and rec["finger_m"] == .0215
    assert valid_held(rec, target, "mouse")
    for bad in (dict(rec, token="x"), dict(rec, name="cup"), dict(rec, segment=1),
                dict(rec, size_m=[.1, 0, .03]), dict(rec, finger_m=.044),
                dict(rec, T_tcp_obj=[[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1]])):
        assert not valid_held(bad, target, "mouse")
    assert not valid_held(rec, dict(target, token="other"), "mouse")
    with pytest.raises(ValueError):
        held_record(target, {"xyz": [0, 0, .24], "extent_m": [0, .05]}, G, .222)


def test_real_pick_accepts_held_record_only_for_confirmed_target():
    target = {"name": "mouse", "segment": 2, "count": 2, "score": .9, "box": [1, 2, 3, 4],
              "token": "20261228_120000"}
    T = np.eye(4)
    T[:3, 3] = [.01, 0, .035]
    rec = {"token": target["token"], "name": "mouse", "segment": 2, "size_m": [.11, .06, .038],
           "T_tcp_obj": T.tolist(), "centre_tcp_m": [.01, 0, .035], "finger_m": .0215}
    rp = real_pick.RealPick(print, lambda: None)
    rp.accept("full", "mouse")
    rp.set(mode="full")
    rp._line("STUDIO_TARGET " + json.dumps(target))
    rp._line("STUDIO_HELD " + json.dumps(rec))
    assert rp.state["held"] == rec
    for bad in (dict(rec, token="20261228_115959"), dict(rec, segment=1), dict(rec, size_m=[.1, 0, .03])):
        rp2 = real_pick.RealPick(print, lambda: None)
        rp2.accept("full", "mouse")
        rp2.set(mode="full")
        rp2._line("STUDIO_TARGET " + json.dumps(target))
        with pytest.raises(ValueError, match="confirmed target"):
            rp2._line("STUDIO_HELD " + json.dumps(bad))
    rp2 = real_pick.RealPick(print, lambda: None)
    rp2.accept("full", "mouse")
    with pytest.raises(ValueError, match="confirmed target"):
        rp2._line("STUDIO_HELD " + json.dumps(rec))     # no target confirmation at all


# -- A5: safe recovery, never automatic, survives error / restart -------------------------

class FR:
    def __init__(self, state_on="on"):
        self.flag, self.ok, self.side = False, True, None
        self.calls, self.weigh_result, self.release_ok = [], None, False
        self.state = {"phase": "idle", "mode": None, "raised": False, "name": None, "lines": []}

    def active(self):
        return self.flag

    def run(self, mode, args=None):
        self.calls.append((mode, list(args or [])))
        if self.side:
            self.side()
        return self.ok


class FakeRobot:
    def __init__(self, state="on"):
        self.state = state

    def status(self, *a):
        return {"state": self.state}


class Eng:
    def __init__(self, root):
        self.real, self.robot, self.run, self.busy = FR(), FakeRobot(), {}, False
        self.weight = Weights(self, demo=False, root=root)


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setattr("studio.weight.permitted", lambda: True)
    monkeypatch.setattr("studio.weight.refusal", lambda arm="left": None)


def test_recovery_persists_across_restart_and_requires_both_release_confirmations(tmp_path, on):
    e = Eng(tmp_path)
    w = e.weight
    w.empty = {"level": (), "down": ()}
    assert w.prepare("hand", "mouse") == "mouse"
    assert (tmp_path / "recovery.json").exists() and w.recovery["name"] == "mouse"
    # simulate Studio crash/restart before the weighing script gave an answer: no tare, no envelope
    e2 = Eng(tmp_path)
    w2 = e2.weight
    assert w2.empty is None and w2.recovery["name"] == "mouse"
    assert w2.view()["can_release"] is True and w2.view()["recovery"]["why"]
    for bad in (None, {}, {"stationary": True}, {"support": True}, {"stationary": True, "support": False}):
        with pytest.raises(ValueError, match="stationary"):
            w2.prepare("release", "mouse", bad)
    # other steps are blocked while an object may be held
    for step, prompt in (("empty", ""), ("hand", "mouse")):
        with pytest.raises(ValueError, match="Unload"):
            w2.prepare(step, prompt, REL)
    assert w2.prepare("release", "mouse", REL) == "mouse"
    cfg = json.loads((w2.session / "request.json").read_text())
    assert cfg["mode"] == "release" and "geometry" not in cfg
    e2.real.side = lambda: setattr(e2.real, "release_ok", True)
    w2.run()
    assert w2.recovery is None and w2.view()["can_release"] is False and not (tmp_path / "recovery.json").exists()
    e3 = Eng(tmp_path)
    assert e3.weight.recovery is None


def test_recovery_survives_robot_off_and_refused_or_unconfirmed_release(tmp_path, on):
    e = Eng(tmp_path)
    w = e.weight
    w.empty = {"level": (), "down": ()}
    assert w.prepare("hand", "mouse") == "mouse"
    e.real.side = lambda: setattr(e.real, "weigh_result", {"state": "ok", "grams": 200, "plus_minus_g": 50})
    w.run()
    assert w.recovery and w.can_release
    # robot goes off: the empty reading is lost, the recovery state is not
    e.robot.state = "off"
    assert w.view()["reading"]["state"] == "robot off" and w.empty is None
    assert w.view()["can_release"] is True
    with pytest.raises(ValueError, match="Start the robot separately"):
        w.prepare("release", "mouse", REL)
    e.robot.state = "on"
    # refused release script (ok False) keeps recovery
    w.empty = None
    assert w.prepare("release", "mouse", REL) == "mouse"
    e.real.ok, e.real.side = False, None
    w.run()
    assert w.recovery is not None
    # rc 0 but no RELEASE_OK: still not cleared
    e.real.ok = True
    assert w.prepare("release", "mouse", REL) == "mouse"
    with pytest.raises(ValueError, match="not confirmed"):
        w.run()
    assert w.recovery is not None and w.view()["can_release"]
    # release without an empty reading works after robot restart
    e2 = Eng(tmp_path)
    e2.weight.empty = None
    e2.weight.recovery = w.recovery
    e2.real.side = lambda: setattr(e2.real, "release_ok", True)
    assert e2.weight.prepare("release", "mouse", REL) == "mouse"
    e2.weight.run()
    assert e2.weight.recovery is None


def test_note_real_full_pickup_sets_recovery_only_if_arm_may_hold(tmp_path, on):
    e = Eng(tmp_path)
    w = e.weight
    for state in ({"phase": "failed", "raised": True, "name": "mouse"},
                  {"phase": "stopped", "raised": True, "name": "mouse"},
                  {"phase": "done", "raised": True, "name": "mouse"}):
        w.recovery = None
        e.real.state = state
        w.note_real("full")
        assert w.recovery and w.recovery["name"] == "mouse" and (tmp_path / "recovery.json").exists()
    for state in ({"phase": "failed", "raised": False, "name": "mouse"},
                  {"phase": "idle", "raised": False, "name": "mouse"}):
        w.recovery = None
        e.real.state = state
        w.note_real("full")
        assert w.recovery is None


def test_release_stationary_requires_two_fresh_matching_samples():
    def s(t, q=0.1, finger=.02, cmd=0.1):
        return Sample(q=np.full(7, q), tau=np.zeros(7), stamp=t, command=np.full(7, cmd),
                      temperature=np.full(7, 30.), finger=finger)
    weigh_object.release_stationary(s(10.), s(11.))
    for b in (s(10.5), s(11., q=0.12), s(11., finger=.03), s(11., cmd=0.2),
              Sample(q=np.full(7, .1), tau=np.zeros(7), stamp=11., command=None, finger=.02)):
        with pytest.raises(Exception, match="stationary|Missing finger"):
            weigh_object.release_stationary(s(10.), b)


def test_scene_at_uses_fresh_table_top_and_quat_is_orthonormal():
    sc = weigh_object.scene_at(.251)
    assert sc.measured and sc.table_top_z == pytest.approx(.251)
    R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    x, y, z, w = weigh_object._quat(R)
    assert abs(x*x + y*y + z*z + w*w - 1) < 1e-9
    got = np.array([[1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)]])
    np.testing.assert_allclose(got, R, atol=1e-9)


# -- merged Studio mechanics --------------------------------------------------------------

WEIGH_GO = """
import sys
print("The gripper holds the object. Type GO and press Enter.", flush=True)
line = sys.stdin.readline().strip()
if line != "GO": sys.exit(4)
print("RELEASE_OK", flush=True)
print('WEIGH_RESULT {"state": "ok", "grams": 250, "plus_minus_g": 55, "precise": true, "referenced": true}', flush=True)
"""

HELPER = """
import json, sys, time
for l in sys.stdin:
    r = json.loads(l); op = r["op"]; now = time.monotonic()
    if op == "beat":
        print(json.dumps({"beat": now, "health": "", "tripped": False, "armed": True, "proven": False, "reason": ""}), flush=True)
    elif op in ("arm", "watch"):
        print(json.dumps({"answer": r["id"], "kind": op, "ok": True, "why": "", "at": now}), flush=True)
    elif op == "rest":
        print(json.dumps({"answer": r["id"], "kind": "rest", "confirmed": True, "why": "", "at": now}), flush=True)
    elif op == "stop":
        print(json.dumps({"answer": r["id"], "kind": "stop", "confirmed": True, "why": "", "at": now,
                          "ended": {g: "was cancelled" for g in r.get("goals", [])}}), flush=True)
"""


def fake_cmd(script):
    return lambda args: [__import__("sys").executable, "-c", HELPER if "stop_helper" in args[0] else script]


def test_weigh_go_is_plain_go_even_with_grip_value_and_release_ok_is_captured(monkeypatch):
    monkeypatch.setenv("OPENARM_WEIGHING_APPROVED", "1")
    monkeypatch.delenv("OPENARM_NO_MOTION", raising=False)
    import threading
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [], command=fake_cmd(WEIGH_GO))
    rp.accept("weigh", "mouse")
    t = threading.Thread(target=rp.run, args=("weigh", ["scripts/weigh_object.py", "release", "--session", "s"]))
    t.start()
    end = time.time() + 5
    while rp.state["phase"] != "waiting_go" and time.time() < end:
        time.sleep(.02)
    # grip value is ignored for weighing: only marker mode may send GO <force>
    assert rp.go(grip=20) is None
    t.join(5)
    assert rp.release_ok is True and rp.weigh_result["grams"] == 250
    assert rp.state["phase"] == "done"


def test_all_modes_have_labels_and_page_ids_exist():
    assert set(real_pick.MODES) == {"air", "air_down", "air_open", "approach", "full", "lower", "weigh", "marker"}
    assert all(isinstance(v[0], str) and isinstance(v[1], list) for v in real_pick.MODES.values())
    js, html = Path("studio/static/app.js").read_text(), Path("studio/static/index.html").read_text()
    used = set(re.findall(r"\$\('([A-Za-z0-9_-]+)'\)", js))
    # tcpnow is generated in the dry-run detail template, not a static page element
    missing = sorted(x for x in used if x != "tcpnow" and f'id="{x}"' not in html)
    assert not missing
    for need in ("pickTitle", "weighTitle", "pickInfo", "weighInfo", "pickOptions", "targetBox", "rpAir",
                 "rpRelease", "relStationary", "relSupport"):
        assert f'id="{need}"' in html


def test_app_refuses_new_pickup_while_object_may_be_held(tmp_path, monkeypatch):
    from http.server import ThreadingHTTPServer
    import http.client
    import threading
    from studio import app
    monkeypatch.setattr("studio.weight.permitted", lambda: True)
    monkeypatch.setattr("studio.weight.refusal", lambda arm="left": None)
    e = Eng(tmp_path)
    e.jobs, e.busy, e.weight.recovery = __import__("queue").Queue(), False, None
    e.real.refusal = lambda *a, **k: None
    e.real.accept = lambda *a, **k: None
    e.real.state = {"phase": "failed", "raised": True, "name": "mouse", "mode": "full", "lines": []}
    e.weight.note_real("full")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(e))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        c.request("POST", "/api/real/start", json.dumps({"mode": "full", "prompt": "mouse", "confirm": YES}),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        body = json.loads(r.read())
        assert r.status == 409 and "Unload" in body["error"]
    finally:
        srv.shutdown(); srv.server_close()


def test_note_go_persists_recovery_before_pickup_motion(tmp_path, on, monkeypatch):
    monkeypatch.setenv("OPENARM_WEIGHING_APPROVED", "1")
    monkeypatch.delenv("OPENARM_NO_MOTION", raising=False)
    e = Eng(tmp_path)
    e.real.name = "mouse"
    e.weight.note_go("full")
    assert e.weight.recovery["name"] == "mouse" and "GO" in e.weight.recovery["why"]
    assert (tmp_path / "recovery.json").exists()
    seen = []
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [], command=fake_cmd(WEIGH_GO),
                            on_touch=seen.append)
    rp.accept("full", "mouse")
    import threading
    t = threading.Thread(target=rp.run, args=("weigh", ["scripts/weigh_object.py", "release", "--session", "s"]))
    t.start()
    end = time.time() + 5
    while rp.state["phase"] != "waiting_go" and time.time() < end:
        time.sleep(.02)
    rp.state["mode"] = "full"
    assert seen == []
    assert rp.go() is None
    assert seen == ["full"]
    t.join(5)


def test_fresh_desk_is_measured_every_time_and_rejects_old_height(monkeypatch):
    from pipeline import air_observation as obs
    from scripts import verify_desk
    monkeypatch.setattr(verify_desk, "capture", lambda *a, **k: [{"B": {}} for _ in range(5)])
    monkeypatch.setattr(obs, "desk", lambda frames: {"table_mm": {"median": 238.0}})
    with pytest.raises(Exception, match="5 mm"):
        weigh_object.fresh_table_top()
    monkeypatch.setattr(obs, "desk", lambda frames: {"table_mm": {"median": 250.0}})
    assert weigh_object.fresh_table_top() == pytest.approx(.250)
    # a raised/moving camera refusal from the air desk rule is passed straight through
    def bad(frames):
        raise RuntimeError("Desk is not stationary")
    monkeypatch.setattr(obs, "desk", bad)
    with pytest.raises(RuntimeError, match="not stationary"):
        weigh_object.fresh_table_top()


def test_live_checks_refuse_stale_start_or_failed_preflight(monkeypatch):
    from scripts import preflight
    calls = []
    for name in ("check_can", "check_joint_states", "check_joint_limits", "check_robot_model",
                 "check_hand_correction", "check_ros_nodes", "check_hand_eye", "check_collision_world"):
        def fn(*a, _n=name, **k):
            calls.append(_n)
            if _n == "check_joint_states":
                return {"left": 1}
        monkeypatch.setattr(preflight, name, fn)
    monkeypatch.setattr(preflight, "FAIL", [])
    weigh_object.live_checks()
    assert {"check_robot_model", "check_hand_correction", "check_collision_world"} <= set(calls)
    monkeypatch.setattr(preflight, "FAIL", ["the running bring-up uses another arm model than the planner"])
    with pytest.raises(Exception, match="another arm model"):
        weigh_object.live_checks()


def test_sticky_hold_uncertain_refuses_home_lift_place_and_new_grasp():
    from pipeline import skills as S
    calls = []
    class Ex:
        def move(self, *a): calls.append(a)
        def retreat(self): calls.append("retreat")
        def abort(self): calls.append("abort")
    rb = object.__new__(S.RealBackend)
    rb._hold_uncertain, rb.executor, rb._last_pose = True, Ex(), np.eye(4)
    rb.world = S.WorldState(regions={"home": S.RegionState("home", (0.2, 0, .35), 0.)}, objects={})
    r = rb.home()
    assert not r.ok and r.code == "hold_uncertain" and calls == []
    for fn, args in ((rb.lift, (.05,)), (rb.place, ("home",)), (rb.move_to, ("home",))):
        with pytest.raises(S.SkillFailure) as e:
            fn(*args)
        assert e.value.code == "hold_uncertain"
    with pytest.raises(S.SkillFailure) as e:
        rb.grasp("mouse")
    assert e.value.code == "hold_uncertain"
    assert calls == []
    assert rb.abort().ok and calls == ["abort"]
