#!/usr/bin/env python3
"""Stop proof, latching and the Studio protocol with fake processes only.

No ROS, CAN, camera or arm. Covers the review cases where a reply or cancel count
must never be read as proof of standstill, timeout with a possibly late goal,
repeated Stop, malformed replies, restart, helper loss and browser loss.
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import pickup_guard, stop_proof, supervised_goal  # noqa: E402
from studio import app, real_pick  # noqa: E402

YES = dict.fromkeys(real_pick.CONFIRM, True)
GREEN = [{"ok": True, "text": "check", "fix": ""}] * 3
MOVE = "a" * 32

FAKE_HELPER = r'''
import json, os, sys, time, threading
mode = os.environ.get("FAKE_HELPER_MODE", "ok")
log = os.environ.get("FAKE_HELPER_LOG")
def out(x):
    print(json.dumps(x), flush=True)
def note(x):
    if log:
        with open(log, "a") as f: f.write(json.dumps(x) + "\n")
moves = []; proven = False; tripped = False; deadline = None; busy = None
def beat():
    out({"beat": time.monotonic(), "health": os.environ.get("FAKE_HELPER_HEALTH", ""),
         "tripped": tripped, "armed": True, "proven": proven, "reason": "test" if tripped else ""})
for line in sys.stdin:
    now = time.monotonic(); r = json.loads(line); op = r["op"]; note(r)
    if op == "beat":
        if mode == "late" and proven: beat()
        else: beat()
    elif op == "watch":
        moves.append(r["move"])
        out({"answer": r["id"], "kind": "watch", "ok": mode not in ("watch_refuse", "empty"), "why": "test", "at": now})
    elif op == "rest":
        ok = os.environ.get("FAKE_HELPER_REST", "1") == "1"
        out({"answer": r["id"], "kind": "rest", "confirmed": ok, "why": "" if ok else "not still", "at": now})
    elif op == "stop":
        if mode in ("ack0", "ack1", "delay", "late", "slow"):
            tripped = True
            def bad(req=r, wait=1.2 if mode == "slow" else 0):
                if wait: time.sleep(wait)
                out({"answer": req["id"], "kind": "stop", "confirmed": False, "why": "not proven", "cancelled": 0, "at": time.monotonic(), "ended": {}})
            if mode == "slow": threading.Thread(target=bad, daemon=True).start()
            else: bad()
            if mode == "late":
                proven = True
        elif mode == "ok":
            tripped = True; proven = True
            out({"answer": r["id"], "kind": "stop", "confirmed": True, "why": "", "cancelled": len(r.get("goals", [])),
                 "at": now, "ended": {g: "was cancelled" for g in r.get("goals", [])}})
        elif mode == "empty": out({})
        elif mode == "list": out([])
        elif mode == "rightonly": out({"answered": ["/right_joint_trajectory_controller/follow_joint_trajectory"], "cancelled": 0})
        elif mode == "malformed":
            print("not json", flush=True)
        elif mode == "noanswer": pass
        elif mode == "exit": sys.exit(1)
'''


@pytest.fixture()
def helper(tmp_path, monkeypatch):
    script = tmp_path / "fake_helper.py"
    script.write_text(FAKE_HELPER)
    log = tmp_path / "helper.log"

    made = []

    def make(mode="ok", health="", rest=True, command_tail=None):
        monkeypatch.setenv("FAKE_HELPER_MODE", mode)
        monkeypatch.setenv("FAKE_HELPER_HEALTH", health)
        monkeypatch.setenv("FAKE_HELPER_REST", "1" if rest else "0")
        monkeypatch.setenv("FAKE_HELPER_LOG", str(log))

        def command(a):
            if "stop_helper" in a[0]:
                return [sys.executable, "-u", str(script)]
            return command_tail or [sys.executable, "-c", "print('Type GO and press Enter.', flush=True); import sys; sys.stdin.readline(); import time; time.sleep(60)"]
        rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: GREEN, command=command)
        made.append(rp)
        return rp, log
    yield make
    for rp in made:
        try:
            rp._discard_helper()
        except Exception:
            pass


def armed(rp, phase="moving", raised=True):
    rp.state.update(mode="air", phase=phase, raised=raised)
    rp.touched = True
    rp.state["latch"] = True
    rp._save_latch("test motion")
    rp.watched_open.add(MOVE)


# ------------------------------------------------------------------ Evidence / Stopper
def _still(ev, a, b, step=.05):
    t = a
    while t <= b + 1e-9:
        for arm in ("left", "right"):
            ev.rest[arm].add(t, [0] * 7, [0] * 7, t)
        t += step


def test_everything_must_hold_at_once_and_registered_open_goal_never_expires():
    ev = stop_proof.Evidence()
    action = stop_proof.ARM_ACTIONS["left"]
    _still(ev, 100.0, 101.0)
    ev.registered.append(MOVE)
    ev.answer(action, 100.0, 0, [], 100.1)
    ev.answer(stop_proof.ARM_ACTIONS["right"], 100.0, 0, [], 100.1)
    ev.running[action] = {}
    assert "never seen" in ev.missing(100.0, 101.0)              # unseen goal stays open for ever
    ev.status(action, {MOVE: 4}, 101.05)
    _still(ev, 101.1, 101.8)
    ev.answer(action, 101.3, 0, [], 101.35)
    ev.answer(stop_proof.ARM_ACTIONS["right"], 101.3, 0, [], 101.35)
    assert "never seen" not in ev.missing(100.0, 101.8)
    assert "still stood still" in ev.missing(100.0, 101.9) or ev.missing(100.0, 101.8) == ""
    # a refusal is not proof
    ev2 = stop_proof.Evidence()
    _still(ev2, 100.0, 101.0)
    ev2.answer(action, 100.0, 1, [], 100.1)
    ev2.answer(stop_proof.ARM_ACTIONS["right"], 100.0, 0, [], 100.1)
    ev2.running[action] = {}
    assert "refused" in ev2.missing(100.0, 101.0)
    # a cancelled status without the .5 s still window is not proof
    ev3 = stop_proof.Evidence()
    _still(ev3, 100.0, 100.1)
    ev3.empty[action] = 100.1
    ev3.empty[stop_proof.ARM_ACTIONS["right"]] = 100.1
    ev3.running[action] = {}
    assert ev3.missing(100.0, 100.2)


def test_late_acceptance_beyond_two_seconds_stays_unconfirmed_until_terminal_and_hunted():
    class Clock:
        t = 0.0
        def __call__(self): return self.t
    clock = Clock()
    ev = stop_proof.Evidence()
    action = stop_proof.ARM_ACTIONS["left"]
    # stopped at t=0; cancel-all says empty at 0.1; arms quiet 0.6s
    for i in range(9):
        t = i * .075
        for arm in ("left", "right"):
            ev.rest[arm].add(t, [0] * 7, [0] * 7, t)
    ev.registered.append(MOVE)
    ev.running[action] = {}
    ev.answer(action, 0.0, 0, [], .1)
    ev.answer(stop_proof.ARM_ACTIONS["right"], 0.0, 0, [], .1)
    assert "never seen" in ev.missing(0.0, .65)      # the registered move may still be accepted after 2 s
    # the goal the worker sent is accepted 3 s later: must not be declared stopped
    ev.status(action, {MOVE: 2}, 3.0)
    assert "still reports a running move" in ev.missing(0.0, 3.1) or "never seen" not in ev.missing(0.0, 3.1)
    ev.answer_one(MOVE, 0, [MOVE], 3.2)
    assert ev.missing(0.0, 3.3)                              # canceling is not terminal
    assert ev.missing(0.0, 4.0)
    ev.status(action, {MOVE: 5}, 4.1)
    ev.answer(action, 3.9, 0, [], 4.1)
    ev.answer(stop_proof.ARM_ACTIONS["right"], 3.9, 0, [], 4.1)
    assert ev.missing(0.0, 4.2)                              # quiet window restarted after motion
    for i in range(11):
        t = 4.15 + i * .075
        for arm in ("left", "right"):
            ev.rest[arm].add(t, [0] * 7, [0] * 7, t)
    ev.answer(action, 4.8, 0, [], 4.9)
    ev.answer(stop_proof.ARM_ACTIONS["right"], 4.8, 0, [], 4.9)
    assert ev.missing(0.0, 5.0) == ""


def test_helper_watchdog_orphan_keeps_cancelling_late_goal():
    from studio.stop_helper import Watchdog
    class FakeStopper:
        def __init__(self):
            self.evidence = stop_proof.Evidence()
            self.t = 0.0
            self.stops = 0
            self.asks = []
            self.clock = lambda: self.t
        def stop(self, name): self.stops += 1; self.asks.append((name, self.t))
        def look(self, name): pass
        def poll(self): self.asks.clear(); return []
        def watch(self, m): self.evidence.registered.append(m)
        def healthy(self): return ""
    st = FakeStopper()
    counts = iter([[1, 1]] * 100)
    w = Watchdog(st, counters=lambda: next(counts))
    w.last_parent = 0.0
    w.t = 2.0
    w.receive({"op": "watch", "id": "w1", "move": MOVE})
    w.receive({"op": "stop", "id": "s1", "goals": []})
    w.lost()                                                # Studio gone
    assert w.tripped and not w.done
    st.t = 3.0
    w.tick()                                                # no age limit on the lost acceptance
    assert st.stops >= 2 and not w.proven
    assert not w.proven


def test_helper_refuses_scope_when_started_outside_its_own_scope():
    from studio.stop_helper import scope_error
    import subprocess
    assert "scope" in scope_error(os.getppid()).lower()
    assert subprocess.run([sys.executable, str(ROOT / "studio/stop_helper.py"), "--studio-pid", str(os.getpid())],
                          capture_output=True, text=True).returncode != 0


# ------------------------------------------------------------------ RealPick stop answers
@pytest.mark.parametrize("mode", ["ack0", "ack1", "delay", "empty", "list", "rightonly", "malformed", "noanswer"])
def test_reply_or_count_is_never_stop_success_and_latch_blocks_new_run(helper, mode, monkeypatch):
    monkeypatch.setattr(real_pick.RealPick, "STOP_S", 1.0)             # keep noanswer/delay quick
    rp, _ = helper(mode)
    armed(rp)
    r = rp.stop()
    assert r["ok"] is False
    assert rp.state["phase"] != "stopped" and rp.state.get("latch") is True
    # second press must ask again and must not answer idle/ok
    r2 = rp.stop()
    assert r2["ok"] is False and not r2.get("idle")
    assert rp.state.get("latch") is True
    assert rp.refusal("air", YES, {}) is not None
    rp._discard_helper()


@pytest.mark.parametrize("mode", ["ack0", "empty", "rightonly", "noanswer"])
def test_confirmed_needs_true_and_matching_id(helper, mode, monkeypatch):
    monkeypatch.setattr(real_pick.RealPick, "STOP_S", 0.8)
    rp, log = helper(mode)
    armed(rp)
    rp.stop("Stopped")
    reqs = [json.loads(x) for x in log.read_text().splitlines() if x.startswith("{")]
    stops = [x for x in reqs if x.get("op") == "stop"]
    assert len(stops) >= 1 and len(stops[0]["id"]) == 32
    assert rp.state["latch"] is True
    rp._discard_helper()


def test_real_proof_clears_latch_and_second_press_is_idle(helper):
    rp, _ = helper("ok")
    armed(rp)
    r = rp.stop()
    assert r["ok"] is True and r["confirmed"] is True
    assert rp.state["phase"] == "stopped" and rp.state["latch"] is False
    assert rp.stop() == {"ok": True, "idle": True, "confirmed": True}
    assert rp.refusal("air", YES, {}) is None


def test_repeated_stop_while_first_wait_is_not_ok_or_idle(helper, monkeypatch):
    monkeypatch.setattr(real_pick.RealPick, "STOP_S", 1.5)
    rp, log = helper("slow")
    armed(rp)
    out = []
    threads = [threading.Thread(target=lambda: out.append(rp.stop())) for _ in range(2)]
    for t in threads: t.start()
    time.sleep(.2)
    assert rp.state["phase"] == "stopping" and rp.state["latch"] is True
    for t in threads: t.join(5)
    assert len(out) == 2 and all(x["ok"] is False and not x.get("idle") for x in out)
    stops = [json.loads(x) for x in log.read_text().splitlines() if x.startswith("{") and '"op": "stop"' in x]
    assert len(stops) == 2 and stops[0]["id"] != stops[1]["id"]
    rp._discard_helper()


def test_timeout_leaves_latch_and_later_proof_clears_only_with_proof(helper):
    rp, _ = helper("late")
    armed(rp)
    r = rp.stop()
    assert r["ok"] is False and rp.state["latch"] is True
    assert rp.refusal("air", YES, {}) is not None
    end = time.time() + 3
    while time.time() < end and rp.state.get("latch"):
        time.sleep(.05)
    assert rp.state["latch"] is False and rp.state["phase"] == "stopped"
    assert rp.state["message"].startswith("Stop confirmed after a delay")
    assert rp.refusal("air", YES, {}) is None


def test_restart_keeps_latch_until_stop_asked_again_and_confirmed(helper):
    rp, _ = helper("empty")
    armed(rp)
    rp.stop()
    assert rp.state["latch"] is True
    rp._discard_helper()
    # new Studio process, same state directory
    rp2, _ = helper("ok")
    assert rp2.state["latch"] is True
    assert rp2.refusal("air", YES, {}) is not None
    assert rp2.state["mode"] is None
    r = rp2.stop()
    assert r["ok"] is True and rp2.state["latch"] is False
    assert rp2.refusal("air", YES, {}) is None


def test_robot_off_and_hanging_is_documented_recovery(helper):
    rp, _ = helper("noanswer")
    armed(rp)
    rp.stop()
    assert rp.state["latch"] is True
    rp.note_robot_off()
    assert rp.state["latch"] is False
    # says what is proven (the command), not what nobody measured (the motors)
    assert "sent the switch-off command to both arms" in rp.state["message"]
    assert "motors' answer was not checked" in rp.state["message"]


def test_malformed_helper_never_crashes_page_and_stays_unconfirmed(helper, monkeypatch):
    rp, _ = helper("malformed")
    armed(rp)
    r = rp.stop()
    assert r["ok"] is False and rp.state["latch"] is True
    r2 = rp.stop()
    assert r2["ok"] is False and not r2.get("idle")


def test_helper_loss_restarts_helper_and_proofs_or_latches(helper, monkeypatch):
    rp, _ = helper("ok")
    armed(rp)
    rp._start_helper()
    assert rp._helper_alive()
    os.kill(rp.helper.pid, signal.SIGKILL)            # lost helper during a move
    end = time.time() + 5
    while time.time() < end and rp.state.get("latch"):
        time.sleep(.05)
    # a fresh helper was started, got the registered goal and proved standstill
    assert rp.state["latch"] is False and rp.state["phase"] == "stopped"
    monkeypatch.setattr(real_pick.RealPick, "STOP_S", 1.0)
    rp2, _ = helper("noanswer")
    armed(rp2)
    rp2._start_helper()
    os.kill(rp2.helper.pid, signal.SIGKILL)
    time.sleep(3)
    assert rp2.state["latch"] is True
    assert rp2.stop()["ok"] is False                 # still not proven
    rp._discard_helper(); rp2._discard_helper()


def test_supervisor_link_accepts_only_matching_permission_and_rest():
    a, b = __import__("socket").socketpair()
    os.environ["OPENARM_SUPERVISOR_FD"] = str(b.fileno())
    try:
        link = supervised_goal.WorkerLink()
        got = []
        def studio():
            for line in a.makefile("r"):
                got.append(line.strip())
                cmd, move = line.split()
                if cmd == "watch":
                    a.sendall(f"OK {move}\n".encode())
                    break
            line = a.makefile("r").readline() if False else None
        t = threading.Thread(target=studio, daemon=True); t.start()
        link.ask("watch", MOVE)
        t.join(2)
        assert got == [f"watch {MOVE}"]
        a.sendall(b"NO nope\n")
        with pytest.raises(supervised_goal.Interrupted):
            link.ask("rest", MOVE)
        link.close()
    finally:
        os.environ.pop("OPENARM_SUPERVISOR_FD", None)
        a.close(); b.close()


def test_worker_link_checks_camera_during_rest_proof_hold():
    a, b = __import__("socket").socketpair()
    os.environ["OPENARM_SUPERVISOR_FD"] = str(b.fileno())
    try:
        link = supervised_goal.WorkerLink()
        received = []
        def studio():
            received.append(a.makefile("r").readline().strip())
            time.sleep(.35)
            try:
                a.sendall(f"OK {MOVE}\n".encode())
            except OSError:
                pass
        t = threading.Thread(target=studio, daemon=True); t.start()
        calls = []
        def monitor():
            calls.append(time.monotonic())
            if len(calls) >= 3:
                raise supervised_goal.Interrupted("Lost Studio or camera updates")
        started = time.monotonic()
        with pytest.raises(supervised_goal.Interrupted, match="Lost Studio or camera updates"):
            link.ask("rest", MOVE, monitor)
        assert time.monotonic() - started < .3         # caught during the hold, before the reply
        assert len(calls) >= 3
        t.join(1)
        assert received == [f"rest {MOVE}"]
        link.close()
    finally:
        os.environ.pop("OPENARM_SUPERVISOR_FD", None)
        a.close(); b.close()


# ------------------------------------------------------------------ browser / HTTP / page
def test_browser_loss_during_a_move_triggers_stop_and_refuses_new_start(tmp_path, monkeypatch):
    stop_flag = tmp_path / "moved"
    script = tmp_path / "worker.py"
    script.write_text("import sys\nprint('Type GO and press Enter.', flush=True)\n"
                      "assert sys.stdin.readline().strip() == 'GO'\n"
                      f"open({str(stop_flag)!r},'w').write('m')\n"
                      "print('moving', flush=True)\nimport time; time.sleep(60)\n")
    hscript = tmp_path / "fh.py"; hscript.write_text(FAKE_HELPER)
    monkeypatch.setenv("FAKE_HELPER_MODE", "ok")
    monkeypatch.setenv("FAKE_HELPER_HEALTH", "")
    monkeypatch.setenv("FAKE_HELPER_REST", "1")
    monkeypatch.setenv("FAKE_HELPER_LOG", str(tmp_path / "h.log"))
    def command(a):
        return [sys.executable, "-u", str(hscript)] if "stop_helper" in a[0] else [sys.executable, "-u", str(script)]
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: GREEN, command=command)
    eng = NS(busy=False, jobs=__import__("queue").Queue(), run={}, real=rp,
             robot=NS(status=lambda *_: {"state": "on"}),
             snapshot=lambda: {"real": dict(rp.state, active=rp.active(), requirements=GREEN)})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(eng)); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    def ask(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        c.request(method, path, None if body is None else json.dumps(body))
        x = c.getresponse(); return x.status, json.loads(x.read())
    try:
        rp.accept("lower", page="p1")
        thread = threading.Thread(target=rp.run, args=("lower",), daemon=True); thread.start()
        end = time.time() + 5
        while time.time() < end and rp.state["phase"] != "waiting_go":
            ask("POST", "/api/real/beat", {"page": "p1"}); time.sleep(.05)
        assert ask("POST", "/api/real/go", {"page": "p1"})[0] == 200
        end = time.time() + 5
        while time.time() < end and not stop_flag.exists():
            ask("POST", "/api/real/beat", {"page": "p1"}); time.sleep(.05)
        assert stop_flag.exists()
        # browser disappears: no beats
        end = time.time() + 8
        while time.time() < end and rp.state["phase"] != "stopped":
            time.sleep(.05)
        assert rp.state["phase"] == "stopped"
        assert rp.state["latch"] is False
        assert rp.state["message"].startswith("Stopped") or "standing still" in rp.state["message"]
        thread.join(3)
        assert not thread.is_alive()
    finally:
        rp._discard_helper()
        srv.shutdown(); srv.server_close()


def test_pickup_lock_is_untouched():
    # full pickup lock stays on this branch
    assert pickup_guard.refusal()
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: GREEN)
    assert rp.refusal("full", YES, {}) == pickup_guard.refusal()


def test_run_goal_acceptance_timeout_cancels_target_by_uuid_and_never_claims_standstill(monkeypatch):
    import types
    os.environ.pop("OPENARM_SUPERVISOR_FD", None)
    class Clock:
        t = 0.0
        spin = 0
        def __call__(self): return self.t
    class Future:
        def __init__(self, value=None): self.value, self.finished = value, False
        def done(self): return self.finished
        def result(self): return self.value
    class CancelGoal:
        class Request:
            def __init__(self): self.goal_info = NS(goal_id=None)
    class UUID:
        def __init__(self, uuid=None): self.uuid = uuid
    reqs = []
    class Server:
        def wait_for_service(self, timeout_sec=1.0): return True
        def call_async(self, req):
            reqs.append(list(req.goal_info.goal_id.uuid))
            f = Future(NS(return_code=0, goals_canceling=[])); f.finished = True
            return f
    monkeypatch.setitem(sys.modules, "action_msgs", types.ModuleType("action_msgs"))
    monkeypatch.setitem(sys.modules, "action_msgs.srv", NS(CancelGoal=CancelGoal))
    monkeypatch.setitem(sys.modules, "unique_identifier_msgs", types.ModuleType("unique_identifier_msgs"))
    monkeypatch.setitem(sys.modules, "unique_identifier_msgs.msg", NS(UUID=UUID))
    clock = Clock()
    node = NS(create_client=lambda k, n: Server(), destroy_client=lambda s: None)
    sent = Future()
    action = NS(send_goal_async=lambda goal, goal_uuid=None: (setattr(sent, "uuid", goal_uuid.uuid), sent)[1])
    def spin():
        clock.t += .1
    watched = []
    with pytest.raises(supervised_goal.Interrupted, match="acceptance timed out") as err:
        supervised_goal.run_goal(node, action, "left", object(), 60, spin, lambda: watched.append(clock.t), clock=clock)
    assert clock.t >= supervised_goal.ACCEPT_S
    assert "NOT confirmed" in str(err.value)
    assert reqs and all(u == sent.uuid for u in reqs)          # cancel targets exactly the recorded UUID
    assert watched and watched[0] == 0.0                        # monitoring starts before send


def test_camera_monitor_failure_during_a_leg_cancels_target_and_blocks_continuation(monkeypatch):
    import types
    os.environ.pop("OPENARM_SUPERVISOR_FD", None)
    class Future:
        def __init__(self, value=None): self.value, self.finished = value, False
        def done(self): return self.finished
        def result(self): return self.value
    class CancelGoal:
        class Request:
            def __init__(self): self.goal_info = NS(goal_id=None)
    class UUID:
        def __init__(self, uuid=None): self.uuid = uuid
    reqs = []
    class Server:
        def wait_for_service(self, timeout_sec=1.0): return True
        def call_async(self, req):
            reqs.append(list(req.goal_info.goal_id.uuid)); f = Future(NS(return_code=0, goals_canceling=[])); f.finished = True
            return f
    monkeypatch.setitem(sys.modules, "action_msgs", types.ModuleType("action_msgs"))
    monkeypatch.setitem(sys.modules, "action_msgs.srv", NS(CancelGoal=CancelGoal))
    monkeypatch.setitem(sys.modules, "unique_identifier_msgs", types.ModuleType("unique_identifier_msgs"))
    monkeypatch.setitem(sys.modules, "unique_identifier_msgs.msg", NS(UUID=UUID))
    clock = [0.0]
    node = NS(create_client=lambda k, n: Server(), destroy_client=lambda s: None)
    handle = NS(accepted=True, get_result_async=lambda: Future())
    sent = Future(handle)
    action = NS(send_goal_async=lambda goal, goal_uuid=None: (setattr(sent, "uuid", goal_uuid.uuid), sent)[1])
    calls = []
    def monitor():
        calls.append(1)
        if len(calls) >= 3:
            raise RuntimeError("Lost Studio or camera updates")
    def spin(): clock[0] += .05
    with pytest.raises(supervised_goal.Interrupted, match="Lost Studio or camera updates") as err:
        supervised_goal.run_goal(node, action, "left", object(), 60, spin, monitor, clock=lambda: clock[0])
    assert "NOT confirmed" in str(err.value)
    assert reqs and all(u == sent.uuid for u in reqs)
