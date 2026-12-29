"""The one real-motion path of the Studio: a supervised run of the robot's existing scripts.

It adds no motion code. ``scripts/auto_session.py`` does the preflight, a new capture, the table check, the plan and
the guarded motion at 5 % speed; ``scripts/fold_arm.py`` lowers the arm. Both wait for a typed GO before the first
move. ``scripts/fiducial_calib.py`` measures the arm with a marker block and asks for GO before each of its four parts.
``scripts/bend_elbow.py`` first takes a relaxed elbow off its stop, also after its own GO. Only the operator's GO button sends that word, and only while the script is asking for it.
"""
from __future__ import annotations

import json
import os
import queue
import re
import signal
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from pipeline import pickup_guard
from pipeline.arm_release import BY_HAND, FALLS
from pipeline.pick_target import object_name

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "studio" / "robot.zsh"
OBJECT = "remote control"
FRESH_S = 600           # a passed live dry run is good for 10 minutes
GO_S = 120              # an unanswered GO question ends the run without motion
BLOCK_S = 900           # the same while measuring: the block has to be fetched and put in by hand
AGAIN = "To hold the block again first, type AGAIN."      # as pipeline/marker_calib.py writes it; the page has a button
NOT_HELD = "The robot software is off, so no motor holds the arm and there is nothing to lower."
UNWATCHED = (f". {FALLS}. The desk height is no longer watched. Nobody moves the desk while the arm is raised. To bring the arm "
             "down, use Lower after a Stop, once Stop is confirmed. Only if that refuses, bring it down by hand. " + BY_HAND)
CONFIRM = ("clear", "beside", "power")
POWER_OFF = ("power_off", "both_hang_empty")            # the only two answers that recover an open Stop without the controller
AIR_MODES = ("air", "air_down", "air_open")             # workers with the AIR protocol: camera on, desk low and watched
DOWN = {"hanging": "The arm is down", "already_hanging": "The arm already hangs. Nothing moved"}
OPEN = {"open": "The left jaw is open", "already_open": "The left jaw is already open. Nothing moved"}
JAW_LEFT = (". The left jaw stays about where it stopped. The proof of standstill does not measure the fingers: a calculated push "
            "of up to 10 N may remain, so keep hands away. Once Stop is confirmed, Open left gripper can be started again")


def pickup_args(mode: str, name: str) -> List[str]:
    name = object_name(name)
    return ["scripts/auto_session.py", "--studio-pick", "--instruction", f"pick up the {name}",
            "--prompt", f"{name}.", "--llm", "none", "--speed", "0.05",
            *(["--stop-at", "pregrasp"] if mode == "approach" else [])]


ELBOW = ["scripts/bend_elbow.py"]
MODES = {
    "air": ("First approach in the air", ["scripts/observe_in_air.py"]),
    "air_down": ("Lower after a Stop", ["scripts/lower_in_air.py"]),
    "air_open": ("Open left gripper", ["scripts/open_left_gripper.py"]),
    "approach": ("Approach only", []),
    "full": ("Full pickup", []),
    "lower": ("Lower the arm", ["scripts/fold_arm.py", "--speed", "0.05"]),
    "weigh": ("Weigh the object", []),
    "marker": ("Measure the arm", ["scripts/fiducial_calib.py", "collect"]),
}


def can_up(name: str) -> bool:
    try:
        return bool(int((Path("/sys/class/net") / name / "flags").read_text(), 16) & 1)
    except (OSError, ValueError):
        return False


def process_count(pattern: str) -> int:
    n, rx = 0, re.compile(pattern)
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            n += bool(rx.match(p.read_bytes().split(b"\0")[0].decode(errors="replace")))
        except OSError:
            pass
    return n


def can_packets() -> List[int]:
    out = []
    for i in (0, 1):
        try:
            out.append(int(Path(f"/sys/class/net/can{i}/statistics/rx_packets").read_text()))
        except (OSError, ValueError):
            out.append(-1)
    return out


def planners() -> int:
    """MoveIt processes of the real robot. The Studio's own one runs in ROS domain 43."""
    n = 0
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if p.read_bytes().split(b"\0")[0].endswith(b"/move_group"):
                n += b"ROS_DOMAIN_ID=43" not in (p.parent / "environ").read_bytes().split(b"\0")
        except OSError:
            pass
    return n


def can_fix(up: List[bool], bringup: bool = False) -> str:
    here = [Path(f"/sys/class/net/can{i}").exists() for i in (0, 1)]
    if not all(here):
        return "Plug in the USB-CAN adapter and switch on the arm power." if not any(here) \
            else "Only one of the two USB-CAN adapters is found. Check the other cable."
    if bringup:                                              # it switched the buses on, so they were lost later
        return "The USB-CAN adapters dropped off after the robot software started. Check their USB cable, then press " \
               "Stop robot."
    return "Switched on with the robot software. The arm power must be on."


def hardware() -> List[Dict[str, Any]]:
    """What must be true before a real run. Read-only: nothing is sent on CAN or ROS.

    ``auto``: not true yet, but the start does it."""
    c = [can_up("can0"), can_up("can1")]
    ctl = process_count(r"^\S*ros2_control_node$")
    plan, talk = planners(), False
    if all(c) and ctl == 1:                                  # the bring-up polls the motors at 100 Hz, so replies count up
        a = can_packets()
        time.sleep(0.15)
        talk = all(y > x >= 0 for x, y in zip(a, can_packets()))
    here = all(Path(f"/sys/class/net/can{i}").exists() for i in (0, 1))
    auto = here and not ctl and not plan
    return [
        {"ok": all(c), "auto": auto, "text": "Arm connected (CAN buses up)", "fix": can_fix(c, ctl > 0)},
        {"ok": ctl == 1 and plan == 1, "auto": auto, "text": "Robot software running (one bring-up)",
         "fix": "Started for you. The motors switch on and hold the arms where they are." if not ctl and not plan
         else "Parts of an earlier start are still running, or MoveIt is missing. Press Stop robot, then start again."},
        {"ok": talk, "auto": auto, "text": "Motors of both arms are answering",
         "fix": "Checked after the robot software has started." if auto else
         "No replies from the motors. Without them the joint positions are frozen, old values. Check the arm power, "
         "then press Stop robot and start again."},
    ]


def dry_run_ok(run: Dict[str, Any], now: Optional[float] = None, *, name: str = OBJECT) -> Dict[str, Any]:
    """A live dry run of exactly this object, every stage passed, in the last 10 minutes."""
    now = time.time() if now is None else now
    age = now - (run.get("finished") or 0)
    ok = (run.get("source") == "live" and str(run.get("prompt", "")).removesuffix(".").casefold() == name.casefold()
          and 0 <= age <= FRESH_S and run.get("stages")
          and all(s["status"] == "done" for s in run["stages"].values()))
    return {"ok": bool(ok), "auto": True, "name": name, "text": f"Live dry run of the {name} passed, less than 10 minutes ago",
            "fix": f"Done for you, about 2 minutes. Put the {name} on the table, in view of the camera."}


def never_left(lines: List[str]) -> bool:
    """The way up was refused while the arm still hung, and no move was sent before that."""
    return any("unfold not cleared" in x for x in lines) and not any(
        re.match(r"\s*(moved |unfold: route )", x) for x in lines)


def refusal(lines: List[str]) -> str:
    """The real reason the run refused, in one sentence; empty if the output does not name one."""
    for x in reversed(lines):
        m = re.search(r"((?:left|right) joint \d) is at (\S+) deg, outside its safe range \(limit (\S+) deg\)", x)
        if m:
            return (f"{m[1].capitalize()} is at {float(m[2]):.0f}°, past its limit of {float(m[3]):.0f}°, and no move can be "
                    "planned from there. If the arm hangs: press Stop robot, turn that joint back by hand, start again")
    for x in reversed(lines):
        if "unfold not cleared:" in x:
            why = x.split("unfold not cleared:", 1)[1].split(" (no fallback")[0].strip()
            if "error_code" in why:
                return f"The planner found no way up from this pose ({why})"
            return f"The safety check refused the way up ({why})"
    return ""


def descendants(pid: int) -> List[int]:
    kids: Dict[int, List[int]] = {}
    for p in Path("/proc").glob("[0-9]*/stat"):
        try:
            kids.setdefault(int(p.read_text().rsplit(")", 1)[1].split()[1]), []).append(int(p.parent.name))
        except (OSError, IndexError, ValueError):
            pass
    out, todo = [], [pid]
    while todo:
        x = todo.pop()
        out.append(x)
        todo += kids.get(x, [])
    return out


class RealPick:
    PAGE_S = 2.0            # page silence during an active run ends it
    HELPER_LOST_S = 1.5     # no helper beat for this long means lost
    STOP_S = 5.5

    def __init__(self, log: Callable[[str], None], bump: Callable[[], None],
                 checks: Callable[[], List[Dict[str, Any]]] = hardware,
                 command: Optional[Callable[[List[str]], List[str]]] = None,
                 on_touch: Optional[Callable[[str], None]] = None) -> None:
        self._scope_helper = command is None
        self.command = command or (lambda a: [str(RUNNER), *a])
        self.on_touch = on_touch
        self.log, self.bump, self.checks = log, bump, checks
        self.lock = threading.RLock()
        self.proc: Optional[subprocess.Popen] = None
        self.helper: Optional[subprocess.Popen] = None
        self.answers: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.state = {"phase": "idle", "mode": None, "message": "", "lines": [], "raised": False, "again": False,
                      "latch": False, "latch_reason": "", "latch_since": None}
        self.stopped = self.touched = False                  # touched: a move was started in this run
        self.name = OBJECT
        self.needs_preview = False
        self.asks = 0
        self.release_ok = False
        self._hw: Any = (0.0, [])
        self._worker_sock: Any = None
        self._stop_token: Optional[str] = None
        self._stop_inflight = 0
        self._page_lost = False
        self._place_open = False
        self.watched_open: set[str] = set()
        self._helper_lock = threading.Lock()
        self._helper_start_lock = threading.Lock()
        self._helper_waiters: Dict[str, "queue.Queue[Optional[Dict[str, Any]]]"] = {}
        self._helper_beat = 0.0
        self._helper_health = ""
        self._helper_tripped = self._helper_proven = False
        self._helper_reason = ""
        self._helper_epoch = 0
        self._helper_bad = ""
        self._helper_live = False
        self.page_id: Optional[str] = None
        self.last_page = 0.0
        # Fixed for this object: a late thread must write to the folder it started with, whatever the environment says now.
        self._latch_path = Path(os.environ.get("OPENARM_STUDIO_LIVE", "/dev/shm/openarm_studio")) / "stop_latch.json"
        self._load_latch()

    # -- the saved doubt -------------------------------------------------------
    def _latch_file(self) -> Path:
        return self._latch_path

    def _load_latch(self) -> None:
        try:
            d = json.loads(self._latch_file().read_text())
            if isinstance(d, dict) and d.get("latch") is True:
                self.state.update(latch=True, latch_reason=str(d.get("reason", "previous Stop not confirmed")),
                                  latch_since=d.get("since"), phase="failed",
                                  message="STOP WAS NOT CONFIRMED earlier. Press Stop again. If the controller stays "
                                          f"silent, stop the robot software and confirm both arms hang. {FALLS}")
                goals = d.get("goals") if isinstance(d.get("goals"), list) else []
                self.watched_open = {g for g in goals if isinstance(g, str) and len(g) == 32}
        except (OSError, ValueError):
            pass

    def _save_latch(self, reason: str) -> None:
        self.state.update(latch=True, latch_reason=reason, latch_since=time.time())
        try:
            p = self._latch_file()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps({"latch": True, "reason": reason, "since": self.state["latch_since"],
                                       "goals": sorted(self.watched_open)}, indent=1))
            tmp.replace(p)
        except OSError:
            pass

    def _set_latch(self, reason: str) -> None:
        with self.lock:
            if not self.state.get("latch"):
                self._save_latch(reason)
            else:
                self._save_latch(self.state.get("latch_reason") or reason)

    def _clear_latch(self, message: Optional[str] = None) -> None:
        with self.lock:
            was = self.state.get("latch")
            self.state.update(latch=False, latch_reason="", latch_since=None)
            if message and was:
                self.state.update(message=message)
            try:
                self._latch_file().unlink(missing_ok=True)
            except OSError:
                pass
            self.watched_open.clear()
        self.bump()

    def note_robot_off(self) -> None:
        """Documented recovery: this shutdown's switch-off commands are proven and the operator said both arms hang."""
        with self.lock:
            if self.state.get("latch") and not self.active():
                self._clear_latch("Stop cleared: the robot software ended in order and sent the switch-off command to both "
                                  "arms. The motors' answer was not checked. "
                                  "Starting it again switches the motors on where they are")
                self.state["phase"] = "idle"

    def not_recoverable(self, since: Any) -> str:
        """Why the open Stop named by ``since`` cannot be cleared by the operator's word on the arm power."""
        with self.lock:
            if not self.state.get("latch"):
                return "There is no open Stop to clear"
            if type(since) not in (int, float) or since != self.state.get("latch_since"):
                return "This confirmation belongs to an older Stop. Look at the arms and confirm again"
            if self.active() or self._stop_inflight:
                return "A run or a Stop is still going on. Wait for its result"
            if any(p is not None and p.poll() is None for p in (self.proc, self.helper)):
                return "A robot job or the Stop helper of this Studio still runs"
        return ""

    def note_power_off(self, since: Any) -> str:
        """Clear exactly that Stop. The caller has the operator's confirmations and saw all robot software off."""
        with self.lock:                                      # a Stop pressed meanwhile renewed the record
            if why := self.not_recoverable(since):
                return why
            try:
                self._latch_file().unlink(missing_ok=True)
            except OSError as e:
                return f"The Stop record cannot be removed ({type(e).__name__}), so it stays"
            self._clear_latch("Stop cleared: you confirmed that the arm power is off and that both arms hang empty. "
                              "Nothing was sent to the motors and no other lock was opened")
            self.set(phase="idle", raised=False)
        return ""

    def note_page(self, page: Any = None) -> None:
        if isinstance(page, str) and 0 < len(page) <= 64:
            if self.page_id is None:
                self.page_id = page
            if page == self.page_id:
                self.last_page = time.time()
        elif self.page_id is None:
            self.last_page = time.time()

    def active(self) -> bool:
        return self.state["phase"] in ("starting", "checking", "waiting_go", "moving", "stopping")

    def place_hidden(self) -> bool:
        """From the start of an air check until the worker has accepted the tape readings, or the run has ended.

        Studio gives out nothing meanwhile that says where the camera sees the remote: it could be typed in as tape."""
        return self._place_open and self.active()

    def set(self, **kw: Any) -> None:
        self.state.update(kw)
        self.bump()

    def requirements(self, run: Dict[str, Any], mode: str = "full") -> List[Dict[str, Any]]:
        if time.time() - self._hw[0] > 1.5:
            self._hw = (time.time(), self.checks())
        if mode in ("lower", "marker", "weigh", *AIR_MODES):
            return self._hw[1]
        rows = self._hw[1] + [dry_run_ok(run, name=self.name)]
        if why := pickup_guard.refusal():
            rows.append({"ok": False, "text": "Left fingertip height verified", "fix": why})
        return rows

    def refusal(self, mode: Any, confirm: Any, run: Dict[str, Any]) -> Optional[str]:
        if mode not in MODES:
            return "unknown mode"
        if self.state.get("latch"):
            return ("The previous Stop is not confirmed. Press Stop again. If the controller stays silent, press Stop "
                    "robot, confirm both arms hang, then press Stop again")
        if mode in ("approach", "full") and (why := pickup_guard.refusal()):
            return why
        if self.active():
            return "a real run is already active"
        if not isinstance(confirm, dict) or not all(confirm.get(k) is True for k in CONFIRM):
            return "confirm all three safety points first"
        self._hw = (0.0, [])                                 # look again, not at the cached answer
        rows = self.requirements(run, mode)
        if mode in ("lower", "weigh", *AIR_MODES) and any(r.get("auto") and not r["ok"] for r in rows):
            return NOT_HELD
        return next((r["fix"] for r in rows if not r["ok"] and not r.get("auto")), None)

    # -- the independent Stop helper --------------------------------------------
    def _helper_alive(self) -> bool:
        return (self.helper is not None and self.helper.poll() is None and not self._helper_bad and
                self._helper_beat > 0 and time.time() - self._helper_beat <= self.HELPER_LOST_S)

    def _helper_cmd(self) -> List[str]:
        base = self.command(["studio/stop_helper.py"])
        if not self._scope_helper:
            return base
        return ["systemd-run", "--user", "--scope", "--quiet", "--collect",
                "--description=OpenArm Stop observer", "--", *base, "--studio-pid", str(os.getpid())]

    def _start_helper(self) -> None:
        with self._helper_start_lock:
            self._start_helper_locked()

    def _start_helper_locked(self) -> None:
        if self._helper_alive():
            return
        self._discard_helper()
        with self.lock:
            self._helper_epoch += 1
            epoch = self._helper_epoch
            self._helper_beat = 0.0
            self._helper_health = ""
            self._helper_tripped = self._helper_proven = False
            self._helper_reason = self._helper_bad = ""
            self._helper_live = False
            self._helper_waiters = {}
        try:
            p = subprocess.Popen(self._helper_cmd(), cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True)
        except OSError as exc:
            raise RuntimeError(f"the Stop button cannot start: {exc}") from exc
        self.helper = p
        threading.Thread(target=self._read_helper, args=(p, epoch), daemon=True).start()
        threading.Thread(target=self._beat_helper, args=(p, epoch), daemon=True).start()
        end = time.time() + 20
        while time.time() < end and self.helper is p:
            if p.poll() is not None:
                break
            if self._helper_beat > 0 and self._helper_health == "" and not self._helper_tripped:
                self._helper_live = True
                return
            time.sleep(.02)
        why = self._helper_bad or self._helper_health or self._helper_reason or "it did not answer"
        self._discard_helper()
        raise RuntimeError(f"the Stop button cannot reach the arm controller ({why}), so nothing was started")

    def _read_helper(self, p: subprocess.Popen, epoch: int) -> None:
        try:
            for line in p.stdout:
                if epoch != self._helper_epoch:
                    return
                try:
                    msg = json.loads(line)
                except ValueError:
                    self._helper_bad = "malformed answer"
                    self._resolve_all(None)
                    continue
                if not isinstance(msg, dict):
                    self._helper_bad = "malformed answer"
                    self._resolve_all(None)
                    continue
                if "beat" in msg:
                    with self.lock:
                        self._helper_beat = time.time()
                        self._helper_health = str(msg.get("health") or "")
                        self._helper_tripped = bool(msg.get("tripped"))
                        self._helper_proven = bool(msg.get("proven"))
                        self._helper_reason = str(msg.get("reason") or "")
                    if self._helper_proven and self.state.get("latch") and self._helper_tripped:
                        self._late_proof(epoch)
                    continue
                if "answer" in msg:
                    with self._helper_lock:
                        q = self._helper_waiters.pop(msg.get("answer"), None)
                    if q is not None:
                        q.put(msg)
        except (OSError, ValueError):
            pass
        if epoch == self._helper_epoch and p is self.helper:
            self._helper_lost("the Stop helper exited")

    def _resolve_all(self, value: Any) -> None:
        with self._helper_lock:
            for q in self._helper_waiters.values():
                q.put(value)
            self._helper_waiters.clear()

    def _beat_helper(self, p: subprocess.Popen, epoch: int) -> None:
        while epoch == self._helper_epoch and self.helper is p:
            try:
                if p.poll() is not None:
                    break
                p.stdin.write(json.dumps({"op": "beat"}) + "\n")
                p.stdin.flush()
            except (OSError, ValueError):
                break
            if self._helper_beat > 0 and time.time() - self._helper_beat > self.HELPER_LOST_S:
                self._helper_lost("the Stop helper stopped answering")
                return
            if self._helper_bad and self.active():
                self._helper_lost(self._helper_bad)
                return
            time.sleep(.25)

    def _helper_lost(self, why: str) -> None:
        if not self._helper_live:
            return
        with self.lock:
            if not self.active() and not self.state.get("latch"):
                return
            now = time.time()
            if now - getattr(self, "_lost_at", 0.0) < 2.0 and getattr(self, "_lost_notice", None) == why:
                return
            self._lost_notice, self._lost_at = why, now
        self._set_latch("Stop helper lost: " + why)
        self._close_worker_link()
        threading.Thread(target=self.stop, args=(f"Lost Stop connection: {why}.",), daemon=True).start()

    def _late_proof(self, epoch: int) -> None:
        if epoch != self._helper_epoch:
            return
        with self.lock:
            if (not self.state.get("latch") or not self.stopped or getattr(self, "_stop_inflight", 0)
                    or not (self._helper_tripped and self._helper_proven)):
                return
            self._clear_latch("Stop confirmed after a delay. The arm is standing still. Keep the arm power and the robot "
                              "software on"
                              + self._unwatched())
            self.state.update(phase="stopped")
        self._discard_helper()

    def _request(self, payload: Dict[str, Any], timeout: float) -> Optional[Dict[str, Any]]:
        p = self.helper
        if p is None or p.poll() is not None or p.stdin is None:
            return None
        key = str(payload.get("id"))
        q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        with self._helper_lock:
            self._helper_waiters[key] = q
        try:
            line = json.dumps(payload, allow_nan=False) + "\n"
            with self._helper_lock:
                p.stdin.write(line)
                p.stdin.flush()
        except (OSError, ValueError):
            with self._helper_lock:
                self._helper_waiters.pop(key, None)
            return None
        try:
            return q.get(timeout=timeout)
        except queue.Empty:
            with self._helper_lock:
                self._helper_waiters.pop(key, None)
            return None

    def _discard_helper(self) -> None:
        with self.lock:
            self._helper_epoch += 1
            p, self.helper = self.helper, None
            self._helper_live = False
            self._helper_beat = 0.0
        self._resolve_all(None)
        if p is None:
            return
        try:
            if p.stdin:
                p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(1.2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                p.wait(1)
            except subprocess.TimeoutExpired:
                pass

    # -- the worker socket (registrations and rest proof) -------------------------
    def _bridge_worker(self, sock: Any, proc: subprocess.Popen, helper_epoch: int) -> None:
        buf = b""
        try:
            while True:
                data = sock.recv(512)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    parts = line.decode(errors="replace").strip().split()
                    if len(parts) != 2 or parts[0] not in ("watch", "rest"):
                        return
                    op, move = parts
                    if len(move) != 32:
                        return
                    if op == "watch":
                        with self.lock:
                            token = uuid.uuid4().hex
                        reply = self._request({"op": "watch", "id": token, "move": move}, timeout=3.0)
                        good = (isinstance(reply, dict) and reply.get("kind") == "watch" and
                                reply.get("ok") is True and reply.get("answer") == token)
                        if not good:
                            sock.sendall(b"NO watch refused\n")
                            return
                        with self.lock:
                            if not self._helper_tripped and self._helper_health == "":
                                self.watched_open.add(move)
                                if self.state.get("latch"):
                                    self._save_latch(self.state.get("latch_reason") or "motion in progress")
                        sock.sendall(f"OK {move}\n".encode())
                    else:
                        with self.lock:
                            token = uuid.uuid4().hex
                        reply = self._request({"op": "rest", "id": token}, timeout=6.5)
                        good = (isinstance(reply, dict) and reply.get("kind") == "rest" and
                                reply.get("confirmed") is True and reply.get("answer") == token)
                        if not good:
                            why = reply.get("why") if isinstance(reply, dict) else "no standstill proof"
                            self._set_latch("Standstill not confirmed: " + str(why or "no proof"))
                            sock.sendall(b"NO rest not confirmed\n")
                            return
                        with self.lock:
                            self.watched_open.discard(move)
                            if self.state.get("latch") and not self.stopped:
                                self._clear_latch()
                        sock.sendall(f"OK {move}\n".encode())
        except OSError:
            pass
        finally:
            try:
                sock.close()
            except OSError:
                pass
            if self.proc is proc and self.active() and not self.stopped:
                with self.lock:
                    open_now = bool(self.watched_open)
                if open_now:
                    self._helper_lost("the worker closed its supervisor connection")

    def _close_worker_link(self) -> None:
        s, self._worker_sock = self._worker_sock, None
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass

    # -- the run (worker thread) ---------------------------------------------------
    def accept(self, mode: str, name: str = OBJECT, page: Any = None) -> None:
        """Called when the request is accepted, so Stop works from the first moment."""
        self._place_open = mode == "air"                     # before the phase, so there is no gap
        self.stopped = self.touched = False
        self._stop_token = None
        self.page_id = page if isinstance(page, str) and 0 < len(page) <= 64 else None
        self.last_page = time.time()
        self.name = object_name(name)
        self.needs_preview = False
        self.weigh_result = None
        self.release_ok = False
        self.set(phase="starting", mode=mode, message="Starting", lines=[], name=self.name, target=None, air=None,
                 result=None, again=False, held=None, jaw_mm=None)

    def say(self, message: str) -> None:
        """What a step before the robot script does."""
        if not self.stopped:
            self.set(message=message)

    def fail(self, why: str) -> None:
        if not self.stopped:
            self.set(phase="failed", message=f"{why}. " + (
                "Check the arm for standstill" if self.touched or self.state.get("latch") else "Nothing moved") + self._unwatched())

    def bend(self) -> bool:
        """Take the elbow off its stop, if it rests there. True when the way is free for the real run."""
        return self.run("elbow", ELBOW)

    def _watch_page(self, proc: Optional[subprocess.Popen], mode: str) -> None:
        while not self.stopped and self.active():
            if self.last_page and time.time() - self.last_page > self.PAGE_S:
                with self.lock:
                    if (not self.stopped and not self._page_lost and self.active()
                            and time.time() - self.last_page > self.PAGE_S):
                        self._page_lost = True
                        self.log("[arm] browser sign of life lost")
                        threading.Thread(target=self.stop, args=("Browser closed or stopped answering.",),
                                         daemon=True).start()
                return
            time.sleep(.2)

    def run(self, mode: str, args: Optional[List[str]] = None) -> bool:
        if self.stopped:
            return False
        if self.state.get("latch"):
            self.fail("The previous Stop is not confirmed")
            return False
        if (mode in ("approach", "full") or
                (mode == "elbow" and self.state["mode"] != "marker")):
            if why := pickup_guard.refusal():
                self.fail(why)
                return False
        if mode == "weigh":
            from scripts.weigh_object import permitted
            if not permitted() or not args:
                self.fail("Supervised weighing disabled")
                return False
        if mode in ("approach", "full"):
            args = pickup_args(mode, self.name)
        self.set(message="Connecting the Stop button to the arm")
        threading.Thread(target=self._watch_page, args=(None, mode), daemon=True).start()
        code = None
        helper_epoch = self._helper_epoch
        try:
            self._start_helper()
            helper_epoch = self._helper_epoch
            a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            env = dict(os.environ, OPENARM_SUPERVISOR_FD=str(b.fileno()))
            with self.lock:
                if self.stopped:
                    a.close()
                    b.close()
                    return False
                self._worker_sock = a
                self.proc = subprocess.Popen(self.command(args or MODES[mode][1]), cwd=ROOT, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                             start_new_session=True, env=env, pass_fds=(b.fileno(),))
            b.close()
            proc = self.proc
            threading.Thread(target=self._bridge_worker, args=(a, proc, helper_epoch), daemon=True).start()
            threading.Thread(target=self._watch_page, args=(proc, mode), daemon=True).start()
            threading.Thread(target=self._watch_helper, args=(proc,), daemon=True).start()
            self.set(phase="checking", message="Checking the left elbow. The arm is not moving" if mode == "elbow"
                     else "Checking the weighing session. The arm is still" if mode == "weigh"
                     else "Checking the camera and planning the poses. The arm is not moving" if mode == "marker"
                     else "Checking, capturing and planning. The arm is not moving")
            for line in proc.stdout:
                self._line(line.rstrip())
            code = proc.wait()
        except Exception as e:  # noqa: BLE001
            self.set(message=str(e))
        finally:
            moved = self.state["raised"]
            if self.proc is not None and self.proc.poll() is None:      # Studio is closing: do not leave it running
                self.stop("Studio was closed")
            if self.stopped:
                pass                                          # stop() writes the result
            elif code == 0 and mode == "air":
                result = self.state.get("result")
                if result in ("within_tolerance", "miss") and self.state.get("latch"):
                    self._verify_rest(timeout=6.5)
                if result in ("within_tolerance", "miss") and not self.state.get("latch"):
                    text = ("Six readings within 10 mm." if result == "within_tolerance" else
                            "Measurement outside 10 mm. Check failed.")
                    self.set(phase="done" if result == "within_tolerance" else "failed", raised=False,
                             air=None, message=text + " Hanging confirmed. Do not move the desk until "
                             "the robot software is stopped. Pickup remains locked.")
                elif result in ("within_tolerance", "miss"):
                    code = 1
                    self.set(phase="failed", message="Stop was not confirmed. Do not move the desk, check the arm"
                             + self._unwatched())
                else:
                    code = 1
                    self.fail("Incomplete observation. Do not move the desk while the motors are on")
            elif code == 0 and mode == "air_down":
                result = self.state.get("result")
                if result in DOWN and self.state.get("latch"):
                    self._verify_rest(timeout=6.5)
                if result in DOWN and not self.state.get("latch"):
                    self.set(phase="done", raised=False, air=None, message=DOWN[result] + ". Hanging confirmed from the "
                             "live joints. Do not move the desk until the robot software is stopped")
                elif result in DOWN:
                    code = 1
                    self.set(phase="failed", message="Stop was not confirmed. Do not move the desk, check the arm"
                             + self._unwatched())
                else:
                    code = 1
                    self.fail("The way down did not finish. Do not move the desk while the motors are on")
            elif code == 0 and mode == "air_open":
                result, jaw = self.state.get("result"), self.state.get("jaw_mm")
                if result in OPEN and self.state.get("latch"):
                    self._verify_rest(timeout=6.5)
                if result in OPEN and jaw is not None and 84 <= jaw <= 88 and not self.state.get("latch"):
                    self.set(phase="done", air=None, message=f"{OPEN[result]}: {jaw:.1f} mm, read from the live joint. Both "
                             "arms hang. Leave the robot software on and go on with First approach in the air. Do not move "
                             "the desk until the robot software is stopped")
                elif result in OPEN and self.state.get("latch"):
                    code = 1
                    self.set(phase="failed", message="Stop was not confirmed. Do not move the desk, check the arm"
                             + self._unwatched())
                else:
                    code = 1
                    self.fail("The left jaw is not confirmed open. Do not move the desk while the motors are on")
            elif code == 0 and mode == "elbow":
                self.set(phase="starting", message="The elbow is inside its usable range")
            elif code == 0:
                if self.state.get("latch") and not self._verify_rest(timeout=6.5):
                    code = 1
                    self._set_latch("Standstill at the end of the run was not confirmed")
                    self.set(phase="failed", message="Stop was not confirmed at the end of the run. Check the arm "
                                                     "and keep clear")
                if code == 0:
                    self.set(phase="done", message={
                        "weigh": next((x.strip() for x in reversed(self.state["lines"]) if "RESULT: " in x), "No result"),
                        "marker": next((x.strip() for x in reversed(self.state["lines"]) if "RESULT: " in x), "No result")
                        + " Take the block away, then lower the arm.",
                        "approach": f"The arm is holding above the {self.name}", "lower": "The arm is down",
                        "full": f"The script reports the {self.name} is picked up. Check it by eye"}[mode] if moved or mode == "lower"
                        else "Finished without motion")
                    if mode == "lower":
                        self.set(raised=False)
            else:
                last = next((x for x in reversed(self.state["lines"]) if re.search(r"STOP|REFUS|FAIL", x)), "")
                base = last.strip() or self.state["message"] if code is None else last.strip() or f"The robot script ended with code {code}"
                if self.touched or self.state.get("latch") or self.state["raised"]:
                    self.stopped = False
                    r = self.stop(base)
                    if r["ok"]:
                        self.stopped = True
                        self.set(phase="failed", message=base + ". The arm is standing still. Check the arm before moving"
                                 + self._unwatched(),
                                 raised=moved or self.state["raised"])
                    else:
                        self.set(phase="failed", message="STOP WAS NOT CONFIRMED. " + base +
                                 ". Use the arm's power switch only if safe, and keep clear" + self._unwatched())
                elif never_left(self.state["lines"]):
                    self.set(phase="failed", raised=False, message=f"The arm did not move and still hangs. "
                                                                   f"{refusal(self.state['lines'])}")
                elif not moved and refusal(self.state["lines"]):
                    self.set(phase="failed", message=f"The arm did not leave its place. {refusal(self.state['lines'])}")
                else:
                    self.set(phase="failed", message=base)
            self._close(keep_helper=bool(self.state.get("latch")))
        return code == 0 and not self.stopped

    def _watch_helper(self, proc: subprocess.Popen) -> None:
        """While the run is active, notice a helper that exits without a closing message."""
        while self.proc is proc and proc.poll() is None and self.active():
            if self.helper is None or self.helper.poll() is not None:
                self._helper_lost("the Stop helper exited")
                return
            time.sleep(.1)

    def _line(self, line: str) -> None:
        if self.state["mode"] in AIR_MODES:
            if self.stopped:
                return
            if line == "AIR_RAISED":
                self.set(raised=True)
                return
            if line.startswith("AIR "):
                request = json.loads(line[4:])
                if request["stage"] == "home":               # the worker asks this only after the readings agreed
                    self._place_open = False
                self.set(phase="waiting_go", message=request["text"], air=request)
                return
            if line.startswith("AIR_JAW "):
                self.set(jaw_mm=float(line.split()[1]))
                return
            if line.startswith("AIR_END "):
                self.set(result=line.split()[-1])
                return
            # No legacy free-text GO in this worker.
            self.log(f"[arm] {line}")
            self.set(lines=(self.state["lines"] + [line])[-300:])
            return
        if self.state["mode"] == "weigh" and line.startswith("WEIGH_RESULT "):
            self.weigh_result = json.loads(line.split(" ", 1)[1])
            return
        if self.state["mode"] == "weigh" and line.strip() == "RELEASE_OK":
            self.release_ok = True
        if line.startswith("STUDIO_TARGET "):
            target = json.loads(line.split(" ", 1)[1])
            if target["name"] != self.name or not re.fullmatch(r"[0-9]{8}_[0-9]{6}", target["token"]):
                raise ValueError("Invalid target confirmation")
            self.set(target=target, held=None)
            return
        if line.startswith("STUDIO_HELD "):
            from pipeline.pick_target import valid_held
            rec = json.loads(line.split(" ", 1)[1])
            target = self.state.get("target")
            if target is None or target.get("token") != rec.get("token") or not valid_held(rec, target, self.name):
                raise ValueError("Held object record does not match the confirmed target")
            self.set(held=rec)
            self.log(f"[arm] confirmed object measured: {rec['size_m']} in the grasp frame")
            return
        self.log(f"[arm] {line}")
        self.state["lines"] = (self.state["lines"] + [line])[-300:]
        self.bump()
        marker = self.state["mode"] in ("marker", "weigh") and "elbow" not in line
        if "Type GO and press Enter" in line and (self.state["phase"] == "checking" or marker):
            self.asks += 1
            ask, p, wait = self.asks, self.proc, BLOCK_S if marker else GO_S
            again = AGAIN in line
            line = line.replace(f" {AGAIN}", "")
            self.set(phase="waiting_go", again=again, message="First the left elbow bends about 4°, off its stop. It moves when you "
                     "press GO" if "elbow" in line else line.replace(" Type GO and press Enter.", " Press GO when ready.")
                     if marker else f"Check the {self.name} outlined in yellow. Press GO to move the arm")
            t = threading.Timer(wait, lambda: p is self.proc and ask == self.asks and self.state["phase"] == "waiting_go"
                                and self.stop(f"No GO in {wait // 60} minutes. " + (
                                    "The arm is still until Stop is confirmed" if self.state["raised"] else "Nothing moved")))
            t.daemon = True
            t.start()

    def _answer_air(self, answer):
        from pipeline.air_observation import MOTION, valid_go, valid_place, valid_readings
        request = self.state.get("air")
        if not request or not isinstance(answer, dict) or answer.get("token") != request["token"]:
            return "expired observation step"
        stage, data = request["stage"], answer.get("data")
        moving = stage in MOTION
        if moving:
            if not valid_go(stage, data):
                return ("confirm that the left gripper is empty, then press GO" if stage == "open" else
                        "confirm that nothing sticks out of the left hand, then press GO" if stage in ("home", "lower") else
                        "explicit GO required for this leg")
        elif stage == "desk":
            if not isinstance(data, dict) or set(data) != {"low_before_power"} or data["low_before_power"] is not True:
                return "confirm that the desk was lowered before the motors were switched on"
        elif stage == "place":
            if not valid_place(data):
                return "enter both tape readings in mm and confirm they were taken before the robot software was started"
        elif stage not in ("read_home", "read_approach") or not valid_readings(data):
            return "enter all three ruler readings in mm"
        if moving:
            self._set_latch("motion in progress")
        self.touched |= moving
        self.set(phase="moving" if moving else "checking", raised=self.state["raised"] or (moving and stage != "open"), air=None,
                 message="The left gripper opens slowly, about 11 seconds. Both arms stay hanging" if stage == "open" else
                 "Checking the desk and joints before moving" if moving else
                 "Checking the whole path, this can take a minute or two. The arm is not moving" if stage == "place" else
                 "Checking the measurement")
        try:
            self.proc.stdin.write(json.dumps({"token": request["token"], "data": data}, allow_nan=False) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            return f"the arm script is gone: {exc}"
        return None

    def _unwatched(self) -> str:
        """What a raised arm needs. The live desk check ends with the arm script, so the air check says that as well."""
        if self.state["mode"] == "air_open" and self.touched and not self.state["raised"]:
            return JAW_LEFT
        if not self.state["raised"]:
            return ""
        return UNWATCHED if self.state["mode"] in AIR_MODES else f". {FALLS}"

    def _verify_rest(self, timeout: float = 5.0) -> bool:
        if not self._helper_alive():
            return False
        token = uuid.uuid4().hex
        reply = self._request({"op": "rest", "id": token}, timeout=timeout)
        if (isinstance(reply, dict) and reply.get("kind") == "rest" and
                reply.get("confirmed") is True and reply.get("answer") == token):
            with self.lock:
                self._clear_latch()
            return True
        return False

    def go(self, grip: Any = None, again: bool = False, target: str = "", *, air: Any = None) -> Optional[str]:
        """``grip``: force per finger in newton from the slider. Sent only with the GO that closes the gripper.
        ``again``: hold the block once more instead of going on, only where the script offers it."""
        if self.state.get("latch") and self.state["phase"] == "waiting_go":
            if not self._verify_rest():
                return "the previous motion is not proven still"
        with self.lock:
            if self.state.get("latch"):
                return "the previous Stop is not confirmed"
            if self.state["phase"] != "waiting_go" or self.proc is None:
                return "the arm script is not waiting for GO"
            if self.needs_preview and (not self.state.get("target") or target != self.state["target"]["token"]):
                return f"Confirm the highlighted {self.name} before GO"
            if again and not self.state["again"]:
                return "the block cannot be held again at this step"
            bad = next((r["fix"] for r in self.checks() if not r["ok"]), None)
            if bad:
                return bad
            if self.state["mode"] in AIR_MODES:
                from pipeline.air_observation import MOTION
                stage = (self.state.get("air") or {}).get("stage")
                if stage in MOTION and not self._helper_alive():
                    return "the Stop button lost its connection to the arm. Press Stop, then start again"
                return self._answer_air(air)
            if air is not None:
                return "observation is not active"
            if not self._helper_alive():
                return "the Stop button lost its connection to the arm. Press Stop, then start again"
            close = "The gripper closes" in self.state["message"] and type(grip) in (int, float) and 0 < grip < 100
            elbow = any("elbow will bend" in x for x in self.state["lines"][-3:])
            if self.state["mode"] == "full" and not elbow and self.on_touch is not None:
                # Persist the safe recovery state before any pickup GO: a crash or restart still
                # leaves a separately confirmed, supported unload; no automatic opening.
                try:
                    self.on_touch("full")
                except Exception as exc:  # noqa: BLE001
                    return f"cannot save the safe recovery state: {exc}"
            self.touched = True
            self._set_latch("motion in progress")
            self.state.update(phase="moving", raised=self.state["raised"] or not elbow, message=(
                "The left elbow is bending" if elbow else "One moment" if again else "The arm is moving"))
            try:
                self.proc.stdin.write("AGAIN\n" if again else f"GO {grip:.0f}\n" if close else "GO\n")
                self.proc.stdin.flush()
            except (OSError, ValueError) as exc:
                self.state.update(phase="failed", message=f"Could not send GO: {exc}")
                return str(exc)
        self.bump()
        return None

    # -- stop --------------------------------------------------------------------------
    def _ask_stop(self) -> Optional[Dict[str, Any]]:
        token = self._stop_token or uuid.uuid4().hex
        if not self._helper_alive():
            try:
                self._start_helper()
            except RuntimeError:
                return None
        if not self._helper_alive():
            return None
        return self._request({"op": "stop", "id": token, "goals": sorted(self.watched_open)}, timeout=self.STOP_S)

    def stop(self, why: str = "Stopped") -> Dict[str, Any]:
        """First end the script, so it cannot send a new move, then cancel and wait for proof of standstill."""
        token = uuid.uuid4().hex
        with self.lock:
            if not self.active() and not self.state.get("latch"):
                return {"ok": True, "idle": True, "confirmed": True}
            was = self.state["phase"]
            had_latch = bool(self.state.get("latch"))
            p = self.proc
            helper_ok = self._helper_alive()
            self.stopped = True
            self._stop_inflight += 1
            self._stop_token = token
            if was != "stopping":
                self.state.update(phase="stopping", air=None, message="Stopping. Waiting for proof that the arm is still")
            self._set_latch("Stop requested")
        self.set(phase="stopping", message="Stopping. Waiting for proof that the arm is still")
        if p is not None and helper_ok:
            for pid in descendants(p.pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        elif p is not None:
            self._close_worker_link()                        # the worker cancels its own goal, then is ended
        try:
            r = self._ask_stop()
        finally:
            with self.lock:
                self._stop_inflight = max(0, self._stop_inflight - 1)
        confirmed = (isinstance(r, dict) and r.get("kind") == "stop" and r.get("confirmed") is True and
                     r.get("answer") == token)
        if not confirmed:
            with self.lock:
                if self._helper_tripped and self._helper_proven and not self.state.get("latch"):
                    confirmed = True
        if confirmed:
            ended = r.get("ended") if isinstance(r.get("ended"), dict) else {}
            with self.lock:
                self.watched_open.difference_update(ended.keys())
                self._clear_latch()
                self.state.update(phase="stopped", message=(why if why != "Stopped" and why.startswith("Stopped") else (
                    "Stopped. The arm holds its position and is standing still. Keep the arm power and the robot software "
                    "on"
                    if self.touched or self.state["raised"] or had_latch else "Stopped. Nothing had moved"))
                    + self._unwatched())
            self._discard_helper()
        else:
            with self.lock:
                self._set_latch("Stop not confirmed")
                if was == "moving" or self.state.get("raised"):
                    self.state.update(phase="failed", message="STOP WAS NOT CONFIRMED. Check the arm and keep clear. "
                                                              "Press Stop again, or press Stop robot only if both arms hang"
                                                              + self._unwatched())
                else:
                    self.state.update(phase="failed", message="Stop was not confirmed. Nothing new can start. Press "
                                                              "Stop again, or stop the robot software if both arms hang")
        self.log(f"[arm] stop: {r}")
        if not helper_ok and p is not None and p.poll() is None:
            end = time.time() + 2.5
            while time.time() < end and p.poll() is None:
                time.sleep(.05)
            for pid in descendants(p.pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        return {"ok": bool(confirmed), "answer": r, "confirmed": bool(confirmed)}

    def _close(self, keep_helper: bool = False) -> None:
        t = time.time()
        while self.stopped and self.state["phase"] == "stopping" and time.time() - t < 8:
            time.sleep(0.05)
        self._close_worker_link()
        h, self.helper, self.proc = self.helper, None, None
        if keep_helper:
            self.helper = h
            self.bump()
            return
        self._discard_helper()
        self.bump()
