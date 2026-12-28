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
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from pipeline import pickup_guard
from pipeline.pick_target import object_name

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "studio" / "robot.zsh"
OBJECT = "remote control"
FRESH_S = 600           # a passed live dry run is good for 10 minutes
GO_S = 120              # an unanswered GO question ends the run without motion
BLOCK_S = 900           # the same while measuring: the block has to be fetched and put in by hand
AGAIN = "To hold the block again first, type AGAIN."      # as pipeline/marker_calib.py writes it; the page has a button
NOT_HELD = "The robot software is off, so no motor holds the arm and there is nothing to lower."
CONFIRM = ("clear", "beside", "power")
def pickup_args(mode: str, name: str) -> List[str]:
    name = object_name(name)
    return ["scripts/auto_session.py", "--studio-pick", "--instruction", f"pick up the {name}",
            "--prompt", f"{name}.", "--llm", "none", "--speed", "0.05",
            *(["--stop-at", "pregrasp"] if mode == "approach" else [])]


ELBOW = ["scripts/bend_elbow.py"]
MODES = {
    "air": ("First approach in the air", ["scripts/observe_in_air.py"]),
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
    def __init__(self, log: Callable[[str], None], bump: Callable[[], None],
                 checks: Callable[[], List[Dict[str, Any]]] = hardware,
                 command: Callable[[List[str]], List[str]] = lambda a: [str(RUNNER), *a],
                 on_touch: Optional[Callable[[str], None]] = None) -> None:
        self.log, self.bump, self.checks, self.command = log, bump, checks, command
        self.on_touch = on_touch
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.helper: Optional[subprocess.Popen] = None
        self.answers: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.state = {"phase": "idle", "mode": None, "message": "", "lines": [], "raised": False, "again": False}
        self.stopped = self.touched = False                  # touched: a move was started in this run
        self.name = OBJECT
        self.needs_preview = False
        self.asks = 0
        self.release_ok = False
        self._hw: Any = (0.0, [])

    def active(self) -> bool:
        return self.state["phase"] in ("starting", "checking", "waiting_go", "moving", "stopping")

    def set(self, **kw: Any) -> None:
        self.state.update(kw)
        self.bump()

    def requirements(self, run: Dict[str, Any], mode: str = "full") -> List[Dict[str, Any]]:
        if time.time() - self._hw[0] > 1.5:
            self._hw = (time.time(), self.checks())
        if mode in ("lower", "marker", "weigh", "air"):
            return self._hw[1]
        rows = self._hw[1] + [dry_run_ok(run, name=self.name)]
        if why := pickup_guard.refusal():
            rows.append({"ok": False, "text": "Left fingertip height verified", "fix": why})
        return rows

    def refusal(self, mode: Any, confirm: Any, run: Dict[str, Any]) -> Optional[str]:
        if mode not in MODES:
            return "unknown mode"
        if mode in ("approach", "full") and (why := pickup_guard.refusal()):
            return why
        if self.active():
            return "a real run is already active"
        if not isinstance(confirm, dict) or not all(confirm.get(k) is True for k in CONFIRM):
            return "confirm all three safety points first"
        self._hw = (0.0, [])                                 # look again, not at the cached answer
        rows = self.requirements(run, mode)
        if mode in ("lower", "weigh", "air") and any(r.get("auto") and not r["ok"] for r in rows):
            return NOT_HELD
        return next((r["fix"] for r in rows if not r["ok"] and not r.get("auto")), None)

    # -- the run (worker thread) ---------------------------------------------------
    def _start_helper(self) -> None:
        self.helper = subprocess.Popen(self.command(["studio/stop_helper.py"]), cwd=ROOT, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                       start_new_session=True)
        h, q = self.helper, queue.Queue()
        self.answers = q

        def pump() -> None:
            for line in h.stdout:
                try:
                    q.put(json.loads(line))
                except ValueError:
                    pass

        threading.Thread(target=pump, daemon=True).start()
        try:
            ready = q.get(timeout=20).get("ready", [])
        except queue.Empty:
            ready = []
        if not any("left_joint_trajectory" in a for a in ready):
            raise RuntimeError("the Stop button cannot reach the left arm controller, so nothing was started")

    def accept(self, mode: str, name: str = OBJECT) -> None:
        """Called when the request is accepted, so Stop works from the first moment."""
        self.stopped = self.touched = False
        self.name = object_name(name)
        self.needs_preview = False
        self.weigh_result = None
        self.release_ok = False
        self.set(phase="starting", mode=mode, message="Starting", lines=[], name=self.name, target=None, air=None,
                 result=None, again=False, held=None)

    def say(self, message: str) -> None:
        """What a step before the robot script does."""
        if not self.stopped:
            self.set(message=message)

    def fail(self, why: str) -> None:
        if not self.stopped:
            self.set(phase="failed", message=f"{why}. " + (
                "The arm holds where it is" if self.touched else "Nothing moved"))

    def bend(self) -> bool:
        """Take the elbow off its stop, if it rests there. True when the way is free for the real run."""
        return self.run("elbow", ELBOW)

    def run(self, mode: str, args: Optional[List[str]] = None) -> bool:
        if self.stopped:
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
        code = None
        try:
            self._start_helper()
            with self.lock:
                if self.stopped:
                    return False
                cmd = self.command(args or MODES[mode][1])
                self.needs_preview = "--studio-pick" in cmd
                self.proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                             start_new_session=True)
            if mode in ("air", "weigh"):
                self._watch_stop(self.proc, self.helper)
            self.set(phase="checking", message="Checking the left elbow. The arm is not moving" if mode == "elbow"
                     else "Checking the weighing session. The arm is still" if mode == "weigh"
                     else "Checking the camera and planning the poses. The arm is not moving" if mode == "marker"
                     else "Checking, capturing and planning. The arm is not moving")
            for line in self.proc.stdout:
                self._line(line.rstrip())
            code = self.proc.wait()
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
                if result in ("within_tolerance", "miss"):
                    text = ("Six readings within 10 mm." if result == "within_tolerance" else
                            "Measurement outside 10 mm. Check failed.")
                    self.set(phase="done" if result == "within_tolerance" else "failed", raised=False,
                             air=None, message=text + " Hanging confirmed. Pickup remains locked.")
                else:
                    code = 1
                    self.fail("Incomplete observation. Keep the desk low")
            elif code == 0 and mode == "elbow":
                self.set(phase="starting", message="The elbow is inside its usable range")
            elif code == 0:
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
                self.set(phase="failed", message=last.strip() or self.state["message"] if code is None
                         else last.strip() or f"The robot script ended with code {code}")
                if self.proc is not None:
                    self._ask_stop()                          # nothing may keep moving after a failed run
                if never_left(self.state["lines"]):
                    self.set(raised=False, message=f"The arm did not move and still hangs. {refusal(self.state['lines'])}")
                elif not moved and refusal(self.state["lines"]):
                    self.set(message=f"The arm did not leave its place. {refusal(self.state['lines'])}")
            self._close()
        return code == 0 and not self.stopped

    def _watch_stop(self, proc, helper):
        def watch():
            while proc is self.proc and proc.poll() is None and not self.stopped:
                if helper is None or helper.poll() is not None:
                    self.stop("Lost Stop connection. Check the arm and keep the desk low")
                    break
                time.sleep(.1)
        threading.Thread(target=watch, daemon=True).start()

    def _line(self, line: str) -> None:
        if self.state["mode"] == "air":
            if self.stopped:
                return
            if line.startswith("AIR "):
                request = json.loads(line[4:])
                self.set(phase="waiting_go", message=request["text"], air=request)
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
                                    "The arm holds its position" if self.state["raised"] else "Nothing moved")))
            t.daemon = True
            t.start()

    def _answer_air(self, answer):
        from pipeline.air_observation import MOTION, valid_readings
        request = self.state.get("air")
        if not request or not isinstance(answer, dict) or answer.get("token") != request["token"]:
            return "expired observation step"
        stage, data = request["stage"], answer.get("data")
        moving = stage in MOTION
        if moving:
            if not isinstance(data, dict) or set(data) != {"go"} or data["go"] is not True:
                return "explicit GO required for this leg"
        elif stage == "desk":
            if not isinstance(data, dict) or set(data) != {"lowered"} or data["lowered"] is not True:
                return "confirm the lowered desk first"
        elif stage not in ("read_home", "read_approach") or not valid_readings(data):
            return "enter all three ruler readings in mm"
        self.touched |= moving
        self.set(phase="moving" if moving else "checking", raised=self.state["raised"] or moving, air=None,
                 message="Checking the desk and joints before moving" if moving else "Checking the measurement")
        self.proc.stdin.write(json.dumps({"token": request["token"], "data": data}, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        return None

    def go(self, grip: Any = None, again: bool = False, target: str = "", *, air: Any = None) -> Optional[str]:
        """``grip``: force per finger in newton from the slider. Sent only with the GO that closes the gripper.
        ``again``: hold the block once more instead of going on, only where the script offers it."""
        with self.lock:
            if self.state["phase"] != "waiting_go" or self.proc is None:
                return "the arm script is not waiting for GO"
            if self.needs_preview and (not self.state.get("target") or target != self.state["target"]["token"]):
                return f"Confirm the highlighted {self.name} before GO"
            if again and not self.state["again"]:
                return "the block cannot be held again at this step"
            bad = next((r["fix"] for r in self.checks() if not r["ok"]), None)
            if bad:
                return bad
            if self.helper is None or self.helper.poll() is not None:
                return "the Stop button lost its connection to the arm. Start again"
            if self.state["mode"] == "air":
                return self._answer_air(air)
            if air is not None:
                return "observation is not active"
            close = self.state["mode"] == "marker" and "The gripper closes" in self.state["message"] and type(grip) in (int, float) and 0 < grip < 100
            elbow = any("elbow will bend" in x for x in self.state["lines"][-3:])
            if self.state["mode"] == "full" and not elbow and self.on_touch is not None:
                # Persist the safe recovery state before any pickup GO: a crash or restart still
                # leaves a separately confirmed, supported unload; no automatic opening.
                try:
                    self.on_touch("full")
                except Exception as exc:  # noqa: BLE001
                    return f"cannot save the safe recovery state: {exc}"
            self.touched = True                              # all of this before the answer: the next question can come at once
            self.state.update(phase="moving", raised=self.state["raised"] or not elbow, message=(
                "The left elbow is bending" if elbow else "One moment" if again else "The arm is moving"))
            self.proc.stdin.write("AGAIN\n" if again else f"GO {grip:.0f}\n" if close else "GO\n")
            self.proc.stdin.flush()
        self.bump()
        return None

    # -- stop --------------------------------------------------------------------------
    def _ask_stop(self) -> Optional[Dict[str, Any]]:
        h = self.helper
        if h is None or h.poll() is not None:
            return None
        try:
            h.stdin.write("stop\n")
            h.stdin.flush()
            return self.answers.get(timeout=6)
        except (OSError, ValueError, queue.Empty):
            return None

    def stop(self, why: str = "Stopped") -> Dict[str, Any]:
        """First end the script, so it cannot send a new move, then cancel the move the arm already has."""
        with self.lock:
            if not self.active() or self.stopped:
                return {"ok": True, "idle": True}
            self.stopped, was, p = True, self.state["phase"], self.proc
            self.state.update(phase="stopping", air=None)
            if p is not None:
                for pid in descendants(p.pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        self.set(phase="stopping", message="Stopping")
        r = self._ask_stop()
        left = r is not None and any("left_joint_trajectory" in a for a in r["answered"])
        if was != "moving":
            self.set(phase="stopped", message=why if why != "Stopped" else
                     "Stopped. The arm holds its position" if self.touched else "Stopped. Nothing had moved")
        elif left:
            self.set(phase="stopped", message="Stopped. The arm holds its position. Keep its power and bring-up on")
        else:
            self.set(phase="failed", message="STOP WAS NOT CONFIRMED. Use the arm's power switch and support the arm")
        self.log(f"[arm] stop: {r}")
        return {"ok": was != "moving" or left, "answer": r}

    def _close(self) -> None:
        t = time.time()
        while self.stopped and self.state["phase"] == "stopping" and time.time() - t < 8:
            time.sleep(0.05)
        h, self.helper, self.proc = self.helper, None, None
        if h is not None and h.poll() is None:
            try:                                              # it only cancels moves; rclpy swallows SIGTERM while it
                h.stdin.close()                               # reads stdin, so end its input first
                h.wait(3)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(h.pid, signal.SIGKILL)
                    h.wait(3)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
        self.bump()
