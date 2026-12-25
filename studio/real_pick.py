"""The one real-motion path of the Studio: a supervised run of the robot's existing scripts.

It adds no motion code. ``scripts/auto_session.py`` does the preflight, a new capture, the table check, the plan and
the guarded motion at 5 % speed; ``scripts/fold_arm.py`` lowers the arm. Both wait for a typed GO before the first
move. Only the operator's GO button sends that word, and only while the script is asking for it.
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

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "studio" / "robot.zsh"
OBJECT = "remote control"
FRESH_S = 600           # a passed live dry run is good for 10 minutes
GO_S = 120              # an unanswered GO question ends the run without motion
CONFIRM = ("clear", "beside", "power")
AUTO = ["scripts/auto_session.py", "--instruction", f"pick up the {OBJECT}", "--prompt", f"{OBJECT}.",
        "--llm", "none", "--speed", "0.05"]
MODES = {
    "approach": ("Approach only", [*AUTO, "--stop-at", "pregrasp"]),
    "full": ("Full pickup", AUTO),
    "lower": ("Lower the arm", ["scripts/fold_arm.py", "--speed", "0.05"]),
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
        return "The USB-CAN adapters dropped off after the bring-up started. Check their USB cable, then press Enter " \
               "in the bring-up terminal and start it again."
    return "One CAN bus is down." if any(up) else \
        "Both adapters are found. Switch on the arm power, then start the bring-up below: it switches the buses on."


def hardware() -> List[Dict[str, Any]]:
    """What must be true before a real run. Read-only: nothing is sent on CAN or ROS."""
    c = [can_up("can0"), can_up("can1")]
    ctl = process_count(r"^\S*ros2_control_node$")
    plan, talk = planners(), False
    if all(c) and ctl == 1:                                  # the bring-up polls the motors at 100 Hz, so replies count up
        a = can_packets()
        time.sleep(0.15)
        talk = all(y > x >= 0 for x, y in zip(a, can_packets()))
    return [
        {"ok": all(c), "text": "Arm connected (CAN buses up)",
         "fix": can_fix(c, ctl > 0)},
        {"ok": ctl == 1 and plan == 1, "text": "Robot software running (one bring-up)",
         "fix": "Run zsh scripts/openarm_pick.zsh in a terminal and leave it open." if not ctl
         else "Parts of an earlier bring-up are still running. Support raised arms, run zsh scripts/teardown.sh, then "
              "start one bring-up." if ctl > 1 or plan > 1 else "MoveIt is not running. Restart the bring-up."},
        {"ok": talk, "text": "Motors of both arms are answering",
         "fix": "No replies from the motors. Without them the joint positions are frozen, old values. Check the arm power, "
                "then restart the bring-up."},
    ]


def dry_run_ok(run: Dict[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
    """A live dry run of the remote, every stage passed, in the last 10 minutes."""
    now = time.time() if now is None else now
    age = now - (run.get("finished") or 0)
    ok = (run.get("source") == "live" and OBJECT in str(run.get("prompt", "")).lower() and 0 <= age <= FRESH_S
          and all(s["status"] == "done" for s in run["stages"].values()))
    return {"ok": bool(ok), "text": "Live dry run of the remote passed, less than 10 minutes ago",
            "fix": "Press Run live with 'remote control' and wait until every stage is green."}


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
                    "planned from there. If the arm hangs: stop the bring-up, turn that joint back by hand, start again")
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
                 command: Callable[[List[str]], List[str]] = lambda a: [str(RUNNER), *a]) -> None:
        self.log, self.bump, self.checks, self.command = log, bump, checks, command
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.helper: Optional[subprocess.Popen] = None
        self.answers: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.state = {"phase": "idle", "mode": None, "message": "", "lines": [], "raised": False}
        self.stopped = False
        self._hw: Any = (0.0, [])

    def active(self) -> bool:
        return self.state["phase"] in ("starting", "checking", "waiting_go", "moving", "stopping")

    def set(self, **kw: Any) -> None:
        self.state.update(kw)
        self.bump()

    def requirements(self, run: Dict[str, Any], mode: str = "full") -> List[Dict[str, Any]]:
        if time.time() - self._hw[0] > 1.5:
            self._hw = (time.time(), self.checks())
        return self._hw[1] + ([] if mode == "lower" else [dry_run_ok(run)])

    def refusal(self, mode: Any, confirm: Any, run: Dict[str, Any]) -> Optional[str]:
        if mode not in MODES:
            return "unknown mode"
        if self.active():
            return "a real run is already active"
        if not isinstance(confirm, dict) or not all(confirm.get(k) is True for k in CONFIRM):
            return "confirm all three safety points first"
        self._hw = (0.0, [])                                 # look again, not at the cached answer
        return next((r["fix"] for r in self.requirements(run, mode) if not r["ok"]), None)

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

    def accept(self, mode: str) -> None:
        """Called when the request is accepted, so Stop works from the first moment."""
        self.stopped = False
        self.set(phase="starting", mode=mode, message="Freeing the camera and GPU", lines=[])

    def run(self, mode: str) -> None:
        if self.stopped:
            return
        self.set(message="Connecting the Stop button to the arm")
        code = None
        try:
            self._start_helper()
            with self.lock:
                if self.stopped:
                    return
                self.proc = subprocess.Popen(self.command(MODES[mode][1]), cwd=ROOT, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                             start_new_session=True)
            self.set(phase="checking", message="Checking, capturing and planning. The arm is not moving")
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
            elif code == 0:
                self.set(phase="done", message={
                    "approach": "The arm is holding above the remote", "lower": "The arm is down",
                    "full": "The script reports the remote is picked up. Check it by eye"}[mode] if moved or mode == "lower"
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
                    self.set(message=f"Nothing moved. {refusal(self.state['lines'])}")
            self._close()

    def _line(self, line: str) -> None:
        self.log(f"[arm] {line}")
        self.state["lines"] = (self.state["lines"] + [line])[-300:]
        self.bump()
        if "Type GO and press Enter" in line and self.state["phase"] == "checking":
            self.set(phase="waiting_go", message="Ready. The arm moves when you press GO")
            p = self.proc
            t = threading.Timer(GO_S, lambda: p is self.proc and self.state["phase"] == "waiting_go" and self.stop(
                "No GO in 2 minutes. Nothing moved"))
            t.daemon = True
            t.start()

    def go(self) -> Optional[str]:
        with self.lock:
            if self.state["phase"] != "waiting_go" or self.proc is None:
                return "the arm script is not waiting for GO"
            bad = next((r["fix"] for r in self.checks() if not r["ok"]), None)
            if bad:
                return bad
            if self.helper is None or self.helper.poll() is not None:
                return "the Stop button lost its connection to the arm. Start again"
            self.state["phase"] = "moving"
            self.proc.stdin.write("GO\n")
            self.proc.stdin.flush()
        self.set(message="The arm is moving", raised=True)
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
            self.set(phase="stopped", message=why if why != "Stopped" else "Stopped. Nothing had moved")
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
