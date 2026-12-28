"""Start and stop the robot software (``scripts/openarm_pick.zsh``) from the page.

It runs as its own background unit, not as a child of the Studio: if the Studio restarts or crashes, the motors
keep holding. A bring-up that was started in a terminal is recognised and used as it is. Starting switches the
motors on where they are. Stopping makes both arms go limp, so it is refused while an arm is raised or a robot
job runs. ``off_sent`` is true only after a stop in which the controller reported that it sent the switch-off command to
both arms. Ended software alone proves nothing, and no software here can see whether the arm power is off.
"""
from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from pipeline import arm_release

ROOT = Path(__file__).resolve().parents[1]
UNIT = "openarm-robot"
LOG = ROOT / "outputs" / "studio" / "robot.log"
READY = "Controllers + MoveIt ready."
START_S = 130                   # the script itself gives up after 90 s
SCRIPT = re.compile(r"^\S*zsh (?:-\S+ )*(?:\S*/)?openarm_pick\.zsh( |$)")
CALIBRATION = re.compile(r"^\S*python\S* (?:-\S+ )*(?:\S*/|pipeline\.)?(calibrate_zero_soft|zero_gui|motor_move)(\.py)?( |$)")
NOISE = re.compile(r"overrun|Overrun|^\s*$")


def sh(*cmd: str, timeout: float = 10) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def unit_active() -> bool:
    try:
        return sh("systemctl", "--user", "is-active", UNIT).stdout.strip() in ("active", "activating", "deactivating")
    except (OSError, subprocess.TimeoutExpired):
        return False


def log_lines(n: int = 60) -> List[str]:
    try:
        with LOG.open("rb") as f:
            f.seek(max(0, LOG.stat().st_size - 40000))
            text = f.read().decode(errors="replace")
    except OSError:
        return []
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return [x[:300] for x in text.splitlines() if not NOISE.search(x)][-n:]


def is_ready() -> bool:
    try:
        return READY in LOG.read_text(errors="replace")[:400000]
    except OSError:
        return False


class Robot:
    """State: off, starting, on, stopping. ``where`` says who started it: studio or terminal."""

    def __init__(self, log: Callable[[str], None] = print, bump: Callable[[], None] = lambda: None) -> None:
        self.log, self.bump = log, bump
        self.lock = threading.Lock()
        self.stopping = False
        self.note = ""
        self.ready = False
        self.off_sent = False                                # the last stop proved that the switch-off command was sent
        self.expected = False                                # our unit was seen running
        self._seen: Any = (0.0, {})

    def status(self, fresh: bool = False) -> Dict[str, Any]:
        if fresh or time.time() - self._seen[0] > 1.0:
            mine = unit_active()
            stack = bool(arm_release.processes(arm_release.STACK))
            self.ready = mine and (self.ready or is_ready())
            if self.expected and not mine and not self.stopping:
                self.note = f"It ended by itself: {self.why()}"
            self.expected = mine
            self.off_sent = self.off_sent and not (mine or stack)
            state = ("stopping" if self.stopping else "on" if self.ready or (stack and not mine)
                     else "starting" if mine else "off")
            self._seen = (time.time(), {"state": state, "where": "studio" if mine else "terminal" if stack else "",
                                        "lines": log_lines() if mine or (self.note and not stack) else []})
        return {**self._seen[1], "note": self.note, "off_sent": self.off_sent}

    def start(self) -> None:
        """RuntimeError with a plain reason if it cannot start. Returns before the robot is ready."""
        with self.lock:
            if self.status(True)["state"] != "off":
                raise RuntimeError("The robot software is already running or still stopping.")
            if arm_release.processes(CALIBRATION):
                raise RuntimeError("The calibration window is open and uses the same motors. Close it first.")
            missing = [c for c in ("can0", "can1") if arm_release.can_state(c) == "missing"]
            if missing:
                raise RuntimeError(f"The USB-CAN adapter for {' and '.join(missing)} is not found. Check its USB cable "
                                   "and the arm power.")
            LOG.parent.mkdir(parents=True, exist_ok=True)
            LOG.write_text("")
            self.note, self.ready, self.off_sent = "", False, False
            r = sh("systemd-run", "--user", f"--unit={UNIT}", "--collect", "--quiet",
                   "--description=OpenArm robot software, started from Studio", f"--working-directory={ROOT}",
                   # TERM goes to the script only: it then stops its launches in the right order
                   "-p", "KillMode=mixed", "-p", "TimeoutStopSec=45", "-p", f"StandardOutput=append:{LOG}",
                   "-p", f"StandardError=append:{LOG}", "/usr/bin/env", "zsh", "scripts/openarm_pick.zsh", "--no-prompt")
            if r.returncode:
                raise RuntimeError(f"The robot software did not start: {r.stderr.strip()[:200]}")
        self.log("[robot] starting scripts/openarm_pick.zsh")
        self._seen = (0.0, {})
        self.bump()

    def wait_ready(self, stopped: Callable[[], bool], timeout: float = START_S) -> None:
        end = time.time() + timeout
        while not stopped():
            s = self.status(True)
            if s["state"] == "on":
                return
            if s["state"] != "starting":
                raise RuntimeError(f"The robot software did not start: {self.why()}")
            if time.time() > end:
                raise RuntimeError("The robot software was not ready in time. Press Stop robot, then try again")
            time.sleep(0.5)

    @staticmethod
    def why() -> str:
        """The line in the log that names the reason."""
        lines = log_lines()
        hit = next((x for x in reversed(lines) if re.search(
            r"earlier bring-up|Timed out|ended by itself|\[(FATAL|ERROR)\]|No such file|not found", x)), "")
        return hit or (lines[-1] if lines else "it wrote no log")

    def stop(self) -> bool:
        """Stop our unit, a terminal bring-up or leftovers. RuntimeError with a plain reason if that is not safe.

        True only if this stop saw one controller end and its log prove that this shutdown switched off both arms."""
        with self.lock:
            if self.stopping:
                return False
            self.stopping, self.note, self.off_sent = True, "", False
        self._seen = (0.0, {})
        try:
            arm_release.no_job()
            arm_release.arms_hang(self._say)
            before = arm_release.before_stop()
            self._say("Stopping the robot software. This takes about 15 seconds")
            if unit_active():
                sh("systemctl", "--user", "stop", UNIT, timeout=60)
            for pid, _ in arm_release.processes(SCRIPT):     # in a terminal: the same as Ctrl-C there
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGINT)
            end = time.time() + 25
            while time.time() < end and (arm_release.processes(arm_release.STACK) or arm_release.processes(SCRIPT)):
                time.sleep(0.5)
            if arm_release.processes(arm_release.STACK):
                arm_release.teardown(self._say)
            proved = self.off_sent = arm_release.off_sent(before)
            self.expected = unit_active()                    # an ordered end is not "It ended by itself"
            self._say(arm_release.OFF_SENT if proved else arm_release.UNCONFIRMED)
            return proved
        except (OSError, subprocess.TimeoutExpired) as e:
            self._say("Stopping failed. Run zsh scripts/teardown.sh in a terminal")
            raise RuntimeError(f"Stopping failed: {e}") from None
        except RuntimeError as e:
            self._say(str(e))
            raise
        finally:
            self.stopping, self.ready = False, False
            self._seen = (0.0, {})
            self.bump()

    def _say(self, text: str) -> None:
        self.note = text
        self.log(f"[robot] {text}")
        self.bump()
