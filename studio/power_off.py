"""Is all robot software surely off? Asked before Studio believes the operator that the arm power is already off.

It only looks: at the user's units, at /proc and at the packet counters of the CAN adapters. It sends nothing on CAN or
ROS, asks no motor and starts or ends nothing. Unlike ``arm_release.processes``, which skips what it cannot read,
everything unclear here is a reason to say no.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Set, Tuple

from pipeline.arm_release import STUDIO_DOMAIN
from studio import robot
from studio.real_pick import descendants

PROC, NET = Path("/proc"), Path("/sys/class/net")
WATCH_S = 0.5                    # a running controller polls at 100 Hz, so both counters would move
STACK = {"ros2_control_node", "move_group", "robot_state_publisher", "rviz2", "openarm_estop"}
JOBS = {p.name for p in (robot.ROOT / "scripts").iterdir() if p.suffix in (".py", ".sh", ".zsh")} | {
    "stop_helper.py", "robot.zsh", "bringup.zsh", "bringup2.zsh"}


def robot_program(argv: List[str]) -> str:
    """The name of the robot program that this command line runs, or nothing."""
    names = [os.path.basename(a) for a in argv]
    if names[0] in STACK:
        return names[0]
    if not (names[0].startswith("python") or names[0] in ("zsh", "bash", "sh", "ros2")):
        return ""
    if "ros2" in names[:3] and {"launch", "run", "control", "action", "topic", "service"} & set(argv):
        return "ros2"
    for i, a in enumerate(argv[1:], 1):
        if names[i] in JOBS:
            return names[i]
        if argv[i - 1] == "-m" and (a.split(".")[0] in ("pipeline", "scripts") or a == "studio.stop_helper"
                                    or (a == "studio.app" and "--weight-demo" not in argv)):
            return a
    return ""


def programs(own: Set[int]) -> str:
    """The first robot program found; ``own`` are this Studio's processes. OSError if /proc cannot be read in full."""
    (PROC / "1" / "cmdline").read_bytes()                    # hidden processes of other users: we would miss them
    for p in PROC.glob("[0-9]*"):
        try:
            argv = [a.decode(errors="replace") for a in (p / "cmdline").read_bytes().split(b"\0") if a]
        except (FileNotFoundError, ProcessLookupError):      # it ended just now
            continue
        name = robot_program(argv) if argv else ""
        if not name or (name == "studio.app" and int(p.name) in own):
            continue
        if name in ("move_group", "robot_state_publisher", "ros2"):        # Studio's own plan-only MoveIt
            try:
                if STUDIO_DOMAIN in (p / "environ").read_bytes().split(b"\0"):
                    continue
            except OSError:
                pass
        return f"{name} (process {p.name})"
    return ""


def unit() -> str:
    """Why the robot unit is not surely off."""
    r = robot.sh("systemctl", "--user", "show", f"{robot.UNIT}.service", "-p", "ActiveState", "-p", "Job", timeout=3)
    d = dict(x.split("=", 1) for x in r.stdout.splitlines() if "=" in x)
    if r.returncode or d.get("ActiveState") not in ("inactive", "failed"):
        return "The robot software unit is not off, or its state cannot be read"
    return "The robot software is about to start or stop" if d.get("Job", "0") not in ("", "0") else ""


def counters() -> Dict[str, Tuple[int, int]]:
    return {p.name: tuple(int((p / "statistics" / f"{way}_packets").read_text()) for way in ("rx", "tx"))
            for p in NET.glob("can*")}


def look(sleep: Callable[[float], None] = time.sleep) -> str:
    """Why the robot software is not surely off; empty if it is."""
    try:
        own = set(descendants(os.getpid()))
        before = counters()
        for last in (False, True):                           # twice: a start can slip in between
            if why := unit():
                return why
            if name := programs(own):
                return f"A robot program still runs: {name}. End it first"
            if not last:
                sleep(WATCH_S)
        if counters() != before:
            return "Something still talks on the arm's CAN bus, or an adapter came or went"
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return f"Studio cannot check that all robot software is off ({type(e).__name__})"
    return ""
