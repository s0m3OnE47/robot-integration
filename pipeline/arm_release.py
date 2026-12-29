"""Free the arm for the zero guide: stop leftover robot software and switch the CAN bus on.

``needs`` looks only. ``prepare`` acts, after the user ticked that the arms hang or are held: stopping
the bring-up disables the motors, so a raised arm would fall. It refuses while a robot job runs and
when the last joint readings show a raised arm. It sends nothing on the CAN bus itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BITRATE = 1_000_000
STUDIO_DOMAIN = b"ROS_DOMAIN_ID=43"          # Studio's plan-only MoveIt, never the robot's
CONTROL = re.compile(r"^\S*/ros2_control_node( |$)")
STACK = re.compile(r"^\S*/(ros2_control_node|move_group)( |$)|^\S*python\S* \S*/ros2 launch openarm")
JOBS = re.compile(r"^\S*python\S* (?:-\S+ )*(?:\S*/)?(auto_session|run_instruction|run_plan|fold_arm|goto_zero|approach_only"
                  r"|pick_place_trials|table_touchoff|fiducial_calib|transfer_pipeline|joint_probe|openarm_smoke_move|bend_elbow"
                  r"|droop_sweep|droop_sweep_fk|exercise_moveit_executor|eval_unfold|observe_in_air|lower_in_air|open_left_gripper)\.py( |$)")
# Hanging, whatever the twist joints do: shoulder near its rest angle and elbow nearly straight.
REST_J1 = {"left": .878, "right": -.878}
HANG_SHOULDER, HANG_ELBOW = .30, .45
SWITCHED = re.compile(r"\[INFO\] \[(\d+)\.(\d{9})\] \[resource_manager\]: "
                      r"Successful '(activate|deactivate)' of hardware 'openarm_(left|right)_hardware_interface'")
FALLS = "A raised arm falls if the robot software or the arm power goes off"
# The only way down by hand. Studio says it in full wherever an arm of the air check stays raised.
BY_HAND = ("It takes two people. One stands beside the arm, never under it, and carries it with both hands, one under the "
           "upper arm and one under the forearm. If the other arm is raised too, a third person carries it the same way. "
           "Only when they say they carry the full weight, another person switches the arm power off. The arm then goes limp. "
           "They lower it slowly, clear of the desk and its edge, until it hangs. Leave the arm power off until the robot "
           "software is stopped: press Stop robot. It will probably refuse, because without power the last reading still "
           "says raised. If you see that both arms hang, then run zsh scripts/teardown.sh in a terminal in the "
           "robot-integration folder. If Studio then still shows an open Stop, press Clear the open Stop")
OFF_SENT = ("The robot software is off. Its controller sent the switch-off command to both arms. Whether the motors "
            "followed was not checked, and this says nothing about the arm power. Look before you reach in")
UNCONFIRMED = ("Motors not confirmed off. The robot software ended, but there is no clear report from this shutdown that "
               "its controller switched off both arms. They may still hold, or drop later. Stay clear of a raised "
               "arm. To clear this with the arm power on: start the robot software and stop it again with both "
               "arms hanging. If the arm power is already cut by hand, leave it off and use Clear the open Stop")


def processes(rx: re.Pattern) -> list[tuple[int, str]]:
    out = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            if rx.search(cmd) and STUDIO_DOMAIN not in (p / "environ").read_bytes().split(b"\0"):
                out.append((int(p.name), cmd))
        except OSError:
            pass
    return out


def can_state(iface: str) -> str:
    """ok, off (down, stopped or wrong speed) or missing."""
    out = subprocess.run(["ip", "-j", "-d", "link", "show", iface], capture_output=True, text=True, timeout=3)
    if out.returncode:
        return "missing"
    link = json.loads(out.stdout)[0]
    info = link.get("linkinfo", {}).get("info_data", {})
    good = ("UP" in link.get("flags", ()) and info.get("state") not in ("STOPPED", "BUS-OFF")
            and info.get("bittiming", {}).get("bitrate") == BITRATE)
    return "ok" if good else "off"


def needs(iface: str) -> list[str]:
    """What must happen before a connection: "stop" the robot software, switch "can" on. Read-only."""
    return ["stop"] * bool(processes(STACK)) + ["can"] * (can_state(iface) != "ok")


def raised(joints: dict[str, float]) -> list[str]:
    """Arms that do not hang according to these joint angles."""
    out = []
    for arm, rest in REST_J1.items():
        q = [joints.get(f"openarm_{arm}_joint{i}") for i in (1, 2, 4)]
        if None not in q and (abs(q[0] - rest) > HANG_SHOULDER or abs(q[1]) > HANG_SHOULDER or q[2] > HANG_ELBOW):
            out.append(arm)
    return out


def last_joints() -> dict[str, float]:
    """The bring-up's last joint angles; empty when it does not publish any more."""
    env = {k: v for k, v in os.environ.items() if k != "ROS_DOMAIN_ID"}
    for pid, _ in processes(CONTROL):
        try:
            for item in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
                if item.startswith(b"ROS_DOMAIN_ID="):
                    env["ROS_DOMAIN_ID"] = item.split(b"=", 1)[1].decode()
        except OSError:
            pass
    try:
        out = subprocess.run(["zsh", str(ROOT / "studio/robot.zsh"), str(Path(__file__).resolve()), "--joints"],
                             capture_output=True, text=True, timeout=20, env=env, stdin=subprocess.DEVNULL)
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return {}


@dataclass(frozen=True)
class Shutdown:
    """One controller and its log just before it is stopped, so that nothing older can pass as proof."""
    pid: int
    born: str                                                # start tick: a reused process number has another one
    at: int                                                  # ns since 1970, the clock of the log
    log: Path
    file: tuple[int, int]                                    # device and inode
    size: int
    sha: str                                                 # of everything written so far
    others: frozenset[str]                                   # controller logs that were there already


def _born(pid: int) -> str:
    """Start tick of a living process, else nothing."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return ""
    return "" if f[0] in "ZX" else f[19]


def _read(log: Path) -> tuple[tuple[int, int], bytes]:
    with log.open("rb") as f:
        st = os.fstat(f.fileno())
        return (st.st_dev, st.st_ino), f.read()


def _logs(folder: Path) -> frozenset[str]:
    return frozenset(n for n in os.listdir(folder) if n.startswith("ros2_control_node_"))


def before_stop() -> Shutdown | None:
    """Ask right before the software is stopped. None, so no proof later, unless exactly one controller runs and
    holds exactly one log of its own open. Read-only."""
    try:
        (pid, _), = processes(CONTROL)
        born, at = _born(pid), time.time_ns()
        own = re.compile(rf"ros2_control_node_{pid}_\d+\.log")
        log, = {t for f in Path(f"/proc/{pid}/fd").iterdir() if own.fullmatch((t := Path(os.readlink(f))).name)}
        file, text = _read(log)
        got = Shutdown(pid, born, at, log, file, len(text), hashlib.sha256(text).hexdigest(), _logs(log.parent))
        return got if born and born == _born(pid) else None
    except (OSError, ValueError, IndexError):
        return None


def off_sent(before: Shutdown | None) -> bool:
    """True only if exactly this controller ended and, in this shutdown, logged once for each arm that it switched the
    arm off. ROS writes its log late and cuts lines in half, so both the place in the file and the time of a line count.

    The controller does not wait for the motors' answer. So this proves an orderly end and a sent command. It does not
    prove that a motor is off, and says nothing about the arm power."""
    if before is None:
        return False
    try:
        if _born(before.pid) or processes(CONTROL) or _logs(before.log.parent) != before.others:
            return False                                     # still there, or another controller came meanwhile
        file, text = _read(before.log)
        old, new = text[:before.size], text[before.size:]
        if file != before.file or len(old) != before.size or hashlib.sha256(old).hexdigest() != before.sha:
            return False                                     # replaced, shortened or rewritten
        if not new.endswith(b"\n"):
            return False                                     # the end is missing
        if old and not old.endswith(b"\n"):
            new = new.partition(b"\n")[2]                    # the rest of a line from before
        lines = [x for x in new.decode(errors="replace").splitlines() if "activate' of hardware" in x]
        found = [SWITCHED.fullmatch(x.rstrip()) for x in lines]
        now = time.time_ns()
        return (all(m and before.at <= int(m[1]) * 10**9 + int(m[2]) <= now and m[3] == "deactivate" for m in found)
                and sorted(m[4] for m in found) == ["left", "right"])
    except (OSError, ValueError, IndexError):
        return False


def no_job() -> None:
    jobs = processes(JOBS)
    if jobs:
        name = JOBS.search(jobs[0][1]).group(1)
        raise RuntimeError(f"A robot job is running ({name}). Nothing was stopped. End it first.")


def arms_hang(say=print) -> None:
    say("Checking that both arms hang")
    up = raised(last_joints())
    if up:
        raise RuntimeError(f"The {' and '.join(up)} arm reads as raised and could fall. Nothing was stopped. "
                           "Lower it first (Studio: Lower the arm, or Lower after a Stop when the desk is low). "
                           "If you see that it really hangs, its reading is old or wrong. That is normal after it was lowered "
                           "by hand with the arm power off: leave the power off and run zsh scripts/teardown.sh yourself.")


def teardown(say=print) -> None:
    say("Stopping the robot software. This takes about 15 seconds")
    try:
        done = subprocess.run(["zsh", str(ROOT / "scripts/teardown.sh")], capture_output=True, text=True,
                              timeout=60, stdin=subprocess.DEVNULL, start_new_session=True)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Stopping the robot software took too long. Run zsh scripts/teardown.sh in a terminal.")
    if done.returncode or processes(STACK):
        raise RuntimeError("Some robot software did not stop. Run zsh scripts/teardown.sh in a terminal to see "
                           "what is left.")


def prepare(iface: str, allow_stop: bool, say=print) -> None:
    """Stop and clean up, then switch ``iface`` on. RuntimeError with a plain reason if that is not possible."""
    if processes(STACK):
        no_job()
        if not allow_stop:
            raise RuntimeError("The robot software started just now. Nothing was stopped. Check the arms and try again.")
        arms_hang(say)
        controller = bool(processes(CONTROL))
        before = before_stop()
        teardown(say)
        if (controller or before) and not off_sent(before):
            raise RuntimeError(UNCONFIRMED)
    state = can_state(iface)
    if state == "missing":
        raise RuntimeError(f"The USB-CAN adapter for {iface} is not found. Check its USB cable and the arm power.")
    if state == "off":
        say(f"Switching on the arm connection ({iface})")
        try:                                     # no terminal: sudo must fail, not wait for a password
            subprocess.run(["openarm-can-configure-socketcan", iface], capture_output=True, text=True, timeout=20,
                           stdin=subprocess.DEVNULL, start_new_session=True)
        except (OSError, subprocess.TimeoutExpired):
            pass
        time.sleep(.3)
        if can_state(iface) != "ok":
            raise RuntimeError(f"{iface} could not be switched on. Run in a terminal: "
                               f"openarm-can-configure-socketcan {iface}")


def _print_joints() -> None:
    import rclpy
    from sensor_msgs.msg import JointState

    rclpy.init()
    node, got = rclpy.create_node("zero_guide_pose"), {}
    node.create_subscription(JointState, "/joint_states", lambda m: got.update(zip(m.name, m.position)), 10)
    end = time.time() + 6
    while time.time() < end and not got:
        rclpy.spin_once(node, timeout_sec=.1)
    print(json.dumps(got), flush=True)
    os._exit(0)                                  # skip a slow ROS shutdown


if __name__ == "__main__" and sys.argv[1:] == ["--joints"]:
    _print_joints()
