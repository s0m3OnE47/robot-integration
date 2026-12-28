"""Free the arm for the zero guide: stop leftover robot software and switch the CAN bus on.

``needs`` looks only. ``prepare`` acts, after the user ticked that the arms hang or are held: stopping
the bring-up disables the motors, so a raised arm would fall. It refuses while a robot job runs and
when the last joint readings show a raised arm. It sends nothing on the CAN bus itself.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BITRATE = 1_000_000
STUDIO_DOMAIN = b"ROS_DOMAIN_ID=43"          # Studio's plan-only MoveIt, never the robot's
CONTROL = re.compile(r"^\S*/ros2_control_node( |$)")
STACK = re.compile(r"^\S*/(ros2_control_node|move_group)( |$)|^\S*python\S* \S*/ros2 launch openarm")
JOBS = re.compile(r"^\S*python\S* (?:-\S+ )*(?:\S*/)?(auto_session|run_instruction|run_plan|fold_arm|goto_zero|approach_only"
                  r"|pick_place_trials|table_touchoff|fiducial_calib|transfer_pipeline|joint_probe|openarm_smoke_move|bend_elbow"
                  r"|droop_sweep|droop_sweep_fk|exercise_moveit_executor|eval_unfold|observe_in_air)\.py( |$)")
# Hanging, whatever the twist joints do: shoulder near its rest angle and elbow nearly straight.
REST_J1 = {"left": .878, "right": -.878}
HANG_SHOULDER, HANG_ELBOW = .30, .45
SWITCHED = re.compile(r"Successful '(activate|deactivate)' of hardware 'openarm_(left|right)_hardware_interface'")
UNCONFIRMED = ("Motors not confirmed off. The robot software ended, but its controller did not report that it switched "
               "off both arms. They may still hold, or drop later. Stay clear and support a raised arm. To confirm: "
               "start the robot software and stop it again with both arms hanging")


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


def controllers() -> list[tuple[int, Path]]:
    """The running motor controllers and the folder of their logs. Ask before stopping them."""
    out = []
    for pid, _ in processes(CONTROL):
        try:
            env = dict(x.split("=", 1) for x in Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace").split("\0")
                       if "=" in x)
        except OSError:
            env = {}
        out.append((pid, Path(env.get("ROS_LOG_DIR") or Path(env.get("ROS_HOME") or Path.home() / ".ros") / "log")))
    return out


def motors_off(before: list[tuple[int, Path]]) -> bool:
    """True only if every controller in ``before`` ended and its own log says last that it switched off both arms.
    The controller sends the command and does not wait for the motors' answer, so this proves an orderly end, no more."""
    for pid, folder in before:
        if any(p == pid for p, _ in processes(CONTROL)):
            return False
        try:
            log = max(folder.glob(f"ros2_control_node_{pid}_*.log"), key=lambda f: f.stat().st_mtime)
            last = {arm: word for word, arm in SWITCHED.findall(log.read_text(errors="replace"))}
        except (OSError, ValueError):
            return False
        if last != {"left": "deactivate", "right": "deactivate"}:
            return False
    return bool(before)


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
                           "Lower it first (Studio: Lower the arm). If it really hangs, its reading is old or wrong: "
                           "run zsh scripts/teardown.sh yourself.")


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
        before = controllers()
        teardown(say)
        if before and not motors_off(before):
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
