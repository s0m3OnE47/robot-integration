"""The last question before a tool that a person starts by hand moves an arm or a gripper.

No motion without a typed GO, and none at all while OPENARM_NO_MOTION is set. Both only ever refuse: a GO opens no other
lock (pickup lock, table guard, joint limits).
"""
from __future__ import annotations

import os
import sys


def locked() -> bool:
    """True, with the reason printed, while OPENARM_NO_MOTION is set. Ask this before the tool joins the robot network."""
    if os.environ.get("OPENARM_NO_MOTION"):
        print("REFUSING: movement is blocked here (OPENARM_NO_MOTION). Nothing was sent.", file=sys.stderr)
        return True
    return False


def go(what: str) -> bool:
    """Say what will move and wait for a typed GO. Anything else, no terminal, Ctrl-C or the lock is a no."""
    if locked():
        return False
    if not sys.stdin.isatty():
        print("REFUSING: no terminal. A person must type GO. Nothing was sent.", file=sys.stderr)
        return False
    print(f"{what} E-stop in hand. Type GO and press Enter to start.", flush=True)
    try:
        answer = input()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().upper() != "GO":
        print("Not GO: nothing was sent.", flush=True)
        return False
    return not locked()
