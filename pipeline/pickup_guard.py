"""Incident 20261227_212918. Release only by reviewed code change, see docs/PICKUP_LOCK.md."""
from __future__ import annotations

import sys
from typing import Iterable


def refusal(arm: str = "left") -> str | None:
    # Auto can choose left. Unknown selectors must not default to permission.
    if arm != "right":
        return ("Left pickup locked, including Approach only and home. The gripper touched the table "
                "before pregrasp. Left fingertip height calibration is unverified. Use planning or simulation.")
    return None


def require_pickup(arm: str) -> None:
    if why := refusal(arm):
        raise RuntimeError(why)


def check_executor(executor: object) -> None:
    """Check the actual MoveIt arm through SafeExecutor/cuRobo wrappers, leave offline doubles alone."""
    from .autonomy import MoveItExecutor
    from .safe_executor import SafeExecutor
    from .curobo_pick import CuroboPickExecutor

    while isinstance(executor, (SafeExecutor, CuroboPickExecutor)):
        executor = executor.inner
    if isinstance(executor, MoveItExecutor):
        require_pickup(executor.arm)


def require_trajectories(arm: str, legs: Iterable[dict]) -> None:
    """A saved plan's label cannot authorize its actual controller joint names."""
    require_pickup(arm)
    expected = {f"openarm_{arm}_joint{i}" for i in range(1, 8)}
    for leg in legs:
        names = (leg or {}).get("joint_names") or []
        if len(names) != len(expected) or set(names) != expected:
            raise RuntimeError(f"Pickup refused. Trajectory joints do not match the {arm} arm.")


def blocked(arm: str = "left") -> bool:
    if why := refusal(arm):
        print(f"REFUSING: {why}", file=sys.stderr)
        return True
    return False


if __name__ == "__main__":
    raise SystemExit(2 if blocked("auto") else 0)
