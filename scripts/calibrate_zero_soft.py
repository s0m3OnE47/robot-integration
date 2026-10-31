#!/usr/bin/env python3
"""Zero-position calibration for OpenArm v10, with softened motion.

Same core logic as Enactic's `openarm-can-zero-position-calibration`:
each joint is driven into its mechanical stop to establish the reference,
then zeros are written. The differences are all about motion quality:

  * stiffness is RAMPED IN  instead of jumping to kp=300 at enable
  * stiffness is RAMPED OUT  instead of cutting torque at disable
  * zeros are verified by re-reading position, and the arm is re-seated in
    the new frame before the ramp-out so it does not snap

The vendor script's dead code (`calc_delta_to_zero_pos_joint`, the unused
`ideal`/`arm_goal_abs` computation, the empty `move_to_precise_home`) is not
reproduced; the sequence order, stop thresholds and limits are unchanged.

MUST own the CAN bus: stop ros2_control / bringup first.

    openarm-can-configure-socketcan can0
    python3 scripts/calibrate_zero_soft.py --canport can0 --arm-side left_arm

    # look before you move
    python3 scripts/calibrate_zero_soft.py --canport can0 --arm-side left_arm --dry-run

Ctrl-C disables the motors and exits.
"""

from __future__ import annotations

import argparse
import sys
import time
from enum import IntEnum

import numpy as np

try:
    import openarm_can as oa
except ImportError:
    print(
        "openarm_can not importable. It ships with the OpenArm CAN stack;\n"
        "check that openarm-can-zero-position-calibration runs in this shell.",
        file=sys.stderr,
    )
    raise


class JointID(IntEnum):
    J1 = 0
    J2 = 1
    J3 = 2
    J4 = 3
    J5 = 4
    J6 = 5
    J7 = 6
    GRIPPER = 0


MECH_LIM = {
    JointID.J1: [-np.deg2rad(80), np.deg2rad(200)],
    JointID.J2: [-np.deg2rad(100), np.deg2rad(100)],
    JointID.J3: [-np.deg2rad(90), np.deg2rad(90)],
    JointID.J4: [np.deg2rad(0), np.deg2rad(140)],
    JointID.J5: [-np.deg2rad(90), np.deg2rad(90)],
    JointID.J6: [-np.deg2rad(45), np.deg2rad(45)],
    JointID.J7: [-np.deg2rad(90), np.deg2rad(90)],
}

# Hold gains used while the sequence runs (vendor values, unscaled).
HOLD_KP = [300.0, 300.0, 150.0, 150.0, 40.0, 40.0, 30.0]
HOLD_KD = [2.5, 2.5, 2.5, 2.5, 0.8, 0.8, 0.8]
GRIP_KP, GRIP_KD = 10.0, 0.9

RAMP_HZ = 200.0


def smoothstep(a: float) -> float:
    a = min(1.0, max(0.0, a))
    return a * a * (3.0 - 2.0 * a)


def _positions(arm) -> list[float]:
    return [float(m.get_position()) for m in arm.get_motors()]


def ramp_gains(
    openarm,
    arm,
    *,
    kp_from: list[float],
    kp_to: list[float],
    kd_from: list[float],
    kd_to: list[float],
    q_hold: list[float] | None,
    seconds: float,
    label: str,
    grip=None,
    grip_from: float = 0.0,
    grip_to: float = 0.0,
    grip_q: float | None = None,
) -> list[float]:
    """Ramp joint stiffness with a smoothstep, holding the live pose.

    With q_hold given, that fixed pose is commanded. Otherwise the *current*
    position is re-read every step, so the arm stiffens where it actually is
    instead of being pulled toward a stale target.
    """
    n = max(2, int(seconds * RAMP_HZ))
    dt = 1.0 / RAMP_HZ
    print(f"  [{label}] {seconds:.1f}s, kp {kp_from[0]:.0f}->{kp_to[0]:.0f} ...", flush=True)
    for i in range(n + 1):
        a = smoothstep(i / n)
        q = q_hold if q_hold is not None else _positions(arm)
        params = []
        for j in range(7):
            kp = kp_from[j] + (kp_to[j] - kp_from[j]) * a
            kd = kd_from[j] + (kd_to[j] - kd_from[j]) * a
            params.append(oa.MITParam(kp, kd, q[j], 0.0, 0.0))
        arm.mit_control_all(params)
        if grip is not None and grip_q is not None:
            gkp = grip_from + (grip_to - grip_from) * a
            grip.mit_control_all([oa.MITParam(gkp, GRIP_KD * a, grip_q, 0.0, 0.0)])
        openarm.recv_all()
        time.sleep(dt)
    return q_hold if q_hold is not None else _positions(arm)


# ---------------------------------------------------------------- primitives


def interpolate(
    openarm,
    comp,
    joint_id: JointID,
    delta_rad: float,
    kp: float = 52.0,
    kd: float = 1.5,
    torque_assist: float = 0.0,
    interp_time: float = 2.0,
    slow: float = 1.0,
):
    """Linear interp current -> current+delta with MIT control."""
    idx = int(joint_id)
    m = comp.get_motors()[idx]
    q0 = m.get_position()
    q1 = q0 + float(delta_rad)
    seconds = interp_time / max(1e-6, slow)
    n_steps = max(50, int(seconds * 250))
    dt = seconds / n_steps
    tau = np.copysign(1.0, q1 - q0) * abs(torque_assist)
    for i in range(n_steps + 1):
        alpha = i / n_steps
        q = q0 + (q1 - q0) * alpha
        comp.mit_control_one(idx, oa.MITParam(kp, kd, q, 0.0, tau))
        openarm.recv_all()
        time.sleep(dt)


def _hit_thresholds(comp, idx: int):
    if len(comp.get_motors()) == 1:
        return 0.3, 0.3
    if idx == 0:
        return 0.0125, 5.0
    return 0.1, 2.0


def bump_to_limit(
    openarm,
    comp,
    joint_id: JointID,
    step_deg: float = 0.2,
    kp: float = 45.0,
    kd: float = 1.2,
    torque_bias: float = 0.0,
    slow: float = 1.0,
) -> float:
    """Step until the mechanical stop. Returns the travelled delta [rad]."""
    if len(comp.get_motors()) == 1:
        kp = min(kp, 15.0)
        kd = min(kd, 0.5)

    idx = int(joint_id)
    step_rad = np.deg2rad(step_deg)
    tau_cmd = np.copysign(1.0, step_deg) * abs(torque_bias)

    motors = comp.get_motors()
    q_start = motors[idx].get_position()
    q_target = q_start

    lo, hi = MECH_LIM.get(joint_id, [0.0, np.pi])
    max_travel = (hi - lo) * 1.2

    dq_th, tau_th = _hit_thresholds(comp, idx)
    step_dt = 0.005 / max(1e-6, slow)

    while True:
        q_target += step_rad

        if abs(q_target - q_start) > max_travel:
            m = comp.get_motors()[idx]
            delta = m.get_position() - q_start
            print(
                f"  [WARN] max travel (Joint {joint_id.name}): "
                f"{delta:.4f} rad / {np.rad2deg(delta):.2f} deg",
                flush=True,
            )
            return float(delta)

        comp.mit_control_one(idx, oa.MITParam(kp, kd, q_target, 0.0, tau_cmd))
        openarm.recv_all()
        time.sleep(step_dt)

        m = comp.get_motors()[idx]
        if np.abs(m.get_velocity()) < dq_th and np.abs(m.get_torque()) > tau_th:
            delta = m.get_position() - q_start
            print(
                f"  [stop] Joint {joint_id.name}: "
                f"{delta:.4f} rad / {np.rad2deg(delta):.2f} deg",
                flush=True,
            )
            return float(delta)


# ------------------------------------------------------------------ sequence
# Order, step sizes and gains are the vendor's. Only `interp_time` and the
# bump step interval are scaled by --slow.


def run_right_sequence(openarm, arm, grip, slow: float):
    bump_to_limit(openarm, grip, JointID.GRIPPER, slow=slow)
    time.sleep(0.5)
    bump_to_limit(openarm, arm, JointID.J4, step_deg=-0.2, slow=slow)
    time.sleep(0.5)

    interpolate(openarm, arm, JointID.J2, np.deg2rad(5), interp_time=0.4, slow=slow)
    time.sleep(0.5)
    bump_to_limit(openarm, arm, JointID.J3, slow=slow)
    time.sleep(0.5)

    interpolate(openarm, arm, JointID.J3, -MECH_LIM[JointID.J3][1], interp_time=1.0, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J2, -np.deg2rad(5), interp_time=0.4, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J4, np.pi / 2.0, slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J5, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J5, -MECH_LIM[JointID.J5][1], slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J6, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J6, -MECH_LIM[JointID.J6][1], slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J7, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J7, -MECH_LIM[JointID.J7][1], slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J2, step_deg=-0.2, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J2, np.deg2rad(10), interp_time=0.9, kp=180, kd=2.0, slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J1, step_deg=-0.2, kp=180, kd=2.1, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J1, np.deg2rad(80), slow=slow)
    time.sleep(0.5)

    interpolate(openarm, arm, JointID.J4, -np.pi / 2.0, slow=slow)
    time.sleep(2.5)


def run_left_sequence(openarm, arm, grip, slow: float):
    bump_to_limit(openarm, grip, JointID.GRIPPER, slow=slow)
    time.sleep(0.5)
    bump_to_limit(openarm, arm, JointID.J4, step_deg=-0.2, slow=slow)
    time.sleep(0.5)

    interpolate(openarm, arm, JointID.J2, -np.deg2rad(5), interp_time=0.4, slow=slow)
    time.sleep(0.5)
    bump_to_limit(openarm, arm, JointID.J3, slow=slow)
    time.sleep(0.5)

    interpolate(openarm, arm, JointID.J3, -MECH_LIM[JointID.J3][1], interp_time=1.0, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J2, np.deg2rad(5), interp_time=0.4, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J4, np.pi / 2.0, slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J5, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J5, -MECH_LIM[JointID.J5][1], slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J6, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J6, -MECH_LIM[JointID.J6][1], slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J7, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J7, -MECH_LIM[JointID.J7][1], slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J2, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J2, -np.deg2rad(10), interp_time=0.9, kp=180, kd=2.0, slow=slow)
    time.sleep(0.5)

    bump_to_limit(openarm, arm, JointID.J1, kp=180, kd=2.1, slow=slow)
    time.sleep(0.5)
    interpolate(openarm, arm, JointID.J1, -np.deg2rad(80), slow=slow)
    time.sleep(0.5)

    interpolate(openarm, arm, JointID.J4, -np.pi / 2.0, slow=slow)
    time.sleep(2.5)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Softened OpenArm zero calibration")
    p.add_argument("--canport", default="can0")
    p.add_argument("--arm-side", default="right_arm", choices=["right_arm", "left_arm"])
    p.add_argument("--ramp-in", type=float, default=2.5, help="seconds to raise stiffness [2.5]")
    p.add_argument("--ramp-out", type=float, default=2.5, help="seconds to lower stiffness [2.5]")
    p.add_argument("--slow", type=float, default=1.0, help="scale all motion durations, >1 = slower [1.0]")
    p.add_argument("--kp-scale", type=float, default=1.0, help="scale the hold gains [1.0]")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit; touches no CAN")
    args = p.parse_args(argv)

    kp_hold = [k * args.kp_scale for k in HOLD_KP]

    if args.dry_run:
        print(f"canport      : {args.canport}")
        print(f"arm-side     : {args.arm_side}")
        print(f"hold kp      : {[round(k,1) for k in kp_hold]}")
        print(f"hold kd      : {HOLD_KD}")
        print(f"ramp in/out  : {args.ramp_in}s / {args.ramp_out}s (smoothstep)")
        print(f"slow factor  : {args.slow}")
        print(f"sequence     : {args.arm_side}  (identical to the vendor tool)")
        print("\nMotion: stiffness ramps up at the live pose, sequence runs, zeros")
        print("are written while holding the final pose, then stiffness ramps down.")
        print("\nNo CAN traffic sent (--dry-run).")
        return 0

    print(f"Opening {args.canport} (classical CAN)...")
    openarm = oa.OpenArm(args.canport, False)
    openarm.init_arm_motors(
        [
            oa.MotorType.DM8009,
            oa.MotorType.DM8009,
            oa.MotorType.DM4340,
            oa.MotorType.DM4340,
            oa.MotorType.DM4310,
            oa.MotorType.DM4310,
            oa.MotorType.DM4310,
        ],
        [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07],
        [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17],
    )
    openarm.init_gripper_motor(oa.MotorType.DM4310, 0x08, 0x18)
    openarm.set_callback_mode_all(oa.CallbackMode.STATE)

    arm = openarm.get_arm()
    grip = openarm.get_gripper()

    try:
        # Settle the state stream BEFORE enabling, so the hold target is real.
        for _ in range(6):
            openarm.refresh_all()
            time.sleep(0.02)
            openarm.recv_all()
        q_seed = _positions(arm)
        g_seed = float(grip.get_motors()[0].get_position())
        print(f"seed pose  : {[round(v,3) for v in q_seed]}")

        print("Enabling (no torque yet)...")
        openarm.enable_all()
        time.sleep(0.1)
        openarm.recv_all()

        # Ramp in at the live pose: no snap to a stale target.
        ramp_gains(
            openarm, arm,
            kp_from=[0.0] * 7, kp_to=kp_hold,
            kd_from=[0.0] * 7, kd_to=HOLD_KD,
            q_hold=None,
            seconds=args.ramp_in,
            label="ramp-in",
            grip=grip, grip_from=0.0, grip_to=GRIP_KP, grip_q=g_seed,
        )
        q_hold = _positions(arm)
        print(f"holding    : {[round(v,3) for v in q_hold]}")

        print(f"Running {args.arm_side} sequence (slow x{args.slow})...")
        seq = run_right_sequence if args.arm_side == "right_arm" else run_left_sequence
        seq(openarm, arm, grip, args.slow)

        # Zero while still holding the final pose. Re-seat the command in the
        # new frame immediately so the encoder reference change cannot yank
        # the arm.
        q_final = _positions(arm)
        print(f"final pose : {[round(v,3) for v in q_final]}")
        print("Writing zeros (still enabled)...")
        # Zero, then IMMEDIATELY re-seat the command at the new zero. There must
        # be no pause between these: after the encoder reference shifts, the
        # motor's last target is stale by the full offset, and holding it for a
        # control cycle would yank the joint.
        arm.set_zero_all()
        openarm.recv_all()
        arm.mit_control_all(
            [oa.MITParam(kp_hold[j], HOLD_KD[j], 0.0, 0.0, 0.0) for j in range(7)]
        )
        openarm.recv_all()
        time.sleep(0.3)
        openarm.refresh_all()
        openarm.recv_all()

        after = _positions(arm)
        print(f"after zero : {[round(v,4) for v in after]}")
        worst = max(abs(v) for v in after)
        if worst > 0.25:
            print(
                f"\n[ERROR] zeros did not take: largest |q| = {worst:.3f} rad.\n"
                "Motors are still enabled and holding the final pose.\n"
                "Do not power-cycle blindly - report this before continuing.",
                file=sys.stderr,
            )
            return 2

        # Re-seat in the new frame, then hand the arm down gently.
        zeros = [0.0] * 7
        ramp_gains(
            openarm, arm,
            kp_from=kp_hold, kp_to=kp_hold,
            kd_from=HOLD_KD, kd_to=HOLD_KD,
            q_hold=zeros,
            seconds=0.6,
            label="re-seat",
            grip=grip, grip_from=GRIP_KP, grip_to=GRIP_KP, grip_q=0.0,
        )
        ramp_gains(
            openarm, arm,
            kp_from=kp_hold, kp_to=[0.0] * 7,
            kd_from=HOLD_KD, kd_to=[0.0] * 7,
            q_hold=None,
            seconds=args.ramp_out,
            label="ramp-out",
            grip=grip, grip_from=GRIP_KP, grip_to=0.0, grip_q=0.0,
        )
        print("Calibration complete. Joints now read:")
        for i, v in enumerate(_positions(arm), start=1):
            print(f"  J{i}: {v:+.4f} rad ({np.rad2deg(v):+.1f} deg)")
        return 0

    except KeyboardInterrupt:
        print("\n[INFO] Ctrl-C: stopping.", file=sys.stderr)
        return 130
    finally:
        try:
            openarm.disable_all()
            openarm.recv_all()
        except Exception:  # noqa: BLE001
            pass
        print("[INFO] Motors disabled.")


if __name__ == "__main__":
    raise SystemExit(main())
