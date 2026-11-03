# Gravity droop: model, measurement, compensation

Measured 2026-11-03 on a real move: the TCP landed **65 mm below the commanded
pose** (-54 mm x, -38 mm z), i.e. 6.5 deg at the shoulder. Nothing in the
planner fixes this; it is a control-loop property.

## Why it happens

The v10 hardware interface commands each motor with MIT control and a torque
feed-forward that is **hard-coded to 0.0**
(`openarm_hardware/src/v10_simple_hardware.cpp`, `write()`):

```
tau = kp * (q_cmd - q) + kd * (0 - q_dot) + 0.0
```

At rest `q_dot = 0`, so the only torque opposing gravity is the stiffness term,
and the arm settles where `kp * (q_cmd - q_actual) = tau_gravity(q_actual)`.

## The model

`pipeline/droop.py`

| piece | what it does |
|---|---|
| `ChainModel` (`:117`) | parses the URDF: joint origins/axes, link masses and CoMs, FK, TCP Jacobian |
| `ChainModel.gravity_torques` (`:196`) | `tau_g = dU/dq` by central differences on the CoM heights (7 joints, 14 FK calls, ~0.2 ms, no analytic Jacobian to get wrong) |
| `GravityModel.predict` (`:268`) | `dq = tau_g / kp`, `tcp_error = FK(q - dq) - FK(q)` |
| `GravityModel.compensate` (`:284`) | fixed point: aim the command at `T_des - e(q)`, re-solve IK, repeat (converges in 3-5 passes) |
| `GravityModel.fit_kp` (`:352`) | least squares per joint from measured `(q_cmd, q_actual)` |
| `solve_ik` (`:415`) | damped-least-squares IK, numpy only |

`kp` is the only free parameter and it comes from
`openarm_description/.../control_gains.yaml`: joints 1-7 = **70, 70, 70, 60, 10,
10, 10** Nm/rad.

Predicted droop at three table-height poses: **97 mm, 116 mm, 80 mm** (TCP
norm), dominated by z. The measured 65 mm sat inside that range at a different
pose, which is the right order and the right direction; it is not a
verification of the constant.

### Accuracy

* kp: fitted from the sweep, one number per joint. A synthetic check recovers a
  known kp to within 1-3 % on joints 1-4.
* Joints 5-7 hold only the hand and barely move under gravity. Their droop is
  below the noise floor, so a sweep **cannot** identify their kp; the fit keeps
  the nominal value (`fit_kp` floors the information at 4 mrad total).
* Inertials come from the CAD. A 20 % mass error is a 20 % droop error, which
  is 20 mm at the TCP — acceptable for a 20 mm path threshold, not for a 5 mm one.

## Measured vs predicted gap

The URDF model and the transcribed joint table in `pipeline/obstacles.py`
disagree by **9.2 mm** at the TCP (same pose). The URDF is authoritative; the
transcribed table should be replaced by `ChainModel`. Until then the self-filter
in `obstacles.py` masks slightly the wrong volume.

## Recommended plan

1. **Now:** command-side compensation (`GravityModel.compensate`). No hardware
   change, no new dependency, testable offline, and it removes ~95 % of the
   error if the model holds. Residual: the model error above.
2. **Ideally:** torque feed-forward in the hardware interface
   (`tau = kp*e + kd*e_dot + tau_g(q)`). Removes the droop instead of hiding it,
   but needs a C++ change, a dynamics model at 100 Hz, and a gain
   re-verification. Do it when that file is next opened for another reason.
3. **Not now:** closed-loop correction from perception. Robust to model error
   but slow and needs the target in view, which it is not during a place.

The measurement tool is `scripts/droop_sweep.py`: 12 poses, settle 3 s, records
`(q_cmd, q_actual, tcp_cmd, tcp_actual)` from `/joint_states` and TF, writes JSON
and fits kp. `--plan-only` is the default and never moves the arm.

Nothing in this workstream has run on hardware yet: the USB-CAN adapters are not
connected (measured 2026-11-04), so the model is validated only against the one
65 mm observation and against synthetics.

## Tests

`tests/test_droop.py`, 19 tests: FK cross-check against the second implementation,
gravity torque sanity, `dq = tau/kp`, monotonicity in kp, magnitude against the
measured observation, compensation to <1 mm, compensation raises the command
(the arm sags into the target), unreachable target returns None, kp identified
from synthetic measurements with and without noise, record round-trip.
