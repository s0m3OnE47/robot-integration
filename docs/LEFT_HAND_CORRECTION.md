# Left-hand correction (offline candidate)

The real left hand sits about 3 cm lower than the joint angles say. On 27 December the
ruler showed 22 mm between the fingertip and the desk where the unadjusted model said
54 mm. The marker fits of 28 December explain most of that gap. This change puts the
fitted arm, the fitted camera pose and the measured table into the software together.
It is **not** validated on the robot, and the pickup lock stays in place.

## The model

For every left joint, the link angle used by kinematics is

```
q_link = q_read - delta_rad - bend_rad_Nm * gravity_torques(q_read)
```

- `delta_rad` is a constant angular offset of the joint origin. It is written into the
  left joint origins of the V1 robot description, so MoveIt, cuRobo, the table guard,
  the arm cut-out in the camera scene and the Studio 3D view read the same offsets.
- `bend_rad_Nm` is a deflection that grows with the gravitational torque at that joint.
  It cannot live in a URDF, so `pipeline/droop.py` applies it inside `ChainModel`.
- Neither term is the motor sag. Joint readings already contain the sag, and
  `GravityModel` keeps predicting readings as before. A command is never bent twice.

The numbers are in `pipeline/calib/left_hand_correction.json`:

| fit | series | status | use |
|---|---|---|---|
| B | 20261228_024412 | accepted: 18 poses, 4 repeats, marker slip 0.4 mm | aim with this one |
| A | 20261228_015350 | one repeat, slip unknown | clearance only |
| AB | both | exploratory, contains A | clearance only |

Joint readings, commands, joint limits and the zero guide stay in encoder angles. The
zero-position tools check the arm as designed, against
`pipeline/model/openarm_v10_nominal.urdf`, and screen whether a move may be powered
against the currently installed model.

## What changed

- **Arm, camera and table go in together.**
  `pipeline/joint_calib.py` (`origin_rpy_correction`) produces the offsets;
  `scripts/gen_kinematics_chain.py` copies them from the openarm_description checkout
  into `pipeline/model/openarm_v10_bimanual.urdf`, `openarm_left_arm.urdf`,
  `pipeline/calib/openarm_v10_chain.json` and the cached test URDF;
  `scripts/curobo_robot.py` writes the external cuRobo arm files separately (they
  are outside git); `pipeline/sync_camera_mount.py` and the fitted `camera_mount.yaml` carry the
  camera pose of fit B; `config/static_scene.yaml` carries the table top at 0.247 m
  (tape 27 December: shoulder centre 0.697 m minus 0.450 m; the fit camera sees the
  same plane at 0.2471 m).
- **Aiming and clearance.** Motion aims with fit B. Every clearance and every room
  check takes the lowest value of A, B and AB, using the real outer hand points in
  `pipeline/hand_room.py`, not only the protective points.
- **Mixed parts are refused.** `pipeline/hand_correction.py` classifies every copy
  (URDFs, kinematics chain, hand-eye, camera mount, static scene, cuRobo files) and
  raises `MixedModelError` if they disagree. The table guard, cuRobo, the
  preflight, the grasp planner and the replay of saved plans call it. There is no
  environment flag or switch.
- **Grasps close to the table.** When the lowest fit would come too close to the
  table, a grasp is lifted by the difference, as long as enough finger remains on the
  object (`pipeline/curobo_pick.py`).
- **Right arm unchanged.** Its joint origins, camera and table inputs are identical.
- **Without the correction files** every number is identical to the code before this
  change. The zero guide keeps its design model and screens movement permission
  separately against the installed arm; with the correction present, the movement
  start box for left J2 moves from 3° to 4° outward so the hand cannot enter the stand
  during J6/J7, and the guide asks for about 2° outward instead of 1°.

## Reproducing the source files

The fitted numbers live in the robot-integration JSON. To write them into a sibling
openarm_description checkout, then rebuild the copies:

```
python3 scripts/left_hand_correction.py                      # list every part and its state
python3 scripts/left_hand_correction.py --write /path/to/openarm_ros2/openarm_description
python3 scripts/gen_kinematics_chain.py                      # model copies and cached URDF
python3 scripts/curobo_robot.py --arm left --skip-fit         # external cuRobo files
# build openarm_description from that checkout, then openarm_bimanual_moveit_config
```

Nothing in these commands moves the robot or starts a service. The openarm_ros2 fork
pins the description commit `a696ceb`, which contains the same left offsets and camera
pose. The live checkouts and installed ROS workspace are not touched by this branch.

## Offline evidence

- **Independent reference.** The same 24 rooms as
  `~/OpenBot/Shared/left-hand-correction/reference_rooms.py` agree within **0.05 mm**
  (limit 0.5 mm): e.g. room at the start of the approach, today / B / AB / A =
  44.7 / 20.8 / 16.4 / 14.8 mm; at the approach stop 76.2 / 52.6 / 52.6 / 52.4 mm; at
  the grasp 0.9 / -21.5 / -22.6 / -23.3 mm. The product code does not import the
  reference script.
- **Incidents refused.** Replays of the contact session `20261227_212918` and of the
  saved plan `20261228_022323` are both refused with the correction in.
- **Correction absent.** A copy of the new code with the pre-correction arm, camera
  and table files produces the same numbers as the old code for FK, Jacobian, torques,
  droop, IK, guards, perception, sag check and home poses.
- **New plans from capture `20261228_022056`.** Tested at 247 mm and 196.6 mm table
  top: unfold, home, approach and return are reachable with the corrected hand. Every
  leg, the held-command join, the settled J3 cap of 1.533 rad and both arms are
  checked. The air-observation route and its smallest rooms per leg are in
  `docs/AIR_OBSERVATION.md`.
- **No-correction regression.** The full offline suite passes in the normal checkout
  and in the copy without the correction files; the zero-guide UI and motor tests use
  a hanging pose inside the new left J2 start box.

## Known limits

- **Not validated on the robot.** The fits come from the marker block. No independent
  held-out measurement has confirmed the corrected fingertips yet. That is what the
  supervised check in `docs/AIR_OBSERVATION.md` is for.
- **28 December raised-arm reading, desk display 896 (table top 196.6 mm).** With the
  left arm in the "hold the block" pose and the jaw about 88 mm open, the ruler read
  180 mm at the outer fingertip, 185 mm at the inner fingertip and 205 mm at the
  gripper motor centre above the desk. The joint angles at that moment were not
  recorded, so the elbow was only inferred to be between 84.65° and 85.8°; this makes
  the check rough, not a validation. With those angles the joints alone put the three
  points 24 to 37 mm too high. Fits A, B and AB put the two fingertips 0 to 11 mm too
  low (the safe side), but put the **motor centre 6 to 12 mm too high** (the unsafe
  side): in this one reading the real motor end was up to 12 mm lower than the
  correction predicts. The cause appears to be hand pitch: the ruler shows about 10°
  nose down, the joints 11 to 12°, the fits 16 to 17°. This reading was not used to
  refit anything, no clearance limit was changed, and the motor body (z = -3 to
  -60 mm in `openarm_left_hand`) still needs a direct check.
- **Stationary and settled only.** Motion-time feedback along a trajectory has not
  been measured, so tracking error, hysteresis and friction during motion have no
  bound here. Checks carry the observed start residual as a sensitivity case, not as
  a proof.
- **Table height is tied to the fitted camera.** The 247 mm tape value and the camera
  pose were fitted together. Changing one without the other is refused as a mix.
- **Approach reach is not guaranteed for every object orientation.** For the
  unadjusted straight-down path from 75 mm above a target, the solve had no solution
  with the joint margin; a 4° tilt did. The air-observation target is top-down with a
  75 mm standoff and is solved by the compensated IK.
- **Lock unchanged.** `pipeline/pickup_guard.py` still refuses left pickup and
  Approach only paths. A pass of the air check is evidence for a later reviewed
  change, not a release.

## What a real rebuild and restart will need

After Aniket approves, and only then: build the corrected `openarm_ros2` worktree
at `a696ceb` (or merge the branches) into its install directory, build
`build/air/guide_check` in the `robot-integration` checkout, save and rewrite the
external cuRobo arm files with `python3 scripts/curobo_robot.py --arm left
--skip-fit`, restart the robot bring-up and MoveIt/Studio services so they load the
new description, camera mount and page script, and confirm
`python3 scripts/left_hand_correction.py` reports every part corrected. The exact
ordered steps and rollback are in `docs/AIR_OBSERVATION.md` under "Installing this
change safely". Do not mix a rebuilt description with a stale MoveIt install or
stale cuRobo files.
