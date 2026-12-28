# First approach in the air (supervised height check)

Studio mode **First approach in the air** (`studio/real_pick.py`, worker
`scripts/observe_in_air.py`) is the physical check in condition 3 of
`docs/PICKUP_LOCK.md`. It measures the open left hand at two stopped poses and asks a
person for ruler readings. It never closes the gripper, never descends to the table
and never releases the pickup lock. Same speed as today: 0.05 of the controller
limits.

## What has to be true before Start

- The complete left-hand correction is installed and every part agrees
  (`pipeline/hand_correction.py`, `scripts/preflight.py`: arm URDF, camera pose,
  table, cuRobo files). A mix is refused before any motion.
- Both arms are already powered and held; the left arm hangs and the left jaw is
  already open between 84 and 88 mm (the observed open width is about 87.8 mm). The
  right arm is watched to stay still and within 0.005 rad of its start pose.
- The live Studio camera is already running from the updated worker and publishes
  frame identity and calibration fields in `scene.npz` (`pipeline/scene_guard.py`).
  The camera worker, Studio worker and Stop must be restarted together; an old worker
  without frame identity is refused. The mode does not start the robot software,
  bend the elbow, run a dry pickup or restart a service.
- Stop works from the first moment and reports only proof. Studio's independent
  Stop helper runs in its own systemd scope and subscribes to goal status and both
  controllers' state. It cancels all actions and every move UUID the worker
  registered before sending, and keeps hunting a late acceptance without an age
  limit. It confirms only when no move is left, no action is active, every
  registered move has ended, and the held command and measured joints of both arms
  stayed unchanged for 0.5 s with fresh feedback and live CAN traffic. A reply or a
  cancel count alone is never accepted. See "Stop, uncertainty and recovery" below
  and `docs/AIR_CAMERA_CHECKS.md` for the camera/monitor interface. The worker
  checks `SceneWatch` and joint feedback during send and acceptance, during each
  leg, while waiting for the helper's rest proof after a leg, and while waiting
  for operator answers. Once the low desk stop is confirmed, every live check
  also measures the current frame's desk plane and central patch and refuses a
  height outside the confirmed low window, using the same 5 mm drift and observed
  scatter rule as the stop gate. A rising desk cancels the active goal and blocks
  continuation.
- The desk was initialized once with **Initialize desk** in Studio (`studio/README.md`). Studio refuses Start without a
  valid saved setup, and the worker checks it again, with the present camera settings. The live desk heights must also
  agree with the saved ones within 5 mm, including scatter. This is an extra limit only: the saved setup never replaces a live
  check, a GO or the lowering in this run.
- The planning scene must contain the configured static boxes with the right frame,
  position, orientation and dimensions; preflight now fails on a timeout, wrong
  geometry or missing table instead of only checking the object name. MoveIt reports
  objects in its planning frame (`world`), so preflight converts them to
  `openarm_body_link0` first, and only with a transform that the running model's fixed
  joints and live `/tf_static` both give. Missing, moving or conflicting frames refuse.
- The desk starts at the normal height, table top 247 mm (desk display 946), and must
  be able to go down by 80 to 120 mm (100 mm requested, target top about 147 mm). At
  the current desk setting, top 196.6 mm / display 896, the first camera check refuses
  before the first GO; raise the desk to the normal height first. The static table
  config must be the fitted 247 mm value; any unrelated table height is refused as an
  unknown/mixed model. The low desk stays low until the arm is confirmed hanging again.
  A camera-only normal-lower-return session can be recorded first with
  `scripts/verify_desk.py --live` and checked with `--verify`; see
  `docs/DESK_VERIFICATION.md` and the physical evidence still needed in
  `docs/AIR_CAMERA_CHECKS.md`.

## Sequence

1. **Normal-height look and plan, arm hanging.** Five camera frames measure the table
   and a central patch; both must agree within 5 mm and with the 247 mm normal height
   (allowing observed scatter), with tilt below 2°, plane rms below 4 mm and stable
   slope. One visible remote is located from a fresh capture and a top-down
   observation pose 75 mm above it is solved.
2. **Whole path shown before moving.** Outbound legs `unfold`, `edge`, `above_home`,
   `home`, `approach`; return legs `back_to_home`, `raise`, `back_over_edge`, `fold`,
   `lower` are the exact reverse. Every leg is checked for speed and acceleration,
   held-command continuity, both arms paired in MoveIt, command and settled encoder
   limits (including the 1.533 rad J3 settled cap), every fit A, B and AB with the
   observed start residual carried as a stress case, and the hanging arms clear the
   whole volume swept by a 0 to 120 mm desk drop. A minimum predicted room of 40 mm
   (the transit clearance) is required everywhere.
3. **Lower the desk.** The operator sets the desk display to 846 mm (100 mm lower); the camera must confirm a drop of
   80 to 120 mm, including observed scatter, on both the plane and the central patch,
   and the desk must stay still. Each stop requires five new valid frames from the
   expected calibrated camera; an unobstructed local patch and calibration identity
   are enforced before and during this check.
4. **GO home.** The arm moves only to home and holds. Studio then waits at least
   0.5 s and reads five simultaneous stationary samples of both arms' feedback, held
   references and output, and both jaw openings. It saves the resting left encoder
   angles, the jaw opening, the table measurement and the predicted heights above the
   desk for three points: the outer fingertip front centre, the inner fingertip front
   centre and the gripper motor centre (`[0, 0, -31] mm` in `openarm_left_hand`).
   The operator reads all three with a ruler and enters them.
5. **GO approach only if home passed.** All three home readings must be within 10 mm
   of prediction (inclusive). If they are, a separate GO moves to the open-hand
   observation pose about 75 mm above the remote, holds, records the same data and
   asks for three more readings.
6. **Return, separately.** Whether the readings passed or not, one more GO runs the
   exact reverse path to hanging. A miss does not allow approach. Stop at any point
   stops; there is no automatic return, and the desk must stay low.

**Pass rule, fixed before the run:** all six readings (home and approach, three points
each) within 10 mm of the corrected prediction. A pass saves `within_tolerance`; a
miss saves `miss`; any interruption saves `incomplete`. Only a pass is evidence for
opening Approach later; the pickup guard is unchanged.

Evidence is written after every step to
`outputs/air_observations/<timestamp>/observation.json`, including the stop
postures, predictions, readings, errors, table summaries and completed legs. No room
photos are stored by this worker.

## Offline result on capture 20261228_022056

The captured starting posture (simultaneous controller sample of 28 December) and the
remote in that capture were planned at two desk heights with the corrected hand. Both
are **reachable**, with the whole round trip and J3 below the 1.533 rad settled cap
(largest settled J3: 1.3533 rad at a 247 mm desk, 1.3816 rad at a 196.6 mm desk;
largest command J3 1.3119 / 1.3342 rad). The smallest predicted room per leg, in mm,
lowest of fits A, B and AB (from `scripts/check_air_approach.py`):

| leg | 247 mm desk top (normal) | 147 mm desk top (normal then lowered 100 mm) |
|---|---:|---:|
| unfold | 139.89 | 139.89 |
| edge | 57.89 | 144.42 |
| above_home | 98.11 | 198.11 |
| home | 41.56 | 141.56 |
| approach | 40.43 | 140.43 |
| back_to_home | 40.43 | 140.43 |
| raise | 41.56 | 141.56 |
| back_over_edge | 98.11 | 198.11 |
| fold | 57.89 | 144.42 |
| lower | 139.89 | 139.89 |

With the desk now at 196.6 mm the same route gives: unfold/lower 139.89, edge 100.78,
above_home 148.51, home 91.96, approach and back_to_home 78.18, raise 91.96,
back_over_edge 148.51, fold 100.78; lowered a further 100 mm, approach is 178.18 and
the smallest leg is unfold/lower at 145.41. Paired MoveIt checks covered 8081 states
at the 247 mm desk and 7864 at 196.6 mm (all three fits, both jaw states, both arms).

Carrying the observed start residual (`[0.00537, -0.01515, -0.00751, 0.01321, 0.008,
-0.00470, -0.01212] rad`) leaves at least 0.0266 rad joint margin and 42.14 mm room
(smallest stress room) on the 247 mm round trip. These are sensitivity checks, not a
bound on tracking during motion.

## Offline checks run

- `scripts/check_air_approach.py --checker <built guide_check>`: the numbers above
  (by default uses the branch worktree's openarm_ros2 as the package root).
- Whole `observe()` state machine on a stand-in station: Stop at each prompt and each
  leg, wrong desk height (247, 196.6, 167.01, 125, NaN), missing reading, reading just
  outside 10 mm at home or approach, discontinuity and non-mirrored return, jaw and arm
  bounds, paired fixtures. Exact reverse and synthetic saved predictions:
  home outer 147.5, inner 147.5, motor 274.0 mm; approach outer 182.9, inner 182.9,
  motor 309.4 mm at a 147 mm desk.
- Loopback Studio HTTP test: each air stage accepts only its typed answer and token;
  Stop at desk, home, read_home, approach, read_approach and return leaves the phase
  stopped and the pickup lock intact. Ordinary GO is refused in this mode.
- With `OPENARM_NO_MOTION=1` the worker refuses before preflight. No real robot command
  was sent for any of these checks.

## Limits and what is not verified yet

- Not run on the real robot. All results are offline.
- Motion-time tracking, stopping distance and the behaviour of the controller when
  Stop cancels mid-leg are untested. The 0.005 rad stillness and 0.02 rad
  predicted-vs-resting gates are acceptance gates for this observation, not measured
  capabilities of the arm.
- The 28 December raised-arm reading puts the motor centre up to 12 mm lower than the
  correction predicts (see `docs/LEFT_HAND_CORRECTION.md`); the mode shows the motor
  centre as a third reading so this can be seen directly.
- Camera drop detection assumes the camera pose and table patch are valid and stable;
  glare, mat movement, a person or object in the patch, stale or repeated frames,
  wrong calibration or a mixed model cause a refusal, not a retry. The guard proves
  frame freshness and calibration consistency, not per-frame exposure controls or
  physical lateral alignment; markers and a fixed reference are still needed.
- Desk travel must reach 80 mm or more below the normal height. If the desk cannot,
  the check refuses before GO. If the normal-height camera check does not confirm the
  247 mm table within 5 mm, end the check with the arm hanging. The earlier recorded
  896 to 846 to 896 session only shows 50 mm and is not a full-travel proof; a new
  single-session normal-lower-return capture and independent fixed-reference check
  are still required (`docs/DESK_VERIFICATION.md`).
- A passing result is one measurement at two poses with the arm stationary. It does
  not validate grasps, descent, loaded hand deflection or any pickup.


## Stop, uncertainty and recovery

- **Worker side.** `pipeline/supervised_goal.py` records each left-arm trajectory
  UUID before sending it. Studio registers that UUID with the Stop helper before it
  allows the send. The worker watches from before send, waits at most 2 s for
  acceptance, and on any interrupt, monitor failure or lost Studio link cancels
  exactly that UUID and waits up to 2 s for the controller's terminal result. It
  never claims standstill: it exits with an error and the next leg cannot run. After
  a successful leg it asks the helper for a fresh standstill proof before continuing.
- **Studio side.** A Stop request is accepted only with `kind: stop`, `confirmed:
  true` and the matching request id. Timeouts, empty/malformed replies, a right-arm
  only answer, a refusal (`return_code != 0`) and a cancel that is acknowledged but
  not executed all stay "not confirmed". The doubt is written to
  `stop_latch.json` in the Studio live directory (`/dev/shm/openarm_studio` by
  default) and survives a Studio restart and a camera restart, which removes only
  the camera's own files there. It does not survive a restart of the computer,
  because that folder is in memory. While it is set, every new run and GO is
  refused, every Stop press asks the helper again, the page keeps STOP visible and
  says "Stop not confirmed", and Escape keeps working.
- **Losses.** The page sends a sign of life every 0.5 s; 2 s of silence during an
  active run asks the helper to stop. The helper sends a beat every 0.3 s; 1.5 s of
  silence or a dead helper latches the doubt, closes the worker's supervisor socket
  so the worker cancels its own goal, and starts a fresh helper to confirm. A
  frozen or killed Studio process loses its helper's parent heartbeat, so the helper
  inside its own systemd scope trips and keeps cancelling until proven. A timeout
  of a Stop wait does not clear a move that was sent but never seen: that move
  stays open for ever and the latch stays too, because acceptance may come later.
- **Documented safe recovery.** If the controller stays silent, press **Stop
  robot** only when both arms hang or are supported. Studio clears the latch only
  if the controller's own log proves that this shutdown switched off both arms.
  Right before the stop Studio notes the one running controller (process number and
  start tick), the log it holds open, that log's inode, size and checksum, and the
  time. Afterwards that process must be gone with no other controller seen, the old
  part of the log must be unchanged, and the new part must hold one switch-off line
  for each arm, later than the noted time, and no switch-on. An older log, a reused
  process number, a shortened, replaced or unclear log, or a new controller is no
  proof. The log shows the command, not the motors' answer or the arm power. Ended or killed
  software is no proof: the latch stays, and the way out is to start the robot
  software and stop it again with both arms hanging. Starting the robot software again switches the motors on where
  the arms are. Do not cut arm power while an arm is raised: it goes limp and falls.
- **Arm power already off.** Only for power that was cut by hand. `POST
  /api/real/power_off` with exactly `{"confirm": {"power_off": true,
  "both_hang_empty": true}, "since": <real.latch_since>}` clears that one Stop.
  `since` ties the two answers to the Stop on the page: a Stop pressed meanwhile
  renews it, and the old answer is refused. 200 means cleared; 409 gives the reason
  and the Stop stays open. It is refused while Studio has a job, a run, a Stop in
  progress or a live Stop helper; while the robot unit is not surely inactive or has
  a queued start; while any robot program runs (controller, MoveIt of the robot,
  launch, robot script, calibration, Stop helper, another Studio); while a CAN packet
  counter moves within half a second; and when any of this cannot be read. A Studio
  start of the robot software waits until the check is over. Nothing is sent on ROS or
  CAN and nothing is started or ended. `held` on `/api/robot/stop` never clears a Stop
  by itself. Software cannot see the power switch: this trusts the operator's two
  answers, so the page asks them one by one and stores neither. A Stop helper that
  still runs without a controller keeps this refused; Studio does not end it here.
- **Fallback.** `scripts/estop.py` (and `scripts/stop.sh`) now always sends a
  cancel-all, uses the action-status QoS profile and waits for the same proof
  before reporting success. A non-zero exit means "not confirmed", not "nothing to
  cancel".

## Installing this change safely (after approval only)

Both arms must be hanging, the desk low, and Studio and the robot software stopped.
Do not mix old and new workers: the camera worker, Studio worker and Stop helper
must be restarted together.

1. Build the corrected `openarm_ros2` worktree into its install directory (see
   `docs/LEFT_HAND_CORRECTION.md`). The native checker takes its shapes and rules
   from that install.
2. In the `robot-integration` checkout that will run Studio, build the collision
   checker (not tracked in git, so every checkout needs its own):

   ```bash
   source /opt/ros/lyrical/setup.zsh
   cmake -S scripts/zero_clearance -B build/air -DCMAKE_BUILD_TYPE=Release
   cmake --build build/air
   ```

3. Save the external cuRobo arm files, then rewrite the left ones with the
   corrected arm. Never rewrite them before the checkout uses the corrected code:
   the old code has no mixed-model check and would plan with a corrected arm but
   the old camera and table.

   ```bash
   cp -a ~/Projects/Work/grasp-candidates/curobo/robot         ~/Projects/Work/grasp-candidates/curobo/robot.before-left-correction
   python3 scripts/curobo_robot.py --arm left --skip-fit
   ```

4. Check every part says `corrected` and the exit code is 0:

   ```bash
   python3 scripts/left_hand_correction.py
   ```

5. Start the robot software, then Studio; confirm preflight agrees on the arm
   model, camera pose and table. Reload the page so the new page script sends
   page heartbeats. Run `python3 -m pytest tests/test_stop_safety.py
   tests/test_scene_guard.py tests/test_studio.py -q` offline before touching the
   robot.

**Rollback:** stop Studio and the robot software with both arms hanging; restore
the previous `robot-integration` checkout, the previous `openarm_ros2` install
folder and the saved `curobo/robot.before-left-correction` folder together; remove
the branch's `build/air` output and any stale `stop_latch.json` only after
confirming no motion is possible. Restart the services and verify
`scripts/left_hand_correction.py` reports the previous consistent set.

## Remaining physical checks before air mode is trusted

- Real controller stopping time and distance after a mid-leg cancel, and whether a
  real controller ever reports a cancel as non-cancelable while still moving.
- How late the real controller can accept a move (the 2 s worker limit and 4 s
  proof attempt are first values, not measured limits), and real systemd scope
  behaviour when Studio's whole service group is killed.
- Real arm/systemd behaviour of the Stop helper under a frozen or killed helper,
  and real browser-tab close behaviour.
- Real camera loss, corrupt frame, repeated frame and wrong-calibration cases on
  the robot with the camera-only desk sequence in `docs/AIR_CAMERA_CHECKS.md`.
- The 0.02 rad hold, 5 mm desk and jaw limits remain unchanged and unvalidated on
  hardware.


## Offline checks for this Stop and camera revision

- `tests/test_stop_safety.py` (29 tests) and `tests/test_scene_guard.py` (17)
  pass with fake processes and fake feedback. They cover every answer shape from
  the review (left only, zero or one cancelled, right only, empty, list, text,
  malformed JSON, no answer, timeout), the same case repeated while the first
  Stop waits, an acceptance more than 2 s late that stays unconfirmed until the
  controller reports a terminal result and both arms are still, helper kill and
  restart, durable latch across restart, browser-loss Stop over HTTP, a camera
  monitor failure during send/acceptance, a camera loss while waiting for the
  helper's rest proof after a leg, a rising desk during live monitoring, an
  operator wait, a supervised send (which cancels the exact goal and blocks
  continuation) and the rest-proof hold, the unchanged pickup lock, and the
  helper's own scope refusal outside its systemd scope.
- Isolated build check (throwaway copies, no live files): all six `openarm_ros2`
  packages build against a freshly built `openarm_can`; the regenerated five
  model artifacts are byte-identical to the branch; the native `guide_check`
  builds; all ten correction parts report `corrected`; the two old plans replay
  as refused (`tests/test_left_hand_correction.py`, 19 passed); the full
  air-approach round trip passes at 247 mm and 196.6 mm desk heights with the
  lowest room 40.43 mm (42.14 mm with the observed start residual), 8081 / 7864
  paired states checked, settled J3 1.3533 / 1.3816 rad.
- Full Python suite in this checkout without optional GPU/Qt dependencies:
  1109 passed, 22 skipped (`tests/test_ffs_depth.py`, `test_health_vision.py`,
  `test_trt_backends.py`, `test_zero_ui.py` need packages absent from the system
  Python). None of these results is a measurement on the physical robot.
