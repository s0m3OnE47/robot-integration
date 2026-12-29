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
  already open between 84 and 88 mm (the observed open width is about 87.8 mm). If it is not, use
  "Open left gripper", below, after the robot software is started. The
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
  scatter rule as the stop gate, and a desk tilted by more than 2 degrees or by more
  than 1 degree away from the confirmed low desk. A rising or tilting desk cancels the
  active goal and blocks continuation. The same checks and Stop also run about five
  times a second while the worker takes its five frames and while it plans.
- The desk was initialized once with **Initialize desk** in Studio (`studio/README.md`). Studio refuses Start without a
  valid saved setup, and the worker checks it again, with the present camera settings. It is the only height reference of
  the run and cannot be left out. It never replaces a live check or a GO. It has no age limit, because the desk is set up
  once; a setup dated in the future is refused.
- The robot software was started by `scripts/openarm_pick.zsh` of this version. It publishes the configured table and
  keeps it. It no longer follows camera runs (`--dynamic`): each remote capture moved the table by a few tenths of a
  millimetre or more, and the 0.1 mm check in preflight then refused the next start. That limit is unchanged.
- **The place of the remote is measured by tape before the robot software is started**, with the desk already low and
  both arms hanging: from the front edge of the desk to the middle of the remote, and from the robot's centre line, marked
  on the desk edge, to the middle of the remote. Nobody touches the remote, desk or camera after that. Best place: 100 to 190 mm
  from the edge and 175 to 200 mm to the left, with its long side pointing straight away from the robot.
- The planning scene must contain the configured static boxes with the right frame,
  position, orientation and dimensions; preflight now fails on a timeout, wrong
  geometry or missing table instead of only checking the object name. MoveIt reports
  objects in its planning frame (`world`), so preflight converts them to
  `openarm_body_link0` first, and only with a transform that the running model's fixed
  joints and live `/tf_static` both give. Missing, moving or conflicting frames refuse.
- **The desk is already low before the motors are switched on.** With the robot software off and both arms hanging, set
  the desk display to 846 mm (table top about 147 mm). Then start the robot software. The desk stays there until the run
  is over, both arms hang again and the robot software is stopped. There is no desk travel while the motors are on.
  At any other height, also the normal one, the first camera check refuses before the first prompt. Do not correct the
  height then: stop the robot software first. The static table config stays the fitted 247 mm value; any unrelated table
  height is refused as an unknown/mixed model.
- The near desk edge in `config/static_scene.yaml` is confirmed (`measured: true`). **Today it is not known at all.** The tape
  readings of 29 December contradict each other: one, taken from the vertical rod that carries the torso, puts the edge at
  about 42 mm from the robot's zero line, the other two at about 105 mm. It is being measured again. `x_near: 0.100` is only a
  placeholder, so preflight refuses, and the path code refuses as well.

### The desk travel by hand is not checked by software

Both the way down before the run and the way up after it happen with the motors off. The software does not see or
verify them. In the model, with the edge at 100 mm, the desk passes the hanging right arm with 22.7 mm of room and the
left arm with 36.3 mm. That is under the 40 mm limit, so `desk_sweep()` still refuses such travel with the motors on
and its limit is unchanged. By hand, one person watches both arms along the whole way and stops the desk if an arm is
closer than expected, swings or touches.

The run does not call `desk_sweep()`, because it contains no desk travel to check. If somebody moves the desk anyway,
the live camera check cancels the move and ends the run. It cannot stop the desk.

### What is lost by not seeing the desk go down in the run

Before, one run saw the desk at both heights with the same camera, so a constant camera error cancelled out in the
80 to 120 mm drop. Now the drop is measured against the saved normal height. This is what covers it:

- five fresh live frames must be 80 to 120 mm below the saved normal height, and within 5 mm of the saved low height,
  both with scatter, on the fitted plane and on the central patch, with the tilt changed by 1 degree at most;
- the saved setup must have the same camera calibration, arm model and camera settings;
- the operator confirms 846 mm on the desk display, which does not depend on the camera;
- the tape readings of the remote must agree with the camera within 10 mm, taken together. This is the only check that sees
  a camera turned or shifted sideways;
- the home stop has more than 130 mm of predicted room before anything goes closer.

**The ruler readings do not prove the camera height.** The predicted height of the hand above the desk uses the desk
height that the camera reports. So a height error of the arm in the same direction can hide a camera height error. Example:
the camera reads the desk 20 mm too low and the arm sits 12 mm too high. The ruler then differs by 8 mm and passes. With an
arm error of up to 12 mm, the size seen on 28 December, a camera height error of up to 22 mm can pass there. What limits the
camera height is the 5 mm window around the saved low height plus the desk display, not the ruler.

What stays open:

- A camera turned by less than about 3 degrees, or shifted sideways by less than 10 mm, passes the tape check. In the model
  a turn of 3 degrees moves the remote by 9.9 mm.
- The tape check uses the configured front edge at 100 mm from the robot, and the real edge is not known (see above). Every
  millimetre of error in the edge goes straight into the reading from the edge, so this check means nothing until the edge is
  confirmed. Preflight refuses the run until then. Nobody has checked the centre mark either.
- The software cannot see whether the desk moved between switching the motors on and pressing Start, or whether the tape
  was really used before power. Only the operator's answers cover that.

- **A camera turned about the remote itself passes the tape check.** One point cannot show a turn about that same point. The
  other end of the remote would hardly help: it is about 65 mm from the middle, so a turn of 8 degrees moves it by only 9 mm.
  A second tape point must lie at least 300 mm away, where 10 mm is about 2 degrees. It is not built. The heading that the
  remote search gives cannot stand in for it, because it comes in steps of 30 degrees.
- **Write the tape readings down before opening any picture tool.** A click on the live picture, the 3D view, the depth
  picture or a dry pickup run on the main page shows where the camera sees the remote. Numbers copied from there prove
  nothing. From Start until the readings are accepted or the run ends, the server refuses all of them, live and recorded, in
  every tab, and the page clears what it already showed. It cannot undo a look before Start, a photo of the screen or
  somebody opening the capture files by hand. After a refused reading the run is over and the tools answer again, so the
  same rule holds before the next try: new tape readings first. The plain left and right pictures and the camera calibration
  stay available. With both, somebody could still work the place out by hand.

If the camera, head or desk was touched, initialize the desk again.

## Sequence

1. **Low desk first.** Before any prompt, five camera frames must show the desk at the saved low height (see above). From
   then on every live check keeps the desk inside a 5 mm window, also while waiting for an answer, during later captures
   and while planning.
2. **Confirm.** The operator confirms the display at 846 mm, lowered before the motors were switched on. Anything else is
   a Stop.
3. **Place of the remote.** One visible remote is located from a fresh capture. The operator enters the two tape readings, from
   the front desk edge and from the centre line, and confirms that they were taken before the robot software was started.
   **The page does not know the camera's place yet:** the worker sends it only after both readings are in and agree. Studio
   refuses every picture tool that could give it away until then. More
   than 10 mm apart, or no such confirmation, ends the run. The refusal says that they differ, not by how much or which way,
   so nobody can type the readings again to fit. The next try needs a new run with a new picture. The motors
   are on now, so the page says not to reach in. No leg can start here: the first GO is a separate, later step.
4. **Whole path checked before moving.** A top-down observation pose 75 mm above the remote is solved, on the low desk
   where it lies. Outbound legs `unfold`, `edge`, `above_home`, `home`,
   `approach`; return legs `back_to_home`, `raise`, `back_over_edge`, `fold`, `lower` are the exact reverse. Every leg is
   checked for speed and acceleration, held-command continuity, both arms paired in MoveIt, command and settled encoder
   limits (including the 1.533 rad J3 settled cap) and every fit A, B and AB with the observed start residual carried as
   a stress case. The desk is taken at its highest observed point plus 5 mm. A minimum predicted room of 40 mm (the
   transit clearance) is required everywhere, also for the hanging right arm. The camera view is checked as well, see
   below.
5. **GO home.** First the operator ticks that nothing sticks out 30 mm or more sideways from the left hand, on either side.
   Without the tick the page, Studio and the worker all refuse this first GO. The arm moves only to home and holds. Studio then waits at least
   0.5 s and reads five simultaneous stationary samples of both arms' feedback, held
   references and output, and both jaw openings. It saves the resting left encoder
   angles, the jaw opening, the table measurement and the predicted heights above the
   desk for three points: the outer fingertip front centre, the inner fingertip front
   centre and the gripper motor centre (`[0, 0, -31] mm` in `openarm_left_hand`).
   The operator reads all three with a ruler and enters them.
6. **GO approach only if home passed.** All three home readings must be within 10 mm
   of prediction (inclusive). If they are, a separate GO moves to the open-hand
   observation pose about 75 mm above the remote, holds, records the same data and
   asks for three more readings.
7. **Return, separately.** Whether the readings passed or not, one more GO runs the
   exact reverse path to hanging. A miss does not allow approach. Stop at any point
   stops; there is no automatic return, and nobody moves the desk while the motors are on.

**Pass rule, fixed before the run:** all six readings (home and approach, three points
each) within 10 mm of the corrected prediction. A pass saves `within_tolerance`; a
miss saves `miss`; any interruption saves `incomplete`. Only a pass is evidence for
opening Approach later; the pickup guard is unchanged.

Evidence is written after every step to
`outputs/air_observations/<timestamp>/observation.json`, including the stop
postures, predictions, readings, errors, table summaries and completed legs. No room
photos are stored by this worker.

## The arm must not hide the desk from the camera

Every live check needs an open view of one patch of the desk, 300 x 400 mm around the point 450 mm in front of the robot. For
some places of the remote the hand comes in front of that patch near the end of the approach. The check would then cancel the
move with the arm raised. So before the first GO, `pipeline/air_visibility.py` draws the left arm into the camera picture at
every sample of the way out and runs the same desk check on it. The way back is the exact reverse, so the same pictures cover
it. If one picture fails, the run is refused while both arms hang, and the page says where to put the remote. The desk check
is not paused and the arm is not masked out of it.

- The arm is drawn from its collision meshes, for fits A, B and AB, at rest and with the observed start offset.
- It is drawn 25 mm larger on every side for fit B, which the arm aims with, and 20 mm larger for the outer cases A and AB.
  The way to home is the same for every remote and allows 54 mm or more. The last leg at the usual place allows 48 mm or more.
- Desk points that only the left of the two cameras can see count as hidden.
- An arm pose that is not a number, or is infinite, is refused by the view check itself.

### What the drawing leaves out

Only the left arm, its hand and the open jaws are drawn. **Not drawn: a wrist camera, any camera or holder on the hand, cables,
and the operator. The right arm is not drawn either**; it hangs and is watched to stay still. Neither the configuration
nor the robot model has a wrist camera on the left hand, but they cannot show what is really mounted. A part that sticks
out 30 mm sideways from the hand can hide the desk near the end of the approach. That is why the operator has to tick that
nothing does before the first GO. A tick is a promise by a person, not a measurement. The tick asks for both sides, because the side
that matters while the arm passes the desk is the one towards the right arm, not the one that looks like the outside.

### Small camera and joint errors together

The home stop of this route is 50 mm nearer to the robot than the home of pickup and the other tools: `air_path.HOME_XYZ` is
(0.25, 0.30, 0.30) m, `unfold.DEFAULT_HOME_XYZ` stays (0.30, 0.30, 0.30) m. With the old home the hand passed so close to the
patch that errors which the other checks let through could hide the desk, and no margin could cover them. All 128 ways to put
the same error, plus or minus, on the seven joints were tried with the hand at its real size. The number is how many of them
hide the desk for at least one fit, at the usual place of the remote and on every leg of the way out:

| camera error that the tape check lets through | old home, 0.01 rad | old home, 0.02 rad | home now, 0.01 rad | home now, 0.02 rad |
|---|---:|---:|---:|---:|
| none | 0 | 9 | 0 | 0 |
| turned 2.9 degrees to the robot's left | 38 | 47 | 0 | 0 |
| turned 2.9 degrees to the right | 0 | 0 | 0 | 0 |
| shifted 9 mm to the robot's left | 31 | 42 | 0 | 0 |
| shifted 9 mm to the right | 0 | 0 | 0 | 0 |
| shifted 9 mm forward | 0 | 7 | 0 | 0 |
| shifted 9 mm back | 0 | 8 | 0 | 0 |

The corners of the area 200 to 300 mm ahead and 170 to 200 mm to the left, a little wider than the advised one, each with the
remote turned by -20, 0 and 20 degrees, also give 0 of 128 in every case at 0.01 and 0.02 rad. At desk heights of 142 and
152 mm the usual place and the corner nearest to the patch, 300 mm ahead and 170 mm to the left, give 0 at 0.02 rad.
The advised corners themselves, 175 mm to the left, and the tightest advised places, 280 and 290 mm ahead turned by 10 degrees
at a 142 mm desk, give 0 at 0.02 rad too.

**Why 25 and 20 mm.** Outside the advised area these errors can still hide the desk: at 300 mm ahead and 160 mm to the left,
where the hand only allows 15 mm for A, 2 of 128 do at 0.02 rad. No tried place that allows 19 mm or more for A gave any. The margin
refuses the first kind while both arms still hang. The tightest advised place allows 25 mm for A, 28 mm for AB and 36 mm for B.

Errors were tried one kind of camera error at a time, equally large on all joints. A turn and a shift together, or a camera
that is tilted, were not tried. If the desk is hidden after all, the live check cancels the move and the arm stays raised.

Result with the starting posture of 28 December, the same for the desk at 142, 147 and 152 mm. ok: the whole last leg keeps the
patch in view at all three heights. Otherwise the run is refused. "Turned" is the remote seen from above, away from pointing straight ahead, plus to the robot's
left. About 25 samples of the last leg were drawn for each place; the run itself draws every one.

| middle of the remote, from the robot | not turned | 20 degrees | -20 degrees |
|---|---|---|---|
| 200 mm ahead | ok from 140 mm left | ok from 140 | ok from 140 |
| 225 mm ahead | ok from 140 | ok from 140 | ok from 140 |
| 250 mm ahead | ok from 140 | ok from 160 | ok from 140 |
| 275 mm ahead | ok from 160 | ok from 170 | ok from 140 |
| 300 mm ahead | ok from 170 | ok from 160 | ok from 170 |

**The advised area is 200 to 300 mm ahead and 175 to 200 mm to the left, turned by 20 degrees at most.** It passed on a finer
grid of 10 x 5 mm, turned by -20, -10, 0, 10 and 20 degrees, at all three desk heights. At 170 mm to the left that finer grid
found two refusals that the table above steps over: 290 mm ahead, turned 10 degrees, with the desk at 142 and at 147 mm.
That is why the page says 175 mm and not 170 mm.

Outside the advised area, desk at 147 mm: turned 45 degrees, every place from 150 to 210 mm to the left passed, and 225 and
250 mm ahead were refused at 140 mm. Closer to the centre line, 60 to 120 mm to the left, everything from 250 mm ahead on was
refused; at 200 mm ahead it passed when not turned or turned by -20 degrees.

This is a model, not a measurement. The real behaviour of stereo depth at the edge of the hand is covered only by the
margin. Because a hidden patch still cancels the move, a wrong model means a Stop with the arm raised,
not a blind arm.

## Offline result with the desk low from the start

From `scripts/check_air_approach.py`: near edge 100 mm (**a placeholder, the real edge is not known**), the starting posture of 28 December and the
remote of capture 20261228_022056 moved down with the desk. No capture with the desk low and the remote on it exists yet.
The smallest predicted room per leg in mm, lowest of fits A, B and AB, against the desk plus 5 mm:

| leg, and its way back | desk top 142 mm | 147 mm | 152 mm |
|---|---:|---:|---:|
| unfold, lower | 78.89 | 78.89 | 78.89 |
| edge, fold | 119.82 | 115.14 | 110.47 |
| above_home, back_over_edge | 201.35 | 196.35 | 191.35 |
| home, raise | 141.08 | 136.08 | 131.08 |
| approach, back_to_home | 74.53 | 74.60 | 75.40 |
| hanging left arm | 78.97 | 78.97 | 78.97 |
| hanging right arm | 65.36 | 64.75 | 64.40 |

Paired MoveIt states checked: 7549, 7528 and 8410, none refused. Smallest stress room 76.20 mm, smallest joint margin 0.0197 rad
for a command, 0.0134 rad settled and 0.0266 rad with the start offset, all at the hanging start. Largest settled J3 1.102 rad.
Expected ruler heights at a 147 mm desk: home outer 147.5, inner 147.6, motor 274.1 mm; approach outer 82.4, inner 82.4, motor 208.9 mm. The page shows the prediction for the measured posture.

If the tape puts the near edge somewhere else, only the room near the edge changes (`--near-edge`). Lowest of the three desk
heights and of all fits, in mm. Every value also passed the paired MoveIt check:

| leg, and its way back | edge 100 mm | 105 mm | 107 mm | 110 mm |
|---|---:|---:|---:|---:|
| unfold, lower | 78.89 | 83.89 | 85.89 | 88.89 |
| edge, fold | 110.47 | 112.29 | 113.02 | 114.14 |
| above_home, back_over_edge | 191.35 | 191.35 | 191.35 | 191.35 |
| home, raise | 131.08 | 131.08 | 131.08 | 131.08 |
| approach, back_to_home | 74.53 | 74.53 | 74.53 | 74.53 |
| hanging left arm | 78.97 | 83.97 | 85.97 | 88.97 |
| hanging right arm | 64.40 | 69.39 | 71.39 | 74.39 |

The joint margins do not depend on the edge.

**An edge nearer to the robot is refused.** At 40, 42, 45 and 50 mm the check ends with "Stationary right arm too close to the
table", before any prompt for a GO. Predicted room in mm with the desk at 147 mm (checked against 152 mm), 40 mm needed:

| edge | hanging right arm | hanging left arm | unfold, lower |
|---|---:|---:|---:|
| 40 mm | 5.5 | 20.5 | 18.9 |
| 42 mm | 7.4 | 22.4 | 20.9 |
| 45 mm | 10.4 | 25.4 | 23.9 |
| 50 mm | 15.2 | 30.3 | 28.9 |
| 75 mm | 39.9 | 54.0 | 53.9 |
| 80 mm | 44.9 | 59.0 | 58.9 |

The other legs keep more than 70 mm at every one of these edges. So with this posture the air check needs an edge at about
76 mm or farther. **This refusal works only if the configuration holds the real edge.** With 100 mm configured and a real edge at
42 mm, the software would show 58 mm more room there than there is. That is why nobody may set `measured: true` on a guess.

## Earlier result with the desk lowered during the run (replaced)

Near edge 161 mm, capture 20261228_022056. Kept as history. The run no longer works this way.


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

- `tests/test_air_faults.py`: the faults found in the review of the first low-desk version, each of which must refuse now:
  remote places that hide the desk, a table moved by a camera run, a turned or shifted camera, a tilting desk, Stop or a
  rising desk during captures and planning, a slow `/tf` sender, a camera place that reaches the page too early, a first GO
  without the tick about the left hand, an arm pose that is not a number, a Stop during the MoveIt check. A setup from the future is in `tests/test_desk_session.py`.
- `tests/test_tape_first.py`: the camera's place of the remote stays hidden until the tape readings are accepted. It asks every
  picture tool, live and recorded, at each step from Start on, also when the answer was already being made at Start, and
  presses Stop meanwhile. With Chrome or Chromium installed it also checks the real page in two tabs: what a click had
  shown before Start is cleared, and the tools return after acceptance or Stop.
- `tests/test_air_return.py`: Lower after a Stop from every part of the route, a second Stop at every step and the new try
  after it, a hand on the arm, an arm sunk too low, desk not low or rising, lost camera, old readings, unconfirmed edge,
  failed preflight, double click, second tab, page reload in a real browser.
- `tests/test_jaw_open.py`: Open left gripper with a stand-in finger and controller: step size and push, friction, an
  obstacle, a jumping or wrong-way reading, the time limit, Stop at every step, lost camera, desk rising, old readings,
  either arm moving, missing tick, double click, second tab, page reload in a real browser.
- `scripts/check_air_approach.py --checker <built guide_check>`: the numbers above
  (by default uses the branch worktree's openarm_ros2 as the package root).
- Whole `observe()` state machine on a stand-in station: Stop at each prompt and each
  leg, wrong desk height at the start (247, 196.6, 167.01, 152.1, 141.9, 125, NaN), desk
  moving or rising before and during the legs, missing or wrong saved setup, missing
  confirmation, wrong or missing tape readings, hidden desk, unconfirmed near edge, missing reading, reading just
  outside 10 mm at home or approach, discontinuity and non-mirrored return, jaw and arm
  bounds, paired fixtures. Exact reverse and the
  predictions above.
- Loopback Studio HTTP test: each air stage accepts only its typed answer and token;
  Stop at desk, place, home, read_home, approach, read_approach and return leaves the phase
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
- While the camera takes the picture of the remote it sends no live picture. The desk is then checked on that picture itself
  and on the first live picture after it, not in between. Stop works all the time. Both arms still hang.
- Stop also ends the separate program that asks MoveIt about collisions. It is killed when the worker sees the Stop, and the
  system kills it when the worker itself is killed.
- Tools that a person starts by hand (`fold_arm.py`, `bend_elbow.py`, `goto_zero.py`, `fiducial_calib.py`, `droop_sweep.py`,
  `droop_sweep_fk.py`, `joint_probe.py`, `openarm_smoke_move.py`, `table_touchoff.py --execute`) do not measure the desk. They
  now say so before they move, with the height they assume: the configured 247 mm, for the touch-off the height of its camera
  session. A higher desk would be hit. Each of them moves only after a typed GO and refuses while `OPENARM_NO_MOTION` is set. `run_instruction.py --execute` refuses without a desk measured for that run (`--run-table`).
- Preflight listens for 6 s for a second sender of the robot's frames. A sender that repeats more slowly can be missed.
- Finding the remote on the low desk was checked only by geometry: it stays well inside the camera picture. No picture of
  it exists yet.
- **After a Stop with the arm raised, Lower the arm refuses.** It plans for the normal 247 mm desk height. With the edge
  at 100 mm it finds no way down from any raised pose of this check, and at the approach stop the hand is already below
  that height. **After the Stop nothing watches the desk height any more**, because Stop also ends the program that did. The
  page says so. Nobody moves the desk while the arm is raised. The arm keeps holding. The way out is **Lower after a
  Stop**, and by hand where that finds no way (see "Lower after a Stop" below).
- At the normal desk height the edge at 100 mm also refuses the unfold of pickup and bench runs. Nothing was relaxed.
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
  the arms are. Do not cut arm power while an arm is raised, unless two people bring it down as described in
  "Lower after a Stop": it goes limp and falls.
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

## Lower after a Stop

A separate choice in Studio (`scripts/lower_in_air.py`, `pipeline/air_return.py`) for one case: First approach in the air
stopped, the left arm is raised, and the desk is low. It opens or closes no gripper and never asks for desk travel. It has never run on the robot.

### What the arm does between Stop and the next GO

| Situation | What the motors do | What the arm does | What the person does |
| --- | --- | --- | --- |
| Stop, robot software keeps running | hold where the arm was measured at the Stop | sinks once more by the amount of its own weight, then stays | watches. Does not hold, push or switch anything off |
| Another Stop later, during a move | the same again | sinks once more | the same |
| Another Stop while nothing moves | go on holding | stays | the same |
| Robot software or arm power off | nothing | **goes limp and falls** | only with the arm carried, see below. Studio refuses Stop robot while the arm reads as raised |
| Motors on again | hold where the arm is at that moment | does not go back up or to zero | keeps clear. Studio then sees the arm where it is |

Read from the controller and driver code and from the droop model, not measured on the robot. How far the arm sinks depends
on the pose. At the approach stop the model says the hand loses about 27 mm of room with one Stop.

### Steps

1. If Studio says that Stop is not confirmed, press Stop until it is. While a Stop is open this choice is refused. It clears no Stop itself.
2. Leave the desk, the arm and the robot software as they are. Choose **Lower after a Stop**, tick the three safety points, press Start.
3. The program runs the start checks of the air check: CAN, joints, model, camera place, collision world and a **confirmed
   near edge**. Then it reads both arms at rest, reads five new desk heights and compares them with the saved low height. From here on every
   live picture must show the desk low, while it plans, while it waits for GO and on every leg.
4. It plans from the joints and the held command read just now, never from the last command of the stopped run. It goes on
   along the known route: home, above home, over the edge, behind the robot, hanging. If the direct way does not pass, it tries
   to begin with a step back up. Each way is checked as in the air check: 40 mm room for all three hand fits, joint
   limits, hold tolerance, both arms against each other and the desk, and the camera view of the desk.
5. The page shows the closest gap of every part and asks for **one GO** and the tick that nothing sticks out of the left hand. That one GO covers the
   whole way down. The joints and the gap are compared again after every part.
6. It ends as "Hanging confirmed" only when the live joints say so. Then stop the robot software before anybody moves the desk.

Stop works all the time. The page that pressed Start must stay open: when it is closed or reloaded, Studio stops the run after
about two seconds. After a second Stop the arm holds again and the same choice can be started again. Refusals before GO send
the arm nothing, so it does not sink from them.

### When it refuses

It refuses, and nothing moves, when: the edge is not confirmed or another start check fails; the desk is not low, moves, or the camera is lost; joint readings are old; the right arm does
not hang; the left arm does not rest within 0.02 rad (1.1 degrees) of where its own weight would leave it (somebody or something touches it); the left jaw is
under 84 mm; or no checked way exists.

Offline, with the remote at its last measured place, the desk at 152 mm (147 mm plus drift) and an edge at 100 mm, 45 places on the route, nine on each part,
were tried after one Stop. Two of them still hang, the other 43 have a checked way, with the real two-arm collision check and the
camera view included. The smallest room was 47.7 mm, at the lowest point. **A second Stop at the lowest point is
refused** (the hand has sunk to under 40 mm of room), and so is a third one half way down. An edge nearer than about 76 mm refuses at Start.

### By hand, with two people, when there is no checked way

The desk stays where it is.

1. One person stands beside the arm, never under it, and carries it with both hands: one under the upper arm, one under the forearm.
2. Only when they say that they carry the full weight, the second person switches the arm power off. The arm goes limp.
3. They lower it slowly, clear of the desk and its edge, until it hangs.
4. Leave the arm power off until the robot software is stopped. With power back the motors answer again while the software
   still commands the old raised pose. Whether they would then move is not tested.
5. Press Stop robot. Expect it to refuse with "reads as raised": without power no motor answers, and the driver goes on
   reporting the last angles, from before the arm was lowered. That refusal stays, because an old reading must not
   count as proof that an arm hangs.
6. Look: do both arms really hang? Then run `zsh scripts/teardown.sh` in a terminal in the robot-integration folder. It
   does not look at the joints, so your own look is the check.
7. If a Stop is still open, use "Clear the open Stop". Only now may the arm power come on again. If no Stop was open,
   the page may go on saying "Arm raised" until Studio is restarted.

If the right arm is raised too, a third person carries it in the same way before the power goes off: the arms go limp
together. This is the way for every refusal with the arm raised, not only for a missing way down.

Step 5 was checked offline with the installed CAN library and simulated motors: angles raised, answers cut, 2000 more
control cycles, and the raised angle was still reported.

This has not been practised. Try it once with the arm low and an empty hand before the first real run.

## Open left gripper

A separate choice in Studio (`scripts/open_left_gripper.py`, `pipeline/jaw_open.py`). It opens the left jaw to about 87 mm, so
that the air check, which needs 84 to 88 mm, can follow. No arm joint is commanded and the right gripper is not touched.
It has never run on the robot.

### Order

1. Robot software off, both arms hanging: lower the desk to 846 mm, take the tape readings, write them down.
2. Start the robot software. Take care that the left gripper is empty.
3. **Open left gripper**: tick the three safety points, press Start, tick that the gripper is empty, press GO. About 11 seconds.
4. Leave the robot software on. Start **First approach in the air**.

### What it checks and does

- The same start checks as the air check, with the **confirmed near edge** and the saved desk setup. Both arms must hang and rest, the
  desk must be proven low, and its height is watched until the end.
- Before GO: the hand with every jaw width up to fully open must keep 40 mm to the desk, and the two arms are checked against each other.
- The gripper has no speed or force setting. So the command goes ahead of the live finger in steps of 0.4 mm, ten times a
  second (4 mm/s per finger, the speed of the supervised closing), and never more than 1.2 mm ahead. That is a push of about 10 N per finger, the
  least grip force Studio uses. Calculated from the motor stiffness, not measured.
- Before and after every step: Studio connected, camera and desk height, readings younger than half a second, both arms
  where they were at GO with an unchanged held command, right jaw unchanged. Anything else ends it.
- It stops when the jaw does not move for half a second under 84 mm, when the reading jumps or goes the wrong way, and after 25 seconds. On a
  stall the push is taken away. Friction above about 10 N looks like an obstacle and refuses. The limit is not raised for it.
- It ends as open only when a **new resting reading** says 84 to 88 mm and both arms still hang. The page shows that number. A jaw that is
  already open is only reported. Nothing moves then.

### Stop, power off and on

| Situation | What the jaw does |
| --- | --- |
| Stop while it opens | the last small step is cancelled and the motor holds where the fingers are. The proof of standstill covers both arms and that no gripper command is active. It does not measure the fingers. In the worst case the last command is 1.2 mm ahead, with 10 N |
| Page that pressed Start closed or reloaded | Studio stops the run after about two seconds |
| After it finished, robot software on | stays where it is, held by the motor |
| Robot software or arm power off | limp. Only friction keeps it open. It can be pushed closed, and whether it stays open by itself is not tested |
| Motors on again | holds the opening it has at that moment. It does not go back to 87 mm |

So the air check can follow directly with the motors left on. After power off and on it may still work: the air check reads the
jaw again and refuses under 84 mm. Then use Open left gripper once more.

## Installing this change safely (after approval only)

Both arms must be hanging and Studio and the robot software stopped.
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
