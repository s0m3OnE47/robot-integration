# Weighing the held object in OpenArm Studio

Status: 28 Dec 2026. Built and checked offline (simulated arm, stand-in scripts, Studio on
port 8766 with simulated data). It has **never** moved the real arm or written to CAN.
"Putting it live" at the end lists the exact steps and what the first supervised run must check.

## What this adds

1. **"Pick up for real" uses the name in the Object field.** Type `mouse` and the supervised
   pickup, its live dry run and its messages all concern the mouse. One name per run, up to
   80 letters, digits, spaces or hyphens. See [Part A](#part-a-any-object-in-pick-up-for-real).
2. **A weight card in Studio.** It shows the held object's weight in grams or kilograms with
   a ± range, a gauge, the load on each motor J1 to J7, the torque each motor needs for this
   weight at this pose, and how much further the fingertips sink. A rough value appears
   whenever the arm holds something still; **Precise weighing** runs a slow guarded weighing
   move (empty reading, lift 25 mm, slow sweep up and down, two passes averaged).
3. **Calibration against a normal weighing scale.** Weigh an object with the precise move,
   type the value from the scale, repeat with three or more objects, then click Apply.
   Nothing is applied without that click.

## Official numbers used

Sources (copied into `~/OpenBot/Shared/weight-indicator/specs/`):

- Motor specifications: <https://docs.openarm.dev/1.0/hardware/specifications/motor/>
- Payload (General): <https://docs.openarm.dev/1.0/hardware/specifications/general/>
- Gripper: <https://docs.openarm.dev/1.0/hardware/specifications/gripper/>

| Motor | Joints | Rated / peak torque | Rated / peak current | Nm per A (at rated) |
|---|---|---|---|---|
| DM-J8009P | J1, J2 | 20 / 40 Nm | 20 / 50 A | 1.0 |
| DM4340 | J3, J4 | 9 / 27 Nm | 2.5 / 8 A | 3.6 |
| DM-J4310 | J5 to J7 (and gripper) | 3 / 7 Nm | 2.5 / 7.5 A | 1.2 |

OpenArm v1.0 payload, **including the gripper**: nominal **4.1 kg** (held one minute with the
arm stretched out) and peak **6.0 kg** (3 s move, held 1 s). Aniket's 5 kg sits between the
two, so it is a short load, not a weight to carry around. The card says this next to the
gauge and links to the ratings.

The motors report **torque** (calculated inside the motor from its own current), not amps.
Amps on the card are calculated back from torque and marked "Calc. A".

## How the weight is worked out

Code: `pipeline/held_weight.py` (estimate and sag), `pipeline/motor_specs.py` (ratings),
`pipeline/weight_feedback.py` (passive listening), `pipeline/weighing.py` (poses and guarded
move), `pipeline/weight_calibration.py` (scale fit), `pipeline/weight_sim.py` (offline arm).

1. Read joint angles and torque of J1 to J7. `/joint_states` effort for J1 to J7 is the torque
   the motor reports; the gripper's effort there is always 0 and is not used.
2. Subtract what the empty arm needs at the measured angles (from the robot model) and the
   difference between the empty and loaded torque at the same commanded pose.
3. Each joint's lever arm for the object is taken from the arm geometry. The weight is the
   friction-weighted best fit over all joints, using the 95 % error bars below as weights.
   Unusable joints (no leverage, or disagreeing) are dropped or refuse the reading.
4. The same model gives **extra sag**: how many millimetres the fingertips sink from this
   weight, over and above the arm's own sag (`extra_sag_mm` in the result, also
   `held_weight.sag_mm`). It is not wired into Arjun's sag or clearance code.

### Why there is always a ±

From the 38 recorded rests of 28 Dec: friction leaves 0.4 to 1.3 Nm unexplained in J1 to J4
and about 0.1 Nm in J5 to J7. The 95 % half-width combines that friction, the motor torque
step, a possible 10 % torque scale error and an object centre up to 3 cm from the estimated
spot. In the simulated arm this is roughly 46 g at no load and 63 g at 250 g with the hand
level, rising to about 130 g at 1 kg and 210 g at 2 kg. One quick reading has a larger range
because it cannot average friction out. **No state shows a number without its ±.**

Calibrated results add the calibration's own leave-one-out error, so a calibrated card can
show a wider ± than the raw reading. That is intended: the range is the estimate of truth,
not a claim that calibration makes every reading exact.

### Quick value and precise weighing

| | Quick value | Precise weighing |
|---|---|---|
| When | whenever the arm is on and holds still | button in the card, in a supervised step |
| Input | passive frames of `/joint_states` for the current pose | empty references, then two slow passes in both directions at the same command |
| Empty reference | none; labelled "arm model only, no matching empty reading" | both poses read once per session before weighing |
| Calibration | **not applied** (labelled "Not calibrated") | applied if you have clicked Apply |
| Typical use | a rough number to know whether to proceed | the value to compare with a scale |

Precise move (`scripts/weigh_object.py`, `pipeline/weighing.py:measure`):

- Runs through the same `SafeExecutor`, speed scale and typed GO as "Measure the arm".
- Needs an empty hand and the session's empty references for `level` and `down`. If they are
  missing it refuses; nothing moves.
- After the grip: reads a coarse value, lifts 2.5 cm, checks again. If the upper estimate is
  over the limit it holds position or lowers back 2.5 cm and says it is too heavy, with no
  weighing sweep. An object already too heavy before the lift is not lifted.
- Slow sweep of 16 mm up and down through the same joint angles; the two middle readings
  (one from each direction) are averaged so friction cancels.
- Light objects: hand level. Above 800 g (or an upper estimate over 800 g): hand pointing down.
- Limits in this first version: **0.8 kg with the hand level, 2.0 kg in total**, and sooner if
  any motor reaches rated torque or the load guard finds less than 80 mm clearance.
- `LoadGuard` checks both the empty and the fully loaded settled pose along every point of the
  path: joint limits, table and obstacle clearance with the object envelope, and rated torque.
- After weighing the arm stays raised and keeps its grip. **Unload** asks for GO and opens
  the gripper only after you confirm you support the object; the arm itself stays still.
  Since the combined-Studio update it also needs two separate tick boxes: the arm is
  stationary and the object is supported outside the gripper and its reach. The script checks
  two fresh samples at least 0.8 s apart for an unchanged command, joint position and jaw,
  then asks for GO, opens, and confirms the jaw reached open before Studio marks Unload done.
- **Safe recovery state.** Before a hand-loading or pickup step starts, and before a pickup's
  first GO, Studio saves a small `outputs/weight/recovery.json` saying only that the hand may
  hold something. It never contains object geometry. A refused weighing, Stop, robot-off
  status, error or Studio restart keeps it. While it is active, Empty, Load by hand and pickup
  start are refused; **Unload** remains available with the two confirmations, and needs no
  empty reading. It clears only after a confirmed open or a completed empty reading. New
  pickups are also refused while it is active.
- In hand-loading mode the arm opens at the level loading pose. When you let go the hand sinks
  about 7 mm per 100 g. Support the object outside the jaws, keep fingers clear, and step away
  before GO. The card and the GO message say this before the gripper closes.
- Two ways in: **Load by hand** (no pickup needed), or **Weigh after pickup** (only after a
  verified Full pickup of the object the operator confirmed). From the combined-Studio update
  the envelope (`size_m`, pose in the grasp frame, finger opening) is written by the pickup
  script as `STUDIO_HELD` from the actual capture and executed grasp for the confirmed target
  token, and is never taken from a dry run. A dry run of another same-name object, a missing
  target, a wrong token or segment, or a finger opening that differs from the record at
  weighing is refused before motion.
  The left pickup lock still refuses every Approach and Full pickup, so today only hand loading
  can run on the robot; that path has never run on hardware either.
- **Poses.** `level` (also the hand-loading pose) and `down` are now stored joint poses:
  left level `[47, 0, 0, 109, 0, 0, -21]`, right level `[-46, 0, 0, 107, 0, 0, -21]`; left
  down `[-17, -71, 68, 109, -71, -22, -80]`, right down is its mirror. `LoadGuard` checks
  every fit of the left-hand correction with the real hand points, adds the object's torque to
  the arm bend, and accepts the measured box envelope for pickup weighing. Checked lowest room
  on the real scene in `tests/test_weighing_room.py` is at least 100 mm over every sweep,
  25 mm lift and level-to-down transit, at 0 and full load.

### States on the card

| State | Meaning | Number shown |
|---|---|---|
| Robot off | robot software is off or not reporting | no |
| No reading | no complete fresh set of motor readings | no |
| Empty | empty-hand reference holds, uncertainty includes zero | estimate with ± |
| Too light to weigh | uncertainty includes zero for a held object | estimate with ± |
| Ok | within 0.8 kg and under 80 % of rated torque | estimate with ± |
| Heavy | upper estimate near the limit or a motor at 80 % rated; keep the hand down | estimate with ± |
| Too heavy | over the pose limit or any motor at rated torque; no weighing sweep | estimate with ± |
| Unreliable | joints disagree, arm moving, grip changed (possible slip), motor warmed by more than 10 °C since the empty reading, or frozen/invalid feedback | no |
| Old reading | Studio has not received fresh data for 2 s (or the sample is over 2 s old) | no |

The card colours its gauge and motor shares green, amber at 80 % of rated torque and red at
100 %, based on the most loaded motor. Each motor row shows torque now, torque needed for
this weight at this pose, share of rated, share of peak, calculated amps and temperature.
One line names the motor that limits the present pose and the added load it can take by rated
torque alone. Amps are calculated from torque, never measured as current.

The dialog closes its live value on `visibilitychange` or after 2 s without a successful
refresh, and disables the action buttons while data is stale.

## Calibration

Code: `pipeline/weight_calibration.py`, `studio/weight.py`, calibration tab in
`studio/static/weight.js`. Stored per arm in `outputs/weight/<arm>.json`; Studio uses the
left arm. Every saved pair carries date, arm, pose, temperature and object name.

1. **Read empty hand.** Once per session, before any object. Two poses, both directions.
2. **Weigh an object.** Use the precise move. Studio records the raw robot value and
   **locks** it. The lock cannot be overwritten by another weighing; use the locked value or
   discard it.
3. **Enter the scale value** in grams. The pair is saved. Repeat with any objects, in any order.

- From **3 objects** the proposal is a scale factor and offset (`scale = gain × robot + offset`),
  fitted to all pairs that fit. From **5 pairs** there is also a separate fit per pose that
  has enough examples; the pose fit is used when present, otherwise the combined one.
- Error shown for each pair is **left out of its fit**: every replicate of that object name is
  removed before fitting, so it is an error on an object not used for the fit, not a
  training error.
- **Next weight to try** is the middle of the largest gap in the weighed range for the pose.
  Values outside the fitted range are marked "Outside the calibrated range" (empty hand and
  over-limit readings are not).
- **Apply calibration** is the only thing that turns a proposal on. Undo restores the previous
  state. Removing one bad pair turns calibration off until you apply again.
- Without any applied calibration everything still works, marked "Not calibrated".
- The demo simulator stores its pairs under `outputs/weight/demo/<random>/`, so simulated
  pairs can never enter real calibration.

## Part A: any object in "Pick up for real"

Code: `pipeline/pick_target.py`, `scripts/auto_session.py`, `scripts/run_instruction.py`,
`studio/real_pick.py`, `studio/engine.py`, `studio/static/app.js`, `studio/static/index.html`.

- One object name per run: letters, digits, spaces and hyphens, at most 80 characters, passed
  as separate command line arguments (never through a shell). `mouse` works with no new code.
- The live dry run counts only if it was for the same name; a remote dry run does not
  authorise the mouse. Object size for collision planning comes from the held object's own
  measured point cloud; the known remote dimensions are not used for other objects.
- In the Studio pickup path, lift verification identifies the confirmed object by its
  predicted lifted position using the same segment-centroid definition before and after the
  lift, not by nearest same-name or best candidate. Occlusion (none near the prediction),
  two matches, or another same-name object still at the old place all fail the check.
- If the jaws may hold something but the grasp did not settle cleanly or the lift/identity is
  uncertain, Studio inhibits automatic opening, retreat and retries. Home, lift, place and
  further grasps are refused in that state too; the arm holds where it is, appears in the safe
  recovery state, and needs the confirmed Unload. A clearly empty close (fingers reached the
  command) still releases and retries as before.
- The pickup script emits `STUDIO_HELD` with the envelope of the confirmed target and the
  executed grasp. Studio accepts it only for the confirmed target token.
- After the fresh capture that produces the plan, Studio shows the chosen outline in yellow
  with its detection score and how many objects with that name were found. Before GO you must
  tick "I confirm the outlined …". If more than one was found, the count is shown and the
  outlined one is the one that will be used; isolate the others or stop if the outline is
  wrong.
- On any later re-scan in that run, the same segment must still overlap the confirmed outline
  by more than half, else the run stops and asks to start again.
- The dialog, the GO message and the result message all name the object.
- Unchanged: `pipeline/pickup_guard.py` and `docs/PICKUP_LOCK.md`. Approach and Full pickup
  still refuse for the left arm.

## Files

| File | Purpose |
|---|---|
| `pipeline/motor_specs.py` | official ratings, torque step, per-motor rows |
| `pipeline/held_weight.py` | weight, ±, states, sag; `held_weight()` for other callers |
| `pipeline/weight_feedback.py` | passive fresh-frame window, never writes CAN |
| `pipeline/weighing.py` | poses, sweep, `LoadGuard`, `measure` |
| `pipeline/weight_calibration.py` | per-arm pairs, fits, leave-one-out errors, undo |
| `pipeline/weight_sim.py` | simulated arm with friction, scale errors, sag, faults |
| `scripts/weigh_object.py` | supervised empty / hand / pickup / release script |
| `scripts/weight_benchmark.py` | blinded calibration/test split benchmark |
| `studio/weight.py` | session preparation, server-side permission, demo simulator |
| `studio/static/weight.js`, `weight.css` | weight card, calibration view, light/dark theme |
| `pipeline/pick_target.py` | name rule, outline preview, confirmed-target guard, lift identity, held envelope validation |
| `tests/test_weighing_room.py` | both arms on corrected model, real hand, measured scene, box envelope |
| `tests/test_studio_integration.py` | combined Studio, lift identity, hold safety, recovery, binding |

Small edits were needed in `studio/app.py` (`/api/weight`, `--weight-demo`), `studio/engine.py`
(weigh branch), `studio/real_pick.py` (weigh mode), `studio/static/app.js` and
`index.html` (weight dialog). Arjun's list of files was not edited; none of the pickup lock,
speed, torque, clearance or joint limit constants changed.

## Combined Studio branch: `studio-air-weigh`

Offline integration only. Branch `studio-air-weigh` merges `left-hand-correction` at
`e60851a` (which also serves as the `air-camera-checks` baseline at the time) with
`weigh-any-object` at `47dfce0`, keeping both histories. No newer teammate branch was present
when this branch was finished; if one arrives it must be merged and the tests repeated.

What changed for the combined branch:

- **The five Studio conflicts** (`studio/app.py`, `engine.py`, `real_pick.py`,
  `static/app.js`, `static/index.html`) were resolved so GO carries both the confirmed target
  and the air answer, air and weighing never enter the pickup path, weighing always receives
  plain `GO`, and Stop is watched in weighing as well as in the air check. Unload got its own
  two tick boxes; the three original safety ticks remain.
- **Raised weighing poses and stricter guard** as above: all three correction fits, real hand
  points, object torque in the bend, measured box for pickup, 80 mm unchanged, motor ratings
  unchanged. The saved live table file is not trusted: each weighing step runs the same
  preflight checks as the air observation and measures five fresh desk frames (247 mm ± 5 mm)
  before its first GO. The desk top used by the guard is the freshly measured one.
- **Measured pickup envelope bound to the confirmed object.** The pickup script writes its
  `OPENARM_HELD_RECORD` file from the confirmed segment in the actual capture and the executed
  grasp, prints `STUDIO_HELD` only for the confirmed token, and Studio's weighing preparation
  accepts only that record. Dry-run `held_geometry`, earlier pickups, another same-name object
  and stale tokens are refused. The finger opening at weighing must match the record within
  1 mm. Dry-run geometry is still shown in the dry-run stage only.
- **Lift identity and hold safety.** See Part A above. In the Studio path a possible hold with
  uncertain identity or lift never triggers automatic opening, retreat or retry; the arm holds
  and the safe recovery state is persisted. The envelope for weighing is not reused as a
  recovery object: recovery stores only a name and a reason.
- **Minimum gaps measured offline on the corrected arm and taped table** (`tests/test_weighing_room.py`):
  every raised-pose sweep, 25 mm lift and level-to-down transit at 0 and full load keeps at
  least 100 mm on both arms across all fits and real hand points; the guard threshold stays
  80 mm. Pickup-end check with the remote's measured box (150 × 45 × 11 mm) passes at 92 to
  102 mm on the sampled poses where the old 75 mm ball refused at 67 to 69 mm; joint limits at
  2 kg still refuse some pickup-end poses, as in the review.

## Putting it live (for Aniket)

Nothing below has been done on the live folders or the running service.

1. After review and independent replay, merge `studio-air-weigh` (not `weigh-any-object`
   directly) into the target branch. The live checkout at `~/Projects/Work/robot-integration`
   is untouched. Hardware weighing stays disabled until Aniket approves it separately.
2. Restart only Studio. The robot bring-up and MoveIt need no restart.

   ```sh
   systemctl --user restart openarm-studio.service
   ```

3. Supervised weighing is **off by default**. Start Studio with
   `OPENARM_WEIGHING_APPROVED=1` for the session, for example a temporary drop-in:

   ```ini
   # ~/.config/systemd/user/openarm-studio.service.d/weigh.conf
   [Service]
   Environment=OPENARM_WEIGHING_APPROVED=1
   ```

   then `systemctl --user daemon-reload && systemctl --user restart openarm-studio.service`.
   Remove the drop-in and restart to disable it again. Without it the card says "Motion
   disabled · review required" and the server refuses every weighing request before starting
   a helper or script. `OPENARM_NO_MOTION=1` also disables it.

4. Open `http://127.0.0.1:8765`, press **Weight**, and keep a hand on the power switch.
   Nothing starts without the three safety tick boxes in the dialog and a typed GO for every
   move. Weighing does not enable Approach or Full pickup. Unload additionally requires the
   two unload confirmations and a stationary arm check. If a recovery file is present after a
   restart, unload the supported object before anything else.

### What the first supervised run must check

These are deliberately first-run checks, not automated tests:

1. **Torque sign.** With the hand at the level loading pose and the robot powered, the empty
   reference must pass with no unexpected effort. Hold a light known object (about 100 to
   250 g): the card must show a sensible positive weight, not "Unreliable" from disagreeing
   joints. If it refuses or shows the wrong sign, stop and do not use the weighing feature.
2. **Empty reading.** Both poses must complete and save. If it fails, nothing is saved and
   hand loading stays disabled.
3. **One known weight.** Load a known object (start near 250 g), do the precise move, compare
   the card with a kitchen scale: the scale value should lie inside the ±. Then add two more
   known objects and check the proposed gain and leave-one-out errors before clicking Apply.
4. **Unload.** Confirm the arm holds still through GO and that opening only happens after you
   support the object. Confirm Stop works during the loaded hold.
5. **Grip.** Today's squeeze is about 25 N per finger; with an assumed friction of 0.3 to 0.5
   that holds about 1.5 to 2.5 kg. Watch for slip at 0.8 to 1.5 kg before trusting the 2 kg
   limit. The card refuses on grip change (finger position drift) but cannot prevent a slow
   slip from starting.

## What is not proven yet

- No real arm motion: `scripts/weigh_object.py` and the Studio weigh mode have never run on
  hardware. The torque sign under load, real friction during the sweep, motor torque scale
  and the sag under a held object are model or rest-data estimates only.
- The simulator's model of reality: friction 0.3 to 1.3 Nm in J1 to J4, 0.1 Nm in J5 to J7,
  ±10 % motor scale, torque step, and centre off by up to 3 cm. The benchmark below is only
  as good as those assumptions.
- Grip strength and slip: not measured. Rigid body, quasi-static load, no dynamics.
- Only the left arm is wired into Studio; calibration stores per arm.
- "Weigh after pickup" has no hardware path while the left pickup lock is in force; its
  session logic is tested with stand-ins only.
- Long holds, hot motors, right arm, and objects hanging far from the grip centre (more than
  3 cm) are outside what has been tested.
- The combined Studio branch was not run on hardware: no real pickup, air observation,
  weighing, unload or Stop press. The fresh-desk capture and preflight in the weighing script,
  the stationary-arm unload check and the box shape attached for the planner have only been
  exercised offline or by inspection. Real hand-loading and pickup-envelope accuracy under
  camera noise remain first-run checks.
- Pickup-end poses near joint limits at the full 2 kg allowance are refused by design; the
  weighing then offers only the starting-pose estimate and support, not a sweep.
- If a Studio pickup crashes before its first GO, no recovery file is written because nothing
  moved yet; if it crashes after GO, recovery is already on disk. A cleared empty reading
  after robot-off still requires a new empty reading before weighing, but not to unload.

## Tests and evidence

Run from the branch checkout, with no robot connected:

```sh
OPENARM_NO_MOTION=1 /usr/bin/python3 -m pytest tests/test_held_weight.py tests/test_studio_weight.py \
    tests/test_studio_object.py tests/test_studio.py -q
OPENARM_NO_MOTION=1 /usr/bin/python3 scripts/weight_benchmark.py
```

- `tests/test_held_weight.py`: 26 tests. Two-pass estimate at 0/100/250/500/1000/2000 g for
  both arms; every fault state; bad tare/pose/time/sign; calibration, hold-out errors, undo,
  remove; guarded move with a queued load change during the lift.
- `tests/test_studio_weight.py`: 20 tests. Demo API never reaches the arm; other sites and
  hosts are refused; full calibration flow; every simulated state; live view reports off and
  offline without motor input; session preparation and permission refusals; pickup geometry
  requirement; RealPick weigh mode asks plain GO and captures the result; page assets wired.
- `tests/test_studio_object.py`: 14 tests. Object name rule, mouse dry-run binding, preview
  outline and count, refusal if the confirmed outline changes, GO requires the confirmation.
- `tests/test_weighing_room.py`: 8 tests on the merged corrected arm, real hand meshes and
  taped scene. Both arms, all fits, load bends, 0 and full load, sweep, 25 mm lift, level-down
  transit, planner request per fit, blind fit error, and the measured pickup box versus ball.
- `tests/test_studio_integration.py`: 23 tests. Lift identity with swapped segment order,
  occlusion, ambiguity, differing centroid definitions and another same-name object left
  behind; no automatic open/retreat/retry/home on uncertain holds; pickup envelope binding and
  `STUDIO_HELD`; safe recovery across restart, robot-off, refused or unconfirmed release;
  stationary unload check; fresh desk height and preflight refusal; merged page ids, plain
  weighing GO and all modes. Run offline in under one second.
- Simulated arm with calibration (`scripts/weight_benchmark.py`, 6 arms, 3 left and 3 right,
  720 held-out runs). Calibrated on non-test weights, tested at:

Rerun on the combined branch with the raised poses (same 6 simulated arms, 720 held-out runs):

| Weight g | Runs | Flagged too heavy | Mean error before cal. g | Mean error after cal. g | Mean ± g | Truth inside ± |
|---|---|---|---|---|---|---|
| 0 | 120 | 0 | 2.6 | 8.3 | 46.8 | 100 % |
| 100 | 120 | 0 | 8.3 | 9.8 | 48.2 | 100 % |
| 250 | 120 | 0 | 14.1 | 9.7 | 63.2 | 100 % |
| 500 | 120 | 0 | 25.8 | 16.3 | 92.5 | 100 % |
| 1000 | 120 | 0 | 53.1 | 20.5 | 135.4 | 100 % |
| 2000 | 120 | 82 | 85.6 | 24.1 | 216.8 | 100 % |
| all | 720 | 82 | 31.6 | 14.8 | 100.5 | 100 % |

  At 2000 g the 2 kg pose limit flags 82 of 120 runs **Too heavy** (the upper estimate
  crosses 2 kg or a motor is past rated torque). The weighing move then does not sweep or
  lower further; the card still shows the estimate with its ± and the Too heavy warning.
  Calibration lowers the mean error on held-out objects at 250 g and above; at 100 g it is
  1.5 g worse in this run. That is the weak spot: light objects with the hand level are near
  the friction floor. The raised poses cost about 1 to 2 g of mean error at 1 to 2 kg.
- Browser check on the isolated Studio copy (`python3 -m studio.app --weight-demo --port 8766`,
  1220 × 950, dark and light). All 14 card states, calibration start/empty/pending/1 pair/
  3 pairs/5 pairs with per-pose fit, applied, undo, remove, outside range and bad scale entry
  were exercised with simulated data. No page errors, no console errors, no horizontal
  overflow. At this window size the live card is 754 px tall and the five-pair calibration
  view 898 px; an error banner in that view scrolls the dialog by about 25 px. Screenshots:
  `weigh/evidence/screens/01-live-ok.png` to `31-light-calibration.png` in the evidence folder.

### Full suite on the combined branch

Same commands and environment as the earlier baseline runs (`tests`, `OPENARM_NO_MOTION=1`,
ROS domain 88 on localhost where ROS is sourced, no robot motion):

| Run | `64f3f88` baseline | `3547b8f` (first merge) | `studio-air-weigh` on `1789d9d` |
|---|---|---|---|
| ROS sourced | 950 passed, 13 skipped, 4 errors, 20 subtests | 1088 passed, 27 skipped, 3 failed, 4 errors, 20 subtests | **1135 passed, 27 skipped, 3 failed, 4 errors, 20 subtests** |
| System Python | 934 passed, 29 skipped, 4 errors, 20 subtests | 1075 passed, 43 skipped, 4 errors, 20 subtests | **1122 passed, 43 skipped, 4 errors, 20 subtests** |

The second merge (`1789d9d`, final `left-hand-correction` with `air-camera-checks` `57abad9`,
Tara's SceneWatch wiring and Arjun's Stop proof/latch/recovery rework) keeps all Stop proof,
page binding and camera checks beside weighing. Stop now works through the supervisor helper
in weighing too, so the merged tests use its beat/answer protocol. The targeted combined suite
(Studio, object binding, air, Stop safety, scene guard, desk verification, autonomy, weighing
room, left-hand correction) is 324 passed, 3 skipped.

The 4 collection errors in every run are the pre-existing optional-package misses
(`tests/test_ffs_depth.py`, `tests/test_health_vision.py`, `tests/test_trt_backends.py` need
`torch`; `tests/test_zero_ui.py` needs `PySide6.QtTest`). The 3 ROS-sourced failures are
inherited from `left-hand-correction` `e60851a`, not from the weighing changes:
`tests/test_health_motion.py::test_urdf_deployed_v1_matches_full_planner_snapshot` (both
snapshots) and `tests/test_obstacles.py::test_chain_file_is_current` compare the corrected
URDF snapshots in the branch with the older uncorrected URDF still installed in the shared
`~/Projects/Work/openarm_ros2` bring-up. The same three tests pass on `weigh-any-object`
(`47dfce0`) against this environment. They will pass once the corrected bring-up is deployed;
no test, threshold or fixture was edited to hide them. Evidence files:
`weigh/evidence/integration/tests.ros-sourced.txt`, `tests.system-python.txt`,
`weight-benchmark.json`.
