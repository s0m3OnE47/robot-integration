# Pick-and-place into a box: iteration log

Task: `"pick up the remote and put it in the box"` (Mira's template plan: scan → grasp → verify_hold →
place_in → verify_placed → home). **Dry run only**: nothing has been sent to the arm. All numbers come from
`scripts/pick_place_trials.py`; the per-trial records are under `docs/pick_place_trials/<batch>/`.

## Pass criterion (Bunty, 2026-11-26)

10 consecutive dry-run trials, each on a fresh passive capture:
* per-run table init passes (spread ≤ 3 mm, |Δ| ≤ 15 mm) and the table watch before each descent passes;
* every phase is planned by cuRobo on the normal branch, and every guard verdict is ok, with nothing relaxed;
* at release the remote's footprint is inside the opening with ≥ 10 mm to every inner wall;
* tests pass, and the logs are under docs/.

## What a trial does (harness)

| stage | how | dry-run status |
|---|---|---|
| table init | `pickplace_perception.table_init` on ≥ 3 captures (Tara §13): tilted plane, frame-to-frame spread | real |
| scan | `RealBackend.scan` on the capture: SAM + FFS + candidates | real |
| table watch | `pickplace_perception.table_watch`, before the grasp and before the place descent | real, re-measured on the trial's capture (no new frame without motion) |
| grasp | `CuroboPickExecutor.select_candidate`: reach on the normal branch, droop-compensated, MotionGen home → pre-grasp → grasp → lift, `TrajectoryGuard` per phase | planned, not sent |
| verify_hold | `gripper_check.hold_verdict` (finger encoder + gripper motor torque from passive CAN) | **simulated**: predicted finger stop at the object's width |
| place_in | `CuroboPickExecutor.plan_place`: remote attached in cuRobo (fingers closed on it), box walls in the world, droop-compensated joint goals, carry → descend → retreat → exit → home, each phase through `TrajectoryGuard` with the box walls and the held-object clearance check | planned, not sent |
| verify_placed | the remote's footprint at the predicted **settled** release pose against the box opening | **simulated** (live: `pickplace_perception.placed_check`) |
| home | the planned, guarded `home_back` leg | planned, not sent |

## Rounds

All rounds use the recorded 11-12 captures `20261112_130235/130259/130324/130348`. Today's real scene cannot
pass: the box (0.365, −0.223) and the remote (0.392, 0.070) are out of reach (Tara §13.7). The box is
therefore a **synthetic** one, labelled as such in every record. It sits in the visible ∩ reachable zone
(x 0.16–0.33, y −0.06–0.19), beside the remote: centre (0.214, 0.06), yaw 90°, inner 140 × 96 mm,
50 mm tall, 5 mm walls. The table is Tara's `table_init` over the four captures: 0.2374–0.2381 m,
spread 2.3–2.6 mm.

| round | hypothesis | one change | result |
|---|---|---|---|
| r0 | — (first full run; synthetic box (0.245, −0.005), yaw 0, 150 × 100) | — | 0/4: scan, grasp and verify_hold ok, then place_in fails. Droop compensation finds no IK for pre-place: yaw 0 is not reachable there. An offline map (`scratch place_map`) shows top-down release/pre-place is reachable at yaw −90 over x 0.18–0.30, y 0.03–0.15, and almost nowhere at yaw 0/180/90. |
| r0b | box long axis along y keeps the remote at the yaw it was picked at (−88°), inside the reachable map | box moved/rotated to (0.214, 0.06), yaw 90, inner 140 × 96 (test setup, not pipeline) | 0/4: carry ok. Descend refused 4/4 by `TrajectoryGuard`: the open-finger tip sample comes −2.3 mm from the near wall (needs ≥ 13 mm). |
| r1 | The guard checks the fingertips at the open spread (±40 mm), and its clearance ramps from 40 mm down to 4 mm only over the last 100 mm. An inside descent therefore needs ≥ 166 mm across the jaws; a 96 mm opening never can. Release with the fingertips above the rim instead (the same rule as Tara's `place_target` "above_rim"). | `place_box.place_targets`: if the opening across the jaws < 2 × (40 + 3 + 40) mm → release with the object bottom 5 mm over the rim | 0/4: carry, descend and retreat ok. home_back refused: the hand comes +32.3 mm from the far wall (needs 40 mm), because home (z 0.30) is lower than pre-place (0.38) and the joint move drops across the wall. |
| r2 | leave the box sideways at pre-place height before heading home | `exit` leg: pre-place height, outside the footprint toward home | 0/4: the exit point straight toward home (0.26, 0.19, 0.38) has no compensable IK. |
| r3 | exit along the box's own axes too (reachable map: (0.214, 0.16, 0.38) has 0.135 rad margin) | `place_box.exit_poses`: toward home, then along the box axes, 60 then 30 mm past the outer edge | **4/4 pass.** |
| r4 | stability across replans; the table watch now also runs before the grasp descent | harness: watch before the grasp; trials need both watches | (below) |

### r3 numbers (4/4)

* **Table:** init 0.2374–0.2381 m, spread 2.27–2.55 mm; watch before the place descent within 0.9 mm.
* **Grasp:** perception candidate at TCP (0.2845, 0.1235, 0.2504), jaws 39.6 mm (stereo), normal branch.
  Settled TCP within 0.3 mm of target. Guard clearance: approach +55.1, grasp +5.1, lift +5.1 mm.
* **Place:** yaw −90, release object bottom 0.2924 m (5 mm over the rim, a 50 mm drop to the floor).
  Settled footprint margin to the inner walls 12.9 mm (≥ 10 required). Place error (settled centre vs box
  centre) 0.1 mm. Guard (min clearance): carry +41.1 (held object +28.4), descend +11.8 (+14.3),
  retreat +11.8, exit +82.2, home +72.8 mm.
* **Plan time (median):** grasp selection 49.0 s (≈ 45 s is cuRobo loading + compiling per trial),
  MotionGen 283 ms; place plan 17.4 s total (≈ 16.5 s building the attached-object planner),
  150–170 ms per place phase.
* **Execution time at speed 0.05**, legs retimed to 5 % of MoveIt's limits: 33 s for all eight legs.
* **Motion sent: 0.**

## Changes made for this task (code)

* `pipeline/place_box.py` (new): box solids and contract, held object, place targets (≥ 10 mm opening margin;
  inside or above-rim release), guard scene with the box, held-object clearance, exit poses.
* `pipeline/curobo_worker.py`, `pipeline/curobo_reach.py`: an attached-object place planner. Held object as a
  cuboid on an `attached_object` link at the TCP, fingers modelled closed on it; attach/detach/plan_pose/
  plan_cspace; exact box cuboids in the world.
* `pipeline/curobo_pick.py`: `plan_place` (droop-compensated joint goals, five guarded phases).
  **Every cuRobo leg is now retimed to the executor's speed scale before it is sent.** Before this, a cuRobo
  leg went to ExecuteTrajectory with cuRobo's own timing (URDF velocities, 10 rad/s²), whatever `--speed` said.
* `pipeline/gripper_check.py` (new): close to min(known, stereo) width − 6 mm. The old close (stereo
  39.6 − 2 mm = 37.6 mm) stops 1.8 mm short of each side of the 34 mm remote and squeezes nothing.
  The hold verdict uses the finger encoder + gripper motor torque (passive CAN).
* `pipeline/skills.py`: `RealBackend.place_in`; a whole-task dry run (`dry_full`).
* `scripts/pick_place_trials.py` (new): the harness.
* Table hazard (commit `068f1c5`): auto_session A3 no longer writes `config/static_scene.yaml`; the per-run
  table goes to the session's `table_run.json` and reaches MoveIt and the guards through `--run-table`.

## Open before any live trial

* **Sagged leg starts.** A leg is planned from the previous leg's command, but on the robot it starts from
  the measured, sagged pose (MoveIt's 0.01 rad start tolerance). On 2026-11-05 this predicted a lift refused
  at −28.6 mm. Unchanged for the cuRobo path; it needs a decision (start legs from the held command through
  `follow_joint_trajectory`, or gravity feed-forward).
* **Remote width 34 mm is from the mesh, not calipered.** Close-to-width squeezes 6 mm below it.
* **The guard does not model closed fingers.** While the remote is held, the fingertips are checked at the
  open spread. This is conservative, and it is why narrow boxes are released above the rim (50 mm drop here).
* **A real box in the reachable zone is needed.** Tara's estimate is about 20 × 13 cm, placed around (0.25, +0.10)
  or as above.
