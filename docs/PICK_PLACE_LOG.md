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

---

## 2026-11-27 — 5 s target and drop place into the box where it stands (Bunty, brief 47b99171)

Dry run only: nothing was sent to the arm in any round (`motion_sent` 0 in every record). The pick
and the place both lie **outside the approved WorkspaceBox**: they use the named dry-run extensions
`autonomy.DRYRUN_PICK_ZONE_1127` (x ≤ 0.40) and `DRYRUN_PLACE_ZONE_1127` (x ≤ 0.40, y ≥ −0.16, z ≤ 0.55).
Bunty approved them for dry runs only. Every trial record says "outside approved workspace, dry-run
extension". `RealBackend` and `CuroboPickExecutor` refuse them when motion could follow, and the
default limits are unchanged. Live use needs the user's approval.

### Result: r21, 10/10 on Tara's 11-27 fresh captures

`python3 scripts/pick_place_trials.py --captures-json docs/pickplace_captures_1127.json --warm --dryrun-zone-ext --jaw-pitch-thin 25`
(`docs/pick_place_trials/20261127_123726_r21/`)

| trial | capture | table top (session) | watch Δ grasp / place (mm) | grasp TCP | release TCP | landing centre | wall margin release / settled (mm) | fall (mm) | planning (ms) |
|---|---|---|---|---|---|---|---|---|---|
| T01 | 111024 | 0.2364 | 0.94 / 0.94 | 0.338, 0.054 | 0.353, −0.127, 0.416 (pitch 10) | 0.396, −0.141 | 24.5 / 24.5 | 126 | 7592 |
| T02 | 111025 | 0.2364 | 0.68 / 0.68 | 0.338, 0.054 | 0.353, −0.127, 0.416 (pitch 10) | 0.396, −0.141 | 24.6 / 24.6 | 126 | 4697 |
| T03 | 111025_2 | 0.2364 | 0.93 / 0.93 | 0.338, 0.054 | 0.294, −0.125, 0.416 | 0.327, −0.143 | 18.0 / 19.8 | 114 | 10563 |
| T04 | 111025_3 | 0.2364 | 0.32 / 0.32 | 0.348, 0.053 | 0.294, −0.125, 0.416 | 0.318, −0.143 | 16.8 / 21.3 | 117 | 4955 |
| T05 | 111026 | 0.2364 | 1.06 / 1.06 | 0.338, 0.054 | 0.294, −0.125, 0.416 | 0.328, −0.144 | 19.1 / 19.3 | 114 | 4563 |
| T06 | 111026_2 | 0.2364 | 1.08 / 1.08 | 0.348, 0.053 | 0.294, −0.125, 0.416 | 0.319, −0.143 | 17.0 / 20.5 | 118 | 7035 |
| T07 | 111026_3 | 0.2364 | 1.31 / 1.31 | 0.348, 0.053 | 0.294, −0.125, 0.416 | 0.318, −0.143 | 17.8 / 20.6 | 118 | 4792 |
| T08 | 111027 | 0.2364 | 1.48 / 1.48 | 0.338, 0.054 | 0.294, −0.125, 0.416 | 0.328, −0.144 | 19.4 / 19.5 | 114 | 4367 |
| T09 | 111027_2 | 0.2364 | 1.79 / 1.79 | 0.338, 0.054 | 0.294, −0.125, 0.416 | 0.328, −0.144 | 18.0 / 19.4 | 114 | 5100 |
| T10 | 111028 | 0.2364 | 1.69 / 1.69 | 0.338, 0.054 | 0.294, −0.125, 0.416 | 0.328, −0.144 | 18.0 / 19.4 | 114 | 4571 |

* Table: session init over the 5 init frames (0.2364 m, spread 0.6 mm), reused while each trial's watch
  passes (|Δ| ≤ 3 mm, tilt ≤ 0.5°); the watch runs on the trial's own fresh capture, before both descents.
* Every phase was planned by cuRobo on the normal branch, and every TrajectoryGuard, table-guard,
  joint-stop and held-object verdict was ok. No threshold or clearance was changed.
* Per-phase plan time (median): grasp MotionGen 199 ms; place carry_via 135, carry 135, descend 136,
  retreat 135, exit 135, home 135 ms.

### Chosen release pose and the landing prediction

Used in 8/10 trials: release TCP **(0.2935, −0.1253, 0.4157)**, tool yaw −4.9° (along the box), **rolled
−45° about the tool X axis** (the hand comes in from the robot's left over the near long wall), pitch 0.
The remote's lowest point is 8–12 mm over the rim. It falls 114–118 mm to the floor and is predicted to
come to rest centred at (0.318–0.328, −0.143), with **16.8–19.4 mm** to the nearest inner wall at release
and 19.3–21.3 mm settled (requirement ≥ 10 mm). The box is Tara's session box: opening 303–305 × 97 mm,
rim 0.348–0.350 m. Alternative (T01–T02): (0.353, −0.127, 0.416), pitch 10°, margin 24.5 mm.

Fall model (`pipeline/drop_place.py`, a planning assumption, never tested by dropping anything):
- free fall from rest, no throw or spin;
- the remote lands on its lowest corner and rotates flat about it without sliding;
- bounce and slide are not modelled, and the 10 mm margin covers them.

A drop counts only when all eight corners at release are over the opening with the margin, the lowest
point is ≥ 5 mm over the rim, and the settled footprint keeps the margin.

Search (`scripts/drop_place_search.py`, `docs/drop_search/drop_search_1127_s055.json`):
- the 11-26 box estimates allow 31,940 geometric drops, of which 24,512 pass on all three captures;
- 1,243 have droop-compensated IK, a release guard and a pre-release (left arm 390, right arm 853);
- the right arm cannot be used, because the remote can only be picked with the left arm and there is no handover skill;
- no top-down release over the box is reachable by the left arm.

The 390 left-arm poses are the reach-map prior `docs/drop_search/left_reach_map_1127.json`. Each trial re-checks the geometry on its own box and object, and re-plans and re-guards everything.

### Speed: stage times per trial (ms)

Before = r5 (11-12 captures, synthetic box, top-down place); after = r21 (real box, drop place, 4
more place phases). "Cold" includes every load and compile. Nested calls are counted inside their parents too.

| stage | cold r5 | warm r5 | warm r21 |
|---|---|---|---|
| cuRobo load (BranchFirstReach) | 15 319 | session | session |
| grasp planner build + CUDA graphs (first plan_grasp) | 29 772 | session | session |
| place planner build (first attach) | 10 031 | session | session |
| GraspGen-X load + sampling (perception_from_run, 3 calls) | 9 754 | 13 608 | 319 |
| world_from_capture | 9 045 | 12 349 | 242 |
| droop compensation (GravityModel.compensate) | 8 293 | 8 271 | 685 |
| cuRobo reach (incl. nested) | 11 396 | 4 424 | 4 202 |
| reach-aware sampler | 4 627 | 1 044 | 1 209 |
| set_world | 1 811 | 3 483 | 641 |
| place phases (plan_cspace) | 791 | 939 | 1 880 (6 phases, plus failed tries) |
| grasp MotionGen | (in build) | 430 | 202 |
| guards (TrajectoryGuard + held object) | 369 | 477 | 200 |
| build_dry_backend | 1 198 | 1 162 | 233 |
| table init / watch | 243 / 127 | 197 / 134 | 33 / 47 (session init 331 once) |
| **grasp skill** | 53 035 | 6 474 | 2 829 (median 2 540) |
| **place skill** | 19 409 | 10 221 | 2 795 (median 1 656) |
| **trial (planning)** | **86 427** | **31 000** | **median 4 874, max 10 563** |

Perception (Tara, warm server, live): capture + segmentation + depth is 0.28–0.32 s per trial (r20_live).
The table watch takes 0.05 s and the box from the session cache 2 ms.
Cold start, once per session:
- perception server: 19.7 s;
- session init (5 frames + table + box): 2.1 s;
- planner session: 60.8 s (cuRobo 14.9, grasp planner 26.7, place planner 8.4, GraspGen-X 10.5 s).

**End to end per trial ≈ 0.3 s capture + 4.9 s planning ≈ 5.2 s median, 10.9 s worst.** This is
composed from the two measured parts. It was not measured in one passing live trial, because the scene
changed before the live run (below).

What did it:
- **Warm session** (`--warm`): the cuRobo planners, their CUDA graphs and GraspGen-X are loaded once
  (cold start reported separately).
- **Exact analytic gravity torques and IK Jacobian**: the same values to 2e-8 N·m and 3e-11, and the same
  solutions to 2e-10 rad.
- **SeedPool**: the DLS seeds run in parallel processes, with identical results. compensate went from
  1.03 s to 0.25 s to 0.05 s.
- **Grasp sampling runs once per trial** per (depth, mask). The box gets no grasp sampling.
- **Exact 3D voxel merging**: the same occupied cells with 4–7× fewer cuboids.
- **World updates go only to the solvers that plan next.** The world-free IK re-solve is skipped
  (it only labelled failures).
- **16 IK seeds instead of 32**: 486-pose grid, 237 vs 235 feasible. The disagreement (6 poses) equals
  the run-to-run variance of the 32-seed solver.
- **Session priors**:
  - release poses and sampler variants that planned earlier in the session are tried first;
  - this changes the order only, and everything is re-planned and re-checked;
  - if the preferred grasp variants fail, the sampler runs again without the prior.
- **Place phases are planned descend-first**, the exit is solved only after the holding phases plan,
  and a carry waypoint lifts the hand straight up before it crosses the near wall.

Floors and the remaining gap (median 4.9 s planning):
- **grasp 2.5 s:**
  - sampler ≈ 1.0 s (unseeded world IK, about 137 ms per 64-pose batch);
  - selection reach ≈ 0.6–0.9 s, of which about 0.3 s is spent on GraspGen candidates that are always out of reach here;
  - grasp world 0.42 s;
  - MotionGen 0.2 s.
- **place 1.6 s:**
  - six cuRobo phases at 135 ms each = 0.8 s;
  - compensation about 0.3 s;
  - place world 0.3 s.
- **fixed about 0.6 s:** world, backend, scan, watch.

What would close the rest:
- batch the six place phases into two cuRobo calls (about −0.5 s);
- screen grasp candidates against a reach map before IK (about −0.3 s);
- a 32-pose IK batch for small calls (about −0.2 s);
- a faster GPU: the RTX 3080 is shared with the perception server (4.5 GB) under a 2.5 GB cuRobo cap.

The worst case (10.6 s) is a trial whose first release poses fail to plan (each failed pose costs about
0.4–1.5 s). A larger reach map built offline for the whole opening would make that rarer.

### Rounds

| round | hypothesis | one change | result |
|---|---|---|---|
| r5 | where the 77 s go | profiler (`scripts/profile_trial.py`) | cold 86.4 s: planner builds 55 s, GraspGen 10 s, compensate 8 s |
| r5w | load and compile once | WarmSession | 31 s per trial |
| r6 | analytic droop terms + grasp cache | droop.py, per-trial sampler cache | out of memory: Tara's server (4.5 GB) on the card at the same time |
| r7 | GPU budget agreed with Tara (server ≤ 4.5 GB, planner ≤ 3.5 GB, cap 2.5 GB) | cuRobo VRAM cap | 3/3 pass (11-12 captures), 8.3–8.6 s |
| r8 | real box, 11-27 captures | — | 0/2: every remote grasp is outside the approved WorkspaceBox (x 0.37–0.39) → asked Bunty; pick extension approved (dry run) |
| r9 | extension on | `--dryrun-zone-ext` | 0/10: no straight-down grasp of the remote is droop-compensable at x ≥ 0.33 |
| r10 | a grasp pitched about the jaw axis reaches further (DLS: up to x 0.39 at 30°) | opt-in `max_jaw_pitch_deg`; pad-end samples added to the guard (stricter) | 2/2, place by drop |
| r11 | the whole pad must be on the object | sampler: no station within 12 mm of an end; held object re-anchored on its segment axis | 3/3 |
| r12 | speed | merged voxels, lazy world updates, SeedPool, 16 seeds | 3/4: carry grazes the near wall (guard) |
| r13 | wider cuRobo activation keeps the carry off the wall | activation 0.03 m | 4/10, reverted |
| r14 | rise before crossing the wall | carry waypoint above the lift | **10/10**, median 8.6 s |
| r15–r16 | try what planned before first | session place prior, no box sampling | 10/10, median 8.0 → 5.5 s |
| r17 | sampler prior | preferred variants first | 9/10 (the prior short-cut hid the working variant) |
| r18 | fall back without the prior | second sampler pass | 10/10, median 5.9 s |
| r19 | likeliest failure first | descend-first planning, pad-height sampler poses | 10/10, median 4.8 s |
| r20_live | live captures through Tara's server | `--live-session 10` | 0/10 at grasp: **the box and the remote had been moved** (see below); capture 0.28–0.32 s, planning to the refusal 2.3–2.5 s |
| r21 | exit solved after the holding phases | reorder | **10/10, median 4.87 s, max 10.6 s, min margin 16.8 mm** |

### Open before any live trial (added)

* **Scene moved.** On the 12:34 live captures (`20261127_123456`…`123622`) the box is at about
  (0.39, +0.01) and the remote at (0.352, 0.145), not where they were in Tara's 11:10 captures. The
  remote there has no reachable grasp on the normal branch (0/10, r20_live). The 10/10 above is for the
  11:10 scene. The drop reach map is tied to that box position, and the planner falls back to the full
  geometric search for any other position.
* **Pick and place outside the approved WorkspaceBox** (dry-run extensions). Live use needs the user's approval.
* **Pitched thin-object grasp** (15–25° about the jaw axis, opt-in `--jaw-pitch-thin`). The pad-end
  geometry (±12 mm) comes from the finger CAD mesh. The finger overlap on the 14.6 mm remote drops from
  about 10.6 mm (straight) to about 6–8 mm at the pad centre. Neither has been measured.
* **Drop from 114–126 mm with the tool rolled 45°.** The fall model has not been checked by a real drop.
  The open fingers clear the rim by the guard's 4 mm rule near the release.
* **Held-object model**: middle 36–46 mm from the grasp, on the segment's long axis (the remote's
  34 mm width is still from the mesh, not calipered).
* The sagged-leg-start question (2026-11-05) is still open for the cuRobo path.

---

## 2026-11-27 (13:00) — current scene: the remote cannot be grasped where it lies

Bunty: the current scene is whatever is on the desk (the user will not rearrange it). The fresh capture
`20261127_125527` (Tara's warm server, passive) matches the 12:34 captures. The remote is at (0.353, 0.145),
lying along x, 116 × 32 mm. The box is at about (0.351, 0.012), extent 336 × 155 mm. Its near-left wall
and open flap stand at y 0.066–0.114, 0.30–0.355 m high, alongside the whole remote (1.4–5 cm from
its edge). Dry run only; nothing moved.

**Grasp search** (`scripts/grasp_reach_scan.py`, `docs/grasp_search_1127/`):
- 4,410 left-arm grasp poses on 123622 and 125527: every 15 mm along the remote, both jaw directions,
  jaw offset ±20°, pitch −40…40°, roll −30…30°;
- the world comes from the capture with the remote cut out;
- the TCP is at the pad-clearance height.

| capture | normal branch: feasible | IK without the world | IK with the world | folded branch allowed |
|---|---|---|---|---|
| 123622 | 1 | 1 531 | 75 | 0 |
| 125527 | 2 | 1 532 | 78 | 0 |

The only feasible poses are rolled ±30° about the tool X axis. Closed on the 34 mm remote, that puts
one pad 17 mm higher than the other, more than the remote's 14.6 mm height, so it is **not a grasp**.
For 1,454 poses the world-aware IK fails because the hand or forearm would be in the box. The right arm has no droop-compensable solution at
the remote for any of these poses (DLS, all seeds).

**Why** (`scripts/grasp_nearest_miss.py`, cuRobo scene penetration of every droop-compensable
level-jaw grasp, 113 poses):
- median 24 mm into the box's near wall or flap; none is free;
- nearest miss 1.1–1.2 mm, at the remote's far end, (0.40, 0.15), gripper pitched 40°, jaws turned 20°.

Even the nearest miss would need all of these:
- x 0.403, past the approved dry-run pick extension (x ≤ 0.40);
- a 40° pitch, past the place model's 35° hold limit and the 25° pitched-grasp setting;
- passing the box wall at cuRobo's 2.5 mm activation, with no palm or transit clearance.

So I stopped there. Points checked against the measured cloud (DLS poses): the palm is about 20 mm from the wall top. cuRobo's mesh-fitted spheres for the hand and forearm overlap it.

Not a coarseness effect of the 2 cm voxels: at 10 mm and 7.5 mm voxels it is still 0/75. A narrower
pre-grasp opening (48–64 mm instead of 80 mm) is also still 0/75, because the collision is the hand and forearm, not the
fingers.

**Drop search for the box where it stands now** (`docs/drop_search/drop_search_1127_1234scene.json`;
captures 123558, 123614, 125527):
- box: centre (0.389–0.391, 0.008–0.013), yaw 2–4°, opening 285–287 × 100–105 mm, rim 0.344–0.346 m;
- 20,130 drops pass the geometry on all three box estimates;
- **2,932 are reachable by the left arm**, with droop-compensated IK, release guard, held-object
  clearance and pre-release. 133 of them release inside the approved WorkspaceBox.
- Best: release TCP (0.337, 0.007, 0.377), yaw −168°, roll 45°, pitch 10°, a 115 mm fall, predicted to
  land at (0.333, 0.018) with 28.4 mm to the nearest wall. Release clearance is 39 mm to the near wall.
- Best inside the approved box: (0.316, 0.006, 0.384), margin 12.0 mm (14.5 mm settled).

The search assumed the remote held at its middle (offset 0). The place side of the current scene
is therefore open; the pick is what blocks the task.

---

## 2026-11-27 (14:10) — nudge before the grasp (user decision via Bunty): planned, but blocked by the desk edge

Dry run only; nothing moved. Push model and planner: `pipeline/nudge.py`; skill: `RealBackend.nudge`
(Mira's contract 71695af). Trials re-perceive a simulated post-push capture ("nudge simulated").

**A feasible push plan exists** (capture 125527, `docs/nudge_plan_20261127_125527.json`; n2 trials):
- **Path:** the closed fingertips' −X face, hand leaned 20° back over the remote and 40° sideways,
  hover 100 mm up / 80 mm out, then a straight descent, a 10 mm/s push and a straight lift.
- **Checks on every leg:**
  - closed-finger cuRobo collision checks;
  - the trajectory guard: approach 54 mm; push, descent and lift 7 mm against the 4 mm fingertip rule;
  - hand and arm 19.3 mm from the remote's swept volume (10 mm required);
  - push line straight within 0.3 mm;
  - the face meets the remote 7–14.6 mm above the table.
- **Predicted remote pose after a 50 mm push:** centre (0.348, 0.195), yaw unchanged.

**Correction: the n2 3/3 pass is not valid.** The push model did not know where the desk ends.
- The desk edge, measured from the camera's table points beside the remote, is 39–45 mm beyond the remote's far side (y ≈ 0.203).
- A 50 mm push would leave the remote 5–11 mm over the edge.
- The live run n3_live (1/10) used the same model and is not valid either.
- `plan_nudge` now measures the edge, keeps 10 mm of table beyond the pushed remote, and refuses a push shorter than 30 mm.

**With the edge respected (n4, 12:34 captures):**
- the push is limited to 31–35 mm;
- on all three simulated post-push captures no grasp of the remote is reachable (0/16, 0/12, 0/15, folded-branch fallback included);
- on 123606 the push itself is refused (39 mm of table, a 29 mm push).

The grasp scan on 125527 shows the same:
- after a 21 mm push, 0 valid grasps (`grasp_search_*_sim21`);
- after 31 mm (the remote then reaches the desk edge), 4 marginal ones at x ≈ 0.38–0.40, pitched 30–40°, beyond the 35° hold limit and at the edge of the pick extension.

The remote lies between the box wall (12 mm away) and the desk edge (about 40 mm away), and a 34 mm wide hand needs more room than the two give together.

Pushing along the remote's length does not help: the box's long wall runs alongside from x 0.24 to 0.54. To clear it the remote would have to go below x ≈ 0.15, off the reachable table.

Changes kept:
- the table-edge check in the push planner;
- `RealBackend.nudge` (not_needed at ≥ 60 mm, plans before moving, re-scan after);
- closed-finger collision in the cuRobo worker;
- the guard's `finger_spread_y` for closed-gripper legs;
- the nudge tests.

---

## 2026-11-27 (14:40) — two robot-only rearrangements tested (dry run): drag the remote in −x, or push the box in −y

Nothing moved. Both were checked against the measured cloud with cuRobo (closed fingers, normal branch),
on capture 20261127_123558. Neither gives a complete, plannable rearrange → grasp → drop yet.

**1) Drag the remote toward the robot along its length (`-x`).** Blocked by the workspace limit.
- To push the remote's far end (x 0.418) in −x, the fingertip face must sit behind it: TCP x 0.428–0.440.
- With a +Y side-pad (the only family with world-free IK at that reach), the start TCP is x 0.436 —
  **36 mm past the approved dry-run pick zone (x ≤ 0.40)**.
- The drag *end* (TCP x 0.343, remote near end exposed at x ≈ 0.20) is collision-free against the box
  for the same pose, so the exposed-end grasp is not the blocker; the start is.
- The in-zone alternative, a friction drag on the remote's top with the TCP at x ≤ 0.40, cannot be
  planned: the object's travel depends on unmodelled friction and there is no force/tactile feedback.
- Files: `scratch/probe_rearrange.py`, `scratch/probe_rearrange_near.py`.

**2) Push the box's near wall in −y, away from the remote.** A contact pose exists, but no plan.
- Contact pose (10 mm gap) that is clear of the measured box, flap, remote and table: face `+X`
  (pad end), lean +40°, side lean +20–30°, contact 16 mm over the table (z 0.2545).
  TCP (0.3512, 0.0844, 0.2547) and (0.3518, 0.0844, 0.2550), both inside the pick zone.
  2 of 41 searched poses are clear; all others penetrate the box/flap by 2–16 mm.
- The nudge planner does not produce it: `plan_nudge` checks the droop-*settled* pose and reports
  0.7–4.0 mm penetration for the +40° family, while the level poses it can solve are 50–150 mm inside
  the box. With the stock planner: 36 candidates tried, all refused at the start pose
  (`docs/boxpush_plan_20261127_123558.json`).
- The push is a rigid translation, so the hand–box relative pose is constant; the desk extends to
  y ≈ −0.52, so a 50–55 mm push keeps the box (far side −0.134) well on the table and in view.

**Post-push grasp is not validly measurable yet.** `nudge.simulate_pushed_capture` re-projects the
box's visible shell; a 55 mm simulated move re-measured the box **97.6 mm** away (and the rim 4.5 mm
higher), because a container's hidden inner surfaces and opening are not in the segment. On that
(unfaithful) scene the 5.5 cm run found one normal-branch grasp at TCP (0.3137, 0.1416, 0.2544),
refused by **0.3 mm** at the fingertip–table guard (3.7 mm vs 4.0 mm); 5.0 cm and 7.0 cm gave none.
Those numbers are indicative only, not a verdict (`docs/pick_place_trials/20261127_1422*_boxpush*`).

**Next, in order:** (a) a container-aware post-push scene (render the box's known solids at the pushed
pose) so the grasp can be measured honestly; (b) solve the push waypoints with cuRobo IK and check the
settled pose, or accept only poses with ≥5 mm settled clearance; (c) then the 10-trial
rearrange → grasp → drop run. No limit was loosened; `pipeline/nudge.py` is unchanged (the probe
patches were reverted).

---

## 2026-11-27 (15:10) — box push (option 2), container-aware scene: 35 mm gives a grasp and a place; 10/10 with one re-perceive

Dry run only. The box's *known* walls/floor are ray-cast at the pushed pose (`scripts/box_push_scene.py`)
instead of re-projecting its visible shell; the measured flap solids are added to the collision world.
A 50 mm rendered move re-measures the box within 0.9 mm (the old shell simulation was 97.6 mm out with a
4.5 mm rim error). Rendered scenes are flagged `box_push_rendered` and are not an approved scene.

**Push distance: 35 mm (3.5 cm), inside the 3–5 cm brief.**
- At 50 mm the grasp passes but the place does not: 6 of 12 drop targets are inside x ≤ 0.40 and all fail
  droop compensation (13 seeds unreachable); the reachable ones release at x 0.403–0.483, i.e. 3–83 mm
  past the approved dry-run place extension. Closest: **x 0.4029, 2.9 mm past x ≤ 0.40**.
- At 35 mm both the grasp and the place plan; the release is inside the extension.

**Grasp verdict: PASS 10/10, with one re-perceive.**
- First pass 9/10. Capture 123614 gives the reach-aware sampler 0 grasps (elongation 3.58; the other
  frames 3.74) and 0/12 perception candidates on the normal branch. A second frame (123616) passes.
- Passing grasp: TCP (0.3037, 0.1407, 0.2544), width 29.3 mm; guards approach 41.8 mm, grasp 4.6 mm,
  lift 4.6 mm (need 4). The other feasible station, TCP x 0.3134, is refused at 2.0–3.8 mm (need 4).
- Place: all phases guarded, minimum settled margin 12.7 mm.
- Trials: `docs/pick_place_trials/20261127_150654_boxpush35w` (10/10; T07 = retry on the next frame,
  labelled in T07R.json); capturer `docs/pickplace_captures_1234_boxpush35w.json`; box `docs/box_geom_1234.json`.

**Push contact waypoint: 5.7 mm settled clearance** (`docs/rearrange_push_clearance.json`).
- +X pad end, lean +40°, side +40°, 20 mm contact gap, contact 25.5 mm over the table:
  TCP (0.3026, 0.0946, 0.2614), 5.7 mm to the nearest solid (the table), cuRobo 0.0 (no penetration).
  Alternatives: (0.3225, 0.0955, 0.2612) 5.6 mm and (0.3525, 0.0969, 0.2611) 5.5 mm.
- With the stock 7 mm tip clearance the same pad corner is **0.4 mm into the table**; 4 of 19 poses with
  ≥5 mm are free of cuRobo penetration. The stock `plan_nudge` still does not emit the full leg plan.

**Speed (same 10 captures, warm planner):**

| stage | before | after |
|---|---|---|
| place plan, median | 2 094.6 ms | 1 903.3 ms |
| trial, median | 5 962.2 ms | 5 382.1 ms |
| trial, max | 15 294 ms | 15 118 ms |
| grasp select, median | 2 735.7 ms | 2 603.1 ms |

The retreat is now the planned descent reversed (no second plan); that is the measured saving. The six-phase
batching is not done: with the 312 ms capture the end to end is ~5.69 s, still over the 5 s target.

**Live refusals verified:** `tests/test_dryrun_zones.py` (4 passed): a live `RealBackend` raises on the pick
extension, `plan_place` returns `outside_workspace` on the place extension, and the approved workspace is
never dry-run-only. (The nudge check is unchanged.)

---

## 2026-11-27 (15:40) — the box-push legs cannot be emitted; the post-push grasp/drop is 10/10

Dry run only. The push *waypoint* is solved (5.7 mm settled), but the full leg plan is not. The leg
planner (`pipeline/box_push.py`, `docs/boxpush_leg_plan_123558.json`) reaches the pose and then stops:

| leg | planned | collision (closed fingers) | guard | hand/arm to box |
|---|---|---|---|---|
| approach (home -> +y pre) | yes, 209 pts | free, 0.0 mm | 47.1 mm (need 34.5) | 134.9 mm |
| in (+y 100 mm, 46 mm over table) | yes, 41 pts | free, 0.0 mm | 41.6 mm (need 22.0) | 108.3 mm |
| descend (24 mm at the station) | yes, 21 pts | free, 0.0 mm | 17.7 mm (need 4.0) | 8.3 mm |
| push (35 mm straight, 10 mm/s) | **no** | **29.95 mm into the non-box scene** at TCP (0.3026, 0.0395, 0.2735) | not reached | — |
| lift / home | not reached | — | — | — |

Why (each tried, no limit changed):
- vertical descent from 100 mm up: the wrist passes the box's outward flap, **38.0 mm** into it at
  TCP z 0.338;
- horizontal entry at 46 mm over the table (the guard's 40 mm transit minimum): clean at the 30/35 mm
  contact gap, so this is the family that got through approach/in/descend; the push then fails;
- side entry from -x: no free-space move from home to the pre pose (cuRobo refuses).

**Once per session, proved in the dry runs.** The push is one scene change; the ten trials each see the
same once-pushed scene, not a cumulative one: `box_2` y = **-0.0247 m in all ten** (T01-T10 and the retry),
never -0.06/-0.09; the template's nudge is a labelled no-op ("rearrange already applied"). The post-push
box is re-measured from the rendered capture: **74 ms** first, **22-24 ms** with the mask check after.
The better flow (measure once after the push, then cache) is what those 22 ms are.

**Re-perceive policy.** Capture 123614 gives 0 reachable grasps (elongation 3.58). A re-perceive on the
next frame costs a capture (~312 ms live) plus a full grasp select (~5.2 s) = **~5.5 s extra**, so it
cannot fit inside the 5 s: that frame is a fail for the 5 s budget, and the retry is a separate attempt.

**Ten trials (post-push scene, 35 mm):** 10/10, one re-perceive (T07 -> T08's frame). Per-trial plan
times: T01 15.1 s (cold), T02 5.17, T03 5.44, T04 5.24, T05 5.63, T06 8.39, T07 5.26, T08 5.35,
T09 5.41, T10 5.03. Median **5.38 s** planning; with the 312 ms capture ~5.69 s; worst **15.1 s**.
The six-phase batching is not done; the only speed change is the retreat = reversed descent (place
2.09 -> 1.90 s, trial 5.96 -> 5.38 s).

---

## 2026-11-27 (15:45) — current state: the grasp/drop scene is 10/10 but the push that makes it cannot be planned

**One-paragraph summary.** The post-push pick/drop is **10/10** on a box moved 35 mm in -y, but that
scene is **rendered** from the box's known solids and is **not an approved scene**. The push that would
produce it **cannot be planned** on this layout, so there is currently **no valid end-to-end run, dry or
live**. The physical change that would unblock it is to **move the remote +35 mm in +y (away from the
box)**, or the box -35 mm in -y; the derivation is below. Current speed: **median 5.38 s planning,
5.69 s with the 312 ms capture, worst 15.1 s** — not under 5 s.

**The push, last attempts (dry run; no threshold relaxed; no -x/+x extension):**
- *Near wall below the flap* (z 0.260): approach and in clean; descend grazes the scene by **1.6 mm**
  at TCP (0.3026, 0.1046, 0.2573); push not reached.
- *Near wall at the flap's lower edge* (z 0.290): approach clean; in grazes the scene by **1.9 mm**
  at TCP (0.3025, 0.1047, 0.3115).
- *Near wall at z 0.276*: approach/in/descend clean (guards 47.1 / 41.6 / 17.7 mm; box 134.9 / 108.3 /
  8.3 mm); the **push fails by 29.95 mm** at TCP (0.3026, 0.0395, 0.2735): 11.9 mm of it the remote,
  19.3 mm the box's wall solids, the rest other scene points; self-collision 0.0.
- *Above the flap*: there is no rigid wall (rim 0.3447 m; the flap rises above it), so contacts above
  0.355 m are in air.
- *Far side, from -y, hand inside the open box*: the contact is reachable and inside the zone; the
  push end and lift are at y -0.066, **6 mm past the pick zone's y min -0.06** (zone refusal).
- Verdict: **the robot cannot move this box from this layout** within the approved workspace.

**The physical change, with the number.** The 35 mm push passes the grasp because it puts the box's
near flap at y 0.076, giving the remote's near side (y 0.126) a **50 mm** gap. Without the push the flap
is at 0.111 and the gap is only 15 mm. To reach 50 mm by moving the remote instead: 0.111 + 50 mm -
0.126 = **+35 mm** (the remote's near side must reach y 0.161). So: **move the remote 35 mm in +y**, or
the box 35 mm in -y. The box move is the one the arm cannot plan; the remote move is the actionable one.

**Speed.** Median 5.38 s planning (5.69 s with capture), worst 15.1 s (first trial, cold). The six-phase
batching attempt (one merged holding leg, one merged empty leg) is **refused by the wall guard**:
`carry_merged` -4.9 mm into the box wall (need 31 mm), `home_merged` 38.5 mm (need 40). The six phases
remain; the median did not move below 5 s. The only speed change kept is retreat = reversed descent.

**Constraints.** The rendered scene is flagged `box_push_rendered` and is never approved; the live path
still refuses both extensions; no threshold was relaxed. Re-perceive stands: capture 123614 is a fail
for the 5 s budget; the retry costs ~312 ms capture + ~5.2 s grasp select.

---

## 2026-11-27 (16:00) — where the 5.3 s goes, and the speed floor

Warm planner, ten captures, medians over the successful trials (`stage_timings` now in each trial JSON):

| stage | median ms | share |
|---|---|---|
| trial, planning total | 5 322.6 | 100% |
| capture (live, outside planning) | 312 | — |
| perception: scan(s) | 238.4 | 4.5% |
| **grasp select** | **2 631.0** | **49.4%** |
| — grasp world (`set_world`) | 346.4 | 6.5% |
| — MotionGen (tried candidates) | 196.2 | 3.7% |
| — GraspGen-X + reach + guards + loop | 2 088.4 | 39.2% |
| **place plan** | **1 915.2** | **36.0%** |
| — drop-target search | 340.5 | 6.4% |
| — five leg plans (retreat reused) | 726.0 | 13.6% |
| — place world | 322.8 | 6.1% |
| — droop compensation (DLS) | 255.0 | 4.8% |
| — guards | 139.2 | 2.6% |
| — attach + target loop | 131.7 | 2.5% |
| trial setup (world/perceiver/executor), table watch, verify, home, overhead | 776.2 | 14.6% |

**Multi-goal (one call through the six place goals):** supported by this cuRobo
(`MotionPlanner.plan_pose_waypoints(waypoints, current_state, path_tolerance, final_tolerance, ...)`,
ordered TCP poses, up to 72 targets, world unchanged). **Not usable through our place planner as built:**
`_place_planner` creates it with `max_goalset=1` (`pipeline/curobo_worker.py:370`); the five-pose call
through it did not return in a trial run and was killed, so there is **no measured time**. Enabling it
needs a place planner with `max_goalset=5` and the spline controls; the GPU cost was not measured, but
the worker sits well under the 3.5 GB cap (the place planner adds only the attached object).

**Floor.** The largest remaining cost is the **grasp selection (2.63 s, 49%)**, not the six place phases
(0.73 s of plans). Even if a multi-goal place removed 0.4-0.5 s, the median would be ~4.85-4.95 s planning
(~5.15-5.25 s with capture): the 4.7 s planning target is **~0.6 s inside the current floor** and would
need the grasp selection or the per-trial world setup to get cheaper. The robot is not the cost; the
planner/models are.

---

## 2026-11-27 (16:20) — scene-keyed cache: hit 3.30 s, miss 5.32 s

The scene does not move between trials, so the grasp plan and the drop targets are cached on a key made
of the remote's and box's reported poses (`pipeline/scene_cache.py`): 3 mm position, 2 deg yaw, 3 mm top.
The thresholds cover the measured scatter (remote < 1 mm / 0.7 deg, box 1.4 mm / 0.74 deg) and are **not**
a safety tolerance. On a hit the cached grasp plan (the chosen TCP, the MotionGen legs) is reused, but the
cuRobo collision and **every** trajectory guard are **re-run on the current capture**: a cached grasp is
never trusted, and a refused one is never turned into an accepted one. The drop-target list is reused;
the six place legs are always re-planned and re-guarded. The world upload for the re-check still runs.

**Cache hit vs miss (same ten 35 mm captures, warm):**

| | median | worst |
|---|---|---|
| **cache hit** (9 unique trials) | **3 295.9 ms** | **3 486.7 ms** |
| **cache miss** (same ten, cache off) | **5 322.6 ms** | **15 124.9 ms** |
| miss, cold first trial | 15 233.6 ms | — |
| invalidation trial (11:10 moved scene) | 23 139.4 ms | — |

The hit case is under 5 s; the miss case is not. Both are reported as measured.

**Invalidation proved.** The 11:10 capture (the remote at (0.389, -0.136), the box moved) misses the
key and recomputes (23.1 s; no `cache: hit` in its record). Mid-run, capture 123614 hit the cache but
the re-check found the cached approach leg colliding on that capture and recomputed — the cache refused
a cached plan rather than accepting it. `tests/test_scene_cache.py` (6 passed) covers a 1 mm scatter
(hit), a moved remote, a moved box, a 3 deg yaw and a label change (all miss).

**Hit stage breakdown (medians):**

| stage | ms | share |
|---|---|---|
| trial, planning | 3 295.9 | 100% |
| grasp select (cache hit re-check: world + collision + guards) | 484.2 | 14.7% |
| **place plan** | **1 952.0** | **59.2%** |
| — drop search | 373.6 | 11.3% |
| — five leg plans | 726.0 | 22.0% |
| — place world | 325.9 | 9.9% |
| — droop compensation | 264.8 | 8.0% |
| — guards | 139.2 | 4.2% |
| — attach + target loop | 122.5 | 3.7% |
| scan | 82.0 | 2.5% |
| setup/table watch/verify/home/overhead | 777.7 | 23.6% |

The largest remaining cost is now the **place plan (1.95 s, 59%)**, not the grasp. The multi-goal
place planner is the lever there (supported by cuRobo, but the place planner is built with
`max_goalset=1`; the five-pose call hung and was not enabled).

## 2026-11-27 (17:10) — rearranged desk (user): 0/10 at stock limits; live not started

Dry run only; nothing moved (`motion_sent` 0). The box-push route is retired for this layout. Stock limits
throughout: approved WorkspaceBox (x 0.16–0.33, y −0.06–0.36, z 0.15–0.45), 4 mm fingertip–table, 35° hold,
10 mm drop wall margin, closed-finger cuRobo checks, every trajectory guard. Interpreter for the harness:
`Grounded-SAM-2/.venv/bin/python` (the system `python3` is now 3.14 without scipy; two early batches,
`165446`/`165629`, died on that import and are not results).

**Scene (fresh captures 20261127_165135/165136/165136_2, Tara's warm server; `docs/gap_report_1127_rearranged.json`):**
- table 0.2378 m, spread 0.6 mm; the remote has **not moved**: centre (0.352, 0.144), 124 × 37 mm, x 0.288–0.416, y 0.115–0.173;
- the box **moved about 8–10 cm in −y**: centre (0.387–0.397, −0.073 … −0.094), 332 × 98–145 mm outer, yaw 3–21°
  (the estimate is not stable frame to frame), rim **126–129 mm** above the table (rim z 0.367 m);
- gap remote → nearest box point (flaps included) **79–81 mm**; → box outer wall 132–145 mm; the nudge answers
  `not_needed` (≥ 60 mm). Desk edge beyond the remote's far side (+y) **45 mm**;
- **zone:** remote centre outside (x 0.352 > 0.33); box centre outside (x and y).

**Grasp + drop, stock limits (`20261127_165246_rearr_s2`, `20261127_170503_rearr_stock10`): 0/10.**
- 8/10: the scan keeps **0 perception grasp candidates** (24–31 per capture, all at x 0.34–0.37, outside x ≤ 0.33):
  fail at the plan, ~0.6 s;
- 2/10 (T02, T10): one candidate at TCP (0.329, 0.135, 0.252), 1 mm inside the zone; grasp planned and every
  guard ok; then **place_in refused by the approved WorkspaceBox**: pre-place (0.352–0.407, −0.093, 0.463–0.478).
- Diagnostic with the dry-run extensions (`20261127_165803_rearr_diag_ext`, flagged, not a result): grasp at
  (0.351, 0.144, 0.253), guards 55.4 / 4.5 / 4.5 mm; the place is refused even in the extension (12 drop
  targets, no droop-compensable IK).
- Offline drop search, left arm, three box estimates (`docs/drop_search/drop_search_1127_rearranged.json`):
  90 of 3 520 drops are reachable and guarded; **none inside the approved zone**. Best-margin list: release
  x 0.368–0.426, y −0.083 … −0.070. Nearest: release (0.385, −0.077, 0.392) — **55 mm past x 0.33, 17 mm past
  y −0.06**, pre-release 22 mm over z 0.45.

**Why no drop can be in the approved zone with the box here (geometry, no IK needed).** The held remote must
lie ≥ 10 mm inside the inner walls and the pads sit ≥ 12 mm from its end, so the release TCP must be ≥ 22 mm
inside the walls. The part of the opening inside x ≤ 0.33, y ≥ −0.06 is a triangle at most **6 mm** deep
(the near inner wall crosses y −0.06 at x 0.312). And the pre-place (object 80 mm over the rim, TCP 12.5 mm
above the object) needs rim ≤ 0.357 m for z ≤ 0.45; this box's rim is 0.367 m.

**What would unblock it (derived from the numbers above, not planned or verified):**
- the remote **~3–4 cm in −x** (toward the robot) so its candidates (now x 0.34–0.37) fall inside x ≤ 0.33;
- the box **inside the approved zone**: at least 22 mm of opening, with ≥ 60 mm to the remote. The left arm has
  passed in-zone drops before: 4/4 in r3, box at (0.214, 0.06), yaw 90°;
- a box **≤ ~120 mm tall** (rim ≤ 0.357 m), or a decision on z ≤ 0.45. That limit is not mine to change.

**Correction to the 15:45 summary.** The 10/10 box-push grasp/drop and r21 placed the remote in the
**dry-run place extension** (x ≤ 0.40, y ≥ −0.16, z ≤ 0.55), not the approved zone. The "+35 mm" unblock fixed
the grasp gap only; the place would still have needed the extension. No scene today has had an in-zone place.

**Step 3 / live.** The 10-trial dry run is 0/10, so the live trials did not start; nothing was sent. Cache: T10 hit
the grasp cache (T02's plan, re-checked); nothing reached a timed drop, so there are no hit/miss medians to report.
Fail-path time: 0.6 s planning + ~0.3 s capture; 24.4–24.6 s for the two place refusals (droop-IK search).
Live reset plan when it applies: a person puts the remote back between trials, every trial re-captures, and
most trials will be cache misses (the remote moves > 3 mm / 2°); hit and miss times reported separately.

## 2026-11-27 (17:25) — user-approved live zone for the rearranged layout: dry run 4/10; live not started

**Decision (user, via Bunty 8d184409):** widen the approved area for this layout only: x max 0.33 → 0.39, y min
−0.06 → −0.08, z max 0.45 → 0.475. Nothing else changes (4 mm fingertip–table, 35° hold, 10 mm drop wall margin,
closed-finger cuRobo, every guard, no push or nudge).

**Code:**
- `pipeline/autonomy.py`: a named `LIVE_ZONE_1127_REARRANGED` (x 0.16–0.39, y −0.08–0.36, z 0.15–0.475,
  `dry_run_only=False`). `DEFAULT_WORKSPACE` is unchanged, and the dry-run extensions stay dry-run only.
- `scripts/pick_place_trials.py --live-zone-1127`: applies the zone to both the pick and the place. Each record
  names it ("inside the user-approved live extension 2026-11-27").
- `pipeline/curobo_pick.py`: the live place gate now refuses zones marked `dry_run_only` (and unmarked ones by
  default) instead of every non-default zone.
- `pipeline/drop_place.drop_targets(zone=)`: drops are filtered to the zone (release and pre-release) **before**
  the top-12 cut. Before this, out-of-zone drops with larger margins filled all 12 slots. The first batch
  (`20261127_171243_rearr_livezone10`) was 0/10 because of that, with every place refusal outside the zone.
  The per-target zone check is unchanged.

**Tests:**
- `tests/test_dryrun_zones.py`: 20 pass. Exact bounds; the live extension is accepted at its edges and refused
  0.1 mm past each one; the dry-run extensions are still refused live.
- `tests/test_drop_place.py`: new zone-filter test.
- Suite: 487 passed, 4 skipped (torch-only test files excluded).

**Dry run, 10 fresh captures, camera time included, scene cache on (`20261127_171828_rearr_livezone10b`): 4/10.**

| trial | grasp cache | result | release TCP / pre-release TCP | settled margin | end to end |
|---|---|---|---|---|---|
| T01 (cold) | miss | place: no droop-compensable IK (13 targets) | — | — | 23.6 s |
| T02 | hit | place: no droop-compensable IK | — | — | 22.6 s |
| T03 | hit | place: carry guard, hand 14.8 mm from the box wall (need 40) | — | — | 24.2 s |
| T04 | miss (cached grasp collided) | grasp: no plannable grasp | — | — | 4.1 s |
| T05 | hit | place: no droop-compensable IK (best residual 73.5 mm) | — | — | 22.1 s |
| T06 | hit | **pass** | (0.3722, −0.0713, 0.3945) / z 0.4745 | 18.3 mm | 23.9 s |
| T07 | hit | **pass** | (0.3723, −0.0715, 0.3944) / z 0.4744 | 18.7 mm | 22.9 s |
| T08 | hit | **pass** | (0.3723, −0.0718, 0.3944) / z 0.4744 | 19.0 mm | 23.1 s |
| T09 | miss (cached grasp collided) | grasp: no plannable grasp | — | — | 4.5 s |
| T10 | hit | **pass** | (0.3722, −0.0719, 0.3946) / z 0.4746 | 18.9 mm | 23.2 s |

- **Grasp:** every planned grasp is at TCP (0.3312, 0.141, 0.2517), inside the new bounds.
- **Passing drops:** inside the new bounds by 18 mm in x and 8 mm in y. The pre-release is **0.4–0.6 mm**
  under z 0.475, so this drop has essentially no z margin.
- **Timing:**
  - grasp-cache hits, passing trials: median 23.2 s, worst 23.9 s;
  - grasp-cache misses: T04 4.1 s and T09 4.5 s (both fail at the grasp);
  - cold first trial: 23.6 s (planner cold start 61.2 s, separate).
- **Where the time goes:** about 20 s per trial is the drop search. The stored drop reach map does not fit this
  box, so every trial runs the full geometric search. The drop cache never hit, because the held offset differs
  per capture.
- **Table:** the session table check refused three times (3.2–4.2 mm spread against 3 mm). Frame-to-frame
  table depth is now 2–4 mm, against 0.6 mm at 16:51, with the scene visibly unchanged. No limit was changed.
  The 17:12 batch also had two table-watch trips (3.8 mm, 0.51°).

**Live:** not started (4/10, not 10/10). Nothing was sent to the arm. Reset rule for when live applies: after
every trial that drops the remote, a person takes it out of the box and puts it back where it lies now. That is
left of the box, about 4.5 cm from the desk's front edge, centre near (0.352, 0.144) in the body frame, the
long axis along the desk, buttons up. Then the next trial re-captures (a grasp-cache miss).

## 2026-11-27 (18:00) — the four failure kinds explained; keyed drop map; table check cause

Dry run only; nothing moved; no limit changed. Same ten captures as the 17:19 batch, replayed
(`docs/pickplace_captures_1127_rearranged10.json`), with the user-approved live zone unless stated.

**Per failure (17:19 batch):**

| trial(s) | what blocked it | measured fix | higher z? | box move? |
|---|---|---|---|---|
| T01, T02, T05: no drop pose | Search order, not a limit. The 12 drops tried were the widest-margin ones (22.7 mm), all at y −0.077 … −0.080, where the arm has no droop-compensated pose. The reachable drops (18 mm margin, y −0.072/−0.073) ranked below the 12-target cut. | Keyed reachable-drop map (below): **all three pass** (`rearr10_map3`). | not needed: passing pre-release z 0.4745 ≤ 0.475 | not needed |
| T03 (carry 14.8 mm), T10 (carry 6.0 mm in `rearr10_map2`) | The grasp was reused from T01's capture (cache hit; collision and guards passed). Its lift end leaves no droop-compensated straight rise to the drop height, so the carry is a direct joint move past the near wall, 6–25 mm from it (40 mm needed). | Re-plan the grasp on the trial's own capture once when the place refuses after a cached grasp: **both pass** (`rearr10_map3`; also `t03t10_livezone`). | **0 mm**: a dry-run zone with z ≤ 0.525 passes them at pre-release z 0.4745, inside 0.475 (`DIAG_z525`) | not needed |
| T04, T09: no grasp | The capture shows 915–960 depth points 8–11.5 mm above the table within 3 cm of the remote that are not the remote. Most passing frames show 0–282; T07 shows 615 and passed only because its cached grasp still cleared. The cached grasp collides with them and reach finds 0/14 grasps. This is table-depth error (see the table check below), not geometry. | Not fixed by z or by a box move. Fix the depth exposure on the desk; not measured, the camera is not changed here. | no | no |

**Box moved, stock zone (`run_box_moved.py`, `20261127_174224_boxmoved156`): 0/10.**
- At the requested (0.214, 0.06), turned 90°, the box's flap solids come **2.8 mm** from the remote (walls alone
  33 mm). The nearest pose with ≥ 60 mm is **(0.156, 0.06)** (58 mm in −x). The box is rendered there from its
  known walls, with the flap solids in the collision world. Perceived back at (0.160, 0.060), yaw −90°, rim 0.364 m,
  outer width 78 mm (the measured box is 93 mm).
- 5/10 fail at the scan: the remote's candidates are past x 0.33, as before. 1/10: no grasp. 4/10: **no drop target in the stock zone**.
- Every geometric drop over this box has pre-release z ≥ **0.4619 m**: **11.9 mm over the stock 0.45**. No drop
  margin exists to report, because no drop is in the zone. This box's height (rim 125 mm above the table) rules out
  the stock zone anywhere. The approved live extension (z 0.475) would admit 98 geometric drops (not IK-checked).

**Result with both fixes, approved live zone, same ten captures (`20261127_175223_rearr10_map3`): 8/10.**
- T01–T03 and T05–T08, T10 pass; T04 and T09 fail at the grasp (depth).
- Settled drop margin 18.0–19.0 mm. Pre-release z 0.4745: **0.5 mm** under 0.475. Grasp TCP inside the approved
  WorkspaceBox from T03 on. The place uses the live extension (x 0.353–0.372, y −0.072/−0.073).

**Speed: keyed reachable-drop map** (`scripts/build_drop_map.py`, `drop_place.load_reach_map(box=)`).
- Built once from the session box: 506 in-zone drops, **64 reachable**, 67 s (geometry 39 s, IK 25 s), stored as
  `docs/drop_search/left_reach_map_1127_rearranged.json`.
- Used only when the box matches its key (3 mm, 2°, 3 mm rim, the scene-cache tolerances). Every leg is
  re-planned and re-guarded.
- Hold model: the object's centre is 5.7 mm below the TCP (as measured in the trials). A 3 mm model put the
  borderline drops under the 5 mm rim rule and the map contributed nothing (`rearr10_map`).

| same ten captures, planning only | drop search | trial (grasp-cache hit) median / worst | cold first trial |
|---|---|---|---|
| map miss (`rearr10_map`, geometric search) | 18.4–20.3 s | 21.1 s / 23.4 s | 22.2 s |
| **map hit** (`rearr10_map3`) | **0.31–0.41 s** | **2.94 s / 3.14 s** (T03 re-plan: 9.1 s) | 4.1 s |

**Fresh captures, end to end with the camera (`20261127_175547_rearr10_fresh_map`): 7/10, but on a moved scene.**
Between 17:22 and 17:55 the box was moved. The session box is now (0.347, −0.033), yaw −3.5°, rim 0.353 m (it
was (0.386, −0.075), 3.6°, 0.364), and the room door is open. The keyed map correctly **missed** (57 mm away).
The older unkeyed 12:34-scene maps fit the new box, so the drop search still took 0.31–0.36 s.
- Passing trials, grasp-cache hit, end to end: median **3.68 s**, worst **3.93 s** (capture 0.28–0.64 s).
- Grasp-cache miss T04: 4.78 s (pass). Cold first trial T01: 7.73 s (fail).
- Failures: T01 and T02, descend guard −3.2 mm into the near wall; T03, no grasp after the re-plan.
- Pre-release z 0.4647 (10 mm under 0.475), margins 16.8–18.3 mm.

**Table check (3.2–4.2 mm spread against 3 mm): depth on a clipped white desk, not a real table change and not
sensor noise.**
- In the left image, **20–23 % of the desk pixels are at ≥ 250 of 255** (right image 14–19 %); the desk patch reads 253.
- Clipped pixels have no texture to match, so the stereo depth there is interpolated.
- The clipped share rose from 19.6–21.2 % (16:51–16:59) to 21.0–23.3 % (17:05–17:22). The table-top scatter rose
  with it: sd 0.25–0.65 mm before, 0.7–1.6 mm after, range up to 4.4 mm within one second of frames.
- Mean brightness stayed at 128–129.5, and frame-to-frame noise on the unclipped wall stayed 2.1–2.4 grey levels,
  so the sensor got no noisier. The images show the desk unchanged.
- The per-frame correlation of clipped share with table top is weak (0.28), so this is the likely cause, not a proven one.
- The fix is lower or fixed exposure on the stream, or a matte, textured mat on the desk. Neither is changed here;
  the 3 mm limit is unchanged.

**Open for live:** the grasp re-plan after a refused place is valid only before the grasp executes. On the robot,
`place_in` is planned after the hold, so live needs the place planned **before** the grasp is executed. Live stays off.

## 2026-11-27 (18:15) — objects moved closer (user): layout measured; dry run stopped, the room went dark

Dry run only; nothing moved; no limit changed. The per-failure and box-move studies for the old layout were
dropped (Bunty 9b12e45a).

**Layout (fresh captures 18:02, `docs/gap_report_1127_closer.json`):**
- remote: centre **(0.295, 0.146)**, yaw −175.8°, x 0.232–0.358, y 0.123–0.169 (124 × 37 mm);
- box: per frame (0.344–0.351, −0.018 … −0.034); session box (18:03) **(0.349, −0.017)**, yaw 5.3°,
  inner 345 × 101 mm, rim z **0.354** (115–119 mm above the table);
- gaps: remote → nearest box point **87 mm**, → outer wall 94–125 mm; desk edge beyond the remote (+y)
  **35–36 mm** (one frame did not see it).

**Zone fit:**
- **Grasp:** the remote's centre is inside the stock zone (x 0.295), but its far end reaches x 0.358.
- **Drop:** the stock zone cannot hold it. Over this box the lowest reachable pre-release is z **0.4519**, 1.9 mm
  over 0.45, so 0 of 1 162 reachable drops are in the stock zone.
- In the approved extension (x ≤ 0.39, y ≥ −0.08, z ≤ 0.475), **all 1 162 fit and 1 001 keep ≥ 5 mm** from every
  limit. Best: release (0.346, −0.011, 0.372) with margins x 43.8, y 68.9, z 23.1 mm. These are map numbers,
  not trial numbers.

**Drop map:** the harness's `--build-drop-map` builds it once per session if no keyed map matches the session box:
`left_reach_map_auto_20261127_180351.json`, 8 280 candidates, 1 162 reachable, **460 s** (geometry 52 s, IK
407 s; this box's opening admits 16× more candidates than the 17:19 one).

**Table check (3 mm, unchanged):**
- 18:02 refused at 3.4 mm. The 18:03 session passed at 2.4 mm.
- Cause: the plane fit on the white desk, not the desk and not the camera as a whole.
  - Within each 5-frame set the remote's top and the box rim hold to 1.0–1.4 mm, while the fitted table moves
    up to 4.2 mm. The table fit anti-correlates with the remote top (−0.62), so this is not physical motion.
  - The remote's apparent height swings 13.2–17.6 mm (true 14.6 mm).
  - In the low frames about 8 500 clipped desk pixels leave the table band (17 200–19 600 → 10 900–11 100 at
    table height), and the fit moves 2.5 mm.
  - Fitting only unclipped pixels does **not** fix it (spread 2.9–4.6 mm): the whole white desk is textureless.
- Fix: a matte, textured mat under the work area, or lower or fixed exposure. Not changed here.

**10-trial run (`20261127_180348_closer10`): did not start.**
- After the session and the map, the first trial capture had **no detections**; nor did "table.", "remote control." or "box.".
- A raw frame at 18:13 (`frame_181307_dark.png`) shows the room lights off: mean brightness about 20 of 255,
  against 126–129 before.
- No trial ran. The map and session are kept; the next session reuses the map if the box key matches
  (3 mm / 2° / 3 mm rim).

**Before live, unchanged:** the harness has no live path (`--live` refuses). The place must be planned before the
grasp executes (the cached-grasp re-plan is dry-run only). Table-fit noise of up to 4 mm matters against the
4 mm fingertip–table clearance.

## 2026-11-27 (18:35) — layout preflight at every session start

Dry run only; nothing moved; no limit added or changed.

**What it does** (`pipeline/layout_preflight.py`; harness `--preflight`, `--preflight-only`): at the start of
every session, on the session's own fresh init captures, before any trial:
1. **Seen?** Image brightness (≥ 60 of 255) and the remote and box segmented. Nothing detected at all gives
   "switch the room lights on".
2. **Table?** The session table init, 3 mm unchanged. If it refuses, darkness is checked first.
3. **Where?** Remote footprint, session box, remote → box gap (60 mm, the nudge threshold), desk edge, and false
   depth points next to the remote.
4. **Fits?** **One planning-only trial (P0)** through the existing planners and guards. Every planned pose (grasp
   TCP, carry via, pre-release, release) must be inside the stock zone or the approved extension, **≥ 5 mm from
   every limit**.

Verdict: `OK`, or `NOT OK` + reasons + the smallest move in user terms. Moves come from the measured geometry
and are marked **(estimate)** unless re-run on a rendered scene:
- remote beyond reach → "move the remote ~N cm toward the robot";
- too close to the box → "~N cm further from the box";
- box outside the zone → x/y move of the box;
- rim too high → "use a lower box";
- reachable box whose drop still fails → back to the **nearest layout that passed** (`docs/layout_ok.json`;
  real layouts only);
- noisy depth next to the remote (> 500 false points; good frames 0–282) → "fix the lighting", not a move;
- a box measured > 20 mm off the last passing box → "box misread".

**Automatic rebuilds:**
- The drop map is checked against the session box at every session (`ensure_drop_map`) and rebuilt on a miss.
- The scene cache keys on the reported poses, so a moved box or remote misses on its own.
- Shown below: built for the bad pose (300 s), reused when the box came back (hit).

**Runs:**

| run | scene | verdict | smallest margin to the extension limits x / y / z |
|---|---|---|---|
| `181607_preflight_current` | 18:03 captures (last lit before the dark; recorded) | **OK** (extension) | 53.5 / 76.7 / 11.4 mm (stock: x −6.5, z −13.6) |
| `181804/182503_badbox60` | same, box rendered 6 cm away from the robot (0.409, −0.017) | **NOT OK**: drop descent 4.1 mm from the near wall (7 needed) → "move the box ~6 cm toward the robot" (estimate) | — |
| `182617_badbox60_fixcheck` | box rendered at the suggested pose | **OK**, same margins: the suggestion is **checked** on a rendered scene | 53.5 / 76.7 / 11.4 mm |
| `preflight_fresh_dark` (18:17) | fresh, after the lights came back with a lamp from the left | **NOT OK**: table check refused at 5.7 mm | — |
| `183026_closer10_pf` (18:30) | fresh, same layout | **NOT OK**: no plannable grasp. **1 608** false depth points next to the remote (18:03: 7); box read as 295 × 53 mm (true about 345 × 101); table 2–3 mm lower | — |

The 18:30 session printed the earlier wording ("move the remote ~2 cm"). Re-evaluated with the final code on
the same captures and P0 (`preflight_reeval.json`), it says to **fix the lighting**. The layout did not change:
the remote is at (0.296, 0.146) in both.

**Not done:** the 10-trial run on the closer layout. The preflight stops it under the current light. Tests:
`tests/test_layout_preflight.py` (10); suite 499 passed, 4 skipped.

## 2026-11-27 (18:55) — full set before motion; the wall-clipping drops; operating zone for this box

Dry run only; nothing moved; no limit changed. The 17:22 → 17:55 box move was the user ("moved the objects a bit closer").

**1. The whole pick is planned before the first motion (live blocker closed in code).**
- `AutonomyLoop(pre_motion_check=…)` calls `RealBackend._full_set_check` for every chosen grasp **before the
  attempt's first motion**, in both `run()` (live) and `plan_only()` (dry run).
- The check plans the drop (lift end → carry → descend → retreat → exit → home, every guard) for that exact grasp.
- If the drop is refused, nothing moves: the cached grasp is dropped, then the same pose is re-planned once, then
  the next candidate. The retry budget is the loop's.
- `place_in` reuses the checked plan for that grasp. The old after-the-fact "re-plan after a cached grasp" in
  `place_in` is removed, so the dry run now follows the live order exactly.
- Tests:
  - `tests/test_autonomy.py::FullSetBeforeMotionTest` (3): a refused drop leaves no move, open or close call; a
    refusal then a pass executes only the passing grasp, and nothing had moved at either check; `plan_only`
    reports the refusals.
  - `tests/test_full_set_live.py` (2): a **live** `RealBackend` whose drop planner refuses makes `grasp()` fail with
    zero motions and clears the grasp cache; with a passing drop, `plan_place` runs before the first motion.

**2. The two drops 3.2 mm into the box wall (17:55 T01/T02): fixed in planning, by other drop points.**
- At 17:55 no map existed for this box pose, so the drops came from the unkeyed 12:34-scene maps. Those fit this
  opening but descend along its near wall.
- Now a keyed map for this box is built once (`--build-drop-map`). When it matches, it is used **alone**; the
  unkeyed maps are a fallback only (`drop_place.load_reach_map`).
- Replay of the same ten 17:55 captures (`20261127_184332_replay1755_fullset`): **10/10**.
  - Drops at about (0.380, −0.020 … −0.022), settled margin 17.9–21.4 mm; the wall check is unchanged.
  - The 17:55 grasp failure (T03) also passes.
  - Smallest margin to the extension limits over all poses and trials: **x 9.3, y 58.3, z 7.0 mm** (≥ 5).
  - Planning (cache hit) 3.25–3.57 s; first trial 8.0 s. Map build 320 s once.
- These are recorded captures under the room light, not a fresh run.

**4. Operating zone for this box.** The default WorkspaceBox cannot work with this box. Its rim is 125 mm above
the table (rim z 0.354–0.364), and every drop over it starts at pre-release z ≥ **0.4619 m**, against the
default z ≤ 0.45; 0 of 1 162 reachable drops fit. **The approved extension (x ≤ 0.39, y ≥ −0.08, z ≤ 0.475) is the
operating zone for this box.**

**3. Exposure:** handed to Tara, who owns the camera (`scripts/exposure_metrics.py` gives the shared metrics).
Baseline under the lamp now on (18:30): clipped desk 27.9 %, table sd 0.64 mm / range 1.5 mm, false depth points
next to the remote median 1 708 (good frames 0–282), brightness 131. Waiting on her before/after.

**Fresh 10-trial run on the new layout: not run yet.** Under the current lamp every grasp is blocked by false
depth points (preflight 18:30), so it waits for the exposure result. Live is still off.

## 2026-11-27 (19:15) — live mode in the harness (gated, offline-tested); table uncertainty; manual exposure

Nothing moved. Live mode is code and tests only.

**Live mode** (`scripts/pick_place_trials.py --live --live-session 1 --dry-gate <batch> [--live-zone-1127]`):
- **Refused before any camera or robot call** (`live_static_refusal`) unless: fresh frames (`--live-session`),
  **one trial per run** (a person resets the remote between trials), a `--dry-gate` batch, and no dry-run-only zone.
- **Gate** (`pipeline/live_gate.py`), checked after the session's preflight. The batch must have:
  - ≥ 10 dry-run trials, all passed, `motion_sent` 0;
  - every planned pose (grasp, carry via, pre-release, release) **≥ 5 mm from every limit** of the live zone;
  - that zone not dry-run-only;
  - its session box matching the live session box (3 mm / 2° / 3 mm rim);
  - preflight OK, and age ≤ 6 h.
- **Backend:** `make_live_backend` = `run_instruction.build_real_backend` (MoveIt + SafeExecutor + cuRobo + guards)
  with the session zones. Dry-run zones raise. Plan-before-move is on.
- **Live hooks:**
  - finger encoder (+ motor torque) for `verify_hold`;
  - a fresh frame for `verify_placed` and for each table watch before a descent;
  - `nudge` returns not-needed only when the preflight gap is ≥ 60 mm, otherwise the trial stops (no push live).
- After the trial: `LIVE trial: PASSED / STOPPED at …`, then `PAUSE …` with where the remote goes back (from the
  preflight's measurement).
- **Tests:** `tests/test_live_gate.py` (12):
  - the gate passes 10 clean trials, and refuses 9 trials, a failed trial, a pose 4.5 mm from z max, motion sent,
    a moved box, a NOT OK preflight, a stale batch, and a dry-run-only zone;
  - the harness refuses live without the gate before touching the camera (monkeypatched to fail if reached);
  - **the harness's live backend, with a refused drop, executes no grasp** (zero move, open or close calls);
  - dry-run zones are refused by the live backend.
- Not tested: anything on the robot (ROS, MoveIt, CAN). The first live trial is the first real test of those hooks.

**Exposure (Tara):** the camera is now on manual exposure, 24 000 µs (was auto); restore command in
`~/OpenBot/Shared/camera_exposure_1127.md`.
- Clipping went from 66 % to 0 %, false points from 578 to about 1, and table range to 0.6–0.9 mm.
- The table now reads about 2 mm lower: auto exposure's clipping biased it **up**.
- **New problem:** the fitted table tilt scatters 0.55–1.03° between frames (auto: 0.06°), and the session box
  scattered 25 mm / 19 mm / 9.6° in one set.
- The 18:55 run (`185533_closer10_manualexp`) was stopped by its preflight: the P0 table watch saw a tilt change of
  0.72° against the unchanged 0.5° limit. No trial ran. Asked Tara for an intermediate setting.
- Preflight rules fixed meanwhile:
  - a table-watch trip now says "nothing to move: the camera's table reading is unstable";
  - "box misread" now uses the session's own frame-to-frame box spread, not an older session's size (that size came
    from the biased auto exposure).

**Table-estimate uncertainty vs the 4 mm fingertip clearance (proposal; nothing loosened):**
- **What the numbers say.**
  - Auto exposure: height range up to 4.4 mm and a +2.1 mm bias (the desk read high, so the error happened to be on
    the safe side, but nothing guarantees that sign).
  - Manual exposure: range 0.6–0.9 mm, no clipping bias, tilt noise 0.55–1.03°. That tilt is about 1.7 mm of height
    error 10 cm from the plane's centre.
  - The session check (range ≤ 3 mm) and the watch (≤ 3 mm, ≤ 0.5°) bound the scatter between frames, not a common
    bias.
- **A. Add the measured uncertainty to the clearance:** fingertip floor = 4 mm + the session's height range + its
  tilt term at the grasp point.
  - Cost: no motion, computed per session. About 1–3 mm less finger overlap on the 14.6 mm remote (about 10.6 mm
    straight today); fewer grasps.
  - Does not catch a common bias, such as the 2 mm clipping bias or a hand-eye z error.
- **B. Recommended: a calibrated fixed table plane.** Touch the desk with the closed fingertip at 4 points, slowly
  and supervised, with joint currents watched.
  - That gives the table in the robot frame, independent of camera and exposure. It also measures the hand-eye z
    error, the largest unquantified error in this stack.
  - The guards then use the fixed plane. Each session's stereo estimate is only checked against it: refuse if the
    difference is more than 2 mm.
  - Cost: one supervised calibration with robot motion (about 30–45 min including the safety setup; needs the
    user's approval), redone whenever the desk or the camera head moves. Until it exists, A is the fallback.

## 2026-11-27 (19:20) — new layout, room light restored, Tara's exposure: preflight OK, dry run 10/10, live gate passed

Dry run only; nothing moved; no limit changed.

**Camera (Tara):** manual exposure 33 000 µs, gain 2, contrast 0 (restore command in
`~/OpenBot/Shared/camera_exposure_1127.md`).
- The tilt scatter at 24 000 came from the black mat, which went untextured after H.264 encoding. Contrast 0 lifts it.
- Her session-check simulation: 0.27° and 0.8 mm across the 5-frame reference; then at most 0.17° and 1.2 mm.

**Preflight (fresh frames 19:06, `20261127_190646_closer10_final`): OK** inside the approved extension.
- Table 0.2355 m, height spread 0.7 mm across the 5 init frames, **absolute plane tilt 0.71°** (the desk's slope
  in the body frame, not a variation). Brightness 88. Clipping about 0. False depth points next to the remote 0.
- Remote (0.295, 0.146), yaw −175.6°. Box (0.349, −0.030), yaw −4.4°, inner 348 × 91 mm, rim z 0.352.
- Gap 87 mm; desk edge beyond the remote 36 mm.
- Box frames still disagree by 17 mm in y and 8.7° in yaw. Tara: the single-frame fit flips between two readings,
  likely because of the open flaps; she is fixing it. The session uses the median.
- P0 margins:
  - stock zone: x 23.8, y 39.3, **z −18.4 mm** (the default zone cannot hold this box's drop);
  - extension: x 83.8, y 59.3, z 6.6 mm.

**Drop map:** the saved maps did not match. Under the new exposure the session box reads at a new pose and size
(key 0.3488, −0.030, −4.45°, rim 0.352). It was rebuilt once: **279 s**, part of the session cold start.
P0 used it (hit).

**10 dry-run trials, fresh frames, camera time included: 10/10.**

| | value |
|---|---|
| grasp | (0.294, 0.147, 0.249), every trial; cache hit T01–T10 (P0, the cold miss, 7.55 s) |
| drop | release (0.305, −0.021, 0.388), pre-release z 0.4684; drop map hit 9, cached drop targets 1 (T05) |
| settled wall margin | 22.6–23.5 mm (≥ 10) |
| smallest margin to the extension limits (every pose, every trial) | **x 83.8, y 59.3, z 6.6 mm** (≥ 5) |
| table watch before grasp / drop (change vs the session init) | height −1.32 … +0.25 mm (≤ 3); **tilt change 0.00–0.36°** (≤ 0.5, max T02). In a dry run both watches read the trial's one frame, so the two values are equal; live takes a new frame for each |
| full-set refusals before motion | 0 |
| end to end, grasp-cache hit (10) | **median 2.99 s, worst 3.18 s** (capture 0.27–0.33 s) |
| grasp-cache miss | none among T01–T10; the preflight trial P0 was the cold miss: 7.55 s planning |
| session cold start | planner 57.1 s, drop map 279 s, preflight 7.8 s |

**Live gate (`pipeline.live_gate.check_live_gate` on this batch): PASSED.** 10/10, all ≥ 5 mm (z 6.6 mm is the
tightest), same box key, preflight OK.

**Live not started:**
- The arm is not connected: `can0` and `can1` do not exist, and no MoveIt or controller process runs. Bringup
  (`scripts/openarm_pick.zsh`) and a person at the e-stop are needed before the first live trial.
- Open risks for the first live trial, unchanged: the table plane (proposal B, fingertip touch-off, not done); the
  hand-eye is from CAD, not from an observed calibration; the robot-side hooks (MoveIt, CAN gripper reads) are
  untested.
- If it runs: one trial per run (`--live --live-session 1 --dry-gate docs/pick_place_trials/20261127_190646_closer10_final
  --live-zone-1127`). After each trial the remote goes back to (0.295, 0.146): on the desk left of the box, about
  3.6 cm from the desk's front edge, long side along the desk, buttons up, 8–9 cm from the box.

## 2026-11-28 — table touch-off prepared and dry-run offline (the user approved one supervised session)

Nothing moved. The live run is gated: Bunty relays the user's confirmation (arm powered, CAN connected, bringup
running, user at the e-stop) before `--execute`.

**Code:**
- `pipeline/touchoff.py`: point planning, the touch loop, aborts, plane fit, camera-vs-robot error,
  `session_check` (2 mm), and a simulated arm.
- `scripts/table_touchoff.py`: `--plan`, `--simulate`, and `--execute`. `--execute` needs `--user-present` and a
  plan from the last 2 h; the gripper closes first, hovers go through MoveIt + the trajectory guard, and the 1 mm steps
  are direct slow goals to the left trajectory controller.
- Wired in (inactive until `config/table_touchoff.json` exists):
  - the harness checks the camera's table against the touched plane each trial and stops at > 2 mm;
  - the guards then use the touched plane's highest point;
  - the layout preflight reports the same check.

**Plan** (`outputs/touchoff/20261128_140854_plan`, camera table 0.2355 m from the 19:06 session):
- The first defaults, (0.20, 0.00) etc., were refused: the box stands there, and the direct joint path to a hover
  30 mm over the desk is refused by the guard (7.5–13.2 mm from the table).
- The approach is now home → high hover (150 mm) → straight down to the hover (30 mm), both guarded.
- A 6 × 9 grid over the stock zone shows where straight-down hovers are reachable; it is patchy.
- With the remote and box removed, the 4 points: (0.20, 0.04), (0.29, 0.07), (0.29, 0.16), (0.20, 0.13). All
  are plannable and on the white desk (grey 162–236; (0.29, 0.16) lies under the remote today).
  - Guard minimum 26.9–27.0 mm on the paths.
  - Joint margin 0.131–0.290 rad.
  - Stiffness **0.42–0.63 N per mm** of overshoot (droop-model kp).
  - 41 steps of 1 mm, from 30 mm over the estimate to 10 mm under it.

**Dry runs** (simulated arm, true table 2 mm above the camera's estimate, 0.1 mm encoder noise):
- Clean: 4/4 touches.
  - Recovered heights are within 0.1 mm of the simulated table; the plane residual is 0.05 mm.
  - Peak residual before stopping 1.5–2.7 mm (≈ 1–1.7 N).
  - The arm is back at the high hover after every touch.
- Faults injected at point 2 each abort, return high, stop the session, and save nothing:
  - obstacle 12 mm up: "something is in the way";
  - sideways drift: 3 mm against the 2 mm limit;
  - torque jump at step 2;
  - no table within 10 mm under the estimate;
  - hover baseline 4.0 mm against the 3 mm limit.
- Tests: `tests/test_touchoff.py` (14). They cover the table found within 0.5 mm for offsets of −6 … +6 mm, every
  abort path, the plane fit, the 2 mm session check, the preflight refusal, and `--execute` refusing without the
  user flag or a fresh plan. Suite: 531 passed, 4 skipped.

**Untested until the session:** the ROS and CAN side (MoveIt joint goals, the direct step goals, the joint-state
reads, the CAN torque read, the gripper close). The touch loop is the same code in simulation and live.

**User procedure:** `~/OpenBot/Shared/table_touchoff_procedure.md`.
