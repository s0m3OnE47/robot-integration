# Algorithm decisions

Each entry: what was chosen, what else was considered, why, and what would change the
decision. Written to be argued with — every number here was measured on this machine
or this robot, not quoted.

---

## D1. Grasp pose generation

**Chosen: analytic antipodal sampling** (`pipeline/grasp_sampler.py`). The CGN branch of
this decision is closed, not deferred: see the verdict below.

**CGN rebuild verdict: impossible on this machine, measured 2026-11-04.**
`~/miniconda3/envs/cgn` runs TF 2.8.0 but cannot load `libcudart.so.11.0` — the CUDA 11
runtime is gone. The only toolkit installed is `/usr/local/cuda-13.1` (`nvcc` 13.1), and
PointNet2 custom ops must be compiled against the same CUDA major version as the TF that
loads them. pip only offers CUDA 12+ wheels. There is no combination of (TF 2.8, CUDA
11.2, nvcc) available, so the ops cannot be rebuilt; a TF version bump would also break
the repo's CGN checkpoints. Do not spend more time on it.

**Alternatives considered**

| candidate | why not (yet) |
|---|---|
| Contact-GraspNet (in repo) | ops compiled for TF 2.2 / CUDA 10.1; fails to load (`libcudart.so.10.1`, then an undefined TF 2.2 symbol). Rebuild needs nvcc 11.2, and only CUDA 13.1 is installed system-wide. |
| AnyGrasp | separate SDK and licence; heavier integration for an MVP. |
| Analytic antipodal sampling | no training, deterministic, easy to verify; produces worse grasps on cluttered/occluded scenes. Good enough for the MVP where objects are isolated on a belt. |
| 6-DoF GraspNet / GSNet | another training pipeline to stand up; no gain over CGN at this object scale. |
| Pure top-down heuristic | rejected as the primary method: measured **8/100** reachable without obstacles and **4/100** with, because of this arm's joint limits. Any single-pose heuristic will fail most of the time. |

**Measured after implementing it** (2026-11-04, `tests/test_grasp_sampler.py`):

| scene | candidates | width (true) | TCP vs true centre |
|---|---|---|---|
| synthetic box 90x42x60 mm | 5 | 41.0 mm (42.0) | 16.4 mm, inside the box |
| synthetic cylinder d=50 mm | 6 | 44.5 mm (50.0) | 12 mm |
| synthetic box 100x110 mm | 0 | — | correctly refused (jaw max 80 mm) |
| recorded remote (20261101_075536) | 4 | 41.8-47.5 mm | — |

The cylinder under-reads by 5.5 mm because the visible half-disc undercuts the diameter;
for a box (the conveyor case) it is 1 mm. Every candidate carries `width_m`, which
`autonomy.close_position_for_width` turns into a bounded squeeze.

**Reasoning:** the grasp sampler is not the bottleneck today — pose feasibility is. A
sampler that emits many candidates cheaply is more valuable than one that emits a
single confident pose, because we filter candidates by reachability anyway.

**Would change if:** the rebuild succeeds and CGN scores meaningfully better on the same
scene; or if packages on the belt arrive in clutter, where analytic sampling degrades.

---

## D2. Collision world construction

**Chosen:** depth map -> body-frame point cloud -> voxel downsample -> cluster -> fit
boxes -> publish `moveit_msgs/CollisionObject` with TTL.

**Alternatives considered**

| candidate | why not |
|---|---|
| MoveIt's `DepthImageOctomapUpdater` | the plugin is **not installed** in this ROS 2 Lyrical build; the occupancy monitor fails to load. Would have been the least-effort correct answer. |
| Octomap published directly | needs `octomap_msgs` + the octomap library; a heavier dependency than boxes, and the boxes are adequate for belt-scale objects. **Preferred upgrade path** if over-coverage persists. |
| nvblox (GPU TSDF/ESDF) | ships inside Isaac ROS, tied to specific ROS distributions and CUDA 12; poor fit for Lyrical. |
| Semantic split on SAM2 masks | **implemented 2026-11-04** (`--group mask`, the default). Numbers below; geometric clustering kept as the fallback for unmasked points. |

**Measured after mask grouping** (both recorded runs, 640x400, 2 cm voxels):

| run | mode | obstacles | published volume | over-coverage | target covered by |
|---|---|---|---|---|---|
| 20261101_075536 | geometric | 29 | 0.467 m3 | 14.8x | one 39.6x71.7x57.3 cm blob |
| 20261101_075536 | mask | 34 | 0.467 m3 | 14.8x | its own 12.0x4.4x2.5 cm box |
| 20261101_073238 | geometric | 23 | 0.182 m3 | 8.7x | a 10.1x23.0x1.6 cm blob |
| 20261101_073238 | mask | 25 | 0.161 m3 | 7.6x | its own 8.2x9.8x2.3 cm box |

The aggregate over-coverage barely moves, and that is the honest result: what is left is
the *room* (wall, box sides, floor edges), not the object. The metric that matters —
"is the grasp target inside a scene-sized box" — flips on both runs. Two supporting
changes were needed to get there: the support slab now models the material *below* the
surface (it used to swallow the bottom 24 mm of anything standing on the table), and a
geometric box that overlaps a published segment is carved around it.

Still ~25-34 collision objects per frame. Acceptable for MoveIt, but it is 25 RRT
collision checks, and an octomap remains the lower-object-count answer if planning time
becomes visible.

**Reasoning:** the crash was not a planning-algorithm failure. With no world, cuRobo
does exactly what MoveIt did — plans straight through the box (0.0 mm clearance). The
missing input was the obstacle, not a better planner.

---

## D3. Planner

**Chosen:** MoveIt (OMPL RRTConnect) with acceleration limits defined, plus a batched
IK feasibility filter before planning.

**Alternatives considered**

| candidate | verdict |
|---|---|
| cuRobo as the planner | works (verified), 96 ms across the box with 20.4 mm clearance, and 1.7-7.7 ms/pose batched. Not adopted as the executor yet: it is not a drop-in replacement for `/move_action`, needs its own world representation, and the arm has never executed anything from it. |
| PILZ (PTP/LIN) | already loaded; good for straight-line segments, not for cluttered approach paths. |
| STOMP/CHOMP | loaded; smoothing optimisers, not needed until paths exist. |
| MoveGroup default adapter chain | failed with 99999 until `has_acceleration_limits` was set; `AddTimeOptimalParameterization` refuses without them. Worth knowing: this looked like a planning failure and was a configuration omission. |

**Reasoning:** plan with the stack that already executes trajectories, and use the GPU
only where it is clearly better — filtering thousands of candidate poses.

---

## D4. Pose feasibility filtering

**Chosen:** batch candidate poses through cuRobo IK (GPU) and keep only feasible ones.

**Evidence:** straight-down grasps at table height are reachable **8/100** (no
obstacle) and **4/100** (with the box). Generating 100 candidates takes 170-770 ms.
MoveIt's KDL IK agrees that these poses are infeasible, so this is kinematics and joint
limits, not a solver weakness.

**Alternatives:** raise KDL seeds (128 seeds only moves reachability to 69 % on
FK-generated poses), or accept plan failures at runtime and retry — rejected because a
failed plan costs seconds and teaches nothing.

---

## D5. Gravity droop

**Chosen (proposed, unverified):** characterise the offset at several poses and correct
the commanded target.

**Alternatives:** a model-based gravity feedforward in the hardware interface (correct,
but a C++ change plus dynamics identification); raising kp (stiffer, wastes torque,
still droops because torque feedforward is hard-coded to 0.0); closed-loop correction
from perception (slow, needs the object in view throughout).

**Evidence:** measured **65 mm** below command on a real move (-54 mm x, -38 mm z). No
planner compensates for this.

---

## D6. Task decomposition

**Chosen (proposed):** LLM planner over a typed skill schema (JSON tool definitions),
one instruction -> ordered subtasks -> skill calls, re-planning on failure.

**Alternatives:** behaviour trees (deterministic, but every new instruction is a new
tree); PDDL/task planning (rigorous, needs a full symbolic domain model we do not have
and will not have for a conveyor MVP); a fixed script (not the product).

**Reasoning:** the MVP is a proof that a high-level instruction is carried out. The
decomposition layer is where the product value is; the skills are the substrate. The
LLM's job is to choose and order skills, never to compute geometry.

---

## D7. Depth

**Chosen:** keep CREStereo (in repo, GPU, already fused with the calibrated stereo pair).

**Alternatives:** RAFT-Stereo / IGEV (better metric accuracy, another model to host);
active depth (no such sensor on the robot).

**Note:** depth was never the problem. The intrinsics mismatch was — the pipeline fed
CGN raw `K1` (fx 286.95) while depth came from `P1` (fx 300.98), a 4.885 % lateral scale
error, 45-68 mm at frame corners. Fixed; re-projection residual went from 15.84 px to
0.000 px.

---

## D8. Task decomposition: LLM over a typed skill schema

**Chosen:** an LLM proposes an ordered list of `{skill, args}` calls; a local
validator (not the model) decides whether that list is legal; the executor runs
it and hands failures back for a bounded re-plan. The LLM sees the skill
registry, the world state and the failure history. It never sees a camera, a
solver, or a pose it could compute, because no skill accepts a pose argument --
targets are object ids and named regions, resolved by the backend from
perception.

**Alternatives considered**

| candidate | verdict |
|---|---|
| Behaviour tree | Deterministic and inspectable, but the product is "accept a natural-language instruction". Every new instruction becomes a new tree and a new hand-written recovery branch; that is the thing we are trying to avoid. Still the right answer once an instruction set is fixed and audited. |
| PDDL / task planning | Gives proofs and optimality, but needs a symbolic domain model (predicates, object fluents, effects) that we do not have and would have to maintain against a perception stack that is still changing. The cost lands before the first demo; the benefit (guaranteed plans) is only real if the model is already correct. |
| PDDLStream / integrated task-and-motion | The rigorous version of the above, with sampling for geometry. Best long-term answer, largest up-front cost, and it still needs the same skill contracts this layer now defines. |
| Fixed script | Not the product: the whole claim is that a high-level instruction is decomposed. Useful only as a fallback demo. |
| End-to-end VLA policy | No skill boundary means no precondition checks and no audit trail; cannot be debugged with the existing verification in `pipeline/autonomy.py`. Out of scope for the MVP. |

**Reasoning:** the decomposition layer is where the product value sits; the
skills are the substrate. A typed schema gives the LLM a small, closed action
space and gives us a place to refuse: the validator rejects an unknown skill, an
invented argument, a raw pose, an out-of-range lift, a `place` before a `grasp`,
a `home` while carrying, and any motion on a stale observation -- all before a
trajectory is requested. That is the property a behaviour tree gives for free
and an unconstrained LLM does not; the schema is how we buy it back without
enumerating instructions.

Re-planning is deliberately narrower than "ask again". The failed call is
blocked outright: a plan-level repeat is the same attempt with a new timestamp,
not a retry -- the rule `autonomy.py` already applies to failed grasp poses.
Transient faults are retried inside the skill backend (`RetryingBackend`), only
for skills the registry marks retryable; the planner exists for what a retry
cannot fix (wrong object, blocked region, an orientation that needs a regrasp).
An identical plan is rejected by key, each object has a two-attempt cap, and
there are hard bounds of 12 steps and 3 re-plans. When the budget is spent the
runner goes home and stops rather than looping.

**Would change if:** the instruction set stabilises and is audited, in which
case the recorded plans become behaviour-tree branches and the LLM is only the
front end that selects one; or we need multi-arm concurrency and scheduling
guarantees, where an HTN/BT with explicit resource locks is the honest tool; or
the symbolic domain becomes stable enough that PDDLStream's guarantees are
worth its maintenance. The skill registry and validator survive all three
switches unchanged -- they are the contract, not the planner.

---

## D9. Joint-zero calibration method (2026-11-04)

**Chosen:** two stages. (1) A **limp-arm audit**: gravity equilibrium for J1/J2,
two-stop midpoints for J3/J5/J6/J7, the straight-elbow stop for J4, plus mapping
and sign checks, motors never enabled (`pipeline/joint_calib.py`,
`scripts/joint_audit.py`). (2) A **marker least-squares fit** of J1-J6 and
of the bending of J1-J3 under load, using *measured* encoder angles
(`pipeline/marker_calib.py`, `scripts/fiducial_calib.py`). The gripper holds the marker.

**Why:** the current J1 error (~50 deg, patched as a URDF origin yaw of +/-0.878)
is what single-stop-plus-nominal-travel produces when this robot's back-stop is
not where the CAD puts it (~31 deg behind vertical, not 80). Gravity and two-stop
midpoints don't share that assumption. The fiducial stage uses measured joint
angles, so the 65 mm droop is not in its residual.

**Alternatives:** vendor zero tool alone (cause of the problem); eyeballing RViz
(misses the 2-3 deg on J3/J5 that is 20-35 mm at the TCP); per-joint printed jigs
(fabrication); touch-probing the table (corrupted by droop and the soft wrist
gains); laser tracker (unavailable). Details and numbers in
`docs/TABLE_AND_CALIBRATION.md`.

**Measured (synthetic, tests/):**
* stage 1 recovers offsets to 0.05 deg (stops) and 0.1 deg (gravity with
  +/-0.6 deg friction)
* stage 2, 30 poses, 3 mm / 1 deg tag noise: J1-J4 <= 0.55 deg, J5 <= 0.8 deg
* J6 is weakly observable (2-5 deg), so J6/J7 come from stage 1
* the URDF's own hanging equilibrium is 0.869 rad, not 0.878: today's snapshot
  is 1.2 deg (left) and 2.0 deg (right) from it

**Would change if:** stage 1 shows large friction spread on J1/J2 (> 2 deg). In
that case, use stage 2 for those joints too.

## D10. Table collisions: static world + droop-aware trajectory guard (2026-11-04)

**Chosen:**
* a measured, 150 mm-thick, never-expiring `static_table` published through
  `/apply_planning_scene` (`config/static_scene.yaml`,
  `scripts/publish_static_scene.py`, started by `openarm_pick.zsh`, required
  by preflight)
* `table_guard.check_target` on every TCP target
* `TrajectoryGuard`, which checks every planned trajectory as the arm will
  *settle* (q - tau_g/kp, densified to 0.01 rad)
* `SafeExecutor`, which droop-compensates targets and refuses to plan without
  the static scene

**Why:** five independent causes (`docs/TABLE_AND_CALIBRATION.md`, section 1):
* a 2 s TTL table
* a 12 mm slab vs ~26 mm of hand travel between OMPL collision checks
* the near edge invisible to the head camera, with the hands hanging 14 cm
  below the table top
* targets below the table accepted
* uncompensated droop

A better planner fixes none of these.

**Alternatives:**
* MoveIt `padding` on the robot links: inflates everything, including the
  fingers that must approach the table, and still ignores droop.
* An octomap from depth: dynamic, and still blind to the near edge.
* A torque feed-forward in `v10_simple_hardware.cpp` (removes droop at the
  source; preferred long-term, see D5) is a C++ change in a repo this session
  could not reach.
* A lower `longest_valid_segment_fraction`: helps cause 2 only, and costs
  planning time everywhere.

**Measured:** with the droop model and 40 mm transit clearance, an elbow-first
unfold from hanging clears the table only if the near edge is >= 0.36 m in front
of the shoulder plane (`publish_static_scene.py --report`).

## D11. Perception -> task layer (2026-11-04)

**Chosen:** `pipeline/perceive.py`. GDINO -> SAM2 -> CREStereo run in the
Grounded-SAM-2 venv (subprocess, unchanged), and a numpy-only adapter builds
`autonomy.Perception`:
* grasp candidates from the analytic sampler (D1), ranked with a workspace whose
  zmin comes from the table
* per-segment body-frame centroid, yaw (PCA of the mask's points) and extent
* a **label direction**: the vector from the package centroid to a "shipping
  label" detection inside its mask

`RealBackend.scan` puts these into the world state, so `orient(label_up)` has a
measured label pose instead of none.

**Why:** the skills and the autonomy loop took a `perceive` callable that nothing
implemented for hardware, and `orient` required a `label_yaw_rad` that nothing
produced.

**Alternatives:** a dedicated label/barcode detector (better, a training job);
OCR on the label text (slow, needs a readable label); package yaw only (enough to
align with the belt, not to fix which way the label faces). The adapter carries
both yaw and label direction.

**Limits:** label direction needs the label on the *top* face. A label on a side
face needs a regrasp, which the skill set does not have (`orient` refuses with
`goal_needs_regrasp`).

## D12. Where things run, revisited (2026-11-04)

The proposed split (Jetson: cameras, ROS 2, CAN, safety, motion; RTX 3080:
perception, planning, LLM) is still the right *end state* for a conveyor cell. The
MVP keeps motion on the PC because that is where the USB2CAN-X2 is plugged in and
where ROS 2 (Lyrical), the calibrated description and the GPU already are. The
Jetson has no ROS install and one CAN port (bimanual needs two).

Jetson -> PC already uses compressed (H.264) rectified SBS frames over UDP, with
matrices over TCP: the "compress (optional)" box in the plan is done, and stays
because 2x 2.3 MP raw at 30 fps does not fit the link.

Migration trigger: cable length to the conveyor, or a safety requirement for an
independent motion controller. Cost: ROS 2 on the Jetson, a second CAN channel
(the X2 moves with it), `openarm_ros2` built there, and a full T2-T3 re-check of
joint zeros on the new host.

The LLM runs once per instruction (plus at most 3 re-plans). Latency matters
little; correctness of the JSON matters a lot. Any OpenAI-compatible endpoint
works (`OPENARM_LLM_*`). On the 3080, GDINO + SAM2 + CREStereo leave limited
VRAM, so a small instruct model, CPU offload, or a hosted model all fit. The
validator, not the model, decides whether a plan runs.

**Amendment (same day): dynamic table.** On request, the static table became
*permanent but dynamic*:
* its top height follows perception: median of the last 5 plane fits, accepted
  only within +/-3 cm of the configured height
* far/side edges grow-only
* the near edge is configured only
* a bad or missing fit keeps the last table

Rejected: fully perception-driven extents (the recorded run's plane "extent" is
the camera frustum, not the table, and the near edge is never visible);
re-anchoring the band on the last fit (lets the table ratchet onto a box lid,
which the same run contains at 0.267 m). Tests: `tests/test_table_guard.py`
(dynamic section).

## D13. Fixed plan for "put the remote in the box" (place_in) (2026-11-26)

**Decision.** Put-X-in-the-box instructions ("pick up the remote and put it in
the box", "place the remote inside the box", "drop the remote into the box")
no longer go to the LLM. `planner.TemplateProposer` recognises them
(`PLACE_IN_RE`), binds the words to perceived ids, and emits
`scan → grasp(obj) → verify_hold(obj) → place_in(box) → verify_placed(obj, box) → home`.
If the ids are not yet in the world it emits `[scan]` with `continue: true` and
binds once on the scanned world (`MAX_CONTINUATIONS = 1`). Its plans go through
the same `build_plan` validator as the LLM's. Compound, negated or ambiguous
instructions (two remotes) are not guessed at: they go to the LLM or are
refused before anything moves.

**Contract** (`pipeline/skills.py`, agreed with motion): `place_in(container)`
has no clearance, height or drop argument, and it is not retryable at any level.
`verify_hold(object)` and `verify_placed(object, container)` are non-motion
reads. `place_in` requires a verified hold. On the real backend all three fail
closed until their hooks exist (`place_in` body, `hold_check`,
`placed_check`, `box_geometry`).

**Change to D8.** D8 said a scan never makes a failed call new. A skill can now
declare `rescan_retries` and `rescan_retry_codes`. The failed call may then come
back that many times, only behind a `scan()` in the same plan. Only
`grasp` (1) and `verify_hold` (1, on `not_held`) declare it, and the
per-object cap (2) still holds, so the pick is retried once in total.
`place_in` declares 0.

**Recovery.** A pick failure with an empty hand leads to one rescan and re-pick.
A second pick failure, or a `verify_placed` failure, sends the arm home and
aborts. A failure while holding (a `place_in` failure, or `hold_uncertain`)
aborts with "still holding", and the gripper is never auto-released.

Tests: `tests/test_place_in_plan.py`.

### D13a. nudge before the pick (2026-11-27)

The remote lies 1.4–5 cm from the box's near wall, closer than the 20 mm palm
clearance, so the user decided (via Bunty) to push it clear first. The new skill
is `nudge(object, away_from)`, and it has no distance, direction or clearance
argument: the backend chooses the push. A real push marks the object's pose stale
(`stale_objects`), so `grasp` is refused until a `scan()`. A second push without
a re-scan is refused. The template always plans the push:
`scan → nudge → scan → grasp → verify_hold → place_in → verify_placed → home`.
The backend answers `not_needed` when the object is already clear. A Skill's
`benign_codes` turns that code into a success with no effect, so the plan simply
continues. Any other nudge failure is not retried; the hand is empty, so the arm
goes home and aborts. `RealBackend.nudge` fails closed (`not_implemented`) until
the motion stack replaces its body. Tests: `tests/test_place_in_plan.py::NudgeTest`.

### D14. The way up ends above home, the way down ends inside the elbow limit (2026-12-25)

**Up.** The unfold vias were searched for a table at 0.224 m. With the table at 0.2385 m
(approved 2026-11-12), and 0.2404 m measured on 2026-12-25, the leg from the last via to
home came 33.4 mm from the table against the 40 mm required, so every unfold was refused.
The route now goes to a point 7 cm above home, then down. No clearance was changed.

**Down.** `fold_arm.py` aimed at the measured hanging pose, J4 0.021 rad. The limits added
on 2026-12-14 refuse J4 under 0.040, so every fold was refused. The fold now ends at J4 0.06.

**Stop after a failure.** The retry, confirm and stop-at-pregrasp wrappers never passed
`abort()` on, so a failed run crashed instead of cancelling. They do now. After a failure
the arm holds; it is not sent home unasked.

**Still open.** An arm that hangs with J4 under 0.040 rad is refused at its start. That is
the joint-limit guard doing what it says; allowing it is the operator's decision.

Tests: `tests/test_unfold.py::TestRealTable` runs both ways against `config/static_scene.yaml`,
so a new table height that breaks a route fails a test first.

### D15. Left joint 7 turns the other way (2026-12-25)

**What was wrong.** The URDF mirrored the left joint 7 axis (`0 ${reflect} 0`, so `0 -1 0`). On the
robot a positive J7 turns the left hand the other way. In the head-camera image of the raised arm the
drawn hand pointed to the remote and the real one did not, and an operator hand test the same evening
showed RViz bending opposite to the wrist. A zero calibration cannot fix this: it shifts a joint, it
does not reverse it. J7 sits near zero when the arm hangs, so the error was invisible there and about
130 deg wide in the raised poses.

**Fix.** The axis is `0 1 0` in `openarm_description` and in every copy made from it (planning model,
left-arm model, FK chain, zero guide, test data, and the cuRobo files outside this repository). Motor
directions, encoder zeros and the hardware driver are untouched. The J7 values of the unfold and fold
vias are negated, which gives exactly the same hand path as before, so the clearances found for them
hold for the real wrist now. Measured encoder poses are not negated.

**A stale bring-up is refused.** The bring-up reads its model once, at start. `scripts/preflight.py`
compares `/robot_description` with the planning model and refuses when the arm joints differ.

**No SciPy at run time.** Robot runs use the system Python, which has no SciPy; the approach stopped
on that import. `pipeline/near_points.py` does the two distance tests with NumPy.

**Still open.**
- Evidence is one camera pose and the hand test, left arm only. The right wrist and J6 are not checked.
- About 6 cm between the drawn and the seen hand remains. It is not J7: joint zeros, the camera pose or
  flex. Calibrate before a pickup.
- The pick planner takes the raised arm in the picture for an obstacle. On capture `20261225_205328`
  no approach is planned until the arm's own points are removed, and with the 6 cm error the normal
  2 cm margin does not catch them all. Calibrate first, then filter them.
- Without `--run-table`, dry runs use `outputs/table_live.json`. Tonight's file is 7 mm too high, and
  every grasp on the remote is then refused as too low.

Tests: `tests/test_v1_model.py`, `tests/test_near_points.py`.
