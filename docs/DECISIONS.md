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
