# OpenArm autonomy: plan, architecture, checklist

Owner: Bunty (Chief of Staff). Human in loop: Aniket (physical setup, approvals).
Last updated: 2026-11-04 (evening: calibration audit, static table, guards, perceiver, NL runner).

## Goal (MVP)

A high-level natural-language instruction is accepted by the robot, decomposed into
atomic subtasks, and executed on hardware without per-step human commands. First
demonstrable use case: orienting packages arriving on a conveyor belt.

"Atomic" means: an existing, tested API call. The MVP does not invent skills; it
composes them. The skills that must exist and be trustworthy are:

| skill | contract |
|---|---|
| `scan()` | refresh perception; return recognised objects with body-frame poses |
| `move_to(pose, speed)` | collision-free motion to a TCP pose in `openarm_body_link0` |
| `grasp(obj)` | approach, close, verify; return success/failure with evidence |
| `lift(dz)` / `place(pose)` | vertical transfer, release |
| `orient(obj, target_yaw)` | rotate the grasped object about the tool axis |
| `home()` / `abort()` | retreat safely / stop everything |

## Architecture as it must be (differs from the proposed diagram)

The proposed split puts ROS 2, CAN, safety and motion on the Jetson. **The hardware
does not currently allow that**, and this is the single most important finding:

- The bimanual arms are wired to **this PC** through the innomaker USB2CAN-X2
  (candleLight/gs_usb `1d50:606f`, two channels: can0 = robot left, can1 = robot right).
- The **Jetson has no ROS installation** (`/opt/ros` is empty) and **one** onboard
  CAN interface (`can0`, mttcan). Bimanual motion needs two.
- Measured 2026-11-04: no USB-CAN adapters present on the PC; the Jetson's `can0`
  is DOWN. Nothing is wired for motion right now.

Therefore, for the MVP:

```
Jetson Orin Nano Super                 RTX 3080 PC (this machine)
  AR0234 stereo head                     receive H.264 + matrices (TCP 5001)
  rectify + encode                        GroundingDINO -> SAM2 -> CREStereo
  push SBS H.264 (UDP 5000)               grasp sampling -> planning
  push matrices (TCP 5001)                ros2_control + MoveIt -> CAN -> arms
                                          LLM task decomposition
```

Everything stays on the PC because that is where CAN, ROS 2, the calibrated
kinematics and the GPU already are. The Jetson stays a camera server.

**Migration path if motion must later move to the Jetson** (documented, not done):
install ROS 2 on the Jetson, add a second CAN interface (onboard `can0` + one USB
adapter), replicate `openarm_ros2` there, and keep the perception bridge identical
because it is already network-based. Cost: a day of provisioning plus a full
re-verification of joint zeros on the new host. Do this only when a real constraint
(e.g. cable length to the conveyor) forces it.

## Milestones

M0 Stabilise — the model and the motion stack are trustworthy
M1 Perception end to end — detection, depth, grasp candidates
M2 Collision-aware planning — the scene contains the real obstacles
M3 Execution integrity — droop, grasp verification, retry, abort
M4 Task decomposition — instruction to subtasks to atomic calls
M5 Conveyor use case — moving target, orientation

## Checklist

### M0 Stabilise
- [x] CAN side mapping verified (can0 = left, can1 = right) and encoded in the launcher
- [x] Joint-1 zero calibrated against an operator-verified pose
- [ ] J2-J7 directions and zeros: "verified by observation" was wrong for left J7, which was reversed
      until 2026-12-25 (DECISIONS D15). Left J6 and the right wrist still need a hand test.
- [x] Hand-eye validated: 7.7 mm radial against a known object; head depression 56.17 deg
      (not the 45.92 deg in the CAD)
- [x] Gripper: correct action type, 1 mm goal tolerance, gap = 2*(pos - 2 mm)
- [x] move_group given acceleration limits; explains the earlier 99999 failures
- [x] Preflight gate: refuses on CAN down, all-zero joint states, duplicate move_group,
      placeholder hand-eye, empty planning scene
- [ ] USB-CAN adapter (innomaker USB2CAN-X2, two channels) reconnected; can0/can1 UP -- operator reports it is connected; confirm with `scripts/hw_check.sh` (TEST_PROTOCOL T0-T1)
- [ ] Arm returned to a known safe pose after the box-collision incident
- [x] Read-only hardware inventory: `scripts/hw_check.sh` (CAN state + error counters, motor fault nibbles by passive listen, ROS graph, duplicate rsp/move_group, GPU, LLM endpoint, Jetson camera)
- [x] Joint-zero audit tool, motors disabled: `scripts/joint_audit.py` (gravity J1/J2, stop midpoints J3-J7, mapping, sign, live RViz mirror, corrected URDF) -- D9
- [ ] Limp audit run on both arms; corrections applied in openarm_description (TEST_PROTOCOL T3)
- [x] Raw-motor vs /joint_states comparison by passive CAN listen (`joint_audit.py passive --ros`)
- [x] `goto_zero.py` targets the computed REST pose (q = 0 is now ~50 deg forward because of the J1 origin offset) and guard-checks the path
- [x] Stage-2 marker calibration: solver + pose planner + collector (`scripts/fiducial_calib.py`) -- D9. Tested in simulation, not yet on the arm

### M1 Perception
- [x] Rectified intrinsics (P1) used for back-projection, not K1 (4.9 % lateral error removed)
- [x] Grasp sampling working: analytic antipodal sampler (`pipeline/grasp_sampler.py`).
      CGN rebuild proved impossible (no CUDA 11 toolchain; only 13.1 installed) — D1.
- [x] Grasp candidates carry an estimated width; `close_position_for_width` bounds the
      squeeze. Measured 1.0 mm error on a 42 mm box, 5.5 mm on a 50 mm cylinder.
- [ ] Detection prompt set covering conveyor packages (default scan prompt: "package. box. parcel. shipping label.")
- [x] Real Perceiver for the skills/autonomy loop: `pipeline/perceive.py` (candidates, centroid, package yaw, label direction) -- D11

### M2 Planning
- [x] cuRobo installed and verified on the 3080 (7.5 GB env, batched IK 1.7-7.7 ms/pose)
- [x] Proven: with no world, the planned path goes through the box (0.0 mm clearance);
      with the box, 20.4 mm clearance in 96 ms. The crash was a missing world.
- [x] Depth-driven collision layer exists (`pipeline/obstacles.py`)
- [x] Mask-guided grouping (`--group mask`): the SAM2 segment becomes its own obstacle and
      the target is no longer inside a scene-sized box (073238: 10x23 cm blob -> own 8x10 cm
      box). Aggregate over-coverage unchanged (14.8x): what remains is the room.
- [ ] Object count per frame is 25-34; octomap still the option if planning time suffers.
- [ ] Planning scene populated live, with the self-filter fed real joint states
- [ ] Path cleared against the real obstacle set, verified in RViz
- [x] Static, thick, never-expiring table in the planning scene (`config/static_scene.yaml`, `scripts/publish_static_scene.py --watch` from `openarm_pick.zsh`); preflight requires it -- D10
- [ ] Table tape-measured (`measured: true`) and verified against the real table in RViz (TEST_PROTOCOL T4-T5)
- [x] Target clearance check (fingertips/palm vs table) + droop-aware trajectory guard on every plan (`pipeline/table_guard.py`, `MoveItExecutor(validator=...)`) -- D10
- [x] Perceived support slab 12 mm -> 50 mm; the obstacle layer never touches `static_*` ids

### M3 Execution
- [x] Closed loop `pipeline/autonomy.py`: grasp verification, lift verification, retry x2
- [x] Gravity droop compensated on targets (`SafeExecutor`, GravityModel.compensate) and checked along paths (TrajectoryGuard) -- unverified on hardware
- [ ] Droop sweep on hardware to fit kp (`scripts/droop_sweep.py --execute`)
- [ ] MoveItExecutor exercised on hardware (never has been)
- [ ] Place verified, not just executed

### M4 Decomposition
- [x] Skill API defined and exposed to the LLM planner (pipeline/skills.py)
- [x] LLM planner: instruction -> ordered subtasks -> skill calls (pipeline/planner.py; OpenAI-compatible endpoint)
- [x] Failure path: a skill fails, the planner re-plans rather than repeating
- [x] End-to-end runner `scripts/run_instruction.py`: plan-only / --simulate / --execute (preflight, region check, per-step operator confirmation, SafeExecutor + TrajectoryGuard, run record)
- [ ] First instruction executed on hardware (TEST_PROTOCOL T7-T8)

### M5 Conveyor
- [ ] Moving target: estimate package pose and velocity, predict, intercept
- [ ] Orientation objective and success metric -- objective defined: label direction (package centroid -> label centroid) to the goal yaw; metric: post-place re-scan label yaw error < 15 deg (to implement as place verification)
- [ ] Conveyor world regions measured (`config/world_conveyor.json`)

## Non-negotiables (learned the hard way)

1. No motion without a populated collision world. The box was punched because MoveIt
   had `collision_objects=[]`.
2. No motion on all-zero joint states. CAN went down and the interface reported 0.00
   for every joint; a plan from that pose would have been fiction.
3. No grasp attempt at a pose that batched IK says is infeasible. Straight-down grasps
   at table height solve 8/100 without obstacles, 4/100 with.
4. Nothing moves while the human is not present. Documented motion is approved per
   attempt, not standing.

## Non-negotiables added 2026-11-04

5. No motion without `static_table` in the planning scene. Perceived slabs expire
   and do not cover the near edge.
6. No motion after a joint-zero change until the limp audit reads OK/CORRECT with
   no MAPPING/SIGN/LIMIT flags.
7. "Zero" is not "rest". With the J1 origin offset, q = 0 points the arm at the
   table. Use the computed rest pose.
