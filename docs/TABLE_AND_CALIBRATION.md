# Table collisions and the RViz-vs-real mismatch: diagnosis and fixes

Written 2026-11-04. Every number below was computed from this repository's URDF,
configs and recorded data; nothing here has run on the arm yet (no shell on the PC
from the session that wrote it). The test protocol that confirms or refutes each
claim on hardware is `docs/TEST_PROTOCOL.md`.

---

## 1. Why the hand hits the table

Five independent causes. Any one of them is enough to cause a collision.

| # | cause | evidence | fix |
|---|---|---|---|
| 1 | The table existed in MoveIt only as a **perceived** slab with a **2 s TTL**. When the obstacle layer stops, the table is gone. | `pipeline/obstacles.py` `ObstaclePublisher(ttl=2.0)`; `scripts/plan_transfer.py` comments: the world "has gone to zero twice" | `config/static_scene.yaml` + `scripts/publish_static_scene.py` add a permanent `static_table` through `/apply_planning_scene`. It is started by `openarm_pick.zsh` (`--watch` re-adds it if move_group restarts) and required by `preflight.py`. The obstacle layer never adds or expires `static_*` ids. |
| 2 | The slab was **12 mm** thick. OMPL checks a motion every `0.005 x` the joint-space extent: sqrt(sum of squared joint ranges) = 8.6 rad, so every 0.043 rad, which is **up to ~26 mm of hand travel** between checks. A 12 mm slab can be stepped over. | arithmetic on the URDF limits | Static table 150 mm thick. Perceived support slabs raised to 50 mm. |
| 3 | The perceived slab only covered **what the camera sees**. With the arms hanging, the **hands are ~14 cm below the table top** (hanging TCP z = 0.071 m, table top z = 0.2123 m). The first forward swing therefore goes **into the near edge**, which the head camera (56 deg down, looking forward) cannot see. | FK of the URDF at the rest pose; `DESK_Z` in `plan_transfer.py` | The static table is defined by tape measurements, including `x_near`, not by what the camera sees. `publish_static_scene.py --report` computes the near-edge distance needed. |
| 4 | **Targets under the table were accepted.** `WorkspaceBox.zmin` = 0.15 m and the default place regions at z = 0.20 m are below the 0.2123 m table top. The fingertips reach 5.5 mm beyond the TCP. | `pipeline/autonomy.py`, `pipeline/planner.py` DEMO_WORLD | `table_guard.check_target` refuses any TCP target whose fingertips come within 4 mm of the table, or whose palm comes within 20 mm. Applied in `SafeExecutor`, at world load (`run_instruction.py` refuses bad regions) and in grasp ranking (`workspace_zmin` = 0.2248 m). |
| 5 | **Gravity droop** (65 mm measured, 80-116 mm predicted near the table) puts the real hand below the planned path. MoveIt checks the commanded path only. | `docs/DROOP.md` | `TrajectoryGuard` checks every planned trajectory *as the arm will actually settle* (q - tau_g/kp at each sample, densified to 0.01 rad), with 40 mm transit clearance that relaxes to the fingertip clearance only within 10 cm of the target. `SafeExecutor` also droop-compensates targets so the settled TCP lands on them. |

### The near-edge result, worth knowing before placing the table

From the rest pose (arms hanging), bending only the elbow to 90 deg sweeps the
hand forward at low height. With the droop model and 40 mm clearance, that motion
clears the table only if the **near edge is at least 0.36 m in front of the
shoulder plane** (`python3 scripts/publish_static_scene.py --report`). If the
table is closer, MoveIt has to find another way up (sideways/outward first), or
the arm has to start above the table. Both are fine as long as the static table
is in the scene. Neither happens if it isn't.

### Dynamic table (added 2026-11-04, `--watch --dynamic`, off by default since 2026-12-29)

**Off in `openarm_pick.zsh`.** Every camera run moved the table in MoveIt a little, and preflight allows 0.1 mm, so the
second try of a session was refused. The table in MoveIt is now the configured one from start to end of a session. The
text below describes what `--dynamic` does when somebody starts it by hand.

The table stays permanent: it is never removed, and a missing or bad
perception frame keeps the last good table. What changes is *where* it is.

| property | source | why |
|---|---|---|
| top height | perception, every new run: median of the last 5 fits | the camera sees the top well. Recorded run `20261101_075536` fits 0.2128 m vs taped 0.2123 m |
| which plane | only planes within +/-3 cm of the **configured** height; also min points, rms < 25 mm, tilt < 5 deg | the same run also contains the floor (0.010 m) and a box lid (0.267 m). Anchoring to the config, not the last fit, means it cannot creep onto a lid |
| far / side edges | config, **grow-only** from what is seen | a smaller view must never shrink the table |
| near edge | config only | invisible to the head camera (its view starts ~0.13 m out), and it is the edge the hands hit |

`publish_static_scene.py` updates MoveIt and writes `outputs/table_live.json`.
`run_instruction.py` reads that file (`LiveScene`) for its target and trajectory
guards, so MoveIt and the guards always use the same table. Editing the config
invalidates the live file (hash check). If the table is moved by more than 3 cm
in height, or the near edge moves, re-measure: that is deliberate.

    python3 scripts/publish_static_scene.py --fit-run outputs/grasp_runs/<ts>   # offline: what it would fit

**`run_instruction.py --execute` now refuses without `--run-table`,** the desk height measured for that run
(`scripts/auto_session.py` measures it and passes it on). Tools started by hand that do not measure the desk say before they
move that they take it at the configured height.

### What the table geometry still needs from you

`config/static_scene.yaml` ships with `measured: false` and a conservative
`x_near: 0.08`. Measure (tape, 5 minutes):

* `top_z = 0.697 - (vertical drop from the shoulder-joint axis to the table top)`.
  This should come out near 0.2123, which was perception's plane fit.
* `x_near`, `x_far`: horizontal distance from the shoulder plane (x = 0) to the
  near and far edges.
* `y_min`, `y_max`: the side edges, robot-right negative.

Then set `measured: true`. Preflight warns until you do.

---

## 2. Why RViz and the real arm disagree

RViz draws `FK_urdf(q_encoder)`. The two match only if, for every joint, three
things hold: the encoder reads 0 where the URDF says 0, the signs agree, and the
CAN id maps to the right joint. Current state:

* **J1** carries a hand-set URDF origin yaw of **+/-0.878 rad** (about 50 deg) on both
  arms, because the encoder read +0.858 / -0.898 rad with the arms hanging. Two
  consequences:
  * **Joint-space zero is no longer "hanging".** q = 0 is the arm pitched
    **~50 deg forward** (TCP at x = 0.48 m, z = 0.30 m). `scripts/goto_zero.py`
    commanded q = 0, which swings the arm towards the table. That separate motion tool now targets
    the computed rest pose. Keep it off during all calibration checks.
  * The URDF's own gravity equilibrium is **0.869 rad**, not 0.878: the centre of
    mass is not exactly under the axis. The previous snapshot
    (`tests/data/joints_20261104.json`) reads 0.847 (left) and -0.904 (right),
    i.e. **1.2 deg and 2.0 deg** from the model's hanging pose. That is within
    friction for one reading. The guide's four settling checks measure it
    properly.
* **J2-J7** were only "verified by observation", and that missed a reversed left J7
  (fixed 2026-12-25, DECISIONS D15). A 3 deg error in J3 or J5 moves
  the TCP 20-35 mm at the work pose, which looks exactly like "RViz is a bit off".

Why the vendor zero tool can produce this: it drives each joint into ONE stop and
assumes a nominal travel from there (J1: back-stop, then 80 deg). On this build
the J1 back-stop is ~31 deg behind vertical, not 80 deg, which is the ~49-50 deg
error later patched into the URDF. Single stop plus nominal travel is only as good
as the assumption that this robot's stops are where the CAD puts them.

### Current zero checks

Start with the [vision-free guide](ZERO_GUIDE.md). The old powered stop search in
`calibrate_zero_soft.py` has been replaced with offline practice, supervised
disabled-encoder readings and independent FK / IK checks. For the older
command-line audit, `joint_audit.py limp` now covers J1–J5 only. Its passive and
saved-session analysis modes remain available. The guide checks J2 inward by returning
from a supported outward swing. It keeps the hand clear of the stand, makes
space before the wrist checks and records J8 separately. Full J1, J2 and J4 stop
checks require a separate fixture.

### Stage 2: marker in the gripper

`scripts/fiducial_calib.py`, or **Measure the arm** in the Studio. This one moves the arm.

**Why.** On 2026-12-27 the gripper was 22 mm above the table while the joints said 54 mm. Shoulder height
minus table height, by tape, is 450 mm and agrees with the camera within 3 mm, so the arm is low, not the table.
The corrections from Stage 1 explain about 12 mm. Near hanging, gravity turns J1 and J2 with only about
0.4 Nm per degree, so a little friction lets a released arm rest 2 to 3 degrees off (about 20 mm at the gripper),
and releasing it again gives the same uncertainty. Stage 2 does not use the released arm at all.

**Block.** The hand has no flat face for a marker, so the gripper holds a printed block: a 76 x 76 x 4 mm
plate on top of the two fingers and a 40 x 24 mm peg between the fingertips. The marker (DICT_4X4_50 id 0,
56 mm) is glued to the plate. `python3 scripts/fiducial_calib.py block` writes the STL and the marker page to
`outputs/fiducial_calib/print`. Print the STL marker face down, no supports.

**Series.** 20 poses to fit, 4 the fit never sees, and the first 5 again to notice a slipping block. Each is planned by
MoveIt, checked by the trajectory guard and sent at speed 0.05. While the block is held the hand and the block also
keep 80 mm from the table. The arm comes up 12 cm over the usual home, which is too close to the table for an
arm that is 34 mm low. Four parts, each with its own GO: rise, close on the block, measure, open.

**Fit.** Marker corners in both pictures against the measured encoder angles: offsets of J1 to J6, bending of J1 to J3 per
Nm, and the place of the marker in the hand. J7 cannot be seen this way and stays from Stage 1. True angle =
reading - offset - bending. The camera pose is fitted too. Until 2026-12-28 it was held at the
stored one (`calib/hand_eye.yaml`, fitted on 2026-11-01), so any error in it was put on the arm joints. To the marker, a
camera that looks further down and a J1 offset look the same, so the taped table height (450 mm below the shoulder motor
centre) decides between them; without a table reading the result is rejected. 5 mm of tape error changes J1 by about 0.6
degrees. The result counts only if the test poses miss by 3 mm or less and the block did not slip.

**Checked in simulation:** with 0.3 px noise all offsets came back within 0.3 degrees, and the whole series ran
against a simulated robot with known errors. Applying a result is a separate step.

**On the real arm, 2026-12-28:** it rose to the loading pose, but the gripper missed the block four times. It closed to a
fixed 27 mm (three times in under 0.2 s, once slowly) without touching anything, and then the script opened it again.
The peg is 40 mm one way and 24 mm the other, so a peg turned a quarter turn is never touched at 27 mm. Open, the
jaws are 84 mm apart, so the 76 mm plate does not rest on them either: hold it by the edge past the fingertips.

**Grip now.** The jaws close in small steps at 4 mm/s per finger until something resists, then hold it with the force from the
**Grip strength** slider (10 to 35 N per finger, usual 20; in a terminal `GO 25`). They open by themselves only when they
closed completely and felt nothing. The force is the motor stiffness (`kp_hand` 30) times how far the goal lies behind the
fingers; the driver reports no torque, so it is calculated, not measured. At the first touch it can briefly be about 15 N even
on a lower setting. 35 N is about 3 Nm, what the motor can hold for long. The pickup does not use the slider.

**First full series, 2026-12-28 (`20261228_015350`):** the grip held at 20 N, 20 of 24 poses were measured, 2 of them test poses.

| | camera as stored | camera fitted |
|---|---|---|
| miss on the test poses | 12.3 mm | 1.4 mm |
| J1 / J2 / J4 offset | +3.2 / -4.9 / +6.0 deg | -4.5 / -2.1 / +0.5 deg |
| camera | 56.2 deg down | 58.5 deg down, 26 mm from the stored place |

Leaving out one pose at a time, the miss is 2.5 mm rms, 5.5 mm at worst. **The result is still rejected**: the slip check reads
3.03 mm and the limit is 3.0. That check compares two single pictures. With the corner noise of those two (0.6 to 0.8 px)
a block that did not move reads over 3 mm in about 6 of 10 simulated tries, so it shows neither a slip nor its absence. Nothing has been applied to the robot.

**Slip check since then:** the limit is still 3 mm, but the shift is now one fit over the first 5 poses, measured twice (at least 3).
More pictures of one pose would not help: each is already the median of 10, and the error is in the view. Simulated with 0.7 px
noise, a still block reads 0.5 mm and never failed in 150 tries, a 4 mm slip was always caught. This run repeated only one pose,
so it stays rejected.

**Second series, 2026-12-28 (`20261228_024412`): accepted.** New grip, 20 N, 18 poses to fit, 1 test pose (three of the four were not
seen by both cameras), block shift 0.4 mm from 4 poses measured twice.

| | first series | second series | both in one fit |
|---|---|---|---|
| J1 / J2 / J4 offset | -4.5 / -2.1 / +0.5 deg | -3.5 / -1.2 / +1.2 deg | -4.4 / -1.9 / +0.6 deg |
| bending J1 / J2 / J3, deg per Nm | 0.10 / 0.33 / 0.00 | 0.14 / 0.14 / 0.20 | 0.10 / 0.24 / 0.04 |
| gripper at the work pose, real minus joints | -20, -8, -37 mm | -17, -4, -37 mm | -20, -7, -37 mm |
| camera | 58.5 deg down, 26 mm off | 58.2 deg down, 21 mm off | 58.5 deg down, 24 mm off |

One test pose is thin proof, so the two series were tested on each other: joints and camera from one, only the grip of the block fitted
again. The miss is 3.1 and 3.0 mm rms (8 mm at worst), against 21 and 20 mm with nothing corrected. One fit over both series, tested on
poses left out of it, misses by 2.9 mm rms, median 1.9. Single joints trade off against each other and against the bending (J2 and J4
differ by 0.7 to 0.9 deg between the series), the gripper position does not: around the work pose the two corrections differ by 5 mm (median),
seen from the camera by 4 mm. **Use the fit over both series**, with camera, joints and table height together. Without the bending it
misses by 3.5 mm. Nothing has been applied to the robot.

**Lean check.** At 02:30 and 02:33 the block leaned about 31 degrees, far edge low. The left camera then found the marker in only
22 of 40 pictures and the run ended with "the cameras do not see the marker". Now the run says after gripping how far the block leans and which edge is too low.
Over 25 degrees (unchanged), or when not both cameras see it, the block has to be held again; from 12 degrees
that is advised. A good grip can be taken again too: **Hold the block again** in the Studio, `AGAIN` in a terminal. The gripper opens only after its own GO.
If one camera sees the marker, the lean comes from that picture: on the saved poses it is within 3 degrees of
both cameras together (median), 12 at worst. Tested with drawn pictures and a stand-in arm, not yet on the arm.

If a run is stopped with the block in the gripper, MoveIt keeps the block in its model until the robot software restarts.

| candidate | verdict |
|---|---|
| Former powered single-stop search | Retired from the guide. Assuming nominal travel caused the prior J1 discrepancy. |
| Eyeballing RViz | What "verified by observation" was. It cannot see 2-3 deg on J3/J5, which is 20-35 mm at the TCP. |
| Printed alignment jigs per joint | Accurate and fixture-based, but a fabrication job per joint. Stage 1 gets ~0.5-1 deg with no fixtures. |
| Touch-probing the table plane with the fingertip | Droop (65+ mm) and the soft wrist gains corrupt it. It needs force sensing. |
| Laser tracker / CMM | Not available. |
| **Limp gravity + stops (Stage 1)** | **Chosen first**: no motion, no torque, catches gross errors, mapping and sign errors. |
| **Marker in the gripper, measured joints (Stage 2)** | Runs on the arm; second series accepted, both agree. Not applied yet. Separates fixed offsets from bending. |

### Applying a correction

An offset `delta` (the encoder reads `delta` at the true zero) goes into the URDF
joint origin as `R_origin' = R_origin @ Rot(axis, -delta)`. This is how J1 is
already done. The zero guide saves only a JSON session and previews any eligible
offsets in the lab. Review repeatability against independent physical references
before changing a model. Keep the raw encoder and planning limits consistent with
any approved change. Rebuild the model and regenerate both downstream caches as
described in the guide.

Joint limits stay in encoder space. The vendor calibration makes them
stop-referenced; the audit's `LIMIT` flags tell you if that is not true.

### Other things that make RViz lie (already guarded)

* Two `robot_state_publisher` processes fight over `/tf` (`teardown.sh`;
  `hw_check.sh` now counts instances).
* CAN down shows as all-zero joint states (`preflight.py`).
* The hardware interface could add an offset or a sign flip of its own:
  `joint_audit.py passive --ros` listens to the raw Damiao frames on the bus
  (zero writes) and compares them with `/joint_states` joint by joint.
