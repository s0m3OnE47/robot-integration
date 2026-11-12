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

### Dynamic table (added 2026-11-04, `--watch --dynamic`, on by default in `openarm_pick.zsh`)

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
    commanded q = 0, which swings the arm towards the table. It now targets
    the computed rest pose by default and guard-checks the path.
  * The URDF's own gravity equilibrium is **0.869 rad**, not 0.878: the centre of
    mass is not exactly under the axis. Today's snapshot
    (`tests/data/joints_20261104.json`) reads 0.847 (left) and -0.904 (right),
    i.e. **1.2 deg and 2.0 deg** from the model's hanging pose. That is within
    friction for one reading. The limp audit's four-direction settle measures it
    properly.
* **J2-J7** were only "verified by observation". A 3 deg error in J3 or J5 moves
  the TCP 20-35 mm at the work pose, which looks exactly like "RViz is a bit off".

Why the vendor zero tool can produce this: it drives each joint into ONE stop and
assumes a nominal travel from there (J1: back-stop, then 80 deg). On this build
the J1 back-stop is ~31 deg behind vertical, not 80 deg, which is the ~49-50 deg
error later patched into the URDF. Single stop plus nominal travel is only as good
as the assumption that this robot's stops are where the CAD puts them.

### Method: two stages, chosen over the alternatives

**Stage 1: limp audit** (`scripts/joint_audit.py limp`). No motor torque, no fixtures, ~10 min per arm.

* J1, J2: **gravity**. A limp arm settles with its CoM under the shoulder axes.
  The URDF inertials predict that equilibrium (`joint_calib.gravity_equilibrium`).
  The DM8009s (9:1) back-drive easily. Friction is cancelled by settling from the
  front, back, outside and inside, then averaging. Offset = mean reading - predicted.
* J3, J5, J6, J7: **two-stop midpoint**. Turn each by hand to both stops. The
  midpoint is the URDF zero for these symmetric joints. It does not depend on
  gravity or on how hard you push.
* J4: the **straight-elbow stop** is q = 0 by definition.
* J1 back-stop, J2 inward stop: checked against the URDF limit. If the URDF
  limit is beyond the measured stop, MoveIt can drive into the hard stop. This is
  flagged as `LIMIT`.
* **Mapping**: during a sweep, only the swept channel may move.
  **Sign**: "swing forward / outward / bend elbow" must change q in the direction
  the URDF predicts.
* Live check: `--publish` mirrors the limp arm into RViz. Move a joint by hand:
  RViz must follow in the same direction by the same amount.

Synthetic verification (`tests/test_joint_calib.py`): offsets recovered to 0.05 deg
from the stop midpoints and to 0.1 deg from the gravity settles. Sign errors,
mapping errors and limits beyond the stops are all detected.

**Stage 2: fiducial** (`scripts/fiducial_calib.py`). This one moves the arm. Use it
after Stage 1 if sub-degree accuracy is needed. Tape an ArUco tag to the back of the
hand. Plan 30 table-safe poses that vary every joint by about 50-70 deg. At each
pose, read the **measured** encoders and the tag pose from the head camera. Then
least squares for the J1-J5 offsets and the tag mount. Using measured angles
takes droop out of the residual entirely. In synthetic trials with 3 mm / 1 deg
tag noise: J1-J4 within 0.55 deg, J5 within 0.8 deg. J6 is only weakly
observable (the tag is 0.1 m from its axis; 2-5 deg errors), so J6 and J7 come
from Stage 1. The camera extrinsic is held fixed: refining it would make J1
unobservable.

| candidate | verdict |
|---|---|
| Vendor single-stop zero (`openarm-can-zero-position-calibration`, `calibrate_zero_soft.py`) | Kept for writing motor zeros. As a *measurement* it is what produced the 50 deg J1 error: it assumes nominal travel. |
| Eyeballing RViz | What "verified by observation" was. It cannot see 2-3 deg on J3/J5, which is 20-35 mm at the TCP. |
| Printed alignment jigs per joint | Accurate and fixture-based, but a fabrication job per joint. Stage 1 gets ~0.5-1 deg with no fixtures. |
| Touch-probing the table plane with the fingertip | Droop (65+ mm) and the soft wrist gains corrupt it. It needs force sensing. |
| Laser tracker / CMM | Not available. |
| **Limp gravity + stops (Stage 1)** | **Chosen first**: no motion, no torque, catches gross errors, mapping and sign errors. |
| **Camera fiducial, measured joints (Stage 2)** | **Chosen second**: uses the already-validated camera (7.7 mm), immune to droop, sub-degree on J1-J5. |

### Applying a correction

An offset `delta` (the encoder reads `delta` at the true zero) goes into the URDF
joint origin as `R_origin' = R_origin @ Rot(axis, -delta)`. This is how J1 is
already done. Both tools write `openarm_v10_bimanual.corrected.urdf` next to their
report. Preview it in RViz with `robot_state_publisher` plus the limp mirror *before*
editing `openarm_description`. Then copy the listed `origin rpy` values into the
xacro, rebuild, and run `scripts/gen_kinematics_chain.py` so the pipeline's copy
(`pipeline/model/`, `pipeline/calib/openarm_v10_chain.json`) matches.

Joint limits stay in encoder space. The vendor calibration makes them
stop-referenced; the audit's `LIMIT` flags tell you if that is not true.

### Other things that make RViz lie (already guarded)

* Two `robot_state_publisher` processes fight over `/tf` (`teardown.sh`;
  `hw_check.sh` now counts instances).
* CAN down shows as all-zero joint states (`preflight.py`).
* The hardware interface could add an offset or a sign flip of its own:
  `joint_audit.py passive --ros` listens to the raw Damiao frames on the bus
  (zero writes) and compares them with `/joint_states` joint by joint.
