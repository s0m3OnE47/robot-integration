# Recreating the OpenArm autonomy stack

Everything below was run on this machine. Paths are absolute so a fresh session can
follow it without guessing.

## 0. Hardware

- Bimanual OpenArm v1 (v10 in ROS naming). innomaker USB2CAN-X2 (one USB device, two CAN channels, gs_usb `1d50:606f`) on the PC.
  **can0 = robot LEFT arm, can1 = robot RIGHT arm** (verified by nudging one arm).
- Arducam AR0234 stereo head between the shoulders, 56.17 deg below horizontal.
- Jetson Orin Nano Super (`aniket@192.168.50.168`, ssh alias `jetson`): camera server only.
- PC: `192.168.50.188`, RTX 3080.

## 1. Repositories

```
~/Projects/Work/robot-integration          # pipeline, scripts, docs  (branch: test)
~/Projects/Work/openarm_ros2               # ROS 2 workspace
~/Projects/Work/openarm_ros2/openarm_description   # NESTED git repo
```

`openarm_description` is its own repository and it matters: the camera mount, the joint
limits and the joint-1 zero live there, not in `openarm_ros2`.

Build after any description change (install space is symlinked, but new files need a
relink):

```bash
cd ~/Projects/Work/openarm_ros2
source /opt/ros/lyrical/setup.zsh
colcon build --symlink-install --packages-select openarm_description openarm_bringup
```

## 2. CAN bring-up

```bash
openarm-can-configure-socketcan can0
openarm-can-configure-socketcan can1
ip -br link | grep can          # both must read UP
```

If they are DOWN, the hardware interface will happily report **all-zero joint states**
and MoveIt will plan from a pose the robot is not in. This happened; it is now caught by
`scripts/preflight.py`.

## 3. Bring up motion

```bash
cd ~/Projects/Work/robot-integration
zsh scripts/openarm_pick.zsh          # bringup + move_group, correct CAN sides
```

The stock launch defaults are inverted for this robot; `openarm_pick.zsh` passes
`left_can_interface:=can0 right_can_interface:=can1`. Keep that.

Tear down cleanly (killing only `ros2_control_node` orphans `robot_state_publisher`, and
two of those fight over `/tf`, so RViz shows a pose the robot is not in):

```bash
zsh scripts/teardown.sh
zsh scripts/teardown.sh --check
```

## 4. Camera stream

On the Jetson:

```bash
ssh jetson
cd ~/robot-integration
python3 scripts/stream_to_pc.py --host 192.168.50.188
```

Rectified SBS H.264 to UDP 5000, scaled camera matrices over TCP 5001. The PC never
starts the stream; it only receives. **Frames arrive already rectified**, which is why
the pipeline must use `P1`, not `K1`.

## 5. Perception check

```bash
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp \
  --prompt "remote control." --jetson 192.168.50.168 --no-cgn
```

Writes `outputs/grasp_runs/<ts>/` with `left.png`, `depth.npy`, `sam2/segmap.npy`,
`params.json`.

## 6. Collision world

```bash
python3 -m pipeline.obstacles --run-dir outputs/grasp_runs/<ts> \
  --exclude-segment 1 --write-json --viz --out-dir /tmp/obst
```

`--exclude-segment N` drops the object being grasped from the obstacle set (sam2 segment
id). Without it the planner refuses to reach the target — verified: 29 objects -> 28 and
the obstacle at the remote's centroid disappears.

## 7. Safety gate

```bash
python3 scripts/preflight.py --for-plan
```

Refuses on: CAN down, silent or all-zero `/joint_states`, missing or duplicated
`move_group`, `placeholder: true` hand-eye, or an **empty planning scene**. The last one
is the check that would have prevented the box collision.

## 8. Plan, inspect, then move

```bash
# plan only
python3 -m pipeline.execute_pick --run-dir outputs/grasp_runs/<ts> --arm left --speed 0.05

# draw the path + obstacle into RViz before trusting it
python3 scripts/show_plan.py --run-dir <ts> --box XMIN XMAX YMIN YMAX ZMIN ZMAX

# approach only: pregrasp, then stop
python3 scripts/approach_only.py --run-dir <ts> --execute   # asks for GO, refuses while OPENARM_NO_MOTION is set

# full pick (only after the above are verified)
python3 -m pipeline.execute_pick --run-dir <ts> --arm left --speed 0.05 --execute
```

`speed 0.05` scales both velocity and acceleration. Anything above 0.25 is refused by
the autonomy loop.

## 9. Calibration, if the camera head is ever removed

1. Both arms hanging vertically at the sides. Read `openarm_*_joint1`; the encoder value
   at vertical is the joint-1 offset (measured: left +0.858, right -0.898 rad).
2. Set `assembly_rpy` pitch in
   `openarm_description/assets/robot/openarm_v1.0/config/camera/camera_mount.yaml`
   so the model's depression matches reality. Current: pitch 0.590445 rad
   (**56.17 deg below horizontal**). The CAD/STL figure of 45.92 deg is wrong for the
   fitted head.
3. `python3 -m pipeline.sync_camera_mount` regenerates `pipeline/calib/hand_eye.yaml`.
4. Validate with a known object: place something at a tape-measured point, run
   perception, compare body-frame XYZ. Pass = within the 12 mm jaw margin.
   Achieved: 2.5 / -2.2 / 3.5 mm in x and 7.7 mm radial.
5. Only then set `placeholder: false`.

**Method note:** one point cannot separate camera pitch from camera position offset —
they are degenerate to within 5 mm even at 0.8 m. A table-plane normal fit separates
them, because a translation cannot rotate a normal. Use a symmetric object for lateral
checks; an elongated one biased y by 15-20 mm.

## 10. Known failures and their signatures

| symptom | cause |
|---|---|
| `MoveIt error_code=99999` on every plan | missing acceleration limits, or no robot model because the URDF include points at a deleted path |
| all joints read 0.000 | CAN down; not a pose |
| `Ignoring unexpected goal response ... more than one action server` | two `move_group` instances; run `teardown.sh` |
| RViz pose does not match the arm | orphaned `robot_state_publisher` publishing stale `/tf` |
| plan succeeds, arm punches an object | planning scene has no obstacles (`collision_objects=[]`) |
| grasp misses low | gravity droop, ~65 mm |
| gripper closes on nothing | wrong action type (`GripperCommand` vs `ParallelGripperCommand`), or goal tolerance too loose |

## 11. Additions 2026-11-04 (calibration, table, guarded execution, NL runner)

Full procedure with expected results: `docs/TEST_PROTOCOL.md`. Why: `docs/TABLE_AND_CALIBRATION.md`.

```bash
bash scripts/hw_check.sh                                   # read-only inventory -> outputs/hw_check/latest.txt
python3 scripts/joint_audit.py passive --iface can0 --arm left --ros   # bring-up running; listen-only
zsh scripts/teardown.sh
python3 scripts/joint_audit.py limp --arm left --publish   # bring-up STOPPED; motors never enabled
# edit config/static_scene.yaml (tape-measure the table), then
python3 scripts/publish_static_scene.py --report           # offline geometry + unfold check
zsh scripts/openarm_pick.zsh                               # now also keeps static_table in the scene
python3 scripts/preflight.py --for-plan                    # requires static_table
python3 scripts/run_instruction.py "pick up the package and put it in the reject bin" --simulate
python3 scripts/run_instruction.py "pick up the package and put it in the reject bin" --execute --arm left --run-table <file>   # desk height measured for this run, see scripts/auto_session.py
```

New modules: `pipeline/dm_can.py` (passive Damiao decoding), `pipeline/joint_calib.py`
(limp audit analysis), `pipeline/marker_calib.py` (marker LS: offsets and bending), `pipeline/table_guard.py`
(static scene, target + droop-aware trajectory checks), `pipeline/safe_executor.py`,
`pipeline/perceive.py` (real Perceiver). `pipeline/model/openarm_v10_bimanual.urdf` is the rendered bimanual model (the right arm
needs it); `scripts/gen_kinematics_chain.py` now rewrites it together with the test fixture
and the chain JSON -- run it after any openarm_description change, including joint-zero
corrections.

Tests: `python3 -m pytest tests -q` (229 at the time of writing; no ROS, no hardware).
