# Hardware test protocol (operator: Aniket)

Run the steps in order. Every step lists what to run, what you should see, and
what stops the session. Steps T0-T4 never enable a motor. All results land in
`outputs/`, and the next Claude session reads them from there: just say which
step you finished.

Before anything moves: E-stop within reach, table clear of the swing area,
`scripts/stop.sh` (cancel goals) and `scripts/estop.py` known. One person at the
robot, watching the arm, not the screen.

---

## Autonomous left-arm session (after T0-T3 have passed)

T4-T8 for the left arm are automated in one command (bring-up running in terminal 1):

```bash
python3 scripts/auto_session.py --dry-run             # everything except motion
python3 scripts/auto_session.py --stop-at pregrasp    # FIRST RUN: unfold, home, pregrasp, then holds
python3 scripts/auto_session.py                       # same, then type GO once: home, then pick -> reject bin
```

**The first run on a table is `--stop-at pregrasp`.** After GO it unfolds, goes home,
then to the pregrasp about 6 cm above the object, and sends nothing further: no
descent, no gripper command, no retreat. The arm holds there until you bring it down
with `python3 scripts/fold_arm.py`. **Do not stop bring-up while the arm is raised: the
motors go limp and it falls.** The first run uses the back route only; if it fails the
run stops. On a default run the side-swing still needs `--allow-side-swing`.
`summary.md` then has the target, commanded and predicted settled TCP, FK from measured
`/joint_states`, predicted against measured sag per axis, and the pad height the grasp
would get with that sag. Without the flag the run is as below, and it refuses to
descend when that pad height is under `fingertip_m` (4 mm).

What it does on its own:
* table top and near edge from the camera. The edge is used only when the floor
  is visible in front of it.
* MoveIt scene update
* object and grasp check
* LLM plan, with a built-in plan if the LLM fails
* the two instructions, run through every guard

Log: `outputs/auto_session/<ts>/summary.md`. Use a package at least ~3 cm tall:
thinner objects are refused for a straight-down grasp, so the fingertips don't
hit the table.

## T0. Inventory (read-only, ~1 min)

```bash
cd ~/Projects/Work/robot-integration
bash scripts/hw_check.sh            # writes outputs/hw_check/latest.txt
```

Expect:
* the USB2CAN-X2 on USB (`1d50:606f`)
* `gs_usb` loaded, can0 + can1 present
* the Jetson pingable and its `/dev/video*` listed
* the RTX 3080 visible, torch CUDA True in the Grounded-SAM-2 venv
* an LLM endpoint listing a model (LM Studio :1234 or Ollama :11434)

Stop if no USB-CAN adapter or no can0/can1 shows. That is cabling or driver, and nothing else matters until it's fixed.

Planner LLM: LM Studio is not running, but Ollama is. Point the planner at it:
`export OPENARM_LLM_BASE_URL=http://127.0.0.1:11434/v1 OPENARM_LLM_MODEL=<model>`.
The 27B Q4 model (17.7 GB) does not fit next to GDINO + SAM2 + CREStereo in 10 GB
of VRAM; use the smaller one.

## T1. CAN up (no motion)

```bash
openarm-can-configure-socketcan can0
openarm-can-configure-socketcan can1
ip -details link show can0 | grep -E "state|bitrate"     # UP, 1000000, ERROR-ACTIVE
bash scripts/hw_check.sh --no-jetson
```

## T2. Motors alive + hardware interface passes positions straight through

The bring-up **enables the motors and holds the current pose**. Start with the arms hanging.

```bash
zsh scripts/openarm_pick.zsh          # terminal 1 (also publishes the static table)
python3 scripts/joint_audit.py passive --iface can0 --arm left  --ros   # terminal 2
python3 scripts/joint_audit.py passive --iface can1 --arm right --ros
```

Expect:
* all 8 motors per bus "enabled", no fault (over-temperature / under-voltage / comm lost)
* every joint `ok` (raw motor == /joint_states)

If one says `OFFSET` or `SIGN FLIP?`, the hardware interface is changing positions. Note it and continue to T3: the audit then measures in raw motor space. If **left/right look swapped**, can0/can1 are inverted on this boot. Stop and swap `left_can_interface`/`right_can_interface` in `openarm_pick.zsh`.

```bash
zsh scripts/teardown.sh && zsh scripts/teardown.sh --check   # nothing left running
```

## T3. Limp joint audit, one arm at a time (~10 min per arm, motors stay disabled)

The arm is **limp**: it drops if you let go while it is raised. Start hanging.

Optional live RViz mirror (recommended, it shows sign errors instantly):

```bash
# terminal A
xacro ~/Projects/Work/openarm_ros2/openarm_description/assets/robot/openarm_v1.0/urdf/openarm_v10.urdf.xacro \
    bimanual:=true ros2_control:=false > /tmp/openarm.urdf
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$(cat /tmp/openarm.urdf)"
# terminal B
rviz2        # Fixed Frame: openarm_body_link0; add RobotModel
```

Then:

```bash
python3 scripts/joint_audit.py limp --arm left --publish      # follow the prompts
python3 scripts/joint_audit.py limp --arm right --publish
```

What happens (the script prints the same instructions):

1. **Gravity, ~1 min.** Let the arm hang and push the elbow straight, then press Enter once. Four times: push the arm ~10 cm in the direction shown (front / behind / outside / inside) and **let go completely**. The script detects the push, waits until the arm has stopped swinging *by itself*, records, and moves on. You never press Enter in this part. If it keeps saying "let go of the arm", you are still touching it.
2. **End-stops, ~5 min.** For each joint: press Enter, then move only that joint by hand, slowly, until it stops against its hard stop. For the twist joints (J3, J5, J6, J7) go to both stops. Come back to the start and hold still. The live line shows the angle and range, and the step finishes by itself.
3. **Direction, ~1 min.** Three moves from hanging (forward, outward, bend elbow), each held still for a second.

Ctrl-C at any point stops the audit, saves what was recorded and analyses it.

Output: `outputs/joint_audit/<ts>/report_<arm>.md` (+ `.json`, raw `session_<arm>.json`, and `openarm_v10_bimanual.corrected.urdf` if anything needs correcting).

Pass:
* overall `OK`, or `CORRECT` (1-3 deg; apply the corrected URDF)
* no `MAPPING` / `SIGN` flags
* no `LIMIT` flags

`INVALID` means the recording was not usable (for example, the arm never swung): just run it again. `WRONG` (> 3 deg) or `WIRING` means: **no motion until fixed**. Preview the corrected URDF in RViz with the mirror (point robot_state_publisher at it) before editing `openarm_description`.

## T4. Measure the table (tape, 5 min)

Edit `config/static_scene.yaml` (instructions inside): `top_z`, `x_near`, `x_far`, `y_min`, `y_max`, then `measured: true`.

```bash
python3 scripts/publish_static_scene.py --report
```

The bring-up publishes exactly this table and does not move it afterwards
(`publish_static_scene.py --watch`; see docs/TABLE_AND_CALIBRATION.md).
The near edge and side extents still come from your measurement.

This prints whether an elbow-first unfold clears the near edge, and the minimum near-edge distance (0.36 m with the default clearances). If the table is closer than that, either move the robot back or accept that MoveIt will route the hand sideways first.

## T5. Bring-up with the guarded world (motors hold, nothing commanded)

```bash
zsh scripts/openarm_pick.zsh                      # terminal 1
python3 scripts/preflight.py --for-plan           # terminal 2
python3 scripts/publish_static_scene.py --check
python3 scripts/goto_zero.py --dry-run            # target: REST (hanging), with table-guard verdict
```

Expect preflight to show `static_table present`. In RViz (MotionPlanning display, Scene Geometry), the table box should sit exactly where the real table is: same top height, near edge in the same place. **If the box and the real table disagree, re-measure. Do not continue.**

## T6. Perception (no motion)

```bash
ssh jetson 'cd ~/robot-integration && python3 scripts/stream_to_pc.py --host 192.168.50.188' &
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "package. shipping label." --jetson 192.168.50.168 --no-cgn
python3 -m pipeline.grasp_sampler --run-dir outputs/grasp_runs/<ts>
```

Pass: the package is detected, its body-frame xyz matches a tape measurement within ~1 cm, and the sampler reports candidates with a width close to the real package.

## T7. First guarded motion: one skill, slow, confirmed

```bash
python3 scripts/run_instruction.py "go to the home position"                 # plan only
python3 scripts/run_instruction.py "go to the home position" --simulate      # fake backend
python3 scripts/run_instruction.py "go to the home position" --execute --arm left --run-table <file> --speed 0.05
```

`--execute` needs the desk height measured for this run. `scripts/auto_session.py` measures it and passes `--run-table <file>`;
without that the command refuses.

`--execute` runs preflight, then asks `execute? [y/N]` before every skill. Each move prints the droop-compensated command and the table-guard clearance. Watch:
* the hand never approaches the table during transit
* RViz and the arm agree throughout

Any surprise: answer `n` (stops the run), or `scripts/stop.sh`.

## T8. Pick and place

Package on the table, in front of the left arm, ~0.30 m forward, ~0.12 m left.

```bash
python3 scripts/run_instruction.py "pick up the package and put it in the reject bin" --execute --arm left --run-table <file>
```

Record:
* did it grasp first time?
* lift verified?
* placed where intended?
* the miss in mm, if any

Everything is saved in `outputs/instruction_runs/<ts>/` (log, guard reports, droop commands, plan).

## T9. Conveyor MVP: orientation

Package with a visible shipping label on the top face, on the belt region (`config/world_conveyor.json`, `belt`; edit to where the belt really is).

```bash
python3 scripts/run_instruction.py "orient the package on the belt so the label faces away from the robot, then put it back on the belt" --execute --arm left --run-table <file>
```

Expected plan: `scan, grasp, lift, orient(label_up), place(belt_out), home`.

## T10. Stage-2 calibration (moves the arm, ~10 min)

Needs the printed marker block. Black square 56 mm wide by ruler. E-stop in hand. In the Studio: **Measure the arm**. Or:

```bash
python3 scripts/fiducial_calib.py plan        # the poses, no robot
python3 scripts/fiducial_calib.py collect     # asks for GO before each of its four parts, then calculates
python3 scripts/fiducial_calib.py solve outputs/fiducial_calib/<ts>/series.json
```

Pass: `RESULT: good`. Then lower the arm. Nothing is applied by this.

## Stop the session immediately if

* RViz and the arm visibly disagree at any point after T3
* the hand passes within ~3 cm of the table while *moving between* poses
* any motor reports a fault, gets hot to the touch, or buzzes
* preflight fails and you are tempted to skip it
