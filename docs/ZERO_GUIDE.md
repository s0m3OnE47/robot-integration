# OpenArm V1 zero guide and vision-free kinematics

A guided way to check both arms' zero references, then explore forward and inverse kinematics, without a camera. All examples are offline. Measurement mode reads disabled motors' status packets only. It does not enable motors, move the arm, write encoder zeros or send controller commands.

## Before you start

You need a supported, hanging arm, a helper, an empty gripper, a clear desk and the emergency stop within reach. Stop the ROS bring-up and any other CAN tool first. The guide refuses to open a bus while `ros2_control_node` is running, and it rejects missing, stale or inconsistent motor replies.

Keep the hanging display pose separate from the encoder zero. "Arms down" in RViz and simulation is shoulder J1 = ±0.878 rad and elbow J4 = 0.050 rad. It is the calibrated display seed, not the all-zero encoder vector, and it must never be used to reset a motor. On real hardware, activation holds the measured encoder feedback.

## Open the guide

From `robot-integration`:

```bash
python3 scripts/calibrate_zero_soft.py                 # offline practice, all 27 steps
python3 scripts/calibrate_zero_soft.py --arm right     # choose the starting side
```

If Python reports that `PySide6` is missing, install the window toolkit with `python3 -m pip install PySide6` or use your project virtual environment.

The window opens in **offline practice**. The 3D view uses decimated meshes rebuilt from the current V1 model. Choose the 3D, Front, Side or From above view, press **Show movement** to preview the expected joint motion, and tick **Close-up** when the wrist is near the stand. Every example is a target illustration, not a command to reach by force.

### Zero guide tab

1. Work through the 27 steps at your own pace. **Skip** is available whenever a check is obstructed or uncertain.
2. The first checks find the relaxed hanging pose. Matching the example angle is not required.
3. Supported shoulder moves and gravity settles measure J1 and J2. Keep the elbow nearly straight.
4. Bend and straighten the elbow at first resistance to check J4. Three elbow numbers are different things: the measured physical straight stop is near **+0.0097 rad**, the motion guard and IK command floor is **+0.040 rad**, and the hanging preview displays **+0.050 rad**. Do not ask the arm to reach the command or preview number by force.
5. J3, J5, J6 and J7 each check both natural limits and a centre reference. Put a temporary witness mark across each joint on both adjacent parts and watch the marks separate as you move, then line them up for centre. Use the Body side and Front views to judge the movement. The guide first moves the arm out and back to clear the stand and desk; do not attempt the wrist checks if clearance is uncertain.
6. Practice results are synthetic and never qualify as motor offsets. Use **Save report** to keep a practice JSON under `outputs/zero_guide/`.

### Reading real encoders

Tick all four preparation boxes on the setup page, then choose **Connect to disabled encoders** in measurement mode:

```bash
python3 scripts/calibrate_zero_soft.py --arm left --measure --canport can0
python3 scripts/calibrate_zero_soft.py --arm right --measure --canport can1
```

A reading is accepted only when the arm is still, less than one joint moved beyond tolerance, and the observed motion matches the expected direction and limit. **Pause** closes the guide's socket; it never changes motor state. A saved measurement contains the URDF fingerprint and raw samples. It does not modify the URDF, planning limits or motor flash. Review repeatability and an independent physical reference before any model correction is proposed.

### Replay and command-line checks

```bash
python3 scripts/calibrate_zero_soft.py --dry-run
python3 scripts/calibrate_zero_soft.py --replay outputs/zero_guide/<saved-file>.json
```

Replay recomputes every sample from its saved angles and rejects a file made for a different URDF or arm. The old powered stop-search and flash-write sequence was removed from this entry point.

## Forward and inverse kinematics without vision

Open the **FK / IK lab** tab. The sliders show the seven arm angles; the read-out and 3D view update from the current V1 model. Use this workflow:

1. Pick a seed pose, either from the sliders after a saved guide session or from the hanging start.
2. Copy the gripper centre (TCP) coordinates, then change them by a few millimetres for a small target, or enter a measured coordinate.
3. Solve IK with orientation free or locked to the current gripper orientation. Solutions outside the joint limits are rejected and a failed iterate is never shown.
4. Compare a measured TCP coordinate with the model to see the three-axis error in millimetres.

The arm limits come from the active V1 URDF combined with the measured operating limits in the planning scene. The left shoulder stop is +1.2274 rad and its operating cap is +1.200 rad. The left elbow's physical straight stop is near +0.0097 rad, while the IK and motion command floor is +0.040 rad; the darker hanging display uses +0.050 rad. The right arm remains on nominal limits because its stops have not been measured. Forward and inverse kinematics here are position and orientation checks; they do not include droop, payload, camera calibration or dynamic effects.

## Progression to a real arm without vision

Keep the guide inspection-only until all of these pass on both arms:

1. With ROS control stopped, compare fresh status feedback with stationary `/joint_states` readings after starting the normal bring-up. Every joint must match in sign and magnitude, and the bus mapping is fixed: `can0` is left, `can1` is right, both on classical CAN.
2. Check one joint at a time and one side at a time: forward shoulder swing, outward shoulder lift and elbow bend must move the reading in the direction shown in the guide. At hanging, the expected encoder signs are minus/minus/plus for J1/J2/J4 on the left and plus/plus/plus on the right.
3. Measure the open and closed gripper endpoints separately. They are not part of the seven arm angles.
4. Put a tape mark or simple fixture at a few known points and measure the gripper centre position and tool orientation independently. Compare them with the FK / IK lab for both arms. Check position residual, orientation residual, joint limits and full two-arm collision validity in mock hardware.
5. Use plan-only mode first. Execute on hardware only after the model, zero references, limits and paths have been reviewed together. If a motor zero reset changes the readings, update joint origins, limits and named states together rather than only one.

## Verify the guide offline

From `robot-integration`:

```bash
python3 -m pytest -q tests/test_zero_guide.py tests/test_v1_model.py
python3 scripts/calibrate_zero_soft.py --dry-run
```

The tests cover both arms, URDF and mesh fingerprints, bad direction, coupled motion, skipped references, replay tampering, status-only CAN framing, stale or missing replies, limits and FK/IK round trips. The Qt test skips if PySide6 is absent. To check every example path, intermediate pose and gripper opening against the installed MoveIt model and static scene, source the matching ROS 2 workspace and run:

```bash
python3 scripts/check_zero_clearance.py
```

That check builds a temporary checker under `scripts/zero_clearance/` using MoveIt's collision library and leaves the project tree unchanged. It checks model clearance only, not the real arm.

If the description or joint limits change, regenerate the planning chain and the display mesh:

```bash
python3 scripts/gen_kinematics_chain.py
python3 scripts/build_guide_mesh.py
```

Both the kinematics manifest and the small display mesh store the expanded URDF fingerprint. The guide refuses to open if they disagree, so an old example cannot silently follow a changed model. Rebuilding the display mesh needs VTK (`python3-vtk9` on Ubuntu).

## What changed with the new V1 model

- The neck and head are now fixed mechanical parts with their own frames. The historical fitted `camera_mount`, `left_camera` and `right_camera` frames are preserved separately and were not changed by the zero guide. Recheck the physical camera fit before using vision for motion.
- The hanging display pose keeps the arms close to vertical, away from the previous stretched-forward zero pose. The guide starts from that relaxed pose and never asks for an unsupported straight-joint return.
- Active arm limits match the current URDF and guard, including the left shoulder cap. The wrist checks include explicit clearance steps before either wrist is turned.
- Examples are checked in the full bimanual model with the other arm present and the camera head, stand, Jetson and faceplate included as collision geometry.
