# Visual zero checks and kinematics for OpenArm V1

Practice first. The guide shows where to look, what should move and how to compare a recorded position with the V1 model. It never enables motors, sends a motion command or writes an encoder zero. In measurement mode it can stop leftover robot software first, which makes the motors go limp.

## Open the guide

Run from the root of `robot-integration` in the Python environment with NumPy, PyYAML, PySide6 and VTK installed. VTK draws the detailed visual model; if the window toolkit is missing, install it in your project environment with `python3 -m pip install PySide6` (and `vtk` for the 3D view).

```bash
python3 scripts/calibrate_zero_soft.py
```

Press **Ctrl +** or **Ctrl -** to change the text size.

The window starts in **Offline practice**. Select the robot's left or right arm at the top. Facing the robot, its left is on your right. The **FK / IK lab** works without completing a calibration and without a camera.

## Find a motor and follow the movement

For a quick visual check, open the [left arm motor map](images/zero-guide/motors-left.png) or the [right arm motor map](images/zero-guide/motors-right.png). Each map shows J1 to J4 across the top and J5 to J8 below.

1. Choose **J1** through **J8** in **Practice by motor**, or choose a specific example from the step menu. Skipped examples stay unrecorded. Use **Next example** to walk through the complete sequence.
2. Find the **orange housing** with the joint number. The **teal parts and arrow** show the movement. A dashed outline marks the starting pose. During measurement it represents encoder feedback.
3. Select **Show movement** to play the example. Use **Front** to see a sideways swing, **Body side** for elbow bends or **From above** for twists. Turn on **Close-up** for the local mechanism. The display uses the detailed visual CAD surfaces, including the head shell, Jetson, lenses and neck; orange and teal still override the natural colours for the motor and movement highlights.
4. Review the stop prompts. The guide distinguishes a previously measured left stop, a nominal design reference and an operating limit. An example angle alone cannot establish a physical stop.

![J6 drive above the wrist pivot, with its movement shown in teal](images/zero-guide/wrist.png)

## What each step checks

Both sides have 27 in-place examples followed by 12 separate fixture checks. In practice, keep the real robot still.

| Steps | Joint | What to look for |
| --- | --- | --- |
| 1–5 | J1 | Find the inner shoulder motor beside the stand. Check the relaxed arm, a 10° forward swing, a 10° backward swing and how it settles after each. |
| 6–8 | J2 | Check the outer shoulder motor. Swing outward once, move inward halfway, then settle. Keep the hand on the clear side of vertical. |
| 9–10 | J4 | Compare a small elbow bend with the straight forearm reference. |
| 11–14 | J8 | Empty jaws closed, open, closed again, open again. Both fingers move. Check travel, direction and repeatability. Only J8 counts, so the arm may drift. |
| 15–20 | J3, J5 | For each twist, use a tape mark across adjacent parts. Observe both stops and recheck the centre. |
| 21–26 | J6, J7 | Check both stops and the centre for each wrist axis. Hold the arm anywhere the hand clears the desk and stand. The J6 motor sits above the wrist. Its linkage moves the hand at a separate pivot. J7 sits at the wrist hinge. On both arms its low stop is with the hand bent back and its high stop with the hand bent forward. |
| 27 | none | A last reading of the final pose, for the record. |
| 28–39 | J1, J2, J4 | On a suitable separate fixture only, check a reference, low stop, high stop and repeat of the reference for each joint. The reference is your own tape mark at any angle, even with the elbow straight. The guide only asks you to find it again within 4°. |

**Let gravity do the settling.** Gravity pulls the hanging shoulder with about 0.2 Nm per degree and the limp motor resists with about 1 Nm, so the arm can stop a few degrees short of vertical. Lower it slowly, let go, and tap the upper arm lightly if it sticks. Do not push it to vertical. J1 uses the average of the forward and the back stop, which cancels the friction. J2 can only settle from the outside, so its result is less certain. The straight hand meets the desk at about 14° forward in the model, which is why the forward swing is limited to 12°.

**Each motor is checked alone.** Every motor has its own encoder, so where the others stand does not change its reading. A step looks only at the motor it names: its angle, its direction and whether it is steady. The other motors may be anywhere, may still move a little in your hands and may be unchecked. Turning the wrong motor is still caught, because the named motor then does not reach its stop.

There is one physical exception. Where the shoulder hangs depends on where the arm's weight sits, so the relaxed J1 and J2 readings need a straight elbow (within 5°).

**Words and picture come from the same model.** The direction in each title is calculated from the robot model, so a corrected joint axis changes both. Until 2026-12-27 the left J7 titles still named the old, reversed directions. Readings taken then stay valid, because each stop was accepted by its measured angle and not by its name.

**Watch the hand yourself during J6 and J7.** The guide does not check the distance to the desk or stand. In the model, about 22° out to the side and 14° back is clear for the full wrist movement.

The J2 return stays outside the stand. A separate model check found hand-to-stand contact on either arm at 4° inward past the hanging reference. The shoulder and elbow extremes therefore have **no installed-arm animation**. Those last 12 checks are **fixture checks**: a fixture is a separate, approved support jig or test stand that carries the arm off the robot, locks the other links and exposes the joint's full travel without hitting the desk, body or stand. Their screens show only the selected housing and reference range. Choose **Skip fixtures and finish** at step 27 when no such jig is available. The report keeps the in-place results and marks the session incomplete.

![J8 open example with both fingers and their starting positions](images/zero-guide/gripper.png)

The J8 reading is the gripper motor angle. The V1 driver's nominal mapping is 0 rad closed and −1.0472 rad open, corresponding to 44 mm of travel per finger. The guide checks repeat readings within 0.02 motor radians, tests the direction and travel, and reports the gripper separately from the seven arm angles. A simulated opening does not establish the physical gap.

## Read disabled encoders

Only use measurement mode with an independently verified setup. The window stops the robot software for you (see **Connect**). Close other CAN tools first. Verify arm identity, bus, emergency stop, support, empty jaws and a clear workspace with a helper. Never force a joint, use an obstruction as a reference or put fingers in a pinch gap. Skip a check if the arm cannot be supported, the mechanism binds or the actual stop is uncertain.

Choose **one** of these commands for the arm being checked. The left uses `can0` and the right uses `can1`, both on classical CAN.

```bash
python3 scripts/calibrate_zero_soft.py --measure --arm left
```

```bash
python3 scripts/calibrate_zero_soft.py --measure --arm right
```

- **Connect** only after confirming the checklist. The button says what it will do first: stop the robot software (`scripts/teardown.sh`), switch the CAN bus on, or only connect. It stops nothing while a robot job runs, or while the last joint readings show a raised arm, because the arms go limp. Nothing is restarted afterwards: start the bring-up yourself when you finish. The reader requests fresh status from all eight motor IDs. Missing, duplicate, enabled, faulted or inconsistent replies stop the session. A process check can detect ROS control but cannot rule out every other bus client.
- **Record** only when the arm is steady. Only the checked motor has to be still. The guide checks its direction and angle and takes an additional fresh reading. Confirm each actual endpoint and reference individually. Going back, or recording a step again, clears that motor's later readings. Other motors keep theirs.
- **Choose any motor** with **J1** to **J8**, in any order. A tick marks a motor with all its in-place readings. J1 and J2 share the first relaxed reading.
- **Continue** an unfinished session from the last 24 hours with the box on the first page. Its readings are checked again and saved to a new file. Clear the box if a motor zero was changed since.
- **Pause** before a setup change. The full-range fixture must support the loads, preserve the joint references and expose the stops independently of the desk or stand. Do not attempt those sweeps on the installed robot.
- **Read the report** for low, high and estimated offset per joint. J1 uses the stops after the forward and the back swing. J2 uses the first and the last relaxed reading. Endpoint checks test plausibility. The elbow and twist/wrist estimates use both endpoints. The J8 result reports the average closed and open angles, travel and repeat error. Each motor gets its own result as soon as its own readings are complete. The combined arm correction is withheld while any reading is missing, inconsistent or unconfirmed. The lab's **Readings** button compares estimates on screen only.

Measurement sessions save after each step in `outputs/zero_guide/`. Practice uses simulated readings and saves only on request. Replay a saved file by passing its path in place of the example below.

```bash
python3 scripts/calibrate_zero_soft.py --replay outputs/zero_guide/example.json
```

Replay checks the model fingerprint, samples and confirmations again. Old seven-channel reports do not contain J8 or the new stop evidence. Keep them as historical records.

## Try a gripper target

The tool centre point (TCP) is the gripper centre. Positions are in millimetres in the robot body frame. Positive X is forward, positive Y is the robot's left and positive Z is up.

1. **Forward kinematics** converts joint angles to a position. Drag a slider and watch the gripper coordinates change. **Use current** copies those coordinates into the target fields.
2. **Inverse kinematics** finds angles for a target. Select **Example** for a target 30 mm forward and 20 mm up from hanging. Alternatively, edit X, Y and Z or use the 10 mm direction buttons. In a flat view, click to place the target. Front changes Y/Z, Body side changes X/Z and From above changes X/Y.
3. Select **Keep hand orientation** to preserve the current hand angle. Choose **Solve target**. The window shows the position error after checking the solution with forward kinematics. **Undo solution** restores the previous pose. If the solver cannot find a solution from the current pose, it leaves the arm unchanged. Try raising Z or starting with a bent elbow.
4. To compare a real measurement, set the model to the observed angles, enter the measured TCP position and choose **Compare measurement** without solving first.

![Offline inverse kinematics example with target and current gripper markers](images/zero-guide/ik.png)

The lab enforces the URDF and [configured joint limits](../config/static_scene.yaml). It does not plan a collision-free path or model payload, droop or physical accuracy. Check both arms and the desk in simulation before considering live motion.

## Reference values and model changes

- The hanging display uses J1 at ±0.878 rad and J4 at 0.050 rad. The gravity reference uses a straight elbow. Neither pose defines the motor zeros. Real activation holds measured feedback.
- The left J1 stop was measured at +1.2274 rad and its operating cap is +1.200 rad. The left elbow straight stop is near +0.0097 rad and its operating floor is +0.040 rad. Right-arm physical stops and the left J2 stops still need measurement.
- Around hanging, forward J1, outward J2 and bending J4 have signs −/−/+ on the left and +/+/+ on the right. Check one arm and axis at a time. Compare fresh stationary readings with the corresponding ROS joint states in separate sessions. Check TCP position and orientation independently at several known points, then use collision-checked planning without execution.
- The neck, head, Jetson and stereo modules are included in the bimanual model. The historical camera calibration is separate. Recheck the physical optical fit before vision-guided motion. Changing a motor zero also requires reviewing the joint origins, limits and named poses together.

## Verify a model change

Run the command-line self-test and the offline GUI tests with PySide6 and pytest installed.

```bash
python3 scripts/calibrate_zero_soft.py --dry-run
QT_QPA_PLATFORM=offscreen python3 -m pytest -q tests/test_zero_guide.py tests/test_zero_ui.py tests/test_v1_model.py
```

With the matching ROS 2 and MoveIt workspace sourced, check the installed-arm examples against the model, other arm, desk and joint bounds. The checker samples intermediate poses and gripper openings. It excludes fixture steps and does not certify hardware clearance.

```bash
python3 scripts/check_zero_clearance.py
```

After a description change, run [the chain generator](../scripts/gen_kinematics_chain.py) with `python3 scripts/gen_kinematics_chain.py`. It writes the chain, the test fixture and [the runtime URDF](../pipeline/model/openarm_v10_bimanual.urdf). Review the expanded model. Then run `python3 scripts/build_guide_mesh.py` with VTK installed. The chain and display mesh must match the runtime URDF fingerprint. Recheck the [housing locations](../pipeline/zero_view.py) if the mechanical design changes.
