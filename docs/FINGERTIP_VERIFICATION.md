# Left fingertip height study

Run `python3 scripts/verify_fingertips.py` from the repository. It reads the sibling openarm_ros2 collision mesh and the offline candidate in ~/OpenBot/Shared/table-clearance-analysis (override with --candidate). It prints JSON only. No trajectory, hardware check, calibration update or release verdict.

## What the desk can tell us

An adjustable desk can provide repeatable relative changes if the robot base stays fixed independently. A base attached to the desk may travel with it. The display alone cannot establish the local surface height in openarm_body_link0. Never use desk travel to approach a finger or seek contact. Keep the robot clear during any desk adjustment. No physical session is authorized here.

For separately supervised verification, use independent non-contact observations of both lowest pad points and the desk directly below each, with the desk stationary. Record synchronized settled encoder readings, actual jaw travel, local tabletop heights relative to the robot base, gaps and instrument uncertainties. Keep fingers identified by hand coordinates (+Y left, −Y right). Repeat readings at identical settings to assess scatter. Compare independent held-out configurations at fixed desk height and jaw width, then compare widths separately. Include wrist tilt, reach and load differences in separate labelled groups. A desk-only difference checks the reference and scale, but cannot reveal a configuration-dependent arm error. Discard mixed changes for single-factor conclusions.

Run `python3 scripts/verify_fingertips.py --observations observations.json`. Synthetic format example (no measured result implied)

```json
[{"encoder_rad":[0.122,-0.798,1.043,0.891,-1.207,0.041,-1.112],
  "width_mm":40,"local_table_mm":[247,247],"gap_mm":[30,31],
  "joint_error_rad":0.002,"table_error_mm":1,"width_error_mm":1,"gap_error_mm":1}]
```

Pairs are left then right. Width is twice the URDF prismatic travel in mm (0–88). Inputs are actual readings, never commands. Negative residuals mean less room than predicted. Each adjacent comparison reports changes exceeding summed input tolerances and the change in gap plus local table height. A change below resolution does not prove equality. A sloped surface can change local height with arm position. Missing data or invalid dimensions refuse analysis. Review all issues even when JSON generation succeeds.

## Simulation limits

The 247 mm reference study varies shoulder and wrist around the saved ruler pose, solving only J1 for the lower finger under B. It estimates the command corresponding to each settled state and checks both against URDF, measured limits and branch restrictions. These are static samples with changing horizontal location, no path, table footprint, self-collision, load or tracking validation. The 100, 75 and 50 mm targets are hypothetical. Across three postures and 0, 40 and 88 mm openings all 27 solutions were within 0.1 mm of their B target. Nominal minimum gaps were 28.9–39.4 mm higher than target. AB predicted 1.8–5.0 mm less than target and includes rejected series A. B itself predicts 27.2 mm at the 22 mm ruler observation. Neither fit is verified.

Simulation sensitivity assumes ±0.002 rad per joint and ±1 mm each for width, table and gap. It sums one-axis perturbations and measurement allowances. Width perturbations clip to mechanical travel. This estimate excludes nonlinear interactions, model bias, pad deformation and slip. It is not a safety bound. Keep pickup locked.
