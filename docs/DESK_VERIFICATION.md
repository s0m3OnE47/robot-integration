# Measure standing desk travel with Studio

Useful only if the camera and shoulder stay fixed while the desktop moves independently. If the robot rides the desk, measure shoulder-to-top distance at each stop instead. No relative change means no depth-scale test. Desk display changes alone test agreement with its readout. Check travel independently against a fixed reference and note instrument precision.

Keep the robot stationary, pickup locked and the desk path clear of arms, cables and other obstacles throughout, including return. Do not proceed if clearance is uncertain. This script cannot check the path. It never commands motion, changes controls, starts services, touches want_depth, reads table_live.json or approves a pickup.

From robot-integration, with Studio already showing **live 3D**, fixed exposure and the usual read-only SSH access to jetson, use a new report directory.

```sh
/usr/bin/python3 scripts/verify_desk.py --live outputs/desk-check-01 \
  --candidate ~/OpenBot/Shared/table-clearance-analysis/candidate.json
```

Omit --candidate for stored calibration alone. Keep the default patch 450 mm forward and centred clear, including 150 mm each side in X and 200 in Y. Choose another centre with --xy X Y in body mm if needed. An empty flat surface is essential. A large flat object can masquerade as the desk.

1. Enter current physical height in mm once stationary. Wait for the report and next prompt.
2. At each independently measured lower stop let the desk settle before entering height. Keep the scene still through each report.
3. Return to the original setting, enter the starting value to finish. Record any independently measured return discrepancy separately. Only a completed return tests repeatability. Never combine partial sessions.

Each stop discards one publication then requires five newer scene.npz files with unique image and depth hashes across the session. Settings, shape and P1 must agree. SSH queries exposure, brightness, gain and contrast before the stop and after each frame. Studio lacks sensor timestamps, per-frame controls and depth engine ID. File times measure publication freshness only. Never change lighting, settings or models or reconnect mid-test. Discard the session if interrupted. No settings are written.

Each stop JSON records the plane height at the patch centre and an 80 mm square local median. Change is current minus initial, negative downward. Error is camera change minus physical change. Positive means the camera reports less descent. Span is max minus min. Observed uncertainty sums each stop's largest deviation from its median and the initial equivalent. Add physical reading uncertainty separately. This is observed scatter, not a confidence interval or bound on systematic error. Compare tilt, normal change, residual RMS and local spread before interpreting differences. At return, change measures drift. Candidate AB includes a slip-unverified run and is diagnostic only. No desk test validates joint zeros, loaded flex or fingertip clearance.

Offline single-frame example (no travel claim)

```sh
/usr/bin/python3 scripts/verify_desk.py --replay outputs/grasp_runs/20261228_022056
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/python3 -m pytest --import-mode=importlib -q tests/test_desk_verification.py
```
