# Measure standing desk travel with Studio

For normal use press **Initialize desk** in Studio instead (`studio/README.md`, `docs/DESK_INITIALISATION.md`). It is done once and
is what the air check needs. The command below is for diagnosis; its reports do not initialize the desk.

Useful only if the camera and shoulder stay fixed while the desktop moves independently. If the robot rides the desk, measure shoulder-to-top distance at each stop instead. No relative change means no depth-scale test. Desk display changes alone test agreement with its readout. Check travel independently against a fixed reference and note instrument precision.

Keep the robot stationary, pickup locked and the desk path clear of arms, cables and other obstacles throughout, including return. Do not proceed if clearance is uncertain. This script cannot check the path. It never commands motion, changes controls, starts services, touches want_depth, reads table_live.json or approves a pickup.

The operator stays clear of the robot and desk sweep and only types the standing desk's own displayed height at the keyboard. No ruler, hand or other object needs to enter the arm reach or the camera patch. From robot-integration, with Studio already showing **live 3D**, the updated camera worker running, fixed exposure and the usual read-only SSH access to jetson, use a new report directory:

```sh
/usr/bin/python3 scripts/verify_desk.py --live outputs/desk-check-01
```

Omit `--candidate` for stored calibration alone. `--candidate` is recorded and printed for diagnosis only; the pass decision always uses the stored calibrated camera. Keep the default patch 450 mm forward and centred clear, including 150 mm each side in X and 200 in Y. Choose another centre with `--xy X Y` in body mm if needed. An empty flat surface is essential. A large flat object can masquerade as the desk.

1. Start at the normal height (desk display 946 mm, camera table about 247 mm). Enter the displayed height in mm once stationary. Wait for the report and next prompt.
2. Lower the desk by 100 mm (display about 846 mm) so the change is inside 80 to 120 mm. Let it settle, keep the scene still, and enter the new displayed height.
3. Return to the original setting, enter the starting value to finish. Only a completed return tests repeatability. Never combine partial sessions.

For an air-test check, the final `verification.json` must say `"passed": true`. A start that is not the fitted 247 mm normal height, a lower stop whose confirmed drop (including observed scatter) is outside 80 to 120 mm, too much scatter, tilt, obstruction, a changed setting/calibration or a return outside 5 mm including scatter is refused with exit code 1. Running at another height can still measure a relative change for diagnosis, but it cannot pass the air-test verification.

Each stop discards one publication then requires five newer scene.npz files with unique image and depth hashes across the session. The new camera worker writes frame sequence, source time, calibration digest and P2/Q with every live frame. `SceneWatch` requires those fields, an advancing sequence and source time, a fresh file (1.5 s) and fresh source frame (2.0 s), the expected 640 x 400 stream, P1/P2/Q/baseline matching the local scaled stereo calibration, valid non-constant depth, a non-blank image and no repeated image/depth. The stored hand-eye pose, camera mount, correction and configured table height must also agree. An old worker without frame identity is refused. Settings, shape and P1 must agree across the session. SSH queries exposure, brightness, gain and contrast before the stop and after each frame. Studio still lacks per-frame controls and depth-engine identity, so never change lighting, settings or models or reconnect mid-test. Discard the session if interrupted. No settings are written.

Each stop JSON records the plane height at the patch centre and an 80 mm square local median. The local patch must be unobstructed: an object covering half the 80 mm square, or missing depth creating a hole, is refused by quadrant and 10 mm cell coverage checks. Change is current minus initial, negative downward. Error is camera change minus physical change. Positive means the camera reports less descent. Span is max minus min. Observed uncertainty sums each stop's largest deviation from its median and the initial equivalent. Add physical reading uncertainty separately. This is observed scatter, not a confidence interval or bound on systematic error. Compare tilt, normal change, residual RMS and local spread before interpreting differences. At return, change measures drift. Reports carry a session id and report hash chain; combining files from different sessions or editing one report breaks verification. Candidate AB includes a slip-unverified run and is diagnostic only. No desk test validates joint zeros, loaded flex, fingertip clearance, arm sweep geometry or Stop behaviour.

Verify saved reports read-only later, or check the old partial record (it is refused as legacy/partial and only shows 50 mm):

```sh
/usr/bin/python3 scripts/verify_desk.py --verify outputs/desk-check-01
/usr/bin/python3 scripts/verify_desk.py --verify outputs/desk-verification-desk896-1yDeNwe7
```

Offline single-frame example (no travel claim)

```sh
/usr/bin/python3 scripts/verify_desk.py --replay outputs/grasp_runs/20261228_022056
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/python3 -m pytest --import-mode=importlib -q tests/test_desk_verification.py tests/test_scene_guard.py
```

The physical evidence still needed before a supervised air test is listed in `docs/AIR_CAMERA_CHECKS.md`.
