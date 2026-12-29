# Camera, calibration and desk checks before the supervised air test

This note records the fixes to the camera/desk review of 28 December 2026. The
acceptance limits did not change: resting joints 0.02 rad, desk stability and
normal-height scatter 5 mm, tilt at most 2 deg, plane RMS at most 4 mm, normal
change at most 1 deg, and a confirmed 80 to 120 mm desk drop including observed
scatter. No live service, camera, ROS graph or robot was touched in preparing or
testing this branch.

## What changed

### One live-camera guard (`pipeline/scene_guard.py`)

`scene.npz` is now validated by `SceneWatch` instead of taking its modification
time as proof of a fresh frame:

- **Frame identity.** `studio/camera_worker.py` writes `frame_seq`, `frame_ts`,
  `source='studio.camera_worker'`, `calib_sha256`, `baseline_m`, `P2` and `Q`
  beside the existing `depth`, `bgr` and `P1`. `StereoSource` gives every
  delivered frame a monotonically increasing sequence number.
- **Freshness and progress.** For a new publication, both the file time and the
  source frame time must be recent (1.5 s file, 2.0 s source frame). The sequence
  number and source time must strictly advance. A new file time with an old
  sequence or repeated depth/image is refused. During continuous monitoring
  `SceneWatch.check()` fails if the current file goes stale, disappears, is
  corrupt, is a one-byte file, or is a republished old frame.
- **Calibration identity.** The live `P1`, `P2`, `Q`, resolution (640 x 400) and
  stereo baseline (79.161 mm) are compared numerically with the local
  `pipeline/calib/stereo_params.yaml` scaled to the live stream. A shifted
  camera (for example a consistent 20 px horizontal shift) is refused even if it
  agrees with itself in a capture.
- **Model agreement.** `hand_eye.yaml`, `camera_mount.yaml` and the fitted
  left-hand correction must agree, the stored pose must not be a placeholder,
  and `config/static_scene.yaml` is part of the same whole-model check.
- **Valid depth and image.** Depth must be the expected shape, finite over at
  least half the image, in a plausible range and non-constant; the left image
  must be non-blank. Each accepted frame must have new depth and image hashes.

`SceneWatch()` loads the expected local calibration and signed-off model by
default. `SceneWatch.check(path)` is the interface for Stop/loss monitoring and
for `StudioStation.monitor()`; `StudioStation.ask()`, `posture()` and the
rest-proof hold use the same live check while waiting. Once the low desk stop is
confirmed, each live frame is also measured with the calibrated camera transform
and both the fitted plane and central patch must stay inside the confirmed low
window under the same 5 mm drift and observed-scatter rule as `gate_frames()`.
The tilt has the limits of the first look as well: at most 2 degrees, and at most 1
degree away from the confirmed low desk. The limits are not relaxed; a desk that rises
above that window or tilts cancels the active goal
and blocks continuation. `SceneWatch.read()` is used by capture loops and returns
`None` while no newer fresh publication exists.

**Deployment interface:** the camera worker, Studio worker and Stop must be
restarted together. An old camera worker that does not write frame identity is
refused. The worker was not restarted in preparing this branch.

`StudioStation.target()` also checks the saved target capture's resolution, P1,
P2, Q and baseline against the expected camera. `scripts/preflight.py`
`check_hand_eye()` calls the same camera/table consistency check.

### Desk measurement and single-session verification

- `pipeline/hand_correction.py` now refuses a `config/static_scene.yaml` table top
  that is neither the fitted 0.2470 m nor the old 0.2385 m, instead of silently
  ignoring it.
- `scripts/preflight.py` fails closed on planning-scene query errors and
  timeouts, and parses each world collision object strictly. `static_table` (and
  any configured extra static box) must have the configured frame, position,
  identity orientation and box dimensions; a timeout, wrong frame, wrong size or
  missing table is a failure. The parser expects the `ros2 service call` message
  representation; verify it once on the live ROS graph before relying on it.
- `pipeline/desk_verification.py` `measure()` now requires an unobstructed local
  80 mm patch: valid inliers in every quadrant and in every cell of an 8 x 8 grid
  of 10 mm cells. A 60 mm high object covering half the patch, or missing depth
  creating a central hole, is refused. Real saved captures (`20261228_*`, 20
  loaded frames) pass with local coverage 1.0 and at least 1104 local inliers.
- `verify_desk.py --live` writes `stop-*.json` plus `verification.json` for one
  continuous camera-only session. Reports carry session id, stop number, frame
  metadata and hashes, calibration/model/transform digests and a hash chain.
  `verify_session()` recomputes every gate from the frames; it does not trust a
  stored summary or pass flag. It requires:
  - a normal 247 mm start (within 5 mm including scatter) on both plane and
    central patch;
  - exactly five valid, unique, fresh frames per stop;
  - stable, untilted, unobstructed patches at every stop;
  - at least one lower stop where both plane and patch confirm an 80 to 120 mm
    drop including observed scatter and the entered physical change is also in
    that range;
  - camera change agrees with the entered standing-desk change within observed
    scatter plus the 5 mm desk budget;
  - repeat stops at the same height agree within 5 mm including scatter;
  - a final return to the starting height within 5 mm including scatter;
  - one session id, one controls/shape/P1 setting, one calibration/model identity
    and an unbroken report hash chain. Combined sessions, edited reports, legacy
    reports without identity, a start at 196.6 mm, a 50 mm drop and scatter that
    makes an 80 mm drop fail the 80 mm lower bound are all refused.
- `verify_desk.py --verify <dir>` rereads and checks saved reports read-only.
  `--replay` still analyzes one capture and makes no travel claim. `--candidate`
  is recorded as diagnostic only; the verification decision uses the stored
  calibrated camera.

### Operator can stay out of reach

The live desk workflow asks only for the standing desk's own displayed height in
mm at the keyboard. It commands no robot motion, starts no service, touches no
`want_depth`, and never asks the operator to place a ruler, hand or any object
under the arms or in the camera patch. The operator stands clear of the robot
and desk sweep and reads the desk's display/remote from outside the sweep. The
camera worker computes the depth; the only hardware access is the existing
read-only SSH query of exposure, brightness, gain and contrast. The script
contains no ROS, MoveIt, autonomy or trajectory code.

## What physical evidence is still needed before a supervised air test

These cannot be produced or proved offline:

1. **One complete camera-only desk session in the current room.**
   Raise the desk to its normal setting (display 946 mm; taped shoulder-to-table
   247 mm). Start with a new report directory and the updated camera worker
   running:
   ```sh
   /usr/bin/python3 scripts/verify_desk.py --live outputs/desk-check-<date>
   ```
   Enter 946 at the normal stop, lower by 100 mm (enter 846) and let the desk
   settle, then return to 946. Keep lighting, camera settings and calibration
   unchanged. The run must produce `verification.json` with `"passed": true`.
   The old recorded 896 to 846 to 896 session only shows 50 mm and is not a
   normal-height or 80 to 120 mm proof; partial sessions must not be combined.
2. **Independent physical travel reference.** At the same stops, measure the
   desk travel from a fixed reference (for example a tape or scale outside the
   arm sweep) with the robot stationary, record instrument precision, and confirm
   it agrees with the display and camera. Record any return discrepancy.
3. **Near edge, lip and highest surface across both arm sweeps.** The
   camera sees nothing nearer than about 140 to 143 mm forward, so no live check can
   confirm the edge. `config/static_scene.yaml` has `x_near: 0.100` m with
   `measured: false`: a placeholder. The real edge is not known, because the tape readings
   contradict each other (about 42 mm and about 105 mm). It is being measured again, and
   preflight refuses until the reading is confirmed. The highest point
   along both arm sweeps must be measured too. With the edge at 100 mm the desk passes
   the hanging right arm with 22.7 mm of modeled room, below the 40 mm transit
   requirement, so the desk may travel only with the motors off, by hand, watched
   (`docs/AIR_OBSERVATION.md`).
4. **Lateral camera alignment.** A level desk cannot establish sideways camera
   alignment. Measure three fiducials at known body-frame positions with the arms
   stationary and compare residuals; the camera pose, arm offsets and table
   height came from marker series 024412 (1.06 px RMS, 2.69 mm held-out miss in
   the review replay; the old pose gave 22.72 mm). Also confirm the head is
   seated as fitted. The tape check of the air run uses one point only, so a camera turned about
   the remote passes it (`docs/AIR_OBSERVATION.md`).
5. **Stop, holding and recovery.** Prove physical Stop/hold and supervised
   recovery before lifting the arm: with the arm raised, a desk refusal, timeout
   or joint error ends the session without automatic return. Keep the 0.02 rad
   resting gate; the 28 December reconstructed series was not an empty-hand
   failure-rate measurement. Arjun owns this and the movement-side monitoring
   (including the send/acceptance wait).
6. **Deployment together.** Rebuild/install the collision checker and restart the
   camera worker, Studio worker and Stop from this branch series before the test;
   the six left-hand-correction files and default cuRobo files must all agree.

Per-frame exposure/brightness/gain/contrast are still checked by the desk script
over SSH, not inside `scene.npz`; during a moving leg the guard proves frame
freshness, depth validity and calibration identity, not that the Jetson controls
stayed fixed. Keep lighting and settings unchanged and discard interrupted
sessions.

## Regression checks

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/python3 -m pytest --import-mode=importlib -q \
  tests/test_scene_guard.py tests/test_desk_verification.py \
  tests/test_air_observation.py tests/test_left_hand_correction.py \
  tests/test_hand_eye_rectified.py tests/test_studio.py

# Offline replay of the saved normal-height capture (no travel claim)
/usr/bin/python3 scripts/verify_desk.py --replay outputs/grasp_runs/20261228_022056
# The old desk report directory must be refused as legacy/partial
/usr/bin/python3 scripts/verify_desk.py --verify outputs/desk-verification-desk896-1yDeNwe7
```
