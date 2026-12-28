# Desk initialisation (once, camera only)

`studio/desk_session.py` measures the standing desk once and saves the result, so later runs do not repeat the setup.
You move the desk with its own control. The code moves nothing.

| Step | Desk display | What is measured |
|---|---|---|
| 1 | **946 mm** | normal height, camera table 247 mm within 5 mm |
| 2 and 3 | **846 mm** | two separate batches of five new frames, one press, desk not moved in between |
| 4 | **946 mm** | return to the normal height within 5 mm |

Both arms must hang still, with nobody and nothing in the desk's path or on the measured patch. The module cannot check that.

## What must pass

The limits are those of `pipeline/desk_verification.py`, unchanged: 80 to 120 mm drop including scatter, 5 mm
stability and return, 2 deg tilt, 4 mm plane RMS, clear 80 mm patch. Both low batches must pass separately and agree.
All 20 frames must be new and advance in order. Camera controls, calibration, camera pose and model must stay the same.

Any refusal ends the session: start again at 946 mm. So do Cancel, 10 minutes without a measurement, a camera
preview silent for more than 5 s, a camera worker restart, or closing Studio. Results that arrive after Cancel are dropped.

## What is saved

`profile.json` in `$OPENARM_DESK_STATE`, else `~/.local/state/openarm-studio/desk`. The folder must be outside the
checkout and the live files. It holds all four stop reports with per-frame measurements and image/depth hashes, not the
depth images. It is written only after everything passed, in one atomic step.

`verified_profile()` ignores any stored verdict. It repeats every check from the saved frame measurements against the
current calibration and model, also after a restart (about 17 ms). The first measurement of a new session renames the
old profile to `retired-*.json`, so an unfinished re-test leaves the desk uninitialised. Start followed by Cancel
before any measurement keeps it.

## Limits

- **It is history, not live clearance.** It does not say where the desk is now. Keep the live fresh-frame checks:
  `gate_frames(frames, profile["normal"], profile["low"])` and `check_low_frame(measured, profile["low"])`.
- It releases no Stop, latch, GO or pickup lock, and proves no arm sweep, fingertip or edge clearance.
- The checksum finds damage and casual edits. Somebody who can write your files could forge a consistent profile.
- A camera or shoulder that was bumped, with unchanged calibration files, is not visible in the profile. The live
  normal-height check may show it; sideways shifts may not.
- Agreement with the desk display is not an independent ruler measurement.
- `verified_profile()` does not contact the Jetson. Pass `controls=verify_desk.controls()` to refuse changed settings.
- `scripts/verify_desk.py --live` still refuses the same height twice in a row, on purpose: a double entry there is
  usually a mistake. The Studio session takes the second low batch by itself instead.

## When to run it again

After the camera, head, shoulder mount, desk or its display calibration was moved or changed, after a camera setting
change, or when a live height check disagrees. A calibration or model change refuses the old profile automatically.

## Tests

```sh
export OPENARM_STUDIO_LIVE=$(mktemp -d) OPENARM_DESK_STATE=$(mktemp -d)     # before anything is imported
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/python3 -m pytest --import-mode=importlib -q \
  tests/test_desk_session.py tests/test_desk_verification.py
```

All frames in these tests are synthetic. No real 946, 846, 846, 946 mm session has been recorded yet.
