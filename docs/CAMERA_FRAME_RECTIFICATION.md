# Camera frame: is the hand-eye pose the raw mount or the fitted one?

**14 December 2026** · status: **no live behaviour changed**, one open calibration step

## The question

`pipeline/calib/hand_eye.yaml` is generated from the head mount in
`openarm_description` and its numbers match the URDF mount exactly. Every depth
map, however, is built from `Q` and back-projected with `P1`, which is the
**rectified** left image. OpenCV's `R1` (from `stereo_params.yaml`) rotates the
raw camera frame onto that rectified one by **1.2400°**. If `hand_eye.yaml` were
the bare URDF pose, every camera-derived point would sit about **15 mm** off at 0.7 m
(**11 mm** sideways on the recorded scene), and a compose of `R1` would remove it.

## What the data says

Three independent checks agree that the stored pose **already absorbs** `R1`,
because it is not a bare CAD pose: its pitch was fitted on 2026-11-01 against
physical ground-truth points seen through this same pipeline (see the header of
`camera_mount.yaml` in `openarm_description`).

| Check | Stored pose | `R1` composed |
|---|---:|---:|
| Desk plane, fitted over run `20261127_190646` (75k points, 1.7 mm residual) | **1.03° from level** | 2.15° from level |
| Known remote points, 2026-11-01 fit at 0.40 / 0.60 m | 2.5 mm, −2.2/+3.5 mm | — |
| Round speaker, radial error | 7.7 mm | — |

A pose that lands known points within 3.5 mm cannot also be 1.24° out: at
0.4–0.6 m an uncorrected `R1` would show up as 9–13 mm. And composing `R1` moves
the desk plane further from level, not closer.

What composing `R1` does to the recorded capture:

| Segment | Shift (x, y, z) |
|---|---:|
| remote control | (−0.91, +11.15, +2.13) mm |
| cardboard box | (−0.60, +9.73, −1.67) mm |

That is a large, coherent sideways move, which is what made it look like a
camera bug. It is the effect of double-applying an already fitted rotation.

## What is in the code

* `pipeline.hand_eye.load_hand_eye(..., rectified=True)` composes `T_raw @ R1.T`
  and returns `T_base_cam_raw`, `rectification_R` and `frame` for inspection.
  **Default is `False`**: the stored pose, unchanged live behaviour.
* `obstacles.load_T_body_cam(..., rectified=True)` passes the switch through, and
  `load_run` / `grasp_sampler._load_run` hand it the run's own `params.json`.
* `scripts/preflight.py` prints which convention is active and the lever arm.
* `tests/test_hand_eye_rectified.py` pins the default, the opt-in composition, the
  per-segment shift and the desk-tilt regression; 526 tests pass with it.
* `scripts/camera_frame_report.py` prints the numbers below for any run.

## The open step (physical, ~20 minutes)

This decides it either way, and it is the same session the URDF review already
asks for:

1. Power the arm off and support it. Place three fiducials (a printed
   ArUco/AprilTag square is ideal) at distinct ranges and heights, roughly 0.35,
   0.55 and 0.75 m from the body, with at least one raised 10 cm above the desk.
2. Measure each tag's centre in `openarm_body_link0` with a ruler, using the
   shoulder plane and desk as the datums. Record the numbers.
3. Run `python3 scripts/camera_frame_report.py --run-dir <capture>` and compare
   tag residuals under both conventions.
4. Accept the stored pose if lateral and height residuals are both ≤3 mm.
   If the residual grows with range in one consistent direction (a sign of an
   uncorrected `R1`), then the pose and the flag must change together: re-fit
   the pitch with `rectified=True`, write the new pose to `camera_mount.yaml`,
   and re-validate the 2026-11-01 points before enabling it.

Do not enable `rectified=True` for a vision-guided live pick on the strength of
the paper argument alone. The desk measurement says it is wrong.

## Files

| File | Change |
|---|---|
| `pipeline/hand_eye.py` | explicit rectification option, off by default |
| `pipeline/obstacles.py` | switch exposed, run params passed through |
| `pipeline/grasp_sampler.py` | run params passed through |
| `scripts/preflight.py` | reports the active convention |
| `scripts/plan_side_grasp.py`, `scripts/render_ik_view.py` | use the one loader |
| `tests/test_hand_eye_rectified.py` | new, 7 checks |
