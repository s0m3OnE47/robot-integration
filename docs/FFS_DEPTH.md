# Fast-FoundationStereo depth backend (branch `ffs-depth`)

Fast-FoundationStereo (NVlabs, CVPR 2026) replaces CREStereo as the default depth
network on this branch. You can still select CREStereo with a flag or an env var.
Measured 2026-11-09 on the RTX 3080 with live Jetson frames.

## Setup (once)

```bash
cd ~/Projects/Work/robot-integration
git submodule update --init Fast-FoundationStereo          # NVlabs upstream, pinned 476f424
cd Fast-FoundationStereo
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.6.0 torchvision==0.21.0 xformers \
    --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -r requirements.txt gdown
echo ".venv/" >> .git/info/exclude                         # keep the submodule clean (git dir may be under ../.git/modules)
# research checkpoints (the README's official Google Drive folder)
mkdir -p /tmp/ffs_dl && cd /tmp/ffs_dl && \
  ~/Projects/Work/robot-integration/Fast-FoundationStereo/.venv/bin/gdown --folder \
  https://drive.google.com/drive/folders/1HuTt7UIp7gQsMiDvJwVuWmKpvFzIIMap
mv /tmp/ffs_dl/weights/{23-36-37,20-26-39,20-30-48,15-44-51} \
   ~/Projects/Work/robot-integration/Fast-FoundationStereo/weights/
```

* The README asks for torch 2.6.0 + cu124, Python 3.12. Those wheels bundle their
  own CUDA 12.4 runtime and run on driver 595. The system CUDA 13.1 toolkit is not
  used, and nothing is compiled except the Triton kernels, at first run.
* `Grounded-SAM-2/.venv` is untouched. FFS runs in its own process.
* Weights stay out of git (`weights/*` is ignored by the FFS repo).
* sha256 of `23-36-37/model_best_bp2_serialize.pth`: `af0658f2…a7db214`.
* **Licence:** the code and these research checkpoints are under the NVIDIA Source
  Code License, which allows **non-commercial research use only**
  (`Fast-FoundationStereo/LICENSE.txt`). A commercial checkpoint exists on Hugging Face
  (`nvidia/c-fast-foundationstereo`) under the NVIDIA Open Model Agreement.

## How it is wired

| piece | file |
|---|---|
| worker that runs in the FFS venv (stdin/stdout, length-prefixed JSON + raw arrays) | `pipeline/ffs_worker.py` |
| `FFSDepth` (same `disparity`/`depth` interface as `CREStereoDepth`), `make_depth_model`, `resolve_backend` | `pipeline/stereo_depth.py` |
| backend switch in the capture path | `pipeline/grasp_pipeline.py` (`depth_backend=`), `pipeline/compute_grasp.py` (`--depth-backend`) |
| stage folder `ffs/` or `crestereo/` in each run, `meta.json["depth_backend"]` | `pipeline/save_stage_outputs.py` |
| side-by-side comparison + metrics | `scripts/compare_depth.py` |
| tests | `tests/test_ffs_depth.py` |

Selection order: `--depth-backend` beats `OPENARM_DEPTH_BACKEND=ffs|crestereo`, which
beats the default `ffs`. `pipeline/perceive.py capture()` inherits the env var, so the
autonomous path needs no code change. The FFS knobs are `OPENARM_FFS_MODEL` (checkpoint
name or .pth, default `23-36-37`) and `OPENARM_FFS_ITERS` (default 8). `max_disp` is
192, which covers depth down to about 0.13 m at fx 301 px and a 79.16 mm baseline.

`FFSDepth` swaps BGR to RGB (FFS was trained on RGB). It sets disparity to 0 (invalid)
where `x - d < 0`, meaning the match would fall outside the right image. That is a
left-border strip, about 3.3 % of the frame. CREStereo extrapolates a value there instead.

## Commands

```bash
# live capture + GDINO + SAM2 + FFS depth (default backend)
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "scissors. red flower." \
    --jetson 192.168.50.168 --no-cgn
# same with CREStereo
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "..." --no-cgn --depth-backend crestereo
OPENARM_DEPTH_BACKEND=crestereo python3 scripts/run_instruction.py ...   # whole autonomous path
# compare both networks on existing runs (writes <run>/depth_compare/)
Grounded-SAM-2/.venv/bin/python scripts/compare_depth.py outputs/grasp_runs/20261105_020554
Grounded-SAM-2/.venv/bin/python scripts/compare_depth.py R1 R2 R3 --static-group   # repeatability
# tests (the perception venv has no pytest; use a throwaway overlay, not the venv)
uv pip install --target /tmp/pytest_overlay --python Grounded-SAM-2/.venv/bin/python pytest
PYTHONPATH=/tmp/pytest_overlay Grounded-SAM-2/.venv/bin/python -m pytest -q tests/test_ffs_depth.py
```

If the stream is silent, `scripts/auto_session.py:ensure_stream` restarts
`stream_to_pc.py` on the Jetson over ssh. On 2026-11-09 it was already streaming at
15.6 FPS, so no restart was needed.

## Results (2026-11-09)

Data:

* **Recorded run** `20261105_020554`: a remote and a tape roll. This is the head pose
  the hand-eye was validated at.
* **Live captures over UDP from 192.168.50.168:** 9 total; 7 analysed, 2 used for VRAM only. Scene: about 30 lotus cups, scissors and a
  keyboard. Runs `20261109_065510` and `_065539`/`_065558`/`_065617` (scissors only) are
  analysed. `_065656`/`_065714`/`_065731` are three identical captures of a static
  scene with the scissors and 4 red cups. `_070119` (FFS) and `_070139` (CREStereo)
  were used for the VRAM measurement only.

The SAM2 masks are identical for both networks: they come from the left image.

| metric | CREStereo | FFS (23-36-37, 8 iters) |
|---|---|---|
| network time / frame, 640×400 | 341–352 ms alone; 374–394 ms with GDINO+SAM2 resident | **56–58 ms**; 62–64 ms round trip through the worker |
| start-up | 0.2 s | 5.0 s (load + Triton warm-up, once per process) |
| peak torch VRAM of the network | 292 MiB | 590 MiB (worker process 1066 MiB incl. CUDA context) |
| whole capture (GDINO+SAM2+depth), GPU peak over a 1.3 GB desktop baseline | 4305 MiB (+3.0 GB) | 5204 MiB (+3.9 GB); about 5 GB of 10 GB still free |
| table fit, pipeline method (`table_guard.fit_table`), recorded | top 0.2241 m, rms 10.8 mm | top 0.2234 m, rms 10.9 mm |
| table plane rms, pixel level, whole table / within 0.2 m of objects, recorded | 11.35 / 5.25 mm | 10.72 / **3.26** mm |
| local support-ring plane rms, median per run | recorded 0.79; live 1.69–3.61 mm | recorded 0.82; live 1.60–3.02 mm |
| frame-to-frame depth std, 3 static captures, pixels < 0.9 m (median / p90) | 2.10 / 8.07 mm | **1.61** / 8.04 mm |
| … on the objects | 1.08 mm | 0.88 mm |
| invalid pixels, whole frame | 0.00 % (never flags anything; extrapolates the left strip) | 3.3 % (left no-match strip, by design) |
| invalid pixels inside object masks | 0 % | 0 % |
| median \|FFS − CRE\| per frame | — | 2.5 mm recorded; 5.0–5.9 mm live |

**Object top above the local support plane** (95th percentile of the eroded mask):

| object | CREStereo | FFS |
|---|---|---|
| tape, recorded | 53.0 mm | 51.9 mm |
| remote, recorded | 10.4 mm | 5.5 mm |
| scissors, 3 static captures | 4.5 ± 2.2 mm (7.7, 3.1, 2.8) | 12.1 ± 2.1 mm (14.6, 12.1, 9.6) |
| scissors, all 6 captures | −6.1 ± 14.8 mm (two at −28/−26) | 11.6 ± 1.9 mm |
| red cup A (0.578, −0.319) | 59.5 ± 2.6 | 64.0 ± 2.2 |
| red cup B (0.418, −0.400) | 40.5 ± 1.8 | 46.5 ± 1.4 |
| red cup C (0.416, −0.320) | 43.7 ± 1.7 | 44.7 ± 0.8 |

Caveat on the scissors row: in the 3 scissors-only captures the red cups were not
masked, so their pixels could enter the support ring. The 3-capture row has every
object masked and is the clean comparison.

**Edges at the mask border** (bleed = object-height pixels outside the mask per border pixel;
flying = pixels within ±4 px of the border at 20–80 % of the object height):

| object | CREStereo bleed / shrink / flying | FFS bleed / shrink / flying |
|---|---|---|
| tape, recorded | 0.02 px / 1.46 px / 11.2 % | 0.00 px / 1.55 px / 9.4 % |
| red cups B, C (3 captures) | 1.29–1.71 px / 0.28–0.47 px / 8–22 % | 1.29–1.61 px / 0.32–0.52 px / 14–19 % |

At this resolution the edges are a draw. The thin objects (remote, scissors) have
metrics dominated by noise, so they are not listed. Visually (`edges_sbs.png`), FFS
resolves the hollow inside of the cups and the step at the desk-mat edge, where
CREStereo smooths both into ramps.

Images are in each run's `depth_compare/` folder: `disp_sbs.png`, `depth_sbs.png`
(including an FFS − CRE ±20 mm map), `height_sbs.png` and `edges_sbs.png` (3× crop with
the SAM2 outline). `metrics.json` and `repeatability.json` are in
`outputs/grasp_runs/20261109_065731/depth_compare/`.

### What these numbers do not settle

* **Object heights against ground truth: see `docs/FFS_VS_CRESTEREO_TEST_REPORT.md`.**
  * Remote, 11 mm real: both networks are within 7 mm, and neither is consistently closer.
  * Table, taped at 212.3 mm: CREStereo −0.3 mm, FFS +2.1 mm.
  * The tape, the scissors handle and a red cup still need caliper values.
* **The body-frame table at the live pose is at z ≈ 0.250 m, against 0.224 m in the
  recorded run.** Both networks agree on this, so it is geometry or calibration, not
  depth. The live view (a door on the left, a different desk area) suggests the head or
  base pose differs from the one the hand-eye was validated at. The hand-eye should be
  re-checked before any grasp from this pose.
* Thin objects (< 15 mm) sit within a few disparity steps of the table at 0.6–0.7 m
  (one disparity pixel ≈ 15 mm of depth at 0.6 m and 21 mm at 0.7 m). Neither network separates them cleanly.

## Recommendation

Use FFS as the grasping depth backend, with CREStereo kept as the fallback.

* It is 6× faster (57 vs ~345 ms), so perception goes from about 3 Hz to about 15 Hz
  of depth.
* It is less noisy: 1.6 vs 2.1 mm frame-to-frame, and 3.3 vs 5.3 mm local table rms.
  Tall-object heights are equally or more repeatable.
* It marks unmatched pixels invalid instead of inventing depth, and it fits in VRAM
  next to GDINO + SAM2 (+0.9 GB).

Do not merge to `test` until the caliper check above has been done. Also confirm that
the research-only licence is acceptable for this project, or switch to the commercial
checkpoint.
