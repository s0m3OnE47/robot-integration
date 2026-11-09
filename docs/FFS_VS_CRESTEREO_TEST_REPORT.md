# Test report: Fast-FoundationStereo vs CREStereo (depth for grasping)

Branch `ffs-depth`, 2026-11-09. Author: Tara (stereo perception and calibration). No robot motion.

**Summary**

* **Speed:** FFS runs at **62.6 ms** mean inference and **67.4 ms** end to end per frame, against
  **387.3 / 393.9 ms** for CREStereo, over N = 33 timed frames each. That is 6.2× faster
  on inference. In the production path (FFS in its own process), end to end is **70.9 ms**.
* **Depth:** the two networks agree to **0–8 mm** at named points on objects, and **2.5–5.9 mm**
  median over whole frames.
* **Against ground truth:**
  * Table height against the taped 212.3 mm: CREStereo −0.3 mm, FFS +2.1 mm.
  * Remote height (11 mm real): both are within 7 mm, and neither is consistently closer.
    11 mm is about one disparity pixel at this range, so both are at the camera's resolution limit.
* **Repeatability:** on the thin scissors, FFS is clearly more repeatable across captures
  (sample sd 1.8 mm vs 5.7 mm over 5 captures).

## 1. Setup

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 3080, 10 GB, driver 595.99.02 |
| GPU state while timing | P2. SM clock 1935–1950 MHz (max 2100), memory clock 9251 MHz, power 192–301 W of a 340 W limit, 57–67 °C (sampled every 0.25 s with `nvidia-smi`) |
| GPU at idle before the run | P5, 435 MHz, 39 W, **29 % utilisation from other processes** (desktop, remote-desktop daemon, OpenBot). The GPU was not exclusive. |
| CPU | AMD Ryzen 7 5800X 8-Core |
| CREStereo | CREStereo-Pytorch, `crestereo_eth3d.pth`. `n_iter` 20, two-scale (1/2 resolution 320×200, then full resolution with flow init). fp32 (`mixed_precision=False`), `max_disp` 256, input 640×400 (no padding). Grounded-SAM-2/.venv: Python 3.10, torch 2.11.0+cu128 |
| FFS | Fast-FoundationStereo `23-36-37` (the most accurate of the released checkpoints). `valid_iters` 8, `max_disp` 192. `torch.autocast` fp16, `optimize_build_volume='pytorch1'`, `hiera` 0. Input 640×400 RGB padded to 640×416 (divisible by 32). Fast-FoundationStereo/.venv: Python 3.12, torch 2.6.0+cu124 |
| depth | both networks use the same `disparity_to_depth` (Q matrix from the rectified calibration, f = 300.98 px, B = 79.16 mm). FFS sets pixels whose match falls outside the right image to invalid |

## 2. Inference timing per algorithm

**Method.** Every algorithm ran on the same 11 rectified pairs (section 4) × 3 repeats,
giving **N = 33 timed frames per algorithm**. **3 warm-up frames** on the first pair came
first and are **excluded** from the statistics (they are listed below).

* *Inference only*: the network forward call(s), bracketed by `torch.cuda.synchronize()`.
  For CREStereo that is the sum of both scales. For the worker it is the worker's own
  synchronized forward, which also includes unpadding.
* *End-to-end*: wall time of `model.depth(left_bgr, right_bgr, params)`, from synchronize
  to synchronize. It covers colour conversion, upload, padding, inference, unpadding,
  download, invalid-pixel masking and `disparity_to_depth`.

All times are in ms per frame:

| engine | what is timed | N | mean | median | std | min | max |
|---|---|---|---|---|---|---|---|
| CREStereo | inference only | 33 | 387.3 | 386.8 | 7.4 | 374.0 | 402.4 |
| CREStereo | end-to-end | 33 | 393.9 | 393.7 | 7.4 | 379.6 | 408.4 |
| CREStereo | overhead = e2e − inference | 33 | 6.6 | 6.0 | 1.0 | 5.5 | 8.2 |
| FFS in-process | inference only | 33 | 62.6 | 62.5 | 0.8 | 60.8 | 64.3 |
| FFS in-process | end-to-end | 33 | 67.4 | 67.3 | 1.0 | 65.3 | 69.1 |
| FFS in-process | overhead = e2e − inference | 33 | 4.8 | 4.7 | 0.3 | 4.4 | 5.6 |
| FFS via worker (production) | inference only | 33 | 63.0 | 62.8 | 1.3 | 58.4 | 65.1 |
| FFS via worker (production) | end-to-end | 33 | 70.9 | 71.0 | 1.8 | 65.4 | 74.5 |
| FFS via worker (production) | overhead = e2e − inference | 33 | 8.0 | 7.9 | 1.2 | 6.4 | 10.4 |

Warm-up frames, excluded from the table:

- `crestereo`: e2e 785, 373, 413 ms; inference 777, 367, 407 ms
- `ffs`: e2e 1475, 71, 67 ms; inference 1418, 66, 63 ms
- `ffs-worker`: e2e 76, 72, 69 ms; inference 66, 64, 62 ms

The FFS warm-up frame (1.4 s) is Triton kernel compilation. The production worker does
this at start-up (5.1 s load including warm-up), so its first real frame is already fast.

Mean per capture (3 repeats each), to show that timing does not depend on scene content:

| run | CREStereo inference, mean of 3 | FFS in-process | FFS worker e2e |
|---|---|---|---|
| 20261105_020554 | 386.2 | 62.2 | 70.1 |
| 20261101_075536 | 392.8 | 62.5 | 69.1 |
| 20261109_065510 | 386.7 | 62.2 | 70.1 |
| 20261109_065539 | 390.4 | 62.3 | 71.9 |
| 20261109_065558 | 392.7 | 62.2 | 70.5 |
| 20261109_065617 | 385.5 | 62.7 | 72.0 |
| 20261109_065656 | 390.4 | 62.6 | 70.4 |
| 20261109_065714 | 380.6 | 63.1 | 72.0 |
| 20261109_065731 | 382.5 | 63.4 | 71.2 |
| 20261109_070119 | 385.1 | 62.4 | 71.5 |
| 20261109_070139 | 387.0 | 62.9 | 71.3 |

Comparison with earlier measurements: in this morning's comparison run, CREStereo
measured 341–352 ms without the extra synchronize brackets. Treat CREStereo as
**340–400 ms** depending on GPU load from other processes, and FFS as **57–63 ms**
inference. The ratio holds at about 6×.

Raw per-frame data: [`ffs_vs_crestereo_timing.csv`](ffs_vs_crestereo_timing.csv) (one row
per frame, warm-up rows marked `warmup_excluded`) and
[`ffs_vs_crestereo_timing.json`](ffs_vs_crestereo_timing.json) (settings, GPU samples, statistics).

## 3. Depth in mm

### How each number is obtained

* **Z at a named point** is the camera-frame depth (along the optical axis), in mm.
  * *Object point*: the most interior pixel of the SAM2 mask (maximum of the distance
    transform), with a 9×9 window intersected with the mask eroded by 1 px.
  * *Table patch*: a 15×15 window whose pixels are all 14–24 px from any mask, closest to
    the first object's point.
  * Each point gives the median, standard deviation and IQR over its window. Masks come
    from the left image, so both networks are compared on identical pixels.
* **Height above the table**: a plane is fitted in the camera frame (RANSAC, then a least-
  squares refit) to the ring of pixels 4–20 px around each mask. Heights are distances from
  that plane over the mask eroded by 3 px: the *median* is the bulk of the top surface, and
  *p95* is the highest 5 %. This needs no hand-eye.
* **Footprint L × W**: the 1st–99th percentile extent of the mask's 3D points, projected on
  that plane.
* **Table top z**: the pipeline's own body-frame fit (`table_guard.fit_table`, 2 cm voxels).
  It depends on the hand-eye `T_body_cam`.

### 3.1 Named points (camera-frame Z)

| run | point (u, v) | CRE Z median ± sd (IQR) | FFS Z median ± sd (IQR) | FFS − CRE |
|---|---|---|---|---|
| 20261105_020554 | remote control #1 (203, 293) | 506.8 ± 1.9 (3.3) | 506.5 ± 2.3 (4.0) | -0.2 |
| 20261105_020554 | tape #2 (343, 261) | 536.6 ± 11.2 (12.6) | 529.9 ± 8.6 (4.5) | -6.7 |
| 20261105_020554 | table patch 15x15 (203, 268) | 539.8 ± 4.4 (7.1) | 536.8 ± 4.6 (7.9) | -3.0 |
| 20261101_075536 | remote control #1 (253, 288) | 528.9 ± 1.9 (3.0) | 528.9 ± 2.2 (3.6) | 0.0 |
| 20261101_075536 | table patch 15x15 (228, 288) | 541.4 ± 2.0 (3.3) | 542.0 ± 2.9 (4.8) | 0.6 |
| 20261109_065510 | control #1 (628, 251) | 654.5 ± 2.0 (3.2) | 655.3 ± 2.1 (3.7) | 0.9 |
| 20261109_065510 | control #2 (309, 345) | 577.9 ± 2.7 (4.4) | 575.4 ± 3.1 (3.9) | -2.5 |
| 20261109_065510 | table patch 15x15 (628, 211) | 734.3 ± 4.2 (7.1) | 753.9 ± 2.4 (3.8) | 19.5 |
| 20261109_065539 | scissors #1 (491, 205) | 756.2 ± 4.0 (5.6) | 753.9 ± 4.5 (7.2) | -2.2 |
| 20261109_065539 | table patch 15x15 (491, 179) | 798.7 ± 8.8 (12.9) | 806.6 ± 9.8 (16.8) | 7.8 |
| 20261109_065558 | scissors #1 (491, 205) | 753.6 ± 3.9 (6.4) | 752.7 ± 4.2 (6.7) | -0.9 |
| 20261109_065558 | table patch 15x15 (498, 230) | 680.6 ± 6.8 (6.3) | 675.2 ± 9.5 (7.4) | -5.4 |
| 20261109_065617 | scissors #1 (491, 205) | 755.4 ± 4.0 (6.3) | 752.8 ± 4.9 (7.4) | -2.7 |
| 20261109_065617 | table patch 15x15 (498, 230) | 681.5 ± 6.2 (6.8) | 675.3 ± 10.1 (6.2) | -6.2 |
| 20261109_065656 | red flower #1 (451, 179) | 746.0 ± 1.7 (2.7) | 750.9 ± 4.8 (7.4) | 4.9 |
| 20261109_065656 | scissors #2 (491, 205) | 754.7 ± 4.7 (6.4) | 752.2 ± 5.1 (7.3) | -2.5 |
| 20261109_065656 | red flower #3 (504, 239) | 671.7 ± 2.6 (4.6) | 668.6 ± 2.4 (4.1) | -3.1 |
| 20261109_065656 | red flower #4 (469, 240) | 668.1 ± 2.6 (4.1) | 671.5 ± 2.0 (3.3) | 3.4 |
| 20261109_065656 | red flower #5 (414, 133) | 831.2 ± 4.3 (7.3) | 825.5 ± 1.4 (2.3) | -5.7 |
| 20261109_065656 | table patch 15x15 (443, 148) | 815.1 ± 4.2 (6.0) | 811.9 ± 4.3 (7.0) | -3.2 |
| 20261109_065714 | red flower #1 (451, 179) | 747.6 ± 1.7 (2.9) | 747.0 ± 4.1 (5.4) | -0.6 |
| 20261109_065714 | red flower #2 (414, 133) | 826.9 ± 4.1 (6.6) | 824.2 ± 1.2 (2.1) | -2.7 |
| 20261109_065714 | scissors #3 (491, 205) | 754.7 ± 4.9 (6.4) | 752.6 ± 4.4 (6.6) | -2.1 |
| 20261109_065714 | red flower #4 (504, 239) | 669.5 ± 2.8 (4.9) | 664.8 ± 2.1 (3.5) | -4.6 |
| 20261109_065714 | red flower #5 (469, 240) | 668.1 ± 2.4 (4.0) | 673.2 ± 2.0 (3.2) | 5.1 |
| 20261109_065714 | table patch 15x15 (443, 148) | 811.0 ± 6.1 (9.6) | 811.5 ± 5.3 (8.3) | 0.5 |
| 20261109_065731 | red flower #1 (451, 179) | 748.4 ± 1.6 (2.7) | 749.1 ± 3.3 (4.9) | 0.7 |
| 20261109_065731 | scissors #2 (491, 205) | 754.4 ± 4.2 (6.5) | 753.2 ± 4.7 (7.3) | -1.1 |
| 20261109_065731 | red flower #3 (469, 240) | 673.4 ± 2.5 (4.2) | 672.9 ± 1.6 (2.3) | -0.5 |
| 20261109_065731 | red flower #4 (414, 133) | 822.8 ± 2.0 (3.1) | 824.4 ± 1.2 (1.9) | 1.6 |
| 20261109_065731 | red flower #5 (504, 239) | 671.1 ± 3.0 (5.1) | 666.2 ± 2.2 (3.6) | -4.9 |
| 20261109_065731 | table patch 15x15 (444, 148) | 812.6 ± 4.8 (7.7) | 810.1 ± 4.7 (7.5) | -2.4 |
| 20261109_070119 | scissors #1 (491, 205) | 752.5 ± 4.1 (6.0) | 752.5 ± 5.4 (8.2) | 0.0 |
| 20261109_070119 | red flower #2 (451, 179) | 746.6 ± 1.9 (3.2) | 746.6 ± 3.4 (5.9) | 0.0 |
| 20261109_070119 | red flower #3 (414, 133) | 825.6 ± 2.5 (4.1) | 825.1 ± 1.3 (2.0) | -0.4 |
| 20261109_070119 | red flower #4 (504, 239) | 670.6 ± 3.0 (5.0) | 668.3 ± 2.1 (3.3) | -2.3 |
| 20261109_070119 | red flower #5 (468, 239) | 672.2 ± 2.8 (4.7) | 674.1 ± 1.7 (2.8) | 2.0 |
| 20261109_070119 | table patch 15x15 (491, 179) | 804.4 ± 11.6 (17.4) | 807.4 ± 11.4 (15.5) | 3.0 |
| 20261109_070139 | red flower #1 (451, 179) | 752.1 ± 2.0 (3.5) | 749.1 ± 3.8 (5.9) | -3.0 |
| 20261109_070139 | scissors #2 (491, 205) | 751.6 ± 10.5 (4.3) | 752.7 ± 4.7 (7.4) | 1.1 |
| 20261109_070139 | red flower #3 (414, 133) | 826.7 ± 2.4 (4.0) | 827.5 ± 1.1 (1.7) | 0.9 |
| 20261109_070139 | red flower #4 (504, 239) | 672.2 ± 2.4 (4.1) | 664.4 ± 2.0 (3.1) | -7.9 |
| 20261109_070139 | red flower #5 (468, 239) | 671.4 ± 2.6 (4.2) | 671.4 ± 1.6 (2.7) | -0.0 |
| 20261109_070139 | table patch 15x15 (444, 148) | 813.4 ± 4.1 (6.7) | 807.9 ± 5.2 (8.6) | -5.5 |

### 3.2 Object heights above the local table and footprints (mm)

| run | object (body xy, m) | CRE top median / p95 | FFS top median / p95 | CRE L × W | FFS L × W | FFS − CRE depth on mask |
|---|---|---|---|---|---|---|
| 20261105_020554 | remote control #1 (0.27, 0.17) | 7.1 / 10.4 | 4.4 / 5.5 | 127 × 38 | 127 × 39 | -0.8 |
| 20261105_020554 | tape #2 (0.28, -0.02) | 35.7 / 53.0 | 33.1 / 51.9 | 94 × 96 | 91 × 95 | 0.1 |
| 20261101_075536 | remote control #1 (0.30, 0.14) | 8.2 / 18.2 | 12.7 / 15.5 | 125 × 39 | 129 × 38 | 0.2 |
| 20261109_065510 | control #1 (0.39, -0.61) | 29.3 / 37.2 | 37.0 / 49.0 | 158 × 123 | 167 × 122 | 0.5 |
| 20261109_065510 | control #2 (0.22, 0.09) | 3.5 / 5.6 | 7.0 / 11.0 | 154 × 39 | 155 × 31 | -1.6 |
| 20261109_065539 | scissors #1 (0.51, -0.40) | -31.5 / -28.0 | 11.4 / 13.0 | 195 × 62 | 202 × 62 | -2.7 |
| 20261109_065558 | scissors #1 (0.51, -0.40) | -29.5 / -25.9 | 7.9 / 9.3 | 194 × 62 | 198 × 61 | -2.7 |
| 20261109_065617 | scissors #1 (0.51, -0.40) | 2.9 / 3.6 | 9.3 / 11.2 | 194 × 62 | 200 × 61 | -2.7 |
| 20261109_065656 | red flower #1 (0.58, -0.32) | 52.6 / 61.2 | 50.8 / 65.7 | 114 × 91 | 139 × 93 | 3.0 |
| 20261109_065656 | scissors #2 (0.51, -0.40) | 4.8 / 7.7 | 12.5 / 14.6 | 196 × 64 | 197 × 65 | -0.5 |
| 20261109_065656 | red flower #3 (0.42, -0.40) | 37.4 / 40.1 | 41.5 / 46.6 | 95 × 74 | 117 × 77 | -0.8 |
| 20261109_065656 | red flower #4 (0.42, -0.32) | 42.0 / 44.3 | 39.7 / 45.3 | 80 × 75 | 84 × 79 | 2.6 |
| 20261109_065656 | red flower #5 (0.74, -0.26) | 5.2 / 7.7 | 6.1 / 13.8 | 143 × 87 | 112 × 80 | -4.8 |
| 20261109_065714 | red flower #1 (0.58, -0.32) | 46.6 / 55.8 | 52.9 / 65.4 | 100 × 95 | 132 × 94 | 0.5 |
| 20261109_065714 | red flower #2 (0.74, -0.25) | 16.4 / 19.4 | 6.8 / 15.4 | 97 × 87 | 104 × 79 | -2.8 |
| 20261109_065714 | scissors #3 (0.51, -0.40) | 1.3 / 3.1 | 10.1 / 12.1 | 194 × 62 | 195 × 63 | -2.6 |
| 20261109_065714 | red flower #4 (0.42, -0.40) | 41.1 / 42.9 | 43.8 / 48.1 | 100 × 74 | 114 × 76 | -3.2 |
| 20261109_065714 | red flower #5 (0.42, -0.32) | 44.0 / 45.4 | 38.2 / 45.2 | 78 × 76 | 88 × 79 | 2.6 |
| 20261109_065731 | red flower #1 (0.58, -0.32) | 51.4 / 61.3 | 48.1 / 60.9 | 104 × 94 | 125 × 92 | 1.7 |
| 20261109_065731 | scissors #2 (0.51, -0.40) | 1.6 / 2.8 | 7.2 / 9.6 | 195 × 62 | 197 × 61 | -2.1 |
| 20261109_065731 | red flower #3 (0.42, -0.32) | 36.1 / 41.5 | 36.1 / 43.6 | 77 × 75 | 82 × 79 | -0.5 |
| 20261109_065731 | red flower #4 (0.73, -0.25) | 9.1 / 14.3 | 6.4 / 15.2 | 102 × 86 | 106 × 79 | 0.5 |
| 20261109_065731 | red flower #5 (0.42, -0.40) | 36.0 / 38.4 | 41.2 / 44.8 | 102 × 73 | 113 × 75 | -4.1 |
| 20261109_070119 | scissors #1 (0.51, -0.40) | 8.1 / 9.8 | 9.7 / 12.6 | 193 × 63 | 198 × 65 | -0.4 |
| 20261109_070119 | red flower #2 (0.58, -0.32) | 53.7 / 63.0 | 53.8 / 65.1 | 111 × 96 | 132 × 91 | 0.5 |
| 20261109_070119 | red flower #3 (0.73, -0.26) | 7.4 / 12.7 | 5.7 / 13.5 | 107 × 87 | 104 × 79 | -1.5 |
| 20261109_070119 | red flower #4 (0.42, -0.40) | 37.1 / 40.7 | 40.5 / 45.2 | 101 × 74 | 113 × 75 | -2.4 |
| 20261109_070119 | red flower #5 (0.42, -0.32) | 38.2 / 41.8 | 36.1 / 44.6 | 77 × 75 | 81 × 81 | 1.2 |
| 20261109_070139 | red flower #1 (0.58, -0.32) | 55.3 / 65.4 | 53.5 / 65.9 | 120 × 91 | 125 × 94 | -1.6 |
| 20261109_070139 | scissors #2 (0.51, -0.40) | 10.4 / 16.6 | 9.5 / 11.3 | 190 × 61 | 195 × 64 | -5.5 |
| 20261109_070139 | red flower #3 (0.73, -0.25) | 8.2 / 14.2 | 3.8 / 12.9 | 94 × 86 | 106 × 76 | -0.0 |
| 20261109_070139 | red flower #4 (0.42, -0.40) | 44.9 / 52.1 | 40.4 / 44.8 | 103 × 73 | 106 × 77 | -5.6 |
| 20261109_070139 | red flower #5 (0.42, -0.32) | 42.6 / 48.2 | 36.7 / 44.9 | 79 × 76 | 81 × 78 | -0.1 |

### 3.3 Table plane

| run | CRE pipeline fit top z / rms | FFS pipeline fit top z / rms | CRE / FFS local pixel-plane rms | CRE / FFS support-ring rms (median) | FFS − CRE on table patch |
|---|---|---|---|---|---|
| 20261105_020554 | 224.1 mm / 10.8 | 223.4 mm / 10.9 | 5.2 / 3.3 | 0.8 / 0.8 | -2.9 |
| 20261101_075536 | 212.0 mm / 14.7 | 214.4 mm / 13.4 | 6.4 / 5.3 | 1.7 / 1.9 | 0.8 |
| 20261109_065510 | 246.6 mm / 16.8 | 250.0 mm / 15.9 | 7.4 / 8.7 | 1.8 / 3.0 | 19.3 |
| 20261109_065539 | — | 250.4 mm / 16.7 | — / — | 3.0 / 2.7 | 4.9 |
| 20261109_065558 | — | 250.1 mm / 16.8 | — / — | 3.6 / 2.0 | -5.3 |
| 20261109_065617 | 229.0 mm / 16.9 | 250.3 mm / 16.8 | — / — | 2.6 / 2.1 | -6.3 |
| 20261109_065656 | — | 250.1 mm / 16.5 | — / — | 2.1 / 1.9 | -5.0 |
| 20261109_065714 | 251.7 mm / 16.5 | 250.2 mm / 16.6 | — / — | 2.2 / 1.9 | 0.2 |
| 20261109_065731 | — | 250.7 mm / 16.1 | — / — | 1.7 / 1.6 | -3.5 |
| 20261109_070119 | 230.0 mm / 16.9 | — | — / — | 2.0 / 2.2 | 1.9 |
| 20261109_070139 | — | 229.0 mm / 16.8 | — / — | 3.0 / 2.0 | -6.8 |

Body-frame table fits are blank where no plane fell within ±30 mm of the configured
224 mm. On the live captures the camera sees the desk at about 250 mm (section 5).

### 3.4 Against ground truth

| quantity | reference | CREStereo | error | FFS | error | status |
|---|---|---|---|---|---|---|
| table top, run 20261101_075536 | 212.3 mm, taped by the user (`docs/TABLE_AND_CALIBRATION.md:39`) | 212.0 mm | **−0.3 mm** | 214.4 mm | **+2.1 mm** | compared against a reference. Uses the current hand-eye; the taped value and the capture are from 2026-11-01 |
| remote height, 20261105_020554, median / p95 | 11 mm (user, via Bunty) | 7.1 / 10.4 mm | −3.9 / −0.6 mm | 4.4 / 5.5 mm | −6.6 / −5.5 mm | compared against a reference |
| remote height, 20261101_075536 (on a box lid), median / p95 | 11 mm, *if it is the same remote* | 8.2 / 18.2 mm | −2.8 / +7.2 mm | 12.7 / 15.5 mm | +1.7 / +4.5 mm | compared, assuming it is the same remote |
| remote footprint, 020554 | 114 × 34 mm | 127 × 38 mm | +13 / +4 mm | 127 × 39 mm | +13 / +5 mm | compared. The error is the same for both networks, so it is the SAM2 mask (about 2–4 px of bleed per side at 1.7 mm/px), not depth |
| remote footprint, 075536 | 114 × 34 mm | 125 × 40 mm | +11 / +6 mm | 129 × 39 mm | +15 / +5 mm | as above |
| tape top, 020554, median | 35 mm, **unconfirmed** | 35.7 mm | +0.7 mm | 33.1 mm | −1.9 mm | not validated: the reference itself is unconfirmed. The p95 values (53 / 52 mm) include the rim and edge pixels, so the median is the top-surface estimate |
| table top, 20261105_020554 | none | 224.1 mm | — | 223.4 mm | — | **cannot be validated**: the configured 224.0 mm (`config/static_scene.yaml:20`) is CREStereo's own fit of this run, so comparing against it would be circular |

**What the ground truth says.**

* **Remote:** averaged over the two captures, CREStereo's absolute error is 3.4 mm (median)
  and 3.9 mm (p95). FFS's is 4.2 mm and 5.0 mm. That difference is smaller than the
  single-frame spread.
  * One disparity pixel at Z = 0.51–0.53 m is Z²/(f·B) = **10.8–11.7 mm** of depth, so an
    11 mm remote is about one pixel of disparity above the table.
  * Both networks resolve it only by sub-pixel interpolation. Neither should be trusted
    for an object's height when it is under about 15 mm at this range.
* **Table:** both networks land within 2.1 mm of the taped height. The pipeline's table
  is accurate with either.

### 3.5 Repeatability (no reference needed)

Taken from section 3.2 over the live captures of the unchanged scene. This excludes the
3 scissors-only runs, where the unmasked red cups could enter the support ring.
Runs: 065656, 065714, 065731, 070119, 070139. The sd is the sample sd (n − 1).

| object | CREStereo top p95, mean ± sd (n) | FFS top p95, mean ± sd (n) |
|---|---|---|
| scissors | 8.0 ± 5.7 mm (5) | 12.0 ± 1.8 mm (5) |
| red cup at (0.42, −0.40) | 42.9 ± 5.4 mm (5) | 45.9 ± 1.4 mm (5) |
| red cup at (0.42, −0.32) | 44.2 ± 2.8 mm (5) | 44.7 ± 0.7 mm (5) |
| red cup at (0.58, −0.32) | 61.4 ± 3.5 mm (5) | 64.6 ± 2.1 mm (5) |

Per-pixel frame-to-frame depth sd over three identical captures (from `docs/FFS_DEPTH.md`):
CREStereo 2.10 mm, FFS 1.61 mm (median, pixels nearer than 0.9 m).

## 4. Captures

| run | kind | captured with | objects (SAM2) | images |
|---|---|---|---|---|
| 20261105_020554 | recorded | crestereo | remote control, tape | `outputs/grasp_runs/20261105_020554/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261101_075536 | recorded | crestereo | remote control | `outputs/grasp_runs/20261101_075536/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_065510 | live | ffs | control, control | `outputs/grasp_runs/20261109_065510/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_065539 | live | ffs | scissors | `outputs/grasp_runs/20261109_065539/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_065558 | live | ffs | scissors | `outputs/grasp_runs/20261109_065558/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_065617 | live | ffs | scissors | `outputs/grasp_runs/20261109_065617/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_065656 | live | ffs | red flower, scissors, red flower, red flower, red flower | `outputs/grasp_runs/20261109_065656/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_065714 | live | ffs | red flower, red flower, scissors, red flower, red flower | `outputs/grasp_runs/20261109_065714/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_065731 | live | ffs | red flower, scissors, red flower, red flower, red flower | `outputs/grasp_runs/20261109_065731/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_070119 | live | ffs | scissors, red flower, red flower, red flower, red flower | `outputs/grasp_runs/20261109_070119/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |
| 20261109_070139 | live | crestereo | red flower, scissors, red flower, red flower, red flower | `outputs/grasp_runs/20261109_070139/left.png`, `right.png`, `sam2/overlay.png`, `depth_compare/` |

* **Recorded:** 2 captures. 20261105_020554 has the remote and the tape;
  20261101_075536 has the remote on a box and the only taped table height.
* **Live:** 9 captures over UDP from the Jetson at 192.168.50.168, at 2026-11-09
  06:55–07:01 IST. The stream was already up; nothing was restarted. The scene had
  changed: there was no remote or tape on the desk, but lotus-shaped cups and scissors.
* Every capture's side-by-side images are in `depth_compare/`: `disp_sbs.png`,
  `depth_sbs.png`, `height_sbs.png` and `edges_sbs.png`. The two recorded-only runs above
  have the depth maps but not the images; regenerate them with `scripts/compare_depth.py`.

## 5. Caveats

* **The live head pose is not the calibrated one.** The desk appears at about 250 mm in the
  body frame, against 212–224 mm in the recorded runs, and both networks agree. Body-frame
  numbers on the live captures are therefore not meaningful. All live heights use the
  local camera-frame plane instead.
* **Some table patches are invalid.** On 20261109_065510 the automatically chosen patch
  (u 628) sits on the keyboard/edge region, not the desk. Its 19.5 mm FFS − CRE difference
  is a background artefact, not a table error.
* **Some cup heights are biased by occlusion.** The cup at (0.73, −0.25) is partly hidden
  and its mask covers mostly the rim, so its height (6–19 mm) is not a cup height.
* **Ground truth needed to close this report:**
  * a caliper or ruler height for the tape, the scissors handle and one red cup;
  * confirmation that the remote in 20261101_075536 is the 11 mm one;
  * a taped table height for the current desk and pose.

## 6. How to regenerate

```bash
cd ~/Projects/Work/robot-integration
python3 scripts/bench_depth.py --all          # timing in each venv + GPU sampling + depth report
# writes docs/ffs_vs_crestereo_timing.{json,csv}, docs/ffs_vs_crestereo_depth.json,
# and <run>/depth_compare/{crestereo,ffs}_depth.npy
python3 scripts/bench_depth.py --all --runs 20261105_020554 <new run ids>   # other captures
```

New live captures: `Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "..." --jetson 192.168.50.168 --no-cgn`
(add `--depth-backend crestereo` for CREStereo). Setup is in `docs/FFS_DEPTH.md`.
