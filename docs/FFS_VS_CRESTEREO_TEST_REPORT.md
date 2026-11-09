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
* **Per detected object (section 3.6):** the median camera-frame depth inside each SAM2 mask
  differs between the networks by 1.4 mm median and at most 7.4 mm over 33 objects. Every
  mask is 100 % valid for both.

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

### 3.6 Depth inside each detected object's mask

There is one row per object detected by GroundingDINO and segmented by SAM2, and per
algorithm: 33 objects in 11 captures, 66 rows. Machine-readable copy:
[`ffs_vs_crestereo_masks.csv`](ffs_vs_crestereo_masks.csv), also under `captures[*].masks`
in `ffs_vs_crestereo_depth.json`. Regenerate with
`python3 scripts/bench_depth.py --analyse` and then `--masks-md`.

**Method**

* **Mask:** the SAM2 region in `sam2/segmap.npy`, with segmap ID *i* = detection *i*. The
  label and score are GroundingDINO's. Where two SAM2 masks overlap, the later one keeps the
  pixel; the CSV gives the raw SAM2 count (`mask_px_sam2`) and the segmap count used
  (`mask_px`). They are equal except for one red cup in each of the five 5-object captures (the cup touching its neighbour at about pixel u 469–504, v 239), which loses 2–7 pixels to the overlap.
* **Eroded mask:** a 2 px erosion (5×5 box), which drops the border pixels where depth
  mixes object and background. The full mask is reported as well.
  * Note that section 3.2 used a 3 px erosion (7×7 box) for its heights, so heights here
    can differ from it by a few tenths of a mm.
* **Invalid pixels** (depth ≤ 0 or non-finite) are excluded from every statistic, and the
  valid fraction is reported. Every mask here is **100 % valid for both algorithms**: FFS's
  invalid left-edge strip (pixels with no match in the right image) touches none of the
  detected objects. CREStereo marks nothing invalid.
* **Z** is camera-frame depth along the optical axis, in mm, as each algorithm computed it.
  * It is **measured, not compared with any reference**. No object distance from the camera
    was measured independently.
  * The spread inside a mask is mostly real geometry, not noise: the camera looks down at
    about 56°, so a 127 mm remote spans about 20 mm of Z, and the 95 mm tape ring about 70 mm.
* **Centroid:** the per-axis median of the valid eroded mask's 3D points, in the camera frame.
  It is mapped to the body frame (`openarm_body_link0`) with `T_body_cam` from
  `pipeline/calib/hand_eye.yaml`.
  * The body frame is valid only for the two recorded captures, at the calibrated pose; the
    hand-eye was validated to 7.7 mm.
  * For the live captures, body coordinates are listed but marked not valid, because the
    head pose differs (section 5).
* **Height above the support plane:** distance to the RANSAC plane of the ring 4–20 px
  around the mask, over the valid eroded mask. Median and p95 are given.
* **FFS − CRE median Z:** the difference of the two eroded-mask medians. The CSV also has the
  per-pixel median difference.

**Result:** over the 33 objects, |FFS − CRE| of the median depth inside the mask is
**1.4 mm median and 7.4 mm at most**.

| run | object (score, mask px) | algo | valid % | eroded mask Z: median / mean ± std (p5–p95) | full mask Z: median / mean ± std (min–max) | height above support median / p95 | FFS − CRE median Z |
|---|---|---|---|---|---|---|---|
| 20261105_020554 | remote control #1 (0.66, 1819) | CRE | 100 | 511.0 / 511.2 ± 5.5 (502.9–520.8) | 511.0 / 511.5 ± 6.2 (500.7–529.8) | 7.0 / 10.6 | -0.4 |
| 20261105_020554 | remote control #1 (0.66, 1819) | FFS | 100 | 510.6 / 510.7 ± 5.9 (501.3–520.6) | 510.6 / 511.0 ± 6.9 (497.9–526.9) | 4.3 / 5.5 | -0.4 |
| 20261105_020554 | tape #2 (0.59, 2191) | CRE | 100 | 499.1 / 505.4 ± 25.8 (472.6–543.5) | 504.6 / 508.0 ± 24.3 (470.4–558.1) | 39.0 / 53.8 | -0.5 |
| 20261105_020554 | tape #2 (0.59, 2191) | FFS | 100 | 498.5 / 503.5 ± 21.7 (475.9–539.5) | 505.3 / 507.7 ± 23.0 (474.0–566.0) | 35.7 / 52.5 | -0.5 |
| 20261101_075536 | remote control #1 (0.76, 1689) | CRE | 100 | 535.8 / 537.4 ± 14.7 (518.3–562.3) | 536.0 / 538.1 ± 15.6 (517.6–577.7) | 8.2 / 18.4 | 0.9 |
| 20261101_075536 | remote control #1 (0.76, 1689) | FFS | 100 | 536.7 / 537.2 ± 15.9 (514.8–562.7) | 537.2 / 537.8 ± 16.7 (514.2–569.4) | 12.6 / 15.5 | 0.9 |
| 20261109_065510 | control #1 (0.36, 3496) | CRE | 100 | 659.0 / 657.9 ± 11.2 (638.9–674.4) | 659.4 / 658.7 ± 13.5 (631.0–715.6) | 29.3 / 37.3 | 0.4 |
| 20261109_065510 | control #1 (0.36, 3496) | FFS | 100 | 659.4 / 658.3 ± 10.3 (640.3–672.7) | 659.8 / 659.4 ± 14.5 (635.2–748.7) | 36.9 / 49.5 | 0.4 |
| 20261109_065510 | control #2 (0.40, 1158) | CRE | 100 | 583.9 / 584.4 ± 5.7 (575.5–593.9) | 585.1 / 586.0 ± 9.3 (571.8–731.3) | 3.6 / 5.8 | -1.6 |
| 20261109_065510 | control #2 (0.40, 1158) | FFS | 100 | 582.2 / 583.0 ± 6.9 (572.5–595.7) | 583.6 / 585.2 ± 20.5 (568.4–1194.2) | 6.6 / 11.2 | -1.6 |
| 20261109_065539 | scissors #1 (0.65, 1040) | CRE | 100 | 752.2 / 753.6 ± 7.3 (744.1–766.7) | 750.5 / 752.4 ± 9.1 (730.8–779.4) | -31.9 / -27.6 | -2.3 |
| 20261109_065539 | scissors #1 (0.65, 1040) | FFS | 100 | 749.9 / 750.9 ± 8.2 (739.9–765.4) | 747.9 / 749.5 ± 10.4 (730.2–789.5) | 11.2 / 13.4 | -2.3 |
| 20261109_065558 | scissors #1 (0.66, 1034) | CRE | 100 | 750.5 / 752.2 ± 6.7 (743.4–764.4) | 749.3 / 751.4 ± 8.7 (731.3–779.0) | -30.0 / -25.6 | -1.5 |
| 20261109_065558 | scissors #1 (0.66, 1034) | FFS | 100 | 749.0 / 750.1 ± 7.3 (740.3–762.9) | 747.2 / 748.6 ± 9.4 (730.6–782.1) | 7.8 / 10.1 | -1.5 |
| 20261109_065617 | scissors #1 (0.62, 1029) | CRE | 100 | 751.1 / 752.7 ± 7.4 (743.2–765.8) | 749.3 / 751.5 ± 9.2 (734.0–776.5) | 2.8 / 3.6 | -2.2 |
| 20261109_065617 | scissors #1 (0.62, 1029) | FFS | 100 | 748.9 / 750.3 ± 8.7 (739.3–766.2) | 746.7 / 748.6 ± 10.6 (728.2–780.7) | 9.4 / 11.2 | -2.2 |
| 20261109_065656 | red flower #1 (0.58, 1170) | CRE | 100 | 748.2 / 749.1 ± 6.0 (741.9–758.9) | 750.1 / 754.7 ± 16.1 (741.5–849.1) | 52.3 / 61.8 | 2.8 |
| 20261109_065656 | red flower #1 (0.58, 1170) | FFS | 100 | 751.0 / 752.2 ± 6.9 (743.0–764.8) | 752.8 / 758.1 ± 18.8 (739.8–859.6) | 50.5 / 67.3 | 2.8 |
| 20261109_065656 | scissors #2 (0.70, 1025) | CRE | 100 | 751.0 / 753.1 ± 8.3 (743.1–767.9) | 749.0 / 751.6 ± 10.5 (731.4–782.6) | 4.7 / 7.9 | -0.0 |
| 20261109_065656 | scissors #2 (0.70, 1025) | FFS | 100 | 750.9 / 751.9 ± 7.8 (740.7–766.6) | 749.4 / 751.1 ± 9.8 (733.0–794.2) | 12.2 / 14.8 | -0.0 |
| 20261109_065656 | red flower #3 (0.38, 1060) | CRE | 100 | 671.4 / 671.3 ± 6.7 (661.2–681.8) | 672.7 / 673.5 ± 9.7 (659.9–735.2) | 37.5 / 40.3 | -3.2 |
| 20261109_065656 | red flower #3 (0.38, 1060) | FFS | 100 | 668.3 / 669.5 ± 7.2 (660.4–681.8) | 669.5 / 673.2 ± 14.4 (658.4–739.5) | 41.5 / 47.2 | -3.2 |
| 20261109_065656 | red flower #4 (0.43, 1045) | CRE | 100 | 668.9 / 669.6 ± 7.2 (659.5–682.6) | 670.1 / 671.6 ± 9.9 (658.0–730.0) | 42.0 / 44.4 | 3.3 |
| 20261109_065656 | red flower #4 (0.43, 1045) | FFS | 100 | 672.2 / 672.1 ± 6.0 (663.2–682.0) | 672.9 / 674.1 ± 11.1 (661.1–741.1) | 39.8 / 45.7 | 3.3 |
| 20261109_065656 | red flower #5 (0.54, 872) | CRE | 100 | 833.5 / 836.0 ± 10.4 (824.0–857.8) | 837.5 / 842.2 ± 20.9 (823.0–1049.2) | 5.0 / 8.2 | -4.2 |
| 20261109_065656 | red flower #5 (0.54, 872) | FFS | 100 | 829.3 / 830.7 ± 5.7 (824.4–843.5) | 831.4 / 837.0 ± 15.4 (823.8–923.0) | 5.6 / 13.9 | -4.2 |
| 20261109_065714 | red flower #1 (0.58, 1167) | CRE | 100 | 748.9 / 749.9 ± 5.3 (743.3–758.5) | 750.9 / 754.3 ± 13.2 (742.9–840.1) | 46.5 / 56.4 | 0.0 |
| 20261109_065714 | red flower #1 (0.58, 1167) | FFS | 100 | 749.0 / 750.5 ± 7.0 (741.3–762.6) | 751.4 / 756.1 ± 17.5 (737.7–852.5) | 52.7 / 67.2 | 0.0 |
| 20261109_065714 | red flower #2 (0.55, 867) | CRE | 100 | 830.7 / 832.6 ± 9.9 (820.8–852.7) | 835.3 / 838.0 ± 14.1 (820.1–910.2) | 16.3 / 19.9 | -2.7 |
| 20261109_065714 | red flower #2 (0.55, 867) | FFS | 100 | 828.0 / 829.4 ± 5.7 (823.1–842.0) | 830.1 / 835.5 ± 14.3 (822.5–911.4) | 6.6 / 15.5 | -2.7 |
| 20261109_065714 | scissors #3 (0.66, 1035) | CRE | 100 | 751.7 / 753.8 ± 7.8 (744.5–768.0) | 750.0 / 752.8 ± 9.2 (739.1–781.4) | 1.4 / 3.2 | -1.2 |
| 20261109_065714 | scissors #3 (0.66, 1035) | FFS | 100 | 750.5 / 751.2 ± 7.4 (740.9–765.0) | 748.7 / 750.3 ± 9.2 (734.7–786.5) | 9.8 / 12.5 | -1.2 |
| 20261109_065714 | red flower #4 (0.39, 1060) | CRE | 100 | 669.7 / 670.2 ± 7.1 (660.5–682.4) | 671.5 / 672.9 ± 11.2 (659.1–741.1) | 41.1 / 43.0 | -4.9 |
| 20261109_065714 | red flower #4 (0.39, 1060) | FFS | 100 | 664.8 / 666.6 ± 6.8 (658.8–679.1) | 666.0 / 670.3 ± 14.3 (656.8–739.0) | 43.6 / 48.3 | -4.9 |
| 20261109_065714 | red flower #5 (0.45, 1048) | CRE | 100 | 668.3 / 669.6 ± 6.9 (661.0–682.4) | 669.9 / 672.1 ± 10.2 (659.9–735.7) | 44.0 / 45.5 | 5.3 |
| 20261109_065714 | red flower #5 (0.45, 1048) | FFS | 100 | 673.6 / 673.0 ± 6.1 (663.6–682.2) | 674.3 / 675.0 ± 11.3 (661.8–740.2) | 38.2 / 45.5 | 5.3 |
| 20261109_065731 | red flower #1 (0.58, 1160) | CRE | 100 | 750.2 / 750.5 ± 5.7 (743.4–758.5) | 751.7 / 755.4 ± 14.9 (740.0–844.6) | 51.3 / 61.9 | 1.0 |
| 20261109_065731 | red flower #1 (0.58, 1160) | FFS | 100 | 751.2 / 752.2 ± 7.0 (742.0–763.2) | 753.2 / 757.4 ± 16.6 (739.7–845.5) | 47.9 / 62.9 | 1.0 |
| 20261109_065731 | scissors #2 (0.65, 1035) | CRE | 100 | 751.8 / 753.3 ± 6.9 (744.4–765.6) | 750.5 / 752.3 ± 8.8 (735.6–778.0) | 1.6 / 3.3 | -1.4 |
| 20261109_065731 | scissors #2 (0.65, 1035) | FFS | 100 | 750.4 / 751.1 ± 7.7 (740.1–764.7) | 748.5 / 749.9 ± 9.6 (732.2–782.8) | 7.0 / 9.8 | -1.4 |
| 20261109_065731 | red flower #3 (0.43, 1040) | CRE | 100 | 673.0 / 673.1 ± 6.7 (663.0–684.2) | 674.2 / 675.0 ± 9.2 (661.0–732.2) | 36.3 / 42.0 | 0.2 |
| 20261109_065731 | red flower #3 (0.43, 1040) | FFS | 100 | 673.2 / 672.7 ± 5.5 (663.5–681.1) | 673.9 / 674.5 ± 10.3 (660.7–738.4) | 36.2 / 44.1 | 0.2 |
| 20261109_065731 | red flower #4 (0.56, 867) | CRE | 100 | 826.9 / 829.5 ± 8.9 (820.1–849.7) | 831.5 / 836.2 ± 15.4 (819.0–938.2) | 8.5 / 14.2 | 1.3 |
| 20261109_065731 | red flower #4 (0.56, 867) | FFS | 100 | 828.1 / 829.7 ± 6.1 (823.2–843.6) | 830.1 / 835.8 ± 14.4 (822.2–918.0) | 6.1 / 15.2 | 1.3 |
| 20261109_065731 | red flower #5 (0.38, 1068) | CRE | 100 | 671.2 / 671.7 ± 7.3 (661.8–683.8) | 672.8 / 674.2 ± 10.6 (660.8–738.5) | 36.0 / 38.7 | -5.0 |
| 20261109_065731 | red flower #5 (0.38, 1068) | FFS | 100 | 666.2 / 667.5 ± 6.9 (658.5–679.9) | 667.5 / 670.9 ± 13.6 (657.3–737.7) | 41.1 / 44.9 | -5.0 |
| 20261109_070119 | scissors #1 (0.72, 1041) | CRE | 100 | 749.8 / 751.5 ± 6.7 (742.7–764.2) | 749.0 / 751.2 ± 8.5 (734.2–780.8) | 7.9 / 10.0 | 0.9 |
| 20261109_070119 | scissors #1 (0.72, 1041) | FFS | 100 | 750.7 / 751.6 ± 8.1 (741.2–767.1) | 748.5 / 750.6 ± 10.1 (732.9–792.0) | 9.6 / 12.7 | 0.9 |
| 20261109_070119 | red flower #2 (0.57, 1164) | CRE | 100 | 748.5 / 749.0 ± 6.1 (741.4–757.7) | 750.3 / 754.4 ± 15.8 (740.9–847.6) | 53.6 / 63.8 | -0.8 |
| 20261109_070119 | red flower #2 (0.57, 1164) | FFS | 100 | 747.7 / 749.5 ± 7.3 (741.0–762.4) | 750.0 / 755.9 ± 18.8 (739.8–850.3) | 53.5 / 66.5 | -0.8 |
| 20261109_070119 | red flower #3 (0.54, 867) | CRE | 100 | 829.1 / 832.1 ± 9.9 (822.5–856.4) | 833.2 / 838.4 ± 16.6 (822.0–950.1) | 6.5 / 12.7 | -0.2 |
| 20261109_070119 | red flower #3 (0.54, 867) | FFS | 100 | 828.9 / 830.1 ± 5.7 (823.8–844.5) | 831.5 / 835.5 ± 13.2 (822.9–913.1) | 5.4 / 13.5 | -0.2 |
| 20261109_070119 | red flower #4 (0.37, 1058) | CRE | 100 | 670.5 / 670.7 ± 7.6 (660.1–683.5) | 672.1 / 673.2 ± 11.0 (657.6–737.2) | 37.1 / 41.0 | -2.9 |
| 20261109_070119 | red flower #4 (0.37, 1058) | FFS | 100 | 667.6 / 668.5 ± 7.1 (659.1–680.6) | 668.7 / 671.8 ± 13.7 (655.7–739.5) | 40.6 / 45.6 | -2.9 |
| 20261109_070119 | red flower #5 (0.42, 1042) | CRE | 100 | 672.2 / 672.4 ± 7.3 (661.0–684.8) | 673.4 / 674.2 ± 9.6 (659.8–733.0) | 38.2 / 42.2 | 2.2 |
| 20261109_070119 | red flower #5 (0.42, 1042) | FFS | 100 | 674.4 / 673.6 ± 5.2 (664.6–681.1) | 675.0 / 675.2 ± 10.0 (662.0–740.5) | 36.1 / 45.4 | 2.2 |
| 20261109_070139 | red flower #1 (0.57, 1159) | CRE | 100 | 752.6 / 753.2 ± 6.3 (745.3–763.2) | 754.5 / 758.6 ± 16.6 (744.5–851.4) | 55.2 / 66.4 | -2.8 |
| 20261109_070139 | red flower #1 (0.57, 1159) | FFS | 100 | 749.8 / 751.6 ± 6.8 (743.0–763.1) | 752.2 / 757.2 ± 17.5 (741.1–848.8) | 53.0 / 66.8 | -2.8 |
| 20261109_070139 | scissors #2 (0.71, 1036) | CRE | 100 | 750.7 / 756.2 ± 11.3 (747.4–782.7) | 750.8 / 755.8 ± 11.4 (739.5–811.2) | 10.5 / 19.9 | -1.2 |
| 20261109_070139 | scissors #2 (0.71, 1036) | FFS | 100 | 749.5 / 750.9 ± 7.8 (740.1–764.4) | 748.0 / 750.1 ± 9.6 (734.7–789.9) | 9.4 / 11.8 | -1.2 |
| 20261109_070139 | red flower #3 (0.54, 863) | CRE | 100 | 829.8 / 831.5 ± 7.8 (822.7–849.7) | 833.6 / 837.0 ± 13.8 (822.0–946.9) | 7.9 / 14.3 | 1.0 |
| 20261109_070139 | red flower #3 (0.54, 863) | FFS | 100 | 830.8 / 832.0 ± 5.4 (826.8–841.7) | 832.6 / 836.6 ± 11.9 (826.3–907.4) | 3.4 / 13.3 | 1.0 |
| 20261109_070139 | red flower #4 (0.38, 1063) | CRE | 100 | 671.9 / 671.9 ± 6.3 (662.9–682.2) | 672.6 / 674.0 ± 10.2 (661.1–745.0) | 44.9 / 52.5 | -7.4 |
| 20261109_070139 | red flower #4 (0.38, 1063) | FFS | 100 | 664.4 / 666.1 ± 5.9 (659.1–677.5) | 665.6 / 669.4 ± 12.3 (658.4–736.9) | 40.2 / 45.0 | -7.4 |
| 20261109_070139 | red flower #5 (0.41, 1037) | CRE | 100 | 671.2 / 671.7 ± 6.9 (661.5–683.6) | 672.4 / 673.7 ± 10.2 (659.3–744.3) | 42.6 / 48.6 | 0.4 |
| 20261109_070139 | red flower #5 (0.41, 1037) | FFS | 100 | 671.6 / 671.7 ± 5.2 (663.6–680.0) | 672.3 / 673.3 ± 9.8 (660.9–738.8) | 36.7 / 45.7 | 0.4 |

Mask centroids (median of the eroded mask's 3D points, mm):

| run | object | algo | camera X, Y, Z | body X, Y, Z | body frame valid? |
|---|---|---|---|---|---|
| 20261105_020554 | remote control #1 | CRE | -133.1, 164.0, 511.0 | 269.9, 173.1, 242.5 | yes |
| 20261105_020554 | remote control #1 | FFS | -132.9, 163.6, 510.6 | 269.9, 172.9, 243.1 | yes |
| 20261105_020554 | tape #2 | CRE | 62.8, 145.7, 499.1 | 278.3, -22.8, 262.6 | yes |
| 20261105_020554 | tape #2 | FFS | 62.7, 143.8, 498.5 | 279.7, -22.7, 264.1 | yes |
| 20261101_075536 | remote control #1 | CRE | -97.4, 146.4, 535.8 | 298.2, 137.4, 231.8 | yes |
| 20261101_075536 | remote control #1 | FFS | -97.5, 146.6, 536.7 | 298.5, 137.5, 230.9 | yes |
| 20261109_065510 | control #1 | CRE | 653.1, 114.0, 659.0 | 393.7, -613.1, 147.4 | no (live pose not calibrated) |
| 20261109_065510 | control #1 | FFS | 653.6, 114.2, 659.4 | 393.8, -613.6, 147.0 | no (live pose not calibrated) |
| 20261109_065510 | control #2 | CRE | -42.8, 273.5, 583.9 | 219.5, 82.8, 121.1 | no (live pose not calibrated) |
| 20261109_065510 | control #2 | FFS | -42.6, 272.4, 582.2 | 219.4, 82.6, 123.0 | no (live pose not calibrated) |
| 20261109_065539 | scissors #1 | CRE | 448.1, 27.9, 752.2 | 517.2, -408.1, 117.9 | no (live pose not calibrated) |
| 20261109_065539 | scissors #1 | FFS | 446.0, 27.9, 749.9 | 515.9, -406.0, 119.9 | no (live pose not calibrated) |
| 20261109_065558 | scissors #1 | CRE | 447.0, 27.8, 750.5 | 516.3, -407.0, 119.4 | no (live pose not calibrated) |
| 20261109_065558 | scissors #1 | FFS | 445.9, 27.8, 749.0 | 515.5, -405.9, 120.6 | no (live pose not calibrated) |
| 20261109_065617 | scissors #1 | CRE | 447.2, 27.9, 751.1 | 516.6, -407.2, 118.9 | no (live pose not calibrated) |
| 20261109_065617 | scissors #1 | FFS | 445.9, 27.8, 748.9 | 515.4, -405.9, 120.8 | no (live pose not calibrated) |
| 20261109_065656 | red flower #1 | CRE | 357.4, -44.7, 748.2 | 575.2, -317.4, 161.7 | no (live pose not calibrated) |
| 20261109_065656 | red flower #1 | FFS | 359.5, -45.3, 751.0 | 577.3, -319.5, 159.7 | no (live pose not calibrated) |
| 20261109_065656 | scissors #2 | CRE | 448.7, 27.9, 751.0 | 516.5, -408.7, 119.0 | no (live pose not calibrated) |
| 20261109_065656 | scissors #2 | FFS | 447.2, 27.8, 750.9 | 516.6, -407.2, 119.0 | no (live pose not calibrated) |
| 20261109_065656 | red flower #3 | CRE | 439.2, 92.0, 671.4 | 418.9, -399.2, 149.3 | no (live pose not calibrated) |
| 20261109_065656 | red flower #3 | FFS | 437.8, 91.9, 668.3 | 417.3, -397.8, 152.1 | no (live pose not calibrated) |
| 20261109_065656 | red flower #4 | CRE | 358.3, 93.8, 668.9 | 416.1, -318.3, 150.4 | no (live pose not calibrated) |
| 20261109_065656 | red flower #4 | FFS | 359.7, 94.3, 672.2 | 417.5, -319.7, 147.4 | no (live pose not calibrated) |
| 20261109_065656 | red flower #5 | CRE | 295.5, -178.7, 833.5 | 734.0, -255.5, 165.4 | no (live pose not calibrated) |
| 20261109_065656 | red flower #5 | FFS | 293.1, -177.9, 829.3 | 731.1, -253.1, 168.5 | no (live pose not calibrated) |
| 20261109_065714 | red flower #1 | CRE | 358.0, -44.4, 748.9 | 575.4, -318.0, 160.9 | no (live pose not calibrated) |
| 20261109_065714 | red flower #1 | FFS | 358.4, -44.5, 749.0 | 575.5, -318.4, 160.9 | no (live pose not calibrated) |
| 20261109_065714 | red flower #2 | CRE | 293.5, -177.1, 830.7 | 731.2, -253.5, 166.9 | no (live pose not calibrated) |
| 20261109_065714 | red flower #2 | FFS | 292.6, -176.2, 828.0 | 729.0, -252.6, 168.6 | no (live pose not calibrated) |
| 20261109_065714 | scissors #3 | CRE | 448.4, 27.9, 751.7 | 516.9, -408.4, 118.4 | no (live pose not calibrated) |
| 20261109_065714 | scissors #3 | FFS | 446.2, 27.8, 750.5 | 516.3, -406.2, 119.4 | no (live pose not calibrated) |
| 20261109_065714 | red flower #4 | CRE | 438.4, 91.7, 669.7 | 418.2, -398.4, 150.9 | no (live pose not calibrated) |
| 20261109_065714 | red flower #4 | FFS | 435.6, 91.3, 664.8 | 415.8, -395.6, 155.2 | no (live pose not calibrated) |
| 20261109_065714 | red flower #5 | CRE | 358.2, 93.7, 668.3 | 415.8, -318.2, 151.0 | no (live pose not calibrated) |
| 20261109_065714 | red flower #5 | FFS | 360.0, 94.8, 673.6 | 417.9, -320.0, 146.0 | no (live pose not calibrated) |
| 20261109_065731 | red flower #1 | CRE | 358.0, -44.7, 750.2 | 576.3, -318.0, 160.0 | no (live pose not calibrated) |
| 20261109_065731 | red flower #1 | FFS | 358.9, -45.0, 751.2 | 577.2, -318.9, 159.4 | no (live pose not calibrated) |
| 20261109_065731 | scissors #2 | CRE | 447.9, 27.9, 751.8 | 517.0, -407.9, 118.3 | no (live pose not calibrated) |
| 20261109_065731 | scissors #2 | FFS | 446.5, 27.8, 750.4 | 516.2, -406.5, 119.5 | no (live pose not calibrated) |
| 20261109_065731 | red flower #3 | CRE | 360.0, 94.5, 673.0 | 417.7, -320.0, 146.7 | no (live pose not calibrated) |
| 20261109_065731 | red flower #3 | FFS | 359.7, 94.7, 673.2 | 417.7, -319.7, 146.4 | no (live pose not calibrated) |
| 20261109_065731 | red flower #4 | CRE | 292.2, -177.0, 826.9 | 728.9, -252.2, 170.0 | no (live pose not calibrated) |
| 20261109_065731 | red flower #4 | FFS | 292.7, -176.4, 828.1 | 729.1, -252.7, 168.6 | no (live pose not calibrated) |
| 20261109_065731 | red flower #5 | CRE | 439.0, 92.0, 671.2 | 418.9, -399.0, 149.5 | no (live pose not calibrated) |
| 20261109_065731 | red flower #5 | FFS | 435.9, 91.4, 666.2 | 416.5, -395.9, 154.0 | no (live pose not calibrated) |
| 20261109_070119 | scissors #1 | CRE | 446.5, 27.8, 749.8 | 515.9, -406.5, 120.0 | no (live pose not calibrated) |
| 20261109_070119 | scissors #1 | FFS | 447.2, 27.9, 750.7 | 516.4, -407.2, 119.2 | no (live pose not calibrated) |
| 20261109_070119 | red flower #2 | CRE | 357.2, -44.5, 748.5 | 575.2, -317.2, 161.3 | no (live pose not calibrated) |
| 20261109_070119 | red flower #2 | FFS | 357.4, -44.8, 747.7 | 575.0, -317.4, 162.1 | no (live pose not calibrated) |
| 20261109_070119 | red flower #3 | CRE | 293.5, -177.8, 829.1 | 730.9, -253.5, 168.6 | no (live pose not calibrated) |
| 20261109_070119 | red flower #3 | FFS | 292.9, -177.5, 828.9 | 730.5, -252.9, 168.6 | no (live pose not calibrated) |
| 20261109_070119 | red flower #4 | CRE | 439.0, 91.9, 670.5 | 418.5, -399.0, 150.2 | no (live pose not calibrated) |
| 20261109_070119 | red flower #4 | FFS | 437.7, 91.7, 667.6 | 417.1, -397.7, 152.7 | no (live pose not calibrated) |
| 20261109_070119 | red flower #5 | CRE | 359.8, 94.2, 672.2 | 417.5, -319.8, 147.5 | no (live pose not calibrated) |
| 20261109_070119 | red flower #5 | FFS | 360.3, 94.7, 674.4 | 418.4, -320.3, 145.4 | no (live pose not calibrated) |
| 20261109_070139 | red flower #1 | CRE | 359.3, -44.8, 752.6 | 577.8, -319.3, 158.1 | no (live pose not calibrated) |
| 20261109_070139 | red flower #1 | FFS | 358.7, -45.2, 749.8 | 576.5, -318.7, 160.6 | no (live pose not calibrated) |
| 20261109_070139 | scissors #2 | CRE | 449.7, 27.9, 750.7 | 516.4, -409.7, 119.2 | no (live pose not calibrated) |
| 20261109_070139 | scissors #2 | FFS | 446.4, 27.8, 749.5 | 515.7, -406.4, 120.2 | no (live pose not calibrated) |
| 20261109_070139 | red flower #3 | CRE | 292.8, -176.5, 829.8 | 730.2, -252.8, 167.2 | no (live pose not calibrated) |
| 20261109_070139 | red flower #3 | FFS | 293.7, -176.6, 830.8 | 730.9, -253.7, 166.5 | no (live pose not calibrated) |
| 20261109_070139 | red flower #4 | CRE | 439.8, 92.1, 671.9 | 419.1, -399.8, 148.9 | no (live pose not calibrated) |
| 20261109_070139 | red flower #4 | FFS | 435.4, 91.1, 664.4 | 415.8, -395.4, 155.6 | no (live pose not calibrated) |
| 20261109_070139 | red flower #5 | CRE | 359.3, 94.1, 671.2 | 417.1, -319.3, 148.4 | no (live pose not calibrated) |
| 20261109_070139 | red flower #5 | FFS | 359.4, 94.1, 671.6 | 417.3, -319.4, 148.0 | no (live pose not calibrated) |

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
# docs/ffs_vs_crestereo_masks.csv (per-object mask depth; --masks-md prints the 3.6 tables),
# and <run>/depth_compare/{crestereo,ffs}_depth.npy
python3 scripts/bench_depth.py --all --runs 20261105_020554 <new run ids>   # other captures
```

New live captures: `Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "..." --jetson 192.168.50.168 --no-cgn`
(add `--depth-backend crestereo` for CREStereo). Setup is in `docs/FFS_DEPTH.md`.
