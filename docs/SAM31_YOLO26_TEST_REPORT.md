# Test report: SAM 3.1 and YOLOE-26 perception, both feeding Fast-FoundationStereo

Branch `sam31-perception` (from `ffs-depth` 1bfb115), 2026-11-09. Author: Tara. No robot
motion, no bring-up, no CAN.

**Summary**

* **SAM 3.1 is now the default open-vocabulary segmenter.** GDINO + SAM2 stays selectable
  with `--seg-backend gdino-sam2` or `OPENARM_SEG_BACKEND=gdino-sam2`. FFS stays the
  default depth backend, with CREStereo selectable as before.
* **Detection accuracy is a tie.** On 15 captures (69 hand-checked objects), SAM 3.1 and
  GDINO + SAM2 both find **69/69 with 0 false positives**. Their masks agree at a median
  IoU of 0.955, and the per-object FFS depth differs by at most 2.0 mm.
* **SAM 3.1 is slower.** It costs **277.7 ms** to segment, against 169.1 ms for GDINO + SAM2.
  End to end, with FFS, per-mask depth and grasp sampling, it takes **449.1 ms vs 346.9 ms**.
* **SAM 3.1 uses more memory.** Its process holds 3.4 GB at peak (bf16 encoders), against
  2.6 GB for GDINO + SAM2. The capture peaks at 5.7 GB vs 5.4 GB on the 10 GB card,
  including about 1.5 GB of desktop use.
* **The conveyor loop uses YOLOE-26m, not YOLO26-seg.** YOLO26-seg has no box, package or
  parcel class.
  * YOLOE-26m segments in 17 ms and runs at **8.2 FPS live** with per-mask FFS depth.
    That is bounded by FFS at about 79 ms; it reaches 11.5 FPS with nothing in view.
  * Its recall is weak on small desk objects: **43/69 (62 %)**. It finds all of the
    remote, tape and box, 9/13 scissors and 30/52 red cups, with 2 false positives.
* **The remote footprint is about 127 × 37 mm with all three masks**, against the real
  114 × 34 mm. SAM 3.1's mask is 2.6 % smaller than SAM2's but gives the same length, so
  this **corrects my FFS report**: the +13 mm is *not* mask bleed (see 3.3).

## 1. Model check (official sources)

| model | exists as named? | exact variant used | weights source | licence |
|---|---|---|---|---|
| SAM 3.1 | yes. Meta, released 2026-03-27 (`sam3/RELEASE_SAM3p1.md`) | `facebook/sam3.1` → `sam3.1_multiplex.pt` (3.50 GB), snapshot `daa6319`; code `facebookresearch/sam3` at `f1647e8` | Hugging Face, gated (manual approval). **The account `aniketdhere` already had access**; downloaded with the stored token through `huggingface_hub`, into the standard HF cache | **SAM License** (Meta, 2025-11-19). Use, modification, redistribution and commercial use are allowed. Redistribution must carry the licence; publications must acknowledge SAM. Prohibited: ITAR, military, weapons and other trade-controlled end uses. (The repo's `pyproject.toml` classifier says MIT, but its `LICENSE` file is the SAM License) |
| YOLOE-26 | yes. Ultralytics, open-vocabulary extension of YOLO26 ([docs](https://docs.ultralytics.com/models/yoloe/)) | `yoloe-26m-seg.pt` (default); `-n`, `-s`, `-l` tested | Ultralytics release assets `v8.4.0`, via `ultralytics` 8.4.208. The text prompts use the MobileCLIP2-B text encoder `mobileclip2_b.ts`, fetched by Ultralytics | **AGPL-3.0**, or the Ultralytics Enterprise licence for closed/commercial use. MobileCLIP2's own licence: **not verified** |
| YOLO26-seg | yes. Ultralytics ([docs](https://docs.ultralytics.com/models/yolo26/)), closed-set COCO 80 classes | `yolo26n-seg.pt`, `yolo26s-seg.pt` (tested, not used) | Ultralytics release assets | AGPL-3.0 / Enterprise |
| GroundingDINO tiny + SAM 2.1 tiny (fallback) | in use | `IDEA-Research/grounding-dino-tiny`, `sam2.1_hiera_tiny.pt` | existing | Apache-2.0 (both) |
| Fast-FoundationStereo | in use | `23-36-37` | Google Drive (README) | **NVIDIA Source Code License: non-commercial, research only** |

**Licence interaction** (a factual reading, not legal advice):
* For internal research use, none of these conflict.
* **For commercial use, the binding limit is FFS**, whatever segmenter is used: it would
  need the commercial C-FFS checkpoint or another depth network.
* SAM 3.1's licence allows commercial use, apart from the trade-control and military
  exclusions.
* YOLOE / YOLO26 under AGPL-3.0 require releasing the source of the combined software if
  it is distributed or offered over a network; otherwise an Ultralytics Enterprise licence
  is needed.
* AGPL code and research-only FFS weights don't sit well together in a *distributed*
  product. Here they run in separate processes connected by a pipe, but whether that
  keeps them separate works is a legal question I can't settle.

## 2. Setup and commands

```bash
cd ~/Projects/Work/robot-integration
git submodule update --init sam3                      # facebookresearch/sam3, pinned f1647e8
cd sam3
uv venv --python 3.12 .venv                           # README: Python >= 3.12, torch 2.10 + cu128
uv pip install --python .venv/bin/python torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e . einops opencv-python pycocotools scikit-image ultralytics psutil
# (ultralytics adds its CLIP package on first YOLOE use)
# SAM 3.1 weights: needs an approved request on https://huggingface.co/facebook/sam3.1 and a stored token
.venv/bin/python -I -c "from huggingface_hub import hf_hub_download; hf_hub_download('facebook/sam3.1','sam3.1_multiplex.pt')"
# YOLO weights (git-ignored folder)
mkdir -p ../weights/ultralytics && cd ../weights/ultralytics && ../../sam3/.venv/bin/python -c \
  "from ultralytics.utils.downloads import attempt_download_asset as d; [d(w) for w in ('yoloe-26m-seg.pt','yoloe-26s-seg.pt','yolo26n-seg.pt')]"
```

`Grounded-SAM-2/.venv` is unchanged, and the FFS venv is unchanged. Model weights stay out
of git (HF cache, `weights/`).

```bash
# open-vocabulary capture (SAM 3.1 + FFS, defaults), same run format as before
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "scissors. red flower." --jetson 192.168.50.168 --no-cgn
# fallback segmenter and/or depth
... --seg-backend gdino-sam2          # or OPENARM_SEG_BACKEND=gdino-sam2 for perceive.capture / run_instruction.py
... --depth-backend crestereo         # or OPENARM_DEPTH_BACKEND=crestereo
# conveyor loop, live on UDP :5000 (perception only), FPS to stdout and a per-frame CSV
sam3/.venv/bin/python -m pipeline.conveyor_loop --jetson 192.168.50.168 --duration 30 \
    --classes "cardboard box. package. parcel." --log outputs/conveyor/live.csv [--grasps] [--save-every 30]
# benchmark and this report's data
python3 scripts/bench_perception.py --all
```

**How it is wired**
* SAM 3.1 runs in its own process: `pipeline/seg_worker.py`, in the sam3 venv.
* The client is `pipeline/segment.py: Sam31Segmenter`, with the same `run()` and
  `annotate()` as the GDINO + SAM2 `Segmenter`. Each `.`-separated phrase becomes one
  SAM 3.1 text query on a single image encoding.
* Runs keep the `sam2/` segmentation folder name, because `perceive.perception_from_run`,
  `grasp_sampler`, `obstacles` and `render_ik_view` read `sam2/segmap.npy`.
* Detections go to `sam31/` (instead of `grounding_dino/`). `meta.json` gains `seg_backend`,
  `seg_model` and per-stage `timing_ms`.
* `perception_from_run` was run unchanged on a SAM 3.1 run (`20261109_072823`), and the
  grasp candidates came out as before.
* bf16: the parameters of the ViT trunk and the text encoder are cast to bf16 (800 M
  parameters). This takes resident memory from 3.41 to 1.91 GB and peak from 5.09 to
  3.42 GB. On 8 masks in 3 frames, IoU against fp32 is 0.999–1.000 and scores move by
  at most 0.004.
  * A blanket `model.to(bfloat16)` is unsafe: it destroys the complex rotary-embedding
    buffers and breaks the decoder.
* The SAM 3.1 checkpoint is a merged detector + tracker. The image model loads its
  `detector.*` weights. The 4 neck weights it lacks (`convs.3`, the 0.5× level) feed a
  level that the image path drops (`scalp=1`), so they are unused.

## 3. Masks

**Ground truth.** One hand-checked pixel per real object of the prompted classes, defined
in `scripts/bench_perception.py: SCENES`. The points come from masks I had already checked
on the images, and were re-checked on crops.
* A detection is a **true positive** if that pixel is inside its mask (dilated 3 px) and
  its label shares a word with the class.
* Every other detection is a **false positive**.
* The desk scene changed between 07:01 and 07:28 (a red cup moved from about (469, 240) to
  (444, 205)), so there are two desk scenes, A and B.
* Prompts were "remote control. tape." (recorded 020554), "remote control. cardboard box."
  (recorded 075536) and "scissors. red flower." (desk).

### 3.1 Detection recall and false positives (15 captures)

| segmenter | recall (all) | remote | tape | cardboard box | scissors | red cups | false positives |
|---|---|---|---|---|---|---|---|
| SAM 3.1 | **69/69 (100 %)** | 2/2 | 1/1 | 1/1 | 13/13 | 52/52 | 0 |
| GDINO + SAM2 | **69/69 (100 %)** | 2/2 | 1/1 | 1/1 | 13/13 | 52/52 | 0 |
| YOLOE-26m | **43/69 (62 %)** | 2/2 | 1/1 | 1/1 | 9/13 | 30/52 | 2 |

YOLOE-26m false positives:
- YOLOE-26m, 20261109_073328: red flower (scores [0.26])
- YOLOE-26m, 20261109_073350: red flower (scores [0.279])

In both cases this is an orange cup at the old red-cup position, labelled red.

### 3.2 Mask agreement (IoU on the same object)

| pair | N matched objects | median IoU | min | max | by class (median) |
|---|---|---|---|---|---|
| SAM 3.1 vs GDINO+SAM2 | 69 | 0.955 | 0.892 | 0.982 | remote control 0.97, tape 0.94, cardboard box 0.91, scissors 0.92, red flower 0.96 |
| YOLOE-26m vs SAM 3.1 | 43 | 0.915 | 0.455 | 0.954 | remote control 0.94, tape 0.63, cardboard box 0.88, scissors 0.81, red flower 0.93 |

YOLOE's low tape IoU (0.63) is a ring mask filled across the hole. The 0.46 red-cup values
are a YOLOE mask spanning two touching cups.

### 3.3 Remote footprint against the real 114 × 34 mm

| capture | segmenter | mask px | length × width (mm) | error vs 114 × 34 mm |
|---|---|---|---|---|
| 20261105_020554 | SAM 3.1 | 1772 | 126.7 × 37.1 | +12.7 / +3.1 |
| 20261105_020554 | GDINO + SAM2 | 1819 | 127.3 × 38.6 | +13.3 / +4.6 |
| 20261105_020554 | YOLOE-26m | 1851 | 127.7 × 38.6 | +13.7 / +4.6 |
| 20261101_075536 | SAM 3.1 | 1640 | 127.4 × 36.7 | +13.4 / +2.7 |

On 075536 the support plane around the remote, which stands on the box lid, was only
found for SAM 3.1's mask.

**Interpretation and a correction.** Three different masks give the same 126.7–127.7 mm
length on 020554, and SAM 3.1 gives the same length on a second capture. SAM 3.1's mask
has 47 px fewer than SAM2's, yet the length barely moves.
* So the +13 mm is **not segmentation bleed**, as I wrote in
  `FFS_VS_CRESTEREO_TEST_REPORT.md` §3.4.
* The remaining candidates are:
  * depth spreading at the object's edge, where pixels take depth between the remote and
    the table and project beyond the edge on this oblique view;
  * a lateral scale error;
  * a reference dimension that doesn't belong to this remote.
* None of these is verified. The cheapest check is a ruler of known length on the table in
  one capture, measured the same way.

## 4. Timing

**Method.**
* 15 captures × 2 repeats = **N = 30 timed frames per pipeline**, after **3 warm-up frames**
  on the first capture (excluded, listed below).
* Network stages are bracketed by `torch.cuda.synchronize()`: inside the workers for
  SAM 3.1 and FFS, and in-process for GDINO + SAM2 and YOLOE.
* *End to end* is the client wall time for segmentation → FFS depth → per-mask depth for
  all masks → antipodal grasp sampler for all masks.
* For the YOLOE loop, segmentation and FFS run **concurrently** (FFS in its worker, YOLOE
  in the loop process). Its end to end is therefore about max(YOLOE, FFS) + per-mask
  depth + grasps.
* The GPU was not exclusive: desktop and remote-desktop processes were running. The game
  noted in §5 was **not** running during these timings; it started later.

| pipeline | stage | N | mean | median | std | min | max |
|---|---|---|---|---|---|---|---|
| SAM 3.1 + FFS | segmentation (client wall) | 30 | 277.7 | 277.0 | 4.6 | 269.0 | 290.2 |
| SAM 3.1 + FFS |   SAM 3.1 image encoder (worker, synced) | 30 | 162.1 | 162.5 | 1.6 | 157.6 | 164.8 |
| SAM 3.1 + FFS |   SAM 3.1 text prompts, 2 per frame (worker, synced) | 30 | 112.1 | 111.4 | 3.9 | 105.4 | 121.9 |
| SAM 3.1 + FFS |   SAM 3.1 worker total | 30 | 274.2 | 273.6 | 4.5 | 266.2 | 286.4 |
| SAM 3.1 + FFS | FFS depth (end to end via worker) | 30 | 70.8 | 70.7 | 1.1 | 68.4 | 73.1 |
| SAM 3.1 + FFS |   FFS network inference | 30 | 63.3 | 63.2 | 1.0 | 61.5 | 65.4 |
| SAM 3.1 + FFS | per-mask depth, all masks | 30 | 23.9 | 25.4 | 5.1 | 11.7 | 31.3 |
| SAM 3.1 + FFS | grasp sampler, all masks | 30 | 76.7 | 79.4 | 15.1 | 34.4 | 108.0 |
| SAM 3.1 + FFS | **end to end** | 30 | 449.1 | 454.8 | 23.2 | 389.3 | 500.9 |
| GDINO + SAM2 + FFS | segmentation (client wall) | 30 | 169.1 | 168.6 | 8.3 | 157.9 | 198.7 |
| GDINO + SAM2 + FFS |   GroundingDINO alone | 30 | 133.3 | 133.5 | 2.5 | 129.3 | 140.1 |
| GDINO + SAM2 + FFS | FFS depth (end to end via worker) | 30 | 71.6 | 71.6 | 1.5 | 69.1 | 75.8 |
| GDINO + SAM2 + FFS |   FFS network inference | 30 | 64.0 | 64.0 | 1.2 | 61.8 | 66.7 |
| GDINO + SAM2 + FFS | per-mask depth, all masks | 30 | 26.5 | 27.8 | 5.9 | 11.6 | 39.7 |
| GDINO + SAM2 + FFS | grasp sampler, all masks | 30 | 79.8 | 85.5 | 18.4 | 32.1 | 102.5 |
| GDINO + SAM2 + FFS | **end to end** | 30 | 346.9 | 354.4 | 28.5 | 276.7 | 404.8 |
| YOLOE-26m loop + FFS (concurrent) | segmentation (client wall) | 30 | 17.4 | 17.4 | 1.6 | 14.8 | 21.4 |
| YOLOE-26m loop + FFS (concurrent) | YOLOE alone (no FFS running) | 30 | 25.4 | 15.7 | 36.0 | 13.4 | 167.4 |
| YOLOE-26m loop + FFS (concurrent) | FFS depth (end to end via worker) | 30 | 79.3 | 79.0 | 1.9 | 75.2 | 84.9 |
| YOLOE-26m loop + FFS (concurrent) |   FFS network inference | 30 | 70.8 | 70.7 | 1.5 | 67.2 | 74.2 |
| YOLOE-26m loop + FFS (concurrent) | per-mask depth, all masks | 30 | 24.2 | 23.2 | 6.7 | 14.1 | 35.5 |
| YOLOE-26m loop + FFS (concurrent) | grasp sampler, all masks | 30 | 81.4 | 83.8 | 22.0 | 37.3 | 113.9 |
| YOLOE-26m loop + FFS (concurrent) | **end to end** | 30 | 185.3 | 187.1 | 28.6 | 133.5 | 233.3 |
| FFS alone | FFS depth (end to end via worker) | 30 | 71.7 | 71.6 | 1.4 | 68.5 | 75.4 |
| FFS alone |   FFS network inference | 30 | 63.9 | 63.6 | 1.2 | 61.4 | 67.0 |

Warm-up frames, excluded from the table (end to end):
- GDINO + SAM2 + FFS: 904, 287, 287 ms
- SAM 3.1 + FFS: 383, 378, 395 ms
- FFS alone: 74, 72, 73 ms
- YOLOE-26m loop + FFS: 192, 153, 171 ms

SAM 3.1 costs about 162 ms to encode the image plus about 56 ms per text phrase. Every
extra phrase in the prompt adds about 56 ms. GroundingDINO's cost doesn't grow that way.

**Live conveyor loop on the Jetson stream** (`pipeline.conveyor_loop`; loop time is
frame-to-frame wall time, with the first 5 frames excluded):

| run | prompt | N | mean | median | std | min | max | FPS |
|---|---|---|---|---|---|---|---|---|
| no objects of the prompted classes in view (`outputs/conveyor/smoke.csv`, YOLOE-26s) | box / package / parcel | 216 | 86.8 | 86.4 | 2.2 | 82.7 | 95.2 | **11.5** |
| scissors + 4 red cups, per-mask depth (`live_nograsp.csv`) | scissors / red flower | 233 | 122.5 | 109.2 | 46.7 | 89.3 | 326.9 | **8.2** |
| same, plus grasp sampler per mask (`live_grasps.csv`) | scissors / red flower | 106 | 173.3 | 163.8 | 35.5 | 132.9 | 315.9 | **5.8** |
| same, with SAM 3.1 + FFS working in a second process, **and a game on the GPU** (`live_with_sam31_resident.csv`) | scissors / red flower | 383 | 153.0 | 140.1 | 44.7 | 95.8 | 397.8 | 6.5 (contaminated) |

The Jetson streams at about 15.6 FPS. FFS at about 70–79 ms per frame is the ceiling of
the loop. The `--grasps` sampler, at about 80 ms for 5 masks, should run only on the frame
that triggers a pick, not in the streaming loop.

## 5. GPU memory (10 GB RTX 3080)

The peak is total `nvidia-smi` memory over a 0.2 s poll. The desktop baseline was about
1.3–1.5 GB.

| what is resident | peak total | per process |
|---|---|---|
| GDINO + SAM2 + FFS, one capture (`--seg-backend gdino-sam2`) | 5433 MiB | GDINO + SAM2 in the client: 2555 MiB torch peak; FFS worker ~1.07 GB |
| **SAM 3.1 + FFS, one capture (default)** | **5714 MiB** | SAM 3.1 worker: 3414 MiB torch peak, ~3.08 GB in `nvidia-smi`; FFS worker ~1.07–1.12 GB; client ~0 |
| conveyor loop alone (YOLOE-26m + FFS) | 3310 MiB | YOLOE process ~0.56 GB; FFS worker ~1.1 GB |
| **conveyor loop + SAM 3.1 + FFS together** | 8723 MiB, **including ~1.06–1.24 GB from a game** (`RelicCardinal.exe`, Age of Empires IV) that started during this measurement | ours: 3084 + 1116 + 1066 + 558 = **5824 MiB** + desktop ≈ 6.3 GB |

Without the game, both paths fit together with about 3.5 GB to spare. Each path currently
starts its own FFS worker, so sharing one would save about 1.1 GB. I did not touch the
user's game. The last row's FPS and peak are labelled contaminated, and no timing in §4
overlaps it.

## 6. Per-mask depth (FFS), same columns as `ffs_vs_crestereo_masks.csv`

* All 183 rows (15 captures × 3 segmenters × every detection) are in
  [`sam31_yolo26_masks.csv`](sam31_yolo26_masks.csv). It adds a `segmenter`, a `gt_match`
  column, `support_plane_inlier_frac` and `height_valid`.
* **Method:** as in FFS report §3.6.
  * Eroded mask = 2 px (5×5 box). Invalid depth pixels are excluded, and the valid fraction
    is reported: every mask was 100 % valid.
  * Centroid = per-axis median of the eroded mask's 3D points. The body frame is valid
    only for the two recorded captures.
  * Height above the RANSAC support plane of the ring 4–20 px around the mask.
* **New flag `height_valid`:** False when under half of the ring lies on the plane, or the
  object would sit more than 3 mm below it.
  * 45/183 rows are flagged. They are cups next to *unmasked* orange cups, where the ring
    lands on the neighbours' rims, and the 15 cm box, whose ring isn't its support.
  * Use height only where it is valid; Z and the centroid are unaffected.
* **Camera-frame Z is measured, not compared with any reference.** No object distance from
  the camera was measured independently.

**Effect of the segmenter on depth:** SAM 3.1 − GDINO+SAM2 on the same object (FFS depth): eroded-mask median Z: N=69, median -0.15 mm, |max| 2.0 mm; height median (both valid): N=44, median +0.03 mm, |max| 3.7 mm. Swapping GDINO + SAM2 for SAM 3.1
changes per-object depth by less than the depth noise.

Rows for the recorded captures and one fresh live capture (all three segmenters):

| run | segmenter | object (score, mask px) | valid % | eroded Z median / mean ± std (p5–p95) | full Z median (min–max) | centroid cam X, Y, Z | centroid body X, Y, Z | height median / p95 (valid?) |
|---|---|---|---|---|---|---|---|---|
| 20261105_020554 | SAM 3.1 | remote control #1 (0.81, 1772) | 100 | 510.7 / 510.9 ± 5.8 (501.8–520.6) | 510.9 (498.2–526.8) | -132.5, 163.3, 510.7 | 270.3, 172.5, 243.1 | 4.3 / 5.5 (yes) |
| 20261105_020554 | SAM 3.1 | tape #2 (0.96, 2063) | 100 | 498.6 / 503.3 ± 21.3 (475.8–537.7) | 503.8 (474.0–566.0) | 62.8, 143.4, 498.6 | 280.0, -22.8, 264.3 | 35.7 / 52.5 (yes) |
| 20261105_020554 | GDINO + SAM2 | remote control #1 (0.66, 1819) | 100 | 510.6 / 510.7 ± 5.9 (501.3–520.6) | 510.6 (497.9–526.9) | -132.9, 163.6, 510.6 | 269.9, 172.9, 243.1 | 4.3 / 5.5 (yes) |
| 20261105_020554 | GDINO + SAM2 | tape #2 (0.59, 2191) | 100 | 498.5 / 503.5 ± 21.7 (475.9–539.5) | 505.3 (474.0–566.0) | 62.7, 143.8, 498.5 | 279.7, -22.7, 264.1 | 35.7 / 52.5 (yes) |
| 20261105_020554 | YOLOE-26m | tape #1 (0.94, 3254) | 100 | 529.8 / 519.3 ± 25.5 (476.6–550.8) | 525.7 (474.0–570.1) | 63.6, 155.5, 529.8 | 287.4, -23.6, 231.6 | 11.2 / 52.0 (yes) |
| 20261105_020554 | YOLOE-26m | remote control #2 (0.43, 1851) | 100 | 510.5 / 510.6 ± 5.9 (501.3–520.7) | 510.6 (497.9–529.4) | -132.0, 163.9, 510.5 | 269.6, 172.0, 243.0 | 4.3 / 5.5 (yes) |
| 20261101_075536 | SAM 3.1 | remote control #1 (0.94, 1640) | 100 | 536.5 / 537.0 ± 15.7 (514.9–562.5) | 537.1 (514.2–567.3) | -97.4, 146.9, 536.5 | 298.2, 137.4, 230.9 | 18.7 / 23.4 (yes) |
| 20261101_075536 | SAM 3.1 | cardboard box #2 (0.97, 29293) | 100 | 549.7 / 557.0 ± 31.2 (518.8–616.8) | 551.9 (515.8–626.1) | -31.4, 153.2, 549.7 | 300.3, 71.4, 216.4 | 222.0 / 231.7 (no) |
| 20261101_075536 | GDINO + SAM2 | cardboard box #1 (0.74, 32008) | 100 | 551.7 / 558.5 ± 31.2 (519.0–616.4) | 552.9 (514.3–1586.5) | -50.0, 149.6, 551.7 | 304.5, 90.0, 216.8 | 223.3 / 232.5 (no) |
| 20261101_075536 | GDINO + SAM2 | remote control #2 (0.67, 1689) | 100 | 536.7 / 537.2 ± 15.9 (514.8–562.7) | 537.2 (514.2–569.4) | -97.5, 146.6, 536.7 | 298.5, 137.5, 230.9 | — / — (no) |
| 20261101_075536 | YOLOE-26m | cardboard box #1 (0.54, 33106) | 100 | 550.7 / 557.8 ± 31.6 (518.7–616.9) | 552.3 (514.2–1677.5) | -61.1, 148.2, 550.7 | 305.0, 101.1, 218.3 | 221.5 / 231.3 (no) |
| 20261101_075536 | YOLOE-26m | remote control #2 (0.51, 1744) | 100 | 537.7 / 537.9 ± 15.7 (515.0–562.9) | 538.7 (514.2–589.1) | -97.2, 145.0, 537.7 | 300.5, 137.2, 230.9 | — / — (no) |
| 20261109_073350 | SAM 3.1 | scissors #1 (0.91, 839) | 100 | 750.4 / 751.1 ± 6.2 (742.4–762.2) | 750.5 (737.9–776.0) | 448.9, 27.8, 750.4 | 516.3, -408.9, 119.5 (not valid: live pose) | 4.9 / 6.9 (yes) |
| 20261109_073350 | SAM 3.1 | red flower #2 (0.95, 829) | 100 | 830.6 / 831.2 ± 4.0 (826.4–839.9) | 832.4 (825.7–917.9) | 293.6, -177.5, 830.6 | 731.5, -253.6, 167.2 (not valid: live pose) | 5.5 / 14.8 (no) |
| 20261109_073350 | SAM 3.1 | red flower #3 (0.94, 1053) | 100 | 670.7 / 671.0 ± 6.8 (660.5–682.1) | 670.8 (658.0–734.4) | 442.5, 94.1, 670.7 | 416.9, -402.5, 148.8 (not valid: live pose) | 30.4 / 34.9 (yes) |
| 20261109_073350 | SAM 3.1 | red flower #4 (0.94, 837) | 100 | 719.8 / 719.2 ± 14.9 (697.9–741.2) | 718.8 (696.0–783.0) | 327.6, 21.6, 719.8 | 504.4, -287.6, 148.4 (not valid: live pose) | -21.1 / -9.6 (no) |
| 20261109_073350 | SAM 3.1 | red flower #5 (0.94, 1051) | 100 | 746.2 / 747.8 ± 6.4 (741.0–757.7) | 747.0 (736.8–850.5) | 362.7, -51.6, 746.2 | 579.9, -322.7, 167.2 (not valid: live pose) | 53.6 / 65.8 (no) |
| 20261109_073350 | GDINO + SAM2 | red flower #1 (0.52, 1073) | 100 | 670.6 / 671.0 ± 6.9 (660.5–682.1) | 671.1 (658.0–734.4) | 443.0, 94.0, 670.6 | 416.8, -403.0, 148.9 (not valid: live pose) | 34.1 / 38.4 (yes) |
| 20261109_073350 | GDINO + SAM2 | red flower #2 (0.47, 864) | 100 | 830.8 / 831.8 ± 4.7 (826.4–840.8) | 832.8 (825.7–916.2) | 293.6, -178.0, 830.8 | 732.0, -253.6, 167.2 (not valid: live pose) | 5.6 / 15.1 (yes) |
| 20261109_073350 | GDINO + SAM2 | red flower #3 (0.47, 1084) | 100 | 746.3 / 748.2 ± 7.0 (741.0–759.6) | 747.4 (736.8–850.7) | 363.0, -51.8, 746.3 | 580.2, -323.0, 167.2 (not valid: live pose) | 54.6 / 66.9 (no) |
| 20261109_073350 | GDINO + SAM2 | red flower #4 (0.43, 863) | 100 | 721.0 / 719.9 ± 15.1 (697.9–741.4) | 719.9 (696.0–786.0) | 330.0, 19.7, 721.0 | 506.6, -290.0, 148.4 (not valid: live pose) | -21.2 / -9.4 (no) |
| 20261109_073350 | GDINO + SAM2 | scissors #5 (0.49, 844) | 100 | 750.6 / 751.2 ± 6.3 (742.1–762.2) | 750.9 (736.6–773.2) | 451.0, 25.4, 750.6 | 518.3, -411.0, 120.6 (not valid: live pose) | 4.8 / 6.9 (yes) |
| 20261109_073350 | YOLOE-26m | red flower #1 (0.53, 1122) | 100 | 670.6 / 671.2 ± 7.0 (660.5–682.8) | 671.1 (636.0–735.8) | 441.0, 94.2, 670.6 | 416.7, -401.0, 148.9 (not valid: live pose) | 32.9 / 37.6 (yes) |
| 20261109_073350 | YOLOE-26m | red flower #2 (0.32, 843) | 100 | 830.8 / 831.8 ± 4.5 (826.4–841.6) | 832.5 (825.7–969.6) | 294.1, -178.5, 830.8 | 732.4, -254.1, 167.6 (not valid: live pose) | 6.1 / 15.0 (no) |
| 20261109_073350 | YOLOE-26m | red flower #3 (0.28, 1723) | 100 | 621.8 / 617.2 ± 15.3 (591.7–638.5) | 621.0 (587.5–662.8) | 195.6, 194.1, 621.8 | 306.5, -155.6, 133.8 (not valid: live pose) | 30.2 / 39.6 (yes) |

## 7. Captures

| run | kind | scene (hand-checked objects) | images |
|---|---|---|---|
| 20261105_020554 | recorded | remote_tape (2) | `outputs/grasp_runs/20261105_020554/left.png`, `right.png`, `seg_compare/` |
| 20261101_075536 | recorded | box_remote (2) | `outputs/grasp_runs/20261101_075536/left.png`, `right.png`, `seg_compare/` |
| 20261109_065510 | live | desk_A (5) | `outputs/grasp_runs/20261109_065510/left.png`, `right.png`, `seg_compare/` |
| 20261109_065539 | live | desk_A (5) | `outputs/grasp_runs/20261109_065539/left.png`, `right.png`, `seg_compare/` |
| 20261109_065558 | live | desk_A (5) | `outputs/grasp_runs/20261109_065558/left.png`, `right.png`, `seg_compare/` |
| 20261109_065617 | live | desk_A (5) | `outputs/grasp_runs/20261109_065617/left.png`, `right.png`, `seg_compare/` |
| 20261109_065656 | live | desk_A (5) | `outputs/grasp_runs/20261109_065656/left.png`, `right.png`, `seg_compare/` |
| 20261109_065714 | live | desk_A (5) | `outputs/grasp_runs/20261109_065714/left.png`, `right.png`, `seg_compare/` |
| 20261109_065731 | live | desk_A (5) | `outputs/grasp_runs/20261109_065731/left.png`, `right.png`, `seg_compare/` |
| 20261109_070119 | live | desk_A (5) | `outputs/grasp_runs/20261109_070119/left.png`, `right.png`, `seg_compare/` |
| 20261109_070139 | live | desk_A (5) | `outputs/grasp_runs/20261109_070139/left.png`, `right.png`, `seg_compare/` |
| 20261109_072823 | live (fresh, SAM 3.1 era) | desk_B (5) | `outputs/grasp_runs/20261109_072823/left.png`, `right.png`, `seg_compare/` |
| 20261109_073304 | live (fresh, SAM 3.1 era) | desk_B (5) | `outputs/grasp_runs/20261109_073304/left.png`, `right.png`, `seg_compare/` |
| 20261109_073328 | live (fresh, SAM 3.1 era) | desk_B (5) | `outputs/grasp_runs/20261109_073328/left.png`, `right.png`, `seg_compare/` |
| 20261109_073350 | live (fresh, SAM 3.1 era) | desk_B (5) | `outputs/grasp_runs/20261109_073350/left.png`, `right.png`, `seg_compare/` |

* **Recorded:** 2 captures. **Live:** 13, of which 9 are from the FFS session at
  06:55–07:01 and **4 fresh at 07:28–07:33**: `20261109_072823`, `073304`, `073328`,
  `073350`.
* All live captures came over UDP from the Jetson at 192.168.50.168; the streamer was
  already running and was not restarted. The fresh captures were taken through the new
  default path (SAM 3.1 + FFS).
* The remote, tape and box were not on the desk during the live captures. Only the
  recorded captures contain them.
* Each capture has `seg_compare/{sam31,gdino_sam2,yoloe}.npz` (masks, labels, scores) and
  `seg_compare/ffs_depth.npy`.

## 8. Recommendation per path

* **Open-vocabulary grasping path: SAM 3.1 works and is the default on this branch, but it
  hasn't earned it on these scenes.**
  * It matches GDINO + SAM2 on recall (69/69), false positives (0), masks (IoU 0.955) and
    per-object depth (≤ 2 mm).
  * It costs +109 ms and +0.3 GB per capture, and +56 ms for each extra prompt phrase.
  * Where SAM 3.1 should pay off is concept prompts and harder phrases ("the red cup next
    to the scissors", "all packages"). Those weren't tested here.
  * Suggestion: keep SAM 3.1 as the default only if those prompts matter. Otherwise flip
    the default back to `gdino-sam2`; that is a one-line change, and both stay available.
* **Conveyor loop: YOLOE-26m + FFS, segmentation only in the loop.**
  * It is promptable, which YOLO26-seg isn't, and finds large objects (remote, tape, box)
    reliably at 17 ms.
  * Its 62 % recall on small desk objects says it should be **validated on real packages
    on the conveyor** before it's trusted.
  * If recall on packages is poor, the next step is fine-tuning YOLOE on a few hundred
    labelled conveyor frames. I have not done this, and will ask first, as instructed.
  * Run grasp sampling only on the frame that triggers a pick.
  * Expect 8–11 FPS, bounded by FFS. A lower-resolution or smaller FFS checkpoint
    (`20-30-48`, 4 iterations) is the lever if more FPS is needed.
* **Depth: FFS stays the default for both paths**, with CREStereo selectable.

## 9. Not done or blocked

* Nothing was blocked: access to the SAM 3.1 weights was already granted.
* **Not tested:** packages on a real conveyor; SAM 3.1 video tracking (multiplex), which is
  only needed if the loop moves from per-frame detection to tracking; MobileCLIP2's licence.
* **Not measured cleanly:** both paths resident together, because a game started on the GPU.
