# Test report: GraspGen-X grasping and FoundationPose 6D pose, against Contact-GraspNet and the analytic sampler

Branch `grasp-pose` (from `trt-perception` 84d0149), 2026-11-10. Author: Tara. No robot motion,
no bring-up, no CAN. Grasp quality is measured offline, without moving anything.

## Summary

* **There are three grasp sources, not two.** The live path never ran Contact-GraspNet:
  `perceive.capture` / `auto_session` call `compute_grasp --no-cgn`, and grasps came from the
  analytic antipodal sampler (`pipeline/grasp_sampler.py`). Contact-GraspNet had not run on this
  machine at all (DECISIONS D1). **I got it running** for this comparison (§2.3), so all three
  are measured on the same frames.
* **GraspGen-X exists as named.** It is NVlabs/GraspGenX ("GraspGen-X: Cross-Embodiment 6-DOF
  Diffusion-based Grasping", CVPR 2026, [arXiv 2606.00998](https://arxiv.org/abs/2606.00998),
  [project page](https://graspgenx.github.io)). It is now the default grasp source;
  `OPENARM_GRASP_SOURCE=analytic|cgn` switches back.
  * It supports the OpenArm jaw without retraining: it conditions on the gripper's swept volume.
  * Its official TensorRT path (Torch-TensorRT FP16 on the diffusion denoiser) is the default.
* **Speed, per frame with all objects** (N = 42, 3 warm-up frames excluded; median):

  | | grasps alone | end to end (SAM 3.1 TRT + FFS TRT + grasps) |
  |---|---|---|
  | analytic sampler | 74 ms | 303 ms |
  | Contact-GraspNet | 927 ms | not measured as one chain |
  | GraspGen-X TensorRT | 851 ms | 1121 ms |
  | GraspGen-X PyTorch | 1057 ms | 1350 ms |

  TensorRT makes GraspGen-X about 20 % faster. It is still about 11× slower than the analytic
  sampler, at about 175 ms per object.
* **Grasp quality.** On the 4 objects at the calibrated head pose (the remote ×2, the tape, the box):

  | | grasps kept by the pipeline's own guard chain | reachable with droop compensation (top 10 per object) | jaws across the remote's short axis (median) |
  |---|---|---|---|
  | GraspGen-X | ~165 | 9–11 / 40 | 9–14° |
  | analytic sampler | 9 | 6 / 9 | 1.5–3.3° |
  | Contact-GraspNet | 236 | **0 / 40** | 52–53° |

  * GraspGen-X gives roughly 10× more reachable candidates than the analytic sampler, but needs
    the existing guards to filter them.
  * On the 97 objects in live captures **no method** passes the guards in useful numbers: the
    live head pose is not the calibrated one, and the objects are out of reach (§4.3).
* **FoundationPose works in model-based mode** with a mesh: the remote as a 114 × 34 × 11 mm box.
  * Registration takes 1.49 s on PyTorch and 0.67 s on TensorRT FP16; tracking takes 22.7 ms
    and 15.4 ms per frame.
  * Remote pose against independent references (§5.2):
    * long axis within 0.5–1.5° of the mask axis;
    * silhouette IoU with the SAM 3.1 mask 0.84–0.88;
    * bottom face −7.6 mm and +0.9 mm from the support plane.
  * TensorRT **does not hold parity in every case**: registration differs by 6.0 mm on one
    capture, and live tracking drifts with an approximate mesh. **PyTorch stays the default**
    (`OPENARM_POSE_RUNTIME=trt` to opt in).
* **GPU memory:** SAM 3.1 + FFS + GraspGen-X + FoundationPose **do not fit together** on the
  10 GB card.
  * SAM 3.1 + FFS + GraspGen-X take 6.85 GB; adding FoundationPose runs out of memory.
  * The working arrangement segments once, closes SAM 3.1, then tracks: FFS + GraspGen-X +
    FoundationPose peak at 8.84 GB.
* **Recommendation (§8):**
  * Keep **GraspGen-X (TensorRT) as the default** for open-vocabulary picks: more reachable,
    well-oriented candidates.
  * Keep the **analytic sampler** for the conveyor loop and any time budget under 0.5 s.
  * Contact-GraspNet should not be used: none of its grasps were reachable.

## 1. What exists, officially

| model | as named? | source used | weights | licence |
|---|---|---|---|---|
| **GraspGen-X** | yes: NVlabs/GraspGenX, CVPR 2026. The successor of GraspGen (NVlabs 2025), which trains one model *per gripper*; GraspGen-X is one model for any gripper | github.com/NVlabs/GraspGenX `b942909` | HF `adithyamurali/GraspGenXModel` (`release/gen/epoch_736.pth` 1.21 GB, `release/dis/epoch_1056.pth` 0.48 GB), the source the README names; fetched with `huggingface_hub`, no token | code **Apache-2.0**; checkpoints **NVIDIA Open Model License** (commercial use allowed under its terms) |
| **FoundationPose** | yes: NVlabs/FoundationPose, CVPR 2024 | github.com/NVlabs/FoundationPose `a1b694b` | the README's Google Drive folder: refiner `2023-10-28-18-33-37` (68 MB), scorer `2024-01-11-20-02-45` (190 MB) | **NVIDIA Source Code License, non-commercial: "research or evaluation purposes only"** |
| nvdiffrast (FoundationPose renderer) | NVlabs | built from source | — | **NVIDIA Source Code License, non-commercial** |
| pytorch3d | Meta | built from source | — | BSD |
| Contact-GraspNet | NVlabs (in repo) | repo submodule, copied and rebuilt outside | repo checkpoints | **NVIDIA Source Code License, non-commercial** (`contact_graspnet/License.pdf`) |
| analytic sampler | ours | `pipeline/grasp_sampler.py` | — | ours |

**Commercial-use flag:**
* FoundationPose, its renderer nvdiffrast, Contact-GraspNet and (from earlier reports)
  Fast-FoundationStereo are research or evaluation only.
* GraspGen-X (Apache code, NVIDIA Open Model License weights), SAM 3.1 (SAM License) and the
  analytic sampler do not carry that restriction.
* A commercial deployment would need NVIDIA's commercial routes for pose and depth.

### 1.1 Grippers and the OpenArm jaw

* **Supported grippers:**
  * GraspGen (2025) ships separate per-gripper models: Franka Panda, Robotiq 2F-140 and a
    suction cup.
  * GraspGen-X ships configs for 26 real grippers (`gripper_descriptions` dataset:
    `franka_panda`, `robotiq_2f_85`, `robotiq_2f_140`, `robotiq_hande`, `onrobot_RG2/RG6`,
    `schunk_wsg50`, `dh_ag95`, `piper_hand`, `xarm_hand`, …) and generalises to new ones from
    their **swept volume**.
* **OpenArm v10 mapping** (`pipeline/graspgen_worker.py`), measured from the URDF and collision
  meshes:
  * TCP (`openarm_left_hand_tcp`) at z = 90 mm in the hand frame;
  * fingers 85 mm long (z 15.6–100.5 mm) and 61 mm wide;
  * maximum gap 84 mm (prismatic 0–0.044 m per finger).
* **The config passed to GraspGen-X** (via its own `make_sweep_volume_gripper_info`; no URDF
  wizard, no retraining):
  * type `parallel_2f`;
  * open sweep box 84 × 40 × 30 mm centred on the TCP; half-open box 42 × 40 × 30 mm;
  * fingertip depth 90 mm.
* **Frames.** GraspGen-X uses +Z approach and +X closing, the same convention as
  Contact-GraspNet and the analytic sampler.
  * Its poses are moved to the TCP (`@ Trans(0, 0, 0.090)`) and stored in the existing
    `grasps.json` convention.
  * Downstream, `grasp_select.R_CGN_TO_TCP` (Arjun's fix) rolls +X closing onto the OpenArm jaws'
    +Y, unchanged.
  * Contact-GraspNet poses are moved from its gripper base to the contact centre
    (`@ Trans(0, 0, 0.1034)`) for the comparison.

### 1.2 What FoundationPose needs per object

* **Model-based mode (built) needs a mesh in metres.** `pipeline/pose.py` writes box meshes from
  measured dimensions:
  * `remote`: 114 × 34 × 11 mm. The footprint is the user's; the 11 mm height is the earlier
    estimate, not caliper-measured.
  * `box:L×W×H`: any package with tape-measured dimensions.
* **Model-free mode** (reference views → BundleSDF neural object, needs kaolin and
  `bundlesdf/mycuda`) is **not built**.

| object | supported? | why |
|---|---|---|
| remote | **yes** | box mesh from known dimensions |
| packages / boxes | **yes, given L×W×H** | box mesh |
| tape | no | no measured geometry (outer/inner diameter, height). A ring mesh from measurements would work |
| scissors | no | no CAD; thin and articulated |
| red lotus cups | no (only an approximate proxy for timing, §5.3) | no CAD; a 78 × 78 × 45 mm box proxy gives FPS and translation jitter, not accuracy |

## 2. Setup and build (outside the repo, nothing system-wide, no sudo or apt, no Docker)

Memory rules after the 05:21 OOM:
* `/tmp` (RAM-backed) cleared: 6.4 GB freed;
* all build temporaries in `~/Projects/Work/grasp-candidates/tmp`;
* `MAX_JOBS=4`, `NVCC_THREADS=1`, one extension at a time;
* `free -g` checked before each heavy step: available RAM stayed at 16–19 GB.

### 2.1 GraspGen-X (uv venv, Python 3.12, torch 2.6.0+cu126, Torch-TensorRT 2.6.1, TensorRT 10.7)

```bash
cd ~/Projects/Work/grasp-candidates && git clone https://github.com/NVlabs/GraspGenX.git && cd GraspGenX
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# TensorRT 10.7 wheels fetched over IPv4 (pypi.nvidia.com is ~0.3 MB/s over IPv6 here) into a disk folder, then:
NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=1 uv pip install --python .venv/bin/python --find-links <wheels> \
    --extra-index-url https://download.pytorch.org/whl/cu124 -e ".[tensorrt]" torch==2.6.0 torchvision==0.21.0
# weights: the official HF repos (no git-lfs here, so via huggingface_hub, token disabled)
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv/bin/python -I -c "from huggingface_hub import snapshot_download as s; \
  s('adithyamurali/GraspGenXModel', local_dir='ext/graspgenx_checkpoints', token=False)"
```

TensorRT: GraspGen-X's own `accelerate_sampler` compiles the diffusion denoiser with
Torch-TensorRT FP16. It is cached in `GraspGenX/ext/trt_engines`; the first start compiles
(about 30 s), later starts load in about 8 s. Rebuild with
`python3 scripts/build_trt_engines.py --step graspgen-engine`. The point-cloud backbone stays in
PyTorch, as the authors note: its sparse ops have no TensorRT equivalent.

### 2.2 FoundationPose (conda env `foundationpose`, Python 3.11, torch 2.6.0+cu124)

```bash
conda create -p ~/miniconda3/envs/foundationpose -c conda-forge -c nvidia python=3.11 pip cmake ninja eigen \
    boost-cpp pybind11 cxx-compiler gxx_linux-64=12 cuda-nvcc=12.4 cuda-cudart-dev=12.4 cuda-libraries-dev=12.4
E=~/miniconda3/envs/foundationpose
$E/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
$E/bin/python -m pip install -r FoundationPose/requirements.txt gdown
export CUDA_HOME=$E TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=4 NVCC_THREADS=1 TMPDIR=~/Projects/Work/grasp-candidates/tmp \
       CPATH=$E/targets/x86_64-linux/include LIBRARY_PATH=$E/targets/x86_64-linux/lib:$E/lib \
       CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++
$E/bin/python -m pip install --no-build-isolation ./nvdiffrast ./pytorch3d   # official clones, one at a time
(cd FoundationPose/mycpp && mkdir build && cd build && cmake .. -DCMAKE_PREFIX_PATH=$E && cmake --build . -j4)
(cd FoundationPose/weights && $E/bin/gdown --folder https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i)
```

The CUDA 12.4 compiler lives inside the conda env, not system-wide. The system CUDA 13.1 is not
used.

**TensorRT** (`pipeline/fp_trt.py`). NVIDIA ships its own FoundationPose TensorRT engines only
inside Isaac ROS (ROS 2 + Docker), so I did my own export of the two networks:
* ONNX opset 17 with dynamic batch, FP16 engines for batch 1–128, TensorRT 10.16 from the cached
  pip wheels.
* Three export problems were fixed, each checked against the original forward pass (max
  difference 0 and 1.5e-5):
  * the fused `nn.TransformerEncoderLayer` fast path has no ONNX export;
  * `x[:bs]` cat-then-slice baked the batch size in;
  * `nn.MultiheadAttention` reshapes baked the sequence length in.
* **Not done:**
  * FP32 engines: TensorRT finds no implementation for the refiner's transformer at batch 256.
  * Batch 256: its 1 GB context reservation per engine ran out of memory next to SAM 3.1 + FFS,
    hence the 128 cap.

```bash
python3 scripts/build_trt_engines.py --step fp-onnx && python3 scripts/build_trt_engines.py --step fp-engine
```

Build: 89 s and 82 s; engines 34.5 MB and 32.3 MB, in `weights/trt/` (git-ignored).

### 2.3 Contact-GraspNet, rebuilt (it did not run on this machine before)

* **venv:** `.venv-cgn`, Python 3.11, `tensorflow[and-cuda]==2.15.1`, pip CUDA 12.2 libraries.
* **Ops:** the PointNet2 TF ops compiled by `scripts/build_cgn_tf215_ops.sh`:
  * against TF 2.15 with the conda-env nvcc 12.4, sm_86, one op at a time;
  * in a **copy** of the submodule (`grasp-candidates/contact_graspnet_tf215`; the repo submodule
    is untouched);
  * `Status::OK()` patched to `OkStatus()` in the copy.
* **Two caveats:**
  * Asynchronous launches abort TF on multi-object scenes ("Unexpected Event status: 1"), so it
    runs with `CUDA_LAUNCH_BLOCKING=1`. That is synchronous launches, which can only make it
    slower.
  * With the repo's thresholds (`first_thres` 0.15, `second_thres` 0.10) it keeps **0 grasps**
    on FFS depth, so the comparison uses 0.05 / 0.05.
* The conda envs `cgn` / `contact_graspnet_env` and `Grounded-SAM-2/.venv` are unchanged.

## 3. Timing

* **Frames:** 21 captures (the 18 of the TensorRT report plus 3 fresh live ones) × 2 repeats =
  **N = 42 frames per method**, after **3 warm-up frames** (excluded, listed).
* **Inputs:** each frame uses its SAM 3.1 masks and FFS depth, and all objects in it (1 to 9).
* **Process model:** every model runs in its own persistent process, with the model loaded once.
* **Timing method:** network stages are timed with CUDA synchronisation inside the workers; the
  client measures wall time.

### 3.1 Grasp generation alone (all objects in the frame), ms per frame

| method | N | mean | median | std | min | max | warm-up (excluded) | per object (mean) |
|---|---|---|---|---|---|---|---|---|
| analytic sampler | 42 | 78.5 | 73.8 | 32.8 | 15.9 | 150.6 | 41, 41, 40 | 17 |
| Contact-GraspNet (TF 2.15, synchronous launches) | 42 | 911.0 | 927.3 | 395.6 | 163.6 | 1654.6 | 1193, 359, 355 | — (whole scene, local regions) |
| GraspGen-X PyTorch | 42 | 1030.4 | 1056.8 | 451.7 | 212.3 | 1932.3 | 465, 464, 455 | 216 |
| **GraspGen-X TensorRT (default)** | 42 | 828.6 | 851.5 | 359.2 | 170.2 | 1509.3 | 363, 347, 343 | 174 |

* **Contact-GraspNet:** network inference is 906.8 ms of this; building the point cloud takes
  4.2 ms.
* **GraspGen-X:** per object it runs the GraspMoE planner (diffusion plus OBB candidates,
  discriminator scoring, outlier removal, top 60), then a width estimate per pose.
* **Start-up** (once per process): GraspGen-X 6.7 s (PyTorch) and 7.9 s (TensorRT, engine from
  cache). In the one-shot `compute_grasp` CLI this start-up is paid per call, about 12 s for
  9 cups.

### 3.2 End to end: SAM 3.1 TRT → FFS TRT → grasps, ms per frame (persistent workers)

| grasp source | N | segmentation median | FFS median | grasps median | **end to end** mean / median / std / min / max | warm-up |
|---|---|---|---|---|---|---|
| analytic | 42 | 183.9 | 39.4 | 78.6 | 299.1 / **302.7** / 24.9 / 241.3 / 342.9 | 277, 263, 257 |
| **GraspGen-X TRT** | 42 | 183.5 | 41.4 | 897.0 | 1093.1 / **1120.6** / 383.5 / 416.9 / 1896.3 | 645, 568, 582 |
| GraspGen-X PyTorch | 42 | 190.5 | 43.1 | 1112.8 | 1335.6 / **1350.0** / 497.7 / 463.2 / 2403.9 | 704, 706, 706 |
| Contact-GraspNet | — | — | — | — | not timed as one chain; its stages sum to about 184 + 41 + 927 ≈ 1150 ms, plus TF start-up per call in the current subprocess design | — |

**Live check.** 3 fresh captures (`20261110_055219`, `055301`, `055341`; 9 red cups each)
through `compute_grasp` with the new defaults:
* segmentation 152 ms, FFS 46 ms (32 ms network);
* 540–542 GraspGen-X grasps written to `grasps.json`.

### 3.3 FoundationPose (the remote, recorded captures 020554 and 075536)

| runtime | registration (5 iterations) N / mean / median / std / min / max | tracking (2 iterations) N / mean / median / std / min / max |
|---|---|---|
| PyTorch (default) | 12 / 1487.8 / **1485.9** / 8.4 / 1475.3 / 1502.3 ms | 60 / 23.0 / **22.7** / 1.4 / 20.2 / 25.9 ms |
| TensorRT FP16 (opt-in) | 12 / 669.8 / **669.9** / 4.0 / 663.4 / 676.3 ms | 60 / 15.7 / **15.4** / 1.0 / 14.0 / 18.1 ms |

**Live tracking** (`pipeline.pose`, Jetson stream, 25 s; the red cup with the box proxy; FFS
TensorRT depth each frame; first 5 frames excluded):

| runtime | N | loop mean / median / std / min / max (ms) | FPS | pose step median | registration |
|---|---|---|---|---|---|
| PyTorch | 323 | 76.2 / 76.3 / 3.7 / 67.6 / 94.9 | 13.1 | 27.3 ms | 1960 ms |
| TensorRT | 365 | 67.6 / 67.0 / 5.0 / 58.4 / 108.8 | 14.8 | 18.3 ms | 1074 ms |

**Conveyor loop with tracking** (`conveyor_loop --track-object box:78x78x45`, YOLOE-26m + FFS
TRT + FoundationPose PyTorch, 20 s):
* At the default YOLOE confidence 0.25 there were no cup detections, so nothing to track
  (14.9 FPS).
* At 0.10: 9.3 FPS, 105 ms per frame, pose every frame.

## 4. Grasp quality, without motion

**Method.** Per object and method (`docs/grasp_pose_quality.csv`, 404 rows: 101 objects × 4 methods):
* **Grasps kept by the pipeline's own guards:** `perceive.raise_thin_grasps`, which ranks, lifts
  thin-object grasps and applies the table guard. Applied with the default workspace box and with
  a wide reach-agnostic box (x 0.05–0.90, y ±0.70 m). The table top is this capture's own fit.
* **Raw `check_target`:** before the lift.
* **Width:** closing width (`estimate_width_for_pose`) minus the object's minor extent (mask
  points, PCA, 1st–99th percentile).
* **Collision:** scene points (table and other objects, not the target, from FFS depth) inside
  the OpenArm finger and palm boxes, for the top 20 poses. A pose counts as collision-free at
  ≤ 20 points.
* **Reachability:** `GravityModel.compensate(T, orient=True)` finds a droop-compensated IK
  solution, top 10 poses per object.

### 4.1 At the calibrated head pose (recorded captures: remote ×2, tape, box; 4 objects)

| method | grasps per object (median) | kept by guard chain, default box / wide box | wide-box share (mean) | width − object (median) | over 84 mm | collision-free top 20 | **reachable with droop, top 10** |
|---|---|---|---|---|---|---|---|
| Contact-GraspNet | 114.5 | 155 / 236 | 0.58 | no width (it emits none) | — | 0.36 | **0 / 40** |
| analytic | 2 (2 of 4 objects get any) | 9 / 9 | 1.00 | +3.2 mm | 0 % | 0.00 | **6 / 9** |
| GraspGen-X PyTorch | 60 | 156 / 166 | 0.69 | −11.1 mm | 21 % | 0.38 | **11 / 40** |
| GraspGen-X TRT | 60 | 159 / 165 | 0.69 | −12.9 mm | 22 % | 0.36 | **9 / 40** |

**The remote's jaw alignment** (`docs/grasp_pose_jaw_alignment.json`), against the mask's own
axis. On 020554 that axis is 91.5°, the known −88° up to sign; on 075536 the remote lies rotated
to −176.7°:

| method | 020554: median deviation / within 15° | 075536: median deviation / within 15° |
|---|---|---|
| Contact-GraspNet | 52.2° / 22 % | 52.9° / 6 % |
| analytic | 1.5° / 100 % (4 grasps) | 3.3° / 100 % (5 grasps) |
| GraspGen-X PyTorch | 11.5° / 57 % | 11.8° / 60 % |
| GraspGen-X TRT | 14.0° / 50 % | 9.0° / 68 % |

**Reading:**
* **Contact-GraspNet:** many poses, but none reachable with droop compensation, and its jaws are
  mostly misaligned with the remote.
* **Analytic sampler:** few poses, nearly all well aligned and reachable, but it gives *no*
  grasp on 2 of the 4 recorded objects (the tape and the box). GraspGen-X's reachable
  grasps are on the remote (9–10) and the tape (1); none on the box, for any method.
* **GraspGen-X:** grasps on every object, and about 10× the analytic sampler's reachable count
  on this set (9–11 vs 6). It also proposes some poses wider than the jaw (21 %), which the
  guards filter.
* **Width estimate:** for GraspGen-X it is narrower than the object's PCA minor extent (−11 to
  −13 mm), because it measures the visible slab at the grasp point. It is not a measured contact
  width.

### 4.2 Collision check caveat

The finger and palm boxes are approximate (from the collision meshes). The "collision-free"
share counts only points not on the target object. It does not model the object's own geometry
between the jaws beyond the width estimate.

### 4.3 Live captures (97 objects: cups, scissors, cup and box on 2026-11-09/10)

* **Guards:** every method has under 3 % of poses kept by the guard chain, and **0–11 reachable
  out of 1,000+** checked.
* **Two reasons, neither the grasp source's fault:**
  1. The live head pose differs from the calibrated one (desk fits at about 250 mm in the body
     frame, against 212–224 mm), so body-frame poses are wrong by centimetres.
  2. Most objects sit at x 0.40–0.73 m, beyond the arm's reach envelope (default box x ≤ 0.34 m).
* **Usable live numbers:** grasps per object, timing and widths only. Guard and reach shares
  there are not evidence for or against any method.

## 5. Pose

### 5.1 TensorRT vs PyTorch parity (remote, true mesh)

| capture | registration: TRT − PyTorch | tracking drift after 40 frames (PyTorch / TRT) |
|---|---|---|
| 20261105_020554 | **0.13 mm, 0.16°** | 0.80 mm, 3.18° / 0.63 mm, 1.10° |
| 20261101_075536 | **5.95 mm, 1.34°** | 0.25 mm, 1.36° / 0.18 mm, 0.87° |

Tracking matches. Registration differs by 6 mm on 075536 (likely a different hypothesis winning
the FP16 scorer; not proven). Live, with the mismatched cup proxy, TRT tracking wandered (§5.3)
where PyTorch did not. **Verdict: PyTorch stays the default; TensorRT is opt-in.**

### 5.2 Remote pose against independent references (`docs/grasp_pose_posecheck.json`)

| check (reference) | 020554 PyTorch / TRT | 075536 PyTorch / TRT |
|---|---|---|
| silhouette IoU of the projected 114 × 34 × 11 mm box vs the SAM 3.1 mask | 0.880 / 0.881 | 0.842 / 0.842 |
| long axis vs the mask's principal axis | 0.5° / 0.9° | 1.5° / 1.4° |
| long axis vs the known −88° (020554 only) | 1.0° / 1.4° | n/a (remote rotated) |
| thin axis vs the support-plane normal | 2.0° / 2.1° | 4.3° / 4.4° |
| bottom face vs the local support plane (FFS depth) | **−7.6 / −7.8 mm** | +0.9 / +0.8 mm |

**What these support:**
* Orientation (yaw and tilt) is right to within a few degrees.
* On 075536 the box sits on its support to within 1 mm.
* On 020554 the box is estimated 7.6 mm *into* the table.

**What cannot be validated without ground truth:** absolute position. The 11 mm height of the
mesh is unmeasured, and the 020554 support plane comes from the same FFS depth. So that −7.6 mm
mixes depth bias near the table, the mesh height and pose error, and I cannot separate them. A
caliper height for the remote and a fiducial would.

### 5.3 Static-scene jitter (live, red cup, 78 × 78 × 45 mm box proxy)

| runtime | translation std x / y / z (mm) | max deviation from the mean | rotation from the first frame (median / p95) |
|---|---|---|---|
| PyTorch | 2.21 / 2.75 / 1.74 | 15.5 mm | 33.7° / 43.0° |
| TensorRT | 21.6 / 30.6 / 6.6 | 67.0 mm | 24.8° / 32.8° |

* The cup is round, and the box proxy does not match its shape, so rotation is not meaningful
  here.
* Translation jitter with PyTorch is about 2–3 mm. TensorRT is unstable under this model mismatch,
  although it matches PyTorch to sub-millimetre with the true mesh (§5.1).
* Real jitter needs a mesh of the tracked object.

## 6. GPU memory (10 GB RTX 3080, desktop baseline about 1.1 GB)

| resident set | peak |
|---|---|
| SAM 3.1 TRT + FFS TRT + GraspGen-X TRT, after a full cycle | 6,857 MiB |
| + FoundationPose (PyTorch): registration | **out of memory** (needed about 300 MB more; total at 9.6 GB) |
| SAM 3.1 TRT + FFS TRT + FoundationPose TRT (batch 256 engines): live tracking | **out of memory** (FoundationPose TRT process about 4 GB) |
| **FFS TRT + GraspGen-X TRT + FoundationPose PyTorch** (SAM 3.1 closed after segmenting) | **8,841 MiB** |
| Contact-GraspNet process (TF) | 414 MiB peak allocation |
| GraspGen-X worker | 590 MiB torch peak |
| FoundationPose worker | 2,621 MiB (PyTorch) / 2,310 MiB (TRT), torch peak |

`pipeline.pose` therefore segments the first frame, closes SAM 3.1, and then tracks. All four
models cannot be resident on this card.

## 7. Files, commands

**New:**
* `pipeline/graspgen.py`: grasp-source switch and GraspGen-X client;
* `pipeline/graspgen_worker.py`: GraspGenX venv worker, OpenArm sweep volume;
* `pipeline/pose.py`: FoundationPose client, meshes, live CLI;
* `pipeline/pose_worker.py`: foundationpose-env worker;
* `pipeline/fp_trt.py`: FoundationPose ONNX/TRT;
* `scripts/bench_grasp_pose.py`, `scripts/cgn_bench_tf215.py`, `scripts/build_cgn_tf215_ops.sh`;
* `tests/test_grasp_pose.py`.

**Changed:**
* `pipeline/grasp_sampler.py`: `sample_mask` dispatches by source, falling back to analytic if
  GraspGen-X is unavailable; the old function is `sample_mask_analytic`;
* `pipeline/grasp_pipeline.py`, `pipeline/compute_grasp.py`: `--grasp-source`, writing
  `grasps.json`, `meta.json` `grasp_source`;
* `pipeline/conveyor_loop.py`: `--track-object`;
* `scripts/build_trt_engines.py`: `fp-onnx`, `fp-engine`, `graspgen-engine`;
* `tests/test_grasp_sampler.py`: tests the analytic sampler by name.

`pipeline/perceive.py` (untracked, other people's work) is **unchanged**:
`perception_from_run` picks up GraspGen-X through `sample_mask`.

```bash
# capture -> SAM 3.1 TRT -> FFS TRT -> GraspGen-X TRT grasps.json (all defaults)
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "remote control." --jetson 192.168.50.168 --no-cgn
OPENARM_GRASP_SOURCE=analytic ...        # or --grasp-source analytic; Contact-GraspNet: --cgn-python <TF 2.15 venv>
OPENARM_GRASPGEN_RUNTIME=pytorch ...     # GraspGen-X denoiser on PyTorch
# 6D pose + tracking, live, logs pose (camera and body) and FPS
Grounded-SAM-2/.venv/bin/python -m pipeline.pose --object remote --prompt "remote control." --duration 30 --log outputs/pose/remote.csv
OPENARM_POSE_RUNTIME=trt ...             # FoundationPose TensorRT (opt-in)
# conveyor loop with tracking
sam3/.venv/bin/python -m pipeline.conveyor_loop --classes "cardboard box." --track-object box:300x200x150 --conf 0.10
# rebuild / benchmark
python3 scripts/build_trt_engines.py --step fp-onnx && python3 scripts/build_trt_engines.py --step fp-engine
bash scripts/build_cgn_tf215_ops.sh
python3 scripts/bench_grasp_pose.py --all
```

**Tests:** `tests/test_grasp_pose.py` + `tests/test_grasp_sampler.py`, 16/16 passing, including a
GPU test that GraspGen-X remote grasps are orthonormal, ≤ 104 mm wide and on the object.

## 8. Recommendation

* **Default grasp source for open-vocabulary picks: GraspGen-X, TensorRT.**
  * At the calibrated pose it gives candidates on every object, about 10× the analytic sampler's
    reachable count, and jaws mostly across the remote's short axis.
  * Cost: about 0.85 s per frame, about 1.1 s end to end. That fits a pick decision, not a
    streaming loop.
  * Keep the guards; they reject the over-wide and table-penetrating poses.
* **Analytic sampler:** keep it as the fast fallback (74 ms) and for the conveyor loop. Its poses
  are excellent when it finds any, but on half the recorded objects it found none.
* **Contact-GraspNet: retire it.**
  * It now runs, but needs synchronous launches and lowered thresholds.
  * 0 of 40 top grasps were reachable with droop compensation, and its jaws are ~52° off the
    remote's short axis.
  * It is non-commercial.
* **FoundationPose:**
  * Use it on PyTorch for objects with a measured mesh (the remote, boxes). Registration 1.5 s,
    tracking 23 ms.
  * TensorRT (0.67 s / 15 ms) stays opt-in until registration parity holds on more scenes.
  * It cannot share the card with SAM 3.1, so segment, close SAM 3.1, then track.
* **Before trusting any grasp numbers from the live view:** recalibrate the hand-eye at the
  current head pose (desk at 250 vs 224 mm), and put objects inside reach (x ≤ 0.34 m).

## 9. Not done, and why

* **FoundationPose model-free mode:** not built (needs kaolin and BundleSDF's `mycuda`; no
  reference views captured). Tape, scissors and cups have no meshes.
* **FoundationPose FP32 TensorRT:** the TensorRT 10.16 builder finds no implementation for the
  refiner transformer at batch 256.
* **INT8:** not attempted (no calibration set).
* **Remote absolute pose, cup tracking accuracy:** need ground truth (caliper height, fiducial,
  meshes).
* **Contact-GraspNet end-to-end chain:** not timed as one process. Its runner is a per-call
  subprocess with TF start-up; stage sums are given.
