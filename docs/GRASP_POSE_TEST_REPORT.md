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
* **2026-11-10, table raised — see §10.** At the new height (0.2518 m, `config/static_scene.yaml`
  updated) the guard chain keeps grasps again (52 of 55 analytic, 1973 of 2145 GraspGen-X TRT), and
  live frames cost 147 ms (analytic) / 1775 ms (GraspGen-X TRT). Reach is the remaining blocker:
  objects sit at x 0.31–0.67 m against an envelope of x ≤ 0.34 m.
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

**Superseded for the current table: see §10** (rerun after the 2026-11-10 raise).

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

## 10. Table raised: rerun, 2026-11-10 (operator moved the table up)

Four fresh live captures at the new height (`20261110_074819`, `_074903`, `_074933`, `_075006`, SAM 3.1
TRT + FFS TRT, one prompt pass). Rerun by Bunty after the 5-hour usage limit stopped Tara's run before
the benchmark. Sections 3, 4, 5 and 8 describe the earlier geometry and stay as measured; this section
supersedes their live-capture numbers.

Not rerun here: **§5 pose and `posecheck`.** The new captures contain only the red flower (9 instances);
the remote, tape and box are not in that view, so there is no object with a mesh to register.

### 10.1 What the new height measures (`docs/grasp_pose_table_tableup.json`)

| | value |
|---|---|
| table top, 4 captures | 251.1, 252.5, 248.7, 253.1 mm (median **251.8 mm**, spread 4.4 mm) |
| camera-to-plane distance | 526–531 mm (was 649–656 mm in the 11-09/11-10 live captures) |
| plane fit rms | 1.3–3.2 mm; inlier share 0.22–0.47 |
| object tops (flowers) | 276–291 mm, centroids z 252–284 mm — they sit **on** the measured plane |
| distance from the body base | 327–678 mm, x 314–669 mm |

* **`config/static_scene.yaml` `table.top_z` changed 0.2240 → 0.2518** (operator approved the camera
  value; the guard would otherwise allow grasps 28 mm below the real surface).
  A tape check (`top_z = 0.697 − shoulder centre to table top`) still stands as the better source.
* **The previous live captures were geometrically wrong, not badly grasped.** `20261110_055219` fitted
  its plane at 112 mm with rms 0.7 mm and put the flowers at z 125–146 mm — about 140 mm below where
  the same objects read now. Every live number in §4.3 inherits that offset.

### 10.2 The guards now keep grasps (sum over 4 captures, 9 objects each)

| method | grasps | kept by guard chain, default box | kept, wide box | reachable with droop (top 10/object) |
|---|---|---|---|---|
| analytic | 55 | 6 | 52 | **9 / 55** |
| Contact-GraspNet | 1235 | 2 | 798 | 2 / 231 |
| GraspGen-X PyTorch | 2146 | 164 | 1964 | 9 / 360 |
| GraspGen-X TensorRT | 2145 | 162 | 1973 | **10 / 360** |
| hybrid (analytic → GraspGen-X fallback) | 1922 | 158 | 1764 | 10 / 334 |

Before the raise, on the 3 captures of `20261110_0521` (old CSV, `capture=fresh`): **0 kept** for every
method (analytic 0/57, CGN 0/713, GraspGen-X 0/1619). The cause was the workspace floor: with the plane
reading 112 mm, every candidate sat below `workspace_zmin`, so `raise_thin_grasps` rejected all of them.
That is now fixed by the geometry being right, and it is not evidence about any grasp source.

### 10.3 Reach is now the only blocker left

* Objects sit at x 0.31–0.67 m; the reach envelope is **x ≤ 0.34 m** (`pipeline/autonomy.py`). **2 of the
  9 flower positions** are inside it, so 16 % (analytic) and 3–4 % (GraspGen-X) of sampled grasps reach IK.
* The flowers are a poor quality object anyway: 78–86 mm minor axis against the **84 mm** jaw maximum.
* Next step that would actually move these numbers: put 3–4 objects inside x ≤ 0.34 m and rerun. Until
  then no method's reach share says anything about the method.

### 10.4 Timing (N = 8 frames = 4 captures × 2 reps, 3 warm-up frames excluded, median ms)

| method | grasps alone | end to end (SAM 3.1 TRT → FFS TRT → grasps) |
|---|---|---|
| analytic sampler | **147** | **373** |
| Contact-GraspNet | 1856 | not measured as one chain |
| GraspGen-X PyTorch | 2104 | 2372 |
| GraspGen-X TensorRT | 1775 | 1960 |
| hybrid (analytic → GraspGen-X) | 10053 | — |

**These are not a slowdown.** The §3 headline (74 ms analytic, 851 ms GraspGen-X TRT) was a median over
21 captures, 18 of them recorded board scenes, which are much cheaper. Re-measured on the same two
captures in the same session (`docs/grasp_pose_*_sanityab.*`): analytic 33.7 vs 36.0 ms on `020554` and
150.0 vs 144.8 ms on `055219`; GraspGen-X TRT 369.9 vs 351.4 ms and 1569.4 vs 1486.2 ms. So the machine
is unchanged, the difference is capture mix: **live captures cost about 150 ms (analytic) and 1.6–1.8 s
(GraspGen-X TRT) per frame**, and always did. GPU stage times vary ±15 % between sessions.

**The hybrid method as written is unusable:** 10.0 s per frame (max 14.6 s). Its reach test calls the
full droop-compensated IK on up to 10 candidates per object, and that costs **1.5 s per call** (measured,
16 calls on `074819`: median 1.48 s, max 1.85 s, 15 of 16 with no solution). It needs either the top 2
candidates only or a geometric reach test before IK.

### 10.5 Recommendation for the raised table

* **Keep the analytic sampler as the live default** at this geometry: 147 ms against 1775 ms for
  GraspGen-X TRT, with equal or better reachability (16 % vs 3 %).
* **Do not adopt the hybrid fallback** until its reach test is cheap.
* **Fix the object placement before judging any grasp source**, then rerun §10.2.

### 10.6 Files and commands

```bash
# rerun over the new captures (BENCH_CAPS/BENCH_TAG/BENCH_TABLE_TOP are the rerun overrides in the script)
BENCH_CAPS="20261110_074819,20261110_074903,20261110_074933,20261110_075006" \
BENCH_TAG=_tableup BENCH_TABLE_TOP=0.2518 \
  python3 scripts/bench_grasp_pose.py --step prep     # then cgn, grasps, e2e, analyse
```

* New data: `docs/grasp_pose_{quality,timing}_tableup.*`, `docs/grasp_pose_table_tableup.json` (no
  `posecheck_tableup`: §5 was not rerun).
* Timing A/B: `docs/grasp_pose_{quality,timing}_sanityab.*`.
* Tables take about 60 s each; `analyse` dominates at about 30 min because of the IK reach pass.
* Tests after the config change: 358 pass + 3 skipped in the ROS-free suite, 16 pass in the perception
  venv. `test_table_guard` and `test_auto_session` were updated with it: the repo scene is no longer compared to a hard-coded 0.2123 m,
  and the recorded-run tests set the copied scene to that capture's own 0.2128 m.
* **Flaky, not a regression:** `test_perception_from_recorded_run` fails about 1 run in 6 (5 of 6 pass
  standalone) because GraspGen-X's diffusion sampler sometimes returns a top grasp of 78.7 mm width where
  the test expects 30–60 mm for the 34 mm remote. Independent of the table height.

## 11. Paint brush, code review, cuRobo: rerun, 2026-11-12

Four fresh live captures with a paint brush on the table: `20261112_120645`, `_120708`, `_120730`,
`_120754` (SAM 3.1 TRT + FFS TRT, prompt `brush.`; `paint brush.` returns no detection, `brush.` scores
0.90). Every method ran on these four captures, with 1 warm-up frame excluded and 2 repeats, so N = 8 frames.
Planning only: no motion, no motors, no CAN.

### 11.1 Review of 3dc1b3f: findings

| # | finding | where (3dc1b3f) | status |
|---|---|---|---|
| 1 | **Flaky remote test, root cause.** GraspGen-X sees the object cloud alone, with no table, so it proposes horizontal and even upward approaches (tilt 92–175°) that close across the remote's 11 mm height. Its confidences barely separate grasps (0.85–0.95), and the output was ranked on confidence alone, so the top width varied 10–72 mm from run to run (5 of 12 runs outside 30–60 mm, not 1 in 6). | `pipeline/graspgen.py:171` | **fixed**: `filter_and_rank` (`graspgen.py:176`) drops approaches >45° from vertical and widths outside 4–80 mm, then ranks by confidence − 0.5 × (width − narrowest)/80 mm. Unseeded, 20 of 20 top grasps now fall in 30–60 mm (median 41 mm); the test passes 6 of 6 |
| 2 | Unseeded sampler: the diffusion, OBB jitter and gripper-point subsample draw from global RNGs | `pipeline/graspgen_worker.py:88-97` | **fixed**: per-request `seed` (default 0, `graspgen_worker.py:96`) |
| 3 | No jaw-width cap on GraspGen-X (the analytic sampler refuses >80 mm; GraspGen-X accepted anything) | `pipeline/graspgen.py:171` | **fixed** (in #1) |
| 4 | Shared GraspGen-X worker never closed (VRAM held for the process lifetime), and a dead worker was kept, so every later call failed with EOFError | `pipeline/graspgen.py:140` | **fixed**: `close_client()` + atexit (`graspgen.py:157,167`); dead worker restarted (`:151`) |
| 5 | Silent fallback: `sample_mask` fell back to analytic without saying so in the run record, and missed EOFError/BrokenPipeError | `pipeline/grasp_sampler.py:212`, `grasp_pipeline.py:267` | **fixed**: candidates tagged `fallback:analytic` (`grasp_sampler.py:220`); `meta.json` `grasp_source` records it (`grasp_pipeline.py:252`) |
| 6 | **Contact-GraspNet poses used as the TCP 103.4 mm short of the contact.** CGN writes its Panda gripper-base pose; `grasp_select`, `rank_candidates` and the guards read a grasp as the TCP. The benchmark corrected for it; the live `--cgn-python` path did not. Predates 3dc1b3f; the 3dc1b3f docstring claimed the CGN convention was TCP-centred | `pipeline/cgn_runner.py:171`, `graspgen.py:4-6` | **fixed**: `cgn_runner.py:181` moves poses onto the contact centre and writes `pose_origin: tcp`; raw poses stay in the `.npz`; docstring corrected |
| 7 | **FoundationPose TRT scorer split oversize batches.** ScoreNetMultiPair cross-attends over all N hypotheses; registration scores 252 hypotheses (checked: 42 views × 6 in-plane, none merged by clustering), and the 128-max engine chunked them, so each chunk was ranked against a different set. Likely cause of the 6 mm TRT disagreement in §5 | `pipeline/fp_trt.py:178` | **fixed**: N > 128 or L ≠ N runs the PyTorch scorer (`fp_trt.py:205`). Parity on the brush now 0.4–1.5 mm / 0.6° (§11.6) |
| 8 | Conveyor loop silently switched to GraspGen-X (0.2–1.8 s per object) when 3dc1b3f changed `sample_mask`'s default | `pipeline/conveyor_loop.py:181` | **fixed**: `--grasp-source analytic` default (`conveyor_loop.py:193`) |
| 9 | `--track-object` registered the mesh on `dets[0]`, whatever its class | `pipeline/conveyor_loop.py:188` | **fixed**: `--track-class`, best-scoring match (`conveyor_loop.py:134`) |
| 10 | FoundationPose: a failed `set_mesh` left the worker holding VRAM; relative mesh paths never resolved (the worker's cwd is the FoundationPose checkout) | `pipeline/pose.py:113,117` | **fixed** (`pose.py:114,119`); found when the brush mesh failed to load |
| 11 | 3dc1b3f's jaw mapping depends on Arjun's **uncommitted** `R_CGN_TO_TCP` fix; at HEAD it is identity, which closes the jaws 90° off | `pipeline/grasp_select.py:14` (HEAD) vs `:17` (working tree) | **not mine to commit**; it has to be committed before this branch is used on its own |
| 12 | Worker reads have no timeout (a hung worker blocks the caller) | `graspgen.py`, `pose.py` `_recv_exact` | **not fixed**, noted |
| 13 | FoundationPose tracking never re-registers after losing the object | `pipeline/pose.py`, `conveyor_loop.py` | **not fixed**, noted |

Checked and correct: the GraspGen-X frame (+X closing, +Z approach, same as the Franka example's 90° `grasp_to_tool_transform`), `fingertip_depth` = TCP 90 mm (the OBB branch anchors at `−depth`, so anchors land on the TCP), the TRT runtime label (the worker reports a fallback; the benchmark refuses a mislabelled runtime), and units throughout.

### 11.2 Geometry (`docs/grasp_pose_geometry_brush.json`, `grasp_pose_geometry_recheck1110.json`)

| | 11-10 captures, re-measured with the same code | 11-12 brush captures |
|---|---|---|
| table top, body z (plane median, x band ±25 cm around the object) | 0.240–0.247 m (spread 6.5 mm) | **0.2385 m** (0.2383–0.2389, spread **0.6 mm**) |
| table top at x 0.25–0.30 m (where the arm works) | 0.2379–0.2425 m | 0.2378–0.2385 m |
| `table_guard.fit_table` (horizontal fit, ±3 cm of 0.2518) | 0.2487–0.2531 m (→ the 0.2518 in the config) | 0.2388–0.2394 m |
| plane tilt in the body frame | 2.0–3.4° | 0.5–0.8° |
| camera-to-plane distance | 527–531 mm | 522–524 mm |
| plane normal vs optical axis | 30.5–32.3° | **33.5°** (56.17° head pitch predicts 33.8°) |

* **The table is 13.3 mm below the configured 0.2518 m.** I did not edit `config/static_scene.yaml`. In the arm's
  zone the table barely moved (0.238–0.243 then, 0.238 now). On 11-10 the plane was tilted 2–3° relative to the camera, so the
  horizontal guard fit read 0.25 m farther out. Today the plane is level and every method agrees.
  **Value to confirm: `table.top_z: 0.2385`.** A tape check (`0.697 − shoulder centre to table top`) at x ≈ 0.3 m
  settles it; a second tape reading at x ≈ 0.6 m would show whether the 11-10 tilt was the table or the head.
* **Hand-eye:** `hand_eye.yaml` equals the URDF camera chain exactly (0.0 mm, 0.0°): both are the same CAD
  model, so the comparison is not an independent check. The plane-normal angle matches the calibrated pitch to 0.3°
  (assuming a level table). Yaw and x/y translation are **not verified**: that needs the fiducial or arm-observed hand-eye test.
* **Brush (stereo, no caliper):** 213 mm long, long axis yaw 178° (pointing at the robot), bristle head + ferrule
  38–47 mm wide over the far half, handle **12.4–19 mm** wide over the near half, 7.5–9.6 mm tall (95th percentile).
  Every width is well inside the **84 mm** jaw (80 mm accepted). Centroid x **0.405 m**, x range 0.279–0.498 m:
  **the brush is outside the x ≤ 0.34 m envelope; only the handle tail (x 0.28–0.34) is inside.**
* The table measured 0.2385 m was used for every number below, passed explicitly (`BENCH11_TABLE_TOP` / geometry step).

### 11.3 cuRobo

* **What:** NVlabs/curobo `8991ec1` (after v0.9.0), **Apache-2.0** (commercial use allowed). Earlier cuRobo
  releases were under an NVIDIA non-commercial licence; this one is not. Installed in its own venv,
  `~/Projects/Work/grasp-candidates/curobo/.venv` (python 3.10, torch 2.11+cu128, 7.5 GB). Kernels JIT through
  Warp, so there was no nvcc build; `TMPDIR` was on disk, and free RAM stayed at 17–19 GB.
* **Robot model:** `scripts/curobo_robot.py` prunes `pipeline/model/openarm_v10_bimanual.urdf` to the left arm
  (7 joints) with the fingers welded at the 42 mm open command, and fits 98 collision spheres on 12 links (body, arm, hand, fingers).
  Joint limits are written as the pipeline's **normal branch minus the 0.03 rad margin**. cuRobo FK matches the
  droop model's FK to 0.0 mm on 20 random configurations.
* **World:** the table cuboid at the measured top (x 0.161–1.0, 15 cm thick), the camera head and faceplate as
  oriented boxes at their URDF pose, and the FFS cloud above the table as 2 cm voxel cuboids (356 on these
  captures), with the target's points (dilated mask, 2 cm radius) removed. Not modelled: the right arm.
* **Reach check, with droop consistent with the old one:** batched IK → the same fixed point as
  `GravityModel._fixed_point(orient=True)` (aim at T − e(q), ≤ 6 passes, seeded from the last q) → the same acceptance
  (≤ 5 mm + 1 mm/°, normal branch, 0.03 rad margin) → collision check of the **settled** configuration
  (q − dq). Plans run on commanded joints. The old solver stays: `GravityModel.compensate`.
* **Old IK vs cuRobo** (48 poses: 24 on the handle, 24 random over the table):

| | old (DLS + droop, 12 seeds) | cuRobo (batched) |
|---|---|---|
| time | **1463 ms per pose** (median, max 2.1 s) | **29 ms per pose** (48 in 1.40 s, incl. droop passes + collision) |
| raw IK only | — | 3.5 ms/pose kinematic, 11.7 ms/pose with the world (90-pose batch); ~130 / ~430 ms latency per 64-batch call |
| solutions | 12 / 48 | 11 / 48 |
| agreement | **47 / 48 (98 %)**; 1 pose the old solver accepts, cuRobo leaves at 5.1 mm residual | |
| both solved | settled poses differ 0.15–2.5 mm (median 0.42 mm); joints up to 27.5° apart (different but equivalent solutions) | |

  Before the branch limits, agreement was 41/48: cuRobo returns one best seed and 7 of the 12 old successes came back on the
  folded branch or riding a stop.
* **Reachability map:** a 2 cm voxel grid, x 0.20–0.50, y −0.20–0.30, z at the floor / +2 / +5 cm, × 6 jaw yaws
  × 2 tilts (14,976 cells, kinematic IK only, built in 37 s, lookup 15 µs). On 512 fresh random poses it misses
  **55 % of the reachable ones (16 of 29)**, with a 3 % false-positive rate. The branch-limited reachable set is too thin
  for a 2 cm / 30° grid. **Not adopted:** batched cuRobo makes a prefilter unnecessary at these candidate counts.
* **VRAM:** cuRobo IK 1.2 GB, + planner 0.33 GB (§11.7).

### 11.4 Benchmark (`docs/grasp_pose_timing_brush.csv`, `docs/grasp_pose_quality_brush.csv`)

**Timing, median ms (N = 8 frames = 4 captures × 2 reps, warm-up excluded; one object per frame):**

| method | grasps alone | end to end (SAM 3.1 TRT → FFS TRT → grasps) | notes |
|---|---|---|---|
| analytic sampler | **15.2** (mean 15.1, std 0.4, 14.7–15.7) | **191.7** (194.2 ± 7.3, 190.3–213.4) | 4 candidates per capture |
| Contact-GraspNet (TF 2.15) | 154.6 (156.1 ± 3.3, 153.3–164.1) | not measured as one chain | ~142 candidates |
| GraspGen-X PyTorch | 212.1 (212.6 ± 2.0, 210.0–215.5) | 393.3 (393.4 ± 3.6, 387.7–398.2) | 23–25 after the new filter (of ~60) |
| GraspGen-X TensorRT | 173.7 (173.5 ± 0.8, 172.0–174.7) | 365.7 (367.4 ± 4.1, 364.0–376.2) | same grasps as PyTorch |
| hybrid (analytic → GraspGen-X TRT; cuRobo reach test) | 226.7 (225.4 ± 5.2) strict guards; 1559 (1229 ± 583) relaxed | — | fell back to GraspGen-X on 8/8 frames |

**Before / after** (per frame, grasps alone, median ms):

| | §3 (11-09, mixed) | §10 (11-10, 9 flowers/frame) | §11 (11-12, 1 brush/frame) | §10 → §11 per object |
|---|---|---|---|---|
| analytic | 74 | 147 | 15.2 | 16 → 15 |
| Contact-GraspNet | 927 | 1856 | 154.6 | 206 → 155 |
| GraspGen-X PyTorch | 1057 | 2104 | 212.1 | 234 → 212 |
| GraspGen-X TRT | 851 | 1775 | 173.7 | 197 → 174 |
| hybrid | — | 10053 (old 1.5 s IK) | 226.7 (cuRobo) | — |

Per object, speed is unchanged; the per-frame drop comes from the capture mix (one object instead of nine). The hybrid's
10 s came from the old IK; with cuRobo its reach test costs about 0.65 s per call (64-pose padded batch, 6 droop passes, 356
voxels), and nothing reaches it under the strict guards.

**Quality, summed over the 4 captures** (strict = the pipeline's own guard chain at top 0.2385; relaxed = see below):

| method | candidates | guard, default box (x ≤ 0.34) | guard, wide box | cuRobo IK, no world | IK with world | droop-compensated | collision-free (settled) | planned | where |
|---|---|---|---|---|---|---|---|---|---|
| analytic | 16 | 0 | 0 (relaxed 6) | 0 | 0 | 0 | 0 | 0 | x 0.388, width 44–47 mm, jaw 2° off the short axis |
| Contact-GraspNet | 567 | 0 | 25 (relaxed 100) | 0 | 0 | 0 | 0 | 0 | x 0.44–0.46, tilted 35–40°, jaw 19–26° off |
| GraspGen-X PyTorch | 94 | 0 | 0 (relaxed 27) | 0 | 0 | 0 | 0 | 0 | x 0.38–0.44, width 53 mm, jaw 8° off |
| GraspGen-X TRT | 94 | 0 | 0 (relaxed 27) | 0 | 0 | 0 | 0 | 0 | identical to PyTorch |

* **Strict guards keep nothing from analytic or GraspGen-X.** `segment_geometry`'s object top (80th percentile)
  reads the brush **1–2 mm** above the table, so `raise_thin_grasps` refuses every pose as too thin (< 8 mm). FFS
  does not resolve the thin handle. **Relaxed** (labelled sensitivity: object top = 95th percentile, 7.5–9.6 mm,
  and a 5 mm minimum) lets 6–100 through per method.
* **Even relaxed, cuRobo finds none reachable:** every method puts its grasps at the ferrule or head, x ≥ 0.38 m,
  where nothing reaches. No method proposes a grasp on the reachable handle tail (x 0.27–0.35).
* **Jaw fit on the brush:** handle 12.4–19 mm, head 38–47 mm, jaw 84 mm: everything fits. Measured closing widths
  at the proposed poses: analytic 44–47 mm, GraspGen-X 53 mm, CGN 42–84 mm. Jaw alignment against the short axis:
  analytic 2.0°, GraspGen-X 8.0°, CGN 19–26° (medians).

### 11.5 cuRobo on the handle itself (probe)

Straight-down and 15°-tilted TCP poses along the brush centreline, every 10 mm, at the guard floor
(`workspace_zmin` 0.251 m), jaws across the handle ±15°, with the brush removed from the world (90 poses, capture `120645`):

* **Feasible (reachable, droop-compensated, settled pose collision-free): 26 / 90**, at **x 0.27–0.35 m** (4–5 of
  6 variants per x up to 0.30; 1–2 from 0.31 to 0.35; none from 0.36). Rejections: 54 unreachable, 10 droop not compensable.
* **MotionGen** (`plan_grasp`: home (0.30, 0.30, 0.30) top-down → pre-grasp 80 mm back along the approach →
  straight-line insertion → 80 mm lift): goal set of 8 → **3 / 3 planned**, 270–284 ms; single goals
  **7 / 8 planned**, 265–276 ms (one failed after 509 ms).
* **So the brush is graspable only by its handle tail**, about 60–70 mm of handle that a top-down grasp across the handle can
  reach. None of the four grasp sources targets that region.

### 11.6 FoundationPose on the brush (approximate mesh)

Mesh: **approximate, labelled** — two boxes from this run's stereo numbers (head + ferrule 107 × 45 × 10 mm,
handle 106 × 15 × 10 mm; `outputs/pose/meshes/brush_approx_2box.obj`, written by the benchmark). No caliper.

| | PyTorch | TensorRT (refiner + scorer engines; registration's 252 hypotheses exceed the 128 profile, so its scoring runs on PyTorch) |
|---|---|---|
| first-frame registration | 1602 ms (N = 11, 1583–1618) | **843 ms** (835–863) |
| tracking, static frame | 24.5 ms (N = 120) | **17.6 ms** |
| live tracking (FFS + FP, 20 s, 250 frames) | **12.8 FPS** (loop median 75 ms) | not run live |
| jitter, static (30 frames per capture) | 0.6–1.6 mm, 1.9–2.8° | 0.8–1.1 mm, 2.0–2.3° |
| jitter, live (body frame) | std x 0.88 / y 0.19 / z 0.69 mm; max 3.4 mm, 3.5° | — |
| TRT vs PyTorch registration | 0.4–1.5 mm, 0.6° (3 captures); one 180° roll about the long axis (a symmetry of the two-box mesh) | |

Consistency checks only, not ground truth: the long-axis yaw agrees with the mask PCA to 0.2–0.6°, with the handle end
the right way round. The mesh bottom sits 6–9 mm **below** the measured table and the pose is tilted 3–4.5°,
which fits a mesh too thick for what the stereo sees. Absolute accuracy needs a caliper-measured mesh or a fiducial.

### 11.7 VRAM (whole card, nvidia-smi, 10 GB RTX 3080; desktop 0.93 GB)

| loaded | card total |
|---|---|
| + SAM 3.1 TRT | 3.98 GB |
| + FFS TRT | 5.48 GB |
| + GraspGen-X TRT | 6.68 GB |
| + cuRobo IK (2 solvers + collision checker) | 7.85 GB |
| + cuRobo planner | **8.18 GB**: fits |
| + FoundationPose | **out of memory** at 9.8 GB: load FoundationPose in sequence (as `pipeline.pose` already does: SAM 3.1 closes before FP starts) |
| everything closed | 0.95 GB (no leak) |

### 11.8 Recommendation

* **Default grasp source:** keep the decision of §10.5 for this geometry. Analytic is fastest (15 ms) and best
  aligned (2°); GraspGen-X TRT gives more and more varied candidates at ~174 ms per object. On the brush no source
  produced a reachable grasp, so this scene does not separate them.
* **Use cuRobo for the reach check and planning** (`pipeline/curobo_reach.py`): 50× cheaper per pose than the old
  DLS, 98 % agreement, plus world collision on the settled pose and a full home → pre-grasp → grasp → lift plan in ~0.25 s.
  It fits next to SAM 3.1 + FFS + GraspGen-X TRT (8.2 GB). Wiring it into `auto_session` / `run_instruction` is not
  done (those files hold uncommitted user changes).
* **Hybrid:** usable now (227 ms per frame strict), but on this scene it always falls back, so it adds nothing here.
* **To pick the brush:** (1) confirm table `top_z` 0.2385; (2) either move the brush ≥ 70 mm toward the robot, or
  add a reach-aware target to the samplers (sample along the object only where cuRobo reaches; the handle tail
  is feasible today); (3) the object-height rule needs a real thickness: stereo reads the brush as 1–10 mm, so a
  thin-object policy or a measured height is needed before any guard-passing handle grasp exists.

### 11.9 Not verified

* Absolute hand-eye (yaw, x/y), the true brush dimensions, FoundationPose's absolute pose, and whether the 11-10 tilt was the table or the head.
* Right arm (not modelled in the cuRobo world; the brush is at y ≈ +0.007, the left arm's side).
* Plans are on commanded joints; collision on the predicted settled pose is checked at the grasp only, not along the path.
* Nothing was executed; plan success is the planner's own claim.

### 11.10 Files and commands

```bash
# cuRobo (once): venv + clone outside the repo, then the robot model
cd ~/Projects/Work/grasp-candidates/curobo && export TMPDIR=~/Projects/Work/grasp-candidates/tmp
git clone --depth 1 https://github.com/NVlabs/curobo.git src
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python "./src[cu12]"
python3 scripts/curobo_robot.py --arm left            # ~30 s sphere fit; --skip-fit rewrites limits only
# captures (perception only)
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "brush." --no-cgn --grasp-source none
# benchmark (each step writes raw rows to grasp-candidates/tmp/bench11/)
for s in geometry grasps cgn e2e reach probe pose vram analyse; do
  Grounded-SAM-2/.venv/bin/python scripts/bench_grasp_curobo.py --step $s; done
BENCH11_RELAX=1 Grounded-SAM-2/.venv/bin/python scripts/bench_grasp_curobo.py --step reach   # labelled sensitivity
# live tracking
Grounded-SAM-2/.venv/bin/python -m pipeline.pose --object outputs/pose/meshes/brush_approx_2box.obj --prompt "brush." --duration 20
```

New: `pipeline/curobo_worker.py`, `pipeline/curobo_reach.py`, `scripts/curobo_robot.py`,
`scripts/bench_grasp_curobo.py`, `docs/grasp_pose_{timing,quality}_brush.csv`,
`docs/grasp_pose_{curobo,geometry}_brush.json`, `docs/grasp_pose_geometry_recheck1110.json`. Changed:
`pipeline/{graspgen,graspgen_worker,grasp_sampler,grasp_pipeline,cgn_runner,fp_trt,pose,conveyor_loop}.py`,
`tests/test_grasp_pose.py` (+6 tests). Tests: 365 passed + 3 skipped (ROS-free suite, system python, torch-only
modules excluded); 54 passed in the perception venv (`test_grasp_pose`, `test_grasp_sampler`, `test_ffs_depth`,
`test_trt_backends`, `test_perception_and_tasks`); `test_perception_from_recorded_run` 6/6.

## 12. Brush moved closer + TV remote; backward reach, height rule, rerun — 2026-11-12

Four fresh live captures with the brush (now lying across, closer) and the TV remote: `20261112_130235`,
`_130259`, `_130324`, `_130348` (SAM 3.1 TRT + FFS TRT, prompt `brush. remote control.`, both found in all four,
scores 0.94–0.95). Same matrix as §11, N = 8 frames (4 captures × 2 reps, 1 warm-up excluded), now two objects per
frame. Planning only: no motion, no plan executed.

### 12.1 Geometry check and a correction to §11

* **Table:** 0.2396 m median (0.2389–0.2405, spread 1.6 mm): **+1.1 mm against the approved 0.2385**, inside the
  5 mm limit; `config/static_scene.yaml` was read, not edited. Plane tilt 0.5–0.9°, normal 33.4–33.8° to the
  optical axis (head pitch unchanged). `docs/grasp_pose_geometry_brushremote.json`.
* **Objects (stereo, no caliper):** brush 217 mm long, long axis along body y (yaw 92.5°), centroid (0.280,
  −0.079), head + ferrule 36–44 mm wide at −y, handle 10.6–17 mm wide towards +y (to y +0.043). Remote 125 × 36
  mm (stereo over-reads the 114 × 34 mm footprint by 11 / 2 mm), centroid (0.281, 0.124), along body x. Both are inside
  x ≤ 0.34 m.
* **§11 correction:** the §11 guard chain passed `raise_thin_grasps` a box floor of 0.15 m (default box) or the
  table top (wide box), not `auto_session`'s `max(0.15, workspace_zmin)` = 0.251 m. `check_target` still ran,
  so no table-dipping grasp was counted, but thin grasps were raised to the wrong floor. §12 uses the pipeline's
  floor (`pipeline_boxes`). The §11 conclusion (no strict survivor on the brush) came from the height rule and is unchanged.

### 12.2 Backward motion: what limited it, what changed

Audit of everything between "nothing is behind the robot" and the reach numbers:

| item | finding | action |
|---|---|---|
| cuRobo joint limits (§11 "branch" model) | **artificial**: the droop model's normal-branch window (left J1 > −1.0, J2 > −1.6, i.e. no arm-swung-back solutions) was written into the cuRobo URDF | **removed** in the default `free` variant (`scripts/curobo_robot.py`): URDF limits ∩ the measured stops of `config/static_scene.yaml` (left J1 upper 1.20 rad kept), minus the 0.03 rad margin. `branch` kept for comparison |
| normal-branch acceptance in the reach check | same rule, applied after IK | off for `free`, on for `branch` (`CuroboReach.reach(normal_branch=)`); the droop model is characterised on the normal branch only, so folded-branch droop compensation is unvalidated |
| jaw sign of each candidate | **artificial**: a grasp and its 180° twin about the approach are the same parallel-jaw grasp, but a different J7 (±88°); the reach check tested only the sign the generator happened to output | `reach(symmetric=True)` tries both and keeps the reachable one |
| cuRobo world | no phantom obstacles: no scene voxel at x < 0.25 m on either capture set; voxels are the keyboard / monitor (y ≤ −0.4) and far table (x ≈ 0.8). The head is two boxes at its URDF pose (85 × 201 × 176 mm at z 0.86; faceplate 74 × 50 × 187 mm at z 0.76), real hardware. The table cuboid starts at the configured x_near 0.161. Nothing is modelled behind the robot | none needed; the other object now stays an obstacle (only the target is cut out) |
| `WorkspaceBox` default (x 0.15–0.34, y ±0.20) | provisional box, not an obstacle; the wide box (x 0.05–0.90, y ±0.70) is what reaches cuRobo here | **proposal below**, not edited (`pipeline/autonomy.py` holds user changes) |
| planner | no workspace bounds; start = `unfold.home_joints` at (0.30, ±0.30, 0.30). The right arm's home came out 0.7 mm into self-collision | `safe_home`: collision-checked home, else a collision-free cuRobo top-down home at the same point |
| reach map | not used (§11) | — |

**Reach added** (straight-down grasps at the guard floor z 0.251, 4 jaw yaws, x 0.05–0.55 × y −0.40–0.40 every
2 cm, table + head world, droop-compensated, settled pose collision-free; `rows_envelope_brushremote.json`):

| arm | §11 limits ("branch") | now ("free") | gain |
|---|---|---|---|
| left | 197 / 4264 poses, 139 cells, **y 0.12 … 0.40** | **792 / 4264, 307 cells, y −0.06 … 0.40** | 4.0× poses; the centre band y −0.06 … 0.12 (where both objects lie) opens up |
| right | 949 / 4264, 304 cells, y −0.40 … 0.04 | identical (it never had a branch window) | — |

x reach is unchanged: about 0.33 m at y 0.06–0.24 and 0.27 m at y 0.36. "Free" does not dominate on every pose,
because cuRobo returns one solution per pose. On the brush probe, branch 45/252 against free 37/252. On the remote,
free 143/144 against branch 78/144: 72 of free's poses are the flipped jaw sign, which the branch window rules out.

**Envelope proposal for Bunty / the user** (left arm, straight-down grasps at the table floor, from the free grid):
`WorkspaceBox` x 0.16–0.33, y −0.06–0.36 (today 0.15–0.34, ±0.20: it includes y −0.20 … −0.06, which the left
arm cannot reach at the floor, and excludes 0.20–0.36, which it can). It is better still to drop the box and let the cuRobo
check decide. Not edited.

### 12.3 Thin-object height rule (`pipeline/object_height.py`, `tests/test_object_height.py`)

`segment_geometry` (user file, not edited) reports `top_z` as the median of the mask's body z. On a thin or narrow object,
stereo blends the rim into the table, so the brush read 1–2 mm (§11). The fix measures what the rule means:
the 90th percentile of the **eroded** mask core above the **measured table plane**, accepted only if it exceeds
max(3 σ_table, 2 mm) (σ = 1.45 mm from the plane fit, so 4.4 mm); otherwise it is 0. The rule's 8 mm minimum is unchanged.
`seg_info_heights` feeds this into `raise_thin_grasps`. Optional `known_height_m` (from a measured model) raises a
**resolved** object only. An unresolved mask (sticker, print) stays 0. A local ring-plane fit was tried first and dropped:
next to the black remote it was 5 mm noisy and tilted up to 4.7°.

| | median rule (old) | new | rule (≥ 8 mm) |
|---|---|---|---|
| brush §11 (`120645`, `120754`) | 1–2 mm | 8.4, 8.7 mm | passes |
| brush §12 (4 captures) | 10–11 mm | 13.2–13.7 mm | passes |
| remote §12 (4 captures) | 5–6 mm | **5.7–6.8 mm** | **rejected** |
| remote with its 11 mm model height as a floor (`BENCH12_KNOWN=1`, labelled: 11 mm is from `pose.py`, not calipered) | — | 11 mm | passes |

Tests (4, synthetic top-down scenes, all pass):
- **Thin bar:** a 13 mm bar blurred like stereo reads 10–16 mm, above the old median.
- **Sticker:** a flat sticker reads 0 and stays 0 even with a known-height floor.
- **Known-height floor:** it lifts only a resolved 7 mm object.
- **No table dipping:** through `raise_thin_grasps` + `check_target`, every kept grasp sits at or above the 0.251 m floor and passes the table guard. A 30°-tilted low grasp is never kept, and the sticker's grasps are rejected as "too thin".

### 12.4 Benchmark (`docs/grasp_pose_{timing,quality}_brushremote.csv`, `grasp_pose_curobo_brushremote.json`)

**Timing, median ms (N = 8, warm-up excluded; two objects per frame):**

| method | grasps alone | end to end (SAM 3.1 TRT → FFS TRT → grasps) | §11 (1 object) alone / e2e |
|---|---|---|---|
| analytic | **28.4** (27.8 ± 2.0, 24.6–30.5) | **278.1** (278.7 ± 5.1, 270.1–288.7) | 15.2 / 191.7 |
| Contact-GraspNet | 390.0 (389.1 ± 4.6, 379.6–394.8) | not one chain | 154.6 / — |
| GraspGen-X PyTorch | 496.8 (499.0 ± 14.9, 476.0–526.0) | 778.0 (779.1 ± 7.3) | 212.1 / 393.3 |
| GraspGen-X TRT | 406.1 (407.9 ± 16.0, 386.8–433.0) | 680.0 (678.8 ± 9.6) | 173.7 / 365.7 |
| hybrid + cuRobo reach (left, free, symmetric) | 1645 (1757 ± 209) | — | 226.7 |
| hybrid, per-object arm | 927 (976 ± 135) | — | — |

Per object, grasp times match §11 (analytic ~14 ms, GraspGen-X TRT ~200 ms). The hybrid is slower because analytic
found nothing reachable on either object, so every frame paid for both generators plus two symmetric
cuRobo checks (each 2 × 64-padded batches).

**Quality, summed over 4 captures. Left arm (the pipeline's arm), free variant, symmetric jaw:**

| object / method | candidates | guard: default box | guard: wide box | cuRobo IK | IK + world | droop-comp. | collision-free | ≤ 80 mm jaw | executed grasp planned |
|---|---|---|---|---|---|---|---|---|---|
| brush / analytic | 12 | 12 | 12 | 0 | 0 | 0 | 0 | 0 | — |
| brush / CGN | 492 | 16 | 16 | 0 | 0 | 0 | 0 | 0 (all 16 close 194–205 mm, along the brush) | — |
| brush / GraspGen-X PyTorch | 94 | 56 | 56 | 0 | 0 | 0 | 0 | 0 | — |
| brush / GraspGen-X TRT | 95 | 56 | 56 | 1 | 1 | 0 | 0 | 0 | — |
| remote / any method | 11 / 364 / 128 / 128 | 0 / 15 / 0 / 0 | same | 0 | 0 | 0 | 0 | 0 | — (rejected: "too thin", CGN's 15 unreachable) |
| **remote, 11 mm floor** / analytic | 11 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | **2 / 2** (258–261 ms) |
| **remote, 11 mm floor** / CGN | 364 | 99 | 99 | 84 | 84 | 84 | 84 | 83 | 3 / 4 (one approach failed); goal set 4 / 4 |
| **remote, 11 mm floor** / GraspGen-X PyTorch | 128 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | **4 / 4** (257–272 ms) |
| **remote, 11 mm floor** / GraspGen-X TRT | 128 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 3 / 4 (one lift failed, 1.8 s, a folded-branch solution); goal set 4 / 4 |
| remote, 11 mm floor, **branch limits** / GraspGen-X TRT | 128 | 50 | 50 | 50 | — | — | 49 | 49 | **4 / 4** (251–266 ms), all normal branch |
| remote, 11 mm floor, branch limits / GraspGen-X PyTorch, analytic, CGN | 128 / 11 / 364 | 50 / 2 / 99 | same | 50 / 2 / 84 | — | — | 50 / 2 / 84 | 50 / 2 / 83 | 4 / 4, 2 / 2, 3 / 4 |

* **Brush with the left arm:** every generator grasps the brush near its centroid, at the head/ferrule (y ≤ −0.05).
  The left arm reaches the brush only from y −0.057 to +0.043 (§12.5), so nothing is feasible. CGN's guard
  survivors close along the brush (194–205 mm). The guard chain does not compare the closing width with the jaw; the
  benchmark skips them.
* **Brush with the right arm** (`BENCH12_ARM=auto`, the brush's y is negative): analytic 12/12, GraspGen-X 112/112 and
  CGN 15/16 are collision-free (symmetry doubled GraspGen-X from 56 to 112), but **0 of 12 executed grasps plan**. The
  pre-grasp 80 mm straight above is out of the right arm's reach there (IK misses it by 8–9 mm; at 120 mm by 33 mm),
  with or without the head boxes. The pipeline runs the left arm anyway (`run_instruction --arm left`).
* **Jaw fit / alignment:** remote, executed grasps close 38.9–39.9 mm (GraspGen-X) and 39.3–39.7 mm (analytic) on a remote
  the stereo reads 36–38 mm wide (true 34 mm), jaw 0.9–1.4° off the short axis; CGN 48–58 mm wide, 15–22° off.
  Brush jaw fit: handle 10.6–17 mm, head 36–44 mm, everything within the 84 mm jaw.
* **Symmetry / free vs branch:** on the left arm both made no difference to the generators' brush grasps (they lie
  out of reach either way), and on the remote they added 0–2 grasps. Their value shows on the probe (12.5) and the
  envelope (12.2).

### 12.5 Probe along each object's axis (`rows_probe12_brushremote*.json`, capture `130235`)

Straight-down and 15°-tilted grasps across each object every 10 mm, both jaw signs, ±15° jaw offsets, TCP at the
floor (0.251 m), with the other object in the world:

| object, arm, limits | feasible | where | MotionGen home → pre-grasp → grasp → lift |
|---|---|---|---|
| brush, left, free | 37 / 252 | y −0.057 … +0.043 (35 on the handle, 10.6–17 mm wide) | **8 / 8 planned**, 255–271 ms |
| brush, left, branch (§11 limits) | 45 / 252 | same span | 8 / 8 |
| brush, right, free | 68 / 252 | y −0.156 … +0.043 (all one jaw sign) | 2 / 8 (pre-grasp out of reach near the midline) |
| remote, left, free | **143 / 144** | whole length | 6 / 8 (2 lifts failed after ~0.5 s) |
| remote, left, branch | 78 / 144 | whole length (only 9 with the flipped jaw sign) | 7 / 8 |

### 12.6 Which grasp would the arm execute?

* **Remote — calipered 2026-11-12 (supersedes the "none / 11 mm" answer below and in §12.11–12.12):** thickness
  **12.5 mm (thin end) to 16.7 mm (thick end)**, measured by the operator. The known-height floor is 12.5 mm
  (`object_height.KNOWN_OBJECT_HEIGHTS_M`, resolved objects only; unknown objects keep the 8 mm rule). The stereo
  reads 5.7–6.8 mm, resolved, so it is lifted to 12.5 mm and passes. Rerun on the same 4 captures, approved box,
  normal branch only (`BENCH12_BF=1 BENCH12_NOFOLD=1 BENCH12_KNOWN=1`, `rows_reach12_brushremote_caliper_bf_nofold.json`):
  * **Executed (default source, GraspGen-X TRT): top-down at TCP (0.284–0.302, 0.124–0.142, 0.2526) m, left arm,
    normal branch, planned collision-free home → pre-grasp → grasp → lift on 4 / 4 captures (248–272 ms), goal set
    4 / 4.** GraspGen-X PyTorch 4 / 4, reach-aware 4 / 4, analytic 2 / 2 (only 2 captures had a candidate), CGN 2 / 4.
  * **Jaw:** the jaws close across the remote's **width**, not its thickness. Closing width 38.9–40.0 mm against a
    stereo width of 36.5–37.6 mm (true footprint 34 mm), within 0.9–1.4° of the short axis; 40 mm is well inside the
    80 mm guard limit. The 12.5–16.7 mm thickness sets the finger overlap, below.
  * **Height clears the table:** TCP at 0.2526 m, the guard floor (`workspace_zmin` 0.251 + 0.5 mm). The pads' lowest
    point (TCP − `FINGERTIP_Z` 5.5 mm − `TIP_RADIUS` 3 mm) is at 0.2441 m, **5.6 mm above the 0.2385 m table**
    (the guard requires 4 mm, and `check_target` passes). The pads overlap **6.9 mm (thin end) to 11.1 mm (thick end)**
    of the remote's side.
  * **FoundationPose with the measured thickness** (`pose.py` mesh 114 × 34 × **14.6 mm**, the mean of the taper: the
    stereo heights along the remote, 5.3–8.3 mm by quarter, show no monotonic taper, so the thick end could not be
    identified). Registration 851 ms (TRT) / 1600 ms (PyTorch), tracking 16.5 / 24.8 ms, jitter ≤ 0.1 mm / 0.3°,
    centre 1.2–1.9 mm from the mask centroid, yaw ≤ 0.5°; TRT vs PyTorch 0.01–0.29 mm (180° = box symmetry).
    **Absolute height check: fails.** The mesh's bottom-face centre sits **8.5–9.4 mm below** the table (target
    0.2385–0.2396; lowest corner −11.4 to −12.2 mm with a spurious 3.0–5.8° tilt), and its top at +5.2–6.0 mm, i.e. on
    the stereo surface. FFS reads the dark remote's top about 7–9 mm low, and FoundationPose fits the mesh to that
    surface. So FoundationPose's z is not usable for this object: the grasp height comes from the table plane +
    guard floor, not from the pose. FoundationPose's x/y and yaw agree with the mask to 2 mm and 0.5°.
* **Brush:** **none from any generator.** The left arm cannot reach where they grasp (the head), and the right arm cannot
  reach their pre-grasps. A collision-free, planned grasp exists on the **handle at x ≈ 0.277, y −0.047 … −0.017,
  jaws across the 16–17 mm handle, tilted 15°** (probe; 8/8 planned, ~0.26 s). Producing it needs a reach-aware
  sampler (sample along the object where cuRobo reaches), which is not implemented.

### 12.7 FoundationPose

| | brush (approx. two-box mesh) PyTorch / TRT | remote (114 × 34 × 11 mm box) PyTorch / TRT |
|---|---|---|
| registration (N = 11) | 1600 / **858** ms | 1605 / **856** ms |
| tracking, static (N = 120) | 24.7 / **17.8** ms | 25.8 / **17.8** ms |
| jitter (30 frames × 4 captures) | ≤ 0.5 mm, ≤ 0.9° | ≤ 0.1 mm, ≤ 0.6° |
| centre vs mask centroid | 21–22 mm (expected: mesh centre vs area centroid of a T-shaped mask) | **1.2–2.3 mm** |
| long axis vs mask PCA | 0.5–1.0° | 0.0–0.7° |
| bottom vs table | −2 to −4 mm | −8 to −9 mm (mesh 11 mm vs stereo ~6–7 mm: the mesh is sunk, consistent with the height under-read) |
| TRT vs PyTorch | 0.05–1.2 mm, 0.1–4.9° | 0.05–0.97 mm; 3 of 4 differ by 180° (box symmetry) |

The remote's absolute position is consistent with the mask to 2 mm and its yaw to 0.7°. Its thickness and absolute
accuracy are not checked against ground truth.

### 12.8 VRAM

cuRobo left + right arms: 2.1 GB card total (from 1.08 baseline), 2.96 GB after planning, **4.15 GB with GraspGen-X
TRT** added. SAM 3.1 + FFS + GraspGen-X TRT measured 6.67 GB (e2e step). With §11's 8.18 GB for one cuRobo arm, a
second arm (+~1 GB) is near the 10 GB edge, so load arms on demand. FoundationPose peak 2.6 GB, loaded in sequence.

### 12.9 Not verified / open

* The remote's real thickness (decides 12.6), the brush's dimensions, absolute FoundationPose accuracy, the hand-eye's yaw and x/y.
* Droop compensation on folded-branch solutions (the model is characterised on the normal branch only): 3 of 14
  free-limit executed remote grasps were folded-branch; the recommended execution (branch limits) has none.
* Collision is checked on the settled grasp pose and along the commanded plan only; the right arm is not in the
  left arm's world (and vice versa).
* `WorkspaceBox` and `rank_candidates` (no jaw-width check) are user files: proposals only.

### 12.10 Files and commands

```bash
python3 scripts/curobo_robot.py --arm left --skip-fit        # writes branch + free URDF/yml
python3 scripts/curobo_robot.py --arm right                   # sphere fit, ~30 s
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "brush. remote control." --no-cgn --grasp-source none
export BENCH11_CAPS=20261112_130235,20261112_130259,20261112_130324,20261112_130348 BENCH11_TAG=_brushremote \
       BENCH11_PROMPT="brush. remote control."
for s in geometry grasps cgn e2e envelope reach12 probe12 pose12 analyse12; do
  Grounded-SAM-2/.venv/bin/python scripts/bench_grasp_curobo.py --step $s; done
# variants: BENCH12_KNOWN=1 (remote 11 mm floor), BENCH12_VARIANT=branch, BENCH12_ARM=auto, BENCH12_SYMMETRIC=0
```

New: `pipeline/object_height.py`, `tests/test_object_height.py`, `docs/grasp_pose_{timing,quality}_brushremote.csv`,
`docs/grasp_pose_{curobo,geometry}_brushremote.json`. Changed: `pipeline/curobo_reach.py` (variants, `normal_branch`,
`symmetric`), `scripts/curobo_robot.py` (free/branch variants, right arm, measured stops), `scripts/bench_grasp_curobo.py`
(§12 steps). Tests: 369 passed + 3 skipped (ROS-free suite), 58 passed in the perception venv (incl. `test_object_height`).

### 12.11 Follow-up to §12.6: reach-aware sampler, jaw-width guard, branch-first planning

Same four captures and settings as §12, left arm, symmetric jaw, 8 mm thin-object rule unchanged.
New mode `BENCH12_BF=1` (`rows_reach12_brushremote_bf.json`; `_known_bf` = remote with its 11 mm model floor, for the before/after only).

**What changed (code only):**
* `pipeline/reach_aware_sampler.py`: for objects with length / median width ≥ 2.5, stations every 10 mm along
  the long axis, each with its own centre and width from a 12 mm slice (so a handle is measured as a handle), grasps
  across it at the table-clearance floor (thin objects) or mid-height. cuRobo reach with both jaw signs, staged
  cheapest first: (1) straight down, jaw square, normal-branch solver; (2) all variants (±15° jaw, 15° tilt);
  (3) folded-branch fallback. Ranked normal branch first, then straight, square, narrow, and centred on the reachable
  stretch. Never proposes a width above 80 mm.
* `pipeline/grasp_guards.py`, `jaw_width_guard`: after the pipeline's chain, rejects any grasp whose required opening
  (its width, measured from mask + depth when the source gives none) exceeds 84 − 4 mm, or is unknown.
* `pipeline/curobo_reach.py`, `BranchFirstReach`: two solvers per arm. Every pose goes to the normal-branch solver;
  only failures go to the free one. Results are labelled `normal` / `folded` (`droop.is_normal_branch`), and plans run
  on the solver that produced the command. The benchmark executes the first normal-branch grasp in rank order, and
  the first folded one only as a labelled fallback.
* Hybrid order with BF: analytic → reach-aware → GraspGen-X TRT.

**Before (§12.4/§12.6) → after (BF), summed over 4 captures, left arm:**

| object / method | guard survivors | collision-free | normal / folded | executed planned | executed grasp |
|---|---|---|---|---|---|
| brush / CGN | 16 → **0** (all 16 rejected by the jaw guard: 194–205 mm) | 0 → 0 | — | — | none |
| brush / analytic | 12 → 12 | 0 → 0 | — | — | none (all on the head, out of reach) |
| brush / GraspGen-X PyTorch, TRT | 56 → 56 each | 0 → 0 | — | — | none (head) |
| brush / **reach-aware (new)** | — → **27** | — → **27** | 26 / 1 | **4 / 4** (250–275 ms), goal set 4 / 4 | handle, below |
| remote / every source (8 mm rule) | 0–15 → 0–15 | 0 → 0 | — | — | **none: "too thin"** (5.7–6.8 mm) |
| remote, 11 mm floor / GraspGen-X TRT | 50 → 50 | 50 → 50 | 50 / 0 (free limits: 3 of 14 executed were folded) | 3 / 4 → **4 / 4** (251–283 ms) | (0.284–0.302, 0.124–0.142, 0.253), 39–40 mm |
| remote, 11 mm floor / reach-aware | — → 46 | — → 46 | 46 / 0 | 4 / 4 (253–271 ms) | centre (0.284, 0.124), 37 mm, jaw square |

**Which grasp executes now:**
* **Brush:** the reach-aware sampler's top grasp, on all 4 captures: **TCP (0.276, +0.023, 0.253) m, straight down,
  jaws square across the handle (0.0° off), closing on 11.6–12.5 mm of handle** (proposed 11.8–12.7 mm), normal branch,
  droop residual 0.3–1.6 mm, settled pose collision-free. **Planned collision-free home → pre-grasp (80 mm) → grasp →
  lift (80 mm) on 4 / 4 captures, 250–275 ms.** It sits on the handle's +y end (the §12.5 probe's reachable handle runs
  y −0.047 … +0.043; the ranking prefers the centre of the reachable stretch and the narrowest section; the probe's
  first plans at y −0.047 … −0.017 are also among its candidates). Found without the probe.
* **Remote:** **none** under the 8 mm rule (stereo 5.7–6.8 mm), waiting for the caliper reading. If the remote is ≥ 8 mm,
  GraspGen-X TRT's grasp above plans 4 / 4 on the normal branch, with no folded fallback needed.
* No executed grasp needed the folded fallback (0 of 8 brush, 0 of 16 remote-with-floor).

**Cost:**
* **Reach-aware sampler:** 2.10 s per frame for two objects (N = 8, 1.99–2.23 s), cuRobo included. Without staging it was 9.2 s.
* **Hybrid (BF):** 4.55 s per frame (median). The remote, rejected as too thin, makes every frame fall through all three sources.
* **VRAM (card total):** two left-arm solvers 3.3 GB, 5.3 GB after planning, 6.5 GB with GraspGen-X TRT. Adding SAM 3.1 + FFS (~4.5 GB)
  exceeds 10 GB, so perception and branch-first planning must be loaded in sequence.

**Tests:** `tests/test_reach_aware.py` (5). The jaw guard rejects the 205 / 194 mm CGN widths, 80.5 mm and unknown widths,
and measures a missing width. Branch-first sends only branch-infeasible poses to the free solver and labels the result
folded. On a synthetic brush (40 mm head, 12 mm handle, only the handle reachable), the sampler proposes only handle
grasps, straight down, jaws across, at the floor, from the cheapest stage. A square object is left to the other sources.
374 passed + 3 skipped (ROS-free suite), 63 passed in the perception venv.

**Not verified:** the remote's thickness; the brush's real dimensions; droop on the folded branch (unused here);
nothing was executed.

```bash
export BENCH11_CAPS=20261112_130235,20261112_130259,20261112_130324,20261112_130348 BENCH11_TAG=_brushremote \
       BENCH11_PROMPT="brush. remote control."
Grounded-SAM-2/.venv/bin/python scripts/bench_grasp_curobo.py --step reachaware
BENCH12_BF=1 Grounded-SAM-2/.venv/bin/python scripts/bench_grasp_curobo.py --step reach12
BENCH12_BF=1 BENCH12_KNOWN=1 Grounded-SAM-2/.venv/bin/python scripts/bench_grasp_curobo.py --step reach12
Grounded-SAM-2/.venv/bin/python scripts/bench_grasp_curobo.py --step analyse12
```

### 12.12 Approved WorkspaceBox, normal branch only (2026-11-12)

The operator approved the §12.2 left-arm box. `pipeline/autonomy.py:115-118` (`WorkspaceBox` defaults) now read
x 0.16–0.33, y −0.06–0.36 (were 0.15–0.34, ±0.20). That file holds the user's uncommitted work, so the edit is **left
uncommitted** with it, as is the matching corner in `tests/test_autonomy.py:212` (0.15, −0.20 → 0.16, −0.06).
`config/static_scene.yaml` is unchanged; the remote keeps the 8 mm rule (no 11 mm floor) until the caliper value.
Normal branch only: `BranchFirstReach(allow_folded=False)` (`BENCH12_NOFOLD=1`) loads no free solver and never falls back.

Rerun (`BENCH12_BF=1 BENCH12_NOFOLD=1`, same 4 captures, `rows_reach12_brushremote_bf_nofold.json`), against §12.11:

| | §12.11 (old box, folded fallback allowed) | new box, normal branch only |
|---|---|---|
| brush / reach-aware: default-box survivors / collision-free | 27 / 27 (26 normal, 1 folded) | 27 / **25** (all normal) |
| brush / executed grasp | (0.276, 0.023, 0.253), 12 mm handle, planned 4/4 | **same grasp, inside the new box, planned 4/4** (250–271 ms), goal set 4/4 |
| brush / GraspGen-X default-box survivors | 56 | 40 (the y ≤ −0.06 head grasps now fall outside; none was reachable) |
| remote / any source | none (too thin) | none (too thin), CGN default-box survivors 15 → 8, none reachable |
| hybrid per frame (median) | 4547 ms | 3952 ms |
| VRAM, cuRobo + GraspGen-X TRT (card total) | 6.5 GB | **4.5 GB** (no free solver) |

### 12.13 Planned grasps as pictures, per-object depth, cuRobo in the live pick path (2026-11-12)

**Does cuRobo kick in? Yes, now, by default.** Before this section it did not. The live path
(`run_instruction` → `skills.RealBackend` → `autonomy.AutonomyLoop` → `SafeExecutor` → `MoveItExecutor`) chose
grasps with the droop IK per pose (`safe_executor.py:116-128`, `GravityModel.compensate` + MoveIt `compute_ik`)
and planned each leg with MoveIt (`autonomy.py` `MoveItExecutor.move_to_config/move`). cuRobo existed only in the
bench scripts. The one exception, `pipeline/feasibility.py:207` `filter_with_curobo` (the old spike venv), is
reachable only from its own CLI and tests. Commit `f761aa4` wires it in:

* **Planner switch:** `scripts/run_instruction.py` builds `CuroboPickExecutor` around the usual `SafeExecutor` when
  `resolve_planner()` says `curobo`. That is the default; `--planner moveit` or `OPENARM_PICK_PLANNER=moveit` brings back
  the old path. The same composition is used by `build_dry_backend`.
* **Hook:** `pipeline/autonomy.py` `_curobo_select()` lets `AutonomyLoop.run/approach/plan_only` hand grasp choice to the
  executor's `select_candidate` when its class defines one.
* **`pipeline/curobo_pick.py` `CuroboPickExecutor.select_candidate`:**
  * candidates: the perception candidates plus the reach-aware sampler for long objects;
  * reach: `BranchFirstReach(allow_folded=False)`, normal branch only, both jaw signs, droop-compensated, settled pose
    collision-free against table + head + FFS voxels;
  * plan: MotionGen `plan_grasp` home → pre-grasp (80 mm) → grasp → lift (80 mm);
  * guards: every phase through the same `TrajectoryGuard` (measured joint stops, settled-path table clearance).
    A refused phase refuses the candidate and the next one is tried.
* **Hand-off:** `move()` sends a planned leg to `MoveItExecutor._run_planned`, which runs the validator again and only
  then would execute. `dry_run` sends nothing.
* **VRAM in sequence:** perception workers are closed before cuRobo loads (`auto_session._free_perception_gpu`, and
  `CuroboPickExecutor.reach()`). The dry runs log 1.0 GB card total before cuRobo and 2.2 GB after.
* **Perception** (`perceive.perception_from_run`): now uses the table-relative height rule (`object_height`, calipered
  remote floor 12.5 mm) and the jaw-width guard. A one-object prompt keeps only that object's segments.
* **Tests:** `tests/test_curobo_pick.py` (9), with cuRobo faked:
  * the planner switch;
  * a guard refusal moves on to the next candidate;
  * a refused or infeasible set gives no plan, and no guard means no plan;
  * a dry run sends nothing, and a refused leg cannot be sent;
  * the real `TrajectoryGuard` refuses a cuRobo leg past the measured J1 stop;
  * `plan_only` uses the cuRobo selection;
  * the built-in "pick up" plan.

**Dry runs (nothing sent to the arm), logs in `docs/dryrun12/`:**

| run | instruction | chosen grasp | MotionGen | guards (min clearance) |
|---|---|---|---|---|
| `run_instruction --dry-run-plan --capture …130235` | pick up the brush | reach-aware, TCP (0.276, 0.014, 0.252), 10.8 mm handle | 275 ms | approach +46.6, grasp +7.4, lift +7.4 mm, all ok |
| same | pick up the remote | perception, TCP (0.285, 0.124, 0.252), 39.6 mm | 277 ms → refused, then 262 ms | 1st: grasp **+3.6 mm (need 4) REFUSED**; 2nd: approach +58.2, grasp +5.4, lift +5.4 ok |
| `auto_session --dry-run --capture …130348` (A4–A6) | pick up the brush | reach-aware, TCP (0.276, 0.023, 0.252), 12.7 mm | 256 ms | +45.4 / +5.6 / +5.7 mm ok |
| same | pick up the remote | perception, TCP (0.284, 0.124, 0.252), 39.9 mm | 274 ms | +54.6 / +4.7 / +4.8 mm ok |
| `run_instruction … --planner moveit` | pick up the remote | old path: droop IK per pose, top-down −6° variant (margin 0.173 rad); MoveIt would plan at execution | — | — (MoveIt guards run at execution) |

**Pictures** (`scripts/render_grasp12.py`, which runs the same dry-run selection on each capture; `render_ik_view.py`
was not reused because it needs ROS `/compute_ik`):
* **Overlays:** SAM masks with label and depth label, and the executed grasp: red jaw line with its closing width,
  magenta approach arrow (pre-grasp → grasp), white TCP cross.
* **Arm renders:** the arm at the grasp as it will **settle** (commanded joints minus the predicted droop; the
  droop-compensated command is dashed), the TCP path approach / grasp / lift, the target TCP, the table plane, FFS
  voxels with the target cut out, and the object points. 89–206 KB each.

**`20261112_130235`**

![overlay 20261112_130235](img/grasp12/20261112_130235_overlay.png)

![brush arm 20261112_130235](img/grasp12/20261112_130235_brush_arm.png)
![remote arm 20261112_130235](img/grasp12/20261112_130235_remote_arm.png)

**`20261112_130259`**

![overlay 20261112_130259](img/grasp12/20261112_130259_overlay.png)

![brush arm 20261112_130259](img/grasp12/20261112_130259_brush_arm.png)
![remote arm 20261112_130259](img/grasp12/20261112_130259_remote_arm.png)

**`20261112_130324`**

![overlay 20261112_130324](img/grasp12/20261112_130324_overlay.png)

![brush arm 20261112_130324](img/grasp12/20261112_130324_brush_arm.png)
![remote arm 20261112_130324](img/grasp12/20261112_130324_remote_arm.png)

**`20261112_130348`**

![overlay 20261112_130348](img/grasp12/20261112_130348_overlay.png)

![brush arm 20261112_130348](img/grasp12/20261112_130348_brush_arm.png)
![remote arm 20261112_130348](img/grasp12/20261112_130348_remote_arm.png)


Selected grasps on all four captures, all planned and guard-passed:
* **Brush:** reach-aware grasp on the handle, TCP (0.276, 0.014–0.023, 0.252), 10.8–12.7 mm, MotionGen 249–280 ms,
  grasp-phase clearance 5.4–7.4 mm.
* **Remote:** perception grasp at (0.284–0.302, 0.124–0.142, 0.252), 38.9–39.9 mm, MotionGen 255–282 ms, clearance 4.7–6.4 mm.

**Depth per detected object** (`docs/grasp_pose_depth_brushremote.csv/.json`):
* **Measure:** camera-frame Z over the mask eroded by 2 px.
* **FFS:** the depth the pipeline uses.
* **SGBM:** a stereo-only OpenCV depth from the same rectified pair, for comparison; it was valid on 100 % of the core pixels.
* **Height:** `object_height` above the measured table.

| capture | object | FFS Z median [p10–p90] mm | SGBM Z median [p10–p90] mm | FFS − SGBM mm | height above table, stereo mm | height used mm |
|---|---|---|---|---|---|---|
| `130235` | brush | 512 [504–516] | 510 [504–520] | +1.4 | 14.8 | 14.8 |
| `130235` | remote control | 513 [491–543] | 519 [494–550] | -5.2 | 8.0 | 12.5 (calipered floor) |
| `130259` | brush | 512 [504–517] | 510 [504–519] | +1.4 | 14.3 | 14.3 |
| `130259` | remote control | 514 [492–544] | 519 [493–551] | -4.5 | 7.1 | 12.5 (calipered floor) |
| `130324` | brush | 512 [505–517] | 508 [502–518] | +3.8 | 14.3 | 14.3 |
| `130324` | remote control | 514 [492–544] | 518 [496–552] | -3.5 | 6.8 | 12.5 (calipered floor) |
| `130348` | brush | 512 [504–516] | 510 [504–519] | +1.7 | 14.5 | 14.5 |
| `130348` | remote control | 514 [491–545] | 518 [492–551] | -3.8 | 6.8 | 12.5 (calipered floor) |

* **The table** around the objects: FFS 520–523 mm, SGBM 517–520 mm. The two agree to 0–5 mm.
* **Brush:** FFS and SGBM agree to 1.4–3.8 mm. Its 13–15 mm height needs no floor.
* **Remote: known low bias.** FFS puts its top 6.8–8.0 mm above the table, but it is calipered at 12.5–16.7 mm
  (tapered). The stereo under-reads it by about **5–10 mm**; §12.6 found 7–9 mm from FoundationPose's mesh fit. SGBM does
  not fix it: SGBM reads the remote 3.5–5.2 mm *deeper* still. The bias is a property of stereo on the dark,
  low-texture remote, not of FFS alone. The height rule therefore uses the calipered 12.5 mm floor (resolved objects
  only), and the grasp height comes from the table plane plus the guard floor, never from the remote's stereo top.
  The p10–p90 spread (491–545 mm) is the remote's own length along the view ray (125 mm footprint), not noise.

**Not verified / not done:** nothing was executed; the hand-off to `MoveItExecutor._run_planned` (ROS) is code-reviewed
and covered only by the dry-run and fake-executor tests, not run on hardware. The right arm is not wired (the pipeline
runs the left).

## 13. Pick-and-place perception: per-run table, table watch, box, place target, camera check (2026-11-26)

Goal (user via Bunty): pick up the TV remote and place it in a box on the table; perception and calibration side.
Four fresh passive captures with the box and the remote: `20261126_174509`, `_174554`, `_174619`, `_174644`
(SAM 3.1 TRT + FFS TRT, prompt `box. remote control.`, box 0.984, remote 0.90–0.92). The Jetson streamer was down;
restarted over ssh (`setsid nohup python3 scripts/stream_to_pc.py --host 192.168.50.188`). No motion.

### 13.1 Per-run table init and watch (`pipeline/table_monitor.py`)

`init_run(>= 3 captures)` fits a tilted plane to the table (x 0.22–0.50, objects masked out), shifts it to the arm-zone
points (x 0.25–0.35) and reports its height at **(0.30, 0.00)**; `height_at(x, y)` gives it under a grasp. Spread =
max − min of that height over the captures (frame to frame). It takes the median, and refuses on spread > 3 mm or |Δ| vs config > 15 mm, with a camera-frame diagnosis.
`scene_for_run` gives the guards a scene with the measured top; config/static_scene.yaml is read, never written.
`TableWatch.check_run(capture, stage)` re-measures on the capture taken anyway before a descent; it aborts on
|Δz| > 3 mm, Δtilt > 0.5°, or no table plane.

| capture | top_z (m) | tilt (°) | rms (mm) | camera→plane (mm) | plane vs optical axis (°) |
|---|---|---|---|---|---|
| `174509` | 0.1133 | 2.03 | 1.1 | 645 | 33.4 |
| `174554` | 0.1143 | 1.80 | 1.4 | 642 | 34.2 |
| `174619` | 0.1144 | 1.49 | 1.2 | 643 | 33.9 |
| `174644` | 0.1148 | 1.76 | 1.4 | 642 | 34.0 |
| **run** | **0.1143** (spread 1.6 mm) | 1.78 | | expected at 0.2385: **520** | expected: **33.8** |

**The run is REFUSED: the table is 124 mm below the configured 0.2385 m.** The angle matches the CAD pitch (33.9 vs
33.8°), so the camera has not rotated; the plane is 122 mm farther from it. The table and the robot moved relative to
each other (the sit/stand desk is back near its 11-09 height, 0.108–0.112 m, §10), or the robot was raised. Same code
on the 11-12 captures: accepted, 0.2381 m (−0.4 mm), spread 2.6 mm, tilt 0.60°; watch on each capture: 0.7–1.6 mm,
0.08–0.13°. **The 3 mm spread limit is close to single-frame FFS noise:** each frame carries a ~1–2.5 mm offset of its
own (Arjun's patch data agrees: ±2–3 mm). Taking 5 captures does not change the limit, but makes a lone outlier
visible.
* **Tilt noise at the low desk:** 1.49–2.03° capture to capture (0.54° spread), close to the 0.5° watch limit; at the
  0.24 m desk it was 0.49–0.73°.
* **Hazard found:** `table_guard.fit_table` / `estimate_table_from_run` (±3 cm band around the config) returns
  **0.2247–0.2256 m** on these captures: the box's top, not the table. `auto_session` A3 writes that value into
  config/static_scene.yaml. Use `table_monitor.init_run` there instead (Arjun / harness).

**Reach at this desk height** (cuRobo, left arm, normal branch, droop-compensated, table world):
* straight-down grasps on the table (z 0.125) are feasible only at **x 0.10–0.20** (the table starts at 0.16);
* the release height (z 0.164) only to x ≤ 0.26;
* the remote (0.392, 0.073) and the box (0.406, −0.265) are unreachable in every jaw yaw.
At the 0.24 m desk (§12.12) the floor reach was x ≤ 0.33.

### 13.2 Box (`pipeline/box_perception.py`)

Wall cells (10 mm grid, points both < 30 mm and > 60 mm above the table) → rim height; yaw from the lower half of the
walls (flaps never reach it); extents from all wall points up to the rim (the head camera sees only the upper part of
the far long wall). Floor = points inside the opening within 25 mm of the table. Collision for cuRobo: four wall cuboids
plus 20 mm flap voxels, interior free.

| capture | centre (x, y) m | yaw ° | outer L × W mm | opening mm | rim above table mm | floor above table mm | floor seen |
|---|---|---|---|---|---|---|---|
| `174509` | 0.405, −0.266 | 77.3 | 318 × 115 | 308 × 105 | 104 | 4.9 | 43 % |
| `174554` | 0.407, −0.265 | 77.4 | 314 × 114 | 304 × 104 | 99 | 2.4 | 42 % |
| `174619` | 0.407, −0.264 | 76.5 | 313 × 116 | 303 × 106 | 97 | 2.8 | 51 % |
| `174644` | 0.406, −0.266 | 77.0 | 317 × 116 | 307 × 106 | 103 | 3.0 | 43 % |

Spread over 4 captures: centre ≤ 2 mm, L 5 mm, W 2 mm, yaw 0.9°, rim 7 mm. Wall thickness is not resolved by the stereo
(apparent 7–11 mm); 5 mm cardboard is assumed. Not calipered: one tape measure of the inner width settles the margin.

### 13.3 Place target

Jaws (TCP +Y) across the box's short axis so the remote lies along the box; straight down over the opening centre.
* **The remote fits** (114 × 34 mm in a ~305 × 105 mm opening, 95–97 mm and 35–36 mm a side).
* **The open fingers do not:** release opening 34 + 6 mm plus 2 × 28.3 mm finger bodies (finger.stl) = 97 mm across,
  against 104–106 mm, only 3.7–4.8 mm a side (limit 8 mm).
* **So the mode is `above_rim`:** fingertips 10 mm above the rim, release TCP z 0.228–0.234 m, remote bottom 0.216 m,
  i.e. a **101–106 mm drop** to the floor. (The 168 mm palm can never enter a 105 mm opening.)
* **Out of reach:** x 0.405 > 0.33 and y −0.265 < −0.06; the pre-place at z 0.31 also lies outside the box.
* **Box size:** a box ≥ 125 mm wide inside would allow the low `inside` release (~30 mm drop, palm above the rim).

### 13.4 Camera-to-arm check (`pipeline/tag_check.py`, `scripts/table_tag_check.py`)

T_body_cam is still CAD; only the pitch agrees (above, 0.1°). No fiducial is on the table. Static check (no motion):
1. Print `docs/img/tags/aruco_4x4_50_id{1,2,3}_80mm.png` at 100 % (300 dpi, no fit-to-page); the **black square must
   measure 80 mm**. Measure it and pass the real size as `--size`.
2. Tape them flat on the white table (not the black mat), printed TOP edge facing away from the robot (+x), after the
   desk is back at its working height: **id 1 at (0.30, +0.15), id 2 at (0.30, −0.05), id 3 at (0.45, +0.05)** m.
   x = forward from the vertical through the shoulder-joint axes; y = left (+) of the mid-plane between the shoulders.
3. Measure each centre with a tape (±2 mm) and run
   `python3 scripts/table_tag_check.py --capture <run> --size 0.080 --tag 1:x,y,-90 --tag 2:x,y,-90 --tag 3:x,y,-90`.
   It reports per-tag x/y/yaw error, z vs the table, and the rigid correction (dx, dy, dyaw) with its residual. Pass
   is ≤ 5 mm, ≤ 1°.

The tape bounds this at ~2 mm / ~0.5°. The arm-observed calibration (`scripts/fiducial_calib.py`, 56 mm id-0 tag on
a block in the left gripper) is better and needs arm motion (Arjun, after the user confirms).

### 13.5 API for the harness and the planner (`pipeline/pickplace_perception.py`)

`table_init([runs]) -> dict` · `table_watch(run, phase, run_table) -> dict` ·
`box_geometry(run, container_id, table_z=, held_offset_m=) -> D13 dict + release_z, release_mode, collision_cuboids` ·
`placed_check(run_after, object, container) -> {inside, margin_mm, ...}` (`inside=None`: not seen).
Tests: `tests/test_table_box_tags.py` (10; synthetic plane, box, rendered tags, and the recorded box capture).
Data: `docs/pickplace_scene_1126.json`, `docs/grasp_pose_geometry_boxremote1126.json`.

### 13.6 Blocking the dry-run loop (needs the user)

1. Bring the desk back to ~0.24 m (the configured 0.2385), or tape the new height and approve a config change: the
   arm cannot reach this table beyond x 0.20.
2. Put the box and the remote inside the left arm's box (x 0.16–0.33, y −0.06–0.36). The box is ~32 cm long, so lay it
   with its long axis along body y, centre near (0.27, +0.15); the remote beside it, near (0.27, −0.02 to +0.03) or on
   the other side.
3. Optional: a box ≥ 125 mm wide inside, for a low release.
4. Print and tape the tags (§13.4).

### 13.7 Desk raised back: rerun (2026-11-26, 18:09)

Captures `20261126_180912`, `_180938`, `_181003`, `_181028` (box + remote, same objects re-placed by the user; dry runs
only, no arm motion). `docs/pickplace_scene_1126b.json`.

* **Table init: OK.** 0.2386 / 0.2384 / 0.2388 / 0.2381 m → **0.2385 m** (Δ −0.0 mm vs config), spread **0.7 mm**, tilt
  1.18–1.62° (median 1.34°), camera→plane 518–519 mm at 34.0–34.2° (expected 520 mm, 33.8°).
* **Box:** centre (0.364–0.367, −0.221 to −0.225), yaw 85.4–86.5°, outer 312–321 × 112–116 mm, opening 302–311 × 102–106
  mm, rim 96–101 mm above the table, floor +0.5–1.8 mm. Release mode `above_rim` (open fingers 2.9–4.7 mm a side in
  the opening; the remote alone has 94–98 / 34–36 mm a side). Release TCP z 0.353–0.358 m.
* **Reach** (cuRobo, left arm, normal branch, table world):
  * **The box is unreachable:** 0 of 12 jaw yaws at its centre, also at x 0.33 of its opening. At the release height
    (z 0.356) the arm reaches only near y −0.06, x 0.20–0.28; nothing at y −0.10 or −0.22.
  * **The remote** (centroid 0.392, 0.070, along x): its centre is unreachable, but its near end (x 0.335) is
    reachable in 7 of 12 yaws, which is what the reach-aware sampler targets.
* **Needed from the user:** move the box so that its opening centre is within x 0.20–0.28, y −0.06 … +0.19 (visible to
  the camera), e.g. long axis along body y, centre about (0.25, +0.10), with the remote kept clear of it. A 32 cm box
  there extends to y +0.26, beyond the camera's view (≈ +0.19), so a shorter box (≤ 25 cm) is better.

### 13.8 Fresh read before the box/remote move (2026-11-26, 20:55 and 21:00)

Two rounds of 3 passive captures, dry runs only, no arm motion, box + remote in view. The user had said "keep the new
height" for an earlier 0.112 m reading and was moving the box and the remote; this is what the camera saw before and
during that move.

* **Table: unchanged, and it is not 0.112 m.**
  * Round 1 (`_205533`, `_205618`, `_205656`): 0.2353 / 0.2360 / 0.2362 m → **0.2360 m**, spread **0.9 mm**, tilt
    0.95–1.57°, Δ **−2.5 mm** vs config, camera→plane 523–524 mm at 33.2–33.3°.
  * Round 2 (`_210019`, `_210059`, `_210147`): 0.2362 / 0.2369 / 0.2368 m → **0.2368 m**, spread **0.7 mm**, tilt
    1.36–1.77°, Δ **−1.7 mm**, camera→plane 520–523 mm.
  * Both rounds pass `table_init` (spread ≤ 3 mm, |Δ| ≤ 15 mm). The desk sits ~1.7–2.5 mm below the 0.2385 m config
    value; **no config change is needed** and none was made.
* **Box: rotated and taller than in §13.7, still in the old place.** Centre (0.368–0.381, −0.223 to −0.229), yaw
  **−8…+5°** (long axis along body **x**, it was 86° / along y at 18:09), outer **314–326 × 101–112 mm**, opening
  **304–316 × 91–102 mm**, rim **117–120 mm** above the table (was 96–101), wall 5 mm, floor +1.5–2.6 mm. Release
  mode `above_rim`, TCP z 0.372–0.375 m. The mask is identical across all 6 captures (x 0.187–0.560, y −0.299 to
  −0.124), so the box is standing still; the ±8° yaw and ±10 mm centre spread is estimate wobble on a rotated box,
  not motion.
* **Remote: unmoved.** Median (0.389, 0.070, 0.248), points x 0.333–0.459, y 0.048–0.093.
* **In the agreed area (x 0.16–0.33, y −0.06 … +0.19)?** Box **no** (x 0.19–0.56, y −0.30 to −0.12). Remote **no**
  (x 0.333–0.459; y is inside). Both are fully in the camera's view.
* **Reach at the measured height:** the box centre is still 45–50 mm beyond the workspace x limit (0.33) and ~160 mm
  to the right of the y limit, i.e. the §13.7 finding stands — the release there has no left-arm solution.
* The 0.112 m question is moot on this measurement: the arm-zone numbers in §13.7 for a 0.112 m desk (reachable ∩
  visible ≈ 17 × 25 cm; a 12.5 cm-opening box does not fit there with the remote clear) only apply if the desk is
  actually that low, and it is not.

Captures: `outputs/grasp_runs/20261126_205533`, `_205618`, `_205656`, `_210019`, `_210059`, `_210147`.

### 13.9 Box moved closer but still on the right: reach window (2026-11-26, 21:34)

Captures `20261126_213420`, `_213501`, `_213537` after the user moved the box "closer" (dry runs only). Table init:
0.2361 m, spread 0.9 mm, tilt 1.43°, Δ −2.4 mm — passes.

* **Box:** centre **(0.392, −0.134)** (was 0.378, −0.227: 9 cm to the robot's left, 1.4 cm further out), yaw
  **5.1–5.4°** (long side still front-back), outer 317 × 113–121 mm, opening 307 × 103–111 mm, rim 115–116 mm
  (z 0.351), floor +5 mm, wall 5 mm. Release mode `above_rim`, TCP z 0.370.
* **Remote:** (0.383, 0.050), points x 0.327–0.452, y 0.028–0.072 — nudged ~2 cm.
* **Left-arm reach at the release height (0.370 m), droop-compensated IK, yaw −90 (the only reachable release yaw):**
  * y ≤ −0.10: **no solution at any yaw** (0°, ±90°, 180°) for x 0.27–0.392 — the box cannot stay on the robot's right.
  * Grid x 0.23–0.30 × y +0.02…+0.12: **every cell solves** (margin ≥ 0.14 rad), so the usable window is the
    robot's left half of the table, and the box centre must sit in it.
  * Right arm: no solution for the same place poses, nor for the remote's near end, so the pick and the place must
    both be left-handed.
* **What the user needs to do:** box centre ≈ (0.25, +0.10) — 25 cm out, 10 cm to the **robot's** left (the user's
  right when standing at the table), long side left-right. The remote stays at (0.383, 0.050), 2.5 cm clear.
  Annotated frame: `~/OpenBot/Shared/box_target_213537.png`.

### 13.10 Warm perception session and the box at its current spot (2026-11-27)

The user keeps the box and remote where they are; the remote is dropped from above the rim. Dry run: passive
captures only. Code: `pipeline/perception_server.py` (warm process), `pipeline/perception_client.py`,
`pipeline/perception_session.py` (`PerceptionSession.init()` / `.trial()`); commit `4d2b332`.

**Timing (perception side, per trial).** Before: `perceive.capture` starts `compute_grasp` per capture,
48.5 s wall each (interpreter, stream, both TensorRT engines, GraspGen-X 14 s), 3 per trial. After, warm
(50 trials in 5 sessions, medians / max):

| stage | warm median | max | cold, once per session |
|---|---|---|---|
| frame grab (fresh frame) | 50 ms | 81 ms | stream start, in the 22 s server load |
| SAM 3.1 segmentation (2 prompts, TRT trunk + bf16) | 246 ms | 256 ms | in the 22 s load |
| FFS depth (TRT FP16, 8 iterations), in parallel with segmentation | 88 ms | 91 ms | in the 22 s load |
| run-dir write (lean; previews in a background thread) | 15 ms | 17 ms | — |
| capture total, client side | 312 ms | 352 ms | — |
| table watch | 43 ms | 55 ms | — |
| box (session cache) | 2 ms | 3 ms | session box 118–137 ms |
| **perception per trial** | **356 ms** | **401 ms** | — |
| session init: 5 frames 0.4 s apart + table init + median box | — | — | 1.9–2.3 s |
| grasp candidates (`perception_from_run`, GraspGen-X worker, in the harness) | 450 ms (226 ms with `skip_grasp_labels=("box",)`) | — | 10–15 s worker start |

**Accuracy impact of each change.**
* Lean writes, parallel segmentation + depth, no GraspGen pass in the capture: the same arrays (test
  `test_lean_parallel_capture_writes_the_same_arrays`, bit-identical depth/disp/segmap/masks); the pick path
  never read the capture's `grasps.json`.
* Masks of the first frame reused on the other init frames (`seg_once`): table ≤ 0.04 mm and ≤ 0.013°, box
  centre ≤ 0.33 mm, rim 0.04 mm (24 frames, own vs reused masks).
* 2 prompts (`remote control. box.`) instead of 3: remote centre/size/top within 0.3 mm (medians, 15 vs 24
  frames); segmentation 116 ms instead of 170 ms for the prompts.
* Box once per session, median of the 5 init frames: single frames scatter by up to 6.6–11.7 mm across the
  box and 1.6–6.1° in yaw; the session medians agree within 0.8 mm and 0.35° over 5 sessions. Reused only while
  the trial's watch passes and the box mask IoU ≥ 0.85, else re-measured.
* Table reference from 5 spaced frames (was 3): the FFS plane wobbles slowly (tilt std 0.08° within 1.3 s,
  0.15–0.17° across seconds; height std 0.75 mm). False tilt aborts with nothing moved: 1.3 % per watch with a
  3-frame reference, 0.4 % with 5. The 3 mm spread is applied to all 5 frames (estimated 4 % of sessions
  refuse, none did in 7). Limits unchanged (3 mm, 0.5°, 15 mm). Drift check: 30 watches over 60 s all passed,
  |dz| ≤ 2.4 mm, dtilt ≤ 0.28°, no trend (`docs/pickplace_drift_1127.json`).

**Box at its current spot** (session medians; `docs/pickplace_captures_1127.json`): centre (0.389, −0.136) m,
yaw 3.4–3.9°, opening 303–305 × 97 mm, outer 315 × 107 mm, rim 0.348–0.350 m, floor 0.241–0.242 m, table
0.2364–0.2378 m. Opening corners (0.537, −0.077), (0.234, −0.098), (0.241, −0.195), (0.544, −0.174). Every rim,
base and floor corner is inside the image; 74–78 % of the floor is seen (the hidden part: a ~20 mm strip along
the long wall nearer the robot's centre line, and the first ~20 mm at the near end). The open fingers clear the
walls by 0.1–0.5 mm across, so the release is above the rim only: object bottom ≈ 0.354 m, ≈ 112 mm drop. For
≥ 10 mm to every wall the remote's centre may sit ±85 mm along the box axis and ±21 mm across (remote along
the box); the nearest such point to the robot is ≈ (0.305, −0.142).

**GPU.** Resident while the server runs: SAM 3.1 worker 3.0 GB, FFS worker 1.5 GB (4.5 GB, TensorRT engines
and the SAM 3 heads; no PyTorch FFS weights). With 0.2 GB for the desktop, 4.9 GB remains of 9.6 GB. While loading, the seg worker peaks at 4.76 GB for about 1 s (fp32 load before the bf16 cast and the TRT trunk swap), so start the server before the cuRobo planner. Budget agreed with the planner: perception ≤ 4.5 GB steady, planner (cuRobo + GraspGen-X) ≤ 3.5 GB.
