# Test report: TensorRT for Fast-FoundationStereo and SAM 3.1

Branch `trt-perception` (from `sam31-perception` 55ab05e), 2026-11-09. Author: Tara. No robot
motion, no bring-up, no CAN.

**Summary**

* **FFS is now a TensorRT FP16 engine by default, with the PyTorch path still selectable.**
  It was built with the FFS authors' single-ONNX route at our 640×416 input: checkpoint
  `23-36-37`, 8 iterations, `max_disp` 192.
  * Network time per frame drops from **62.2 to 36.0 ms**, and end to end from **71.9 to
    45.3 ms** (N = 36).
  * Accuracy matches PyTorch: median disparity difference 0.011 px, 99.99 % of valid pixels
    agree, and per-object depth agrees to **0.21 mm median, 0.71 mm worst**.
* **SAM 3.1: only the ViT image trunk can be converted, and not usefully.** I converted it
  with Meta's own real-valued RoPE option; the neck, text encoder, decoder and heads stay
  in PyTorch.
  * With TensorRT 10.16, every engine that runs the trunk's **attention in FP16 or BF16
    gives wrong features** (cosine 0.03 against PyTorch). I tried nine precision and
    export variants (§3).
  * It is only correct with attention in FP32. That engine matches PyTorch exactly (74/74
    objects found, mask IoU ≥ 0.996), but it is **slower**: 168.9 vs 144.1 ms for the
    image encode. It also costs about +3.5 GB of GPU memory.
  * So SAM 3.1 stays on **PyTorch by default**. The TensorRT trunk is opt-in, with
    `OPENARM_SAM31_RUNTIME=trt`.
* **End to end, SAM 3.1 + FFS → per-mask depth → grasp candidates:** **417.5 → 370.2 ms**
  (−11 %) with the new default (SAM PyTorch + FFS TensorRT).
* **Conveyor loop (YOLOE-26m + FFS):**
  * Loaded step on recorded frames with 2–4 objects: **114.4 → 81.7 ms**.
  * Live: **10.9 → 15.6 FPS**, which is the Jetson stream's own rate. In this live run no
    object of the prompted classes was detected, so it measures the loop without per-mask
    work.
* **INT8 was not attempted.** FP16 already meets the accuracy bar, and INT8 would need a
  calibration set; not built.

## 1. What runs where

| model | part | runtime by default | engine | build route |
|---|---|---|---|---|
| Fast-FoundationStereo `23-36-37` | whole network | **TensorRT FP16** (`OPENARM_FFS_RUNTIME=pytorch` for the checkpoint) | `weights/trt/ffs_23-36-37_416x640_it8_md192.engine`, 36.8 MiB | authors' `scripts/make_single_onnx.py` → TensorRT Python builder with `BuilderFlag.FP16`, the Python equivalent of their `trtexec --fp16` |
| SAM 3.1 | ViT image trunk (`backbone.vision_backbone.trunk`, 32 blocks, 1024 wide) | PyTorch (`OPENARM_SAM31_RUNTIME=trt` for the engine) | `weights/trt/sam31_vit_trunk_1008.engine`, 862 MiB: weight matmuls and the patch conv in FP16, attention and everything else FP32 | my export: Meta's `use_rope_real=True` ViT, with the fused bf16 `addmm_act` MLP op replaced by `fc2(GELU(fc1(x)))` for export only → ONNX opset 18 → TensorRT Python builder with per-layer precision |
| SAM 3.1 | neck, text encoder, geometry encoder, transformer decoder, segmentation head | PyTorch | — | not converted (below) |
| YOLOE-26m | whole model | PyTorch (Ultralytics) | — | not asked; it already takes about 17 ms |

**Routes not used, and why:**
* **FFS two-stage and plugin routes:** the two-stage route needs Triton between two
  engines. The plugin route needs `libffs_gwc_plugin.so` built from `cpp/` with a CUDA
  toolkit and the TensorRT headers, which the system has no matching toolchain for
  without a system install. The single-ONNX route needs neither, and it is the one the
  authors document first.
* **Docker:** not needed.
* **SAM 3.1 official export:** there isn't one. Meta's repo has no ONNX or TensorRT export;
  [issue #224](https://github.com/facebookresearch/sam3/issues/224) requests it. Community
  exports exist ([dataplayer12/SAM3-TensorRT](https://github.com/dataplayer12/SAM3-TensorRT),
  [Kishan200308/SAM3-TENSORRT-PYTHON](https://github.com/Kishan200308/SAM3-TENSORRT-PYTHON)),
  but they target SAM 3 through `transformers`, not this SAM 3.1 checkpoint and codebase.
* **SAM 3.1 parts left in PyTorch:**
  * The text encoder runs once per prompt phrase on very short sequences.
  * The decoder and heads are small, use data-dependent shapes (a variable number of
    detections) and run fp32 regions.
  * The image trunk is where the time goes (144 of about 245 ms), so it was the only part
    worth converting.

## 2. Setup and rebuild

Installs: pip wheels inside the two venvs only. `Grounded-SAM-2/.venv` is unchanged, and
nothing was installed system-wide or with sudo.

```bash
cd ~/Projects/Work/robot-integration
# TensorRT 10.16.1 (last series with FP16/BF16 builder flags; 11.x removed them).
# pypi.nvidia.com is ~0.3 MB/s over IPv6 here and ~35 MB/s over IPv4, so fetch with curl -4:
mkdir -p /tmp/trt_wheels && cd /tmp/trt_wheels
for p in libs:py3 bindings:cp312; do n=${p%%:*}; t=${p##*:}; f=tensorrt_cu12_${n}-10.16.1.11-${t}-none-manylinux_2_28_x86_64.whl
  curl -4 -L -O "https://pypi.nvidia.com/tensorrt-cu12-${n}/$f"; done
sha256sum tensorrt_cu12_libs-10.16.1.11-*.whl   # 8e45036e...0d516e4 (from the index)
cd ~/Projects/Work/robot-integration
for V in Fast-FoundationStereo/.venv sam3/.venv; do
  uv pip install --python $V/bin/python /tmp/trt_wheels/tensorrt_cu12_*-10.16.1.11-*.whl; done
uv pip install --python Fast-FoundationStereo/.venv/bin/python onnx onnxruntime-gpu
uv pip install --python sam3/.venv/bin/python onnx onnxscript
# engines (git-ignored, tied to this RTX 3080 + TensorRT 10.16.1 + driver; rebuild after any change)
python3 scripts/build_trt_engines.py --all       # ffs-onnx, ffs-engine, sam31-onnx, sam31-engine
```

* The bindings wheel provides the module `tensorrt_bindings`. The `tensorrt` meta-package
  is a source build that re-downloads the 4 GB libraries over the slow path, so it is not
  installed; `pipeline/trt_runner.py` imports `tensorrt_bindings` when `tensorrt` is
  missing.
* **TensorRT 11.4 was tried first and dropped.** It removes `BuilderFlag.FP16`: networks
  must be strongly typed, so FP16 would have to be baked into the ONNX. That departs from
  the authors' `--fp16` route, so I went back to 10.16.

| engine | parse | build | engine size | ONNX size |
|---|---|---|---|---|
| FFS 416×640 FP16 | 0.3 s | **628 s** (the authors' ONNX builds the cost volume from 48 shifted copies, a large graph; cause of the long build not profiled) | 36.8 MiB | 79 MiB |
| SAM 3.1 trunk, weights FP16 / attention FP32 | 4.0 s | **61 s** | 862 MiB | 1705 MiB |

ONNX export takes 22 s for FFS and 15 s for the SAM trunk. Engines and ONNX files live in
`weights/trt/`, which is ignored by `**/weights/`.

**Run** (the defaults already use FFS TensorRT):

```bash
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp --prompt "cup. box." --jetson 192.168.50.168 --no-cgn
OPENARM_FFS_RUNTIME=pytorch   ...    # FFS on the PyTorch checkpoint
OPENARM_SAM31_RUNTIME=trt     ...    # SAM 3.1 image trunk on TensorRT (slower, see §3)
sam3/.venv/bin/python -m pipeline.conveyor_loop --duration 30 --classes "cardboard box. package. parcel."
python3 scripts/bench_trt.py --all   # this report's numbers
```

* `meta.json` now records `depth_runtime` and `seg_runtime`.
* If an engine is missing or fails to load, the worker logs a loud warning and **falls
  back to PyTorch**, and the runtime it actually used is reported.

## 3. SAM 3.1: what could not be converted, and why

Reference: the production PyTorch trunk (bf16 parameters under bf16 autocast, complex
RoPE) on the preprocessed 1008×1008 image of `20261105_020554`. The metric is the cosine
similarity of the 1×1024×72×72 output. Raw results: `docs/tensorrt_sam31_trials.json`.

| trunk variant | cosine vs PyTorch | trunk time (median) |
|---|---|---|
| PyTorch (production) | — | **148.3 ms** |
| ONNX fp32 on onnxruntime CPU (export check) | 0.9990 | — |
| TensorRT FP32 | 0.9990 | 363.6 ms |
| TensorRT FP16 | **0.033** | — |
| TensorRT BF16 | **0.033** | — |
| FP16, normalisation/softmax/reduce pinned FP32 | **0.033** | — |
| FP16 matmul+conv only, everything else FP32 | **0.033** | — |
| FP16, attention matmuls with FP32 outputs, softmax FP32 | **0.033** | — |
| FP16 at builder optimisation levels 1 and 2 | **0.033** | — |
| FP16 from the newer dynamo (`torch.export`) ONNX | **0.033** | — |
| **FP16 weight matmuls + conv; attention matmuls and the rest FP32** (shipped, opt-in) | **0.9976** | 179.7 ms |

**Diagnosis:**
* The ONNX export is correct: onnxruntime and TensorRT FP32 both match PyTorch.
* The failure follows a single layer group. Whenever the 64 attention matmuls (QKᵀ and AV)
  receive FP16 or BF16 inputs, the output is unrelated to PyTorch's (cosine 0.03). That
  holds even with everything else in FP32 and even with FP32 outputs for those matmuls.
* PyTorch runs the same attention with bf16 inputs correctly (flash attention), so this
  looks like a TensorRT kernel or fusion issue on this graph, which I could not work
  around. It is not a precision limit of the model.
* With attention kept in FP32, the 5184-token global attention dominates: the trunk is 21 %
  slower than PyTorch and needs 3.4 GB of activation memory.

Forcing it further, e.g. writing a custom attention plugin, is beyond "convert what
converts cleanly". So **SAM 3.1 stays on PyTorch** until a TensorRT version handles this
attention, or Meta ships an export.

## 4. Timing

**Method.**
* 18 captures (§6) × 2 repeats = **N = 36 timed frames per configuration**, after **3
  warm-up frames** on the first capture (excluded, listed below).
* The FFS and SAM 3.1 networks are timed inside their workers, bracketed by
  `torch.cuda.synchronize()`. Client-side stages are wall time.
* *End to end* = segmentation → FFS → per-mask depth for every mask → grasp sampler for
  every mask.
* In the YOLOE loop step, FFS runs concurrently with YOLOE.
* Every configuration ran in its own process.
* **GPU contention:** only the desktop, remote-desktop and OpenBot processes were on the
  GPU (0.9–1.0 GB, about 5–30 % utilisation from the desktop). The game seen earlier today
  was **not** running, and I did not stop any of the user's programs.

| configuration | stage | N | mean | median | std | min | max |
|---|---|---|---|---|---|---|---|
| FFS alone, PyTorch | FFS network (worker, synced) | 36 | 62.2 | 62.3 | 0.7 | 60.6 | 63.3 |
| FFS alone, PyTorch | FFS end to end (client) | 36 | 71.9 | 72.0 | 0.9 | 70.0 | 74.4 |
| FFS alone, **TensorRT** | FFS network (worker, synced) | 36 | 36.0 | 36.0 | 0.4 | 35.2 | 37.5 |
| FFS alone, **TensorRT** | FFS end to end (client) | 36 | 45.3 | 45.2 | 0.5 | 44.5 | 47.2 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) | segmentation (client wall) | 36 | 254.9 | 249.3 | 12.1 | 242.2 | 283.4 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) |   SAM 3.1 image encoder | 36 | 147.8 | 144.0 | 6.0 | 143.0 | 160.6 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) |   SAM 3.1 text prompts (2 per frame) | 36 | 103.8 | 101.9 | 7.3 | 95.7 | 122.3 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) |   SAM 3.1 worker total | 36 | 251.6 | 246.5 | 12.0 | 239.1 | 278.9 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) | FFS network (worker, synced) | 36 | 58.8 | 58.2 | 2.0 | 56.1 | 63.6 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) | FFS end to end (client) | 36 | 67.7 | 66.9 | 2.3 | 64.5 | 73.4 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) | per-mask depth | 36 | 23.8 | 26.0 | 6.2 | 10.3 | 32.1 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) | grasp sampler | 36 | 71.2 | 80.0 | 23.4 | 19.2 | 99.2 |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) | **end to end** | 36 | 417.5 | 420.0 | 34.6 | 344.4 | 479.3 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** | segmentation (client wall) | 36 | 247.4 | 247.6 | 5.0 | 241.5 | 258.0 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** |   SAM 3.1 image encoder | 36 | 144.1 | 144.1 | 0.6 | 143.4 | 146.1 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** |   SAM 3.1 text prompts (2 per frame) | 36 | 100.2 | 100.2 | 4.8 | 94.9 | 109.9 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** |   SAM 3.1 worker total | 36 | 244.3 | 244.5 | 4.9 | 238.6 | 255.1 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** | FFS network (worker, synced) | 36 | 32.4 | 32.3 | 0.3 | 32.1 | 33.4 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** | FFS end to end (client) | 36 | 40.9 | 41.1 | 0.5 | 40.0 | 42.3 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** | per-mask depth | 36 | 21.0 | 22.1 | 5.5 | 9.5 | 30.2 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** | grasp sampler | 36 | 60.8 | 66.3 | 20.4 | 15.3 | 93.4 |
| **SAM 3.1 PyTorch + FFS TensorRT (new default)** | **end to end** | 36 | 370.2 | 371.8 | 27.6 | 306.5 | 411.9 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) | segmentation (client wall) | 36 | 266.3 | 266.7 | 3.1 | 262.1 | 270.8 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) |   SAM 3.1 image encoder | 36 | 168.9 | 168.9 | 0.4 | 168.1 | 170.0 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) |   SAM 3.1 text prompts (2 per frame) | 36 | 94.3 | 94.7 | 2.7 | 91.0 | 98.8 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) |   SAM 3.1 worker total | 36 | 263.2 | 263.5 | 2.8 | 259.2 | 267.8 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) | FFS network (worker, synced) | 36 | 32.4 | 32.3 | 0.2 | 32.1 | 32.9 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) | FFS end to end (client) | 36 | 40.6 | 40.6 | 0.5 | 39.6 | 41.6 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) | per-mask depth | 36 | 20.3 | 22.0 | 5.1 | 9.0 | 27.3 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) | grasp sampler | 36 | 61.8 | 69.5 | 20.0 | 15.3 | 84.2 |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) | **end to end** | 36 | 389.0 | 397.5 | 27.1 | 326.1 | 419.0 |
| YOLOE-26m loop step + FFS PyTorch | segmentation (client wall) | 36 | 44.2 | 34.2 | 35.5 | 15.0 | 164.0 |
| YOLOE-26m loop step + FFS PyTorch | FFS network (worker, synced) | 36 | 72.0 | 70.7 | 7.1 | 61.6 | 88.2 |
| YOLOE-26m loop step + FFS PyTorch | FFS end to end (client) | 36 | 87.8 | 86.6 | 10.3 | 69.7 | 106.5 |
| YOLOE-26m loop step + FFS PyTorch | per-mask depth | 36 | 19.8 | 19.5 | 11.0 | 2.6 | 65.3 |
| YOLOE-26m loop step + FFS PyTorch | **end to end** | 36 | 114.4 | 110.6 | 24.9 | 78.9 | 182.1 |
| YOLOE-26m loop step + **FFS TensorRT** | segmentation (client wall) | 36 | 51.0 | 45.9 | 30.3 | 18.8 | 150.2 |
| YOLOE-26m loop step + **FFS TensorRT** | FFS network (worker, synced) | 36 | 37.4 | 38.1 | 2.4 | 32.1 | 41.2 |
| YOLOE-26m loop step + **FFS TensorRT** | FFS end to end (client) | 36 | 52.4 | 51.3 | 5.5 | 42.9 | 70.9 |
| YOLOE-26m loop step + **FFS TensorRT** | per-mask depth | 36 | 20.5 | 21.1 | 8.6 | 3.0 | 34.7 |
| YOLOE-26m loop step + **FFS TensorRT** | **end to end** | 36 | 81.7 | 76.6 | 27.3 | 52.2 | 172.4 |

Warm-up frames, excluded from the table (end to end, or FFS end to end):
- FFS alone, PyTorch: 78, 74, 73 ms
- FFS alone, TensorRT: 49, 46, 47 ms
- SAM 3.1 PyTorch + FFS PyTorch (previous default): 485, 418, 405 ms
- SAM 3.1 PyTorch + FFS TensorRT (new default): 398, 343, 336 ms
- SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in): 432, 397, 366 ms
- YOLOE-26m loop step + FFS PyTorch: 764, 120, 101 ms
- YOLOE-26m loop step + FFS TensorRT: 684, 77, 68 ms

**Live conveyor loop** (`pipeline.conveyor_loop`, Jetson stream, 30 s each, prompt
"cup. box.", first 5 frames excluded):

| FFS runtime | N frames | mean | median | std | min | max | FPS |
|---|---|---|---|---|---|---|---|
| PyTorch (`outputs/conveyor/live_ffs_pytorch.csv`) | 315 | 91.8 | 77.1 | 55.4 | 72.3 | 374.8 | 10.9 |
| **TensorRT** (`outputs/conveyor/live_ffs_trt.csv`) | 451 | 64.2 | 63.6 | 6.6 | 50.5 | 146.1 | **15.6** (= stream rate) |

* YOLOE detected no object in these two live runs: the desk had changed again, and YOLOE
  found only 1 of the 2 desk-C objects even on the fresh captures. So these rates exclude
  per-mask work.
* The loaded case is the recorded-frame loop step in the table above: 81.7 ms on TensorRT
  (about 12 FPS) vs 114.4 ms on PyTorch (about 9 FPS).

## 5. Accuracy parity

### 5.1 FFS TensorRT vs PyTorch (same rectified pairs, 18 captures)

| metric | value |
|---|---|
| frames / pixels compared | 18 / 4,415,336 |
| disparity \|TRT − PyTorch\|: median / p95 / p99 / max | 0.011 / 0.053 / 0.173 / 29.4 px |
| pixels differing by > 1 px | 0.079 % |
| worst frame: median / p95 | 0.025 / 0.254 px |
| valid-mask agreement (worst frame) | 99.992 % |
| per-mask eroded median Z, \|TRT − PyTorch\|, 74 SAM 3.1 masks: median / p95 / max | 0.21 / 0.51 / 0.71 mm |
| per-mask height above support, \|TRT − PyTorch\|, 48 masks with valid height: median / max | 0.10 / 1.65 mm |

* The rare large differences (0.08 % of pixels over 1 px, maximum 29 px) were not
  localised in this report.
* At the object masks the depth difference stays under 0.71 mm.
* Per-object rows are in [`tensorrt_mask_depth.csv`](tensorrt_mask_depth.csv): Z
  median/mean/std/p5/p95, centroid and height, for PyTorch, TensorRT and their difference,
  on the SAM 3.1 PyTorch masks.

### 5.2 SAM 3.1 TensorRT trunk vs PyTorch (opt-in engine)

| metric | value |
|---|---|
| ground-truth objects (15 earlier captures + 3 fresh) | 74 |
| recall: PyTorch / TensorRT trunk | 74/74 / 74/74 |
| mask IoU TensorRT vs PyTorch, 74 matched objects: median / min | 0.9991 / 0.9964 |
| score difference \|TRT − PyTorch\|: median / max | 0.0000 / 0.0078 |
| captures where the detection count differs | 0 |

The masks are effectively identical. The engine is correct, just not faster.

## 6. Memory

The GPU peak is total `nvidia-smi` memory, polled every 0.2 s while each configuration ran.
The worker peaks are torch allocations; for TensorRT they also include the engine's
activation memory where the worker reports it (FFS), but **not** for the SAM trunk engine,
whose roughly 3.4 GB of activations appear only in the GPU total.

| configuration | GPU peak (total) | over baseline | worker peaks (torch + TRT activations) |
|---|---|---|---|
| FFS alone, PyTorch | 2211 MiB | +1221 MiB (baseline 990) | worker 590 MiB |
| FFS alone, TensorRT | 2634 MiB | +1715 MiB (baseline 919) | worker 1132 MiB |
| SAM 3.1 PyTorch + FFS PyTorch (previous default) | 5320 MiB | +4401 MiB (baseline 919) | sam_worker 3414 MiB, ffs_worker 592 MiB |
| SAM 3.1 PyTorch + FFS TensorRT (new default) | 5478 MiB | +4581 MiB (baseline 897) | sam_worker 3414 MiB, ffs_worker 1132 MiB |
| SAM 3.1 TensorRT trunk + FFS TensorRT (opt-in) | 8958 MiB | +8062 MiB (baseline 896) | sam_worker 3430 MiB, ffs_worker 1132 MiB |
| YOLOE-26m loop step + FFS PyTorch | 2945 MiB | +2058 MiB (baseline 887) | ffs_worker 615 MiB |
| YOLOE-26m loop step + FFS TensorRT | 3317 MiB | +2430 MiB (baseline 887) | ffs_worker 1132 MiB |

* The new default (SAM 3.1 PyTorch + FFS TensorRT) peaks at **5.5 GB of 10 GB**, only
  0.16 GB more than before.
* The TensorRT FFS worker uses about 0.5 GB more than the PyTorch one: TensorRT context
  plus engine activations.
* The opt-in SAM TensorRT trunk raises the peak to **9.0 GB**, too close to the 10 GB card
  for running alongside the conveyor loop.

## 7. Captures

* The 15 captures of `docs/SAM31_YOLO26_TEST_REPORT.md` §7: 2 recorded, 13 live.
* **3 fresh live captures** taken through the new default (SAM 3.1 PyTorch + FFS
  TensorRT) at 09:05–09:06:
  * `20261109_090556` and `090617`: a glass cup and a boxed LED pack.
  * `090638`: a person was holding the box open in front of the camera, so only the cup
    counts as ground truth there.
  * Live FFS TensorRT in these captures: 35.5 ms network, 48 ms end to end.
* Images are in `outputs/grasp_runs/<run>/` (`left.png`, `right.png`, `sam2/overlay.png`).
* Per-capture comparison data is in `trt_compare/`:
  `ffs_{pytorch,trt}_{disp,depth}.npy` and `sam31_{pytorch,trt}.npz`.

## 8. Recommendation

* **Keep FFS on TensorRT (now the default).** It is 1.7× faster on the network and saves
  26 ms per frame end to end, with sub-millimetre depth parity. It takes the conveyor loop
  to the Jetson's 15.6 FPS.
  * Rebuild the engine after any GPU, driver or TensorRT change: `build_trt_engines.py`,
    about 11 minutes.
  * For more speed, the `20-30-48` checkpoint or 4 iterations is the next lever.
* **Keep SAM 3.1 on PyTorch.** The only convertible part, the image trunk, isn't faster on
  TensorRT 10.16 once it's correct. Re-test when TensorRT is upgraded: the trial script
  takes about 2 minutes per variant.
  * A different lever for SAM 3.1 is fewer prompt phrases: each one costs about 50 ms.
* **No INT8.** FP16 FFS already has sub-mm parity. INT8 would need a calibration set and a
  separate accuracy check.
