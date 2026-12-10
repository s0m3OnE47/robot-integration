# Full TensorRT SAM 3.1 backend for the arm pipeline

**2026-12-10.** The SAM 3.1 segmenter can now run through the C++ TensorRT
runner in `~/Projects/Work/sam3-cpp`. It is the default when its files are
present, with automatic fallback to the existing Python worker.

## What changed, and what did not

The arm pipeline already ran the SAM 3.1 **vision trunk** on TensorRT. The text
encoder, detector and mask head stayed in PyTorch. The new backend puts all
three engines in one C++ process: vision, text and detector. That is where the
remaining time was.

This is **not** the 2.15x headline from the standalone benchmark. That headline
replaced Meta's entire Python implementation. The arm had already replaced the
largest part.

## Measured result

Four recorded desk frames, prompt `remote control. box.`, 640x400, RTX 3080:

| Backend | Wall per capture | Worker image | Worker prompts | Worker total |
|---|---:|---:|---:|---:|
| Current: TRT trunk + PyTorch rest | 190-199 ms | ~91 ms | ~100 ms | ~193 ms |
| New: full TensorRT C++ | **127-133 ms** | ~86 ms | ~41 ms | ~130 ms |

Steady-state saving: **about 58-63 ms per capture, 30-32% of segmentation
time**. The first request after startup is slower (about 171 ms) because the
engines and CUDA kernels are cold; the server warms on the first frame.

Measured through the real `GraspPipeline` on one recorded frame, four calls,
median (grasp sampling disabled):

| Stage | Current path | Full TensorRT | Change |
|---|---:|---:|---:|
| Segmentation | 193.6 ms | 135.2 ms | **-58.4 ms (-30%)** |
| Segmentation + depth | 252.7 ms | 193.7 ms | **-59.0 ms (-23%)** |
| With the report's 68 ms grasp sampler | ~321 ms | ~262 ms | -59 ms |
| Pick trial, grasp-cache hit | 2.99 s | ~2.93 s | -2.0% |

So the arm cycle gains about **2%**, or about 4% if the post-place check takes
another capture. The perception stage gains 23%.

## Mask parity

Compared with the current SAM 3.1 worker on the same four frames:

| Frame | Remote IoU | Box IoU | Max score delta | Area difference |
|---|---:|---:|---:|---:|
| `20261127_190453_2` | 0.9938 | 0.9978 | 0.009 | 1 px |
| `20261127_110054` | 0.9946 | 0.9959 | 0.012 | 1 px |
| `20261127_135810_2` | 0.9954 | 0.9985 | 0.041 | 0 px |
| `20261127_170633` | 0.9931 | 0.9975 | 0.005 | 1-6 px |

Both prompts were found on every frame. Boxes are within 0.2 px. At the
pipeline threshold of 0.5, the C++ path returns the same number of objects as
the current path. At 0.3 it can return one extra low-score box (0.333 on
`135810_2`), which the 0.5 threshold removes.

## How to select it

| Setting | Backend |
|---|---|
| unset (default) | C++ TensorRT, falls back to the Python worker if files are missing |
| `OPENARM_SAM31_RUNTIME=trt` | Current path: TensorRT vision trunk, PyTorch text/detector |
| `OPENARM_SAM31_RUNTIME=pytorch` | Full PyTorch SAM 3.1 |

The C++ files can be overridden:

```bash
OPENARM_SAM3CPP_BIN=.../sam3_trt
OPENARM_SAM3CPP_ENGINES=.../engines/trt
OPENARM_SAM3CPP_GGML=.../models/sam3.1-f16.ggml
```

Defaults point at `~/Projects/Work/sam3-cpp`. If any file is missing, the
pipeline prints a warning and uses the old `trt` path. It does not fail the
capture.

## Requirements

- The C++ runner must be built with TensorRT and CUDA:
  `cmake --build ~/Projects/Work/sam3-cpp/build-trt -j`.
- It loads the three engines and the tokenizer once, at startup (about 2.6 s).
- The tokenizer is read from the SAM 3.1 GGML file; tensor data is skipped, so
  this is a disk dependency, not 1.7 GB of extra RAM.

## Scope and open checks

- Parity is measured on **four recorded frames**, two prompts, one camera and
  one GPU. It is not the 18-capture, 74-object validation used for the trunk
  engine.
- The pipeline timing is **one recorded frame, four calls, grasp sampling
  disabled**. It is not a full pick trial.
- No live arm motion has been run with this backend. Live picks remain off.
- The C++ path covers image text prompts only. Box prompts, point prompts,
  video tracking and refinement stay on the ggml path; this pipeline does not
  use them.
- The C++ runner has no NMS, matching Meta's image processor default. The
  threshold is applied before sorting.
- If the robot scene or camera changes substantially, rerun the four-frame
  parity check before trusting the default.

## Reproduce

```bash
cd ~/Projects/Work/robot-integration
python3 - <<'PY'
import cv2, time
from pipeline.segment import make_segmenter
seg = make_segmenter()
bgr = cv2.imread("outputs/grasp_runs/20261127_190453_2/left.png")
t = time.perf_counter()
seg.run(bgr, "remote control. box.")
print(type(seg).__name__, (time.perf_counter() - t) * 1e3, "ms")
seg.close()
PY
```
