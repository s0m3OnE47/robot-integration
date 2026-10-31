# Grasp pipeline

On-demand stereo grasp stack for robot intelligence:

**Jetson SBS stream → Grounded-SAM-2 → CREStereo depth → Contact-GraspNet**

## Quick start

Use the Grounded-SAM-2 venv (PyTorch + SAM2). System `/usr/bin/python3` is used automatically for GStreamer frame grab.

```bash
# Jetson must be streaming:
#   python3 /opt/robot-integration/scripts/stream_to_pc.py --host <THIS_PC_IP>

cd /home/aniket/Projects/Work/robot-integration
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp \
  --prompt "cup." \
  --jetson 192.168.50.168 \
  --no-cgn
```

With Contact-GraspNet (separate TF conda env `cgn`):

```bash
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp \
  --prompt "cup." \
  --jetson 192.168.50.168 \
  --cgn-python "$HOME/miniconda3/envs/cgn/bin/python"
```

Notes:
- Official `contact_graspnet_env.yml` (TF 2.2 / CUDA 10.1) does **not** run on RTX 3080 (Ampere). Use the `cgn` env (Python 3.8, TF 2.8, CUDA 11.2 + cuDNN 8.1) instead.
- PointNet2 ops were compiled for that env (`sm_86`).
- Scene export uses `.npz` so NumPy 2 (PyTorch env) ↔ NumPy 1 (TF env) stays compatible.

## Robot intelligence API

```python
from pipeline import GraspPipeline

with GraspPipeline(cgn_python="/path/to/cgn/bin/python") as pipe:
    result = pipe.compute_grasp("cup.")
    # result.grasps, result.run_dir, result.scene_npy
```

## OpenArm pick

1. Fill [`pipeline/calib/hand_eye.yaml`](calib/hand_eye.yaml) with camera→`openarm_link0` xyz/rpy and set `placeholder: false`.
2. Bring up the arm (CAN + controllers):

```bash
zsh scripts/openarm_pick.zsh
```

3. Plan a pick from an existing CGN run (dry-run writes `pick_plan.json`):

```bash
# Needs ROS 2 + openarm_description sourced for IK URDF
source ~/Projects/Work/openarm_ros2/install/setup.zsh
python3 -m pipeline.execute_pick --run-dir outputs/grasp_runs/<timestamp>
```

4. Execute on hardware (after hand-eye is real):

```bash
python3 -m pipeline.execute_pick --run-dir outputs/grasp_runs/<timestamp> --execute
```

Sequence: open gripper → pregrasp → grasp → close → lift. Uses the same
`FollowJointTrajectory` / `GripperCommand` actions as `~/Projects/Work/demo/wave_hi.py`.

Or chain after a live grasp:

```bash
Grounded-SAM-2/.venv/bin/python -m pipeline.compute_grasp \
  --prompt "cup." --jetson 192.168.50.168 \
  --cgn-python "$HOME/miniconda3/envs/cgn/bin/python" \
  --execute-pick
```

## Calibration

1. Prefer live TCP matrices from Jetson `:5001` (already scaled to 640×400 eyes)
2. Else local cache [`pipeline/calib/stereo_params.yaml`](calib/stereo_params.yaml)
3. Else `scp` from `aniket@kaioken-jetson.local:/opt/camera-calibration/data/calibration/stereo_params.yaml` (`--ssh-calib`)

## Outputs

`outputs/grasp_runs/<timestamp>/` contains `left.png`, `right.png`, `depth.npy`, `segmap.png`, `overlay.png`, `scene.npy`, `params.json`, and (if CGN ran) `grasps.json`.
