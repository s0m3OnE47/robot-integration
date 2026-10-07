# Isaac Sim / Isaac Lab (OpenArm)

Pinned stack for this machine (RTX 3080 10 GB):

| Component | Version | Location |
|-----------|---------|----------|
| Conda env | `env_isaaclab` (Python 3.11) | `~/miniconda3/envs/env_isaaclab` |
| Isaac Sim | 5.1.0 (pip) | conda env site-packages |
| Isaac Lab | v2.3.0 | `~/Projects/Work/IsaacLab` |
| OpenArm envs | enactic/openarm_isaac_lab | `~/Projects/Work/openarm_isaac_lab` |

## Activate

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate env_isaaclab
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y
export TERM=xterm-256color
export CMAKE_ROOT=/usr/share/cmake-3.28   # only needed if rebuilding native bits
```

## Smoke-tested

```bash
cd ~/Projects/Work/openarm_isaac_lab
python ./scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Lift-Cube-OpenArm-v0 --num_envs 1 --max_iterations 1 --headless
```

Completed one learning iteration on this GPU (10 GB). Keep `--num_envs 1` (or low) to avoid VRAM exhaustion.

## Notes

- Local import fix applied in `openarm_isaac_lab`: `from source.openarm.openarm...` → `from openarm...` so the editable install resolves.
- Isaac is **not** wired into the real-arm vision / MoveIt pick path; OpenArm sim2real code is still unreleased.
- Prefer Isaac Lab 2.3 + Isaac Sim 5.1 over newer 6.x on this 10 GB card.
