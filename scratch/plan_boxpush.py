#!/usr/bin/env python3
"""Dry-run plan of the box rearrangement (push the box's near wall -y away from the remote).

The box's near-wall band is used as the pushed object (a synthetic segment, so the existing nudge
planner can plan it); the remote's segment is the obstacle. Nothing moves.

Usage: plan_boxpush.py [capture] [push_m]
"""
import sys, json, shutil, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT/'scripts'):
    sys.path.insert(0, str(p))
from types import SimpleNamespace

cap = next((a for a in sys.argv[1:] if not a.startswith('/') and not a.replace('.','').isdigit()
            and not Path(a).exists()), '20261127_123558')
src = ROOT/'outputs'/'grasp_runs'/cap
dst = ROOT/'outputs'/'grasp_runs'/f'{cap}_wallband'
TOP = 0.2385

import cv2
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
depth = np.load(src/'depth.npy').astype(np.float64)
params = json.loads((src/'params.json').read_text())
K = calib_mod.get_rectified_K(params); T = load_T_body_cam(None)
seg = np.load(src/'sam2'/'segmap.npy').copy()
H, W = depth.shape
uu, vv = np.meshgrid(np.arange(W), np.arange(H))
rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)
body = (rays * depth[..., None]) @ T[:3, :3].T + T[:3, 3]
# the near-wall band: box, low (below the flap), on the near side
band = (seg == 2) & (body[..., 2] > TOP + 0.002) & (body[..., 2] < TOP + 0.070) & \
       (body[..., 1] > 0.030) & (body[..., 1] < 0.080) & (body[..., 0] > 0.26) & (body[..., 0] < 0.45)
print(f'wall band pixels: {int(band.sum())}')
if not dst.exists():
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('ffs', 'sam31', 'scene.npz', '*_boxpush*'))
seg2 = seg.copy(); seg2[band] = 3
np.save(dst/'sam2'/'segmap.npy', seg2)

import pick_place_trials as PPT
import run_instruction as RI
from pipeline.autonomy import DRYRUN_PICK_ZONE_1127, DRYRUN_PLACE_ZONE_1127
live = PPT._StaticLive(PPT.scene_with_top(TOP))
skip = RI.CONTAINER_WORDS
world = RI.world_from_capture(dst, live.get(), pick_zone=DRYRUN_PICK_ZONE_1127, skip_grasp_labels=skip)
bargs = SimpleNamespace(arm='left', no_droop=False, planner='curobo', speed=0.05, prompt='remote control. box.')
real, ex, guard = RI.build_dry_backend(bargs, world, live, dst, print, reach_factory=None,
                                      pick_zone=DRYRUN_PICK_ZONE_1127, place_zone=DRYRUN_PLACE_ZONE_1127)
print('q_home', np.round(ex.q_start(), 3))
pp = ex.plan_nudge(dst, 3, 1, None, zone=DRYRUN_PICK_ZONE_1127, object_height_m=0.1065, edge_unseen_ok=True, object_cuboid_in_world=False)
print(json.dumps(pp.to_dict(), indent=1))
(ROOT/'docs'/f'boxpush_plan_{cap}.json').write_text(json.dumps(pp.to_dict(), indent=1))
ex.close()
