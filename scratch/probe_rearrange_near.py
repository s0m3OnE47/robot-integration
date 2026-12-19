#!/usr/bin/env python3
"""Nearest-miss numbers for the two rearrangements (dry run): world-free IK for every candidate, then
closed-finger collision penetration against the box (drag) or the remote (box push)."""
import sys, json, math, collections
import numpy as np
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1]); sys.path.insert(0, ROOT)
from pipeline.curobo_reach import CuroboReach
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF, is_normal_branch
from pipeline.nudge import push_tool, face_point, CONTACT_GAP_M, CLOSED_FINGER_Q
import cv2

cap = '20261127_123558'; rd = Path(ROOT)/'outputs/grasp_runs'/cap
depth = np.load(rd/'depth.npy').astype(np.float64)
K = calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text())); T = load_T_body_cam(None)
seg = np.load(rd/'sam2/segmap.npy'); pts = ob.backproject_body(depth, K, T)
rem = mask_points(depth, seg == 1, K, T)[0]; box = mask_points(depth, seg == 2, K, T)[0]
ex = lambda s: mask_points(depth, cv2.dilate((seg == s).astype(np.uint8), np.ones((5,5),np.uint8)) > 0, K, T)[0]
rem_ex, box_ex = ex(1), ex(2); TABLE = 0.2385
gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm='left'))
rem_c = np.median(rem, 0); xy = rem[:,:2]-rem_c[:2]; w, v = np.linalg.eigh(np.cov(xy.T)); ax = v[:,1]
u = xy@ax; u0, u1 = np.percentile(u,1), np.percentile(u,99)
far = rem_c[:2] + (ax*u0 if ax[0] < 0 else ax*u1)

def rank(label, poses, meta, exclude, dst):
    r = CuroboReach('left', variant='branch', seeds=24)
    r.set_world(table_top_z=TABLE, points_body=pts, exclude_points=exclude, voxel=0.01)
    q, ok, pe, re_ = r.ik(np.asarray(poses), world=False)
    rows = []
    for i in np.nonzero(ok)[0]:
        if not is_normal_branch(q[i], 'left'):
            continue
        sd, cd = r.collide(np.asarray([q[i]]), finger_q=CLOSED_FINGER_Q)
        rows.append((max(float(sd[0]), float(cd[0])), i))
    print(f'{label}: {len(rows)} poses with world-free IK on the normal branch of {len(poses)}')
    rows.sort()
    for pen, i in rows[:6]:
        print(f'   penetration {pen*1e3:+6.1f} mm  {meta[i]}')
    if rows:
        best = rows[0][0]
        print(f'   nearest miss {best*1e3:+.1f} mm')
        json.dump({'label': label, 'n_ik': len(rows), 'best_pen_m': best,
                   'best': [{'pen_m': s, 'meta': list(map(str, meta[i]))} for s, i in rows[:6]]},
                  open(dst, 'w'), indent=1)
    r.close()

# ---- drag start (behind the far end, 10 mm short) -------------------------------
z_c = TABLE + 0.0075
contact = np.array([far[0], far[1], z_c]); n = np.array([-1.0, 0.0])
P, M = [], []
for face in ('+X', '+Y', '-Y'):
    for lean in (-20,-10,0,10,20,30,40):
        for side in (-40,-30,-20,-10,0,10,20,30,40):
            R0 = push_tool(n, lean, (0,0,0), face, side)[:3,:3]
            c = contact + np.array([+CONTACT_GAP_M, 0, 0]); tcp = c - R0@face_point(face)
            P.append(push_tool(n, lean, tcp, face, side)); M.append((face, lean, side, 'start'))
rank('DRAG start (box in world, remote out)', P, M, rem_ex, '/tmp/rearrange_drag.json')

# ---- box push start (10 mm short of the near wall) ------------------------------
P2, M2 = [], []
for z in (0.258, 0.275, 0.295, 0.315, 0.335):
    contact = np.array([0.35, 0.0617, z]); n2 = np.array([0.0, -1.0])
    for face in ('-Y', '+X', '-X', '+Y'):
        for lean in (-20,-10,0,10,20,30,40):
            for side in (-40,-30,-20,-10,0,10,20,30,40):
                R0 = push_tool(n2, lean, (0,0,0), face, side)[:3,:3]
                c = contact + np.array([0.0, +CONTACT_GAP_M, 0.0]); tcp = c - R0@face_point(face)
                P2.append(push_tool(n2, lean, tcp, face, side)); M2.append((z, face, lean, side, 'start'))
rank('BOX PUSH start (box in world, remote out)', P2, M2, rem_ex, '/tmp/rearrange_push.json')
