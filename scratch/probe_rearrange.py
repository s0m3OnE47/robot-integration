#!/usr/bin/env python3
"""Dry-run probe: feasibility of two robot-only rearrangements (2026-11-27).

  1) drag the remote -x by fingertips on its far end, until its near end is past the box wall's
     near end (x < 0.24), then grasp the exposed end;
  2) push the box's near wall -y by 3-5 cm, away from the remote.

Both are closed-gripper contact moves, so only the fingertips may touch; the world is the capture's
points (the touched object excluded) and the table. Planning only; nothing moves.

Usage: probe_rearrange.py [capture] [--both|--drag|--push]
"""
import sys, json, math, collections
import numpy as np
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
from pipeline.curobo_reach import CuroboReach
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF
from pipeline.nudge import push_tool, face_point, CONTACT_GAP_M, CLOSED_FINGER_Q

cap = next((a for a in sys.argv[1:] if not a.startswith('--')), '20261127_123558')
which = 'both'
for a in ('--drag', '--push'):
    if a in sys.argv:
        which = a[2:]
rd = Path(ROOT) / 'outputs/grasp_runs' / cap
depth = np.load(rd / 'depth.npy').astype(np.float64)
K = calib_mod.get_rectified_K(json.loads((rd / 'params.json').read_text()))
T = load_T_body_cam(None)
seg = np.load(rd / 'sam2' / 'segmap.npy')
pts = ob.backproject_body(depth, K, T)
rem = mask_points(depth, seg == 1, K, T)[0]
box = mask_points(depth, seg == 2, K, T)[0]
import cv2
rem_d = cv2.dilate((seg == 1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
box_d = cv2.dilate((seg == 2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
rem_ex = mask_points(depth, rem_d, K, T)[0]
box_ex = mask_points(depth, box_d, K, T)[0]
TABLE = 0.2385

rem_c = np.median(rem, 0)
xy = rem[:, :2] - rem_c[:2]
w, v = np.linalg.eigh(np.cov(xy.T))
ax = v[:, 1]
u = xy @ ax
u0, u1 = np.percentile(u, 1), np.percentile(u, 99)
yaw_r = math.atan2(ax[1], ax[0])
print(f'remote centre {np.round(rem_c,4)} long-axis yaw {math.degrees(yaw_r):.1f} deg '
      f'len {(u1-u0)*1e3:.0f} mm')
# far end along +x (remote long axis points ~180 deg, so +x end = u0 side)
far = rem_c[:2] + ax * u0 if ax[0] < 0 else rem_c[:2] + ax * u1
near = rem_c[:2] + ax * u1 if ax[0] < 0 else rem_c[:2] + ax * u0
print(f'  ends (xy): {np.round(near,4)} .. {np.round(far,4)}')

gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm='left'))

def check(label, poses, exclude, extra_note='', meta_of=None):
    r = CuroboReach('left', variant='branch', seeds=16)
    r.set_world(table_top_z=TABLE, points_body=pts, exclude_points=exclude, voxel=0.01)
    res = r.reach(np.asarray(poses), gm, normal_branch=True, symmetric=False)
    f = np.nonzero(res.feasible)[0]
    print(f'{label}: {len(f)}/{len(poses)} feasible {extra_note}')
    out = []
    for i in f:
        sd, cd = r.collide(np.asarray([res.q_cmd[i] - gm.predict(res.q_cmd[i]).dq]),
                           finger_q=CLOSED_FINGER_Q)
        out.append((float(np.max(sd)), float(np.max(cd)), i))
    out.sort()
    for sd, cd, i in out[:5]:
        print(f'   idx {i}: scene {sd*1e3:+.1f} mm  self {cd*1e3:+.1f} mm')
    # nearest miss: the least-penetrating infeasible pose that has an IK command
    bad = [i for i in range(len(poses)) if i not in set(f) and res.q_cmd[i] is not None]
    if bad:
        sd, cd = r.collide(np.asarray([np.asarray(res.q_cmd[i]) - gm.predict(np.asarray(res.q_cmd[i])).dq
                                       for i in bad]), finger_q=CLOSED_FINGER_Q)
        j = int(np.argmin(np.maximum(sd, cd)))
        print(f'   nearest miss idx {bad[j]}: scene {sd[j]*1e3:+.1f} self {cd[j]*1e3:+.1f} mm '
              f'meta {meta_of[bad[j]] if meta_of else ""}')
    print('   reasons:', collections.Counter(x.split('(')[0].strip() for x in res.reason).most_common(6))
    r.close()
    return res

# ------------------------------------------------------------------ option 1: drag the remote -x
if which in ('both', 'drag'):
    z_c = TABLE + 0.0075                      # mid-height of the 14.6 mm remote
    contact = np.array([far[0], far[1], z_c])
    n = np.array([-1.0, 0.0])                 # push -x
    dist = 0.085                              # near end 0.285 -> 0.200
    starts, ends, meta = [], [], []
    for face in ('+X', '+Y', '-Y'):
        for lean in (-20, -10, 0, 10, 20, 30, 40):
            for side in (-40, -30, -20, -10, 0, 10, 20, 30, 40):
                R0 = push_tool(n, lean, (0, 0, 0), face, side)[:3, :3]
                front = R0 @ face_point(face)
                c_s = contact + np.array([+CONTACT_GAP_M, 0, 0])
                for tag, c in (('start', c_s), ('end', c_s + np.array([-dist, 0, 0]))):
                    tcp = c - front
                    Tp = push_tool(n, lean, tcp, face, side)
                    (starts if tag == 'start' else ends).append(Tp)
                    meta.append((face, lean, side, tag))
    check('DRAG start poses (box in world, remote out)', starts, rem_ex, meta_of=meta)
    check('DRAG end poses (box in world, remote out)', ends, rem_ex, meta_of=meta)

# ------------------------------------------------------------------ option 2: push the box -y
if which in ('both', 'push'):
    # near wall outer face at contact heights, x band 0.30..0.42
    for z in (0.258, 0.275, 0.295, 0.315):
        b = box[(np.abs(box[:, 2] - z) < 0.008) & (box[:, 0] > 0.30) & (box[:, 0] < 0.42)]
        print(f'  box near face at z {z:.3f}: y {np.percentile(b[:,1],99)*1e3:.1f} mm (n={len(b)})')
    contact_y = 0.0617
    contact_x = 0.35
    n2 = np.array([0.0, -1.0])
    starts2, ends2, meta2 = [], [], []
    for z_c in (0.258, 0.275, 0.295, 0.315):
        contact = np.array([contact_x, contact_y, z_c])
        for face in ('-Y', '+X', '-X'):
            for lean in (-20, -10, 0, 10, 20, 30, 40):
                for side in (-40, -30, -20, -10, 0, 10, 20, 30, 40):
                    R0 = push_tool(n2, lean, (0, 0, 0), face, side)[:3, :3]
                    front = R0 @ face_point(face)
                    c_s = contact + np.array([0.0, +CONTACT_GAP_M, 0.0])
                    for tag, c in (('start', c_s), ('end', c_s + np.array([0.0, -0.050, 0.0]))):
                        tcp = c - front
                        Tp = push_tool(n2, lean, tcp, face, side)
                        (starts2 if tag == 'start' else ends2).append(Tp)
                        meta2.append((z_c, face, lean, side, tag))
    check('BOX PUSH start poses (box in world)', starts2, rem_ex, meta_of=meta2)
    check('BOX PUSH end poses (box out, remote in)', ends2, box_ex, meta_of=meta2)
