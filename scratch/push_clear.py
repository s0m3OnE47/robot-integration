#!/usr/bin/env python3
"""Settled clearance of the +40 deg box-push contact pose, against the box's known wall and flap solids.

The command is droop-compensated, then the SETTLED pose is measured: hand/arm sample points vs every
box wall and flap cuboid (positive = clear), plus the cuRobo closed-finger world. Usage: push_clear.py"""
import sys, json, math
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF
from pipeline.nudge import push_tool, face_point, CLOSED_FINGER_Q, CLOSED_SPREAD_Y
from pipeline.curobo_reach import CuroboReach
from pipeline.table_guard import arm_points
from pipeline.place_box import OrientedBox, BoxGeometry

cap = '20261127_123558'
rd = ROOT/'outputs'/'grasp_runs'/cap
box = BoxGeometry.from_dict('box', json.loads((ROOT/'docs/box_geom_1234.json').read_text()))
depth = np.load(rd/'depth.npy').astype(np.float64)
K = calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text()))
T = load_T_body_cam(None)
pts = ob.backproject_body(depth, K, T)
gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm='left'))
r = CuroboReach('left', variant='branch', seeds=24)
r.set_world(table_top_z=0.2385, points_body=pts, extra_cuboids=box.curobo_cuboids(), voxel=0.01)

# the near long wall, outer face: through (cx, cy+half_w), direction along the box yaw
half = box.inner_w_m/2 + box.wall_m
dirv = np.array([math.cos(box.yaw_rad), math.sin(box.yaw_rad)])
normal = np.array([-math.sin(box.yaw_rad), math.cos(box.yaw_rad)])

def wall_xy(x_contact):
    base = np.array([box.centre_xyz[0], box.centre_xyz[1]]) + normal*half
    t = (x_contact - base[0]) / dirv[0]
    return base + dirv*t

solids = box.solids()
flaps = [OrientedBox(str(c.get('name')), tuple(c['pose'][:3]), tuple(c['dims']),
                    2*math.atan2(c['pose'][6], c['pose'][3]))
         for c in (box.collision_cuboids or []) if str(c.get('name','')).startswith('box_flap')]
rows = []
for gap in (0.010, 0.020):
    for side in (30, 35, 40):
        for xc in (0.30, 0.32, 0.35, 0.38):
            for zc in (0.264, 0.270, 0.276):
                contact = np.array([*wall_xy(xc), zc])
                n = np.array([0.0, -1.0]); n3 = np.array([0.0, -1.0, 0.0])
                R0 = push_tool(n, 40, (0,0,0), '+X', side)[:3,:3]
                start_face = contact - n3*gap
                tcp = start_face - R0 @ face_point('+X')
                Tp = push_tool(n, 40, tcp, '+X', side)
                q, ok, _, _ = r.ik(np.asarray([Tp]), world=False)
                if not ok[0]:
                    continue
                qc, info = gm.compensate(Tp, q0=q[0], orient=True, continuity=False)
                if qc is None:
                    continue
                qs = qc - gm.predict(qc).dq
                Ts = gm.model.tcp_pose(qs)
                P, rad, cats, lab = arm_points(gm.model, qs, CLOSED_SPREAD_Y)
                clr = []
                for s_ in solids + flaps:
                    d = s_.sdf(P) - rad
                    j = int(np.argmin(d))
                    clr.append((float(d[j]), s_.id, lab[j]))
                dz = P[:,2] - rad - 0.2385
                j = int(np.argmin(dz)); clr.append((float(dz[j]), 'table', lab[j]))
                worst = min(clr)
                sd, cd = r.collide(np.asarray([qs]), finger_q=CLOSED_FINGER_Q)
                rows.append((worst[0], gap, side, xc, zc, float(np.max(sd)), info.get('residual_mm'), Ts[:3,3], worst))
rows.sort(reverse=True)
for c, gap, side, xc, zc, pen, res, tcp, worst in rows[:12]:
    print(f'settled clearance {c*1e3:+6.1f} mm  gap {gap*1e3:2.0f} side {side:2d} x {xc:.2f} z {zc:.3f}  '
          f'curobo_pen {pen*1e3:+5.1f} mm residual {res:.2f}  tcp {np.round(tcp,4)}  worst {worst[1]}/{worst[2]}')
print('n', len(rows), 'with >=5 mm:', sum(1 for x in rows if x[0] >= 0.005))
r.close()
