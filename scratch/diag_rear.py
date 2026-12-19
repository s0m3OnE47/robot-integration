import sys, json, math, numpy as np
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1]); sys.path.insert(0,ROOT)
from pipeline.curobo_reach import CuroboReach
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF
from pipeline.drop_place import tilted_tool
from pipeline.nudge import push_tool, face_point
cap='20261127_123558'; rd=Path(ROOT)/'outputs/grasp_runs'/cap
depth=np.load(rd/'depth.npy').astype(np.float64); K=calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text())); T=load_T_body_cam(None)
seg=np.load(rd/'sam2/segmap.npy'); pts=ob.backproject_body(depth,K,T)
import cv2
rem_ex=mask_points(depth, cv2.dilate((seg==1).astype(np.uint8),np.ones((5,5),np.uint8))>0, K, T)[0]
gm=GravityModel(model=ChainModel(BIMANUAL_URDF, arm='left'))
r=CuroboReach('left',variant='branch',seeds=32)
r.set_world(table_top_z=0.2385, points_body=pts, exclude_points=rem_ex, voxel=0.01)
poses=[]; names=[]
def add(name,Tp): poses.append(Tp); names.append(name)
for yaw_deg in (0, 90, 180, 270):
    add(f'topdown yaw{yaw_deg} 0.35,0.15,0.28', tilted_tool((0.35,0.15,0.28), math.radians(yaw_deg)))
for x in (0.34,0.38,0.40,0.42,0.44):
    for pitch in (0,20,40):
        add(f'topdown x{x} pitch{pitch}', tilted_tool((x,0.15,0.28), 0, 0, math.radians(pitch)))
for lean in (0,20,40):
    for side in (-40,-20,0,20,40):
        n=np.array([-1.0,0.0]); R0=push_tool(n,lean,(0,0,0),'+X',side)[:3,:3]
        contact=np.array([0.428,0.153,0.2455]); tcp=contact-R0@face_point('+X')
        add(f'push+X lean{lean} side{side} yaw{tilted_tool}', push_tool(n,lean,tcp,'+X',side))
for i,Tp in enumerate(poses):
    front=Tp[:3,:3]@face_point('+X')+Tp[:3,3]
res=r.reach(np.asarray(poses), gm, normal_branch=True, symmetric=False)
for i,nm in enumerate(names):
    print(f'{i:2d} {nm[:38]:38s} ik_free={bool(res.ik_free[i])} ik_world={bool(res.ik_world[i])} '
          f'settled_free={bool(res.settled_collision_free[i])} why={res.reason[i][:40]}')
r.close()
