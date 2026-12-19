import sys, json, math, numpy as np
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1]); sys.path.insert(0,ROOT)
from pipeline.curobo_reach import CuroboReach
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF
from pipeline.nudge import push_tool, face_point, CONTACT_GAP_M, CLOSED_FINGER_Q
from pipeline.drop_place import tilted_tool
import cv2
cap='20261127_123558'; rd=Path(ROOT)/'outputs/grasp_runs'/cap
depth=np.load(rd/'depth.npy').astype(np.float64); K=calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text())); T=load_T_body_cam(None)
seg=np.load(rd/'sam2/segmap.npy'); pts=ob.backproject_body(depth,K,T)
ex=lambda s: mask_points(depth, cv2.dilate((seg==s).astype(np.uint8),np.ones((5,5),np.uint8))>0, K, T)[0]
rem_ex, box_ex = ex(1), ex(2); TABLE=0.2385
gm=GravityModel(model=ChainModel(BIMANUAL_URDF, arm='left'))
r=CuroboReach('left',variant='branch',seeds=24)
def pen(Tp, exclude):
    r.set_world(table_top_z=TABLE, points_body=pts, exclude_points=exclude, voxel=0.01)
    q,ok,pe,re_=r.ik(np.asarray([Tp]), world=False)
    if not ok[0]: return None
    sd,cd=r.collide(np.asarray([q[0]]), finger_q=CLOSED_FINGER_Q)
    return float(sd[0]), float(cd[0])
# sanity
for nm,Tp in [('free topdown 0.20,0.145,0.28',tilted_tool((0.20,0.145,0.28),0)),
              ('free topdown 0.30,0.145,0.28',tilted_tool((0.30,0.145,0.28),0)),
              ('remote nudge start',tilted_tool((0.3519,0.1077,0.2606),math.radians(180),math.radians(40),math.radians(20)))]:
    print(nm, 'box-in:', pen(Tp, rem_ex), 'box-out:', pen(Tp, box_ex))
# box push best candidate: z .258 face +X lean 30 side 40, start 10mm short
for gap in (0.005,0.010,0.020,0.030,0.050):
    contact=np.array([0.35,0.0617,0.258]); n2=np.array([0.,-1.])
    R0=push_tool(n2,30,(0,0,0),'+X',40)[:3,:3]
    c=contact+np.array([0,CONTACT_GAP_M,0]); c=np.array([c[0],contact[1]+gap,c[2]])
    tcp=c-R0@face_point('+X'); Tp=push_tool(n2,30,tcp,'+X',40)
    print(f'boxpush +X lean30 side40 gap {gap*1e3:.0f}mm: box-in {pen(Tp,rem_ex)} box-out {pen(Tp,box_ex)}')
# drag best candidate +Y lean 30 side 0, start / end
rem_c=np.median(mask_points(depth,seg==1,K,T)[0],0); xy=mask_points(depth,seg==1,K,T)[0][:,:2]-rem_c[:2]
w,v=np.linalg.eigh(np.cov(xy.T)); ax=v[:,1]; u=xy@ax; u0,u1=np.percentile(u,1),np.percentile(u,99)
far=rem_c[:2]+(ax*u0 if ax[0]<0 else ax*u1)
for lean in (30,40):
    for side in (0,10):
        for tag,dx in (('start',0.010),('end',-0.075)):
            R0=push_tool(np.array([-1.,0.]),lean,(0,0,0),'+Y',side)[:3,:3]
            contact=np.array([far[0]+dx,far[1],TABLE+0.0075]); tcp=contact-R0@face_point('+Y')
            Tp=push_tool(np.array([-1.,0.]),lean,tcp,'+Y',side)
            print(f'drag +Y lean{lean} side{side} {tag}: box-in {pen(Tp,rem_ex)} box-out {pen(Tp,box_ex)}')
r.close()
