import sys, json, numpy as np, cv2, math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF
from pipeline.nudge import push_tool, face_point, CLOSED_FINGER_Q, CONTACT_GAP_M
from pipeline.curobo_reach import CuroboReach
from pipeline.autonomy import DRYRUN_PICK_ZONE_1127 as Z
rd=ROOT/'outputs/grasp_runs/20261127_123558_wallband'
depth=np.load(rd/'depth.npy').astype(np.float64); K=calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text())); T=load_T_body_cam(None)
seg=np.load(rd/'sam2'/'segmap.npy'); pts=ob.backproject_body(depth,K,T)
near=mask_points(depth, cv2.dilate((seg==3).astype(np.uint8),np.ones((5,5),np.uint8))>0,K,T)[0]
gm=GravityModel(model=ChainModel(BIMANUAL_URDF,arm='left'))
r=CuroboReach('left',variant='branch',seeds=32)
r.set_world(table_top_z=0.2385, points_body=pts, exclude_points=near, voxel=0.01)
rows=[]
for face in ('+X','+Y'):
  for lean in (20,30,40):
    for side in (20,30,40):
      for z in (0.258,0.275,0.295):
        n=np.array([0.,-1.]); R0=push_tool(n,lean,(0,0,0),face,side)[:3,:3]
        contact=np.array([0.35,0.0617,z]); c=contact+np.array([0,CONTACT_GAP_M,0])
        tcp=c-R0@face_point(face); Tp=push_tool(n,lean,tcp,face,side)
        q,ok,_,_=r.ik(np.asarray([Tp]),world=False)
        if not ok[0]: continue
        sd,cd=r.collide(np.asarray([q[0]]),finger_q=CLOSED_FINGER_Q)
        rows.append((float(max(sd[0],cd[0])),face,lean,side,z,tuple(np.round(Tp[:3,3],4)),bool(Z.contains(Tp[:3,3]))))
rows.sort()
for x in rows[:10]: print('pen %+6.1f mm  %s lean%2d side%2d z%.3f tcp%s zone%s'%(x[0]*1e3,x[1],x[2],x[3],x[4],x[5],x[6]))
print('total poses with IK',len(rows),'free',sum(1 for x in rows if x[0]<=0))
r.close()
