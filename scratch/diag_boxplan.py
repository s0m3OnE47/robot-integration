import sys, json, numpy as np, cv2
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF
from pipeline.nudge import ObjectFootprint, plan_push, face_point, CONTACT_GAP_M, CLOSED_FINGER_Q
from pipeline.curobo_reach import CuroboReach
from pipeline.place_box import OrientedBox
rd=ROOT/'outputs/grasp_runs/20261127_123558_wallband'
depth=np.load(rd/'depth.npy').astype(np.float64); K=calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text())); T=load_T_body_cam(None)
seg=np.load(rd/'sam2'/'segmap.npy'); pts=ob.backproject_body(depth,K,T)
obj=mask_points(depth,seg==3,K,T)[0]; rem=mask_points(depth,seg==1,K,T)[0]
objf=ObjectFootprint.from_points(obj)
print('obj footprint',objf.centre,objf.axis,objf.length,objf.width)
pg=plan_push(objf, rem[:,:2], 0.2385, lean_deg=0.0, face='+X', side_lean_deg=20.0, object_height_m=0.1065)
print('dir',pg.direction,'contact',pg.contact_xy,'Tstart',pg.T_start[:3,3],'Tend',pg.T_end[:3,3],'hover',pg.T_hover[:3,3],'gap',pg.obstacle_gap_before_m)
near=mask_points(depth, cv2.dilate((seg==3).astype(np.uint8),np.ones((5,5),np.uint8))>0,K,T)[0]
gm=GravityModel(model=ChainModel(BIMANUAL_URDF,arm='left'))
q,info=gm.compensate(pg.T_start,orient=True)
print('compensate',q is not None, info if isinstance(info,dict) else info)
r=CuroboReach('left',variant='branch',seeds=24)
def pen(label, cub):
    r.set_world(table_top_z=0.2385, points_body=pts, exclude_points=near, extra_cuboids=cub, voxel=0.01)
    qq,ok,_,_=r.ik(np.asarray([pg.T_start]),world=False)
    if not ok[0]: print(label,'no IK'); return
    sd,cd=r.collide(np.asarray([qq[0]]),finger_q=CLOSED_FINGER_Q)
    print(label,'scene',float(sd[0])*1e3,'self',float(cd[0])*1e3)
cub=[OrientedBox('nudge_object',(float(objf.centre[0]),float(objf.centre[1]),0.2385+0.1065/2),(objf.length,objf.width,0.1065),objf.yaw).curobo()]
pen('with band cuboid',cub)
pen('no cuboid',[])
# only table
r.set_world(table_top_z=0.2385, points_body=None, exclude_points=None, extra_cuboids=cub, voxel=0.01)
sd,cd=r.collide(np.asarray([q]),finger_q=CLOSED_FINGER_Q); print('table+band only',float(sd[0])*1e3,float(cd[0])*1e3)

print('--- subsets')
for label, keep_seg in (('remote only', 1), ('box only', 2), ('everything', None)):
    if keep_seg is None:
        P = pts
    else:
        P = mask_points(depth, seg == keep_seg, K, T)[0]
    r.set_world(table_top_z=0.2385, points_body=P, exclude_points=None, extra_cuboids=[], voxel=0.01)
    sd, cd = r.collide(np.asarray([q]), finger_q=CLOSED_FINGER_Q)
    print(label, 'scene', float(sd[0])*1e3, 'self', float(cd[0])*1e3)

r.close()
