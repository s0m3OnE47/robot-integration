#!/usr/bin/env python3
"""Dry-run analysis: cuRobo scene penetration of every droop-compensable level-jaw grasp of the remote (nearest miss).
Planning only; nothing moves. Usage: grasp_nearest_miss.py <capture>"""
import sys, json, math, numpy as np, cv2, collections
ROOT='/home/aniket/Projects/Work/robot-integration'; sys.path.insert(0,ROOT)
from pathlib import Path
from pipeline.curobo_reach import CuroboReach
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF, SeedPool
from pipeline.drop_place import tilted_tool
from pipeline.table_guard import FINGERTIP_Z, PAD_HALF_X
rd=Path(ROOT)/'outputs/grasp_runs'/(sys.argv[1] if len(sys.argv)>1 else '20261127_123622')
depth=np.load(rd/'depth.npy').astype(np.float64); K=calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text())); T=load_T_body_cam(None)
seg=np.load(rd/'sam2/segmap.npy'); pts=ob.backproject_body(depth,K,T)
rem=mask_points(depth,seg==1,K,T)[0]
excl=mask_points(depth, cv2.dilate((seg==1).astype(np.uint8),np.ones((5,5),np.uint8))>0, K, T)[0]
c=np.median(rem,0); xy=rem[:,:2]-c[:2]; w,v=np.linalg.eigh(np.cov(xy.T)); ax=v[:,1]; u=xy@ax
u0,u1=np.percentile(u,1),np.percentile(u,99)
yaw0=math.atan2(ax[1],ax[0])
gm=GravityModel(model=ChainModel(BIMANUAL_URDF,arm='left')); gm.seed_pool=SeedPool(gm)
qs=[];meta=[]
for s in np.arange(u0+0.015,u1-0.0149,0.015):
    p=c[:2]+ax*s
    for flip in (0,180):
        for jo in (-20,0,20):
            for pitch in range(-40,41,10):
                t=math.radians(abs(pitch)); z=0.2385+0.0125+max(0,FINGERTIP_Z*(math.cos(t)-1)+PAD_HALF_X*math.sin(t))
                q,_=gm.compensate(tilted_tool((p[0],p[1],z),yaw0+math.radians(flip+jo),0,math.radians(pitch)),orient=True)
                if q is not None: qs.append(gm.resting_links(q)); meta.append((round(float(s),3),flip,jo,pitch))
gm.seed_pool.close()
print('droop-compensable level-jaw grasps:',len(qs),flush=True)
r=CuroboReach('left',variant='branch')
r.set_world(table_top_z=0.2385,points_body=pts,exclude_points=excl)
sd,cd=r.collide(np.array(qs))
o=np.argsort(sd)
for i in o[:8]: print('penetration %.1f mm'%(sd[i]*1e3),'s,flip,jaw,pitch',meta[i])
print('median penetration %.1f mm'%(np.median(sd)*1e3), 'free of collision:',int((sd<=0).sum()))
r.close()
