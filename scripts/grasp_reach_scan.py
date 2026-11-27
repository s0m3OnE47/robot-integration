#!/usr/bin/env python3
"""Dry-run analysis: cuRobo reach (normal branch, droop-compensated, world from the capture) for a grid of grasp poses
along the remote (position, yaw, jaw offset, pitch, roll). Planning only; nothing moves. Usage: grasp_reach_scan.py <capture>"""
import sys, json, math, numpy as np, cv2, collections, time
ROOT='/home/aniket/Projects/Work/robot-integration'; sys.path.insert(0,ROOT)
from pathlib import Path
from pipeline.curobo_reach import CuroboReach
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF, is_normal_branch
from pipeline.drop_place import tilted_tool
from pipeline.table_guard import FINGERTIP_Z, PAD_HALF_X
cap=sys.argv[1] if len(sys.argv)>1 else '20261127_123622'
rd=Path(ROOT)/'outputs/grasp_runs'/cap
depth=np.load(rd/'depth.npy').astype(np.float64); K=calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text())); T=load_T_body_cam(None)
seg=np.load(rd/'sam2/segmap.npy'); pts=ob.backproject_body(depth,K,T)
rem=mask_points(depth,seg==1,K,T)[0]
excl=mask_points(depth, cv2.dilate((seg==1).astype(np.uint8),np.ones((5,5),np.uint8))>0, K, T)[0]
c=np.median(rem,0); xy=rem[:,:2]-c[:2]; w,v=np.linalg.eigh(np.cov(xy.T)); ax=v[:,1]; u=xy@ax
u0,u1=np.percentile(u,1),np.percentile(u,99)
yaw_jaw=math.atan2(ax[1],ax[0])     # tool X along the remote's length -> jaws (tool Y) across its width
poses=[];meta=[]
for s in np.arange(u0+0.015,u1-0.0149,0.015):
    p=c[:2]+ax*s
    for flip in (0,180):
        for jo in (-20,-10,0,10,20):
            for pitch in range(-40,41,10):
                for roll in (-30,-20,-10,0,10,20,30):
                    t=math.radians(abs(pitch)); r_=math.radians(abs(roll))
                    dz=FINGERTIP_Z*(math.cos(t)*math.cos(r_)-1)+PAD_HALF_X*math.sin(t)+0.040*math.sin(r_)
                    z=0.2385+0.0125+max(0.0,dz)
                    poses.append(tilted_tool((p[0],p[1],z),yaw_jaw+math.radians(flip+jo),math.radians(roll),math.radians(pitch)))
                    meta.append((round(float(s),3),flip,jo,pitch,roll))
poses=np.stack(poses); print('poses',len(poses),'remote centre',np.round(c,3),'len',round(u1-u0,3),flush=True)
gm=GravityModel(model=ChainModel(BIMANUAL_URDF,arm='left'))
out={}
for variant in ('branch','free'):
    r=CuroboReach('left',variant=variant,seeds=16); r.label_failures=True
    r.set_world(table_top_z=0.2385,points_body=pts,exclude_points=excl)
    t=time.perf_counter(); rr=r.reach(poses,gm,normal_branch=(variant=='branch')); 
    f=np.nonzero(rr.feasible)[0]
    print(variant,'feasible',len(f),'/',len(poses),'ik_free',int(rr.ik_free.sum()),'ik_world',int(rr.ik_world.sum()),round(time.perf_counter()-t,1),'s',flush=True)
    print('  reasons',collections.Counter(x.split('(')[0].strip() for x in rr.reason).most_common(6))
    br=[('normal' if is_normal_branch(rr.q_cmd[i],'left') else 'folded') for i in f]
    print('  branches',collections.Counter(br))
    print('  roll/pitch of feasible',collections.Counter((meta[i][4],meta[i][3]) for i in f).most_common(10))
    out[variant]=[{'meta':meta[i],'T':poses[i].tolist(),'q':rr.q_cmd[i].tolist(),'branch':b} for i,b in zip(f,br)]
    # nearest miss: ik_free ok but world fails
    r.close()
json.dump(out,open(f'{ROOT}/docs/grasp_search_1127/grasp_search_{cap}.json','w'))
