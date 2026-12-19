import sys, json, numpy as np, math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF
from pipeline.nudge import push_tool, face_point, CONTACT_GAP_M
from pipeline.curobo_reach import CuroboReach
gm=GravityModel(model=ChainModel(BIMANUAL_URDF,arm='left'))
r=CuroboReach('left',variant='branch',seeds=32)
for face,lean,side in (('+X',40,20),('+X',40,30),('+X',30,40)):
    n=np.array([0.,-1.]); R0=push_tool(n,lean,(0,0,0),face,side)[:3,:3]
    contact=np.array([0.35,0.0617,0.258]); c=contact+np.array([0,CONTACT_GAP_M,0])
    tcp=c-R0@face_point(face); T=push_tool(n,lean,tcp,face,side)
    q0,info0=gm.compensate(T,orient=True)
    qi,oki,_,_=r.ik(np.asarray([T]),world=False)
    q1,info1=gm.compensate(T,q0=qi[0],orient=True,continuity=False) if oki[0] else (None,{})
    print(face,lean,side,'T',np.round(T[:3,3],4),'unseeded',None if q0 is None else info0.get('residual_mm'),'curobo_ik',bool(oki[0]),'seeded',None if q1 is None else info1.get('residual_mm'))
    if q1 is not None:
        # settle
        qs=q1-gm.predict(q1).dq
        print('   settled tcp',np.round(gm.model.tcp_pose(qs)[:3,3],4),'target',np.round(T[:3,3],4))
r.close()
