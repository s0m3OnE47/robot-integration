import sys, json, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT/'scripts'): sys.path.insert(0,str(p))
import pick_place_trials as PPT
from pipeline import calib as calib_mod, obstacles as ob
from pipeline.obstacles import load_T_body_cam
from pipeline.grasp_sampler import mask_points
from pipeline.droop import GravityModel, ChainModel, BIMANUAL_URDF
from pipeline.curobo_reach import BranchFirstReach
from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints
from pipeline.place_box import BoxGeometry
from pipeline.box_push import plan_box_push
from pipeline.autonomy import DRYRUN_PICK_ZONE_1127
cap='20261127_123558'; rd=ROOT/'outputs/grasp_runs'/cap
depth=np.load(rd/'depth.npy').astype(np.float64); K=calib_mod.get_rectified_K(json.loads((rd/'params.json').read_text())); T=load_T_body_cam(None)
seg=np.load(rd/'sam2/segmap.npy'); pts=ob.backproject_body(depth,K,T)
box=BoxGeometry.from_dict('box', json.loads((ROOT/'docs/box_geom_1234.json').read_text()))
boxcloud=mask_points(depth,seg==2,K,T)[0]
scene=PPT.scene_with_top(0.2385)
reach=BranchFirstReach('left', allow_folded=False)
gm=GravityModel(model=ChainModel(BIMANUAL_URDF, arm='left'))
q_home=np.asarray(home_joints(gm.model, DEFAULT_HOME_XYZ), dtype=np.float64)
out={}
for name, kw in {
  'near_z260': dict(mode='near', contact_x=0.30, contact_z=0.260, contact_gap_m=0.030),
  'near_z276': dict(mode='near', contact_x=0.30, contact_z=0.276, contact_gap_m=0.030),
  'near_z290': dict(mode='near', contact_x=0.30, contact_z=0.290, contact_gap_m=0.030),
  'inside_x350_z276': dict(mode='inside', contact_x=0.35, contact_z=0.276, contact_gap_m=0.030),
  'inside_x350_z290': dict(mode='inside', contact_x=0.35, contact_z=0.290, contact_gap_m=0.030),
}.items():
    pp=plan_box_push(reach, gm, scene, box, pts, boxcloud, q_home, zone=DRYRUN_PICK_ZONE_1127,
                     table_z=0.2385, joint_names=reach.joint_names, push_m=0.035, log=lambda *a: None, **kw)
    out[name]={'ok':pp.ok,'code':pp.code,'reason':pp.reason,
               'contact':None if pp.contact_xyz is None else [round(float(v),4) for v in pp.contact_xyz],
               'legs':{k:(len(v.q), v.guard.get('min_clearance_mm')) for k,v in pp.legs.items()},
               'checks':{k:v for k,v in pp.checks.items() if isinstance(v,dict)}}
    print(name, 'ok', pp.ok, '|', pp.reason)
(ROOT/'docs'/'boxpush_attempts_123558.json').write_text(json.dumps(out,indent=1))
reach.close()
