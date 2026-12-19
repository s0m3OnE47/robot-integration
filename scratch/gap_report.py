"""Gap from the remote to the box (outer walls, and any box-mask point incl. flaps) and to the desk edge. No motion."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from pipeline import calib as calib_mod
from pipeline.obstacles import load_T_body_cam, backproject_body
from pipeline.grasp_sampler import mask_points
from pipeline.box_perception import perceive_box
from pipeline.table_monitor import init_run
from pipeline.nudge import ObjectFootprint, table_edge_along
from pipeline.autonomy import WorkspaceBox

runs = [Path(r) for r in sys.argv[1].split(",")]
rt = init_run(runs); T = load_T_body_cam(None); ws = WorkspaceBox()
out = {}
for r in runs:
    depth = np.load(r / "depth.npy").astype(np.float64)
    K = calib_mod.get_rectified_K(json.loads((r / "params.json").read_text()))
    seg = np.load(r / "sam2" / "segmap.npy"); labels = json.loads((r / "meta.json").read_text())["labels"]
    top = rt.top_z
    P = mask_points(depth, seg == labels.index("remote control") + 1, K, T)[0]
    fp = ObjectFootprint.from_points(P)
    B = mask_points(depth, seg == labels.index("box") + 1, K, T)[0]
    b = perceive_box(depth, seg == labels.index("box") + 1, K, T, top)
    # remote footprint corners
    ax = fp.axis / np.linalg.norm(fp.axis); nx = np.array([-ax[1], ax[0]])
    # dense footprint samples
    u = np.linspace(-fp.length / 2, fp.length / 2, 60); v = np.linspace(-fp.width / 2, fp.width / 2, 20)
    F = np.array([fp.centre + a * ax + c * nx for a in u for c in v])
    # outer rectangle of the box
    c = np.array(b.center_xy); yaw = b.yaw_rad; L, W = b.outer_lw_m
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    loc = (F - c) @ R
    dx = np.maximum(np.abs(loc[:, 0]) - L / 2, 0); dy = np.maximum(np.abs(loc[:, 1]) - W / 2, 0)
    d_wall = float(np.min(np.hypot(dx, dy)))
    Bz = B[(B[:, 2] > top + 0.005)]
    from scipy.spatial import cKDTree
    d_mask = float(cKDTree(Bz[:, :2]).query(F)[0].min())
    pts = backproject_body(depth, K, T).reshape(-1, 3)
    edges = {}
    for name, n in (("+y", np.array([0, 1.0])), ("-y", np.array([0, -1.0])), ("+x", np.array([1.0, 0])), ("-x", np.array([-1.0, 0]))):
        nn = n - (n @ ax) * ax
        if np.linalg.norm(nn) < 0.3: continue
        nn = nn / np.linalg.norm(nn)
        e = table_edge_along(pts, fp, nn, top)
        edges[name] = None if e is None else round(e * 1e3, 1)
    rec = dict(remote_centre=[round(float(x), 4) for x in fp.centre], remote_len_w_mm=[round(fp.length * 1e3, 1), round(fp.width * 1e3, 1)],
               remote_yaw_deg=round(float(np.degrees(np.arctan2(ax[1], ax[0]))), 1),
               remote_xy_extent=[[round(float(F[:, 0].min()), 4), round(float(F[:, 0].max()), 4)], [round(float(F[:, 1].min()), 4), round(float(F[:, 1].max()), 4)]],
               remote_centre_in_zone=ws.reject_reason([fp.centre[0], fp.centre[1], 0.30]) is None,
               box=b.reason, box_centre=[round(float(x), 4) for x in b.center_xy],
               gap_remote_to_box_outer_wall_mm=round(d_wall * 1e3, 1), gap_remote_to_any_box_point_mm=round(d_mask * 1e3, 1),
               desk_edge_beyond_remote_mm=edges,
               box_in_zone=ws.reject_reason([b.center_xy[0], b.center_xy[1], 0.30]))
    out[r.name] = rec; print(r.name, json.dumps(rec))
if len(sys.argv) > 2: Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
