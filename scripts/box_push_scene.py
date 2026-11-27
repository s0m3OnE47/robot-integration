#!/usr/bin/env python3
"""Container-aware post-push scene (dry run): render the box's KNOWN solids at a pushed pose.

The old ``nudge.simulate_pushed_capture`` re-projects the box's visible shell only; a container's
hidden inner faces and opening are missing, so the re-measured box was 97.6 mm away for a 55 mm move.
Here the box's walls, floor and flap voxels (perception's collision cuboids) are ray-cast at the pushed
pose into the capture's own depth + segmap. Labelled ``box_push_rendered``; never an approved scene.

Usage: box_push_scene.py <capture> <box_geometry.json> <push_m> [out_name]
"""
import sys, json, shutil
from pathlib import Path
import numpy as np

ROOT = Path('/home/aniket/Projects/Work/robot-integration')
sys.path.insert(0, str(ROOT))
from pipeline import calib as calib_mod
from pipeline.obstacles import load_T_body_cam


def _Rz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def move_cuboid(c: dict, delta_xy, rot_rad: float = 0.0, pivot_xy=None) -> dict:
    """A box cuboid rotated by ``rot_rad`` about ``pivot_xy`` (the box centre), then moved by ``delta_xy``."""
    import copy
    c = copy.deepcopy(c)
    p = c['pose']
    if rot_rad:
        px, py = (float(v) for v in pivot_xy)
        dx, dy = p[0] - px, p[1] - py
        cr, sr = np.cos(rot_rad), np.sin(rot_rad)
        p[0], p[1] = px + cr * dx - sr * dy, py + sr * dx + cr * dy
        yaw = 2.0 * np.arctan2(float(p[6]), float(p[3])) + rot_rad
        p[3], p[4], p[5], p[6] = float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))
    p[0] += float(delta_xy[0]); p[1] += float(delta_xy[1])
    return c


def _cuboid_arrays(box: dict, delta_xy, rot_rad: float = 0.0, pivot_xy=None) -> list:
    out = []
    for c in box.get('collision_cuboids') or []:
        if str(c.get('name', '')).startswith('box_flap'):
            continue
        p = list(move_cuboid(c, delta_xy, rot_rad, pivot_xy)['pose'])
        qw, qz = float(p[3]), float(p[6])
        yaw = 2.0 * np.arctan2(qz, qw)
        out.append((np.asarray(p[:3], float), _Rz(yaw), np.asarray(c['dims'], float) / 2.0))
    return out


def render(run_dir: Path, box: dict, delta_xy, table_z: float, out_dir: Path, rot_rad: float = 0.0,
           pivot_xy=None) -> Path:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(run_dir, out_dir, ignore=shutil.ignore_patterns(
        'ffs', 'sam31', 'scene.npz', '*_boxpush*', '*_wallband*'))
    depth = np.load(run_dir / 'depth.npy').astype(np.float64)
    H, W = depth.shape
    params = json.loads((run_dir / 'params.json').read_text())
    K = calib_mod.get_rectified_K(params)
    T = load_T_body_cam(None)
    seg = np.load(run_dir / 'sam2' / 'segmap.npy').copy()
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)
    dirs = rays @ T[:3, :3].T                     # world direction, camera z = t
    o = T[:3, 3]
    # clear the box pixels: table plane
    d_new = depth.copy(); s_new = seg.copy()
    boxmask = s_new == 2
    t_table = (table_z - o[2]) / dirs[..., 2]
    d_new[boxmask] = t_table[boxmask]
    s_new[boxmask] = 0
    # ray-cast the known solids at the pushed pose
    for centre, R, half in _cuboid_arrays(box, delta_xy, rot_rad, pivot_xy):
        ol = (o - centre) @ R
        dl = dirs @ R
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (-half - ol) / dl
            t2 = (half - ol) / dl
        tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.0)
        closer = hit & (tmin < d_new) & (tmin > 0.0)
        d_new[closer] = tmin[closer]
        s_new[closer] = 2
    np.save(out_dir / 'depth.npy', d_new.astype(np.float32))
    np.save(out_dir / 'sam2' / 'segmap.npy', s_new)
    meta_p = out_dir / 'meta.json'
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    meta.update(box_push_rendered=True, box_push_source=run_dir.name,
                box_push_delta_xy=[float(v) for v in delta_xy], box_push_rot_deg=float(np.degrees(rot_rad)),
                box_push_geometry_source=box.get('source', ''))
    meta_p.write_text(json.dumps(meta, indent=1))
    return out_dir


if __name__ == '__main__':
    cap, boxp, push = sys.argv[1], sys.argv[2], float(sys.argv[3])
    name = sys.argv[4] if len(sys.argv) > 4 else f'{cap}_boxpush{int(round(push * 1e3))}r'
    box = json.loads(Path(boxp).read_text())
    src = ROOT / 'outputs' / 'grasp_runs' / cap
    out = render(src, box, (0.0, -push), 0.2385, src.parent / name)
    print(out)
