"""Read-only desk metrology. All distances in reports are mm."""
import hashlib
import os
import time

import numpy as np


class Session:
    def __init__(self):
        self.settings = None
        self.last = 0
        self.used = set()

    def read(self, path, after, controls):
        with path.open('rb') as stream:
            stamp = os.fstat(stream.fileno()).st_mtime_ns
            if stamp <= max(after, self.last) or not 0 <= time.time_ns() - stamp <= 1_500_000_000:
                return None
            with np.load(stream, allow_pickle=False) as data:
                d, p, img = (data[k] for k in ('depth', 'P1', 'bgr'))
        if img.shape != d.shape + (3,) or d.ndim != 2:
            raise ValueError('inconsistent stereo dimensions')
        settings = (controls, d.shape, p.tolist())
        if self.settings is not None and settings != self.settings:
            raise ValueError('camera settings changed')
        self.settings = settings
        ids = [hashlib.sha256(a.tobytes()).hexdigest() for a in (d, img)]
        if self.used.intersection(ids):
            return None
        self.used.update(ids)
        self.last = stamp
        return d, p, dict(written_ns=stamp, depth_sha256=ids[0], image_sha256=ids[1])


def measure(depth, p, transform, xy=(450, 0)):
    """Fit dominant surface in a fixed body XY window without using expected height."""
    if p.shape != (3, 4) or not np.isfinite(p).all() or min(p[0, 0], p[1, 1]) <= 0:
        raise ValueError('invalid P1')
    v, u = np.where(np.isfinite(depth) & (depth > .1) & (depth < 2))
    z = depth[v, u] * 1000.
    rays = np.column_stack(((u-p[0, 2])/p[0, 0], (v-p[1, 2])/p[1, 1], np.ones(len(z))))
    xyz = (rays * z[:, None]) @ transform[:3, :3].T + 1000 * transform[:3, 3]
    xyz[:, :2] -= xy
    x, y, z = xyz[(abs(xyz[:, 0]) < 150) & (abs(xyz[:, 1]) < 200)].T
    if len(z) < 1500:
        raise ValueError('too few desk samples')
    a = np.column_stack((x, y, np.ones(len(z))))
    residual = z - np.median(z)
    for band in (25, 12, 8, 8):
        keep = abs(residual) < band
        if keep.mean() < .55 or any(np.sum(keep & (i*x > 40) & (j*y > 50)) < 100
                                    for i in (-1, 1) for j in (-1, 1)):
            raise ValueError('desk patch obstructed or insufficient coverage')
        coef = np.linalg.lstsq(a[keep], z[keep], rcond=None)[0]
        residual = z - a @ coef
    local = keep & (abs(x) < 40) & (abs(y) < 40)
    if local.sum() < 100:
        raise ValueError('local desk patch missing')
    return dict(table_mm=float(coef[2]), local_mm=float(np.median(z[local])),
                tilt_deg=float(np.degrees(np.arctan(np.linalg.norm(coef[:2])))),
                slope=coef[:2].tolist(), inliers=int(keep.sum()),
                rms_mm=float(np.sqrt(np.mean(residual[keep]**2))),
                local_p90_minus_p10_mm=float(np.ptp(np.percentile(z[local], [10, 90]))))


def summarize(frames, shift, start=None):
    if len(frames) < 5 or not np.isfinite(shift):
        raise ValueError('need five frames and a finite measured shift')
    out = {}
    for key in ('table_mm', 'local_mm', 'tilt_deg', 'rms_mm'):
        values = np.array([f[key] for f in frames])
        median = float(np.median(values))
        entry = out[key] = dict(median=median, span=float(np.ptp(values)),
                                radius=float(max(abs(values-median))))
        if start and key in ('table_mm', 'local_mm'):
            delta = median - start[key]['median']
            entry.update(change=delta, error=delta-shift,
                         observed_uncertainty=entry['radius']+start[key]['radius'])
    normal = np.r_[-np.median([f['slope'] for f in frames], axis=0), 1.]
    normal /= np.linalg.norm(normal)
    out['normal'] = normal.tolist()
    if start:
        out['normal_change_deg'] = float(np.degrees(np.arccos(np.clip(normal @ start['normal'], -1, 1))))
    return out
