"""Per-run table height: initialise from fresh captures, then watch it before every descent.

The desk under the robot is height-adjustable and has moved several times (0.112 -> 0.252 -> 0.2385 ->
0.113 m, report §10-§12, §13). ``config/static_scene.yaml`` stays the *reference*; every run measures the
table itself and uses that value for its guards, and refuses to start when the measurement says the
geometry changed by more than a re-measured table explains.

    from pipeline.table_monitor import init_run, TableWatch, scene_for_run

    run_table = init_run([run_dir_1, run_dir_2, run_dir_3], log=print)   # >= 3 captures
    if not run_table.ok:
        raise SystemExit(run_table.reason)                              # refuses: says why
    scene = scene_for_run(StaticScene.load(SCENE_YAML), run_table)      # guards use the measured top
    watch = TableWatch(run_table, log=print)
    ...
    v = watch.check_run(pregrasp_run_dir, stage="pre-grasp")            # reuse the capture just taken
    if not v.ok:
        abort the descent: v.reason

Measurement (:func:`measure_table`): a tilted plane (RANSAC + least squares) through the table points of
x 0.22-0.50 (objects masked out), shifted to the median residual of the arm-zone points (x 0.25-0.35), so
the far table does not pull the height where the arm works. ``top_z`` = that plane's height at ``REF_XY``
(0.30, 0.00); ``RunTable.height_at(x, y)`` gives it anywhere (use it under a grasp). ``spread`` =
max - min of the per-capture ``top_z`` over the N captures (frame to frame, same point).
The tilt uses a wider band of the same table (x 0.22-0.50) because a 10 cm strip is too short to
resolve it (0.6 deg capture-to-capture spread, measured 2026-11-26), and the height comes from the
arm-zone band only.

Refusal rules (``init_run``):
  * fewer than ``min_captures`` usable fits;
  * capture-to-capture spread of top_z > ``max_spread_mm`` (3 mm): the measurement is not stable;
  * |top_z - config| > ``max_delta_mm`` (15 mm): a camera move, a moved robot or a moved desk, not
    "the table drifted"; ``reason`` adds the camera-frame diagnosis (camera-to-plane distance and plane
    angle against the values the configured table and the CAD camera pitch predict).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

ARM_ZONE_X = (0.25, 0.35)
TILT_ZONE_X = (0.22, 0.50)
ZONE_Y = (-0.40, 0.40)
MAX_SPREAD_MM = 3.0
MAX_DELTA_MM = 15.0
WATCH_DZ_MM = 3.0
WATCH_DTILT_DEG = 0.5
MIN_CAPTURES = 3
REF_XY = (0.30, 0.00)   # top_z is the plane's height here: arm zone, inside the camera's view of the table (y <~ 0.19)


@dataclass
class TableFit:
    top_z: float                 # plane height at the arm-zone centre, body frame (m)
    tilt_deg: float              # plane normal vs body z
    rms_mm: float
    n_points: int
    cam_dist_mm: float           # camera centre to the plane
    cam_angle_deg: float         # plane normal vs the optical axis
    source: str = ""
    plane: List[float] = field(default_factory=list)   # z = a x + b y + c (arm-zone offset included), body frame


@dataclass
class RunTable:
    ok: bool
    reason: str
    top_z: Optional[float]
    tilt_deg: Optional[float]
    spread_mm: Optional[float]
    config_top_z: float
    delta_mm: Optional[float]
    fits: List[TableFit] = field(default_factory=list)
    expected_cam_dist_mm: Optional[float] = None
    expected_cam_angle_deg: Optional[float] = None
    stamp: float = field(default_factory=time.time)
    plane: List[float] = field(default_factory=list)   # median over captures: z = a x + b y + c

    def height_at(self, x: float, y: float) -> float:
        """Table height under a body-frame (x, y): the tilted plane, not one global number."""
        if not self.plane:
            return float(self.top_z)
        a, b, c = self.plane
        return float(a * x + b * y + c)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WatchVerdict:
    ok: bool
    stage: str
    reason: str
    top_z: Optional[float] = None
    dz_mm: Optional[float] = None
    dtilt_deg: Optional[float] = None


def _ransac(P: np.ndarray, tol: float = 0.004, iters: int = 300, seed: int = 0):
    """Dominant near-horizontal plane z = a x + b y + c (body frame) of an (N,3) cloud."""
    rng = np.random.default_rng(seed)
    if len(P) < 50:
        return None
    best, best_n = None, -1
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    for _ in range(iters):
        idx = rng.choice(len(P), 3, replace=False)
        try:
            coef = np.linalg.solve(A[idx], P[idx, 2])
        except np.linalg.LinAlgError:
            continue
        if math.degrees(math.atan(math.hypot(coef[0], coef[1]))) > 10.0:
            continue  # not a table
        n = int((np.abs(A @ coef - P[:, 2]) < tol).sum())
        if n > best_n:
            best, best_n = coef, n
    if best is None:
        return None
    inl = np.abs(A @ best - P[:, 2]) < tol
    for _ in range(2):
        coef, *_ = np.linalg.lstsq(A[inl], P[inl, 2], rcond=None)
        r = A @ coef - P[:, 2]
        inl = np.abs(r) < max(tol, 2.5 * float(np.std(r[inl])))
    rms = float(np.sqrt(np.mean((A[inl] @ coef - P[inl, 2]) ** 2)))
    return coef, inl, rms


def measure_table(depth: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray, *,
                  exclude: Optional[np.ndarray] = None, arm_zone_x=ARM_ZONE_X, tilt_zone_x=TILT_ZONE_X,
                  zone_y=ZONE_Y, dilate_px: int = 9, source: str = "") -> Optional[TableFit]:
    """Table plane from one FFS depth image (see module doc). ``exclude``: bool mask of object pixels."""
    import cv2

    from .mask_depth import camera_points

    C = camera_points(np.asarray(depth, dtype=np.float64), K)
    ok = np.isfinite(C).all(-1) & (C[..., 2] > 0.15) & (C[..., 2] < 2.0)
    if exclude is not None and np.any(exclude):
        ok &= ~(cv2.dilate(np.asarray(exclude, np.uint8), np.ones((dilate_px, dilate_px), np.uint8)) > 0)
    T = np.asarray(T_body_cam, dtype=np.float64)
    Pc = C[ok]
    P = Pc @ T[:3, :3].T + T[:3, 3]
    inzone = lambda xr: (P[:, 0] >= xr[0]) & (P[:, 0] <= xr[1]) & (P[:, 1] >= zone_y[0]) & (P[:, 1] <= zone_y[1])  # noqa: E731
    wide = inzone(tilt_zone_x)
    if wide.sum() < 200:
        return None
    sub = np.nonzero(wide)[0]
    if len(sub) > 30000:
        sub = np.random.default_rng(0).choice(sub, 30000, replace=False)
    fit = _ransac(P[sub])
    if fit is None:
        return None
    coef, inl_sub, _ = fit
    # height in the arm zone: same plane's inliers there, local least squares offset
    arm = inzone(arm_zone_x)
    A_arm = np.c_[P[arm, 0], P[arm, 1], np.ones(int(arm.sum()))]
    r_arm = P[arm, 2] - A_arm @ coef
    on = np.abs(r_arm) < 0.006
    if on.sum() < 100:
        return None
    off = float(np.median(r_arm[on]))
    xc, yc = REF_XY
    top = float(coef[0] * xc + coef[1] * yc + coef[2] + off)
    rms = float(np.sqrt(np.mean((r_arm[on] - off) ** 2)))
    n_b = np.array([-coef[0], -coef[1], 1.0])
    n_b /= np.linalg.norm(n_b)
    tilt = math.degrees(math.acos(min(1.0, float(n_b[2]))))
    # camera-frame diagnosis: distance camera -> plane and plane normal vs the optical axis
    n_c = T[:3, :3].T @ n_b
    p0_c = T[:3, :3].T @ (np.array([xc, yc, top]) - T[:3, 3])
    dist = abs(float(n_c @ p0_c))
    ang = math.degrees(math.acos(min(1.0, abs(float(n_c[2])))))
    return TableFit(top, tilt, rms * 1e3, int(on.sum()), dist * 1e3, ang, source,
                    [float(coef[0]), float(coef[1]), float(coef[2] + off)])


def expected_camera_view(T_body_cam: np.ndarray, top_z: float):
    """Camera-to-plane distance (mm) and plane-normal angle to the optical axis (deg) for a level table."""
    T = np.asarray(T_body_cam, dtype=np.float64)
    dist = (T[2, 3] - float(top_z)) * 1e3
    ang = math.degrees(math.acos(min(1.0, abs(float(T[2, 2])))))  # optical axis (cam z) vs body z
    return dist, ang


def _load_run(run_dir: Path):
    from . import calib as calib_mod
    from .obstacles import load_T_body_cam

    run_dir = Path(run_dir)
    depth = np.load(run_dir / "depth.npy").astype(np.float64)
    K = calib_mod.get_rectified_K(json.loads((run_dir / "params.json").read_text()))
    seg_p = run_dir / "sam2" / "segmap.npy"
    seg = np.load(seg_p) if seg_p.exists() else None
    return depth, K, load_T_body_cam(None), (None if seg is None else seg > 0)


def measure_run(run_dir: Path) -> Optional[TableFit]:
    depth, K, T, excl = _load_run(run_dir)
    return measure_table(depth, K, T, exclude=excl, source=str(run_dir))


def config_top_z(scene_yaml: Optional[Path] = None) -> float:
    from .table_guard import StaticScene

    root = Path(__file__).resolve().parents[1]
    return float(StaticScene.load(scene_yaml or root / "config" / "static_scene.yaml").table_top_z)


def init_run(sources: Sequence[Any], *, config_top: Optional[float] = None, min_captures: int = MIN_CAPTURES,
             max_spread_mm: float = MAX_SPREAD_MM, max_delta_mm: float = MAX_DELTA_MM,
             log: Callable[[str], None] = print, record: Optional[Path] = None,
             T_body_cam: Optional[np.ndarray] = None) -> RunTable:
    """Table for this run from >= ``min_captures`` captures (run dirs, or ``TableFit`` already measured)."""
    from .obstacles import load_T_body_cam

    cfg = config_top_z() if config_top is None else float(config_top)
    T = load_T_body_cam(None) if T_body_cam is None else T_body_cam
    fits: List[TableFit] = []
    for s in sources:
        f = s if isinstance(s, TableFit) else measure_run(Path(s))
        if f is not None:
            fits.append(f)
        else:
            log(f"  table init: no table plane in the arm zone in {s}")
    exp_d, exp_a = expected_camera_view(T, cfg)
    out = RunTable(ok=False, reason="", top_z=None, tilt_deg=None, spread_mm=None, config_top_z=cfg, delta_mm=None,
                   fits=fits, expected_cam_dist_mm=round(exp_d, 1), expected_cam_angle_deg=round(exp_a, 2))
    if len(fits) < min_captures:
        out.reason = f"only {len(fits)} usable table fit(s), need {min_captures}"
    else:
        tops = np.array([f.top_z for f in fits])
        out.top_z = float(np.median(tops))
        out.tilt_deg = float(np.median([f.tilt_deg for f in fits]))
        out.spread_mm = float((tops.max() - tops.min()) * 1e3)   # frame to frame, all at REF_XY
        out.plane = [float(v) for v in np.median(np.array([f.plane for f in fits]), axis=0)]
        out.delta_mm = float((out.top_z - cfg) * 1e3)
        dist = float(np.median([f.cam_dist_mm for f in fits]))
        ang = float(np.median([f.cam_angle_deg for f in fits]))
        if out.spread_mm > max_spread_mm:
            out.reason = (f"table height not stable: {out.spread_mm:.1f} mm spread over {len(fits)} captures "
                          f"(limit {max_spread_mm:.0f} mm); something is moving or the depth is bad")
        elif abs(out.delta_mm) > max_delta_mm:
            rot = abs(ang - exp_a)
            diag = (f"camera sees the plane {dist:.0f} mm away at {ang:.1f} deg to its axis; the configured table "
                    f"and the CAD camera pitch predict {exp_d:.0f} mm at {exp_a:.1f} deg. ")
            diag += ("The angle matches, so the camera has not rotated: the table and the robot moved relative to "
                     "each other (desk height changed, or the robot/camera head was raised or lowered)."
                     if rot <= 1.5 else
                     f"The angle is off by {rot:.1f} deg: the camera head has moved or rotated; re-check the hand-eye.")
            out.reason = (f"table at {out.top_z:.4f} m is {out.delta_mm:+.0f} mm from the configured {cfg:.4f} m "
                          f"(limit {max_delta_mm:.0f} mm): not a table drift. {diag} Re-measure (tape) and update "
                          f"config/static_scene.yaml with the operator before running.")
        else:
            out.ok = True
            out.reason = (f"table {out.top_z:.4f} m (config {cfg:.4f}, {out.delta_mm:+.1f} mm), spread "
                          f"{out.spread_mm:.1f} mm over {len(fits)} captures, tilt {out.tilt_deg:.2f} deg")
    log(f"  table init: {'OK' if out.ok else 'REFUSED'}: {out.reason}")
    for f in fits:
        log(f"    {Path(f.source).name or '-'}: top {f.top_z:.4f} m, tilt {f.tilt_deg:.2f} deg, rms {f.rms_mm:.1f} mm, "
            f"{f.n_points} pts, camera-plane {f.cam_dist_mm:.0f} mm / {f.cam_angle_deg:.1f} deg")
    if record is not None:
        Path(record).write_text(json.dumps(out.to_dict(), indent=1))
    return out


def scene_for_run(scene: Any, run_table: RunTable) -> Any:
    """A copy of the static scene with the table top at the run's measured height (refuses a refused run)."""
    from dataclasses import replace as dc_replace

    from .table_guard import Box

    if not run_table.ok or run_table.top_z is None:
        raise RuntimeError(f"table not initialised for this run: {run_table.reason}")
    t = scene.table
    th = float(t.size[2])
    table = Box(t.id, (t.center[0], t.center[1], run_table.top_z - th / 2), tuple(t.size))
    return dc_replace(scene, table=table, measured=True)


def load_run_table(path: Path) -> "RunTable":
    """A ``RunTable`` written by ``init_run(record=...)`` (the per-run table a session hands on)."""
    raw = json.loads(Path(path).read_text())
    return RunTable(**{k: v for k, v in raw.items() if k in RunTable.__dataclass_fields__ and k != "fits"})


class RunScene:
    """``LiveScene`` stand-in serving the config scene with this run's measured table top.

    Nothing is written: the table height lives in the run-table file and in memory only."""

    def __init__(self, run_table: "RunTable", config: Optional[Path] = None) -> None:
        from .table_guard import DEFAULT_SCENE, StaticScene

        self.run_table = run_table
        self._scene = scene_for_run(StaticScene.load(config or DEFAULT_SCENE), run_table)

    def get(self) -> Any:
        return self._scene


class TableWatch:
    """Re-measures the table from captures the run takes anyway, before each descent."""

    def __init__(self, run_table: RunTable, *, max_dz_mm: float = WATCH_DZ_MM, max_dtilt_deg: float = WATCH_DTILT_DEG,
                 log: Callable[[str], None] = print) -> None:
        if not run_table.ok:
            raise RuntimeError(f"cannot watch a table that was not initialised: {run_table.reason}")
        self.ref = run_table
        self.max_dz_mm = float(max_dz_mm)
        self.max_dtilt_deg = float(max_dtilt_deg)
        self.log = log
        self.history: List[Dict[str, Any]] = []

    def check(self, depth: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray, *, exclude: Optional[np.ndarray] = None,
              stage: str = "") -> WatchVerdict:
        return self.check_fit(measure_table(depth, K, T_body_cam, exclude=exclude), stage=stage)

    def check_run(self, run_dir: Path, *, stage: str = "") -> WatchVerdict:
        return self.check_fit(measure_run(Path(run_dir)), stage=stage)

    def check_fit(self, fit: Optional[TableFit], *, stage: str = "") -> WatchVerdict:
        if fit is None:
            v = WatchVerdict(False, stage, "no table plane in the arm zone: cannot confirm the table, not descending")
        else:
            dz = (fit.top_z - float(self.ref.top_z)) * 1e3
            dt = abs(fit.tilt_deg - float(self.ref.tilt_deg))
            bad = []
            if abs(dz) > self.max_dz_mm:
                bad.append(f"table moved {dz:+.1f} mm (limit {self.max_dz_mm:.0f})")
            if dt > self.max_dtilt_deg:
                bad.append(f"tilt changed {dt:.2f} deg (limit {self.max_dtilt_deg:.1f})")
            v = WatchVerdict(not bad, stage, "; ".join(bad) if bad else f"table unchanged ({dz:+.1f} mm, {dt:.2f} deg)",
                             fit.top_z, dz, dt)
        self.history.append(asdict(v))
        self.log(f"  table watch [{stage}]: {'ok' if v.ok else 'ABORT DESCENT'}: {v.reason}")
        return v
