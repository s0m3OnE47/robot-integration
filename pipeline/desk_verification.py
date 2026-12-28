"""Read-only desk metrology and single-session travel verification. All distances in reports are mm."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .scene_guard import MAX_FILE_AGE_S, MAX_FRAME_AGE_S, CameraError, ExpectedCamera, SceneWatch
from .table_guard import GuardError

# Same acceptance gates as the supervised air check. They are observation limits,
# not measured capabilities of the desk or the arms.
NORMAL_MM = 247.0
DROP_MM = 100.0
DESK_DRIFT_MM = 5.0
MIN_DROP_MM = 80.0
MAX_DROP_MM = 120.0
MAX_RMS_MM = 4.0
MAX_TILT_DEG = 2.0
MAX_NORMAL_CHANGE_DEG = 1.0
FRAMES_PER_STOP = 5


class DeskError(GuardError, ValueError):
    """A desk measurement or sequence violates an acceptance gate."""


class Session:
    """One camera-only desk session with strict scene and calibration checks."""

    def __init__(self, expected: Optional[ExpectedCamera] = None, *, watch: Optional[SceneWatch] = None,
                 max_file_age_s: float = MAX_FILE_AGE_S):
        self.watch = watch if watch is not None else SceneWatch(expected=expected, max_file_age_s=max_file_age_s)
        self.expected = self.watch.expected
        self.settings = None
        self.controls = None
        self.controls_sha256 = None
        self.control_values = None
        self.last = 0
        self.used = self.watch.used

    def read(self, path, after, controls):
        if not isinstance(controls, dict) or not controls:
            raise CameraError("camera controls are missing")
        try:
            encoded = json.dumps(controls, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise CameraError("camera controls are not valid numbers") from exc
        if self.controls is not None and encoded != self.controls:
            raise CameraError("camera settings changed")
        item = self.watch.read(Path(path), after)
        if item is None:
            return None
        depth, p1, meta = item
        if self.controls is None:
            self.controls, self.control_values = encoded, dict(controls)
            self.controls_sha256 = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        settings = (self.control_values, depth.shape, p1.tolist())
        if self.settings is not None and settings != self.settings:
            raise CameraError("camera settings changed")
        self.settings = settings
        self.last = meta["written_ns"]
        meta = dict(meta)
        meta.update(controls=self.control_values, controls_sha256=self.controls_sha256,
                    camera_calibration_sha256=self.expected.calib_sha256,
                    camera_model_sha256=self.expected.model_sha256)
        return depth, p1, meta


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
    local_all = (abs(x) < 40) & (abs(y) < 40)
    local = keep & local_all
    if local_all.sum() < 400 or local.sum() < 360:
        raise ValueError('local desk patch missing')
    if float(local.sum()) / float(local_all.sum()) < .9:
        raise ValueError('local desk patch obstructed')
    # An object covering a corner or half of the 80 mm square must not disappear
    # from the fit as a few outliers or missing depth: require valid inliers in
    # every quadrant and in every one of an 8 x 8 grid of 10 mm cells.
    for i in (-1, 1):
        for j in (-1, 1):
            q_all = local_all & (i * x > 0) & (j * y > 0)
            q_keep = local & (i * x > 0) & (j * y > 0)
            if q_all.sum() < 80 or float(q_keep.sum()) / float(q_all.sum()) < .85:
                raise ValueError('local desk patch obstructed or insufficient coverage')
    cells = np.histogram2d(x[local], y[local], bins=[8, 8], range=[[-40, 40], [-40, 40]])[0]
    median_cell = float(np.median(cells))
    if median_cell <= 0 or float(cells.min()) < max(2.0, .25 * median_cell):
        raise ValueError('local desk patch obstructed or insufficient coverage')
    return dict(table_mm=float(coef[2]), local_mm=float(np.median(z[local])),
                tilt_deg=float(np.degrees(np.arctan(np.linalg.norm(coef[:2])))),
                slope=coef[:2].tolist(), inliers=int(keep.sum()),
                rms_mm=float(np.sqrt(np.mean(residual[keep]**2))),
                local_p90_minus_p10_mm=float(np.ptp(np.percentile(z[local], [10, 90]))),
                local_coverage=float(local.sum()) / float(local_all.sum()),
                local_inliers=int(local.sum()))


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


def _valid_frames(frames) -> bool:
    return len(frames) == FRAMES_PER_STOP and all(
        len(f["slope"]) == 2 and np.isfinite([f["table_mm"], f["local_mm"], f["tilt_deg"],
                                              f["rms_mm"], *f["slope"]]).all() for f in frames)


def _stored_metrics(frames) -> Optional[List[Dict[str, Any]]]:
    """Per-frame measurements for the calibrated stored camera (nested in live reports)."""
    if not isinstance(frames, list):
        return None
    out = []
    for f in frames:
        if not isinstance(f, dict):
            return None
        metrics = f.get("stored") if isinstance(f.get("stored"), dict) else f
        if not all(k in metrics for k in ("table_mm", "local_mm", "tilt_deg", "rms_mm", "slope")):
            return None
        out.append(metrics)
    return out


def _checked_summary(frames, shift, initial=None) -> Dict[str, Any]:
    if not _valid_frames(frames):
        raise DeskError("Need five valid camera measurements")
    d = summarize(frames, shift, initial)
    if (max(f["rms_mm"] for f in frames) > MAX_RMS_MM or max(f["tilt_deg"] for f in frames) > MAX_TILT_DEG or
            abs(d["local_mm"]["median"] - d["table_mm"]["median"]) > DESK_DRIFT_MM or
            d.get("normal_change_deg", 0) > MAX_NORMAL_CHANGE_DEG):
        raise DeskError("Unstable, tilted or obstructed desk patch")
    for key in ("table_mm", "local_mm"):
        if d[key]["span"] > DESK_DRIFT_MM:
            raise DeskError("Desk is not stationary")
    return d


def check_low_frame(measured, low):
    """One live frame must stay in the confirmed low window, using gate_frames scatter.

    A single frame has no sample radius, so for both the plane and the central
    patch the same rule is ``abs(value - low.median) + low.radius <= 5 mm``.
    The tilt has the limits of the first look: 2 degrees, and 1 degree away from the
    confirmed low desk.
    """
    if not isinstance(low, dict) or not all(k in low for k in ("table_mm", "local_mm")):
        raise DeskError("Low desk window is not confirmed")
    for key in ("table_mm", "local_mm"):
        try:
            ref, value = low[key], float(measured[key])
            median, radius = float(ref["median"]), float(ref["radius"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DeskError("Incomplete low desk measurement") from exc
        if not all(math.isfinite(x) for x in (median, radius, value)) or radius < 0:
            raise DeskError("Invalid low desk measurement")
        if abs(value - median) + radius > DESK_DRIFT_MM:
            raise DeskError(
                f"Desk height changed during low phase: {key} {value:.1f} mm is outside "
                f"the confirmed low window ({median:.1f} +- {DESK_DRIFT_MM - radius:.1f} mm)")
    try:
        tilt = float(measured["tilt_deg"])
        normal = np.r_[-np.asarray(measured["slope"], float), 1.]
        ref = np.asarray(low["normal"], float)
        change = float(np.degrees(np.arccos(np.clip(normal @ ref / np.linalg.norm(normal) / np.linalg.norm(ref), -1, 1))))
    except (KeyError, TypeError, ValueError) as exc:
        raise DeskError("Incomplete low desk tilt") from exc
    if not (tilt <= MAX_TILT_DEG and change <= MAX_NORMAL_CHANGE_DEG):      # also refuses NaN
        raise DeskError(f"Desk tilt changed during low phase: {tilt:.1f} degrees, {change:.1f} away from the confirmed "
                        "low desk")
    return measured


def gate_frames(frames, initial=None, low=None):
    """Independent plane and central patch must each see the drop, including observed scatter."""
    d = _checked_summary(frames, -DROP_MM if initial else 0.0, initial)
    for key in ("table_mm", "local_mm"):
        x = d[key]
        if initial is None:
            if abs(x["median"] - NORMAL_MM) + x["radius"] > DESK_DRIFT_MM:
                raise DeskError("Normal desk height not verified. End this check with the arm hanging")
        elif (-x["change"] - x["observed_uncertainty"] < MIN_DROP_MM or
              -x["change"] + x["observed_uncertainty"] > MAX_DROP_MM):
            raise DeskError("Camera must confirm a drop of 80 to 120 mm including observed scatter")
        if low and abs(x["median"] - low[key]["median"]) + low[key]["radius"] + x["radius"] > DESK_DRIFT_MM:
            raise DeskError("Desk height changed during the check")
    return d


def report_digest(report: Dict[str, Any]) -> str:
    raw = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _same_height(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    for key in ("table_mm", "local_mm"):
        x, y = a[key], b[key]
        if abs(x["median"] - y["median"]) + x["radius"] + y["radius"] > DESK_DRIFT_MM:
            return False
    return True


def _compare_stored_summary(stored: Dict[str, Any], recomputed: Dict[str, Any], label: str) -> List[str]:
    out = []
    if not isinstance(stored, dict):
        return [f"{label}: stored summary is missing"]
    for key in ("table_mm", "local_mm"):
        if key not in stored or not isinstance(stored[key], dict):
            out.append(f"{label}: stored {key} summary missing")
            continue
        for field in ("median", "span", "radius", "change", "error", "observed_uncertainty"):
            if field in recomputed[key]:
                if field not in stored[key] or not isinstance(stored[key][field], (int, float)) or \
                        isinstance(stored[key][field], bool) or \
                        abs(float(stored[key][field]) - float(recomputed[key][field])) > 1e-6:
                    out.append(f"{label}: stored {key}.{field} disagrees with its frames")
    if "normal_change_deg" in recomputed:
        val = stored.get("normal_change_deg")
        if not isinstance(val, (int, float)) or isinstance(val, bool) or \
                abs(float(val) - recomputed["normal_change_deg"]) > 1e-6:
            out.append(f"{label}: stored normal_change_deg disagrees with its frames")
    return out


def verify_session(reports: List[Dict[str, Any]], *, expected: Optional[ExpectedCamera] = None) -> Dict[str, Any]:
    """Check one continuous camera-only normal -> lower -> return session.

    Does not trust a stored pass flag or stored summary: frames are re-gated with the
    same limits as ``pipeline.air_observation.desk``. Reports must belong to one
    session, carry frame identity and calibration identity, and form a hash chain.
    """
    limits = dict(normal_mm=NORMAL_MM, normal_tolerance_mm=DESK_DRIFT_MM,
                  min_drop_mm=MIN_DROP_MM, max_drop_mm=MAX_DROP_MM, scatter_mm=DESK_DRIFT_MM,
                  max_tilt_deg=MAX_TILT_DEG, max_normal_change_deg=MAX_NORMAL_CHANGE_DEG,
                  max_rms_mm=MAX_RMS_MM, frames_per_stop=FRAMES_PER_STOP,
                  max_file_age_s=MAX_FILE_AGE_S, max_frame_age_s=MAX_FRAME_AGE_S)
    reasons: List[str] = []
    stop_rows: List[Dict[str, Any]] = []
    session_id = None
    digests = []
    if not isinstance(reports, list) or len(reports) < 3:
        reasons.append("Need at least three stops: normal, one lower stop, and return to the start height")
    else:
        required = ("session_id", "stop", "height_mm", "physical_change_mm", "xy_mm", "frames",
                    "summary", "settings_shape_P1", "calibration_sha256", "model_sha256",
                    "T_body_cam_sha256", "previous_report_sha256")
        for i, r in enumerate(reports):
            label = f"stop {i + 1}"
            if not isinstance(r, dict):
                reasons.append(f"{label}: report is not an object")
                continue
            missing = [k for k in required if k not in r]
            if missing:
                reasons.append(f"{label}: legacy or incomplete report lacks {', '.join(missing)}")
                continue
            if r.get("stop") != i + 1:
                reasons.append(f"{label}: stop number is {r.get('stop')!r}, expected {i + 1}")
            if not isinstance(r["session_id"], str) or not r["session_id"].strip():
                reasons.append(f"{label}: session id is missing")
            sid = r["session_id"]
            if session_id is None:
                session_id = sid
            elif sid != session_id:
                reasons.append(f"{label}: belongs to a different desk session")
            if i == 0:
                if r["previous_report_sha256"] is not None:
                    reasons.append("stop 1: unexpected previous report link")
            else:
                prev = reports[i - 1]
                if isinstance(prev, dict) and r["previous_report_sha256"] != digests[-1]:
                    reasons.append(f"{label}: report chain is broken (reports mixed or edited)")
            digests.append(report_digest(r))
            try:
                h = float(r["height_mm"])
                if not math.isfinite(h):
                    raise ValueError
            except (TypeError, ValueError):
                reasons.append(f"{label}: height is not a finite number")
            frames = r["frames"]
            if not isinstance(frames, list) or len(frames) != FRAMES_PER_STOP:
                reasons.append(f"{label}: needs exactly {FRAMES_PER_STOP} frames")
            else:
                for j, f in enumerate(frames):
                    if not isinstance(f, dict) or not all(k in f for k in (
                            "frame_seq", "frame_ts", "depth_sha256", "image_sha256", "calibration_sha256")):
                        reasons.append(f"{label} frame {j + 1}: frame identity is missing")
        if any("legacy or incomplete" in s for s in reasons):
            # Cannot gate frames from a legacy/incomplete report reliably.
            return _result(False, reasons, limits, session_id, stop_rows)

        first = reports[0]
        h0 = float(first["height_mm"])
        try:
            xy0 = [float(v) for v in first["xy_mm"]]
            if len(xy0) != 2 or not all(math.isfinite(v) for v in xy0):
                raise ValueError
        except (TypeError, ValueError):
            reasons.append("stop 1: invalid measurement window")
            xy0 = None
        settings0 = json.dumps(first["settings_shape_P1"], sort_keys=True)
        cal_sha = first.get("calibration_sha256")
        model_sha = first.get("model_sha256")
        T_sha = first.get("T_body_cam_sha256")
        if expected is not None:
            if cal_sha != expected.calib_sha256:
                reasons.append("camera calibration identity does not match the expected local calibration")
            if model_sha != expected.model_sha256:
                reasons.append("camera model identity does not match the expected local model")
        seen_frames = set()
        seen_seq = None
        seen_ts = None
        last_written = None
        previous_by_height: Dict[float, Dict[str, Any]] = {}
        start_summary = None
        valid_low = 0
        low_details = []

        for i, r in enumerate(reports):
            label = f"stop {i + 1}"
            if len(r.get("frames", [])) != FRAMES_PER_STOP:
                continue
            try:
                h = float(r["height_mm"])
                phys = float(r["physical_change_mm"])
                if not math.isfinite(phys) or abs((h - h0) - phys) > 1e-6:
                    reasons.append(f"{label}: physical change disagrees with entered heights")
            except (TypeError, ValueError):
                continue
            try:
                same_settings = json.dumps(r.get("settings_shape_P1"), sort_keys=True) == settings0
            except (TypeError, ValueError):
                same_settings = False
            if not same_settings:
                reasons.append(f"{label}: camera settings, shape or P1 changed within the session")
            if r.get("calibration_sha256") != cal_sha or r.get("model_sha256") != model_sha or \
                    r.get("T_body_cam_sha256") != T_sha:
                reasons.append(f"{label}: calibration or camera model changed within the session")
            if xy0 is not None:
                try:
                    if [float(v) for v in r["xy_mm"]] != xy0:
                        reasons.append(f"{label}: measurement window changed within the session")
                except (TypeError, ValueError):
                    reasons.append(f"{label}: invalid measurement window")
            for j, f in enumerate(r["frames"]):
                flabel = f"{label} frame {j + 1}"
                if not isinstance(f, dict):
                    reasons.append(f"{flabel}: invalid frame metadata")
                    continue
                for key in ("depth_sha256", "image_sha256"):
                    hsh = f.get(key)
                    if not isinstance(hsh, str) or len(hsh) != 64:
                        reasons.append(f"{flabel}: missing {key}")
                    elif hsh in seen_frames:
                        reasons.append(f"{flabel}: repeated image or depth in session")
                    else:
                        seen_frames.add(hsh)
                if f.get("calibration_sha256") != cal_sha:
                    reasons.append(f"{flabel}: calibration identity changed")
                try:
                    seq = int(f["frame_seq"])
                    ts = float(f["frame_ts"])
                    written = float(f["written_ns"])
                    if not (math.isfinite(ts) and math.isfinite(written)) or isinstance(f["frame_seq"], bool):
                        raise ValueError
                except (TypeError, ValueError, KeyError):
                    reasons.append(f"{flabel}: invalid frame identity")
                    continue
                if seen_seq is not None and seq <= seen_seq:
                    reasons.append(f"{flabel}: frame sequence did not advance")
                if seen_ts is not None and ts <= seen_ts:
                    reasons.append(f"{flabel}: frame time did not advance")
                if last_written is not None and written <= last_written:
                    reasons.append(f"{flabel}: file write time did not advance")
                seen_seq, seen_ts, last_written = seq, ts, written
            metrics = _stored_metrics(r["frames"])
            if metrics is None:
                reasons.append(f"{label}: stored camera measurements are missing from frames")
                continue
            if i == 0:
                try:
                    d = gate_frames(metrics, None, None)
                except (DeskError, ValueError, KeyError, TypeError) as exc:
                    reasons.append(f"{label}: {exc}")
                    continue
                stored = r["summary"].get("stored") if isinstance(r.get("summary"), dict) else None
                reasons.extend(_compare_stored_summary(stored, d, label))
                start_summary = d
                previous_by_height[h] = d
                stop_rows.append(dict(stop=i + 1, height_mm=h, physical_change_mm=phys,
                                      camera_change_table_mm=0.0, camera_change_local_mm=0.0,
                                      uncertainty_table_mm=0.0, uncertainty_local_mm=0.0,
                                      valid_low_stop=False,
                                      table_mm=d["table_mm"]["median"], local_mm=d["local_mm"]["median"]))
                continue
            if start_summary is None:
                continue
            # Return stop is the last report; intermediate stops are lower heights.
            if i == len(reports) - 1:
                if abs(h - h0) > 1e-6 or abs(phys) > 1e-6:
                    reasons.append(f"{label}: final stop is not a return to the starting height")
                try:
                    d = _checked_summary(metrics, 0.0, start_summary)
                    stored = r["summary"].get("stored") if isinstance(r.get("summary"), dict) else None
                    reasons.extend(_compare_stored_summary(stored, d, label))
                    if not _same_height(d, start_summary):
                        reasons.append(f"{label}: return height differs from start beyond 5 mm including scatter")
                    for key in ("table_mm", "local_mm"):
                        if abs(d[key]["change"]) > DESK_DRIFT_MM:
                            reasons.append(f"{label}: return height changed by more than 5 mm")
                except (DeskError, ValueError, KeyError, TypeError) as exc:
                    reasons.append(f"{label}: {exc}")
                    continue
                stop_rows.append(dict(stop=i + 1, height_mm=h, physical_change_mm=phys,
                                      camera_change_table_mm=d["table_mm"].get("change"),
                                      camera_change_local_mm=d["local_mm"].get("change"),
                                      uncertainty_table_mm=d["table_mm"].get("observed_uncertainty"),
                                      uncertainty_local_mm=d["local_mm"].get("observed_uncertainty"),
                                      valid_low_stop=False,
                                      table_mm=d["table_mm"]["median"], local_mm=d["local_mm"]["median"]))
                continue
            # Lower stop: stable, camera agrees with entered physical change, range checked.
            if phys >= 0:
                reasons.append(f"{label}: lower stop is not below the start height")
                continue
            if phys < -MAX_DROP_MM - 1e-6:
                reasons.append(f"{label}: desk lowered more than {MAX_DROP_MM:g} mm")
                continue
            try:
                d = _checked_summary(metrics, phys, start_summary)
            except (DeskError, ValueError, KeyError, TypeError) as exc:
                reasons.append(f"{label}: {exc}")
                continue
            stored = r["summary"].get("stored") if isinstance(r.get("summary"), dict) else None
            reasons.extend(_compare_stored_summary(stored, d, label))
            agreement = True
            for key in ("table_mm", "local_mm"):
                x = d[key]
                # Camera change must agree with the entered standing-desk change within
                # observed scatter plus the same 5 mm desk budget; this is a consistency
                # check, not a loosening of the 80-120 mm travel or 5 mm stability gates.
                if abs(x["error"]) > x["observed_uncertainty"] + DESK_DRIFT_MM + 1e-6:
                    reasons.append(f"{label}: camera {key} change {x['change']:.3f} mm disagrees with "
                                   f"entered physical change {phys:.3f} mm beyond observed scatter")
                    agreement = False
            camera_ok = all(-d[k]["change"] - d[k]["observed_uncertainty"] >= MIN_DROP_MM - 1e-9 and
                            -d[k]["change"] + d[k]["observed_uncertainty"] <= MAX_DROP_MM + 1e-9
                            for k in ("table_mm", "local_mm"))
            is_valid_low = bool(-MAX_DROP_MM <= phys <= -MIN_DROP_MM and camera_ok and agreement)
            if is_valid_low:
                valid_low += 1
            low_details.append(dict(stop=i + 1, height_mm=h, physical_change_mm=phys,
                                    camera_change_table_mm=d["table_mm"]["change"],
                                    camera_change_local_mm=d["local_mm"]["change"],
                                    uncertainty_table_mm=d["table_mm"]["observed_uncertainty"],
                                    uncertainty_local_mm=d["local_mm"]["observed_uncertainty"],
                                    valid_low_stop=is_valid_low,
                                    table_mm=d["table_mm"]["median"], local_mm=d["local_mm"]["median"]))
            stop_rows.append(low_details[-1])
            same = previous_by_height.get(h)
            if same is not None and not _same_height(d, same):
                reasons.append(f"{label}: repeat at the same desk height differs beyond 5 mm including scatter")
            previous_by_height[h] = d
        if len(reports) >= 3 and valid_low == 0:
            reasons.append("No lower stop confirms an 80 to 120 mm drop on both plane and central patch "
                           "including observed scatter")
        if len(reports) >= 3 and start_summary is not None and len(stop_rows) == len(reports):
            # A return to start is mandatory, already checked at the final stop.
            if abs(float(reports[-1]["height_mm"]) - h0) > 1e-6:
                reasons.append("Session does not finish at the starting desk height")
    result = _result(not reasons, reasons, limits, session_id, stop_rows)
    if expected is not None:
        result["expected_calibration_sha256"] = expected.calib_sha256
        result["expected_model_sha256"] = expected.model_sha256
    if reports and isinstance(reports[0], dict):
        result["calibration"] = {
            "calibration_sha256": reports[0].get("calibration_sha256"),
            "model_sha256": reports[0].get("model_sha256"),
            "T_body_cam_sha256": reports[0].get("T_body_cam_sha256"),
        }
    return result


def _result(passed: bool, reasons: List[str], limits: Dict[str, Any], session_id: Optional[str],
            stops: List[Dict[str, Any]]) -> Dict[str, Any]:
    return dict(
        schema=1,
        passed=bool(passed),
        reasons=list(reasons),
        session_id=session_id,
        stops=stops,
        limits=limits,
        operator=dict(
            enters_reach=False,
            input="standing-desk height from its own display or remote, typed at the keyboard; "
                  "no ruler under the arm, no touching the camera or desk patch",
        ),
        remaining_physical_evidence=[
            "This session checks only camera-reported desk travel and return with the robot stationary. "
            "It does not prove arm sweep clearance, fingertip clearance, joint zeros, Stop behaviour, "
            "lateral camera-to-body alignment or loaded grasp accuracy.",
            "Keep the physical travel independently verified at each stop against a fixed reference, "
            "with the operator and any instrument outside the arm sweep and its precision recorded.",
        ] if passed else [
            "A complete single-session normal-height, lower-by-80-to-120-mm, return capture that passes "
            "all normal-height, scatter, freshness, tilt and travel gates is still needed.",
        ],
    )
