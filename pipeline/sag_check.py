#!/usr/bin/env python3
"""Measured sag at one pose, and what it means for the grasp below it.

The grasp sits about 4 mm of pad clearance above the table with 60-70 mm of sag
under it, all of it predicted by a model with nominal gains. A 7% error in that
model is the whole clearance. So before the hand goes down, compare the sag the
arm actually shows at pregrasp with the prediction, carry the difference to the
grasp pose, and look at the pad height that gives.

``q_measured`` comes from /joint_states, so this sees joint sag only: not link
flex, not joint-zero errors, not a wrong table height. It can refuse a descent; it
cannot prove the pads are where it says.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .droop import _rotvec
from .table_guard import target_points


def _mm(v: Sequence[float]) -> List[float]:
    return [round(float(x) * 1000.0, 1) for x in v]


def _xyz(v: Sequence[float]) -> List[float]:
    return [round(float(x), 4) for x in v]


def pad_height_m(T_tcp: np.ndarray, table_top_z: float) -> float:
    """Height of the lowest fingertip pad above the table for this TCP pose."""
    pts, radii, cats = target_points(T_tcp)
    return min(float(p[2] - r) for p, r, c in zip(pts, radii, cats) if c == "tip") - float(table_top_z)


def measured_sag_report(
    model: Any,
    gravity: Any,
    *,
    T_target: np.ndarray,
    q_cmd: Sequence[float],
    q_measured: Sequence[float],
    T_grasp: np.ndarray,
    q_grasp_cmd: Sequence[float],
    table_top_z: float,
    fingertip_m: float,
    object_top_z: Optional[float] = None,
    leg_trace: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Everything the first run logs at pregrasp, plus the verdict on the descent.

    Two ways to carry the measured sag down to the grasp, because one pose cannot
    tell which is right: the same offset (a stuck or misread joint) and the same
    ratio (wrong gains). The lower pad height decides.
    """
    q_c = np.asarray(q_cmd, dtype=np.float64).reshape(7)
    q_m = np.asarray(q_measured, dtype=np.float64).reshape(7)
    q_g = np.asarray(q_grasp_cmd, dtype=np.float64).reshape(7)
    T_t = np.asarray(T_target, dtype=np.float64).reshape(4, 4)

    # The commanded pose is what the planners aim, the settled one is the real hand (pipeline.hand_correction).
    T_cmd = model.rigid.tcp_pose(q_c)
    pred = gravity.predict(q_c)
    T_pred = model.tcp_pose(q_c - pred.dq)
    T_meas = model.tcp_pose(q_m)
    sag_pred = np.asarray(pred.tcp_error, dtype=np.float64)
    sag_meas = T_meas[:3, 3] - T_cmd[:3, 3]

    pred_g = gravity.predict(q_g)
    sag_g = np.asarray(pred_g.tcp_error, dtype=np.float64)
    T_g_cmd = model.rigid.tcp_pose(q_g)
    T_g_model = model.tcp_pose(q_g - pred_g.dq)

    denom = float(sag_pred @ sag_pred)
    scale = float(sag_meas @ sag_pred) / denom if denom > 1e-12 else 1.0

    def pad_with(sag: np.ndarray) -> float:
        T = T_g_model.copy()
        T[:3, 3] = T_g_cmd[:3, 3] + sag
        return pad_height_m(T, table_top_z)

    pad_model = pad_height_m(T_g_model, table_top_z)
    pad_offset = pad_with(sag_g + (sag_meas - sag_pred))
    pad_ratio = pad_with(sag_g * scale)
    pad = min(pad_offset, pad_ratio)

    rep: Dict[str, Any] = {
        "target_tcp": _xyz(T_t[:3, 3]),
        "commanded_tcp": _xyz(T_cmd[:3, 3]),
        "predicted_settled_tcp": _xyz(T_pred[:3, 3]),
        "measured_fk_tcp": _xyz(T_meas[:3, 3]),
        "predicted_sag_mm": _mm(sag_pred),
        "measured_sag_mm": _mm(sag_meas),
        "sag_error_mm": _mm(sag_meas - sag_pred),
        "sag_ratio_measured_over_predicted": round(scale, 3),
        "measured_minus_target_mm": _mm(T_meas[:3, 3] - T_t[:3, 3]),
        "measured_tool_tilt_error_deg": round(float(np.degrees(np.linalg.norm(
            _rotvec(T_t[:3, :3] @ T_meas[:3, :3].T)))), 2),
        "q_cmd": [round(float(v), 4) for v in q_c],
        "q_measured": [round(float(v), 4) for v in q_m],
        "grasp_target_tcp": _xyz(np.asarray(T_grasp, dtype=np.float64).reshape(4, 4)[:3, 3]),
        "grasp_commanded_tcp": _xyz(T_g_cmd[:3, 3]),
        "pad_height_model_mm": round(pad_model * 1000.0, 1),
        "pad_height_same_offset_mm": round(pad_offset * 1000.0, 1),
        "pad_height_same_ratio_mm": round(pad_ratio * 1000.0, 1),
        "pad_height_mm": round(pad * 1000.0, 1),
        "required_pad_height_mm": round(float(fingertip_m) * 1000.0, 1),
        "descent_ok": bool(pad >= float(fingertip_m)),
    }
    if object_top_z is not None:
        # above zero the pads would pass over the object instead of closing on it
        rep["pad_minus_object_top_mm"] = round(
            (float(table_top_z) + pad - float(object_top_z)) * 1000.0, 1)
    if leg_trace is not None and len(leg_trace) > 1:
        # Each leg starts by commanding the sagged pose it finds, and with no gravity
        # feed-forward the model says that drops the arm by one more sag. Whether it
        # really does decides whether a leg can start near the table.
        trace = np.asarray(leg_trace, dtype=np.float64)
        zs = [float(model.tcp_pose(q)[2, 3]) for q in trace]
        rep["leg_start_dip_mm"] = round((zs[0] - min(zs)) * 1000.0, 1)
        dropped = model.tcp_pose(trace[0] - gravity.predict(trace[0]).dq)
        rep["leg_start_dip_model_mm"] = round((zs[0] - float(dropped[2, 3])) * 1000.0, 1)
    return rep


def report_lines(rep: Dict[str, Any]) -> List[str]:
    """The report as one short line per fact, for summary.md."""
    lines = [
        f"target TCP {rep['target_tcp']}",
        f"commanded TCP {rep['commanded_tcp']}",
        f"predicted settled TCP {rep['predicted_settled_tcp']}",
        f"FK from measured /joint_states {rep['measured_fk_tcp']} "
        f"({rep['measured_minus_target_mm']} mm from target, tool tilt {rep['measured_tool_tilt_error_deg']} deg)",
        f"sag per axis, predicted {rep['predicted_sag_mm']} mm, measured {rep['measured_sag_mm']} mm "
        f"(difference {rep['sag_error_mm']} mm, ratio {rep['sag_ratio_measured_over_predicted']})",
        f"pad height above the table if the grasp went ahead: {rep['pad_height_mm']} mm using measured sag "
        f"(same offset {rep['pad_height_same_offset_mm']}, same ratio {rep['pad_height_same_ratio_mm']}, "
        f"model only {rep['pad_height_model_mm']}); the descent needs {rep['required_pad_height_mm']} mm: "
        f"{'would go ahead' if rep['descent_ok'] else 'WOULD BE REFUSED'}",
    ]
    if "pad_minus_object_top_mm" in rep:
        lines.append(f"pad bottom relative to the object's measured top: {rep['pad_minus_object_top_mm']} mm "
                     "(negative means the pads overlap the object)")
    if "leg_start_dip_mm" in rep:
        lines.append(f"hand dip at the start of this leg: measured {rep['leg_start_dip_mm']} mm, "
                     f"model {rep['leg_start_dip_model_mm']} mm if the start drops by a full sag")
    lines.append("measured TCP is FK of joint encoders: it sees joint sag, not link flex or zero errors")
    return lines


__all__ = ["measured_sag_report", "pad_height_m", "report_lines"]
