"""Stationary encoder consistency, using the V1 chain and tighter guide limits."""
import argparse
import json
import numpy as np
from pipeline.droop import BIMANUAL_URDF, ChainModel
from pipeline.zero_guide import limits
from .inventory import BUSES, feedback, inventory, load


def describe(rows, cycles=500):
    groups = inventory(rows, cycles)
    position = np.full((cycles, 2, 8), np.nan)
    send = np.empty((cycles, 16), dtype=np.int64)
    read = np.empty_like(send)
    for r in rows:
        bus = BUSES.index(r.bus)
        slot = 8*bus + r.motor - 1
        position[r.cycle, bus, r.motor-1] = feedback(r).position
        send[r.cycle, slot] = r.send_ns
        read[r.cycle, slot] = r.read_ns
    if cycles < 2 or not np.isfinite(position).all():
        raise ValueError("need two complete cycles")
    starts = send.min(axis=1)
    gaps = np.diff(starts)
    result = dict(samples=len(rows), duration_s=round(float(read.max()/1e9), 4),
                  max_request_interval_ms=round(float(gaps.max()/1e6), 4),
                  worst_cycle=int(gaps.argmax()+1),
                  max_reply_ms=round(float((read-send).max()/1e6), 4),
                  max_motor_gap_ms=round(float(np.diff(read, axis=0).max()/1e6), 4),
                  full_round_ms=round(float((read.max(axis=1)-starts).max()/1e6), 4))
    for b, name in enumerate(("left","right")):
        model = ChainModel(BIMANUAL_URDF, arm=name)
        lo, hi = limits(model)
        q = position[:, b, :7]
        clear = np.minimum(q-lo, hi-q)
        if not np.isfinite(clear).all() or np.any(clear < 0):
            raise ValueError(f"{name} out of bounds at cycle and joint index {np.argwhere(clear < 0)[:1]}")
        centre = model.tcp_pose(np.median(q,axis=0))[:3,3]
        points = np.array([model.tcp_pose(v)[:3,3] for v in q])
        distance = 1000*np.linalg.norm(points-centre,axis=1)
        if not np.isfinite(distance).all():
            raise ValueError("invalid kinematics")
        result[name] = dict(
            min_limit_margin_rad=round(float(clear.min()),6),
            nearest_joint=int(clear.argmin()%7+1),
            median_pose_xyz_mm=np.round(centre*1000,3).tolist(),
            max_model_deviation_mm=round(float(distance.max()),5),
            joint_span_rad=np.round(np.ptp(q,axis=0),7).tolist(),
            gripper_span_rad=round(float(np.ptp(position[:,b,7])),7))
    result["inventory"] = groups
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    args = parser.parse_args()
    print(json.dumps(describe(load(args.trace)), indent=2, allow_nan=False))
