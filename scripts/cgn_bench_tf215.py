#!/usr/bin/env python3
"""Contact-GraspNet timing/grasps over many scenes with the model loaded once.

Runs in the TF 2.15 venv with the rebuilt ops (scripts/build_cgn_tf215_ops.sh), cwd = the
Contact-GraspNet copy. Same estimator calls as pipeline/cgn_runner.py
(extract_point_clouds + predict_scene_grasps, local regions + grasp filtering).

  .venv-cgn/bin/python scripts/cgn_bench_tf215.py --cgn_root <copy> --scenes a.npz b.npz ... \
      --out out.json [--warmup 3 --repeats 2 --first_thres 0.05 --second_thres 0.05]

Writes per scene: grasps (camera frame, Contact-GraspNet gripper-base convention), scores,
contact points, and per-call timings.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cgn_root", required=True)
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--first_thres", type=float, default=0.05)
    ap.add_argument("--second_thres", type=float, default=0.05)
    ap.add_argument("--filter_thres", type=float, default=0.01)
    a = ap.parse_args()
    root = os.path.abspath(a.cgn_root)
    os.chdir(root)
    for sub in ("contact_graspnet", "pointnet2/models", "pointnet2/utils", "pointnet2/tf_ops/sampling",
                "pointnet2/tf_ops/grouping", "pointnet2/tf_ops/3d_interpolation", "pointnet2"):
        sys.path.insert(0, os.path.join(root, sub))
    import yaml

    _orig = yaml.load
    yaml.load = lambda stream, Loader=None, **kw: _orig(stream, Loader=Loader or yaml.FullLoader, **kw)  # as cgn_runner
    import tensorflow.compat.v1 as tf

    tf.disable_eager_execution()
    for g in tf.config.experimental.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    import config_utils
    from contact_grasp_estimator import GraspEstimator
    from data import load_available_input_data

    ckpt = a.ckpt_dir or os.path.join(root, "checkpoints", "scene_test_2048_bs3_hor_sigma_001")
    cfg = config_utils.load_config(ckpt, batch_size=1, arg_configs=[])
    cfg["TEST"]["filter_thres"] = a.filter_thres
    cfg["TEST"]["first_thres"] = a.first_thres
    cfg["TEST"]["second_thres"] = a.second_thres
    est = GraspEstimator(cfg)
    est.build_network()
    saver = tf.train.Saver(save_relative_paths=True)
    c = tf.ConfigProto()
    c.gpu_options.allow_growth = True
    c.allow_soft_placement = True
    sess = tf.Session(config=c)
    est.load_weights(sess, saver, ckpt, mode="test")

    def one(path):
        segmap, rgb, depth, K, pc_full, _ = load_available_input_data(path)
        t0 = time.perf_counter()
        pc_full, pc_segments, _ = est.extract_point_clouds(depth, K, segmap=segmap, rgb=rgb, z_range=[0.2, 1.8])
        t1 = time.perf_counter()
        G, S, C, _ = est.predict_scene_grasps(sess, pc_full, pc_segments=pc_segments, local_regions=True,
                                              filter_grasps=True, forward_passes=1)
        t2 = time.perf_counter()
        return G, S, C, {"pointcloud_ms": (t1 - t0) * 1e3, "inference_ms": (t2 - t1) * 1e3, "total_ms": (t2 - t0) * 1e3}

    out = {"warmup": [], "rows": [], "scenes": {}, "thresholds": {"first": a.first_thres, "second": a.second_thres,
                                                                   "filter": a.filter_thres}, "checkpoint": ckpt}
    for i in range(a.warmup):
        out["warmup"].append(one(a.scenes[0])[3])
    for rep in range(a.repeats):
        for s in a.scenes:
            G, S, C, ms = one(s)
            out["rows"].append({"scene": s, "rep": rep, **ms})
            if rep == 0:
                out["scenes"][s] = {str(k): {"grasps": np.asarray(G[k]).tolist(), "scores": np.asarray(S[k]).tolist(),
                                             "contact_pts": np.asarray(C[k]).tolist() if k in C else []} for k in G}
    try:
        import tensorflow as tf2
        out["peak_mib"] = tf2.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 20
    except Exception:  # noqa: BLE001
        out["peak_mib"] = None
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("done", len(out["rows"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
