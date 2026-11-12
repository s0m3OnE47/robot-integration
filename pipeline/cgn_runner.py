#!/usr/bin/env python3
"""Headless Contact-GraspNet runner for subprocess use (TF env only).

Invoked by pipeline.export_cgn.run_contact_graspnet with --cgn-python.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

# Contact-GraspNet's gripper base -> contact centre along its approach (contact_graspnet
# config gripper depth for the Panda hand it was trained on)
CGN_TCP_DEPTH = 0.1034


def _silence_noise() -> None:
    """Mute TF C++ logs and common deprecation/YAML noise before imports."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    # Avoid allocator spam when GPU memory is fragmented.
    os.environ.setdefault("TF_ENABLE_GPU_GARBAGE_COLLECTION", "false")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    try:
        from yaml import YAMLLoadWarning

        warnings.filterwarnings("ignore", category=YAMLLoadWarning)
    except Exception:
        pass


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--np_path", required=True)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--cgn_root", required=True)
    p.add_argument("--local_regions", action="store_true")
    p.add_argument("--filter_grasps", action="store_true")
    p.add_argument("--skip_border_objects", action="store_true")
    p.add_argument("--forward_passes", type=int, default=1)
    p.add_argument("--z_range", type=str, default="[0.2, 1.8]")
    p.add_argument(
        "--filter_thres",
        type=float,
        default=0.01,
        help="Max contact-to-segment distance (m). Upstream default 1e-4 is too tight for real depth.",
    )
    p.add_argument(
        "--first_thres",
        type=float,
        default=None,
        help="Override TEST.first_thres (lower helps thin objects like phones).",
    )
    p.add_argument(
        "--second_thres",
        type=float,
        default=None,
        help="Override TEST.second_thres.",
    )
    p.add_argument("--visualize", action="store_true")
    return p.parse_args()


def main():
    _silence_noise()
    args = _parse_args()
    cgn_root = Path(args.cgn_root).resolve()
    pkg = cgn_root / "contact_graspnet"
    sys.path.insert(0, str(cgn_root))
    sys.path.insert(0, str(pkg))

    os.chdir(str(cgn_root))

    import yaml

    # PyYAML 5.1+ requires an explicit Loader; upstream config_utils uses bare yaml.load.
    _orig_yaml_load = yaml.load

    def _yaml_load_safe(stream, Loader=None, **kwargs):
        if Loader is None:
            try:
                from yaml import FullLoader

                Loader = FullLoader
            except ImportError:
                Loader = yaml.SafeLoader
        return _orig_yaml_load(stream, Loader=Loader, **kwargs)

    yaml.load = _yaml_load_safe  # type: ignore[assignment]

    import numpy as np
    import tensorflow.compat.v1 as tf

    tf.logging.set_verbosity(tf.logging.ERROR)
    try:
        import logging

        logging.getLogger("tensorflow").setLevel(logging.ERROR)
    except Exception:
        pass

    tf.disable_eager_execution()
    physical_devices = tf.config.experimental.list_physical_devices("GPU")
    if physical_devices:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)

    import config_utils
    from contact_grasp_estimator import GraspEstimator
    from data import load_available_input_data

    z_range = eval(args.z_range)
    global_config = config_utils.load_config(
        args.ckpt_dir, batch_size=args.forward_passes, arg_configs=[]
    )
    # Real stereo depth is noisy; upstream 1e-4 m filter wipes all contacts.
    global_config["TEST"]["filter_thres"] = float(args.filter_thres)
    if args.first_thres is not None:
        global_config["TEST"]["first_thres"] = float(args.first_thres)
    if args.second_thres is not None:
        global_config["TEST"]["second_thres"] = float(args.second_thres)

    grasp_estimator = GraspEstimator(global_config)
    grasp_estimator.build_network()
    saver = tf.train.Saver(save_relative_paths=True)
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    config.allow_soft_placement = True
    # Soften TF session noise
    config.log_device_placement = False
    sess = tf.Session(config=config)
    grasp_estimator.load_weights(sess, saver, args.ckpt_dir, mode="test")

    segmap, rgb, depth, cam_K, pc_full, pc_colors = load_available_input_data(args.np_path)
    if segmap is None and (args.local_regions or args.filter_grasps):
        raise ValueError("Need segmentation map for local_regions/filter_grasps")

    if pc_full is None:
        pc_full, pc_segments, pc_colors = grasp_estimator.extract_point_clouds(
            depth,
            cam_K,
            segmap=segmap,
            rgb=rgb,
            skip_border_objects=args.skip_border_objects,
            z_range=z_range,
        )
    else:
        pc_segments = {}

    pred_grasps_cam, scores, contact_pts, _ = grasp_estimator.predict_scene_grasps(
        sess,
        pc_full,
        pc_segments=pc_segments,
        local_regions=args.local_regions,
        filter_grasps=args.filter_grasps,
        forward_passes=args.forward_passes,
    )

    out_npz = Path(args.out_json).with_suffix(".npz")
    np.savez(
        str(out_npz),
        pred_grasps_cam=pred_grasps_cam,
        scores=scores,
        contact_pts=contact_pts,
    )

    serializable = {}
    for key in pred_grasps_cam:
        g = np.asarray(pred_grasps_cam[key])
        if g.size:
            # CGN poses sit at the Panda gripper base; everything downstream (rank_candidates,
            # grasp_select, the guards) reads a grasp as the TCP between the pads. Move each
            # pose CGN_TCP_DEPTH along its own approach (+Z) onto the contact centre.
            g = g.reshape(-1, 4, 4).copy()
            g[:, :3, 3] += CGN_TCP_DEPTH * g[:, :3, 2]
        s = np.asarray(scores[key]) if key in scores else np.zeros((len(g),))
        c = np.asarray(contact_pts[key]) if key in contact_pts else None
        entry = {
            "grasps": g.tolist(),
            "scores": s.tolist(),
        }
        if c is not None:
            entry["contact_pts"] = c.tolist()
        serializable[str(key)] = entry

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "segments": serializable,
                "pose_origin": "tcp",  # raw gripper-base poses stay in the .npz
                "cgn_tcp_depth_m": CGN_TCP_DEPTH,
                "npz": str(out_npz),
                "scene_npy": str(Path(args.np_path).resolve()),
            },
            f,
            indent=2,
        )

    n_total = sum(len(v["grasps"]) for v in serializable.values())
    print(f"Contact-GraspNet: {n_total} grasps → {out_json}")

    if args.visualize:
        from visualization_utils import show_image, visualize_grasps

        show_image(rgb, segmap)
        visualize_grasps(pc_full, pred_grasps_cam, scores, plot_opencv_cam=True, pc_colors=pc_colors)


if __name__ == "__main__":
    main()
