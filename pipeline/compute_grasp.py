#!/usr/bin/env python3
"""CLI entry for robot-intelligence on-demand grasp computation.

Examples:
  python -m pipeline.compute_grasp --prompt "cup." --cgn-python /path/to/cgn/bin/python
  python -m pipeline.compute_grasp --prompt "bottle." --ssh-calib --no-cgn
  python -m pipeline.compute_grasp --prompt "cup." --preview
  python -m pipeline.compute_grasp --prompt "cup." --no-cgn --depth-backend crestereo
  python -m pipeline.compute_grasp --prompt "cup." --no-cgn --seg-backend gdino-sam2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python pipeline/compute_grasp.py` as well as `python -m pipeline.compute_grasp`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.grasp_pipeline import GraspPipeline  # noqa: E402
from pipeline.stereo_source import DEFAULT_JETSON_IP  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", type=str, required=True, help='Text prompt, e.g. "cup."')
    p.add_argument("--jetson", type=str, default=DEFAULT_JETSON_IP)
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--matrix-port", type=int, default=5001)
    p.add_argument(
        "--cgn-python",
        type=str,
        default=None,
        help="Python interpreter for Contact-GraspNet TF conda env",
    )
    p.add_argument("--cgn-ckpt", type=str, default=None)
    p.add_argument("--ssh-calib", action="store_true", help="Fetch stereo_params.yaml via SSH")
    p.add_argument("--calib-yaml", type=str, default=None, help="Local stereo_params.yaml")
    p.add_argument("--skip-tcp-matrices", action="store_true")
    p.add_argument("--no-cgn", action="store_true", help="Stop after depth+segmap export")
    p.add_argument("--visualize-cgn", action="store_true")
    p.add_argument("--forward-passes", type=int, default=1)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--depth-backend",
        choices=("ffs", "crestereo"),
        default=None,
        help="Stereo depth network (default: env OPENARM_DEPTH_BACKEND, else ffs)",
    )
    p.add_argument(
        "--seg-backend",
        choices=("sam3.1", "gdino-sam2"),
        default=None,
        help="Open-vocabulary segmenter (default: env OPENARM_SEG_BACKEND, else sam3.1)",
    )
    p.add_argument(
        "--grasp-source",
        choices=("graspgenx", "analytic", "none"),
        default=None,
        help="Grasps written to grasps.json when Contact-GraspNet is not run "
        "(default: env OPENARM_GRASP_SOURCE, else graspgenx)",
    )
    p.add_argument(
        "--preview",
        action="store_true",
        help="Show left eye; press g to grasp, q to quit (manual test)",
    )
    p.add_argument("--out-root", type=str, default=None)
    p.add_argument(
        "--execute-pick",
        action="store_true",
        help="After CGN, write pick_plan.json (and move if --execute)",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="With --execute-pick: send OpenArm trajectories (needs real hand_eye)",
    )
    p.add_argument("--hand-eye", type=str, default=None)
    p.add_argument("--standoff", type=float, default=0.08)
    p.add_argument("--lift", type=float, default=0.08)
    return p.parse_args()


def _run_pick(args, run_dir: Path) -> None:
    from pipeline.execute_pick import execute_plan, plan_pick

    plan = plan_pick(
        run_dir=Path(run_dir),
        hand_eye_path=Path(args.hand_eye) if args.hand_eye else None,
        standoff_m=args.standoff,
        lift_m=args.lift,
    )
    print(f"pick plan: {Path(run_dir) / 'pick_plan.json'}")
    execute_plan(plan, execute=args.execute)


def main():
    args = parse_args()
    if not args.no_cgn and not args.cgn_python:
        print(
            "Warning: --cgn-python not set; running with --no-cgn "
            "(export scene.npy only). Pass --cgn-python to run Contact-GraspNet.",
            file=sys.stderr,
        )
        args.no_cgn = True
    if args.execute_pick and args.no_cgn:
        print(
            "ERROR: --execute-pick requires Contact-GraspNet (omit --no-cgn).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    pipe = GraspPipeline(
        jetson=args.jetson,
        port=args.port,
        matrix_port=args.matrix_port,
        cgn_python=args.cgn_python,
        cgn_ckpt=args.cgn_ckpt,
        ssh_calib=args.ssh_calib,
        calib_yaml=args.calib_yaml,
        skip_tcp_matrices=args.skip_tcp_matrices,
        device=args.device,
        start_stream=True,
        out_root=args.out_root,
        depth_backend=args.depth_backend,
        seg_backend=args.seg_backend,
        grasp_source=args.grasp_source,
    )

    try:
        if args.preview:
            import cv2

            print("Preview: press g=grasp, q=quit")
            while True:
                frame = pipe.source.get_latest(timeout=10.0)
                cv2.imshow("left", frame.left_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("g"):
                    result = pipe.compute_grasp(
                        args.prompt,
                        frame=frame,
                        run_cgn=not args.no_cgn,
                        visualize_cgn=args.visualize_cgn,
                        forward_passes=args.forward_passes,
                    )
                    print(f"Grasp run: {result.run_dir}")
                    print(f"Labels: {result.labels}")
                    if result.grasps:
                        print(f"Grasps: {result.run_dir / 'grasps.json'}")
                    if args.execute_pick and result.grasps:
                        _run_pick(args, result.run_dir)
            cv2.destroyAllWindows()
        else:
            result = pipe.compute_grasp(
                args.prompt,
                run_cgn=not args.no_cgn,
                visualize_cgn=args.visualize_cgn,
                forward_passes=args.forward_passes,
            )
            print(f"Grasp run: {result.run_dir}")
            print(f"Labels: {result.labels}")
            print(f"scene: {result.scene_npy}")
            if result.grasps:
                print(f"grasps: {result.run_dir / 'grasps.json'}")
            if args.execute_pick and result.grasps:
                _run_pick(args, result.run_dir)
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
