#!/usr/bin/env python3
"""Natural-language instruction -> validated skill plan -> (optionally) the robot.

The MVP entry point. One instruction in, an ordered list of atomic skill calls
out, each one validated before anything moves, executed one at a time with the
operator confirming every step on hardware.

    # 1. plan only (LLM; nothing executes)
    python3 scripts/run_instruction.py "orient every package on the belt label-up"

    # 2. full run on the simulated backend (no hardware, no ROS)
    python3 scripts/run_instruction.py "move the package to the reject bin" --simulate

    # 3. hardware: preflight, static table, guarded executor, step-by-step confirmation
    python3 scripts/run_instruction.py "orient the package on the belt label up" --execute --arm left

    # first hardware run: unfold if hanging, go to the pregrasp, measure the sag, stop there
    python3 scripts/run_instruction.py "put the remote on top of the cello tape" --execute --stop-at pregrasp

    # offline / CI: replay recorded LLM proposals instead of calling a model
    python3 scripts/run_instruction.py "..." --simulate --proposals tests/data/proposals_conveyor.json

LLM: any OpenAI-compatible endpoint (LM Studio / Ollama / vLLM / a hosted API),
configured by OPENARM_LLM_BASE_URL, OPENARM_LLM_MODEL, OPENARM_LLM_API_KEY.

Hardware stack composed here (each piece documented in its module):

    Planner(LLMProposer)                      pipeline/planner.py
      -> PlanRunner -> ConfirmingBackend      pipeline/skills.py   (operator says y per step)
        -> RetryingBackend -> RealBackend     pipeline/skills.py
          perceive: StereoPerceiver           pipeline/perceive.py (GDINO+SAM2+CREStereo+sampler)
          execute:  SafeExecutor              pipeline/safe_executor.py (table, scene, droop)
                      -> MoveItExecutor(validator=TrajectoryGuard)   pipeline/autonomy.py, table_guard.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import planner as P  # noqa: E402
from pipeline import skills as S  # noqa: E402
from pipeline.table_guard import LiveScene, StaticScene, check_target, workspace_zmin  # noqa: E402

DEFAULT_WORLD = ROOT / "config" / "world_conveyor.json"
OUT_ROOT = ROOT / "outputs" / "instruction_runs"


def load_world(path: Path) -> S.WorldState:
    return S.WorldState.from_dict(json.loads(Path(path).read_text()))


def validate_regions(world: S.WorldState, scene: StaticScene) -> list:
    """Every named region must be a TCP pose the table guard accepts (tool down)."""
    problems = []
    for name, r in world.regions.items():
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = r.xyz
        rep = check_target(scene, T, name=f"region {name}")
        if not rep.ok:
            problems.append(rep.reason)
    return problems


def make_proposer(args) -> P.Proposer:
    if args.proposals:
        return P.ScriptedProposer(json.loads(Path(args.proposals).read_text()))
    return P.LLMProposer()


def build_real_backend(args, world: S.WorldState, scene: LiveScene, log):
    """Compose the hardware stack. Imports ROS lazily."""
    from pipeline.autonomy import MoveItExecutor, WorkspaceBox
    from pipeline.hand_eye import load_hand_eye
    from pipeline.obstacles import load_T_body_cam
    from pipeline.perceive import StereoPerceiver
    from pipeline.safe_executor import SafeExecutor, live_scene_checker
    from pipeline.table_guard import TrajectoryGuard

    box = WorkspaceBox(zmin=max(WorkspaceBox().zmin, workspace_zmin(scene.get())))
    guard = TrajectoryGuard(scene, args.arm, droop=not args.no_droop, log=log)
    inner = MoveItExecutor(arm=args.arm, velocity_scale=args.speed, acceleration_scale=args.speed,
                           validator=guard, log=log)
    executor = SafeExecutor(inner, scene, arm=args.arm, droop_compensation=not args.no_droop,
                            allow_side_swing=args.allow_side_swing,
                            scene_check=live_scene_checker(inner.client), log=log)
    perceiver = StereoPerceiver(load_T_body_cam(None), box=box, jetson=args.jetson, log=log,
                                scene=scene, scan_prompt=args.prompt)
    real = S.RealBackend(executor=executor, perceive=perceiver, hand_eye=load_hand_eye(None),
                         world=world, arm=args.arm, velocity_scale=args.speed,
                         acceleration_scale=args.speed, labeller=perceiver.labeller, log=log, box=box,
                         support_z=lambda: scene.get().table_top_z)
    return real, executor, guard


def finish_staged_stop(stop: S.StagedStop, args, out: Path, log) -> int:
    """Record a staged stop. Sends nothing: the arm stays where the stop found it."""
    record = {"stage": args.stop_at, "reached": stop.reached, "reason": stop.reason, "evidence": stop.evidence}
    for path in [out / "stop_report.json"] + ([args.stop_report] if args.stop_report else []):
        Path(path).write_text(json.dumps(record, indent=1, default=str))
    log(f"\nstopped at {args.stop_at}: {stop.reason}" if stop.reached
        else f"\nDID NOT REACH {args.stop_at}: {stop.reason}")
    log(f"\n{S.RAISED_ARM_WARNING}")
    sag = stop.evidence.get("sag")
    if sag:
        from pipeline.sag_check import report_lines

        for line in report_lines(sag):
            log(f"  {line}")
    log(f"run record: {out}")
    return 0 if stop.reached else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instruction")
    ap.add_argument("--world", type=Path, default=DEFAULT_WORLD)
    ap.add_argument("--scene", type=Path, default=None, help="static scene yaml (default config/static_scene.yaml)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--simulate", action="store_true", help="run the plan on the fake backend")
    mode.add_argument("--execute", action="store_true", help="run on the robot (asks before every step)")
    ap.add_argument("--proposals", help="recorded proposals JSON instead of the LLM")
    ap.add_argument("--arm", choices=["left", "right"], default="left")
    ap.add_argument("--speed", type=float, default=0.05, help="velocity/acceleration scale [0.05]")
    ap.add_argument("--jetson", default="192.168.50.168")
    ap.add_argument("--prompt", default=None,
                    help="detector prompt for scan(), e.g. 'remote control. tape.' (default: packages)")
    ap.add_argument("--no-droop", action="store_true", help="disable droop compensation + droop-aware guard")
    ap.add_argument("--stop-at", choices=["pregrasp"], default=None,
                    help="stop at this stage and send nothing further: no descent, gripper command or "
                         "retreat. The arm holds. Without it the plan runs to its end.")
    ap.add_argument("--allow-side-swing", action="store_true",
                    help="let the unfold fall back to the side-swing if the back route fails. It reaches y 0.65 m, "
                         "toward the door and wall on the robot's left, which are not modelled: clear them first.")
    ap.add_argument("--stop-report", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--yes-to-all", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--skip-preflight", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.stop_at and args.allow_side_swing:
        ap.error("--stop-at is the first run: back route only, it cannot be combined with --allow-side-swing")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / ts
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    world = load_world(args.world)
    # LiveScene: the configured table, with the height tracked from perception by
    # publish_static_scene.py --watch --dynamic (outputs/table_live.json) when valid.
    live = LiveScene(args.scene) if args.scene else LiveScene()
    scene = live.get()
    problems = validate_regions(world, scene)
    if problems:
        log("REFUSING: world regions violate the table clearance:")
        for p_ in problems:
            log(f"  - {p_}")
        return 2

    planner = P.Planner(make_proposer(args), log=lambda *_a: None)
    log(f"instruction: {args.instruction!r}")

    if not args.simulate and not args.execute:
        try:
            plan = planner.plan(args.instruction, world)
        except (P.PlanRejected, P.ProposalError) as exc:
            log(f"no valid plan: {exc}")
            return 1
        log(plan.render())
        if plan.reason:
            log(f"# {plan.reason}")
        (out / "plan.json").write_text(json.dumps(plan.to_dict(), indent=1))
        log(f"\nplan written to {out / 'plan.json'} (nothing executed)")
        return 0

    if args.simulate:
        backend: S.SkillBackend = S.FakeBackend(scan_objects={
            "package_1": {"label": "package", "xyz": [0.30, 0.12, 0.237], "width_m": 0.05,
                          "label_yaw_rad": 1.1, "label_up_possible": True}})
        if args.stop_at:
            backend = S.StopAtPregrasp(backend, log=log)
        try:
            report = P.PlanRunner(planner, backend, world, log=log).run(args.instruction)
        except S.StagedStop as stop:
            return finish_staged_stop(stop, args, out, log)
    else:
        if not args.skip_preflight:
            log("preflight...")
            pf = subprocess.run([sys.executable, str(ROOT / "scripts" / "preflight.py"), "--for-plan"],
                                capture_output=True, text=True)
            log(pf.stdout.strip())
            if pf.returncode != 0:
                log("REFUSING: preflight failed (see above). Nothing moved.")
                return 2
        if not scene.measured:
            log("WARNING: the table extents in config/static_scene.yaml are not measured.")
        log(f"table top in use: {scene.table_top_z:.4f} m")
        real, executor, guard = build_real_backend(args, world, live, log)
        backend = S.RetryingBackend(real, retries=1, log=log)
        if args.stop_at:
            backend = S.StopAtPregrasp(backend, log=log)
        if not args.yes_to_all:
            backend = S.ConfirmingBackend(backend, log=log)
        log(f"hardware run: arm={args.arm} speed={args.speed} droop_comp={not args.no_droop}")
        try:
            report = P.PlanRunner(planner, backend, world, log=log).run(args.instruction)
        except S.StagedStop as stop:
            (out / "safe_executor.json").write_text(json.dumps(executor.history, indent=1))
            return finish_staged_stop(stop, args, out, log)
        except (S.OperatorStop, KeyboardInterrupt) as exc:
            log(f"STOPPED by operator: {exc}")
            try:
                executor.abort()
            finally:
                (out / "safe_executor.json").write_text(json.dumps(executor.history, indent=1))
            return 130
        finally:
            (out / "guard.json").write_text(json.dumps(guard.reports, indent=1))
        (out / "safe_executor.json").write_text(json.dumps(executor.history, indent=1))

    (out / "report.json").write_text(json.dumps(report.to_dict(), indent=1, default=str))
    if args.stop_at:
        # the plan ended without a grasp: the stage was never reached
        return finish_staged_stop(S.StagedStop(False, f"no grasp was reached: {report.status}: {report.reason}"), args, out, log)
    log(f"\n{report.status}: {report.reason}")
    for p_ in report.plans:
        log(f"plan #{p_.attempt}:\n{p_.render()}")
    log(f"run record: {out}")
    return 0 if report else 1


if __name__ == "__main__":
    raise SystemExit(main())
