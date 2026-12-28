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
    python3 scripts/run_instruction.py "orient the package on the belt label up" --execute --arm left --run-table <file>

    # first hardware run: unfold if hanging, go to the pregrasp, measure the sag, stop there
    python3 scripts/run_instruction.py "put the remote on top of the cello tape" --execute --stop-at pregrasp --run-table <file>

    # offline / CI: replay recorded LLM proposals instead of calling a model
    python3 scripts/run_instruction.py "..." --simulate --proposals tests/data/proposals_conveyor.json

    # dry run of the real pick path on a recorded capture: perception, cuRobo grasp selection,
    # MotionGen home -> pre-grasp -> grasp -> lift and the guards; no ROS, nothing moves
    python3 scripts/run_instruction.py "pick up the brush" --dry-run-plan --capture outputs/grasp_runs/<run>

Pick planner: cuRobo (pipeline/curobo_pick.py) by default; ``--planner moveit`` or
OPENARM_PICK_PLANNER=moveit restores the droop-IK + MoveIt planning of each leg.

LLM: any OpenAI-compatible endpoint (LM Studio / Ollama / vLLM / a hosted API),
configured by OPENARM_LLM_BASE_URL, OPENARM_LLM_MODEL, OPENARM_LLM_API_KEY.

Hardware stack composed here (each piece documented in its module):

    Planner(LLMProposer)                      pipeline/planner.py
      -> PlanRunner -> ConfirmingBackend      pipeline/skills.py   (operator says y per step)
        -> RetryingBackend -> RealBackend     pipeline/skills.py
          perceive: StereoPerceiver           pipeline/perceive.py (GDINO+SAM2+CREStereo+sampler)
          execute:  CuroboPickExecutor        pipeline/curobo_pick.py (cuRobo select + MotionGen + guards;
                                                                    --planner moveit skips it)
                    -> SafeExecutor           pipeline/safe_executor.py (table, scene, droop)
                      -> MoveItExecutor(validator=TrajectoryGuard)   pipeline/autonomy.py, table_guard.py
"""

from __future__ import annotations

import argparse
import json
import os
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
from pipeline.curobo_pick import CuroboPickExecutor, DryRunInner, resolve_planner  # noqa: E402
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
    """Task templates first (e.g. "put the remote in the box"), then recorded proposals or the LLM."""
    if args.proposals:
        fallback: P.Proposer = P.ScriptedProposer(json.loads(Path(args.proposals).read_text()))
    else:
        fallback = P.LLMProposer()
    return P.TemplateProposer(fallback)


def run_scene(args):
    """The per-run table (``--run-table``) as a get()-able scene, or None to use the config + live file."""
    if getattr(args, "run_table", None) is None:
        return None
    from pipeline.table_monitor import RunScene, load_run_table

    rt = load_run_table(args.run_table)
    if not rt.ok:
        raise SystemExit(f"REFUSING: the run table {args.run_table} was refused: {rt.reason}")
    return RunScene(rt, args.scene)


def build_real_backend(args, world: S.WorldState, scene: LiveScene, log):
    """Compose the hardware stack. Imports ROS lazily."""
    from pipeline.pickup_guard import require_pickup
    require_pickup(args.arm)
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
    planner = resolve_planner(args.planner)
    log(f"pick planner: {planner}")
    if planner == "curobo":
        # the speed scale reaches the cuRobo legs too: they are retimed before they are sent
        from pipeline.curobo_pick import moveit_bimanual_check

        executor = CuroboPickExecutor(executor, scene, arm=args.arm, guard=guard, log=log,
                                      bimanual=moveit_bimanual_check(inner.client, args.arm, gravity=guard.gravity),
                                      velocity_scale=args.speed, acceleration_scale=args.speed)
    perceiver = StereoPerceiver(load_T_body_cam(None), box=box, jetson=args.jetson, log=log,
                                scene=scene, scan_prompt=args.prompt)
    if getattr(args, "confirmed_target", None):
        from pipeline.pick_target import ConfirmedTarget
        perceiver = ConfirmedTarget(perceiver, args.confirmed_target)
    real = S.RealBackend(executor=executor, perceive=perceiver, hand_eye=load_hand_eye(None),
                         world=world, arm=args.arm, velocity_scale=args.speed,
                         acceleration_scale=args.speed, labeller=perceiver.labeller, log=log, box=box,
                         support_z=lambda: scene.get().table_top_z)
    if getattr(args, "confirmed_target", None):
        # Studio's confirmed object: bind the measured envelope to it and never open or retry
        # when the hand may hold something but its identity or lift is uncertain.
        real.studio_target = args.confirmed_target
        real.hold_on_uncertain = True
        real.held_record_path = os.environ.get("OPENARM_HELD_RECORD") or None
    return real, executor, guard


def _pick_box(scene, zone=None):
    """The pick WorkspaceBox: the approved one (or a named dry-run extension), z floor from the table."""
    from dataclasses import replace as _replace

    from pipeline.autonomy import WorkspaceBox

    base = zone if zone is not None else WorkspaceBox()
    return _replace(base, zmin=max(base.zmin, workspace_zmin(scene)))


CONTAINER_WORDS = ("box", "bin", "tray", "crate")


def world_from_capture(run_dir: Path, scene, base_world: Path = DEFAULT_WORLD, pick_zone=None,
                       skip_grasp_labels=()) -> S.WorldState:
    """World for the planner from one capture (what auto_session's A4 writes): the cell's regions plus
    every object seen, ``<label>_<seg>``, marked stale so the plan must start with scan()."""
    from pipeline.autonomy import WorkspaceBox
    from pipeline.obstacles import load_T_body_cam
    from pipeline.perceive import StereoPerceiver, perception_from_run, segment_labels

    box = _pick_box(scene, pick_zone)
    perc = perception_from_run(run_dir, load_T_body_cam(None), box=box, table_top_z=scene.table_top_z, scene=scene,
                               skip_grasp_labels=skip_grasp_labels)
    sp = StereoPerceiver(load_T_body_cam(None), capture_fn=lambda p: run_dir)
    sp.last_labels = segment_labels(run_dir)
    graspable = {sp.labeller(c.seg_id, None) for c in perc.candidates}
    world = json.loads(Path(base_world).read_text())
    world["objects"] = {}
    for k, v in perc.segments.items():
        oid = sp.labeller(k, None)
        world["objects"][oid] = {"label": oid, "xyz": v["xyz"], "top_z": v.get("top_z"),
                                 # long objects with no perception candidate may still get a reach-aware one
                                 "graspable": True if oid in graspable else None}
    world["scan_age_s"] = None
    return S.WorldState.from_dict(world)


def build_dry_backend(args, world: S.WorldState, scene: LiveScene, run_dir: Path, log, reach_factory=None,
                      pick_zone=None, place_zone=None):
    """The real pick path without ROS or hardware: recorded capture, guards, cuRobo, nothing sent.

    ``reach_factory``: returns the cuRobo planner to use (a warm session's shared one); default: a new one."""
    from pipeline.autonomy import WorkspaceBox
    from pipeline.droop import BIMANUAL_URDF, ChainModel
    from pipeline.hand_eye import load_hand_eye
    from pipeline.obstacles import load_T_body_cam
    from pipeline.perceive import StereoPerceiver
    from pipeline.safe_executor import SafeExecutor
    from pipeline.table_guard import TrajectoryGuard
    from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints

    box = _pick_box(scene.get(), pick_zone)
    guard = TrajectoryGuard(scene, args.arm, droop=not args.no_droop, log=log)
    home = world.regions.get("home")
    home_xyz = home.xyz if home is not None else DEFAULT_HOME_XYZ
    q_home = home_joints(ChainModel(BIMANUAL_URDF, arm=args.arm), home_xyz)
    inner = DryRunInner(q_home, log=log)
    executor = SafeExecutor(inner, scene, arm=args.arm, droop_compensation=not args.no_droop, log=log)
    planner = resolve_planner(args.planner)
    log(f"pick planner: {planner} (dry run: nothing is sent to the arm)")
    if planner == "curobo":
        executor = CuroboPickExecutor(executor, scene, arm=args.arm, guard=guard, dry_run=True, log=log,
                                      q_home=q_home, home_xyz=home_xyz, reach_factory=reach_factory,
                                      keep_perception_models=reach_factory is not None)
        if place_zone is not None:
            executor.place_zone, executor.place_zone_name = place_zone, getattr(place_zone, "name", "extension")
    perceiver = StereoPerceiver(load_T_body_cam(None), box=box, log=log, scene=scene, scan_prompt=args.prompt,
                                capture_fn=lambda p: run_dir)
    real = S.RealBackend(executor=executor, perceive=perceiver, hand_eye=load_hand_eye(None), world=world,
                         arm=args.arm, velocity_scale=args.speed, acceleration_scale=args.speed,
                         labeller=perceiver.labeller, log=log, box=box,
                         support_z=lambda: scene.get().table_top_z, plan_only=True)
    return real, executor, guard


def finish_dry_run(stop: S.StagedStop, args, out: Path, executor, guard, log) -> int:
    record = {"dry_run": True, "planned": stop.reached, "reason": stop.reason, "evidence": stop.evidence,
              "planner": getattr(executor, "planner_name", "moveit"),
              "guard_reports": getattr(guard, "reports", []),
              "legs": {k: {"points": int(len(v.q)), "dt": v.dt, "guard": v.guard,
                           "q_first": [round(float(x), 4) for x in v.q[0]], "q_last": [round(float(x), 4) for x in v.q[-1]]}
                       for k, v in (getattr(executor, "legs", {}) or {}).items()},
              "vram": getattr(executor, "vram_log", []), "history": getattr(executor, "history", [])}
    (out / "dry_run.json").write_text(json.dumps(record, indent=1, default=str))
    log(f"\n{'PLANNED' if stop.reached else 'NOT PLANNED'} (dry run, nothing executed): {stop.reason}")
    log(f"run record: {out}")
    close = getattr(executor, "close", None)
    if callable(close):
        close()
    return 0 if stop.reached else 3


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
    mode.add_argument("--dry-run-plan", action="store_true",
                      help="real pick path without ROS: perceive (--capture or a fresh capture), choose and plan the "
                           "grasp (cuRobo + guards), log it; nothing is sent to the arm")
    ap.add_argument("--capture", type=Path, default=None, help="recorded run dir for --dry-run-plan")
    ap.add_argument("--run-table", type=Path, default=None,
                    help="this run's measured table (table_monitor.init_run record, written by auto_session A3): "
                         "the guards use its top instead of the config's, nothing is written")
    ap.add_argument("--planner", choices=["curobo", "moveit"], default=None,
                    help="pick planner (default: env OPENARM_PICK_PLANNER, else curobo)")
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
    ap.add_argument("--confirmed-target", type=json.loads, help=argparse.SUPPRESS)
    ap.add_argument("--stop-report", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--yes-to-all", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--skip-preflight", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.stop_at and args.allow_side_swing:
        ap.error("--stop-at is the first run: back route only, it cannot be combined with --allow-side-swing")
    from pipeline.pickup_guard import blocked
    if args.execute and blocked(args.arm):
        return 2
    if args.execute and args.run_table is None:
        print("REFUSING: --execute needs --run-table, the desk height measured for this run. Without it the arm would be "
              "planned over a desk at the configured height, and a higher desk would be hit. scripts/auto_session.py "
              "measures it. Nothing was sent.", flush=True)
        return 2

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / ts
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    live_for_world = run_scene(args) or (LiveScene(args.scene) if args.scene else LiveScene())
    run_dir = None
    if args.dry_run_plan:
        if args.capture is not None:
            run_dir = Path(args.capture)
        else:  # fresh capture: camera only, the arm is not involved
            from pipeline.perceive import capture, detector_prompt

            run_dir = capture(detector_prompt(args.prompt or ""), jetson=args.jetson)
        log(f"dry run on capture {run_dir}")
    world = (load_world(args.world) if (args.world != DEFAULT_WORLD or not args.dry_run_plan)
             else world_from_capture(run_dir, live_for_world.get()))
    # LiveScene: the configured table. Only a session started by hand with
    # publish_static_scene.py --watch --dynamic tracks the height (outputs/table_live.json).
    live = run_scene(args) or (LiveScene(args.scene) if args.scene else LiveScene())
    scene = live.get()
    problems = validate_regions(world, scene)
    if problems:
        log("REFUSING: world regions violate the table clearance:")
        for p_ in problems:
            log(f"  - {p_}")
        return 2

    if args.dry_run_plan and not args.proposals and not P.match_place_in(args.instruction):
        # no LLM needed for the dry run: the built-in plans auto_session falls back to
        sys.path.insert(0, str(ROOT / "scripts"))
        from auto_session import fallback_plans

        ids = sorted(world.objects)
        fb = fallback_plans(args.instruction, ids, ids)
        if args.instruction not in fb:
            log(f"no built-in plan for {args.instruction!r}; pass --proposals")
            return 1
        (out / "proposals.json").write_text(json.dumps(fb, indent=1))
        args.proposals = str(out / "proposals.json")
    planner = P.Planner(make_proposer(args), log=lambda *_a: None)
    log(f"instruction: {args.instruction!r}")

    if args.dry_run_plan:
        real, executor, guard = build_dry_backend(args, world, live, run_dir, log)
        try:
            report = P.PlanRunner(planner, real, world, log=log).run(args.instruction)
        except S.StagedStop as stop:
            return finish_dry_run(stop, args, out, executor, guard, log)
        log(f"\nplan ended before a grasp: {report.status}: {report.reason}")
        (out / "report.json").write_text(json.dumps(report.to_dict(), indent=1, default=str))
        return 3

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
                          "label_yaw_rad": 1.1, "label_up_possible": True},
            # simulated remote + open box for the place_in task (example scene, not measured)
            "remote_control_2": {"label": "remote control", "xyz": [0.32, 0.18, 0.225], "width_m": 0.045},
            "box_3": {"label": "box", "xyz": [0.26, 0.26, 0.24], "top_z": 0.29, "graspable": False,
                      "container": True}})
        if args.stop_at:
            backend = S.StopAtPregrasp(backend, log=log)
        try:
            report = P.PlanRunner(planner, backend, world, log=log).run(args.instruction)
        except S.StagedStop as stop:
            return finish_staged_stop(stop, args, out, log)
    else:
        if not args.skip_preflight:
            log("preflight...")
            pf = subprocess.run([sys.executable, str(ROOT / "scripts" / "preflight.py"), "--for-plan",
                                 "--arm", args.arm],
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
