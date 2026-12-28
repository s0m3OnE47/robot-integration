#!/usr/bin/env python3
"""One command for the left-arm MVP session: measure, check, then act on its own.

Run with the bring-up already up (terminal 1: `zsh scripts/openarm_pick.zsh`),
a package on the table in front of the left arm, the Jetson streaming, and the
E-stop in your hand:

    python3 scripts/auto_session.py --stop-at pregrasp   # the FIRST run on a table: see below
    python3 scripts/auto_session.py
    python3 scripts/auto_session.py --instruction "put the remote on top of the cello tape" \
        --prompt "remote control. tape."          (this is the default)
    python3 scripts/auto_session.py --instruction "pick up the box and put it in the reject bin" \
        --prompt "box."
    python3 scripts/auto_session.py --dry-run        # everything except motion

Phase A (no motion, fully automatic)
  1. preflight (CAN, joint states, move_group, hand-eye)
  2. fresh stereo capture + detection + depth
  3. TABLE from the camera: top height (plane fit within +/-3 cm of the config)
     and near edge (only if provable: floor visible in front of the table), written
     into config/static_scene.yaml, re-published to MoveIt, watcher restarted
  4. objects + grasp candidates from that capture; stops if there is no package
  5. planner: LLM (LM Studio or Ollama, auto-detected) plans each instruction;
     if no LLM answers with a valid plan, a built-in plan for the canonical
     instructions is used (logged as such)

Phase B (motion) starts after you type GO once. Then, with no further prompts:
  "go to the home position", then the pick instruction, at speed 0.05, every move
  through the table guard, joint-limit guard and droop compensation. Any failure
  stops the run (the runner retreats home if the hand is empty).

First run: --stop-at pregrasp does the unfold, home and the pregrasp about 6 cm above
the object, then sends nothing further: no descent, no gripper command, no retreat.
The arm holds there. summary.md gets the target, commanded and predicted settled TCP,
FK from measured /joint_states, predicted against measured sag per axis, and the pad
height the grasp would get with that sag. Do not stop bring-up while the arm is raised:
it goes limp and falls. Bring it down first with: python3 scripts/fold_arm.py

Everything is logged to outputs/auto_session/<ts>/ (summary.md is the overview).
Ctrl-C at any time stops; scripts/stop.sh cancels a running trajectory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCENE_YAML = ROOT / "config" / "static_scene.yaml"
OUT_ROOT = ROOT / "outputs" / "auto_session"
DEFAULT_PICK = "put the remote on top of the cello tape"
DEFAULT_PROMPT = "remote control. tape."
HOME = "go to the home position"


class Session:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.log_f = (out / "log.txt").open("w")
        self.summary: list[str] = []

    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        self.log_f.write(msg + "\n")
        self.log_f.flush()

    def note(self, msg: str) -> None:
        self.summary.append(msg)
        self.log(f"  * {msg}")

    def run(self, cmd: list, env=None, timeout=None) -> int:
        self.log(f"$ {' '.join(str(c) for c in cmd)}")
        # Keep the Studio supervisor socket open for the child that talks to the arm.
        fd = (env or os.environ).get("OPENARM_SUPERVISOR_FD", "")
        extra = {"pass_fds": (int(fd),)} if fd.isdigit() else {}
        p = subprocess.Popen([str(c) for c in cmd], cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1, **extra)
        t0 = time.time()
        for line in p.stdout:
            self.log("  " + line.rstrip())
            if timeout and time.time() - t0 > timeout:
                p.kill()
                self.log("  (timeout)")
                return 124
        return p.wait()

    def write_summary(self, status: str) -> None:
        (self.out / "summary.md").write_text(
            f"# auto session {self.out.name}: {status}\n\n" + "\n".join(f"- {s}" for s in self.summary) + "\n")


# ------------------------------------------------------------------ helpers


def free_gpu_from_ollama(s: Session) -> None:
    """Unload any Ollama model sitting in VRAM: the perception models need it
    (field run 20261105_012104 hit CUDA OOM with a 27B model resident)."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=3) as r:
            loaded = json.loads(r.read()).get("models") or []
    except Exception:  # noqa: BLE001 - no ollama, nothing to free
        return
    for m in loaded:
        name = m.get("name") or m.get("model")
        try:
            req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                         data=json.dumps({"model": name, "keep_alive": 0}).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=30).read()
            s.note(f"freed GPU: unloaded Ollama model {name} ({m.get('size_vram', 0) / 1e9:.1f} GB VRAM)")
        except Exception as exc:  # noqa: BLE001
            s.note(f"could not unload Ollama model {name}: {exc}")


def _udp_video_arriving(port: int = 5000, seconds: float = 3.0) -> bool:
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", port))
        sock.settimeout(seconds)
        sock.recv(65535)
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _pc_ip_towards(host: str) -> str:
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((host, 9))
        return s.getsockname()[0]
    finally:
        s.close()


def ensure_stream(s: Session, jetson: str, user: str = "aniket") -> bool:
    """Make sure rectified stereo video reaches UDP :5000 before capturing.

    1. kill capture workers orphaned by an interrupted run (they keep the port);
    2. listen for video for 3 s;
    3. if silent, restart the Jetson streamer over ssh (key auth) and listen again.
    """
    for pat in ("gst_worker.py", "pipeline.compute_grasp"):
        r = subprocess.run(["pkill", "-f", pat], capture_output=True)
        if r.returncode == 0:
            s.note(f"killed leftover process(es) matching {pat!r} from an interrupted run")
    time.sleep(0.5)
    if _udp_video_arriving():
        s.note("video stream: packets arriving on UDP :5000")
        return True
    pc = _pc_ip_towards(jetson)
    s.note(f"video stream: nothing on UDP :5000 -> restarting the streamer on {user}@{jetson} (to {pc})")
    remote = (f"pkill -f '^python3 .*stream_to_pc.py'; sleep 1; cd ~/robot-integration; "
              f"setsid nohup python3 scripts/stream_to_pc.py --host {pc} > /tmp/stream.log 2>&1 < /dev/null & sleep 8; tail -5 /tmp/stream.log")
    s.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", f"{user}@{jetson}", remote], timeout=40)
    if _udp_video_arriving(seconds=5.0):
        s.note("video stream: arriving after restart")
        return True
    s.note("STOP: still no video on UDP :5000. Check the Jetson: ssh %s@%s 'tail -30 /tmp/stream.log'" % (user, jetson))
    return False


def detect_llm(s: Session) -> dict:
    env = {}
    if os.environ.get("OPENARM_LLM_BASE_URL"):
        s.note(f"LLM: {os.environ['OPENARM_LLM_BASE_URL']} (from environment)")
        return env
    try:
        with urllib.request.urlopen("http://127.0.0.1:1234/v1/models", timeout=3) as r:
            if json.loads(r.read()).get("data"):
                s.note("LLM: LM Studio at :1234")
                return {"OPENARM_LLM_BASE_URL": "http://127.0.0.1:1234/v1"}
    except Exception:  # noqa: BLE001
        pass
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as r:
            models = json.loads(r.read()).get("models") or []
        # smallest model: it has to share 10 GB of VRAM with GDINO + SAM2 + CREStereo
        models = sorted(models, key=lambda m: m.get("size") or (1 << 62))
        for m in models:
            s.log(f"  ollama model {m.get('name')}: {(m.get('size') or 0) / 1e9:.1f} GB")
        if models:
            name = models[0]["name"]
            s.note(f"LLM: Ollama :11434, model {name} ({models[0].get('size', 0) / 1e9:.1f} GB)")
            return {"OPENARM_LLM_BASE_URL": "http://127.0.0.1:11434/v1", "OPENARM_LLM_MODEL": name}
    except Exception:  # noqa: BLE001
        pass
    s.note("LLM: none reachable -> built-in plans will be used")
    return env


TABLE_INIT_CAPTURES = 3   # table_monitor.init_run needs >= 3 captures (frame-to-frame spread)


def session_table(s: "Session", run_dirs: list, out: Path):
    """Per-run table (``table_monitor.init_run``) for this session: written to ``out/table_run.json``,
    never to the config. None (and a STOP note) when the init refuses."""
    from pipeline.table_monitor import init_run

    from pipeline.table_guard import StaticScene

    cfg_before = SCENE_YAML.read_bytes()
    rt = init_run(run_dirs, config_top=StaticScene.load(SCENE_YAML).table_top_z, log=s.log,
                  record=out / "table_run.json")
    assert SCENE_YAML.read_bytes() == cfg_before, "table init must not write the config"
    if not rt.ok:
        s.note(f"STOP: table init refused: {rt.reason}")
        s.write_summary("stopped: table init")
        return None
    s.note(f"table (this run only, config untouched): top {rt.top_z:.4f} m, spread {rt.spread_mm:.1f} mm, "
           f"{rt.delta_mm:+.1f} mm from the config, tilt {rt.tilt_deg:.2f} deg")
    return rt


def set_yaml_value(text: str, key: str, value: str, comment: str | None = None) -> str:
    """Replace `  key: <value>  # comment`; keep the comment unless a new one is given."""
    pat = re.compile(rf"^(\s+{key}:\s*)([^#\n]*?)(\s*#.*)?$", re.M)

    def sub(m):
        c = f"# {comment}" if comment else (m.group(3).strip() if m.group(3) else "")
        return f"{m.group(1)}{value}" + (f"  {c}" if c else "")

    return pat.sub(sub, text, count=1)


PUT_ON = re.compile(r"(?:put|place|keep|move|stack|set)\s+(?:the\s+)?(.+?)\s+(?:on\s+top\s+of|onto|on)\s+"
                    r"(?:the\s+)?(.+?)\s*\.?$", re.I)
INTO_BIN = re.compile(r"(?:pick up|take|put|move)\s+(?:the\s+)?(.+?)\s+(?:and put it\s+)?(?:in|into)\s+"
                      r"(?:the\s+)?reject bin", re.I)
PICK_UP = re.compile(r"(?:pick up|pick|grab|grasp|lift)\s+(?:up\s+)?(?:the\s+)?(.+?)\s*\.?$", re.I)


def match_object(phrase: str, ids: list) -> "str | None":
    """Object id whose label shares the most words with the phrase ('remote' -> remote_control_1)."""
    words = {w for w in re.findall(r"[a-z]+", phrase.lower()) if w not in ("the", "a", "of", "roll")}
    best, score = None, 0
    for oid in ids:
        lw = set(re.sub(r"_\d+$", "", oid).split("_"))
        sc = len(words & lw)
        if sc > score:
            best, score = oid, sc
    return best


def fallback_plans(instruction: str, graspable: list, all_ids: list) -> dict:
    """Built-in plans, used only when the LLM gives no valid plan."""
    plans = {HOME: [{"plan": [{"skill": "home", "args": {}}], "reason": "built-in plan"}]}
    m = PUT_ON.search(instruction)
    if m:
        obj, sup = match_object(m.group(1), graspable), match_object(m.group(2), all_ids)
        if obj and sup and obj != sup:
            plans[instruction] = [{"plan": [
                {"skill": "scan", "args": {}},
                {"skill": "grasp", "args": {"object": obj}},
                {"skill": "lift", "args": {"dz": 0.06}},
                {"skill": "place_on", "args": {"support": sup}},
                {"skill": "home", "args": {}},
            ], "reason": f"built-in plan: {obj} onto {sup}"}]
        return plans
    m = INTO_BIN.search(instruction)
    if m:
        obj = match_object(m.group(1), graspable) or (graspable[0] if graspable else None)
        if obj:
            plans[instruction] = [{"plan": [
                {"skill": "scan", "args": {}},
                {"skill": "grasp", "args": {"object": obj}},
                {"skill": "lift", "args": {"dz": 0.06}},
                {"skill": "place", "args": {"target": "reject_bin"}},
                {"skill": "home", "args": {}},
            ], "reason": f"built-in plan: {obj} to reject_bin"}]
        return plans
    m = PICK_UP.search(instruction)
    if m:
        obj = match_object(m.group(1), graspable) or match_object(m.group(1), all_ids)
        if obj:
            plans[instruction] = [{"plan": [
                {"skill": "scan", "args": {}},
                {"skill": "grasp", "args": {"object": obj}},
                {"skill": "lift", "args": {"dz": 0.06}},
            ], "reason": f"built-in plan: pick up {obj} (it stays held: the validator refuses home while holding)"}]
    return plans


def RAISED_ARM_WARNING_TEXT() -> str:
    from pipeline.skills import RAISED_ARM_WARNING

    return RAISED_ARM_WARNING


def finish_staged(s: Session, stage: str, rc: int, report: Path, out: Path) -> int:
    """Write the staged stop into summary.md and end the session. Sends nothing."""
    from pipeline.skills import RAISED_ARM_WARNING

    record = json.loads(report.read_text()) if report.is_file() else {}
    s.note(RAISED_ARM_WARNING)
    if rc != 0 or not record.get("reached"):
        s.note(f"STOP: did not reach {stage} (exit {rc}): {record.get('reason', 'no stop report')}")
        s.write_summary(f"stopped short of {stage}")
        s.log(f"\nsummary: {out / 'summary.md'}")
        return 7
    s.note(f"at {stage}: nothing further was sent, the arm is holding there")
    sag = record.get("evidence", {}).get("sag")
    if sag:
        from pipeline.sag_check import report_lines

        for line in report_lines(sag):
            s.note(line)
    else:
        s.note("no sag measurement in the stop report")
    s.write_summary(f"stopped at {stage} as asked; arm holding")
    s.log(f"\nsummary: {out / 'summary.md'}")
    return 0


# ------------------------------------------------------------------ main


def _free_perception_gpu(s: "Session") -> None:
    """VRAM in sequence: this process's GraspGen-X worker goes before run_instruction loads cuRobo."""
    try:
        from pipeline import graspgen

        graspgen.close_client()
        s.log("  perception GPU workers closed (cuRobo loads next, in run_instruction)")
    except Exception as exc:  # noqa: BLE001
        s.log(f"  warning: could not close the GraspGen-X worker: {exc}")


def dry_run_plan(s: "Session", args, out: Path, run_dir: Path, world_path: Path, fb: Path) -> int:
    """Plan the pick the way phase B would (perception, grasp choice, cuRobo MotionGen, guards), send nothing."""
    cmd = [sys.executable, "scripts/run_instruction.py", args.instruction, "--dry-run-plan", "--capture", str(run_dir),
           "--world", str(world_path), "--prompt", args.prompt]
    if fb is not None and fb.exists() and args.instruction in json.loads(fb.read_text()):
        cmd += ["--proposals", str(fb)]
    if args.planner:
        cmd += ["--planner", args.planner]
    s.log("\n[A6] dry run of the pick: grasp choice + motion plan + guards, nothing sent")
    rc = s.run(cmd, timeout=1200)
    s.note(f"dry-run plan for {args.instruction!r}: {'PLANNED' if rc == 0 else 'not planned'} (exit {rc}); "
           "nothing was sent to the arm")
    return rc


def dry_run_from_capture(s: "Session", args, out: Path) -> int:
    """--dry-run --capture RUN: phases A4-A6 on a recorded capture, without robot, camera or scene writes."""
    from pipeline.autonomy import WorkspaceBox
    from pipeline.obstacles import load_T_body_cam
    from pipeline.perceive import StereoPerceiver, perception_from_run, segment_labels
    from pipeline.table_guard import StaticScene, workspace_zmin

    run_dir = Path(args.capture)
    s.note(f"dry run on recorded capture {run_dir}: A1-A3 skipped (no preflight, stream or table write)")
    scene = StaticScene.load(SCENE_YAML)
    s.note(f"table: configured top {scene.table_top_z:.4f} m (config/static_scene.yaml, read only)")
    s.log("\n[A4] objects and grasp candidates")
    box = WorkspaceBox(zmin=max(WorkspaceBox().zmin, workspace_zmin(scene)))
    perc = perception_from_run(run_dir, load_T_body_cam(None), box=box, table_top_z=scene.table_top_z, scene=scene)
    _free_perception_gpu(s)
    sp = StereoPerceiver(load_T_body_cam(None), capture_fn=lambda p: run_dir)
    sp.last_labels = segment_labels(run_dir)
    graspable = sorted({sp.labeller(c.seg_id, None) for c in perc.candidates})
    all_ids = [sp.labeller(k, None) for k in perc.segments]
    for k, v in perc.segments.items():
        h = (v.get("height_estimate") or {}).get("height_m")
        s.note(f"seen: {sp.labeller(k, None)} at {[round(float(x), 3) for x in v['xyz']]} m, top z {v.get('top_z')} m"
               + (f" (height {h * 1e3:.1f} mm above the table)" if h is not None else ""))
    world = json.loads((ROOT / "config" / "world_conveyor.json").read_text())
    world["objects"] = {sp.labeller(k, None): {"label": sp.labeller(k, None), "xyz": v["xyz"], "top_z": v.get("top_z"),
                                               "graspable": True if sp.labeller(k, None) in graspable else None}
                        for k, v in perc.segments.items()}
    world["scan_age_s"] = None
    world_path = out / "world.json"
    world_path.write_text(json.dumps(world, indent=1))
    s.log("\n[A5] planning (built-in plans)")
    fb = out / "fallback_plans.json"
    fbp = fallback_plans(args.instruction, all_ids, all_ids)
    fb.write_text(json.dumps(fbp, indent=1))
    if args.instruction not in fbp:
        s.note(f"STOP: no built-in plan for {args.instruction!r}")
        s.write_summary("stopped: planning")
        return 6
    rc = dry_run_plan(s, args, out, run_dir, world_path, fb)
    s.write_summary("dry run complete" if rc == 0 else "dry run: not planned")
    s.log(f"\nsummary: {out / 'summary.md'}")
    return 0 if rc == 0 else 5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--studio-pick", action="store_true", help="confirm the exact object before GO")
    ap.add_argument("--instruction", default=DEFAULT_PICK)
    ap.add_argument("--dry-run", action="store_true", help="phase A only, no motion")
    ap.add_argument("--capture", type=Path, default=None,
                    help="with --dry-run: use this recorded run instead of the robot and camera (skips A1-A3: "
                         "no preflight, no stream, no table write); the table is the configured one")
    ap.add_argument("--planner", choices=["curobo", "moveit"], default=None,
                    help="pick planner for run_instruction (default: env OPENARM_PICK_PLANNER, else curobo)")
    ap.add_argument("--stop-at", choices=["pregrasp"], default=None,
                    help="first run: unfold, home and pregrasp, log the measured sag, then send nothing further")
    ap.add_argument("--allow-side-swing", action="store_true",
                    help="let the unfold fall back to the side-swing if the back route fails (default runs only). "
                         "It reaches y 0.65 m toward the door and wall on the robot's left: clear them first.")
    ap.add_argument("--speed", type=float, default=0.05)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="detector prompt (what to look for)")
    ap.add_argument("--jetson", default="192.168.50.168")
    ap.add_argument("--llm", choices=["deepseek", "local", "none"], default="deepseek",
                    help="planner: deepseek (default; cloud, key read from ~/Documents/deepseek-apikey.txt), "
                         "local (Ollama/LM Studio; shares the GPU with perception), none (built-in plans only). "
                         "Built-in plans are always the fallback if the LLM gives no valid plan.")
    args = ap.parse_args(argv)
    if args.stop_at and args.allow_side_swing:
        ap.error("--stop-at is the first run: back route only, it cannot be combined with --allow-side-swing")
    from pipeline.pickup_guard import blocked
    if not args.dry_run and blocked():
        return 2
    if args.capture is not None and not args.dry_run:
        ap.error("--capture is for --dry-run only: a recorded capture cannot drive motion")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / ts
    out.mkdir(parents=True, exist_ok=True)
    s = Session(out)
    py = sys.executable
    s.log(f"=== OpenArm autonomous session {ts} (left arm) ===")

    if args.capture is not None:
        return dry_run_from_capture(s, args, out)

    # ---- A1 preflight (the static table is (re)published below, so skip the scene check here)
    s.log("\n[A1] preflight")
    if s.run([py, "scripts/preflight.py", "--for-plan", "--skip-scene"]) != 0:
        s.note("STOP: preflight failed, see the FAIL lines above (bring-up: zsh scripts/openarm_pick.zsh)")
        s.write_summary("stopped at preflight")
        return 2
    s.note("preflight ok")

    # ---- A2 capture
    s.log("\n[A2] stereo capture + detection + depth")
    free_gpu_from_ollama(s)
    if not ensure_stream(s, args.jetson):
        s.write_summary("stopped: no video stream")
        return 3
    from pipeline.perceive import capture

    try:
        run_dir = capture(args.prompt, jetson=args.jetson)
    except LookupError:
        s.note(f"STOP: nothing detected for {args.prompt!r}. Put a package in front of the left arm.")
        s.write_summary("stopped: no package")
        return 3
    except Exception as exc:  # noqa: BLE001
        s.note(f"STOP: capture failed: {exc}")
        s.write_summary("stopped: capture failed")
        return 3
    s.note(f"capture: {run_dir}")

    # ---- A3 table from the camera: per run, in memory and in this session's files ONLY.
    # The config is never written. A plane fit within +/-3 cm of the config (the old A3) takes a box lid
    # 15 mm below the config for the table when the desk has been lowered (2026-11-26: box top 0.225 m
    # read as the table while the table was at 0.114 m) and wrote it into config/static_scene.yaml.
    s.log("\n[A3] table from the camera (per-run init, config untouched)")
    extra = []
    for k in range(TABLE_INIT_CAPTURES - 1):
        try:
            extra.append(capture(args.prompt, jetson=args.jetson))
        except Exception as exc:  # noqa: BLE001
            s.note(f"STOP: table init capture {k + 2} failed: {exc}")
            s.write_summary("stopped: table init")
            return 4
    rt = session_table(s, [run_dir] + extra, out)
    if rt is None:
        return 4
    run_table_path = out / "table_run.json"
    run_table_args = ["--run-table", str(run_table_path)]
    # put this run's table into MoveIt (static objects, run top) and keep it there, fixed for the run
    subprocess.run(["pkill", "-f", "publish_static_scene.py"], check=False)
    time.sleep(0.5)
    if s.run([py, "scripts/publish_static_scene.py", "--run-table", str(run_table_path)], timeout=60) != 0:
        s.note("STOP: could not put the table into the planning scene")
        s.write_summary("stopped: scene")
        return 4
    subprocess.Popen([py, "scripts/publish_static_scene.py", "--watch", "--run-table", str(run_table_path)],
                     cwd=str(ROOT), stdout=(out / "scene_watcher.log").open("w"), stderr=subprocess.STDOUT)
    s.note("unfold from hanging, past the near edge: back route (back_two_via)"
           + (", side-swing allowed if it does not clear" if args.allow_side_swing
              else "; if it does not clear the run stops, the side-swing needs --allow-side-swing")
           + "; every leg is planned and guarded before it moves")

    # ---- A4 objects
    s.log("\n[A4] objects and grasp candidates")
    from pipeline.autonomy import WorkspaceBox
    from pipeline.obstacles import load_T_body_cam
    from pipeline.perceive import StereoPerceiver, perception_from_run
    from pipeline.table_guard import workspace_zmin

    from pipeline.table_monitor import RunScene

    scene = RunScene(rt, SCENE_YAML).get()
    box = WorkspaceBox(zmin=max(WorkspaceBox().zmin, workspace_zmin(scene)))
    perc = perception_from_run(run_dir, load_T_body_cam(None), box=box,
                               table_top_z=scene.table_top_z, scene=scene)
    _free_perception_gpu(s)
    for n in perc.notes:
        s.log("  " + n)
    if not perc.candidates:
        s.note("STOP: no reachable grasp candidate (object outside the left arm's workspace, too wide "
               f"for the gripper, or too low). Rejections: {[r['reason'][:80] for r in perc.rejections[:3]]}")
        s.write_summary("stopped: no grasp")
        return 5
    from pipeline.perceive import segment_labels

    sp = StereoPerceiver(load_T_body_cam(None), capture_fn=lambda p: run_dir)
    sp.last_labels = segment_labels(run_dir)
    graspable = []
    for c in perc.candidates:
        oid = sp.labeller(c.seg_id, None)
        if oid not in graspable:
            graspable.append(oid)
    all_ids = [sp.labeller(k, None) for k, v in perc.segments.items()
               if not any(w in str(v.get("label", "")).lower() for w in ("label", "sticker"))]
    for k, v in perc.segments.items():
        oid = sp.labeller(k, None)
        s.note(f"seen: {oid} at {[round(float(x), 3) for x in v['xyz']]} m, top z {v.get('top_z')} m, "
               f"{'graspable' if oid in graspable else 'not graspable (support only)'}")
    best = perc.candidates[0]
    s.note(f"best grasp: {sp.labeller(best.seg_id, None)} TCP {[round(float(v), 4) for v in best.xyz]} m, "
           f"width {(best.width_m or 0) * 1000:.0f} mm")

    target = None
    if args.studio_pick:
        from pipeline.pick_target import object_name, preview
        try:
            name = object_name(args.prompt.removesuffix("."))
            target = preview(run_dir, out, name, perc.candidates)
            seg_t = perc.segments.get(str(target["segment"]))
            if seg_t is not None and "xyz" in seg_t:
                target["xyz_base"] = [round(float(x), 5) for x in seg_t["xyz"]]
            s.log("STUDIO_TARGET " + json.dumps(target))
        except (ValueError, OSError, KeyError, IndexError) as exc:
            s.note(f"STOP: {exc}")
            return 5
    m = None if target else PUT_ON.search(args.instruction)
    if m:
        obj, sup = match_object(m.group(1), graspable), match_object(m.group(2), all_ids)
        if not obj or not sup or obj == sup:
            s.note(f"STOP: for {args.instruction!r} I need to see both objects; matched object={obj}, "
                   f"support={sup}; seen {all_ids}, graspable {graspable}. Check the prompt "
                   f"({args.prompt!r}) and that both are in view of the head camera.")
            s.write_summary("stopped: objects not found")
            return 5
        s.note(f"task: grasp {obj}, place it on {sup}")

    # world for the planner: the cell's regions + the object ids just seen, marked
    # STALE (scan_age null) so every plan must still begin with a fresh scan()
    world = json.loads((ROOT / "config" / "world_conveyor.json").read_text())
    world["objects"] = {}
    for k, v in perc.segments.items():
        oid = sp.labeller(k, None)
        if oid in all_ids:
            world["objects"][oid] = {"label": oid, "xyz": v["xyz"], "top_z": v.get("top_z"),
                                     "graspable": oid in graspable}
    world["scan_age_s"] = None
    world_path = out / "world.json"
    world_path.write_text(json.dumps(world, indent=1))

    # ---- A5 plans
    s.log("\n[A5] planning")
    env = dict(os.environ)
    if args.llm == "deepseek":
        keyfile = os.path.expanduser(os.environ.get("OPENARM_LLM_API_KEY_FILE", "~/Documents/deepseek-apikey.txt"))
        if os.path.isfile(keyfile):
            env["OPENARM_LLM_PROVIDER"] = "deepseek"
            env.setdefault("OPENARM_LLM_API_KEY_FILE", keyfile)
            s.note(f"planner: DeepSeek ({env.get('OPENARM_LLM_MODEL', 'deepseek-chat')}), key read from {keyfile} "
                   "at request time (never logged)")
        else:
            s.note(f"planner: DeepSeek key file {keyfile} not found -> built-in plans")
            args.llm = "none"
    elif args.llm == "local":
        env.update(detect_llm(s))
    else:
        s.note("planner: built-in validated plans")
    instructions = [HOME, args.instruction]
    fb = out / "fallback_plans.json"
    fbp = fallback_plans(args.instruction, graspable, all_ids)
    if target:
        oid = sp.labeller(str(target["segment"]), None)
        fbp[args.instruction] = [{"plan": [{"skill": "scan", "args": {}},
                                           {"skill": "grasp", "args": {"object": oid}},
                                           {"skill": "lift", "args": {"dz": 0.06}}],
                                  "reason": "Studio confirmed target"}]
    fb.write_text(json.dumps(fbp, indent=1))
    use_fallback = {}
    for ins in instructions:
        if args.llm == "none":
            if ins not in fbp:
                s.note(f"STOP: no built-in plan for {ins!r}; rerun with --llm")
                s.write_summary("stopped: planning")
                return 6
            use_fallback[ins] = True
            rc = s.run([py, "scripts/run_instruction.py", ins, "--prompt", args.prompt, "--world", str(world_path),
                        *run_table_args,
                        "--proposals", str(fb)], env=env, timeout=120)
            if rc != 0:
                s.note(f"STOP: the built-in plan for {ins!r} did not validate")
                s.write_summary("stopped: planning")
                return 6
            s.note(f"plan for {ins!r}: built-in plan validated")
            continue
        rc = s.run([py, "scripts/run_instruction.py", ins, "--prompt", args.prompt, "--world", str(world_path),
                    *run_table_args],
                   env=env, timeout=240)
        if args.llm == "local":
            free_gpu_from_ollama(s)
        if rc != 0:
            if ins in fbp:
                use_fallback[ins] = True
                s.note(f"plan for {ins!r}: LLM gave no valid plan -> built-in plan")
            else:
                s.note(f"STOP: no valid plan for {ins!r} and no built-in plan for it")
                s.write_summary("stopped: planning")
                return 6
        else:
            s.note(f"plan for {ins!r}: LLM plan validated")

    if args.dry_run:
        dry_run_plan(s, args, out, run_dir, world_path, fb)
        s.note("dry run: no motion")
        s.write_summary("dry run complete")
        s.log(f"\nsummary: {out / 'summary.md'}")
        return 0

    # ---- B motion
    s.log("\n" + "=" * 70)
    s.log("PHASE B: the LEFT arm will now move on its own, at speed "
          f"{args.speed}, through: {instructions}")
    if args.stop_at:
        s.log(f"It stops at the {args.stop_at} of the second one and holds there: no descent, no gripper command.")
    s.log("E-stop in hand. Ctrl-C stops. Type GO and press Enter to start.")
    try:
        if input("> ").strip().upper() != "GO":
            s.note("operator did not type GO: no motion")
            s.write_summary("stopped before motion")
            return 0
    except (EOFError, KeyboardInterrupt):
        s.write_summary("stopped before motion")
        return 0
    for ins in instructions:
        cmd = [py, "scripts/run_instruction.py", ins, "--execute", "--arm", "left", *run_table_args,
               "--speed", str(args.speed), "--yes-to-all", "--jetson", args.jetson, "--prompt", args.prompt,
               "--world", str(world_path)]
        if target and ins != HOME:
            cmd += ["--confirmed-target", json.dumps(target)]
        if use_fallback.get(ins):
            cmd += ["--proposals", str(fb)]
        if args.allow_side_swing:
            cmd += ["--allow-side-swing"]
        staged = bool(args.stop_at) and ins != HOME
        stop_report = out / "stop_report.json"
        if staged:
            cmd += ["--stop-at", args.stop_at, "--stop-report", str(stop_report)]
        run_env = dict(env)
        held_path = out / "held_record.json"
        if target and ins != HOME:
            # The pickup script writes the envelope of the executed grasp here. Studio accepts it
            # only with the confirmed target token; no dry-run geometry is reused.
            try:
                held_path.unlink()
            except FileNotFoundError:
                pass
            run_env["OPENARM_HELD_RECORD"] = str(held_path)
        rc = s.run(cmd, env=run_env)
        if staged:
            return finish_staged(s, args.stop_at, rc, stop_report, out)
        if rc != 0:
            s.log(f"\n{RAISED_ARM_WARNING_TEXT()}")
            s.note(f"STOP: {ins!r} did not succeed (exit {rc}); see outputs/instruction_runs/ (newest)")
            s.write_summary(f"stopped during {ins!r}")
            return 7
        if target and ins != HOME:
            try:
                from pipeline.pick_target import valid_held
                rec = json.loads(held_path.read_text())
                if valid_held(rec, target, target["name"]):
                    s.log("STUDIO_HELD " + json.dumps(rec, allow_nan=False))
                else:
                    s.note("STUDIO_HELD missing or not bound to the confirmed object: weighing after pickup will refuse")
            except (OSError, ValueError, KeyError) as exc:
                s.note(f"STUDIO_HELD missing ({exc}): weighing after pickup will refuse")
        s.note(f"done: {ins!r}")
    s.write_summary("all instructions completed")
    s.log(f"\nsummary: {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nstopped (Ctrl-C). If a trajectory is still running: bash scripts/stop.sh")
        raise SystemExit(130)
