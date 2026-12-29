"""Studio engine: runs every stage of the pick pipeline and keeps its numbers for the UI.

Planning and simulation only: no CAN, no controller, no trajectory sender. Each stage calls the same module the
robot pipeline uses, nothing is re-implemented. The supervised real pickup is separate, in ``real_pick.py``.
"""
from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from studio import power_off
from studio.desk import BUSY as DESK_BUSY, DeskControl
from studio.real_pick import AIR_MODES, POWER_OFF, RealPick, dry_run_ok, hardware
from studio.robot import Robot

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

RUNS = ROOT / "outputs" / "grasp_runs"
LIVE = Path(os.environ.get("OPENARM_STUDIO_LIVE", "/dev/shm/openarm_studio"))
# What the camera worker and the live view write there. The same folder keeps the unconfirmed-Stop record and other
# state, so a camera restart removes these names only.
CAMERA_FILES = ("left.jpg", "right.jpg", "depth.jpg", "info.json", "scene.npz", "want_depth")
LOGS = ROOT / "outputs" / "studio"
SEG_PY = ROOT / "Grounded-SAM-2" / ".venv" / "bin" / "python"
RECORDED = "20261127_191300"
JETSON = os.environ.get("OPENARM_JETSON", "192.168.50.168")
ARM = "left"
SPEED = 0.05                # the robot's own velocity / acceleration scale for a first pick
FINGER_OPEN = 0.044
MAX_ATTEMPTS = 5

STAGES = [
    # id, title, algorithm, what it does
    ("capture", "Stereo capture", "OpenCV stereoRectify", "Left and right frames, rectified on the Jetson"),
    ("detect", "Object detection", "SAM 3.1", "Text prompt to boxes with confidence"),
    ("segment", "Segmentation", "SAM 3.1", "Pixel mask of each object"),
    ("depth", "Stereo depth", "Fast-FoundationStereo", "Disparity to metric depth for every pixel"),
    ("table", "Table plane", "Robust plane fit", "Table height measured from the burst"),
    ("coords", "3D coordinates", "Hand-eye transform", "Pixel to camera to robot body frame"),
    ("grasps", "Grasp estimation", "GraspGen-X", "Ranked 6-DoF gripper poses on the object"),
    ("plan", "Motion planning", "cuRobo", "Approach, grasp, lift and return, with safety guards"),
    ("moveit", "Second check", "MoveIt 2", "Collision check of every waypoint, plus an OMPL plan"),
    ("dryrun", "Dry run", "Forward kinematics", "Simulated playback, nothing sent to the arm"),
]


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


# --------------------------------------------------------------------------- geometry
def pixel_chain(depth: np.ndarray, P1: np.ndarray, T_body_cam: np.ndarray, u: int, v: int,
                table_z: Optional[float] = None) -> Dict[str, Any]:
    """One pixel through the whole chain: Z, camera XYZ, body XYZ (metres)."""
    h, w = depth.shape
    u, v = int(u), int(v)
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError(f"pixel ({u}, {v}) is outside the {w}x{h} image")
    win = depth[max(0, v - 1):v + 2, max(0, u - 1):u + 2]
    ok = win[np.isfinite(win) & (win > 0.05) & (win < 5.0)]
    if not len(ok):
        return {"u": u, "v": v, "valid": False}
    z = float(np.median(ok))
    fx, fy, cx, cy = P1[0, 0], P1[1, 1], P1[0, 2], P1[1, 2]
    cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
    body = (T_body_cam @ np.append(cam, 1.0))[:3]
    out = {"u": u, "v": v, "valid": True, "z_m": z, "cam": cam.tolist(), "body": body.tolist()}
    if table_z is not None:
        out["above_table_mm"] = float((body[2] - table_z) * 1e3)
    return out


def densify(q: np.ndarray, duration: float, step: float = 0.02) -> List[Dict[str, Any]]:
    """Joint path to closely spaced (time fraction, q) samples for smooth playback."""
    q = np.asarray(q, dtype=np.float64)
    if len(q) == 1:
        return [{"t": 0.0, "q": q[0]}]
    out = []
    dt = duration / (len(q) - 1)
    for i in range(len(q) - 1):
        n = max(1, int(np.ceil(np.abs(q[i + 1] - q[i]).max() / step)))
        for k in range(n):
            a = k / n
            out.append({"t": (i + a) * dt, "q": q[i] * (1 - a) + q[i + 1] * a})
    out.append({"t": float(duration), "q": q[-1]})
    return out


# --------------------------------------------------------------------------- child processes
class Child:
    def __init__(self, name: str, cmd: List[str], **kw: Any) -> None:
        LOGS.mkdir(parents=True, exist_ok=True)
        self.name, self.log = name, LOGS / f"{name}.log"
        self._fh = open(self.log, "w")
        kw.setdefault("stdout", self._fh)
        self.p = subprocess.Popen(cmd, cwd=ROOT, stderr=self._fh, start_new_session=True, **kw)

    def alive(self) -> bool:
        return self.p.poll() is None

    def stop(self) -> None:
        import signal

        for sig, wait in ((signal.SIGINT, 8), (signal.SIGTERM, 4), (signal.SIGKILL, 2)):
            if not self.alive():
                break
            try:
                os.killpg(self.p.pid, sig)
                self.p.wait(wait)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        self._fh.close()


class MoveIt:
    """move_group plus the JSON-lines worker, both in the isolated ROS domain."""

    def __init__(self) -> None:
        z = str(ROOT / "studio" / "moveit.zsh")
        self.group = Child("move_group", [z])
        self.worker = Child("moveit_worker", [z, "worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.lock = threading.Lock()
        first = json.loads(self.worker.p.stdout.readline() or "{}")
        if not first.get("ok"):
            raise RuntimeError("move_group did not come up (outputs/studio/move_group.log)")

    def call(self, **req: Any) -> Dict[str, Any]:
        with self.lock:
            self.worker.p.stdin.write(json.dumps(jsonable(req)) + "\n")
            self.worker.p.stdin.flush()
            line = self.worker.p.stdout.readline()
        if not line:
            raise RuntimeError("the MoveIt worker stopped (outputs/studio/moveit_worker.log)")
        r = json.loads(line)
        if r.get("error"):
            raise RuntimeError(r["error"])
        return r

    def stop(self) -> None:
        self.worker.stop()
        self.group.stop()


# --------------------------------------------------------------------------- engine
class Engine:
    desk_only = False

    def __init__(self) -> None:
        from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
        from pipeline.obstacles import load_T_body_cam
        from pipeline.unfold import DEFAULT_HOME_XYZ, home_joints
        from pipeline.zero_guide import hanging

        self.lock = threading.RLock()
        self.jobs: "queue.Queue[Any]" = queue.Queue()
        self.models = {a: ChainModel(BIMANUAL_URDF, arm=a) for a in ("left", "right")}
        self.gravity = {a: GravityModel(model=m) for a, m in self.models.items()}
        x, y, z = DEFAULT_HOME_XYZ
        self.home = {"left": np.asarray(home_joints(self.models["left"], (x, y, z)), float),
                     # the right arm does not take part: it hangs, which also keeps the weight at the back
                     "right": np.asarray(hanging(self.models["right"]), float)}
        self.T_body_cam = np.asarray(load_T_body_cam(None), float).reshape(4, 4)
        self.session: Any = None
        self.moveit: Optional[MoveIt] = None
        self.camera: Optional[Child] = None
        self.services = {k: {"state": "off", "note": ""} for k in ("camera", "planner", "moveit")}
        self.run: Dict[str, Any] = {}
        self.run_dir: Optional[Path] = None
        self.depth: Optional[np.ndarray] = None
        self.params: Dict[str, Any] = {}
        self.table_z: Optional[float] = None
        self.traj: Dict[str, Any] = {}
        self.busy = False
        self.version = 0
        self.real = RealPick(self.log, self._bump)
        self.robot = Robot(self.log, self._bump)
        self.desk = DeskControl(self)
        self._reset("none", "")
        self._load_params(RUNS / RECORDED)                  # calibration only: no old scene is shown at start

    def settled(self, arm: str, q: Any) -> np.ndarray:
        """Where the arm really comes to rest for a commanded ``q``: gravity pulls it below the command.

        Planned joints are droop-compensated commands, so this pose, not the command, is on the grasp."""
        q = np.asarray(q, float)
        return q - np.asarray(self.gravity[arm].predict(q).dq, float)

    # -- state -----------------------------------------------------------------
    def _bump(self) -> None:
        self.version += 1

    def _reset(self, source: str, prompt: str) -> None:
        with self.lock:
            self.run = {"source": source, "prompt": prompt, "id": None, "started": time.time(), "finished": None,
                        "log": [], "stages": {s[0]: {"id": s[0], "title": s[1], "algorithm": s[2], "about": s[3],
                                                     "status": "waiting", "ms": None, "data": {}} for s in STAGES}}
            self.traj = {}
            self.run_dir = self.depth = None                # never show an old capture under a new run
            self._bump()

    def service(self, name: str, state: str, note: str = "") -> None:
        with self.lock:
            self.services[name] = {"state": state, "note": note}
            self._bump()

    def stage(self, sid: str, status: str, ms: Optional[float] = None, **data: Any) -> None:
        with self.lock:
            s = self.run["stages"][sid]
            s["status"] = status
            if status == "running" and self.real.active():
                self.real.say(f"Live dry run: {s['title'].lower()}. The arm is not moving")
            if ms is not None:
                s["ms"] = round(float(ms), 1)
            s["data"].update(jsonable(data))
            self._bump()

    def log(self, *a: Any) -> None:
        line = " ".join(str(v) for v in a).rstrip()
        print(line, flush=True)
        with self.lock:
            self.run["log"] = (self.run["log"] + [f"{time.strftime('%H:%M:%S')}  {line}"])[-400:]
            self._bump()

    def live_age(self) -> Optional[float]:
        try:
            return time.time() - (LIVE / "left.jpg").stat().st_mtime
        except OSError:
            return None

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            s = {"version": self.version, "busy": self.busy, "services": dict(self.services), "run": self.run,
                 "has_traj": bool(self.traj)}
            s = json.loads(json.dumps(jsonable(s)))
        s["live_age_s"] = self.live_age()
        s["desk_only"] = self.desk_only
        real = self.real
        s["real"] = {**real.state, "lines": real.state["lines"][-40:], "active": real.active(),
                     "requirements": real.requirements(self.run)}
        s["robot"] = self.robot.status()
        if hasattr(self, "desk"):
            s["desk"] = jsonable(self.desk.view())
        try:
            s["live"] = json.loads((LIVE / "info.json").read_text())
        except (OSError, ValueError):
            s["live"] = None
        s["place_hidden"] = real.place_hidden()             # asked last, so a start during this call counts
        if s["place_hidden"]:
            self._hide_place(s)
        return s

    @staticmethod
    def _hide_place(s: Dict[str, Any]) -> None:
        """Take out every result that shows where the camera saw an object, also of an older run."""
        s["run"] = {**{k: s["run"].get(k) for k in ("source", "prompt", "id", "started", "finished")}, "log": [],
                    "stages": {k: {**v, "data": {}} for k, v in s["run"]["stages"].items()}}
        s["has_traj"] = False
        s["real"]["lines"] = []
        try:
            (LIVE / "want_depth").touch()  # the 3D view is off, but the run's desk watch needs the depth
        except OSError:
            pass

    # -- services ----------------------------------------------------------------
    def start_services(self) -> None:
        """Start whatever is not running yet (also the retry after an error)."""
        down = {k for k, v in self.services.items() if v["state"] not in ("ready", "loading")}
        if self.desk_only:
            down &= {"camera"}
        for name in down:
            self.service(name, "loading", "starting")
        if "camera" in down:
            threading.Thread(target=self._start_camera, daemon=True).start()
        if "moveit" in down:
            threading.Thread(target=self._start_moveit, daemon=True).start()
        if "planner" in down:
            self.jobs.put(("planner", None))

    def _start_camera(self) -> None:
        self.service("camera", "loading", "SAM 3.1 and Fast-FoundationStereo (TensorRT)")
        try:
            if self.camera is not None:
                self.camera.stop()
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as so:
                try:
                    so.bind(("0.0.0.0", 5000))
                except OSError:
                    raise RuntimeError("another program is receiving the camera stream (UDP 5000)") from None
            self._ensure_stream()
            for name in CAMERA_FILES:                # an old picture must never look live
                for f in (LIVE / name, LIVE / f"{name}.tmp"):
                    f.unlink(missing_ok=True)
            self.camera = Child("camera", [str(SEG_PY), "-m", "studio.camera_worker", "--warmup", "remote control.",
                                           "--idle-min", "240"])
            t = time.time()
            while time.time() - t < 120:
                if not self.camera.alive():
                    raise RuntimeError("camera worker stopped (outputs/studio/camera.log)")
                if '"listening"' in self.camera.log.read_text(errors="replace"):
                    self.service("camera", "ready", "SAM 3.1 + Fast-FoundationStereo loaded")
                    return
                time.sleep(0.5)
            raise RuntimeError("camera worker did not become ready in 2 minutes")
        except Exception as e:  # noqa: BLE001
            self.service("camera", "error", str(e))

    def _ensure_stream(self) -> None:
        """Start the camera sender on the Jetson when no video arrives (after a reboot of either computer)."""
        from auto_session import _pc_ip_towards, _udp_video_arriving

        if _udp_video_arriving():
            return
        self.service("camera", "loading", "starting the camera on the Jetson")
        cmd = ("pkill -f '^python3 .*stream_to_pc.py'; sleep 1; cd ~/robot-integration && setsid nohup python3 "
               f"scripts/stream_to_pc.py --host {_pc_ip_towards(JETSON)} >/tmp/stream.log 2>&1 </dev/null &")
        try:
            subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", f"aniket@{JETSON}", cmd],
                           timeout=20, capture_output=True)
        except subprocess.TimeoutExpired:
            pass
        if not _udp_video_arriving(seconds=15.0):
            raise RuntimeError(f"no video from the Jetson ({JETSON}). Is it switched on?")

    def _start_moveit(self) -> None:
        self.service("moveit", "loading", "move_group, isolated ROS domain 43")
        try:
            self.moveit = MoveIt()
            self.service("moveit", "ready", "plan-only, no controllers")
        except Exception as e:  # noqa: BLE001
            self.service("moveit", "error", str(e))

    def _start_planner(self) -> None:
        if self.session is not None:
            return
        self.service("planner", "loading", "cuRobo and GraspGen-X (about a minute)")
        try:
            import pick_place_trials as T

            self.session = T.WarmSession(ARM, seeds=16)
            self.service("planner", "ready", "cuRobo + GraspGen-X loaded")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.service("planner", "error", f"{type(e).__name__}: {e}")

    def stop_services(self) -> None:
        if hasattr(self, "desk"):
            self.desk.cancel("The camera was switched off")
        for name in ("camera", "moveit"):
            c = getattr(self, name)
            if c is not None:
                c.stop()
                setattr(self, name, None)
            self.service(name, "off", "released")
        if self.session is not None:
            self.session.close()
            self.session = None
        self.service("planner", "off", "released")

    # -- worker loop (one thread owns the GPU planners) ----------------------------
    def loop(self) -> None:
        while True:
            kind, arg = self.jobs.get()
            try:
                self.busy = kind in ("run", "real")
                if kind == "planner":
                    self._start_planner()
                elif kind == "run":
                    self._run(**arg)
                elif kind == "real":                        # the robot scripts need the camera, GPU and MoveIt name
                    self._real(arg)
                elif kind == "release":
                    self.stop_services()
                elif kind == "start":
                    self.start_services()
                elif kind == "quit":
                    self.stop_services()
                    return
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.log(f"stopped: {type(e).__name__}: {e}")
                self._mark_failed(e)
            finally:
                self.busy = False
                if kind != "real":                          # GPU jobs do not make an old dry run fresh
                    self.run["finished"] = time.time() if kind == "run" else self.run["finished"]
                self._bump()

    def stop_robot(self) -> None:
        try:
            proved = self.robot.stop()
        except RuntimeError:                                # the page shows robot.note
            return
        # Ended software is no proof: an unconfirmed Stop stays open until a controller's own log
        # shows that this very shutdown sent the switch-off command to both arms.
        if proved is True and self.robot.status(True)["state"] == "off" and hasattr(self.real, "note_robot_off"):
            self.real.note_robot_off()

    def power_already_off(self, confirm: Any, since: Any) -> str:
        """Clear an open Stop when the arm power was cut by hand, so no controller can prove anything any more.

        Returns why not, or nothing. The motors are neither started nor asked; every doubt keeps the Stop open."""
        if not isinstance(confirm, dict) or set(confirm) != set(POWER_OFF) or any(v is not True for v in confirm.values()):
            return "Confirm both points: the arm power is off, and both arms hang empty"
        if not self.robot.lock.acquire(blocking=False):      # held until the end, so no start can slip in
            return "The robot software is starting or stopping. Wait until it is off"
        try:
            def doubt() -> str:
                if self.busy or not self.jobs.empty():
                    return "Studio is still working on a job. Wait until it is done"
                if self.robot.stopping or self.robot.status(True)["state"] != "off":
                    return "The robot software is not off. Use Stop robot"
                return self.real.not_recoverable(since)

            why = doubt() or power_off.look() or doubt() or self.real.note_power_off(since)
            if not why:
                self.robot.note = ""                         # it told the user to start the motors for a proof
        except Exception as e:  # noqa: BLE001 - any surprise keeps the Stop open
            why = f"The check failed ({type(e).__name__})"
        finally:
            self.robot.lock.release()
        self.log(f"[robot] arm power already off, confirmed by the operator: {why or 'open Stop cleared'}")
        return why

    def _mark_failed(self, e: Exception) -> None:
        with self.lock:
            for s in self.run["stages"].values():
                if s["status"] == "running":
                    s["status"] = "failed"
                    s["data"]["error"] = str(e)
                elif s["status"] == "waiting":
                    s["status"] = "skipped"

    def _real(self, mode: str) -> None:
        """The whole real pickup: robot software, elbow, live dry run, then the supervised script.
        Measuring the arm is the same without the dry run.

        Each step is skipped when it is already done. Nothing moves without a GO, and Stop works in every step."""
        real = self.real
        desk = getattr(self, "desk", None)
        try:
            if desk is not None and desk.active():
                raise RuntimeError(DESK_BUSY)
            if mode == "weigh":
                self.weight.run()
                return
            if mode in AIR_MODES:
                # No automatic activation, elbow bend, dry pickup or service restart.
                if self.services["camera"]["state"] != "ready":
                    raise RuntimeError("This needs the live Studio camera already running")
                if any(not row["ok"] for row in real.checks()):
                    raise RuntimeError("Both arms must already be held")
                if desk is not None and (why := desk.require()):
                    raise RuntimeError(why)
                real.run(mode)
                return
            if mode not in ("lower", "marker"):
                from pipeline.pickup_guard import require_pickup
                require_pickup("left")
            if mode != "lower":
                if self.robot.status(True)["state"] == "off":
                    real.say("Starting the robot software. The motors switch on and hold the arms where they are")
                    self.robot.start()
                if self.robot.status(True)["state"] == "starting":
                    real.say("Starting the robot software, up to 90 seconds")
                    self.robot.wait_ready(lambda: real.stopped)
                bad: Optional[str] = None
                for _ in range(20):                         # the motors start to answer a moment later
                    if real.stopped:
                        return
                    bad = next((x["fix"] for x in hardware() if not x["ok"]), None)
                    if bad is None:
                        break
                    time.sleep(0.5)
                if bad:
                    raise RuntimeError(bad.rstrip("."))
                if not real.bend():
                    return
                if mode != "marker" and not dry_run_ok(self.run, name=real.name)["ok"]:
                    self._live_dry_run()
            if real.stopped:
                return
            real.say("Freeing the camera and GPU")
            self.stop_services()
            real.run(mode)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.log(f"[real] {type(e).__name__}: {e}")
            real.fail(str(e))
        finally:
            # A finished or interrupted pickup leaves the hand possibly holding: persist the safe
            # recovery state, separate from the measured envelope used for weighing.
            if mode == "full" and callable(getattr(getattr(self, "weight", None), "note_real", None)):
                self.weight.note_real(mode)

    def _live_dry_run(self) -> None:
        real = self.real
        real.say("Loading the vision models and planners for the dry run, about a minute")
        self.start_services()
        while not self.jobs.empty():                        # start_services queues this for the loop, which is busy here
            self.jobs.get_nowait()
        self._start_planner()
        while any(v["state"] == "loading" for v in self.services.values()):
            if real.stopped:
                return
            time.sleep(0.3)
        bad = next((v["note"] for v in self.services.values() if v["state"] != "ready"), None)
        if real.stopped:
            return
        if bad:
            raise RuntimeError(f"The live dry run could not start: {bad}")
        try:
            self._run(prompt=f"{real.name}.", source="live")
        except Exception as e:  # noqa: BLE001
            self._mark_failed(e)
            raise RuntimeError(f"The live dry run failed: {e}") from e
        finally:
            self.run["finished"] = time.time()
        if not dry_run_ok(self.run, name=real.name)["ok"]:
            s = next((s["title"] for s in self.run["stages"].values() if s["status"] != "done"), "a stage")
            raise RuntimeError(f"The live dry run did not pass ({s})")

    # -- loading a capture ---------------------------------------------------------
    def load_run(self, run_dir: Path) -> None:
        from pipeline import calib

        depth, params = calib.load_capture_depth(run_dir)
        with self.lock:
            self.run_dir, self.depth, self.params = run_dir, depth, params
            self.run["id"] = run_dir.name
            self._bump()

    def _load_params(self, run_dir: Path) -> None:
        from pipeline import calib

        self.params = calib.load_capture_depth(run_dir)[1]

    def live_scene(self) -> Optional[Dict[str, np.ndarray]]:
        """Newest live depth with its own left image, or None. Asking for it keeps the camera worker computing."""
        try:
            (LIVE / "want_depth").touch()
            f = LIVE / "scene.npz"
            if time.time() - f.stat().st_mtime > 3.0:
                return None
            with np.load(f) as z:
                return {k: z[k] for k in ("depth", "bgr", "P1")}
        except (OSError, ValueError, KeyError):
            return None

    def P1(self) -> np.ndarray:
        return np.asarray(self.params["P1"], float).reshape(3, 4)

    def calibration(self) -> Dict[str, Any]:
        from pipeline.table_guard import StaticScene

        p, desk = self.params, StaticScene.load().table
        keys = ["K1", "D1", "K2", "D2", "R", "T", "E", "F", "R1", "R2", "P1", "P2", "Q", "left_rms", "right_rms", "stereo_rms",
                "baseline_measured_m", "baseline_expected_m", "num_pairs_used", "eye_width", "eye_height",
                "calib_image_width", "calib_image_height"]
        return jsonable({**{k: p[k] for k in keys if k in p}, "T_body_cam": self.T_body_cam,
                         "T_cam_body": np.linalg.inv(self.T_body_cam), "frames": ["openarm_body_link0", "left_camera"],
                         "desk": {"center": desk.center, "size": desk.size}})

    def pixel(self, u: int, v: int, live: bool = False) -> Dict[str, Any]:
        with self.lock:
            depth, z, P1 = self.depth, self.table_z, self.P1()
        if live:
            s = self.live_scene()
            depth, P1 = (s["depth"], s["P1"]) if s else (None, P1)
        if depth is None:
            raise ValueError("no depth for this image yet")
        return jsonable(pixel_chain(depth, P1, self.T_body_cam, u, v, z))

    def cloud(self, live: bool = False) -> bytes:
        """int32 n, int32 m, n*xyz float32, n*rgb uint8; the last m points are on the target object."""
        import cv2

        with self.lock:
            d, run, K = self.depth, self.run_dir, self.P1()
        if live:
            s = self.live_scene()
            if s is None:
                return np.zeros(2, "<i4").tobytes()
            d, K, run = s["depth"], s["P1"], None
            img = s["bgr"][:, :, ::-1]
        elif d is None or run is None:
            return np.zeros(2, "<i4").tobytes()
        else:
            img = cv2.cvtColor(cv2.imread(str(run / "left.png")), cv2.COLOR_BGR2RGB)
        ok = np.isfinite(d) & (d > 0.1) & (d < 1.6)
        gx, gy = np.abs(np.gradient(np.where(ok, d, 0.0), axis=1)), np.abs(np.gradient(np.where(ok, d, 0.0), axis=0))
        ok &= (np.maximum(gx, gy) < 0.02)                   # drop flying pixels at depth edges
        segf = run / "sam2" / "segmap.npy" if run else None
        seg = np.load(segf) == self.target_seg() if segf and segf.exists() else np.zeros(d.shape, bool)
        parts = []
        for m in (ok & ~seg, ok & seg):
            v, u = np.nonzero(m)
            z = d[v, u]
            cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
            parts.append((cam @ self.T_body_cam[:3, :3].T + self.T_body_cam[:3, 3], img[v, u]))
        xyz = np.concatenate([p[0] for p in parts]).astype("<f4")
        rgb = np.concatenate([p[1] for p in parts]).astype("u1")
        return np.array([len(xyz), len(parts[1][0])], "<i4").tobytes() + xyz.tobytes() + rgb.tobytes()

    def target_seg(self) -> int:
        return int(self.run["stages"]["detect"]["data"].get("target_seg") or 1)

    # -- the pipeline ----------------------------------------------------------------
    def _not_found(self) -> None:
        """The camera worked but the object is not there: keep the frame, fail only the detection."""
        d = LOGS / "last_frame"
        d.mkdir(parents=True, exist_ok=True)
        for n in ("left", "right"):
            (d / f"{n}.png").write_bytes((LIVE / f"{n}.jpg").read_bytes())     # browsers go by content
        with self.lock:
            self.run_dir = d
        self.stage("capture", "done", frames=1, size=[640, 400])
        for s in ("segment", "depth"):
            self.stage(s, "skipped")

    def _run(self, prompt: str, source: str) -> None:
        import run_instruction as RI

        import pick_place_trials as T
        from pipeline import perceive
        from pipeline import skills as S
        from pipeline.calib import get_rectified_K
        from pipeline.curobo_pick import Leg
        from pipeline.grasp_sampler import sample_mask
        from pipeline.perception_client import warm_capture_detail
        from pipeline.pickplace_perception import table_init

        self._reset(source, prompt)
        self.table_z = None
        t_all = time.perf_counter()

        # 1-4: capture, detection, segmentation, depth ------------------------------
        self.stage("capture", "running")
        if source == "live":
            if self.services["camera"]["state"] != "ready":
                raise RuntimeError("the camera service is not ready; use the recorded capture or wait")
            for s in ("detect", "segment", "depth"):
                self.stage(s, "running")
            t = time.perf_counter()
            try:
                r = warm_capture_detail(prompt, n=5, seg_once=True)
            except LookupError:
                self._not_found()
                raise LookupError(f"no '{prompt.strip(' .')}' in the camera image") from None
            burst_ms = (time.perf_counter() - t) * 1e3
            dirs = [Path(d) for d in r["run_dirs"]]
        else:
            dirs, burst_ms = [RUNS / RECORDED], None
        run_dir = dirs[0]                                   # this frame's mask was segmented, not reused
        for _ in range(40):                                 # previews are written just after the capture
            if (run_dir / "sam2" / "masks_overlay.png").exists() and (run_dir / "ffs" / "depth.png").exists() \
                    and (run_dir / "sam2" / "segmap.npy").exists():
                break
            time.sleep(0.1)
        time.sleep(0.15)
        self.load_run(run_dir)
        meta = json.loads((run_dir / "meta.json").read_text())
        tm = meta.get("timing_ms") or {}
        self.stage("capture", "done", burst_ms if burst_ms is not None else tm.get("total"), frames=len(dirs),
                   first_frame_ms=tm.get("total"), run_ids=[d.name for d in dirs], size=meta.get("eye_size"),
                   timestamp=meta.get("timestamp"))
        labels = meta["labels"]
        want = prompt.split(".")[0].strip().lower()
        target = next((i for i, l in enumerate(labels) if want and want in l.lower()), 0 if source == "live" else None)
        if source == "live":
            from pipeline.pick_target import matches
            found = matches(meta, want)
            target = found[0] if found else None
            if target is None:
                raise LookupError(f"No exact detection of {want}")
        if target is None:
            self.stage("detect", "running")
            raise LookupError(f"the recorded capture only has: {', '.join(labels)}")
        self.stage("detect", "done", tm.get("segment"), labels=labels, confidences=meta["confidences"],
                   boxes=meta["boxes_xyxy"], model=meta.get("seg_model"), runtime=meta.get("seg_runtime"),
                   detail=tm.get("segment_detail"), target=target, target_seg=target + 1)
        seg = np.load(run_dir / "sam2" / "segmap.npy")
        mask = seg == target + 1
        vv, uu = np.nonzero(mask)
        if not len(uu):
            raise RuntimeError("the target mask is empty")
        self.stage("segment", "done", tm.get("segment"), pixels=int(mask.sum()),
                   share_pct=100.0 * float(mask.mean()), instances=int(seg.max()),
                   shared_with="detection: SAM 3.1 returns the box and the mask from one pass")
        d = self.depth
        good = np.isfinite(d) & (d > 0.05) & (d < 5)
        f, B = float(self.P1()[0, 0]), float(meta["baseline_m"])
        zt = float(np.median(d[mask & good]))
        self.stage("depth", "done", tm.get("depth"), inference_ms=tm.get("depth_inference"), runtime=meta.get("depth_runtime"),
                   valid_pct=100.0 * float(good.mean()), object_z_m=zt, focal_px=f, baseline_m=B,
                   object_disparity_px=f * B / zt, mm_per_px=zt * zt / (f * B) * 1e3)

        # 5: table ---------------------------------------------------------------------
        self.stage("table", "running")
        t = time.perf_counter()
        ti = table_init(dirs if len(dirs) >= 3 else [run_dir] * 3)
        self.table_z = float(ti["top_z"]) if ti.get("ok") else None
        self.stage("table", "done" if ti["ok"] else "failed", (time.perf_counter() - t) * 1e3, reason=ti["reason"],
                   top_z=ti.get("top_z"), tilt_deg=ti.get("tilt_deg"), captures=len(dirs),
                   spread_mm=ti.get("spread_mm") if len(dirs) >= 3 else None, config_top_z=ti.get("config_top_z"))
        if not ti["ok"]:
            raise RuntimeError(f"table check refused: {ti['reason']}")

        # 6: coordinates -----------------------------------------------------------------
        t = time.perf_counter()
        ctr = np.array([np.median(uu), np.median(vv)])
        k = int(np.argmin((uu - ctr[0]) ** 2 + (vv - ctr[1]) ** 2))      # a pixel that is on the object
        chain = self.pixel(int(uu[k]), int(vv[k]))
        ok = mask & good
        v, u = np.nonzero(ok)
        K = np.asarray(get_rectified_K(self.params), float)
        cam = np.stack([(u - K[0, 2]) * d[ok] / K[0, 0], (v - K[1, 2]) * d[ok] / K[1, 1], d[ok]], 1)
        body = cam @ self.T_body_cam[:3, :3].T + self.T_body_cam[:3, 3]
        xy = body[:, :2] - np.median(body[:, :2], 0)
        w, V = np.linalg.eigh(np.cov(xy.T))
        ext = [float(np.subtract(*np.percentile(xy @ V[:, i], [98, 2]))) for i in (1, 0)]
        self.stage("coords", "done", (time.perf_counter() - t) * 1e3, chain=chain, points=len(body),
                   centre_body=np.median(body, 0), length_mm=ext[0] * 1e3, width_mm=ext[1] * 1e3,
                   yaw_deg=float(np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180))

        # 7: grasps -------------------------------------------------------------------------
        self.stage("grasps", "running")
        while self.session is None and self.services["planner"]["state"] in ("loading",):
            time.sleep(0.3)
        if self.session is None:
            raise RuntimeError("cuRobo / GraspGen-X are not loaded: " + self.services["planner"]["note"])
        cache: Dict[bytes, Any] = {}

        def sampler(depth, m, K_, T_, **kw):                # what the planner sees is what the UI shows
            key = np.packbits(np.asarray(m, bool)).tobytes()
            if key not in cache:
                cache[key] = sample_mask(depth, m, K_, T_, **kw)
            return list(cache[key])

        def show_grasps() -> None:
            t0 = time.perf_counter()
            cands = sampler(d, mask, K, self.T_body_cam)
            P = self.P1()[:, :3]
            rows = []
            for c in cands:
                Tc = np.asarray(c.T_cam, float)
                hw = 0.5 * float(c.width_m)
                pts = [Tc[:3, 3] + Tc[:3, 0] * s * hw - Tc[:3, 2] * b for s, b in ((-1, .05), (-1, 0), (1, 0), (1, .05))]
                px = [(P @ q)[:2] / (P @ q)[2] for q in pts]
                rows.append({"T": np.asarray(c.T_base, float).reshape(-1), "score": c.score, "width_mm": c.width_m * 1e3,
                             "source": c.reason, "px": px, "tilt_deg": float(np.degrees(np.arccos(np.clip(-c.T_base[2, 2], -1, 1))))})
            src = "analytic" if any("fallback" in c.reason for c in cands) else "GraspGen-X"
            self.stage("grasps", "done" if cands else "failed", (time.perf_counter() - t0) * 1e3, count=len(rows),
                       grasps=rows, sampler=src, best=max((r["score"] for r in rows), default=None))

        show_grasps()

        # 8: planning ---------------------------------------------------------------------------
        self.stage("plan", "running")
        scene = T.scene_with_top(self.table_z)
        ses, attempts, legs, real, ex, guard = self.session, [], {}, None, None, None
        orig, perceive.sample_mask = perceive.sample_mask, sampler
        t_plan = time.perf_counter()
        try:
            for n in range(MAX_ATTEMPTS):
                if n:                                       # GraspGen-X samples: a refusal gets fresh grasps
                    cache.clear()
                    show_grasps()
                t = time.perf_counter()
                live = T._StaticLive(scene)
                world = RI.world_from_capture(run_dir, scene)
                oid = next((o for o in world.objects if o.endswith(f"_{target + 1}")), None)
                if oid is None:
                    raise RuntimeError("the object is outside the pick workspace")
                a = SimpleNamespace(arm=ARM, no_droop=False, planner="curobo", speed=SPEED, prompt=prompt,
                                    jetson=None, allow_side_swing=False)
                real, ex, guard = RI.build_dry_backend(a, world, live, run_dir, self.log, reach_factory=ses.factory)
                ses.attach_pool(ex.gm)
                why, reached = "", False
                try:
                    real.grasp(oid)
                except S.StagedStop as s:
                    reached, why = bool(s.reached), str(s.reason)
                sel = ex.last_selection or {}
                attempts.append({"ok": reached, "reason": why, "ms": (time.perf_counter() - t) * 1e3,
                                 "tried": [{k: c.get(k) for k in ("key", "tcp_xyz", "width_mm", "plan_ms", "refused")}
                                           for c in sel.get("tried", [])]})
                self.stage("plan", "running", attempts=attempts, object=oid)
                if reached and ex.legs:
                    legs = dict(ex.legs)
                    break
                self.log(f"attempt {n + 1}: {why}")
        finally:
            perceive.sample_mask = orig
        if not legs:
            raise RuntimeError(f"no safe grasp in {len(attempts)} attempts (guards refused each one)")

        # return home, with the object in the gripper
        chosen = (ex.last_selection or {}).get("chosen") or {}
        r = ses.reach.normal
        q_up = np.asarray(legs["lift"].q[-1], float)
        note = None
        L, W = ext
        H = float(np.percentile(body[:, 2], 95) - self.table_z)
        if not np.isfinite([L, W, H]).all() or min(L, W, H) <= 0:
            raise RuntimeError("Could not measure the held object above the table")
        try:
            T_tcp = self.models[ARM].tcp_pose(self.settled(ARM, legs["grasp"].q[-1]))
            ctr3 = np.median(body, 0)
            ctr3[2] = self.table_z + H / 2
            T_obj = np.eye(4)
            axis = np.array([V[0, 1], V[1, 1], 0.0])
            T_obj[:3, 0], T_obj[:3, 2] = axis, [0, 0, 1]
            T_obj[:3, 1] = np.cross(T_obj[:3, 2], T_obj[:3, 0])
            T_obj[:3, 3] = ctr3
            relative = np.linalg.inv(T_tcp) @ T_obj
            self.run["held_geometry"] = {"size_m": [L, W, H], "centre_tcp_m": relative[:3, 3].tolist()}
            r.attach(q_up, (L, W, H), relative, finger_q=ses.finger_q)
            res = r.plan_cspace(q_up, self.home[ARM])
            if not res.get("success") or not res.get("traj"):
                raise RuntimeError(f"cuRobo: {res.get('status')}")
            leg = Leg("return", legs["lift"].joint_names, np.asarray(res["traj"]["q"], float), float(res["traj"]["dt"]))
            rep = guard("curobo_return", leg.as_trajectory())
            leg.guard = {"ok": True, "min_clearance_mm": round(float(rep.min_clearance_m) * 1e3, 1)}
            legs["return"] = leg
        except Exception as e:  # noqa: BLE001 - the pick itself is still a valid dry run
            note = f"return leg not shown: {e}"
            self.log(note)
        finally:
            r.detach()
        qg = np.asarray(legs["grasp"].q[-1], float)
        qs = self.settled(ARM, qg)
        sag = qg - qs
        T_cmd, T_set = self.models[ARM].tcp_pose(qg), self.models[ARM].tcp_pose(qs)
        rows = [{"name": n, "waypoints": len(l.q), "duration_s": l.duration_s(SPEED, SPEED), "guard": l.guard,
                 "q": np.asarray(l.q)} for n, l in legs.items()]
        self.stage("plan", "done", (time.perf_counter() - t_plan) * 1e3, attempts=attempts, legs=rows, note=note,
                   chosen={k: chosen.get(k) for k in ("key", "tcp_xyz", "width_mm", "plan_ms", "branch")},
                   select_ms=(ex.last_selection or {}).get("select_ms"), droop_deg=np.degrees(sag),
                   droop_mm=float(np.linalg.norm(T_cmd[:3, 3] - T_set[:3, 3]) * 1e3),
                   tool_error_mm=float(np.linalg.norm(T_set[:3, 3] - np.asarray(chosen["tcp_xyz"], float)) * 1e3)
                   if chosen.get("tcp_xyz") else None, speed=SPEED, arm=ARM)

        # 10 first in data: frames for playback, so the arm can move while MoveIt checks -------------
        self._playback(legs, ses.finger_q)

        # 9: MoveIt 2 -------------------------------------------------------------------------------------
        t0 = time.time()
        while self.services["moveit"]["state"] == "loading" and time.time() - t0 < 60:
            time.sleep(0.3)
        if self.moveit is None:
            self.stage("moveit", "skipped", error=self.services["moveit"]["note"] or "MoveIt is off")
        else:
            self.stage("moveit", "running")
            try:
                rep = self.moveit.call(
                    cmd="check", arm=ARM, home_left=self.home["left"], home_right=self.home["right"],
                    finger_open=FINGER_OPEN, table_top_z=self.table_z,
                    # the commanded path and the path the arm settles on, so both are collision-free
                    legs=[{"name": n, "q": [*np.asarray(l.q, float), *(self.models[ARM].link_joints(self.settled(ARM, q), fit) for q in l.q
                          for fit in (self.models[ARM].correction.fits if self.models[ARM].correction else (None,)))], "finger": ses.finger_q if n in ("lift", "return") else FINGER_OPEN}
                          for n, l in legs.items()])
                qa = np.asarray(legs["approach"].q, float)
                om = self.moveit.call(cmd="plan", arm=ARM, start=qa[0], goal=qa[-1])
                qo = np.asarray(om.pop("q"), float).reshape(-1, 7)
                path = lambda q: float(np.abs(np.diff(q, axis=0)).sum()) if len(q) > 1 else None  # noqa: E731
                bad = sum(l["invalid"] for l in rep["legs"])
                self.stage("moveit", "done" if not bad else "failed", rep["ms"] + om["ms"], check=rep, invalid=bad,
                           ompl={**om, "waypoints": len(qo), "path_rad": path(qo)},
                           curobo_path_rad=path(qa), curobo_plan_ms=chosen.get("plan_ms"),
                           ompl_tcp=[self.models[ARM].tcp_pose(self.settled(ARM, q))[:3, 3] for q in qo])
            except Exception as e:  # noqa: BLE001
                self.stage("moveit", "failed", error=f"{type(e).__name__}: {e}")
        total = (time.perf_counter() - t_all) * 1e3
        self.log(f"pipeline finished in {total / 1e3:.1f} s, no motion sent")
        self.run["total_ms"] = total

    # -- playback ---------------------------------------------------------------------------------
    def frames(self, q_left: np.ndarray, finger: float) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for arm, q, fg in (("left", q_left, finger), ("right", self.home["right"], 0.0)):
            m = self.models[arm]
            fk = m.fk(np.asarray(q, float))
            for side in ("left", "right"):
                name = f"openarm_{arm}_{side}_finger"
                T = fk[name].copy()
                T[:3, 3] += T[:3, :3] @ m.links[name].axis * fg
                fk[name] = T
            for name, T in fk.items():
                if arm == "left" and not name.startswith("openarm_right"):
                    out[name] = np.round(T[:3], 5).reshape(-1).tolist()
                elif arm == "right" and name.startswith("openarm_right"):
                    out[name] = np.round(T[:3], 5).reshape(-1).tolist()
        return out

    def _playback(self, legs: Dict[str, Any], finger_held: float) -> None:
        t = time.perf_counter()
        seq, clock, phases = [], 0.0, []
        for name, leg in legs.items():
            fg = finger_held if name in ("lift", "return") else FINGER_OPEN
            dur = leg.duration_s(SPEED, SPEED)
            for s in densify(leg.q, dur):
                seq.append((clock + s["t"], self.settled(ARM, s["q"]), fg, name in ("lift", "return")))
            phases.append({"name": name, "t0": clock, "t1": clock + dur})
            clock += dur
            if name == "grasp":                             # close the fingers on the object
                q_end = self.settled(ARM, leg.q[-1])
                for k in range(1, 11):
                    seq.append((clock + 0.1 * k, q_end, FINGER_OPEN + (finger_held - FINGER_OPEN) * k / 10, False))
                phases.append({"name": "close", "t0": clock, "t1": clock + 1.0})
                clock += 1.0
        moving = [n for n in self.frames(seq[0][1], FINGER_OPEN) if n.startswith("openarm_left") and n != "openarm_left_link0"]
        F, tcp = [], []
        for _, q, fg, _held in seq:
            fr = self.frames(q, fg)
            F.append([fr[n] for n in moving])
            tcp.append(fr["openarm_left_hand_tcp"])
        q_grasp = self.settled(ARM, legs["grasp"].q[-1])
        with self.lock:
            self.traj = jsonable({"t": [round(s[0], 4) for s in seq], "links": moving, "frames": F, "tcp": tcp,
                                  "held": [s[3] for s in seq], "finger": [s[2] for s in seq], "phases": phases,
                                  "q_deg": [np.round(np.degrees(s[1]), 2) for s in seq],
                                  "tcp_at_grasp": self.models[ARM].tcp_pose(q_grasp)[:3].reshape(-1), "duration_s": clock})
        self.stage("dryrun", "done", (time.perf_counter() - t) * 1e3, samples=len(seq), duration_s=clock, phases=phases,
                   motion_sent=False)
