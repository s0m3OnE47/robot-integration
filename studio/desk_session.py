"""One-time, camera-only desk initialisation: 946 -> 846 (measured twice) -> 946 mm on the desk display.

The operator moves the standing desk; this module only reads the published camera files and the
Jetson's camera controls. It has no ROS, robot, desk or service code.

A saved profile is HISTORICAL evidence that the camera measured this desk's normal and low heights
correctly in one uninterrupted session. It says nothing about where the desk is now, proves no
clearance, and releases no Stop, latch, GO or pickup lock. Live checks must still run.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import secrets
import stat
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from pipeline import scene_guard
from pipeline.desk_verification import (DeskError, Session, gate_frames, report_digest, summarize,
                                        verify_session)
from scripts import verify_desk

NORMAL_DISPLAY_MM = 946.0
LOW_DISPLAY_MM = 846.0
HEIGHTS = (NORMAL_DISPLAY_MM, LOW_DISPLAY_MM, LOW_DISPLAY_MM, NORMAL_DISPLAY_MM)   # one report each
XY_MM = (450.0, 0.0)
SCHEMA = 1
KIND = "openarm-desk-initialisation"
PROFILE = "profile.json"
MAX_BYTES = 4_000_000
STEP_TIMEOUT_S = 600.0          # the operator has this long to move the desk and press again
LOW_GAP_S = 60.0                # the second low batch follows the first without another desk move
PREVIEW_GAP_S = 5.0             # a longer silence means that the camera stopped or restarted
POLL_S = 0.5
CONTROLS = {"exposure", "brightness", "gain", "contrast"}


def _live() -> Path:
    return Path(os.environ.get("OPENARM_STUDIO_LIVE", "/dev/shm/openarm_studio"))


def default_root() -> Path:
    if os.environ.get("OPENARM_DESK_STATE"):
        return Path(os.environ["OPENARM_DESK_STATE"])
    state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(state) / "openarm-studio" / "desk"


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not allowed")


def _need(ok: Any, why: str) -> None:
    if not ok:
        raise DeskError(why)


def _valid_controls(c: Any) -> bool:
    return (isinstance(c, dict) and set(c) == CONTROLS and all(type(v) is int for v in c.values())
            and c["exposure"] == 0)


def _check_reports(reports: List[Dict[str, Any]], expected: scene_guard.ExpectedCamera) -> Dict[str, Any]:
    """Re-gate complete evidence against the current camera and model. Stored verdicts are not used."""
    result = verify_session(reports, expected=expected)
    _need(result["passed"], "; ".join(result["reasons"][:3]))
    _need(tuple(r["height_mm"] for r in reports) == HEIGHTS, "Desk stops must be 946, 846, 846, 946 mm")
    _need(all(result["stops"][i]["valid_low_stop"] for i in (1, 2)), "Both low measurements must pass")

    controls = reports[0]["settings_shape_P1"][0]
    _need(_valid_controls(controls), "Camera controls are missing or not fixed")
    model_digest = verify_desk._transform_digest(expected.T_body_cam)
    times = []
    for r in reports:
        _, shape, p1 = r["settings_shape_P1"]
        _need(tuple(shape) == tuple(expected.shape)
              and np.max(np.abs(np.asarray(p1, float) - expected.P1)) <= scene_guard.P1_TOL,
              "Camera projection does not match the current calibration")
        _need(r["T_body_cam_sha256"] == model_digest and set(r["transforms"]) == {"stored"}
              and verify_desk._transform_digest(r["transforms"]["stored"]) == model_digest,
              "Camera pose does not match the current model")
        _need([float(v) for v in r["xy_mm"]] == list(XY_MM) and r["candidate_used"] is False,
              "Wrong measurement patch or an experimental camera pose")
        for f in r["frames"]:
            _need(f["source"] == scene_guard.SOURCE_ID and f["controls"] == controls
                  and f["camera_calibration_sha256"] == expected.calib_sha256
                  and f["camera_model_sha256"] == expected.model_sha256, "Frame identity does not match")
            age = f["written_ns"] / 1e9 - f["frame_ts"]
            _need(-.05 <= age <= scene_guard.MAX_FRAME_AGE_S, "A frame was stale when it was published")
        times.append((r["frames"][0]["frame_ts"], r["frames"][-1]["frame_ts"]))
    gaps = [b[0] - a[1] for a, b in zip(times, times[1:])]
    _need(gaps[1] <= LOW_GAP_S, "The two low measurements are too far apart")
    _need(max(gaps) <= STEP_TIMEOUT_S + LOW_GAP_S, "The desk session was interrupted")

    batches = [[f["stored"] for f in r["frames"]] for r in reports]
    normal = gate_frames(batches[0])
    first = gate_frames(batches[1], normal)
    gate_frames(batches[2], normal, first)
    # All ten low frames: a wider observed radius makes the later live window narrower, never wider.
    low = summarize(batches[1] + batches[2], LOW_DISPLAY_MM - NORMAL_DISPLAY_MM, normal)
    return dict(session_id=reports[0]["session_id"], normal_display_mm=NORMAL_DISPLAY_MM,
                low_display_mm=LOW_DISPLAY_MM, normal=normal, low=low, controls=dict(controls),
                calibration_sha256=expected.calib_sha256, model_sha256=expected.model_sha256,
                live_clearance=False, releases_interlocks=False)


def _check_payload(payload: Any, expected: scene_guard.ExpectedCamera) -> Dict[str, Any]:
    try:
        _need(isinstance(payload, dict) and set(payload) == {"schema", "kind", "created_ns", "reports", "sha256"}
              and payload["schema"] == SCHEMA and payload["kind"] == KIND, "Unknown desk profile format")
        body = {k: v for k, v in payload.items() if k != "sha256"}
        _need(report_digest(body) == payload["sha256"], "The desk profile was changed or damaged")
        _need(type(payload["created_ns"]) is int, "Desk profile has no creation time")
        # No age limit: the setup is done once. A date in the future means a wrong clock or an edited file.
        _need(payload["created_ns"] <= time.time_ns(), "The desk profile is dated in the future. Check the clock")
        return dict(_check_reports(payload["reports"], expected), created_ns=payload["created_ns"])
    except DeskError:
        raise
    except Exception as exc:  # noqa: BLE001 - malformed evidence is a refusal
        raise DeskError(f"The desk profile is incomplete: {type(exc).__name__}") from exc


def _read_payload(path: Path) -> Any:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError as exc:
        raise DeskError("The desk is not initialised") from exc
    except OSError as exc:
        raise DeskError(f"Cannot read the desk profile: {exc.strerror}") from exc
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        _need(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o022,
              "The desk profile file has unsafe ownership or permissions")
        raw = f.read(MAX_BYTES + 1)
    _need(len(raw) <= MAX_BYTES, "The desk profile is too large")
    try:
        return json.loads(raw, parse_constant=_no_constant)
    except (ValueError, RecursionError) as exc:
        raise DeskError("The desk profile was changed or damaged") from exc


class _Run:
    """One session. Never reused: a late result belongs to an object nobody looks at any more."""

    def __init__(self, expected: scene_guard.ExpectedCamera, lock_fd: int) -> None:
        self.expected = expected
        self.id = time.strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(4)
        self.session = Session(expected=expected)
        self.reports: List[Dict[str, Any]] = []
        self.ended = threading.Event()
        self.lock_fd = lock_fd
        self.waiting_since = time.monotonic()


class DeskSession:
    """Thread-safe owner of one desk initialisation at a time. The constructor does no I/O."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root is not None else default_root()
        self._lock = threading.RLock()
        self._run: Optional[_Run] = None
        self._state = "idle"
        self._message = ""
        self._error: Optional[str] = None
        self._shown = (0.0, False, None)            # display cache only: time, initialised, reason

    # -------------------------------------------------------------- public

    def start(self) -> Dict[str, Any]:
        with self._lock:
            _need(self._run is None, "Desk initialisation is already running")
            self._preview_alive()
            expected = self._expected()
            root = self._folder()
            fd = os.open(root / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise DeskError("Another Studio is initialising the desk") from exc
                for old in root.glob(".profile-*.tmp"):     # left by a crash; never read
                    old.unlink()
                run = _Run(expected, fd)
            except BaseException:
                os.close(fd)
                raise
            self._run, self._state, self._error = run, "waiting", None
            self._message = "Set the desk display to 946 mm. Measure when the desk is still"
            threading.Thread(target=self._watch, args=(run,), daemon=True, name="desk-session").start()
            return self.status()

    def capture(self, height_mm: float) -> Dict[str, Any]:
        """Measure one stop. Blocks for up to 45 s per batch; the low stop takes two batches."""
        with self._lock:
            run = self._run
            _need(run is not None, "Start the desk initialisation first")
            _need(self._state == "waiting", "A desk measurement is already running")
            want = HEIGHTS[len(run.reports)]
            _need(type(height_mm) in (int, float) and math.isfinite(height_mm) and height_mm == want,
                  f"Set the desk display to {want:.0f} mm first")
            self._state = "capturing"
            self._message = f"Measuring at {want:.0f} mm. Keep the desk still and the view clear"
        try:
            if not run.reports:
                with self._lock:
                    self._current(run)
                    self._retire()                  # an unfinished re-test must not leave the old result in use
            for _ in range(2 if want == LOW_DISPLAY_MM else 1):
                report = self._batch(run, want)
                with self._lock:
                    self._current(run)
                    run.reports.append(report)
            with self._lock:
                self._current(run)
                if len(run.reports) == len(HEIGHTS):
                    self._save(run)
                    self._end(run, "verified", "Desk initialised at 946 and 846 mm")
                else:
                    run.waiting_since = time.monotonic()
                    self._state = "waiting"
                    self._message = (f"Set the desk display to {HEIGHTS[len(run.reports)]:.0f} mm. "
                                     "Measure when the desk is still")
                return self.status()
        except BaseException as exc:
            error = exc if isinstance(exc, DeskError) else DeskError(str(exc) or type(exc).__name__)
            with self._lock:
                if self._run is run:
                    self._end(run, "failed", "Desk initialisation failed. Start again at 946 mm", str(error))
            if error is exc or not isinstance(exc, Exception):
                raise
            raise error from exc

    def cancel(self) -> Dict[str, Any]:
        with self._lock:
            if self._run is not None:
                self._end(self._run, "cancelled", "Desk initialisation cancelled. Nothing was saved")
            return self.status()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            run = self._run
            done = len(run.reports) if run else 0
            if run is None:
                at, ok, why = self._shown
                if not at or time.monotonic() - at > 2.0:
                    try:
                        self.verified_profile()
                        ok, why = True, None
                    except DeskError as exc:
                        ok, why = False, str(exc)
                    self._shown = (time.monotonic(), ok, why)
            else:
                ok, why = False, "Desk initialisation is running"
            return dict(state=self._state, active=run is not None, message=self._message, error=self._error,
                        next_height_mm=int(HEIGHTS[done]) if run else None,
                        step=done + 1 if run else (len(HEIGHTS) if self._state == "verified" else 1),
                        steps=len(HEIGHTS), initialised=ok, profile_error=why)

    def verified_profile(self, controls: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        """The saved result, checked again from its evidence and the current model, or DeskError."""
        with self._lock:
            _need(self._run is None, "Desk initialisation is running")
            profile = _check_payload(_read_payload(self._path()), self._expected())
        _need(controls is None or controls == profile["controls"],
              "Camera settings changed since the desk was initialised")
        return profile

    # -------------------------------------------------------------- one session

    def _current(self, run: _Run) -> None:
        _need(self._run is run and not run.ended.is_set(), "Desk initialisation ended. This result was discarded")

    def _end(self, run: _Run, state: str, message: str, error: Optional[str] = None) -> None:
        run.ended.set()
        os.close(run.lock_fd)
        self._run, self._state, self._message, self._error = None, state, message, error
        self._shown = (0.0, False, None)

    def _batch(self, run: _Run, height: float) -> Dict[str, Any]:
        def same_model() -> None:
            now = self._expected()
            _need(now.model_sha256 == run.expected.model_sha256 and now.calib_sha256 == run.expected.calib_sha256,
                  "Camera calibration or model changed during the session")

        def tick() -> None:
            _need(not run.ended.is_set(), "Desk initialisation ended. This result was discarded")
            (_live() / "want_depth").touch()        # ask the running camera worker for depth, as the 3D view does

        same_model()
        transforms = {"stored": run.expected.T_body_cam}
        frames = verify_desk.capture(run.session, transforms, XY_MM, tick)
        same_model()
        report = verify_desk.stop_report(run.session, run.id, height, run.reports, frames, transforms, XY_MM)
        report = json.loads(json.dumps(report, allow_nan=False))    # exactly what is saved is what is checked
        # Refuse a bad stop now, before the operator moves the desk again.
        batches = [[f["stored"] for f in r["frames"]] for r in (*run.reports, report)]
        normal = gate_frames(batches[0])
        if height == LOW_DISPLAY_MM:
            first = gate_frames(batches[1], normal)
            if len(batches) == 3:
                gate_frames(batches[2], normal, first)
        return report

    def _watch(self, run: _Run) -> None:
        """End the session when the camera goes quiet or the operator walks away."""
        while not run.ended.wait(POLL_S):
            with self._lock:
                if self._run is not run:
                    return
                try:
                    self._preview_alive()
                    _need(self._state != "waiting" or time.monotonic() - run.waiting_since <= STEP_TIMEOUT_S,
                          "The desk session took too long")
                except DeskError as exc:
                    self._end(run, "failed", "Desk initialisation was interrupted. Start again at 946 mm", str(exc))
                    return

    @staticmethod
    def _preview_alive() -> None:
        try:
            age = time.time() - (_live() / "info.json").stat().st_mtime
        except OSError as exc:
            raise DeskError("The live camera is not running") from exc
        _need(-.5 <= age <= PREVIEW_GAP_S, "The live camera stopped")

    @staticmethod
    def _expected() -> scene_guard.ExpectedCamera:
        try:
            return scene_guard.load_expected_camera()
        except Exception as exc:  # noqa: BLE001 - an unusable model is a refusal
            raise DeskError(f"Camera model is not usable: {exc}") from exc

    # -------------------------------------------------------------- storage

    def _path(self) -> Path:
        root = self.root.expanduser().resolve()
        for volatile in (_live().resolve(), Path("/dev/shm"), Path("/run")):
            _need(root != volatile and volatile not in root.parents, "Desk profile folder must survive a restart")
        _need(not any((p / ".git").exists() for p in (root, *root.parents)),
              "Desk profile folder must be outside the code checkout")
        return root / PROFILE

    def _folder(self) -> Path:
        root = self._path().parent
        try:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            raise DeskError(f"Cannot use the desk profile folder: {exc.strerror}") from exc
        return root

    def _retire(self) -> None:
        path = self._path()
        try:
            os.replace(path, path.with_name(f"retired-{time.time_ns()}.json"))
        except FileNotFoundError:
            return
        _sync_dir(path.parent)

    def _save(self, run: _Run) -> None:
        body = dict(schema=SCHEMA, kind=KIND, created_ns=time.time_ns(), reports=run.reports)
        payload = dict(body, sha256=report_digest(body))
        path = self._path()
        tmp = path.with_name(f".profile-{run.id}.tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(payload, f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            _check_payload(_read_payload(tmp), self._expected())    # what the disk holds, before it counts
            os.replace(tmp, path)
            try:
                _sync_dir(path.parent)
            except OSError:
                path.unlink(missing_ok=True)
                raise
        finally:
            tmp.unlink(missing_ok=True)
