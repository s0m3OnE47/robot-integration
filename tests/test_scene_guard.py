"""Camera/desk safety regressions: frame identity, calibration, scene parsing and worker hooks."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

from pipeline import calib, hand_correction as hc, scene_guard
from pipeline.obstacles import load_T_body_cam
from pipeline.scene_guard import CameraError, ExpectedCamera, SceneWatch, calibration_digest
from pipeline.table_guard import GuardError, StaticScene
from scripts import observe_in_air as worker, preflight
from scripts.check_air_approach import START
from studio import camera_worker


def live_params():
    raw = calib.load_yaml('pipeline/calib/stereo_params.yaml')
    return calib.scale_stereo_params(raw, 640, 400)


def live_depth(seq=0):
    v, u = np.indices((400, 640), dtype=np.float32)
    return (0.54 + 0.10 * u / 640.0 + 0.06 * v / 400.0 + seq * 0.002).astype(np.float32)


def live_desk_depth(height_mm, expected=None):
    """Synthetic camera depth for a flat body-frame desk at the given height."""
    expected = scene_guard.load_expected_camera() if expected is None else expected
    P, T = expected.P1, expected.T_body_cam
    R, c = T[:3, :3], T[:3, 3]
    v, u = np.indices(expected.shape)
    rays = np.stack([(u - P[0, 2]) / P[0, 0], (v - P[1, 2]) / P[1, 1],
                     np.ones_like(u, dtype=float)], axis=-1)
    t = (height_mm / 1000.0 - c[2]) / (rays @ R.T)[..., 2]
    return t.astype(np.float32)


def live_bgr(seq=0):
    v, u = np.indices((400, 640))
    return np.stack([(u + seq) % 256, (v + seq) % 256, ((u + v + seq) % 256)], axis=-1).astype(np.uint8)


def write_live_scene(path, expected, params, seq, ts, *, depth=None, bgr=None, p1=None,
                     p2=None, q=None, digest=None, source="studio.camera_worker", meta_drop=None):
    depth = live_depth(seq) if depth is None else depth
    bgr = live_bgr(seq) if bgr is None else bgr
    struct = NS(sequence=seq, timestamp=ts)
    if p1 is None and p2 is None and q is None:
        meta = scene_guard.scene_metadata(struct, params, depth.shape)
    else:
        p1 = expected.P1 if p1 is None else p1
        p2 = expected.P2 if p2 is None else p2
        q = expected.Q if q is None else q
        meta = dict(P1=p1, P2=p2, Q=q, frame_seq=seq, frame_ts=ts, source=source,
                    baseline_m=expected.baseline_m,
                    calib_sha256=calibration_digest(p1, p2, q, depth.shape, expected.baseline_m))
    if digest is not None:
        meta["calib_sha256"] = digest
    if meta_drop:
        meta.pop(meta_drop, None)
    p1_val = meta.pop("P1", expected.P1 if p1 is None else p1)
    np.savez(path, depth=depth, bgr=bgr, P1=p1_val, **meta)
    time.sleep(.004)
    return path


def valid_watch_file(tmp_path, expected, params, seq=1, now=None):
    path = tmp_path / "scene.npz"
    return write_live_scene(path, expected, params, seq, time.time() if now is None else now)


# ---------------------------------------------------------------- expected camera & calibration

def test_expected_camera_matches_scaled_calibration_and_model():
    expected = scene_guard.load_expected_camera()
    params = live_params()
    assert expected.shape == (400, 640)
    assert expected.model_state == hc.CORRECTED
    assert expected.baseline_m == pytest.approx(0.079160648644759, abs=1e-9)
    assert np.array_equal(expected.P1, np.asarray(params["P1"]).reshape(3, 4))
    assert np.array_equal(expected.P2, np.asarray(params["P2"]).reshape(3, 4))
    assert np.array_equal(expected.Q, np.asarray(params["Q"]).reshape(4, 4))
    assert np.max(np.abs(expected.T_body_cam - load_T_body_cam())) <= 1e-12
    info = scene_guard.verify_capture_params(params, expected, T_body_cam=expected.T_body_cam)
    assert info["calib_sha256"] == expected.calib_sha256
    assert info["shape"] == (400, 640)


def test_wrong_camera_calibration_is_refused_against_expected():
    expected = scene_guard.load_expected_camera()
    params = live_params()
    bad = json.loads(json.dumps(params))
    # Consistent 20 px horizontal shift in P1, P2 and Q (the previous blind spot).
    for key in ("P1", "P2"):
        bad[key][0][2] += 20.0
    bad["Q"][0][3] -= 20.0
    calib.validate_live_calibration(bad, require_resolution=True)
    with pytest.raises(CameraError, match="P1"):
        scene_guard.verify_capture_params(bad, expected)
    bad2 = json.loads(json.dumps(params))
    bad2["baseline_measured_m"] = 0.080
    with pytest.raises(CameraError, match="baseline"):
        scene_guard.verify_capture_params(bad2, expected)
    bad3 = json.loads(json.dumps(params))
    bad3["image_width"], bad3["eye_width"], bad3["stream_width"] = 1280, 1280, 2560
    with pytest.raises(CameraError, match="resolution"):
        scene_guard.verify_capture_params(bad3, expected)
    with pytest.raises(CameraError, match="baseline"):
        scene_guard.verify_capture_params(params, ExpectedCamera(
            expected.shape, expected.P1, expected.P2, expected.Q, 0.0802,
            expected.calib_sha256, expected.T_body_cam, expected.model_sha256, expected.model_state))


def test_camera_worker_metadata_and_scene_loop(tmp_path, monkeypatch):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    ts = time.time()
    meta = scene_guard.scene_metadata(NS(sequence=7, timestamp=ts), params, (400, 640))
    assert meta["frame_seq"] == 7 and meta["frame_ts"] == ts and meta["source"] == "studio.camera_worker"
    assert meta["calib_sha256"] == expected.calib_sha256
    with pytest.raises(CameraError, match="sequence"):
        scene_guard.scene_metadata(NS(timestamp=ts), params, (400, 640))
    with pytest.raises(CameraError, match="timestamp"):
        scene_guard.scene_metadata(NS(sequence=1, timestamp=float("nan")), params, (400, 640))

    class Stop:
        calls = 0
        def wait(self, _):
            self.calls += 1
            return self.calls > 1
    class Depth:
        def depth(self, left, right, params):
            return live_depth(1), None
    frame = NS(left_bgr=live_bgr(1), right_bgr=live_bgr(1), timestamp=time.time(), sequence=1)
    class Src:
        def get_latest(self):
            return frame
    srv = NS(lock=threading.Lock(), pipe=NS(source=NS(params=params, get_latest=lambda: frame),
                                           depth_model=Depth()))
    monkeypatch.setattr(camera_worker, "LIVE", tmp_path)
    (tmp_path / "want_depth").touch()
    camera_worker.scene_loop(srv, Stop(), hz=1000.0)
    with np.load(tmp_path / "scene.npz", allow_pickle=False) as z:
        assert int(z["frame_seq"]) == 1 and str(z["source"]) == "studio.camera_worker"
        assert z["P2"].shape == (3, 4) and z["Q"].shape == (4, 4)
    watch = SceneWatch(expected=expected)
    meta2 = watch.check(tmp_path / "scene.npz")
    assert meta2["frame_seq"] == 1 and meta2["calibration_sha256"] == expected.calib_sha256


def test_camera_model_mix_and_missing_table_refused(tmp_path):
    for name in [*hc.parts(), "pipeline/calib/stereo_params.yaml"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(hc.ROOT / name, tmp_path / name)
    assert scene_guard.load_expected_camera(tmp_path).calib_sha256 == scene_guard.load_expected_camera().calib_sha256
    # A hand-eye pose that disagrees with camera_mount.yaml is refused.
    p = tmp_path / "pipeline/calib/hand_eye.yaml"
    raw = yaml.safe_load(p.read_text())
    raw["xyz"][0] += 0.01
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises((CameraError, hc.MixedModelError), match="hand_eye|disagrees"):
        scene_guard.load_expected_camera(tmp_path)
    shutil.copy(hc.ROOT / "pipeline/calib/hand_eye.yaml", p)
    # A static table at 196.6 mm instead of the fitted 247 mm is refused.
    cfg = tmp_path / "config/static_scene.yaml"
    cfg.write_text(re.sub(r"top_z: [\d.]+", "top_z: 0.1966", cfg.read_text(), count=1))
    with pytest.raises(hc.MixedModelError, match="static_scene"):
        scene_guard.load_expected_camera(tmp_path)


# ---------------------------------------------------------------- SceneWatch

def test_scene_watch_advancing_valid_frames_only(tmp_path):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = valid_watch_file(tmp_path, expected, params, 1)
    watch = SceneWatch(expected=expected)
    d, p1, meta = watch.read(path, 0, now_ns=time.time_ns())
    assert meta["frame_seq"] == 1 and meta["depth_valid_fraction"] > 0.9
    assert np.allclose(p1, expected.P1)
    # Same publication while fresh is accepted by monitor check without re-reading.
    assert watch.check(path)["frame_seq"] == 1
    # New publication advances.
    write_live_scene(path, expected, params, 2, time.time())
    assert watch.check(path)["frame_seq"] == 2
    # Repeating identical contents with a new sequence/time is not new evidence.
    depth, bgr = live_depth(2), live_bgr(2)
    write_live_scene(path, expected, params, 3, time.time(), depth=depth, bgr=bgr)
    assert watch.read(path, 0, now_ns=time.time_ns()) is None
    with pytest.raises(CameraError, match="repeated|did not advance|did not"):
        watch.check(path)


def test_scene_watch_refuses_bad_files_and_unsafe_updates(tmp_path):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = tmp_path / "scene.npz"
    now = time.time()

    # Fresh one-byte / truncated file (old monitor mtime check accepted this).
    path.write_bytes(b"x")
    with pytest.raises(CameraError, match="corrupt|incomplete|unreadable"):
        SceneWatch(expected=expected).read(path, 0)
    with pytest.raises(CameraError):
        SceneWatch(expected=expected).check(path)

    # Missing file during monitoring.
    path.unlink()
    with pytest.raises(CameraError, match="Lost Studio|missing"):
        SceneWatch(expected=expected).check(path)

    # Zero depth and zero projection matrix.
    np.savez(path, depth=np.zeros((400, 640), np.float32), bgr=live_bgr(), P1=np.zeros((3, 4)),
             P2=np.zeros((3, 4)), Q=np.eye(4), frame_seq=1, frame_ts=now, source="studio.camera_worker",
             calib_sha256="0" * 64)
    with pytest.raises(CameraError):
        SceneWatch(expected=expected).read(path, 0)

    # Valid matrices but zero depth.
    write_live_scene(path, expected, params, 1, time.time(), depth=np.zeros((400, 640), np.float32))
    with pytest.raises(CameraError, match="depth"):
        SceneWatch(expected=expected).read(path, 0)

    # Constant depth or blank image.
    write_live_scene(path, expected, params, 1, time.time(), depth=np.full((400, 640), .55, np.float32))
    with pytest.raises(CameraError, match="constant"):
        SceneWatch(expected=expected).read(path, 0)
    write_live_scene(path, expected, params, 1, time.time(), bgr=np.zeros((400, 640, 3), np.uint8))
    with pytest.raises(CameraError, match="blank"):
        SceneWatch(expected=expected).read(path, 0)

    # Missing metadata fields (old worker output).
    path.write_bytes(b"")
    np.savez(path, depth=live_depth(), bgr=live_bgr(), P1=expected.P1)
    with pytest.raises(CameraError, match="identity|calibration"):
        SceneWatch(expected=expected).read(path, 0)
    write_live_scene(path, expected, params, 1, time.time(), meta_drop="frame_seq")
    with pytest.raises(CameraError, match="frame_seq"):
        SceneWatch(expected=expected).read(path, 0)

    # Wrong resolution.
    np.savez(path, depth=live_depth()[:200, :320], bgr=live_bgr()[:200, :320],
             P1=expected.P1, P2=expected.P2, Q=expected.Q, frame_seq=1, frame_ts=time.time(),
             source="studio.camera_worker", calib_sha256=expected.calib_sha256,
             baseline_m=expected.baseline_m)
    with pytest.raises(CameraError, match="frame is|expected"):
        SceneWatch(expected=expected).read(path, 0)

    # Self-consistent shifted calibration and tampered hash.
    p1 = expected.P1.copy()
    p1[0, 2] += 20.0
    p2 = expected.P2.copy()
    p2[0, 2] += 20.0
    write_live_scene(path, expected, params, 1, time.time(), p1=p1, p2=p2)
    with pytest.raises(CameraError, match="P1|calibration"):
        SceneWatch(expected=expected).read(path, 0)
    write_live_scene(path, expected, params, 1, time.time(), digest="f" * 64)
    with pytest.raises(CameraError, match="identity does not match"):
        SceneWatch(expected=expected).read(path, 0)

    # Old source time even though file time is fresh.
    write_live_scene(path, expected, params, 1, time.time() - 30)
    with pytest.raises(CameraError, match="stale"):
        SceneWatch(expected=expected).read(path, 0)

    # Monitor: one accepted frame, then non-advancing sequence, backwards frame
    # time, stale file, and fresh file with old contents all fail closed.
    write_live_scene(path, expected, params, 1, time.time())
    watch = SceneWatch(expected=expected)
    assert watch.check(path)["frame_seq"] == 1
    write_live_scene(path, expected, params, 1, time.time())
    with pytest.raises(CameraError, match="sequence did not advance"):
        watch.check(path)
    write_live_scene(path, expected, params, 2, time.time())
    assert watch.check(path)["frame_seq"] == 2
    write_live_scene(path, expected, params, 3, time.time() - 10)
    with pytest.raises(CameraError, match="time did not advance|stale"):
        watch.check(path)
    # Stale file timestamp.
    write_live_scene(path, expected, params, 4, time.time())
    w2 = SceneWatch(expected=expected)
    w2.read(path, 0)
    with pytest.raises(CameraError, match="Lost Studio|camera updates|frame too old"):
        w2.check(path, now_ns=time.time_ns() + int(2.0e9))
    # Fresh file time but old source timestamp fails the age test even on a fresh watch.
    os.utime(path, None)
    write_live_scene(path, expected, params, 5, time.time() - 30)
    with pytest.raises(CameraError):
        SceneWatch(expected=expected).check(path)
    # Report a missing fresh frame on check.
    path.unlink()
    with pytest.raises(CameraError, match="missing"):
        SceneWatch(expected=expected).check(path)


def test_capture_read_returns_none_for_stale_file_while_check_refuses(tmp_path):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = valid_watch_file(tmp_path, expected, params, 1)
    os.utime(path, (1, 1))
    watch = SceneWatch(expected=expected)
    assert watch.read(path, 0) is None
    with pytest.raises(CameraError, match="Lost Studio|no fresh|stale"):
        watch.check(path)


# ---------------------------------------------------------------- worker hooks

def _worker_scene(tmp_path, expected, params):
    path = tmp_path / "scene.npz"
    write_live_scene(path, expected, params, 1, time.time())
    return path


def _fake_station(tmp_path, expected, params):
    w = object.__new__(worker.StudioStation)
    w.scene_watch = SceneWatch(expected=expected)
    w.stopped = lambda: False
    w.last = START
    w.names = {a: dict(joints=[a + str(i) for i in range(7)], gripper_joint=a + "jaw")
               for a in ("left", "right")}
    w.lo, w.hi = worker.obs.air.unfold.arm_model().joint_limits()
    pos = {a + str(i): float(q) for a in w.names for i, q in enumerate(getattr(START, a))}
    pos.update(leftjaw=START.jaw_mm / 2000.0, rightjaw=START.right_jaw_mm / 2000.0)
    now = time.time()
    stamp = NS(sec=int(now), nanosec=int((now % 1) * 1e9))
    header = NS(stamp=stamp)
    w.js = NS(header=header, name=list(pos), position=list(pos.values()))
    w.controllers = {}
    for side, measured, held in (("left", START.left, START.held), ("right", START.right, START.right_held)):
        w.controllers[side] = NS(header=header, joint_names=w.names[side]["joints"],
                                 feedback=NS(positions=list(measured)), reference=NS(positions=list(held)),
                                 output=NS(positions=list(held)))
    return w


def test_worker_monitor_uses_scene_guard_not_mtime(tmp_path, monkeypatch):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = _worker_scene(tmp_path, expected, params)
    w = _fake_station(tmp_path, expected, params)
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    w.monitor()
    # A fresh one-byte file replaces the frame: old code accepted it.
    path.write_bytes(b"x")
    time.sleep(.004)
    with pytest.raises(GuardError, match="corrupt|incomplete|Lost Studio"):
        w.monitor()
    # Republish old valid frame contents under new time/sequence: refused as repeated.
    write_live_scene(path, expected, params, 1, time.time())
    with pytest.raises(GuardError, match="sequence did not advance"):
        w.monitor()
    # Valid advancing frame with bad calibration: refused.
    p1 = expected.P1.copy()
    p1[0, 2] += 20.0
    p2 = expected.P2.copy()
    p2[0, 2] += 20.0
    write_live_scene(path, expected, params, 2, time.time(), p1=p1, p2=p2)
    w2 = _fake_station(tmp_path, expected, params)
    with pytest.raises(GuardError, match="P1|calibration"):
        w2.monitor()
    # Missing file.
    path.unlink()
    with pytest.raises(GuardError, match="Lost Studio|missing|no fresh"):
        w2.monitor()


def test_worker_live_monitor_enforces_confirmed_low_desk_window(tmp_path, monkeypatch):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = tmp_path / "scene.npz"
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    low = {"table_mm": {"median": 147.0, "radius": 2.0},
           "local_mm": {"median": 147.0, "radius": 2.0},
           "normal": [0.0, 0.0, 1.0]}
    write_live_scene(path, expected, params, 1, time.time(), depth=live_desk_depth(147.0, expected))
    w = _fake_station(tmp_path, expected, params)
    w.monitor()                                  # no low window armed yet
    w.require_low_desk(low)
    w.monitor()                                  # 147.0 within the confirmed window
    write_live_scene(path, expected, params, 2, time.time(), depth=live_desk_depth(149.0, expected))
    w.monitor()                                  # +2.0 mm plus 2 mm low scatter = 4 <= 5 mm
    write_live_scene(path, expected, params, 3, time.time(), depth=live_desk_depth(150.1, expected))
    with pytest.raises(GuardError, match="Desk height changed during low phase|low window"):
        w.monitor()                              # 3.1 mm + 2 mm scatter > 5 mm
    write_live_scene(path, expected, params, 4, time.time(), depth=live_desk_depth(247.0, expected))
    with pytest.raises(GuardError, match="Desk height changed during low phase|low window"):
        w.monitor()                              # desk rose back to normal height


def test_worker_ask_refuses_desk_rising_during_operator_wait(tmp_path, monkeypatch):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = tmp_path / "scene.npz"
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    write_live_scene(path, expected, params, 1, time.time(), depth=live_desk_depth(147.0, expected))
    w = _fake_station(tmp_path, expected, params)
    w.require_low_desk({"table_mm": {"median": 147.0, "radius": 0.0},
                        "local_mm": {"median": 147.0, "radius": 0.0},
                        "normal": [0.0, 0.0, 1.0]})
    monkeypatch.setattr(worker.secrets, "token_hex", lambda n: "tok")
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)
    monkeypatch.setattr(worker.sys, "stdin", io.StringIO('{"token": "tok", "data": {"go": true}}\n'))
    waits = []
    def select_then_rise(r, w_, x, timeout):
        waits.append(1)
        if len(waits) == 1:                      # the desk rises while the operator decides
            write_live_scene(path, expected, params, 2, time.time(), depth=live_desk_depth(247.0, expected))
        return ([], [], [])
    monkeypatch.setattr(worker.select, "select", select_then_rise)
    with pytest.raises(GuardError, match="Desk height changed during low phase|low window"):
        w.ask("home", "question", {})
    assert waits, "operator wait did not check the camera after the desk rose"


def test_rising_desk_during_send_cancels_exact_goal_and_blocks_continuation(tmp_path, monkeypatch):
    import sys
    import types
    from pipeline import supervised_goal
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = tmp_path / "scene.npz"
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    write_live_scene(path, expected, params, 1, time.time(), depth=live_desk_depth(147.0, expected))
    w = _fake_station(tmp_path, expected, params)
    w.require_low_desk({"table_mm": {"median": 147.0, "radius": 0.0},
                        "local_mm": {"median": 147.0, "radius": 0.0},
                        "normal": [0.0, 0.0, 1.0]})
    os.environ.pop("OPENARM_SUPERVISOR_FD", None)
    class Future:
        def __init__(self, value=None): self.value, self.finished = value, False
        def done(self): return self.finished
        def result(self): return self.value
    class CancelGoal:
        class Request:
            def __init__(self): self.goal_info = NS(goal_id=None)
    class UUID:
        def __init__(self, uuid=None): self.uuid = uuid
    reqs = []
    class Server:
        def wait_for_service(self, timeout_sec=1.0): return True
        def call_async(self, req):
            reqs.append(list(req.goal_info.goal_id.uuid))
            f = Future(NS(return_code=0, goals_canceling=[])); f.finished = True
            return f
    monkeypatch.setitem(sys.modules, "action_msgs", types.ModuleType("action_msgs"))
    monkeypatch.setitem(sys.modules, "action_msgs.srv", NS(CancelGoal=CancelGoal))
    monkeypatch.setitem(sys.modules, "unique_identifier_msgs", types.ModuleType("unique_identifier_msgs"))
    monkeypatch.setitem(sys.modules, "unique_identifier_msgs.msg", NS(UUID=UUID))
    clock = [0.0]
    node = NS(create_client=lambda k, n: Server(), destroy_client=lambda s: None)
    sent = Future()
    action = NS(send_goal_async=lambda goal, goal_uuid=None: (setattr(sent, "uuid", goal_uuid.uuid), sent)[1])
    calls = []
    def monitor():
        if len(calls) == 3:                      # 4th monitor call sees the desk risen
            write_live_scene(path, expected, params, 2, time.time(), depth=live_desk_depth(247.0, expected))
        calls.append(1)
        w.monitor()
    def spin(): clock[0] += .05
    with pytest.raises(supervised_goal.Interrupted, match="Desk height changed during low phase") as err:
        supervised_goal.run_goal(node, action, "left", object(), 60, spin, monitor, clock=lambda: clock[0])
    assert "NOT confirmed" in str(err.value)
    assert len(calls) == 4
    assert reqs and all(u == sent.uuid for u in reqs)


def test_rising_desk_during_rest_proof_hold_is_refused(tmp_path, monkeypatch):
    import socket
    import sys
    import types
    from pipeline import supervised_goal
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = tmp_path / "scene.npz"
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    write_live_scene(path, expected, params, 1, time.time(), depth=live_desk_depth(147.0, expected))
    w = _fake_station(tmp_path, expected, params)
    w.require_low_desk({"table_mm": {"median": 147.0, "radius": 0.0},
                        "local_mm": {"median": 147.0, "radius": 0.0},
                        "normal": [0.0, 0.0, 1.0]})
    a, b = socket.socketpair()
    monkeypatch.setenv(supervised_goal.FD, str(b.fileno()))
    phase = {"rest": False}
    def studio():
        f = a.makefile("r")
        first = f.readline().strip()
        _, move = first.split()
        a.sendall(f"OK {move}\n".encode())
        second = f.readline().strip()
        if second.startswith("rest "):
            phase["rest"] = True
            # The desk rises while the worker waits for the helper's rest proof.
            write_live_scene(path, expected, params, 2, time.time(), depth=live_desk_depth(247.0, expected))
            time.sleep(.4)
            try:
                a.sendall(f"OK {second.split()[1]}\n".encode())
            except OSError:
                pass
    t = threading.Thread(target=studio, daemon=True)
    t.start()
    class Future:
        def __init__(self, value=None): self.value, self.finished = value, True
        def done(self): return self.finished
        def result(self): return self.value
    class CancelGoal:
        class Request:
            def __init__(self): self.goal_info = NS(goal_id=None)
    class UUID:
        def __init__(self, uuid=None): self.uuid = uuid
    class Server:
        def wait_for_service(self, timeout_sec=1.0): return True
        def call_async(self, req):
            raise AssertionError("no cancel expected after a successful trajectory result")
    monkeypatch.setitem(sys.modules, "action_msgs", types.ModuleType("action_msgs"))
    monkeypatch.setitem(sys.modules, "action_msgs.srv", NS(CancelGoal=CancelGoal))
    monkeypatch.setitem(sys.modules, "unique_identifier_msgs", types.ModuleType("unique_identifier_msgs"))
    monkeypatch.setitem(sys.modules, "unique_identifier_msgs.msg", NS(UUID=UUID))
    node = NS(create_client=lambda k, n: Server(), destroy_client=lambda s: None)
    result = Future(NS(status=4, result=NS(error_code=0)))
    handle = NS(accepted=True, get_result_async=lambda: result)
    action = NS(send_goal_async=lambda goal, goal_uuid=None: Future(handle))
    def monitor():
        now = time.time()
        stamp = NS(sec=int(now), nanosec=int((now % 1) * 1e9))
        w.js.header = NS(stamp=stamp)
        for msg in w.controllers.values():
            msg.header = NS(stamp=stamp)
        w.monitor()
    try:
        with pytest.raises(supervised_goal.Interrupted, match="Standstill not established") as err:
            supervised_goal.run_goal(node, action, "left", object(), 60, lambda: None, monitor)
        assert phase["rest"] and "Desk height changed during low phase" in str(err.value)
    finally:
        t.join(1)
        a.close(); b.close()


def test_worker_ask_keeps_checking_camera_while_waiting(tmp_path, monkeypatch):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    path = _worker_scene(tmp_path, expected, params)
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    w = _fake_station(tmp_path, expected, params)
    calls = []
    orig = w.scene_watch.check
    def counted(p, **kw):
        calls.append(1)
        return orig(p, **kw)
    monkeypatch.setattr(w.scene_watch, "check", counted)
    monkeypatch.setattr(worker.secrets, "token_hex", lambda n: "tok")
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)
    monkeypatch.setattr(worker.select, "select", lambda r, w_, x, timeout: (r, [], []))
    monkeypatch.setattr(worker.sys, "stdin", io.StringIO('{"token": "tok", "data": {"go": true}}\n'))
    assert w.ask("home", "question", {}) == {"go": True}
    assert calls, "camera was not checked during operator wait"
    # A missing camera ends the wait immediately with a camera error.
    path.unlink()
    monkeypatch.setattr(worker.sys, "stdin", io.StringIO(""))
    with pytest.raises(CameraError, match="Lost Studio|missing|no fresh"):
        w.ask("home", "question", {})


def test_worker_target_refuses_wrong_calibration(tmp_path, monkeypatch):
    expected = scene_guard.load_expected_camera()
    params = live_params()
    p1 = expected.P1.copy()
    p1[0, 2] += 20.0
    p2 = expected.P2.copy()
    p2[0, 2] += 20.0
    q = expected.Q.copy()
    q[0, 3] -= 20.0
    run = tmp_path / "run"
    run.mkdir()
    np.save(run / "depth.npy", live_depth())
    bad = json.loads(json.dumps(params))
    bad["P1"], bad["P2"], bad["Q"] = p1.tolist(), p2.tolist(), q.tolist()
    (run / "params.json").write_text(json.dumps(bad))
    w = object.__new__(worker.StudioStation)
    w.scene_watch = SceneWatch(expected=expected)
    w.session = NS(settings=({"exposure": 0}, (400, 640), expected.P1.tolist()))
    monkeypatch.setattr("pipeline.perception_client.warm_capture_detail",
                        lambda *a, **k: dict(frame_ts=time.time(), run_dirs=[str(run)]))
    with pytest.raises(CameraError, match="P1"):
        w.target(247.0)


# ---------------------------------------------------------------- planning scene checks

def _scene_text(scene, *, frame=None, boxes=None, operation=0, rotated=False, duplicate=False):
    boxes = scene.boxes if boxes is None else boxes
    frame = scene.frame if frame is None else frame
    objs = []
    for box in boxes:
        cx, cy, cz = box.center
        sx, sy, sz = box.size
        objs.append(
            "moveit_msgs.msg.CollisionObject("
            "header=std_msgs.msg.Header(stamp=builtin_interfaces.msg.Time(sec=1, nanosec=0), "
            f"frame_id='{frame}'), "
            f"pose=geometry_msgs.msg.Pose(position=geometry_msgs.msg.Point(x={cx}, y={cy}, z={cz}), "
            f"orientation=geometry_msgs.msg.Quaternion(x={0.1 if rotated else 0.0}, y=0.0, z=0.0, w=1.0)), "
            f"id='{box.id}', type=0, primitives=[moveit_msgs.msg.SolidPrimitive(type=1, "
            f"dimensions=[{sx}, {sy}, {sz}])], operation={operation})"
        )
    if duplicate and scene.boxes:
        objs.append(objs[0])
    return ("requester: making request: moveit_msgs.srv.GetPlanningScene_Request()\n\nresponse:\n"
            "moveit_msgs.srv.GetPlanningScene_Response(scene=moveit_msgs.msg.PlanningScene("
            "name='', world=moveit_msgs.msg.WorldCollisionObjects(collision_objects=[" + ", ".join(objs) + "])))")


def test_parse_planning_scene_strict_box_fields():
    scene = StaticScene.load()
    objs = preflight.parse_planning_scene_objects(_scene_text(scene))
    assert len(objs) == len(scene.boxes)
    assert objs[0]["id"] == "static_table" and objs[0]["frame"] == scene.frame
    assert objs[0]["size"] == pytest.approx(scene.table.size)
    assert objs[0]["position"] == pytest.approx(scene.table.center)


def test_check_collision_world_rejects_timeout_bad_response_and_wrong_geometry(monkeypatch):
    scene = StaticScene.load()
    preflight.FAIL.clear(); preflight.WARN.clear()
    good = NS(stdout=_scene_text(scene), returncode=0)
    monkeypatch.setattr(preflight.subprocess, "run", lambda *a, **k: good)
    preflight.check_collision_world()
    assert not preflight.FAIL and not preflight.WARN

    cases = []
    def timeout(*a, **k): raise TimeoutError("simulated timeout")
    cases.append(("timeout", timeout, "cannot verify|could not verify"))
    cases.append(("exit", lambda *a, **k: NS(stdout="", returncode=1), "command failed"))
    cases.append(("empty", lambda *a, **k: NS(stdout="", returncode=0), "cannot verify"))
    cases.append(("missing table", lambda *a, **k: NS(
        stdout=_scene_text(scene, boxes=[b for b in scene.boxes if b.id != "static_table"]), returncode=0),
        "NO collision objects|static_table"))
    cases.append(("wrong frame", lambda *a, **k: NS(
        stdout=_scene_text(scene, frame="tool0"), returncode=0), "frame"))
    cases.append(("wrong position", lambda *a, **k: NS(
        stdout=_scene_text(scene, boxes=[NS(id=scene.table.id, center=(scene.table.center[0] + .05, *scene.table.center[1:]),
                                            size=scene.table.size)]), returncode=0), "position"))
    cases.append(("wrong dims", lambda *a, **k: NS(
        stdout=_scene_text(scene, boxes=[NS(id=scene.table.id, center=scene.table.center,
                                            size=(scene.table.size[0], scene.table.size[1], .05))]), returncode=0),
        "dimensions"))
    cases.append(("rotated", lambda *a, **k: NS(
        stdout=_scene_text(scene, rotated=True), returncode=0), "orientation"))
    cases.append(("remove", lambda *a, **k: NS(
        stdout=_scene_text(scene, operation=1), returncode=0), "NO collision objects"))
    cases.append(("duplicate", lambda *a, **k: NS(
        stdout=_scene_text(scene, duplicate=True), returncode=0), "entries"))
    for name, fn, msg in cases:
        preflight.FAIL.clear(); preflight.WARN.clear()
        monkeypatch.setattr(preflight.subprocess, "run", fn)
        preflight.check_collision_world()
        assert preflight.FAIL, name
        assert not preflight.WARN, name
        assert re.search(msg, " ".join(preflight.FAIL)), (name, preflight.FAIL)


def test_preflight_hand_eye_checks_camera_and_table_consistency(monkeypatch):
    preflight.FAIL.clear()
    preflight.check_hand_eye()
    assert not preflight.FAIL
    monkeypatch.setattr(scene_guard, "load_expected_camera", lambda *a, **k: (_ for _ in ()).throw(
        CameraError("simulated mismatch")))
    preflight.FAIL.clear()
    preflight.check_hand_eye()
    assert any("inconsistent" in x for x in preflight.FAIL)
