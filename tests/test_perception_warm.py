"""Warm perception session: server protocol, client, session box (median + cache), lean capture writes."""

from __future__ import annotations

import json
import math
import socket
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import perception_client as PC  # noqa: E402
from pipeline import pickplace_perception as PP  # noqa: E402


# ---------------------------------------------------------------- client <-> server protocol
def test_client_without_server(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENARM_PERCEPTION_SOCK", str(tmp_path / "none.sock"))
    assert PC.server_available() is False
    with pytest.raises(PC.ServerUnavailable):
        PC.warm_capture("box.")


class _FakePipe:
    """Stands in for GraspPipeline: records the options each capture got."""

    def __init__(self, out: Path, labels=("box", "remote control")):
        self.out, self.labels, self.calls, self.last_seg = out, list(labels), [], None
        self.seg_backend = self.depth_backend = "fake"
        self.segmenter = self.depth_model = SimpleNamespace(runtime="fake")
        self.out_root = out

    def compute_grasp(self, prompt, **kw):
        if not self.labels:
            raise RuntimeError(f"No detections for prompt {prompt!r}")
        i = len(self.calls)
        self.calls.append(kw)
        d = self.out / f"run{i}"
        d.mkdir()
        self.last_seg = {"segmap": i}
        return SimpleNamespace(run_dir=d, labels=self.labels,
                               meta={"timestamp": 1000.0 + i, "timing_ms": {"total": 1.0}})


def _server(tmp_path, pipe):
    from pipeline.perception_server import Server

    s = Server.__new__(Server)
    s.pipe, s.load_ms, s.t0, s.n_captures, s.warm_ms, s._last_ts = pipe, 0.0, 0.0, 0, {}, 0.0
    s.lock, s.last_request = threading.Lock(), 0.0
    return s


def test_server_capture_burst_seg_once_and_fresh_frames(tmp_path):
    pipe = _FakePipe(tmp_path)
    s = _server(tmp_path, pipe)
    r = s.handle(json.dumps({"cmd": "capture", "prompt": "box.", "n": 3, "seg_once": True}))
    assert r["ok"] and len(r["run_dirs"]) == 3 and s.n_captures == 3
    assert pipe.calls[0]["seg_from"] is None and pipe.calls[1]["seg_from"] == {"segmap": 0}
    assert pipe.calls[2]["seg_from"] == {"segmap": 0}               # masks of the first frame, reused
    assert pipe.calls[1]["fresh_after"] == 1000.0 and pipe.calls[2]["fresh_after"] == 1001.0   # new frames only
    assert all(c["grasp_source"] == "none" and c["lean"] and c["parallel"] for c in pipe.calls)
    assert s.handle(json.dumps({"cmd": "ping"}))["captures"] == 3
    assert s.handle("not json")["ok"] is False


def test_client_round_trip_and_no_detections(tmp_path, monkeypatch):
    sock = tmp_path / "p.sock"
    monkeypatch.setenv("OPENARM_PERCEPTION_SOCK", str(sock))
    pipe = _FakePipe(tmp_path)
    s = _server(tmp_path, pipe)
    ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ls.bind(str(sock))
    ls.listen(2)

    def serve(k):
        for _ in range(k):
            conn, _ = ls.accept()
            with conn:
                f = conn.makefile("rwb")
                f.write((json.dumps(s.handle(f.readline().decode())) + "\n").encode())
                f.flush()

    th = threading.Thread(target=serve, args=(2,), daemon=True)
    th.start()
    runs = PC.warm_capture("box. remote control.", n=2)
    assert [p.name for p in runs] == ["run0", "run1"]
    pipe.labels = []
    with pytest.raises(LookupError):
        PC.warm_capture("box.")
    th.join(timeout=5)
    ls.close()


# ---------------------------------------------------------------- session box: median and cache
def _box(cx, cy, yaw_deg, rim=0.349, Li=0.305, Wi=0.097):
    from pipeline.box_perception import BoxGeometry

    return BoxGeometry(True, "synthetic", (cx, cy), math.radians(yaw_deg), (Li + 0.01, Wi + 0.01), (Li, Wi),
                       [[0, 0]] * 4, rim, 0.241, 0.2365, 0.005, 12.0, 0.75, 40, None)


def test_box_session_median_and_spread(monkeypatch):
    frames = [_box(0.390, -0.137, 3.6), _box(0.390, -0.131, 1.0), _box(0.391, -0.143, 6.0),
              _box(0.389, -0.136, 3.4), _box(0.390, -0.138, 3.7)]
    K = np.array([[287.0, 0, 320], [0, 287.0, 200], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]                # looking straight down
    T[:3, 3] = [0.35, -0.10, 0.80]
    it = iter(frames)
    monkeypatch.setattr(PP, "_perceive_box_run", lambda d, c, tz: (b := next(it), b.reason, tz,
                                                                    (K, T, (400, 640), np.ones((4, 4), bool))))
    g = PP.box_geometry_session([f"r{i}" for i in range(5)], "box", table_z=0.2365, held_offset_m=0.0125)
    assert g["ok"] and g["n_captures"] == 5
    assert g["centre_xyz"][1] == pytest.approx(-0.137) and math.degrees(g["yaw_rad"]) == pytest.approx(3.6)
    assert g["spread"]["centre_y_mm"] == pytest.approx(12.0) and g["spread"]["yaw_deg"] == pytest.approx(5.0)
    assert g["release_mode"] == "above_rim" and "mask_token" in g and json.dumps(g)   # JSON-serialisable
    assert len(g["opening_corners_xy"]) == 4 and "view" in g


def test_box_cache_hit_miss_and_watch(monkeypatch):
    ref = np.zeros((40, 40), bool)
    ref[10:30, 10:30] = True
    PP._SESSION_MASKS["box:r0"] = ref
    sb = {"ok": True, "mask_token": "box:r0", "table_z": 0.2365, "centre_xyz": [0.39, -0.137, 0.349]}
    seg = ref.astype(np.int32)
    monkeypatch.setattr(PP, "_load", lambda d: (None, None, None, seg, ["box"]))
    monkeypatch.setattr(PP, "box_geometry", lambda d, c, **k: {"ok": True, "fresh": True})
    hit = PP.box_geometry_cached("r1", sb, {"ok": True})
    assert hit["cached"] is True and hit["mask_iou"] == 1.0 and hit["centre_xyz"] == sb["centre_xyz"]
    miss = PP.box_geometry_cached("r1", sb, {"ok": False})
    assert miss["cached"] is False and miss["fresh"] and "watch" in miss["cache_miss"]
    seg = np.zeros((40, 40), np.int32)
    seg[10:30, 22:40] = 1                                            # the box moved
    moved = PP.box_geometry_cached("r1", sb, {"ok": True})
    assert moved["cached"] is False and "moved" in moved["cache_miss"]


# ---------------------------------------------------------------- lean / parallel capture (perception venv)
def test_lean_parallel_capture_writes_the_same_arrays(tmp_path):
    pytest.importorskip("torch")
    from pipeline.grasp_pipeline import GraspPipeline

    rng = np.random.default_rng(0)
    left = rng.integers(0, 255, (40, 64, 3), dtype=np.uint8)
    right = rng.integers(0, 255, (40, 64, 3), dtype=np.uint8)
    seg = np.zeros((40, 64), np.int32)
    seg[5:15, 5:20] = 1
    masks = (seg == 1)[None]
    depth = rng.uniform(0.4, 0.6, (40, 64)).astype(np.float32)
    params = {"baseline_measured_m": 0.0792, "P1": [[287.0, 0, 32, 0], [0, 287.0, 20, 0], [0, 0, 1, 0]], "P2": [[287.0, 0, 32, -22.7],
              [0, 287.0, 20, 0], [0, 0, 1, 0]]}
    p = GraspPipeline.__new__(GraspPipeline)
    p.out_root, p._started, p.grasp_source, p.seg_backend, p.depth_backend = tmp_path, True, "none", "x", "ffs"
    p._det_stage = "sam31"
    p.segmenter = SimpleNamespace(run=lambda img, pr: (seg, ["box"], np.array([[5, 5, 20, 15]]), masks, [0.9]),
                                  annotate=lambda *a, **k: a[0], runtime="fake")
    p.depth_model = SimpleNamespace(depth=lambda l, r, pa: (depth, depth * 0 + 20.0), runtime="fake")
    p.source = SimpleNamespace(params=params)
    frame = SimpleNamespace(left_bgr=left, right_bgr=right, timestamp=5.0)
    a = p.compute_grasp("box.", frame=frame, run_cgn=False)
    b = p.compute_grasp("box.", frame=frame, run_cgn=False, lean=True, parallel=True)
    for t in p.pending_writes:
        t.join(timeout=10)
    assert a.run_dir != b.run_dir                                     # same second: no overwrite
    for f in ("depth.npy", "disp.npy", "sam2/segmap.npy", "sam2/masks.npy"):
        assert np.array_equal(np.load(a.run_dir / f), np.load(b.run_dir / f))
    assert (b.run_dir / "sam2" / "overlay.png").exists() and (b.run_dir / "scene.npz").exists()
    c = p.compute_grasp("box.", frame=frame, run_cgn=False, lean=True, seg_from=p.last_seg)
    assert json.loads((c.run_dir / "meta.json").read_text())["seg_reused"] is True
    with pytest.raises(RuntimeError, match="fresh"):
        p.source.wait_for_fresh = lambda t, timeout: frame
        p.compute_grasp("box.", run_cgn=False, fresh_after=6.0)
