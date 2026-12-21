"""Offline regressions for the dashboard stages from camera startup through pose."""

import io
import json
import os
import struct
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pipeline import calib, grasp_pipeline, obstacles, pose, segment, stereo_depth, stereo_source, table_guard
from pipeline.conveyor_loop import ConveyorPerception
from pipeline.perceive import WorkspaceBox, raise_thin_grasps, segment_geometry


class MatrixSocket(io.BytesIO):
    """Simulate short TCP reads even when the rest of the frame is available."""

    def recv(self, size):
        return self.read(min(size, 3))

    def settimeout(self, timeout):
        self.timeout = timeout


def matrix_packet(params):
    body = json.dumps(params).encode()
    return struct.pack(">I", len(body)) + body


@pytest.fixture
def stereo_params():
    return {
        "eye_width": 8, "eye_height": 4, "image_width": 8, "image_height": 4,
        "P1": [[100, 0, 4, 0], [0, 100, 2, 0], [0, 0, 1, 0]],
        "Q": [[1, 0, 0, -4], [0, 1, 0, -2], [0, 0, 0, 100], [0, 0, 10, 0]],
        "baseline_measured_m": 0.1,
    }


def test_init_accepts_fragmented_matrices_and_closes_socket(monkeypatch, stereo_params):
    sock = MatrixSocket(matrix_packet(stereo_params))
    connect = Mock(return_value=sock)
    monkeypatch.setattr(stereo_source.socket, "create_connection", connect)
    source = stereo_source.StereoSource(jetson="fixture.invalid")

    assert source.load_params() == stereo_params
    connect.assert_called_once_with(("fixture.invalid", 5001), timeout=10.0)
    assert sock.timeout == 10.0
    assert sock.closed


@pytest.mark.parametrize("packet", [b"", b"\x00\x00", struct.pack(">I", 5) + b"{}"],
                         ids=["missing", "partial-header", "partial-body"])
def test_init_rejects_missing_or_truncated_tcp_packet(monkeypatch, packet):
    sock = MatrixSocket(packet)
    monkeypatch.setattr(stereo_source.socket, "create_connection", Mock(return_value=sock))

    with pytest.raises(ConnectionError, match="socket closed"):
        stereo_source.fetch_matrices_tcp("fixture.invalid")
    assert sock.closed


@pytest.mark.parametrize("changes", [
    {"P1": None, "Q": None},
    {"P1": [[100, 0, 4]]},
    {"eye_height": 3},
    {"image_width": None},
    {"stream_width": 15, "stream_height": 4},
    {"Q": [float("nan")] * 16},
    {"Q": None, "baseline_measured_m": 0},
], ids=["missing-intrinsics", "wrong-matrix-shape", "conflicting-sizes", "partial-size", "odd-sbs-width",
        "non-finite-Q", "zero-baseline"])
def test_init_rejects_invalid_calibration_metadata(monkeypatch, stereo_params, changes):
    sock = MatrixSocket(matrix_packet({**stereo_params, **changes}))
    monkeypatch.setattr(stereo_source.socket, "create_connection", Mock(return_value=sock))
    monkeypatch.setattr(calib, "load_calib", Mock(side_effect=ValueError("no local fallback")))
    source = stereo_source.StereoSource()
    with pytest.raises(RuntimeError, match="No camera matrices"):
        source.load_params()
    assert not source.params and sock.closed


@pytest.mark.parametrize("payload", [[], {"P1": [[100, 0, 4]]}], ids=["non-mapping", "missing-size"])
def test_init_uses_valid_local_yaml_after_bad_tcp(monkeypatch, tmp_path, stereo_params, payload):
    # A JSON document is also valid YAML. Exercise the local loader with no network fallback.
    local = tmp_path / "calibration.yaml"
    local.write_text(json.dumps(stereo_params))
    sock = MatrixSocket(matrix_packet(payload))
    monkeypatch.setattr(stereo_source.socket, "create_connection", Mock(return_value=sock))
    source = stereo_source.StereoSource(calib_yaml=str(local))

    assert source.load_params() == stereo_params
    assert sock.closed


def test_init_worker_timeout_then_restart(monkeypatch, tmp_path, stereo_params):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    frame = np.zeros((4, 16, 3), np.uint8)
    np.save(second / "frame.npy", frame)
    (second / "meta.json").write_text('{"seq": 0}')
    monkeypatch.setattr(stereo_source.tempfile, "mkdtemp", Mock(side_effect=[first, second]))
    first_worker, second_worker = Mock(), Mock()
    first_worker.poll.return_value = second_worker.poll.return_value = None
    monkeypatch.setattr(stereo_source.subprocess, "Popen", Mock(side_effect=[first_worker, second_worker]))
    monkeypatch.setattr(stereo_source, "time", SimpleNamespace(
        time=Mock(side_effect=[0, 11, 20, 20, 20]), sleep=Mock(),
    ))

    source = stereo_source.StereoSource(params=stereo_params)
    monkeypatch.setattr(source, "_try_opencv", Mock(return_value=False))
    monkeypatch.setattr(source, "_grab_loop", Mock())
    try:
        with pytest.raises(TimeoutError, match="produced no frames"):
            source.start()
        first_worker.terminate.assert_called_once()
        assert not first.exists() and source._latest is None
        source.start()
        np.testing.assert_array_equal(source._latest.sbs_bgr, frame)
        assert source._latest.timestamp == 20
    finally:
        source.stop()
    second_worker.terminate.assert_called_once()
    assert not second.exists()


def test_capture_skips_duplicate_and_incomplete_frames_and_keeps_eye_order(monkeypatch, tmp_path, stereo_params):
    source = stereo_source.StereoSource(params=stereo_params)
    source._shm_dir = tmp_path
    pixels = tmp_path / "frame.npy"
    metadata = tmp_path / "meta.json"
    assert source._read_worker_frame() is None

    left = np.arange(96, dtype=np.uint8).reshape(4, 8, 3)
    right = left + 100
    stereo = np.concatenate([left, right], axis=1)
    np.save(pixels, stereo)
    metadata.write_text('{"seq": 4}')
    np.testing.assert_array_equal(source._read_worker_frame(), stereo)
    assert source._read_worker_frame() is None

    metadata.write_text('{"seq":')
    assert source._read_worker_frame() is None
    metadata.write_text('{"seq": 7}')
    pixels.write_bytes(b"partial numpy file")
    assert source._read_worker_frame() is None

    # The same sequence remains eligible after a failed read. Drive one loop
    # iteration so the production receiver, rather than the test, splits it.
    np.save(pixels, stereo + 1)
    def end_grab_loop(_):
        source._running = False

    monkeypatch.setattr(source, "_read_worker_frame", Mock(side_effect=[source._read_worker_frame(), None]))
    monkeypatch.setattr(stereo_source, "time", SimpleNamespace(time=stereo_source.time.time, sleep=end_grab_loop))
    source._running = True
    source._mode = "worker"
    source._grab_loop()
    pair = source.get_latest()
    np.testing.assert_array_equal(pair.left_bgr, left + 1)
    np.testing.assert_array_equal(pair.right_bgr, right + 1)
    assert source._last_seq == 7


def test_capture_rejects_stale_frame_after_midstream_timeout(monkeypatch, tmp_path, stereo_params):
    clock = SimpleNamespace(time=Mock(side_effect=[10, 10, 13, 13, 13]), sleep=Mock())
    monkeypatch.setattr(stereo_source, "time", clock)
    pipeline = grasp_pipeline.GraspPipeline(start_stream=False, out_root=tmp_path)
    pipeline._started = True
    pipeline.source.params = stereo_params
    pipeline.segmenter, pipeline.depth_model = Mock(), Mock()
    eye = np.zeros((4, 8, 3), np.uint8)
    pipeline.source._latest = stereo_source.StereoFrame(eye, eye, np.concatenate([eye, eye], axis=1), 10)

    with pytest.raises(RuntimeError, match="no fresh stereo frame within 3 s"):
        pipeline.compute_grasp("remote.", fresh_after=10)
    clock.sleep.assert_called_once_with(0.02)
    assert not pipeline.segmenter.mock_calls and not pipeline.depth_model.mock_calls
    assert not list(tmp_path.iterdir())


def test_capture_restart_accepts_reused_sequence(monkeypatch, tmp_path, stereo_params):
    first, second = tmp_path / "first", tmp_path / "second"
    for folder, value in [(first, 1), (second, 2)]:
        folder.mkdir()
        np.save(folder / "frame.npy", np.full((4, 16, 3), value, np.uint8))
        (folder / "meta.json").write_text('{"seq": 0}')
    monkeypatch.setattr(stereo_source.tempfile, "mkdtemp", Mock(side_effect=[first, second]))
    worker = Mock()
    worker.poll.return_value = None
    monkeypatch.setattr(stereo_source.subprocess, "Popen", Mock(return_value=worker))
    monkeypatch.setattr(stereo_source, "time", SimpleNamespace(
        time=Mock(side_effect=[0, 0, 0, 1, 1, 12]), sleep=Mock(),
    ))
    source = stereo_source.StereoSource(params=stereo_params)
    monkeypatch.setattr(source, "_try_opencv", Mock(return_value=False))
    monkeypatch.setattr(source, "_grab_loop", Mock())
    try:
        source.start()
        np.testing.assert_array_equal(source._latest.left_bgr, np.full((4, 8, 3), 1, np.uint8))
        source.stop()
        assert source._latest is None
        source.start()
        np.testing.assert_array_equal(source._latest.left_bgr, np.full((4, 8, 3), 2, np.uint8))
    finally:
        source.stop()


def test_capture_stop_drops_late_opencv_frame(monkeypatch, stereo_params):
    inside_read, finish_read = threading.Event(), threading.Event()
    frame = np.zeros((4, 16, 3), np.uint8)
    capture = Mock()
    capture.isOpened.return_value = True

    def read():
        if capture.read.call_count > 1:
            inside_read.set()
            assert finish_read.wait(3)
        return True, frame

    capture.read.side_effect = read
    factory = Mock(return_value=capture)
    monkeypatch.setattr(stereo_source.cv2, "VideoCapture", factory)
    source = stereo_source.StereoSource(params=stereo_params)
    source.start()
    reader = source._thread
    join = reader.join
    monkeypatch.setattr(reader, "join", lambda timeout: join(min(timeout, .02)))
    try:
        assert inside_read.wait(1)
        source.start()
        factory.assert_called_once()  # an active reader keeps ownership
        source.stop()
        capture.release.assert_not_called()
        with pytest.raises(RuntimeError, match="previous stereo receiver is still stopping"):
            source.start()
    finally:
        finish_read.set()
        join(1)
        source.stop()
    capture.release.assert_called_once()
    assert not reader.is_alive() and source._latest is None


def test_rectify_scales_native_calibration_to_stream_and_preserves_metric_depth(stereo_params):
    source = stereo_source.StereoSource(params={**stereo_params, "calib_image_width": 24, "calib_image_height": 12,
                                                "stream_width": 16, "stream_height": 4})
    source._maybe_rescale_params(np.zeros((2, 4, 3), np.uint8))

    assert (source.params["eye_width"], source.params["eye_height"]) == (4, 2)
    np.testing.assert_allclose(calib.get_rectified_K(source.params), [[50, 0, 2], [0, 50, 1], [0, 0, 1]])
    disparity = np.full((2, 4), 2.0, np.float32)
    np.testing.assert_allclose(stereo_depth.disparity_to_depth(disparity, source.params), 2.5)
    assert source.params["stream_width"] == 8
    assert source.params["scale_sx"] == pytest.approx(1 / 6)
    source._maybe_rescale_params(np.zeros((4, 8, 3), np.uint8))
    np.testing.assert_allclose(calib.get_rectified_K(source.params), calib.get_rectified_K(stereo_params))
    np.testing.assert_allclose(source.params["Q"], stereo_params["Q"])
    assert source.params["scale_sx"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("size_fields", [
    {"eye_width": 8, "eye_height": 4}, {"image_width": 8, "image_height": 4},
    {"stream_width": 16, "stream_height": 4},
], ids=["eye", "image", "side-by-side"])
def test_rectify_rejects_wrong_resolution_in_saved_capture(tmp_path, stereo_params, size_fields):
    from pipeline.perceive import perception_from_run

    (tmp_path / "params.json").write_text(json.dumps({"P1": stereo_params["P1"], **size_fields}))
    np.save(tmp_path / "depth.npy", np.ones((2, 4), np.float32))
    with pytest.raises(ValueError, match=r"depth shape \(2, 4\).*resolution \(8, 4\)"):
        obstacles.load_run(tmp_path)
    with pytest.raises(ValueError, match="calibration resolution"):
        perception_from_run(tmp_path, np.eye(4))


@pytest.mark.parametrize("advertise_size", [True, False], ids=["valid-scaled", "legacy-no-size"])
def test_rectify_accepts_saved_depth_with_matching_or_legacy_metadata(tmp_path, stereo_params, advertise_size):
    params = {"P1": stereo_params["P1"], "calib_image_width": 24, "calib_image_height": 12}
    if advertise_size:
        params.update(eye_width=8, eye_height=4, stream_width=16, stream_height=4)
    (tmp_path / "params.json").write_text(json.dumps(params))
    np.save(tmp_path / "depth.npy", np.ones((4, 8), np.float32))

    run = obstacles.load_run(tmp_path)
    assert run.depth.shape == (4, 8)
    np.testing.assert_allclose(run.K, np.asarray(params["P1"])[:, :3])


@pytest.mark.parametrize("prompt", ["remote. box.", ""], ids=["touching-with-low-score-distractor", "empty"])
def test_detect_grounding_dino_only(prompt):
    """Inject detector logits before the real box and text postprocessing, with SAM disabled."""
    segment._ensure_gsam_path()
    import torch
    from desktop_demo.pipeline import GroundedSAM2Pipeline
    from transformers.models.grounding_dino.processing_grounding_dino import GroundingDinoProcessor

    image = np.zeros((60, 100, 3), np.uint8)
    input_ids = torch.tensor([[101, 17, 23, 102]])
    logits = torch.tensor([[[-10., 5., -10., -10.], [-10., -10., 4., -10.], [-10., -2., -10., -10.]]])
    if not prompt:
        logits.fill_(-10)
    boxes = torch.tensor([[[.3, .5, .2, .4], [.5, .5, .2, .4], [.8, .5, .2, .4]]])

    class Inputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

        @property
        def input_ids(self):
            return self["input_ids"]

    class Processor:
        post_process_grounded_object_detection = GroundingDinoProcessor.post_process_grounded_object_detection

        def __call__(self, *, images, text, return_tensors):
            assert images.size == (100, 60)
            assert text == prompt and return_tensors == "pt"
            return Inputs(input_ids=input_ids)

        def batch_decode(self, phrases):
            return [{17: "remote", 23: "box"}[int(ids[0])] for ids in phrases]

    detector = GroundedSAM2Pipeline.__new__(GroundedSAM2Pipeline)
    detector.device = "cpu"
    detector.processor = Processor()
    detector.grounding_model = Mock(return_value=SimpleNamespace(logits=logits, pred_boxes=boxes))
    detector._ensure_sam2 = Mock(side_effect=AssertionError("detector-only path started SAM"))

    result = detector.detect_and_segment(image, prompt, box_threshold=.35, segment=False)
    detector._ensure_sam2.assert_not_called()
    assert result.masks is None
    if prompt:
        assert result.labels == ["remote", "box"]
        np.testing.assert_allclose(result.boxes_xyxy, [[20, 18, 40, 42], [40, 18, 60, 42]], atol=1e-5)
        assert np.all(result.confidences > .95)
    else:
        assert result.labels == []
        assert result.boxes_xyxy.shape == (0, 4)
        assert result.confidences.shape == (0,)


def cpp_stub(monkeypatch, tmp_path, response):
    for name in ("sam3_trt", "model.ggml", "vision.engine", "text.engine", "detector.engine"):
        (tmp_path / name).touch()
    worker = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(response))
    worker.poll.return_value = None
    popen = Mock(return_value=worker)
    monkeypatch.setattr(segment, "SAM3CPP_BIN", tmp_path / "sam3_trt")
    monkeypatch.setattr(segment, "SAM3CPP_ENGINES", tmp_path)
    monkeypatch.setattr(segment, "SAM3CPP_GGML", tmp_path / "model.ggml")
    for key in ("OPENARM_SAM3CPP_BIN", "OPENARM_SAM3CPP_ENGINES", "OPENARM_SAM3CPP_GGML"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("subprocess.Popen", popen)
    return worker, popen


@pytest.mark.parametrize("width", [4, 5], ids=["byte-aligned", "per-mask-padding"])
def test_segment_cpp_decodes_masks_and_sends_rgb(monkeypatch, tmp_path, width):
    height = 2
    masks = np.zeros((2, height, width), bool)
    masks[0, 0, 0] = masks[1, 0, 1] = masks[1, 1, -1] = True
    desc = (struct.pack("<I3sf4f", 3, b"box", .75, 1, 0, width, 2)
            + struct.pack("<I6sf4f", 6, b"remote", .875, 0, 0, 1, 1))
    packed = np.packbits(masks.reshape(2, -1), axis=1, bitorder="little").tobytes()
    reply = struct.pack("<II3f", 0x53414D33, 2, 5, 3, 8) + desc + packed
    worker, popen = cpp_stub(monkeypatch, tmp_path, reply)
    adapter = segment.Sam3CppSegmenter(threshold=.625)
    bgr = np.full((height, width, 3), [10, 20, 30], np.uint8)
    try:
        segmap, labels, boxes, decoded, scores = adapter.run(bgr, "remote. box.")
    finally:
        adapter.close()

    assert popen.call_args.args[0] == [str(tmp_path / "sam3_trt"), "--serve", "--engines", str(tmp_path),
                                       "--ggml", str(tmp_path / "model.ggml")]
    request = struct.pack("<IIIIfI6sI3s", 0, 2, height, width, .625, 6, b"remote", 3, b"box")
    assert worker.stdin.getvalue() == request + bytes([30, 20, 10]) * (height * width) + struct.pack("<I", 1)
    worker.wait.assert_called_once_with(timeout=10)
    assert adapter.last_ms == {"image": 5, "prompts": 3, "total": 8}
    assert labels == ["remote", "box"]
    np.testing.assert_allclose(scores, [.875, .75])
    np.testing.assert_array_equal(boxes, [[0, 0, 1, 1], [1, 0, width, 2]])
    np.testing.assert_array_equal(decoded, masks[::-1])
    expected = np.zeros((height, width), np.int32)
    expected[masks[1]], expected[masks[0]] = 1, 2
    np.testing.assert_array_equal(segmap, expected)


def test_segment_cpp_decodes_zero_masks_at_odd_resolution(monkeypatch, tmp_path):
    cpp_stub(monkeypatch, tmp_path, struct.pack("<II3f", 0x53414D33, 0, 5, 3, 8))
    adapter = segment.Sam3CppSegmenter()
    try:
        segmap, labels, boxes, masks, scores = adapter.run(np.zeros((3, 5, 3), np.uint8), "")
    finally:
        adapter.close()
    assert labels == [] and boxes.shape == (0, 4) and scores.shape == (0,)
    assert masks.shape == (0, 3, 5) and masks.dtype == bool
    assert not segmap.any()


def test_segment_cpp_bad_handshake_closes_worker_and_falls_back(monkeypatch, tmp_path):
    worker, _ = cpp_stub(monkeypatch, tmp_path, b"NOPE")
    python_runner = Mock()
    monkeypatch.setattr(segment, "Sam31Segmenter", python_runner)
    monkeypatch.setenv("OPENARM_SAM31_RUNTIME", "cpp-trt")

    assert segment.make_segmenter("sam3.1", device="cpu") is python_runner.return_value
    python_runner.assert_called_once_with(device="cpu", runtime="trt")
    assert worker.stdin.getvalue() == struct.pack("<I", 1)
    worker.wait.assert_called_once_with(timeout=10)


@pytest.mark.skipif(os.environ.get("OPENARM_VISION_SAM_CPP_GPU") != "1",
                    reason="opt in with OPENARM_VISION_SAM_CPP_GPU=1 when the local SAM engines are available")
@pytest.mark.parametrize("odd_crop", [False, True], ids=["recorded-size", "odd-crop"])
def test_segment_gpu_cpp_matches_python_on_tape_and_negative_prompt(odd_crop):
    import cv2
    import torch

    capture = segment.ROOT / "outputs" / "grasp_runs" / "20261105_020554" / "left.png"
    cache = Path.home() / ".cache/huggingface/hub/models--facebook--sam3.1/snapshots"
    assets = [segment.SAM3CPP_BIN, segment.SAM3CPP_GGML, segment.SAM3_PYTHON, capture]
    assets.extend(segment.SAM3CPP_ENGINES / f"{name}.engine" for name in ("vision", "text", "detector"))
    if not (torch.cuda.is_available() and all(p.is_file() for p in assets)
            and any(p.is_file() for p in cache.glob("*/sam3.1_multiplex.pt"))):
        pytest.skip("cached SAM 3.1 workers, engines, capture or CUDA unavailable")

    bgr = cv2.imread(str(capture))
    assert bgr is not None
    if odd_crop:
        bgr = bgr[:-1, :-1]
        assert bgr.shape[0] * bgr.shape[1] % 8 != 0
    prompt = "remote control. tape. zebra."
    cpp = segment.Sam3CppSegmenter(threshold=.5, startup_timeout_s=90)
    try:
        _, cpp_labels, cpp_boxes, cpp_masks, _ = cpp.run(bgr, prompt)
    finally:
        cpp.close()
    python = segment.Sam31Segmenter(runtime="trt", threshold=.5, startup_timeout_s=90)
    try:
        assert python.runtime == "trt"
        _, py_labels, py_boxes, py_masks, _ = python.run(bgr, prompt)
    finally:
        python.close()

    assert cpp_labels == py_labels == ["remote control", "tape"]
    np.testing.assert_allclose(cpp_boxes, py_boxes, atol=1.0)
    for cpp_mask, py_mask in zip(cpp_masks, py_masks):
        assert (cpp_mask & py_mask).sum() / (cpp_mask | py_mask).sum() > .95


@pytest.mark.parametrize("use_q", [True, False], ids=["Q", "rectified-focal-baseline"])
def test_depth_masks_off_image_matches_and_keeps_border_matches(stereo_params, use_q):
    params = dict(stereo_params)
    if not use_q:
        del params["Q"]
    runner = Mock()
    runner.disparity.return_value = (
        np.array([[2, 2, 2, 0, .5, np.nan, -1, 4]], np.float32), 4.0,
    )
    runner.peak_mib.return_value = 16.0
    backend = stereo_depth.FFSDepth.__new__(stereo_depth.FFSDepth)
    backend._runner = runner
    backend.remove_invisible = True
    left = np.full((1, 8, 3), [1, 2, 3], np.uint8)
    right = np.full((1, 8, 3), [4, 5, 6], np.uint8)

    depth, disparity = backend.depth(left, right, params)
    sent_left, sent_right = runner.disparity.call_args.args
    np.testing.assert_array_equal(sent_left, left[..., ::-1])
    np.testing.assert_array_equal(sent_right, right[..., ::-1])
    np.testing.assert_array_equal(disparity[0, :3], [0, 0, 2])
    np.testing.assert_allclose(depth, [[0, 0, 5, 0, 0, 0, 0, 2.5]])


def test_grasp_ranks_thin_object_and_raises_fingers_above_table():
    scene = table_guard.StaticScene("body", table_guard.Box("table", (.28, .10, .15), (.60, .60, .10)), True)
    box = WorkspaceBox(zmin=table_guard.workspace_zmin(scene))
    table_z = scene.table_top_z
    straight = np.diag([1., -1., -1., 1.])
    straight[:3, 3] = [.26, .10, table_z + .005]
    duplicate = straight.copy()
    duplicate[0, 3] += .002
    next_pose = straight.copy()
    next_pose[0, 3] += .025
    tilted = straight.copy()
    tilted[:3, :3] = [[0, 0, 1], [0, -1, 0], [1, 0, 0]]
    too_thin = straight.copy()
    too_thin[1, 3] += .050
    payload = {"segments": {
        "1": {"grasps": [next_pose.tolist(), duplicate.tolist(), tilted.tolist(), straight.tolist()],
              "scores": [.70, .85, .99, .90], "widths": [.036] * 4},
        "2": {"grasps": [too_thin.tolist()], "scores": [.97], "widths": [.036]},
    }}

    assert not table_guard.check_target(scene, straight).ok
    kept, rejected = raise_thin_grasps(payload, np.eye(4), box,
                                     {"1": {"top_z": table_z + .011}, "2": {"top_z": table_z + .006}},
                                     table_z, scene=scene)
    assert [(c.seg_id, c.index, c.score) for c in kept] == [("1", 3, .90), ("1", 0, .70)]
    for candidate in kept:
        assert candidate.width_m == .036
        assert candidate.T_base[2, 3] == pytest.approx(table_z + .013)
        guard = table_guard.check_target(scene, candidate.T_base)
        assert guard.ok and guard.min_clearance_m == pytest.approx(.0045)
    reasons = {(r["seg_id"], r["index"]): r["reason"] for r in rejected}
    assert "duplicate of seg1#3" in reasons["1", 1]
    assert "tilted grasp" in reasons["1", 2]
    assert "too thin" in reasons["2", 0]


def test_pose_segment_geometry_matches_independent_projected_target():
    # A fronto-parallel 61 by 21 pixel top at 1 m. The camera's +X maps
    # to body +Y. Derive the expected centre directly from K and translation.
    seg = np.zeros((60, 100), np.int32)
    seg[14:35, 20:81] = 1
    depth = np.where(seg, 1., 0.)
    K = np.array([[500, 0, 40], [0, 500, 30], [0, 0, 1]])
    body_from_camera = np.array([[0, -1, 0, .30], [1, 0, 0, .10], [0, 0, 1, -.75], [0, 0, 0, 1]])

    result = segment_geometry(depth, seg, K, body_from_camera, {"1": "target"})["1"]
    np.testing.assert_allclose(result["xyz"], [.312, .120, .25], atol=.0001)
    assert abs(result["yaw_rad"]) == pytest.approx(np.pi / 2, abs=.0001)
    np.testing.assert_allclose(result["extent_m"], [.108, .036], atol=.0002)
    assert result["label"] == "target"


def render_pose_fixture(K, shape, transform, boxes):
    """Render axis-aligned parts in object space using an independent ray/box intersection."""
    v, u = np.indices(shape)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(shape)], -1)
    rotation, translation = transform[:3, :3], transform[:3, 3]
    direction = rays @ rotation
    origin = -translation @ rotation
    depth = np.full(shape, np.inf)
    bgr = np.full((*shape, 3), 45, np.uint8)
    for centre, extent in boxes:
        lo, hi = np.asarray(centre) - np.asarray(extent) / 2, np.asarray(centre) + np.asarray(extent) / 2
        a, b = (lo - origin) / direction, (hi - origin) / direction
        front = np.minimum(a, b)
        near, far = front.max(axis=-1), np.maximum(a, b).min(axis=-1)
        visible = (near > 0) & (near <= far) & (near < depth)
        depth[visible] = near[visible]
        bgr[visible] = np.array([110, 145, 175], np.uint8)[front.argmax(axis=-1)[visible], None]
    mask = np.isfinite(depth)
    return bgr, np.where(mask, depth, 0.).astype(np.float32), mask


@pytest.mark.skipif(os.environ.get("OPENARM_VISION_POSE_GPU") != "1",
                    reason="opt in with OPENARM_VISION_POSE_GPU=1 in the local FoundationPose environment")
def test_pose_gpu_registers_and_tracks_known_synthetic_mesh(tmp_path):
    import torch
    import trimesh
    from scipy.spatial.transform import Rotation

    checkpoints = [pose.FP_ROOT / "weights" / version / "model_best.pth"
                   for version in ("2023-10-28-18-33-37", "2024-01-11-20-02-45")]
    if not (torch.cuda.is_available() and pose.FP_PY.is_file() and all(p.is_file() for p in checkpoints)):
        pytest.skip("local FoundationPose environment, checkpoints or CUDA unavailable")
    boxes = [((0, 0, 0), (.120, .052, .030)), ((-.025, .028, -.006), (.035, .033, .018)),
             ((.023, -.010, -.018), (.027, .020, .022))]
    parts = []
    for centre, size in boxes:
        part = trimesh.creation.box(extents=size)
        part.apply_translation(centre)
        parts.append(part)
    path = tmp_path / "target.obj"
    trimesh.util.concatenate(parts).export(path)
    K = np.array([[410., 0, 157.3], [0, 415., 120.2], [0, 0, 1.]])
    tracker = pose.FoundationPoseTracker(str(path), runtime="pytorch", startup_timeout_s=90)
    try:
        for i in range(3):
            expected = np.eye(4)
            expected[:3, :3] = Rotation.from_euler("xyz", [12, -23, 27 + i * 2], degrees=True).as_matrix()
            expected[:3, 3] = [.027 + i * .004, -.019, .53 + i * .003]
            bgr, depth, mask = render_pose_fixture(K, (240, 320), expected, boxes)
            assert mask.sum() > 2000
            actual = tracker.register(bgr, depth, mask, K) if i == 0 else tracker.track(bgr, depth, K)
            error_mm = 1000 * np.linalg.norm(actual[:3, 3] - expected[:3, 3])
            error_deg = pose.rot_deg(actual[:3, :3], expected[:3, :3])
            assert error_mm < 12 and error_deg < 12, (i, error_mm, error_deg)
        with pytest.raises(pose.PoseEstimationError, match="too little valid target depth"):
            tracker.register(bgr, np.zeros_like(depth), mask, K)
        assert tracker.pose is None
        recovered = tracker.register(bgr, depth, mask, K)
        assert np.linalg.norm(recovered[:3, 3] - expected[:3, 3]) < .012
        assert pose.rot_deg(recovered[:3, :3], expected[:3, :3]) < 12
    finally:
        tracker.close()


def pose_packet(header, transform=None):
    body = json.dumps(header).encode()
    payload = b"" if transform is None else np.asarray(transform, dtype="<f4").tobytes()
    return struct.pack("<I", len(body)) + body + payload


def pose_client(monkeypatch, tmp_path, responses):
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.touch()
    monkeypatch.setattr(pose, "FP_PY", python)
    startup = pose_packet({"ok": True, "runtime": "pytorch"}) + pose_packet({"ok": True, "extents": [.1, .04, .01]})
    worker = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(startup + responses))
    worker.poll.return_value = None
    monkeypatch.setattr(pose.subprocess, "Popen", Mock(return_value=worker))
    return pose.FoundationPoseTracker(str(tmp_path / "test.obj")), worker


def test_pose_client_returns_known_transforms_and_can_register_after_lost_track(monkeypatch, tmp_path):
    registered = [[0, -1, 0, .11], [1, 0, 0, -.04], [0, 0, 1, .62], [0, 0, 0, 1]]
    regained = [[1, 0, 0, .13], [0, 1, 0, -.03], [0, 0, 1, .64], [0, 0, 0, 1]]
    responses = (pose_packet({"ok": True, "ms": 7}, registered)
                 + pose_packet({"ok": False, "error": "target lost"})
                 + pose_packet({"ok": True, "ms": 9}, regained))
    tracker, worker = pose_client(monkeypatch, tmp_path, responses)
    bgr = np.full((2, 3, 3), [11, 22, 33], np.uint8)
    depth = np.array([[np.nan, .5, .5], [.5, .5, .5]], np.float32)
    mask = np.array([[0, 1, 1], [1, 1, 1]], bool)
    K = np.array([[300, 0, 1], [0, 300, 1], [0, 0, 1]])
    try:
        np.testing.assert_allclose(tracker.register(bgr, depth, mask, K), registered)
        with pytest.raises(pose.PoseEstimationError, match="track failed: target lost"):
            tracker.track(bgr, depth, K)
        assert tracker.pose is None
        np.testing.assert_allclose(tracker.register(bgr, depth, mask, K), regained)
        np.testing.assert_allclose(tracker.pose, regained)
        assert tracker.last_ms == 9
    finally:
        tracker.close()
    wire = io.BytesIO(worker.stdin.getvalue())
    for cmd, iters in [("set_mesh", None), ("register", 5), ("track", 2), ("register", 5), ("quit", None)]:
        length, = struct.unpack("<I", wire.read(4))
        header = json.loads(wire.read(length))
        assert header["cmd"] == cmd
        if iters is not None:
            assert header == {"cmd": cmd, "h": 2, "w": 3, "K": K.tolist(), "iters": iters}
            assert wire.read(18) == bytes([33, 22, 11]) * 6
            np.testing.assert_array_equal(np.frombuffer(wire.read(24), "<f4"), [0, .5, .5, .5, .5, .5])
            if cmd == "register":
                assert wire.read(6) == mask.astype(np.uint8).tobytes()
    assert not wire.read()


@pytest.mark.parametrize("field,value", [((0, 0), -1), ((1, 3), np.nan), ((2, 3), -1), ((3, 0), .2)],
                         ids=["reflected", "non-finite", "behind-camera", "non-rigid"])
def test_pose_client_rejects_invalid_transform(monkeypatch, tmp_path, field, value):
    invalid = np.eye(4)
    invalid[2, 3] = .5
    invalid[field] = value
    tracker, _ = pose_client(monkeypatch, tmp_path, pose_packet({"ok": True, "ms": 7}, invalid))
    tracker.pose = np.eye(4)
    try:
        with pytest.raises(pose.PoseEstimationError, match="returned an invalid transform"):
            tracker.track(np.zeros((2, 3, 3), np.uint8), np.ones((2, 3), np.float32), np.eye(3))
        assert tracker.pose is None
    finally:
        tracker.close()


def conveyor_fixture(tracker, detections, depth):
    conveyor = ConveyorPerception.__new__(ConveyorPerception)
    conveyor.segment = Mock(side_effect=detections)
    conveyor.depth_model = Mock(last_ms=1)
    conveyor.depth_model.depth.return_value = (depth, None)
    conveyor.want_grasps, conveyor.T_body_cam = False, None
    conveyor.tracker, conveyor.track_class = tracker, "target"
    return conveyor


def test_pose_conveyor_reacquires_after_lost_track(stereo_params):
    frame = np.zeros((4, 8, 3), np.uint8)
    depth = np.ones((4, 8), np.float32)
    detections = (["target", "other"], np.array([.8, .99]), np.array([[0, 0, 8, 4], [0, 0, 1, 1]]),
                  np.stack([np.ones((4, 8), bool), np.eye(4, 8, dtype=bool)]))
    no_detections = ([], np.zeros(0), np.zeros((0, 4)), np.zeros((0, 4, 8), bool))
    reacquired = np.eye(4)
    reacquired[0, 3] = .13
    tracker = Mock(pose=np.eye(4))
    tracker.track.side_effect = pose.PoseEstimationError("target lost")
    tracker.register.return_value = reacquired
    conveyor = conveyor_fixture(tracker, [no_detections, detections], depth)

    lost = conveyor.process(frame, frame, stereo_params)
    assert lost.pose_cam is None
    assert tracker.pose is None
    found = conveyor.process(frame, frame, stereo_params)
    tracker.track.assert_called_once()
    tracker.register.assert_called_once()
    np.testing.assert_array_equal(tracker.register.call_args.args[2], detections[3][0])
    np.testing.assert_array_equal(found.pose_cam, reacquired)


def test_pose_conveyor_retries_registration_after_depth_recovers(stereo_params):
    frame = np.zeros((4, 8, 3), np.uint8)
    depth = np.ones((4, 8), np.float32)
    target = (["target"], np.array([.9]), np.array([[0, 0, 8, 4]]), np.ones((1, 4, 8), bool))
    tracker = Mock(pose=np.eye(4))
    tracker.track.side_effect = pose.PoseEstimationError("lost")
    acquired = np.eye(4)
    acquired[2, 3] = .5
    tracker.register.side_effect = [pose.PoseEstimationError("registration failed"), acquired]
    conveyor = conveyor_fixture(tracker, [target, target, target], depth)
    conveyor.depth_model.depth.side_effect = [(depth, None), (np.zeros_like(depth), None), (depth, None)]

    assert conveyor.process(frame, frame, stereo_params).pose_cam is None
    tracker.register.assert_called_once()  # re-detection was already present on the lost frame
    assert conveyor.process(frame, frame, stereo_params).pose_cam is None
    tracker.register.assert_called_once()  # no valid target depth on this frame
    np.testing.assert_array_equal(conveyor.process(frame, frame, stereo_params).pose_cam, acquired)
    assert tracker.register.call_count == 2


def test_pose_conveyor_propagates_dead_worker(stereo_params):
    frame = np.zeros((4, 8, 3), np.uint8)
    empty = ([], np.zeros(0), np.zeros((0, 4)), np.zeros((0, 4, 8), bool))
    tracker = Mock(pose=np.eye(4))
    tracker.track.side_effect = EOFError("worker closed")
    conveyor = conveyor_fixture(tracker, [empty], np.ones((4, 8), np.float32))

    with pytest.raises(EOFError, match="worker closed"):
        conveyor.process(frame, frame, stereo_params)
    tracker.register.assert_not_called()
