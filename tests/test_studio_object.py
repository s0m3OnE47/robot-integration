import json
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import object_height, place_box
from pipeline.pick_target import object_name, preview, ConfirmedTarget
from studio import real_pick as rp
from studio.engine import Engine


@pytest.mark.parametrize("value", [None, "", " ", "-flag", "x"*81, "mouse.", "x\ny", "mouse; id", "a/b", "$TERM", "🐭"])
def test_name(value):
    with pytest.raises(ValueError):
        object_name(value)


def test_mouse():
    assert object_name("  USB-C   mouse 2 ") == "USB-C mouse 2"
    for mode in ("approach", "full"):
        a = rp.pickup_args(mode, "mouse")
        assert a[a.index("--instruction")+1] == "pick up the mouse"
        assert a[a.index("--prompt")+1] == "mouse."
        assert ("--stop-at" in a) == (mode == "approach")
        assert "--studio-pick" in a and "--llm" in a and "none" in a
    run = dict(source="live", prompt="mouse.", finished=time.time(), stages={"plan": {"status": "done"}})
    assert rp.dry_run_ok(run, name="mouse")["ok"]
    for wrong in ("remote control.", "mouse pad.", "mouse. box.", "mouse.."):
        assert not rp.dry_run_ok(dict(run, prompt=wrong), name="mouse")["ok"]
    engine = object.__new__(Engine)
    engine.real = rp.RealPick(print, lambda: None)
    engine.real.accept("full", "mouse")
    engine.run = dict(run, prompt="remote control.")
    engine.start_services = engine._start_planner = lambda: None
    engine.jobs = NS(empty=lambda: True)
    engine.services = {}
    engine._run = lambda **kwargs: engine.run.update(**kwargs)
    engine._live_dry_run()
    assert engine.run["prompt"] == "mouse."
    assert rp.pickup_guard.refusal() in engine.real.refusal("full", {}, run)


def test_no_remote_size_for_mouse(monkeypatch):
    seen = []
    def height(*args, known_height_m, **kwargs):
        seen.append(known_height_m)
        return {"ok": False}
    monkeypatch.setattr(object_height, "object_height", height)
    object_height.seg_info_heights({"1": {"label": "mouse"}}, None, np.ones((1,1)), None, None, 0.)
    assert seen == [None] and place_box.known_dims("mouse") is None
    assert place_box.known_dims("remote control") is not None


def test_preview_and_refusal_if_different(tmp_path):
    import cv2
    root = tmp_path / "20261228_090000"
    (root / "sam2").mkdir(parents=True)
    img = np.zeros((60, 100, 3), np.uint8)
    cv2.imwrite(str(root / "left.png"), img)
    seg = np.zeros(img.shape[:2])
    seg[20:40, 70:90] = 2
    np.save(root / "sam2/segmap.npy", seg)
    boxes = [[10, 20, 30, 40], [70, 20, 90, 40]]
    meta = dict(labels=["mouse"]*2, confidences=[.95, .82], boxes_xyxy=boxes)
    (root / "meta.json").write_text(json.dumps(meta))
    candidates = [NS(seg_id="2"), NS(seg_id="1")]
    t = preview(root, root, "mouse", candidates)
    assert (t["count"], t["segment"], t["score"]) == (2, 2, .82)
    assert cv2.imread(str(root / "target.png"))[20, 80].tolist() == [0,255,255]
    with pytest.raises(ValueError):
        preview(root, root, "remote control", candidates)
    def capture(*a, **kw):
        return NS(candidates=candidates, run_dir=root, segments={"2": {"xyz": [0,0,0]}})
    guarded = ConfirmedTarget(capture, t)
    assert guarded("", attempt=1, purpose="pick").candidates == candidates[:1]
    boxes.reverse()
    (root / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="changed"):
        guarded("", attempt=1, purpose="pick")
    runner = rp.RealPick(print, lambda: None)
    runner.accept("full", "mouse")
    runner.needs_preview, runner.proc = True, object()
    runner.set(phase="waiting_go")
    assert runner.go() and runner.go(target=t["token"])
    runner._line("STUDIO_TARGET " + json.dumps(t))
    assert "Confirm" in runner.go(target="old")
