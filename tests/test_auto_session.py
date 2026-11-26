"""auto_session phase A end-to-end on a recorded run (no ROS, no hardware, no motion)."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "grasp_runs" / "20261101_075536"


def _load():
    spec = importlib.util.spec_from_file_location("auto_session", ROOT / "scripts" / "auto_session.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _recorded_scene(a, tmp_path):
    """Repo scene, but with the table height of the recorded run (RUN).

    ``config/static_scene.yaml`` measures the real table (0.2518 m after the 2026-11-10
    raise). These tests replay an older capture whose table fitted at 0.2128 m, and a
    capture may only refine the table within +-30 mm of the config, so the copy is set to
    that capture's own height first.
    """
    scene = tmp_path / "static_scene.yaml"
    t = (ROOT / "config" / "static_scene.yaml").read_text()
    scene.write_text(a.set_yaml_value(t, "top_z", "0.2128", "recorded run 2026-11-01"))
    return scene


def test_yaml_edit_keeps_structure():
    a = _load()
    t = (ROOT / "config" / "static_scene.yaml").read_text()
    t2 = a.set_yaml_value(t, "x_near", "0.221", "camera")
    assert "  x_near: 0.221  # camera" in t2
    assert t2.count("x_near:") == t.count("x_near:")


@pytest.mark.skipif(not (RUN / "depth.npy").is_file(), reason="recorded run not present")
def test_phase_a_dry_run(tmp_path, monkeypatch):
    a = _load()
    scene = _recorded_scene(a, tmp_path)
    monkeypatch.setattr(a, "SCENE_YAML", scene)
    monkeypatch.setattr(a, "OUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(a.Session, "run", lambda self, cmd, env=None, timeout=None: 0)
    monkeypatch.setattr(a, "detect_llm", lambda s: {})
    monkeypatch.setattr(a, "ensure_stream", lambda s, j: True)
    monkeypatch.setattr(a.subprocess, "run", lambda *x, **k: None)
    monkeypatch.setattr(a.subprocess, "Popen", lambda *x, **k: None)
    import pipeline.perceive as perceive
    monkeypatch.setattr(perceive, "capture", lambda prompt, jetson=None: RUN)
    # the recorded object is an 11 mm TV remote: below the fingertip clearance for a
    # straight-down grasp on this table, so relax the workspace floor for this test only
    import pipeline.table_guard as tg
    monkeypatch.setattr(tg, "workspace_zmin", lambda scene: 0.20)
    before = scene.read_bytes()
    rc = a.main(["--dry-run", "--instruction", "go to the home position"])
    assert rc == 0
    # A3 measures the table for this run only (2026-11-26): the config is never written
    assert scene.read_bytes() == before
    rt = json.loads(next((tmp_path / "out").glob("*/table_run.json")).read_text())
    assert rt["ok"] and abs(rt["top_z"] - 0.2128) <= 0.015      # within the init's own limit of the config
    summ = next((tmp_path / "out").glob("*/summary.md")).read_text()
    assert "config untouched" in summ and "best grasp:" in summ and "dry run" in summ
    fb = json.loads(next((tmp_path / "out").glob("*/fallback_plans.json")).read_text())
    # the recorded run contains the remote but no tape: no built-in put-on plan can be made
    assert a.HOME in fb and a.DEFAULT_PICK not in fb


@pytest.mark.skipif(not (RUN / "depth.npy").is_file(), reason="recorded run not present")
def test_thin_remote_is_grasped_at_the_safe_floor(tmp_path, monkeypatch):
    """The 11 mm remote is no longer refused: the grasp is raised to the lowest height
    at which the fingertip pads clear the table, and that pose passes the table guard."""
    a = _load()
    scene = _recorded_scene(a, tmp_path)
    monkeypatch.setattr(a, "SCENE_YAML", scene)
    monkeypatch.setattr(a, "OUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(a.Session, "run", lambda self, cmd, env=None, timeout=None: 0)
    monkeypatch.setattr(a, "detect_llm", lambda s: {})
    monkeypatch.setattr(a, "ensure_stream", lambda s, j: True)
    monkeypatch.setattr(a.subprocess, "run", lambda *x, **k: None)
    monkeypatch.setattr(a.subprocess, "Popen", lambda *x, **k: None)
    import pipeline.perceive as perceive
    monkeypatch.setattr(perceive, "capture", lambda prompt, jetson=None: RUN)
    assert a.main(["--dry-run", "--instruction", "go to the home position"]) == 0
    summ = next((tmp_path / "out").glob("*/summary.md")).read_text()
    assert "best grasp: remote_control_1" in summ


@pytest.mark.skipif(not (RUN / "depth.npy").is_file(), reason="recorded run not present")
def test_put_on_stops_when_the_tape_is_not_seen(tmp_path, monkeypatch):
    a = _load()
    scene = _recorded_scene(a, tmp_path)
    monkeypatch.setattr(a, "SCENE_YAML", scene)
    monkeypatch.setattr(a, "OUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(a.Session, "run", lambda self, cmd, env=None, timeout=None: 0)
    monkeypatch.setattr(a, "detect_llm", lambda s: {})
    monkeypatch.setattr(a, "ensure_stream", lambda s, j: True)
    monkeypatch.setattr(a.subprocess, "run", lambda *x, **k: None)
    monkeypatch.setattr(a.subprocess, "Popen", lambda *x, **k: None)
    monkeypatch.setattr(a, "ensure_stream", lambda s, j: True)
    import pipeline.perceive as perceive
    monkeypatch.setattr(perceive, "capture", lambda prompt, jetson=None: RUN)
    assert a.main(["--dry-run"]) == 5          # default task: remote onto the tape; no tape in this run
    assert "need to see both objects" in next((tmp_path / "out").glob("*/summary.md")).read_text()


def test_fallback_plan_for_put_on():
    a = _load()
    fb = a.fallback_plans("put the remote on top of the cello tape", ["remote_control_1"],
                          ["remote_control_1", "tape_2"])
    plan = fb["put the remote on top of the cello tape"][0]["plan"]
    assert [c["skill"] for c in plan] == ["scan", "grasp", "lift", "place_on", "home"]
    assert plan[1]["args"]["object"] == "remote_control_1" and plan[3]["args"]["support"] == "tape_2"
