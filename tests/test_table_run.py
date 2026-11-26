"""The per-run table never touches the config, and reaches the guards, MoveIt and run_instruction.

2026-11-26 hazard: a plane fit within +/-3 cm of the configured 0.2385 m took a box lid (0.225 m) for the
table while the desk had been lowered to 0.114 m, and auto_session A3 wrote it into config/static_scene.yaml.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "outputs" / "grasp_runs"
CAPS = [RUNS / c for c in ("20261112_130235", "20261112_130259", "20261112_130324")]
SCENE = ROOT / "config" / "static_scene.yaml"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_auto_session_has_no_config_write():
    src = (ROOT / "scripts" / "auto_session.py").read_text()
    assert "SCENE_YAML.write_text" not in src
    assert "\"--dynamic\"" not in src.split("def main", 1)[1]


@pytest.mark.skipif(not all((c / "depth.npy").is_file() for c in CAPS), reason="recorded runs not present")
def test_session_table_writes_only_the_session_file(tmp_path):
    a = _load("auto_session")
    before = SCENE.read_bytes()
    s = a.Session(tmp_path)
    rt = a.session_table(s, CAPS, tmp_path)
    assert SCENE.read_bytes() == before
    assert rt is not None and rt.ok, rt
    rec = json.loads((tmp_path / "table_run.json").read_text())
    assert abs(rec["top_z"] - rt.top_z) < 1e-9 and rec["spread_mm"] <= 3.0

    from pipeline.table_monitor import RunScene, load_run_table

    sc = RunScene(load_run_table(tmp_path / "table_run.json")).get()
    assert abs(sc.table_top_z - rt.top_z) < 1e-9


@pytest.mark.skipif(not (CAPS[0] / "depth.npy").is_file(), reason="recorded runs not present")
def test_session_table_refuses_and_stops(tmp_path):
    a = _load("auto_session")
    before = SCENE.read_bytes()
    s = a.Session(tmp_path)
    assert a.session_table(s, CAPS[:1], tmp_path) is None          # one capture: init needs three
    assert SCENE.read_bytes() == before
    assert "table init" in (tmp_path / "summary.md").read_text()


def test_run_instruction_refuses_a_refused_run_table(tmp_path):
    ri = _load("run_instruction")
    p = tmp_path / "table_run.json"
    p.write_text(json.dumps({"ok": False, "reason": "table 0.1143 m is -124 mm from the config", "top_z": 0.1143,
                             "tilt_deg": 0.2, "spread_mm": 1.0, "config_top_z": 0.2385, "delta_mm": -124.2}))
    with pytest.raises(SystemExit, match="REFUSING"):
        ri.run_scene(type("A", (), {"run_table": p, "scene": None})())


def test_run_instruction_uses_the_run_table(tmp_path):
    ri = _load("run_instruction")
    p = tmp_path / "table_run.json"
    p.write_text(json.dumps({"ok": True, "reason": "", "top_z": 0.2381, "tilt_deg": 0.6, "spread_mm": 2.6,
                             "config_top_z": 0.2385, "delta_mm": -0.4, "plane": [0.0, 0.0, 0.2381]}))
    sc = ri.run_scene(type("A", (), {"run_table": p, "scene": None})()).get()
    assert abs(sc.table_top_z - 0.2381) < 1e-9
    assert ri.run_scene(type("A", (), {"run_table": None, "scene": None})()) is None


def test_publisher_refuses_dynamic_with_a_run_table(tmp_path):
    pub = _load("publish_static_scene")
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"ok": True, "reason": "", "top_z": 0.2381, "tilt_deg": 0.6, "spread_mm": 2.6,
                             "config_top_z": 0.2385, "delta_mm": -0.4}))
    with pytest.raises(SystemExit):
        pub.main(["--watch", "--dynamic", "--run-table", str(p)])
