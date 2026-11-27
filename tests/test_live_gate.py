"""Live mode: the dry-run gate, the harness refusals, and plan-before-move on the harness's live backend.
Offline: no camera, no ROS, no robot."""
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    sys.path.insert(0, str(p))

from pipeline.autonomy import DRYRUN_PLACE_ZONE_1127, LIVE_ZONE_1127_REARRANGED as Z  # noqa: E402
from pipeline.live_gate import check_live_gate  # noqa: E402

KEY = {"x": 0.3636, "y": -0.0305, "yaw_deg": -4.5, "rim_z": 0.354, "inner_l": 0.345, "inner_w": 0.101}


def _trial(i, ok=True, pre_z=0.4625, motion=0, zone=Z.name):
    return {"trial": f"T{i:02d}", "ok": ok, "dry_run": True, "motion_sent": motion,
            "zones": {"pick": zone, "place": zone}, "grasp": {"tcp_xyz": [0.30, 0.14, 0.25]},
            "place": {"target": {"pre_tcp": [0.38, -0.02, pre_z], "release_tcp": [0.38, -0.02, pre_z - 0.08]},
                      "tried": []}}


def _gate(tmp, n=10, when=None, key=KEY, pf="OK", **kw):
    when = when or datetime.now()
    d = tmp / (when.strftime("%Y%m%d_%H%M%S") + "_gate")
    d.mkdir()
    for i in range(1, n + 1):
        (d / f"T{i:02d}.json").write_text(json.dumps(_trial(i, **kw)))
    (d / "session.json").write_text(json.dumps({"drop_map": {"box_key": key}, "preflight": {"verdict": pf}}))
    return d


def test_gate_passes_on_ten_clean_trials(tmp_path):
    g = check_live_gate(_gate(tmp_path), Z, KEY)
    assert g.ok, g.reasons
    assert g.evidence["min_margin_mm"]["z"] == pytest.approx(12.5, abs=0.05)


@pytest.mark.parametrize("kw,needle", [
    ({"n": 9}, "need 10"),
    ({"ok": False}, "failed"),
    ({"pre_z": 0.4705}, "closer than 5 mm"),          # 4.5 mm under z 0.475
    ({"motion": 3}, "motion sent"),
    ({"key": {**KEY, "x": KEY["x"] + 0.01}}, "box moved"),
    ({"pf": "NOT OK"}, "preflight"),
    ({"when": datetime(2026, 11, 26, 9, 0, 0)}, "older"),
])
def test_gate_refuses(tmp_path, kw, needle):
    g = check_live_gate(_gate(tmp_path, **kw), Z, KEY, now=time.time())
    assert not g.ok and any(needle in r for r in g.reasons), g.reasons


def test_gate_refuses_a_dry_run_only_zone(tmp_path):
    g = check_live_gate(_gate(tmp_path, zone=DRYRUN_PLACE_ZONE_1127.name), DRYRUN_PLACE_ZONE_1127, KEY)
    assert not g.ok and any("not approved for motion" in r for r in g.reasons)


def test_harness_refuses_live_without_the_gate_before_touching_camera_or_robot(monkeypatch):
    import pick_place_trials as PPT

    def boom(*a, **k):
        raise AssertionError("must not be reached")

    monkeypatch.setattr("pipeline.perception_client.server_available", boom)
    assert PPT.main(["--live", "--live-session", "1"]) == 2                       # no --dry-gate
    assert PPT.main(["--live", "--live-session", "3", "--dry-gate", "x"]) == 2    # one trial per run
    assert PPT.main(["--live", "--captures", "a", "--dry-gate", "x"]) == 2         # recorded captures
    assert PPT.main(["--live", "--live-session", "1", "--dry-gate", "x", "--dryrun-zone-ext"]) == 2


def test_harness_live_backend_refused_drop_means_no_executed_grasp(monkeypatch):
    """The harness's live backend (make_live_backend) plans the drop before the grasp moves: refused -> nothing."""
    import pick_place_trials as PPT
    import run_instruction as RI
    from pipeline import skills as S
    from test_full_set_live import CuroboLike, backend

    ex = CuroboLike(drop_ok=[False])
    rb = backend(ex)
    rb.plan_only = True                                   # make_live_backend must switch it off
    rb.full_set = False                                   # ... and switch plan-before-move on
    monkeypatch.setattr(RI, "build_real_backend", lambda *a, **k: (rb, ex, None))
    monkeypatch.setattr(RI, "_pick_box", lambda scene, zone: zone)
    live = SimpleNamespace(get=lambda: None)
    real, executor, _ = PPT.make_live_backend(SimpleNamespace(), rb.world, live, lambda *_: None, Z, Z, "remote.")
    assert real.plan_only is False and real.full_set is True and executor.place_zone is Z
    real.perceive.capture_fn = None                       # the fake perceiver is called directly
    with pytest.raises(S.SkillFailure):
        real.grasp("remote_control_1")
    assert [c for c in ex.calls if c[0] in ("move", "open", "close")] == []


def test_make_live_backend_refuses_dry_run_zones():
    import pick_place_trials as PPT

    with pytest.raises(SystemExit):
        PPT.make_live_backend(SimpleNamespace(), None, None, print, DRYRUN_PLACE_ZONE_1127, None, "r.")
