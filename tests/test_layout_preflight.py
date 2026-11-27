"""Layout preflight: verdicts and suggestions (no planners, no camera)."""
import json
import math

import pytest

from pipeline import layout_preflight as LP
from pipeline.autonomy import DEFAULT_WORKSPACE as STOCK, LIVE_ZONE_1127_REARRANGED as EXT
from pipeline.place_box import BoxGeometry

ZONES = {"stock": STOCK, "extension": EXT}
MEAS = {"brightness": 126.0, "table_ok": True,
        "remote": {"centre_xy": [0.295, 0.146], "x_extent": [0.232, 0.358], "y_extent": [0.123, 0.169]},
        "box": {"centre_xy": [0.349, -0.017]}, "gap_remote_box_m": 0.087}


def _rec(ok=True, stage=None, grasp=(0.30, 0.14, 0.25), pre=(0.346, -0.011, 0.452), rel=(0.346, -0.011, 0.372)):
    return {"ok": ok, "stage": stage, "reason": "x", "grasp": {"tcp_xyz": list(grasp)},
            "place": {"target": {"pre_tcp": list(pre), "release_tcp": list(rel)},
                      "tried": [{"release_tcp": list(rel), "via_tcp": [0.30, 0.14, 0.452]}]}}


def _box(x=0.349, y=-0.017, rim=0.354):
    return BoxGeometry(box_id="box", centre_xyz=(x, y, rim), yaw_rad=math.radians(5.3), inner_l_m=0.345,
                       inner_w_m=0.101, wall_m=0.005, floor_z=0.245, rim_z=rim)


def test_ok_in_extension_with_margins():
    v = LP.verdict(MEAS, _rec(), ZONES, box=_box())
    assert v["ok"] and v["zone_used"] == "extension" and not v["moves"]
    assert v["zones"]["extension"]["min"]["z"] == pytest.approx(0.475 - 0.452)
    assert not v["zones"]["stock"]["fits_with_margin"]           # pre-release z 0.452 > 0.45


def test_under_5mm_to_a_limit_is_not_ok():
    v = LP.verdict(MEAS, _rec(pre=(0.346, -0.011, 0.471)), ZONES, box=_box())
    assert not v["ok"] and any("extension" in r for r in v["reasons"])


def test_dark_and_table_and_missing():
    assert LP.verdict({"dark": "too dark"}, None, ZONES)["moves"] == ["switch the room lights on"]
    v = LP.verdict({"table_ok": False, "table_reason": "5.7 mm"}, None, ZONES)
    assert not v["ok"] and "table check refused" in v["reasons"][0]
    assert "remote" in LP.verdict({"table_ok": True, "box": {}}, None, ZONES)["moves"][0]


def test_remote_too_close_to_box():
    m = dict(MEAS, gap_remote_box_m=0.040)
    v = LP.verdict(m, _rec(), ZONES, box=_box())
    assert not v["ok"] and any("further from the box" in s for s in v["moves"])


def test_remote_beyond_reach_suggests_toward_robot():
    m = dict(MEAS, remote=dict(MEAS["remote"], x_extent=[0.30, 0.43]))
    v = LP.verdict(m, _rec(ok=False, stage="grasp"), ZONES, box=_box())
    assert any("remote ~5 cm toward the robot" in s for s in v["moves"]), v["moves"]


def test_box_out_of_zone_suggests_a_shift_and_tall_box_flagged():
    far = _box(x=0.60, y=-0.017)
    v = LP.verdict(MEAS, _rec(ok=False, stage="place_in"), ZONES, box=far)
    assert any("box" in s and "toward the robot" in s for s in v["moves"]), v["moves"]
    tall = _box(rim=0.40)
    assert LP.drop_zone_shift(tall, EXT)["z_over_m"] > 0
    v = LP.verdict(MEAS, _rec(ok=False, stage="place_in"), ZONES, box=tall)
    assert any("lower box" in s for s in v["moves"])


def test_nearest_ok_layout_suggestion(tmp_path):
    p = tmp_path / "ok.json"
    LP.record_ok({"box": {"centre_xy": [0.349, -0.017], "inner_lw_mm": [345.0, 101.0], "rim_z": 0.354}}, "s1", path=p)
    sh = LP.nearest_ok_box_shift(_box(x=0.409), path=p)
    assert sh["shift_xy_m"][0] == pytest.approx(-0.060, abs=1e-6)
    assert LP.describe_shift("box", *sh["shift_xy_m"]) == ["move the box ~6 cm toward the robot"]
    assert LP.nearest_ok_box_shift(_box(rim=0.40), path=p) is None      # a different (taller) box: no match


def test_summary_line_marks_estimates():
    v = LP.verdict(dict(MEAS, gap_remote_box_m=0.04), _rec(), ZONES, box=_box())
    assert LP.summary_line(v).startswith("Layout preflight: NOT OK") and "(estimate)" in LP.summary_line(v)


def test_noisy_depth_blames_lighting_not_the_remote():
    m = dict(MEAS, phantom_points_near_remote=900)
    v = LP.verdict(m, _rec(ok=False, stage="grasp"), ZONES, box=_box())
    assert not v["ok"] and any("noisy" in r for r in v["reasons"]) and "lighting" in v["moves"][0]
    m = dict(MEAS, phantom_points_near_remote=100)
    assert "noisy" not in " ".join(LP.verdict(m, _rec(ok=False, stage="grasp"), ZONES, box=_box())["reasons"])


def test_misread_box_is_reported_from_the_sessions_own_frames():
    m = dict(MEAS, box={"centre_xy": [0.377, -0.035], "inner_lw_mm": [295.0, 53.0], "rim_z": 0.357,
                        "spread": {"inner_l_mm": 18.0, "inner_w_mm": 44.0, "centre_x_mm": 3.0, "centre_y_mm": 16.0}})
    v = LP.verdict(m, _rec(ok=False, stage="place_in"), ZONES, box=_box())
    assert not v["ok"] and any("misread" in r for r in v["reasons"]), v
    m["box"]["spread"] = {"inner_l_mm": 4.0, "inner_w_mm": 3.0, "centre_x_mm": 1.0, "centre_y_mm": 1.0}
    v = LP.verdict(m, _rec(ok=False, stage="place_in"), ZONES, box=_box())
    assert not any("misread" in r for r in v["reasons"])         # a different size alone is not a misread


def test_table_watch_trip_blames_the_camera_not_the_layout():
    r = _rec(ok=False, stage="grasp")
    r["reason"] = "table watch before the grasp descent: tilt changed 0.72 deg (limit 0.5)"
    v = LP.verdict(MEAS, r, ZONES, box=_box())
    assert not v["ok"] and "nothing to move" in v["moves"][0]
