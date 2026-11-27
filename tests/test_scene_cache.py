"""Scene-keyed cache thresholds: a small scene shift matches; a genuine move does not."""
import math

from pipeline.scene_cache import scene_key, matches, POS_M


def _objects(rx=0.352, ry=0.145, bx=0.390, by=-0.025):
    return {
        "remote_control_1": {"label": "remote_control_1", "xyz": [rx, ry, 0.248], "yaw_rad": 0.12, "top_z": 0.251},
        "box_2": {"label": "box_2", "xyz": [bx, by, 0.345], "yaw_rad": 0.05, "top_z": 0.3447},
    }


def test_small_scatter_matches():
    a = scene_key(_objects())
    b = scene_key(_objects(rx=0.352 + 0.001, ry=0.145 - 0.001, by=-0.025 + 0.001))
    assert matches(a, b)


def test_moved_remote_misses():
    a = scene_key(_objects())
    b = scene_key(_objects(rx=0.389, ry=-0.136))       # the 11:10 scene
    assert not matches(a, b)


def test_moved_box_misses():
    a = scene_key(_objects())
    b = scene_key(_objects(bx=0.390 + 0.035))
    assert not matches(a, b)


def test_yaw_beyond_threshold_misses():
    a = scene_key(_objects())
    o = _objects(); o["box_2"]["yaw_rad"] = 0.05 + math.radians(3.0)
    assert not matches(a, scene_key(o))


def test_label_change_misses():
    a = scene_key(_objects())
    o = _objects(); o["box_2"]["label"] = "another_box"; o["another_box"] = o.pop("box_2")
    assert not matches(a, scene_key(o))


def test_threshold_is_millimetres():
    assert 0.0 < POS_M <= 0.005
