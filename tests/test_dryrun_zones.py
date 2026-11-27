"""The live path refuses the named 2026-11-27 dry-run extensions; only a dry run may use them."""
import pytest

from pipeline.autonomy import DRYRUN_PICK_ZONE_1127, DRYRUN_PLACE_ZONE_1127, DEFAULT_WORKSPACE
from pipeline import skills as S


def test_pick_extension_refused_by_a_live_backend():
    with pytest.raises(ValueError, match="dry-run extension"):
        S.RealBackend(executor=None, perceive=None, hand_eye=None, world=None, arm="left",
                      plan_only=False, box=DRYRUN_PICK_ZONE_1127)


def test_pick_extension_allowed_in_a_dry_run():
    rb = S.RealBackend(executor=None, perceive=None, hand_eye=None, world=None, arm="left",
                       plan_only=True, box=DRYRUN_PICK_ZONE_1127)
    assert rb.box is DRYRUN_PICK_ZONE_1127


def test_approved_workspace_is_never_dry_run_only():
    assert DEFAULT_WORKSPACE.dry_run_only is False
    assert DRYRUN_PICK_ZONE_1127.dry_run_only is True
    assert DRYRUN_PLACE_ZONE_1127.dry_run_only is True


def test_place_extension_refused_without_dry_run():
    from pipeline.curobo_pick import CuroboPickExecutor

    ex = object.__new__(CuroboPickExecutor)
    ex.dry_run = False
    ex.place_zone = DRYRUN_PLACE_ZONE_1127
    ex.place_zone_name = DRYRUN_PLACE_ZONE_1127.name
    from pipeline import place_box as pb

    ex.place_plan = pb.PlacePlan(ok=False)
    plan = ex.plan_place(None, None)
    assert plan.ok is False and plan.code == "outside_workspace"
    assert "for dry runs only" in plan.reason


# --- the user-approved live extension for the rearranged 2026-11-27 layout (Bunty 8d184409) ---------------
from pipeline.autonomy import LIVE_ZONE_1127_REARRANGED as LIVE


def test_live_extension_bounds_are_exactly_the_approved_ones():
    assert (LIVE.xmax, LIVE.ymin, LIVE.zmax) == (0.39, -0.08, 0.475)
    # nothing else changes
    assert (LIVE.xmin, LIVE.ymax, LIVE.zmin, LIVE.frame) == (DEFAULT_WORKSPACE.xmin, DEFAULT_WORKSPACE.ymax,
                                                            DEFAULT_WORKSPACE.zmin, DEFAULT_WORKSPACE.frame)
    assert LIVE.dry_run_only is False and "user-approved live extension" in LIVE.name
    assert DEFAULT_WORKSPACE.xmax == 0.33 and DEFAULT_WORKSPACE.ymin == -0.06 and DEFAULT_WORKSPACE.zmax == 0.45


@pytest.mark.parametrize("xyz", [(0.39, 0.10, 0.30), (0.30, -0.08, 0.30), (0.30, 0.10, 0.475),
                                 (0.39, -0.08, 0.475), (0.16, 0.36, 0.15)])
def test_live_extension_accepts_its_bounds(xyz):
    assert LIVE.contains(xyz) and LIVE.reject_reason(xyz) is None


@pytest.mark.parametrize("xyz", [(0.3901, 0.10, 0.30), (0.30, -0.0801, 0.30), (0.30, 0.10, 0.4751),
                                 (0.40, -0.16, 0.55), (0.1599, 0.10, 0.30), (0.30, 0.3601, 0.30),
                                 (0.30, 0.10, 0.1499)])
def test_live_extension_refuses_anything_outside(xyz):
    assert not LIVE.contains(xyz) and "outside workspace" in LIVE.reject_reason(xyz)


def test_live_extension_allowed_on_a_live_backend():
    rb = S.RealBackend(executor=None, perceive=None, hand_eye=None, world=None, arm="left",
                       plan_only=False, box=LIVE)
    assert rb.box is LIVE


def _live_executor(zone):
    from pipeline.curobo_pick import CuroboPickExecutor
    from pipeline import place_box as pb

    ex = object.__new__(CuroboPickExecutor)
    ex.dry_run = False
    ex.place_zone, ex.place_zone_name = zone, zone.name
    ex.place_plan = pb.PlacePlan(ok=False)
    return ex


def test_live_place_refuses_the_dry_run_extension_but_not_the_live_one():
    assert _live_executor(DRYRUN_PLACE_ZONE_1127).plan_place(None, None).code == "outside_workspace"
    # the live extension passes the dry-run gate and goes on to plan (here it fails later on the None inputs,
    # not on the zone gate)
    ex = _live_executor(LIVE)
    try:
        plan = ex.plan_place(None, None)
        assert "for dry runs only" not in (plan.reason or "")
    except Exception as exc:  # noqa: BLE001 -- planning on None inputs; the zone gate was passed
        assert "dry runs only" not in str(exc)


def test_live_place_target_outside_the_live_extension_is_refused():
    import numpy as np

    for p in ((0.3901, -0.07, 0.40), (0.35, -0.0801, 0.40), (0.35, -0.07, 0.4751)):
        T = np.eye(4)
        T[:3, 3] = p
        assert not LIVE.contains(T[:3, 3])
