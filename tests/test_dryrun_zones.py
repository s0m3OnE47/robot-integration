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
