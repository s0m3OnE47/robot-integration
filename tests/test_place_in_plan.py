#!/usr/bin/env python3
"""Pick the remote and put it in the box: instruction -> bounded plan -> recovery.

No ROS, no CAN, no model. Plans come from :class:`pipeline.planner.TemplateProposer`
(or recorded proposals for the LLM path) and run on :class:`pipeline.skills.FakeBackend`.

    python3 -m pytest tests/test_place_in_plan.py -q
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import planner as P  # noqa: E402
from pipeline import skills as S  # noqa: E402

# Example scene (not measured): one remote, one open box, one tape roll.
OBJECTS = {
    "remote_control_2": {"label": "remote control", "xyz": [0.32, 0.18, 0.225], "width_m": 0.045},
    "box_3": {"label": "box", "xyz": [0.26, 0.26, 0.24], "top_z": 0.29, "graspable": False,
              "container": True},
    "tape_5": {"label": "tape", "xyz": [0.30, 0.05, 0.23], "graspable": False, "top_z": 0.25},
}
REGIONS = {"home": {"xyz": [0.30, 0.30, 0.30]}}
VARIANTS = (
    "pick up the remote and put it in the box",
    "place the remote inside the box",
    "drop the remote into the box",
    "grab the TV remote and drop it into the box.",
    "please put the remote control in the box",
)
PICK = ["nudge", "scan", "grasp"]          # push clear of the wall, re-perceive, grasp
BODY = PICK + ["verify_hold", "place_in", "verify_placed", "home"]


def world(objects=None, *, scan_age_s=None, held=None) -> S.WorldState:
    return S.WorldState.from_dict({"objects": objects if objects is not None else {},
                                   "regions": REGIONS, "scan_age_s": scan_age_s, "held": held})


def runner(script=None, scan_objects=None, w=None, proposer=None, **kw):
    pl = P.Planner(proposer or P.TemplateProposer(), log=lambda *_a: None, **kw)
    backend = S.FakeBackend(script=script or {}, scan_objects=OBJECTS if scan_objects is None else scan_objects)
    return pl, backend, P.PlanRunner(pl, backend, w or world(), log=lambda *_a: None)


def executed(report):
    return [r["call"]["skill"] for r in report.records]


class InstructionToPlanTest(unittest.TestCase):
    def test_variants_map_to_the_same_bounded_plan(self):
        for text in VARIANTS:
            with self.subTest(text=text):
                # A stale snapshot that already has the objects: full plan, scan first.
                plan = P.Planner(P.TemplateProposer(), log=lambda *_a: None).plan(
                    text, world(OBJECTS))
                self.assertEqual([c.skill for c in plan.calls], ["scan"] + BODY)
                self.assertEqual(plan.calls[1].args,
                                 {"object": "remote_control_2", "away_from": "box_3"})
                self.assertEqual(plan.calls[3].args, {"object": "remote_control_2"})
                self.assertEqual(plan.calls[5].args, {"container": "box_3"})
                self.assertEqual(plan.calls[6].args,
                                 {"object": "remote_control_2", "container": "box_3"})
                self.assertLessEqual(len(plan), P.MAX_PLAN_STEPS)
                self.assertFalse(plan.continues)

    def test_empty_world_scans_then_binds_once(self):
        for text in VARIANTS:
            with self.subTest(text=text):
                pl, _b, run = runner()
                report = run.run(text)
                self.assertTrue(report, report.reason)
                self.assertEqual(executed(report), ["scan"] + BODY)
                self.assertTrue(report.plans[0].continues)
                self.assertEqual(len(report.plans), 2)
                self.assertEqual(pl.continuations_used, 1)
                self.assertIsNone(run.world.held)
                self.assertEqual(run.world.placed, ("remote_control_2", "box_3"))

    def test_other_instructions_go_to_the_fallback(self):
        fb = P.ScriptedProposer([[{"skill": "scan", "args": {}}]])
        plan = P.Planner(P.TemplateProposer(fb), log=lambda *_a: None).plan(
            "scan the table", world(OBJECTS))
        self.assertEqual([c.skill for c in plan.calls], ["scan"])
        for text in ("put the remote in the box then go home", "don't put the remote in the box",
                     "put the remote on the tape"):
            self.assertIsNone(P.match_place_in(text), text)
        with self.assertRaises(P.ProposalError):
            P.TemplateProposer().propose(P.PlanningRequest("scan the table", {}))

    def test_box_not_seen_after_scan_is_rejected_without_motion(self):
        _pl, _b, run = runner(scan_objects={"remote_control_2": OBJECTS["remote_control_2"]})
        report = run.run(VARIANTS[0])
        self.assertEqual(report.status, "rejected")
        self.assertIn("no container matching 'box'", report.reason)
        self.assertEqual(executed(report), ["scan"])

    def test_two_remotes_are_ambiguous_not_guessed(self):
        objs = dict(OBJECTS, remote_control_7=dict(OBJECTS["remote_control_2"]))
        _pl, _b, run = runner(scan_objects=objs)
        report = run.run(VARIANTS[0])
        self.assertEqual(report.status, "rejected")
        self.assertIn("ambiguous", report.reason)
        self.assertEqual(executed(report), ["scan"])


class NonsenseRejectedTest(unittest.TestCase):
    W = world(OBJECTS, scan_age_s=1.0)

    def rejected(self, calls, needle, w=None, **kw):
        with self.assertRaises(P.PlanRejected) as ctx:
            P.build_plan(calls, world=w or self.W, **kw)
        self.assertIn(needle, " | ".join(ctx.exception.violations))

    def test_role_inversion_is_refused(self):
        _pl, _b, run = runner()
        report = run.run("put the box in the remote")
        self.assertEqual(report.status, "rejected")
        self.assertEqual(report.records, [])

    def test_place_in_before_grasp(self):
        self.rejected([{"skill": "place_in", "args": {"container": "box_3"}}], "nothing is held")

    def test_place_in_without_verify_hold(self):
        self.rejected([{"skill": "grasp", "args": {"object": "remote_control_2"}},
                       {"skill": "place_in", "args": {"container": "box_3"}}], "not verified")

    def test_place_in_into_the_held_object(self):
        self.rejected([{"skill": "grasp", "args": {"object": "remote_control_2"}},
                       {"skill": "verify_hold", "args": {"object": "remote_control_2"}},
                       {"skill": "place_in", "args": {"container": "remote_control_2"}}],
                      "inside itself")

    def test_place_in_into_a_non_container(self):
        objs = dict(OBJECTS, tape_5=dict(OBJECTS["tape_5"], container=False))
        self.rejected([{"skill": "grasp", "args": {"object": "remote_control_2"}},
                       {"skill": "verify_hold", "args": {"object": "remote_control_2"}},
                       {"skill": "place_in", "args": {"container": "tape_5"}}],
                      "not a container", w=world(objs, scan_age_s=1.0))

    def test_place_in_has_no_clearance_argument(self):
        self.rejected([{"skill": "grasp", "args": {"object": "remote_control_2"}},
                       {"skill": "verify_hold", "args": {"object": "remote_control_2"}},
                       {"skill": "place_in", "args": {"container": "box_3", "clearance_m": 0.0}}],
                      "unknown argument 'clearance_m'")
        self.assertEqual([a.name for a in S.SKILLS["place_in"].args], ["container"])
        self.assertFalse(S.SKILLS["place_in"].retryable)
        self.assertEqual(S.SKILLS["place_in"].rescan_retries, 0)

    def test_verify_placed_without_place_in(self):
        self.rejected([{"skill": "verify_placed",
                        "args": {"object": "remote_control_2", "container": "box_3"}}],
                      "last place_in was None")

    def test_verify_hold_of_something_not_held(self):
        self.rejected([{"skill": "verify_hold", "args": {"object": "remote_control_2"}}],
                      "not the held object")

    def test_fabricated_skill_and_length_bound(self):
        self.rejected([{"skill": "throw_into_box", "args": {"object": "remote_control_2"}}],
                      "unknown skill 'throw_into_box'")
        self.rejected([{"skill": "scan", "args": {}}] * 13, "the limit is 12")

    def test_continue_only_after_a_final_scan_and_only_once(self):
        self.rejected({"plan": [{"skill": "home", "args": {}}], "continue": True}, "'continue'")
        self.rejected({"plan": [{"skill": "scan", "args": {}}], "continue": True}, "'continue'",
                      allow_continue=False)


class RecoveryTest(unittest.TestCase):
    def test_failed_pick_is_re_perceived_and_retried_once(self):
        _pl, _b, run = runner(script={"grasp": [(False, "no_reachable_grasp", "x")]})
        report = run.run(VARIANTS[0])
        self.assertTrue(report, report.reason)
        self.assertEqual(executed(report), ["scan"] + PICK + ["scan"] + BODY)
        self.assertEqual(report.replans, 1)

    def test_second_pick_failure_goes_home_and_stops(self):
        pl, _b, run = runner(script={"grasp": [(False, "grasp_not_verified", "x")] * 5})
        report = run.run(VARIANTS[1])
        self.assertEqual(report.status, "aborted")
        self.assertEqual(executed(report), ["scan"] + PICK + ["scan"] + PICK + ["home", "abort"])
        self.assertLessEqual(pl.replans_used, P.MAX_REPLANS)

    def test_verify_hold_not_held_empties_the_hand_and_retries_the_pick(self):
        _pl, _b, run = runner(script={"verify_hold": [(False, "not_held", "jaws closed on nothing")]})
        report = run.run(VARIANTS[2])
        self.assertTrue(report, report.reason)
        self.assertEqual(executed(report),
                         ["scan"] + PICK + ["verify_hold", "scan"] + BODY)

    def test_uncertain_hold_stops_while_holding(self):
        _pl, _b, run = runner(script={"verify_hold": [(False, "hold_uncertain", "?")]})
        report = run.run(VARIANTS[0])
        self.assertEqual(report.status, "aborted")
        self.assertEqual(executed(report), ["scan"] + PICK + ["verify_hold", "abort"])
        self.assertIn("still holding 'remote_control_2'", report.reason)

    def test_failed_place_is_never_retried(self):
        backend = S.RetryingBackend(S.FakeBackend(
            script={"place_in": [(False, "unreachable", "guard refused the descent")]},
            scan_objects=OBJECTS), retries=2)
        pl = P.Planner(P.TemplateProposer(), log=lambda *_a: None)
        report = P.PlanRunner(pl, backend, world(), log=lambda *_a: None).run(VARIANTS[0])
        self.assertEqual(report.status, "aborted")
        skills = executed(report)
        self.assertEqual(skills.count("place_in"), 1)
        self.assertEqual(skills[-1], "abort")
        self.assertNotIn("home", skills)
        self.assertIn("still holding", report.reason)
        self.assertEqual(sum(1 for k, _c in backend.attempts if '"place_in"' in k), 1)

    def test_llm_cannot_re_issue_or_lower_a_failed_place(self):
        first = [{"skill": "scan", "args": {}},
                 {"skill": "grasp", "args": {"object": "remote_control_2"}},
                 {"skill": "verify_hold", "args": {"object": "remote_control_2"}},
                 {"skill": "place_in", "args": {"container": "box_3"}}]
        again = [{"skill": "scan", "args": {}},
                 {"skill": "place_in", "args": {"container": "box_3"}}]
        lower = [{"skill": "place_in", "args": {"container": "box_3", "clearance_m": 0.0}}]
        pl, _b, run = runner(script={"place_in": [(False, "unreachable", "x")]},
                             w=world(OBJECTS, scan_age_s=1.0),
                             proposer=P.ScriptedProposer([first, again, lower]), max_replans=1)
        report = run.run("put it away")
        self.assertEqual(report.status, "aborted")
        self.assertEqual(executed(report).count("place_in"), 1)
        self.assertIn("still holding", report.reason)

    def test_unverified_place_goes_home_without_a_second_place(self):
        _pl, _b, run = runner(script={"verify_placed": [(False, "not_in_container", "on the rim")]})
        report = run.run(VARIANTS[0])
        self.assertEqual(report.status, "aborted")
        self.assertEqual(executed(report), ["scan"] + BODY[:-1] + ["home", "abort"])
        self.assertIn("verify_placed failed", report.reason)


class NudgeTest(unittest.TestCase):
    W = world(OBJECTS, scan_age_s=1.0)

    def rejected(self, calls, needle):
        with self.assertRaises(P.PlanRejected) as ctx:
            P.build_plan(calls, world=self.W)
        self.assertIn(needle, " | ".join(ctx.exception.violations))

    def test_contract_has_no_push_geometry_and_no_retry(self):
        decl = S.SKILLS["nudge"]
        self.assertEqual([a.name for a in decl.args], ["object", "away_from"])
        self.assertFalse(decl.retryable)
        self.assertEqual(decl.rescan_retries, 0)
        self.assertEqual(decl.benign_codes, ("not_needed",))
        self.rejected([{"skill": "nudge", "args": {"object": "remote_control_2", "away_from": "box_3",
                                                   "distance_m": 0.05}}], "unknown argument 'distance_m'")

    def test_grasp_right_after_a_push_is_rejected(self):
        self.rejected([{"skill": "nudge", "args": {"object": "remote_control_2", "away_from": "box_3"}},
                       {"skill": "grasp", "args": {"object": "remote_control_2"}}],
                      "scan() must come before the grasp")

    def test_nonsense_pushes_are_rejected(self):
        n = lambda o, a: {"skill": "nudge", "args": {"object": o, "away_from": a}}  # noqa: E731
        self.rejected([n("box_3", "box_3")], "away from itself")
        self.rejected([n("tape_5", "box_3")], "not graspable")
        self.rejected([n("remote_control_2", "box_3"), {"skill": "home", "args": {}},
                       n("remote_control_2", "box_3")], "already pushed")
        self.rejected([{"skill": "grasp", "args": {"object": "remote_control_2"}},
                       n("remote_control_2", "box_3")], "empty, closed gripper")
        with self.assertRaises(P.PlanRejected):     # stale world: no push without a fresh scan
            P.build_plan([n("remote_control_2", "box_3")], world=world(OBJECTS))

    def test_not_needed_skips_the_push_and_carries_on(self):
        _pl, _b, run = runner(script={"nudge": [(False, "not_needed", "clearance 31 mm")]})
        report = run.run(VARIANTS[0])
        self.assertTrue(report, report.reason)
        self.assertEqual(executed(report), ["scan"] + BODY)
        self.assertEqual(report.replans, 0)
        nudge = next(r for r in report.records if r["call"]["skill"] == "nudge")
        self.assertTrue(nudge["result"]["ok"])
        self.assertEqual(nudge["result"]["code"], "not_needed")

    def test_real_push_marks_the_object_stale_until_scanned(self):
        ctx = self.W.context()
        call = S.SkillCall("nudge", {"object": "remote_control_2", "away_from": "box_3"})
        S.apply_effect(call, S.SkillResult(True, "nudge"), ctx)
        self.assertIn("remote_control_2", ctx.stale_objects)
        self.assertTrue(S.check_call(S.SkillCall("grasp", {"object": "remote_control_2"}), ctx))
        S.apply_effect(S.SkillCall("scan"), S.SkillResult(True, "scan"), ctx)
        self.assertEqual(S.check_call(S.SkillCall("grasp", {"object": "remote_control_2"}), ctx), [])

    def test_failed_push_goes_home_and_stops(self):
        for code in ("no_push_plan", "contact_risk", "outside_workspace", "push_failed", "not_implemented"):
            with self.subTest(code=code):
                backend = S.RetryingBackend(S.FakeBackend(script={"nudge": [(False, code, "x")]},
                                                          scan_objects=OBJECTS), retries=2)
                pl = P.Planner(P.TemplateProposer(), log=lambda *_a: None)
                report = P.PlanRunner(pl, backend, world(), log=lambda *_a: None).run(VARIANTS[0])
                self.assertEqual(report.status, "aborted")
                self.assertEqual(executed(report), ["scan", "nudge", "home", "abort"])
                self.assertIn("nudge failed", report.reason)
                self.assertEqual(sum(1 for k, _c in backend.attempts if '"nudge"' in k), 1)

    def test_real_backend_nudge_fails_closed(self):
        b = S.RealBackend(executor=object(), perceive=None, hand_eye={}, world=world(OBJECTS),
                          log=lambda *_a: None)
        ctx = S.PlanContext(fresh=True, objects={k: S.ObjectState.from_dict(k, v) for k, v in OBJECTS.items()})
        r = b.execute(S.SkillCall("nudge", {"object": "remote_control_2", "away_from": "box_3"}), ctx)
        self.assertFalse(r)
        self.assertEqual(r.code, "not_implemented")


class RealBackendFailsClosedTest(unittest.TestCase):
    def backend(self, **hooks):
        return S.RealBackend(executor=object(), perceive=None, hand_eye={}, world=world(OBJECTS),
                             log=lambda *_a: None, **hooks)

    def run_call(self, backend, call, **ctx):
        base = dict(held="remote_control_2", fresh=True, hold_verified=True,
                    objects={k: S.ObjectState.from_dict(k, v) for k, v in OBJECTS.items()})
        base.update(ctx)
        return backend.execute(call, S.PlanContext(**base))

    def test_place_in_without_an_implementation_sends_nothing(self):
        # implemented now (pipeline/place_box.py): with no grasp made by this backend it still fails
        # closed before any motion
        r = self.run_call(self.backend(), S.SkillCall("place_in", {"container": "box_3"}))
        self.assertEqual(r.code, "nothing_held")

    def test_verify_hold_needs_a_hook(self):
        call = S.SkillCall("verify_hold", {"object": "remote_control_2"})
        self.assertEqual(self.run_call(self.backend(), call).code, "hold_uncertain")
        self.assertEqual(self.run_call(self.backend(hold_check=lambda: {"held": False}), call).code,
                         "not_held")
        self.assertTrue(self.run_call(self.backend(hold_check=lambda: {"held": True, "width_m": 0.04}),
                                      call))

    def test_verify_placed_needs_a_hook(self):
        call = S.SkillCall("verify_placed", {"object": "remote_control_2", "container": "box_3"})
        ctx = dict(held=None, placed=("remote_control_2", "box_3"))
        self.assertEqual(self.run_call(self.backend(), call, **ctx).code, "no_verifier")
        self.assertEqual(self.run_call(self.backend(placed_check=lambda o, c: {"inside": False}),
                                       call, **ctx).code, "not_in_container")
        self.assertTrue(self.run_call(self.backend(placed_check=lambda o, c: {"inside": True}),
                                      call, **ctx))


if __name__ == "__main__":
    unittest.main()
