#!/usr/bin/env python3
"""Tests for the task-decomposition layer (pipeline/skills.py, planner.py).

No ROS, no CAN, no model: proposals are recorded JSON played back through
:class:`pipeline.planner.ScriptedProposer`, and every skill runs on
:class:`pipeline.skills.FakeBackend`. The point of these tests is the contract,
not the model's taste:

* five realistic instructions reach a valid plan;
* a fabricated skill, a fabricated argument, or a raw pose is rejected before
  execution;
* a failed grasp leads to a *different* plan, never the same call blind;
* the plan-length, re-plan and per-object bounds hold.

Run either way::

    python3 tests/test_planner.py
    python3 -m pytest tests/test_planner.py -q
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


# --- world ------------------------------------------------------------------

WORLD = {
    "frame": "openarm_body_link0",
    "scan_age_s": 1.2,
    "held": None,
    "objects": {
        "red_box": {"label": "red box", "xyz": [0.30, 0.10, 0.20], "width_m": 0.06},
        "blue_box": {"label": "blue box", "xyz": [0.30, -0.10, 0.20], "width_m": 0.06},
        "package_1": {"label": "package", "xyz": [0.28, 0.02, 0.19],
                      "label_yaw_rad": 1.10, "label_up_possible": True},
        "package_2": {"label": "package", "xyz": [0.27, -0.04, 0.19],
                      "label_yaw_rad": -0.40, "label_up_possible": True},
    },
    "regions": {
        "home": {"xyz": [0.20, 0.0, 0.35]},
        "left_pad": {"xyz": [0.28, 0.16, 0.20]},
        "right_pad": {"xyz": [0.28, -0.16, 0.20]},
        "belt": {"xyz": [0.30, 0.0, 0.20]},
        "inspect_pad": {"xyz": [0.24, 0.0, 0.22]},
    },
}

# Proposals played back through the same validator the model's output goes
# through. The first plan is the local model's verbatim output (Ollama,
# qwen3.8-27b, 102 s per plan on this box); the other four are written to the
# same contract, because a test suite may not wait on a 27B model. They are
# example plans, not claims about what the model would say.
RECORDED = json.loads(r"""
{
  "pick up the red box and place it on the left": [
    {"skill": "grasp", "args": {"object": "red_box"}},
    {"skill": "lift", "args": {"dz": 0.05}},
    {"skill": "place", "args": {"target": "left_pad"}},
    {"skill": "home", "args": {}}
  ],
  "orient the package so its label faces up": [
    {"skill": "scan", "args": {}},
    {"skill": "grasp", "args": {"object": "package_1"}},
    {"skill": "orient", "args": {"object": "package_1", "goal": "label_up"}},
    {"skill": "place", "args": {"target": "belt"}},
    {"skill": "home", "args": {}}
  ],
  "scan the belt and tell me what is on it": [
    {"skill": "scan", "args": {}}
  ],
  "clear the belt: move every package to the left pad, then go home": [
    {"skill": "scan", "args": {}},
    {"skill": "grasp", "args": {"object": "package_1"}},
    {"skill": "place", "args": {"target": "left_pad"}},
    {"skill": "grasp", "args": {"object": "package_2"}},
    {"skill": "place", "args": {"target": "left_pad"}},
    {"skill": "home", "args": {}}
  ],
  "pick up the blue box, put it on the right, then go home": [
    {"skill": "scan", "args": {}},
    {"skill": "grasp", "args": {"object": "blue_box"}},
    {"skill": "place", "args": {"target": "right_pad"}},
    {"skill": "home", "args": {}}
  ]
}
""")


def world(**overrides) -> S.WorldState:
    raw = json.loads(json.dumps(WORLD))
    raw.update(overrides)
    return S.WorldState.from_dict(raw)


def build(raw, w=None, **kw):
    return P.build_plan(raw, world=w or world(), instruction=kw.pop("instruction", ""),
                        **kw)


def planner_for(proposals, **kw):
    return P.Planner(P.ScriptedProposer(proposals), log=lambda *_a: None, **kw)


# --- instruction -> plan ----------------------------------------------------


class FiveInstructionsTest(unittest.TestCase):
    def test_every_recorded_instruction_validates(self):
        for instruction, plan in RECORDED.items():
            with self.subTest(instruction=instruction):
                p = build(plan, instruction=instruction)
                self.assertGreaterEqual(len(p), 1)
                self.assertLessEqual(len(p), P.MAX_PLAN_STEPS)
                # A fresh world may be used directly; a stale one may not.
                self.assertTrue(p.calls[0].skill == "scan" or world().is_fresh())

    def test_stale_world_forces_a_scan_first(self):
        stale = world(scan_age_s=999.0)
        no_scan = [{"skill": "grasp", "args": {"object": "red_box"}},
                   {"skill": "place", "args": {"target": "left_pad"}}]
        with self.assertRaises(P.PlanRejected):
            build(no_scan, w=stale)
        p = build([{"skill": "scan", "args": {}}] + no_scan, w=stale)
        self.assertEqual(p.calls[0].skill, "scan")

    def test_pick_and_place_plan(self):
        p = build(RECORDED["pick up the red box and place it on the left"])
        skills = [c.skill for c in p.calls]
        self.assertEqual(skills[0], "grasp")
        self.assertLess(skills.index("grasp"), skills.index("place"))
        self.assertLess(skills.index("place"), skills.index("home"))
        self.assertEqual(p.calls[skills.index("grasp")].args["object"], "red_box")
        self.assertEqual(p.calls[skills.index("place")].args["target"], "left_pad")

    def test_orient_requires_the_object_in_hand(self):
        p = build(RECORDED["orient the package so its label faces up"])
        skills = [c.skill for c in p.calls]
        self.assertIn("orient", skills)
        i_grasp = skills.index("grasp")
        i_orient = skills.index("orient")
        self.assertLess(i_grasp, i_orient)
        self.assertEqual(p.calls[i_orient].args["object"], "package_1")
        self.assertEqual(p.calls[i_orient].args["goal"], "label_up")
        self.assertGreater(skills.index("place"), i_orient,
                           "orient must release before home")

    def test_multi_object_plan_never_holds_two_things(self):
        p = build(RECORDED["clear the belt: move every package to the left pad, then go home"])
        held = None
        for call in p.calls:
            if call.skill == "grasp":
                self.assertIsNone(held)
                held = call.args["object"]
            elif call.skill == "place":
                self.assertIsNotNone(held)
                held = None
            elif call.skill == "home":
                self.assertIsNone(held)
        self.assertIsNone(held)

    def test_scan_only_instruction(self):
        p = build(RECORDED["scan the belt and tell me what is on it"])
        self.assertEqual([c.skill for c in p.calls], ["scan"])


# --- rejection before execution ---------------------------------------------


class RejectionTest(unittest.TestCase):
    def assertRejected(self, raw, needle, **kw):
        with self.assertRaises(P.PlanRejected) as ctx:
            build(raw, **kw)
        joined = " | ".join(ctx.exception.violations)
        self.assertIn(needle, joined)
        return ctx.exception

    def test_fabricated_skill_is_rejected(self):
        exc = self.assertRejected(
            [{"skill": "scan", "args": {}},
             {"skill": "teleport_object", "args": {"object": "red_box"}}],
            "unknown skill 'teleport_object'")
        self.assertTrue(any("teleport_object" in v for v in exc.violations))

    def test_raw_pose_is_rejected(self):
        self.assertRejected(
            [{"skill": "scan", "args": {}},
             {"skill": "move_to", "args": {"target": [0.30, 0.10, 0.20]}}],
            "must be a region name")

    def test_invented_argument_is_rejected(self):
        self.assertRejected(
            [{"skill": "scan", "args": {}},
             {"skill": "grasp", "args": {"object": "red_box", "pose": [0, 0, 0, 0, 0, 0]}}],
            "unknown argument 'pose'")

    def test_lift_beyond_the_ceiling_is_rejected(self):
        self.assertRejected(
            [{"skill": "scan", "args": {}},
             {"skill": "grasp", "args": {"object": "red_box"}},
             {"skill": "lift", "args": {"dz": 0.4}}],
            "above maximum 0.15")

    def test_unknown_object_is_rejected_without_a_scan(self):
        self.assertRejected(
            [{"skill": "grasp", "args": {"object": "orange_crate"}}],
            "unknown object 'orange_crate'")

    def test_place_before_grasp_is_rejected(self):
        self.assertRejected(
            [{"skill": "scan", "args": {}},
             {"skill": "place", "args": {"target": "left_pad"}}],
            "nothing is held")

    def test_home_while_holding_is_rejected(self):
        self.assertRejected(
            [{"skill": "scan", "args": {}},
             {"skill": "grasp", "args": {"object": "red_box"}},
             {"skill": "home", "args": {}}],
            "still holding 'red_box'")

    def test_motion_on_a_stale_world_is_rejected(self):
        self.assertRejected(
            [{"skill": "grasp", "args": {"object": "red_box"}},
             {"skill": "place", "args": {"target": "left_pad"}}],
            "must precede any motion", w=world(scan_age_s=999.0))

    def test_plan_length_bound_is_enforced(self):
        calls = [{"skill": "scan", "args": {}}]
        for i in range(12):
            calls.append({"skill": "move_to",
                          "args": {"target": "left_pad" if i % 2 else "right_pad"}})
        self.assertRejected(calls, "the limit is 12")

    def test_empty_plan_is_rejected(self):
        self.assertRejected([], "plan is empty")

    def test_identical_plan_is_rejected(self):
        raw = RECORDED["pick up the red box and place it on the left"]
        first = build(raw)
        with self.assertRaises(P.PlanRejected) as ctx:
            build(raw, previous_plans=[first])
        self.assertIn("already", " ".join(ctx.exception.violations))


# --- re-planning ------------------------------------------------------------


class ReplanTest(unittest.TestCase):
    def test_failed_grasp_gets_one_rescan_retry_then_a_different_plan(self):
        bad = [{"skill": "scan", "args": {}},
               {"skill": "grasp", "args": {"object": "red_box"}},
               {"skill": "place", "args": {"target": "left_pad"}}]
        # The same grasp behind a fresh scan is the one re-perceived retry the
        # registry allows (grasp.rescan_retries = 1). It fails again; red_box is
        # then exhausted and only a different object is accepted.
        retry = [{"skill": "scan", "args": {}},
                 {"skill": "grasp", "args": {"object": "red_box"}},
                 {"skill": "place", "args": {"target": "right_pad"}}]
        again = [{"skill": "scan", "args": {}},
                 {"skill": "grasp", "args": {"object": "red_box"}},
                 {"skill": "place", "args": {"target": "left_pad"}}]
        third = [{"skill": "scan", "args": {}},
                 {"skill": "grasp", "args": {"object": "blue_box"}},
                 {"skill": "place", "args": {"target": "left_pad"}}]
        pl = planner_for({"tidy": [bad, retry, again, third]})
        backend = S.FakeBackend(
            script={"grasp": [(False, "grasp_not_verified", "no shortfall")] * 2},
            scan_objects=WORLD["objects"],
        )
        report = P.PlanRunner(pl, backend, world(), log=lambda *_a: None).run("tidy")

        self.assertTrue(report, report.reason)
        self.assertEqual(len(report.plans), 3)
        self.assertEqual(report.plans[1].calls[0].skill, "scan")
        self.assertEqual(report.plans[1].calls[1].args["object"], "red_box")
        self.assertEqual(
            [c.args["object"] for c in report.plans[2].calls if "object" in c.args],
            ["blue_box"])
        executed = [r["call"]["skill"] for r in report.records]
        self.assertEqual(executed.count("grasp"), 3)

    def test_repeating_the_failed_call_without_a_scan_is_rejected(self):
        failing = [{"skill": "scan", "args": {}},
                   {"skill": "grasp", "args": {"object": "red_box"}},
                   {"skill": "place", "args": {"target": "left_pad"}}]
        repeat = [{"skill": "grasp", "args": {"object": "red_box"}},
                  {"skill": "place", "args": {"target": "left_pad"}}]
        pl = planner_for({"tidy": [failing, repeat]}, max_replans=1)
        backend = S.FakeBackend(
            script={"grasp": [(False, "grasp_not_verified", "no shortfall")]},
            scan_objects=WORLD["objects"])
        report = P.PlanRunner(pl, backend, world(), log=lambda *_a: None).run("tidy")
        self.assertEqual(report.status, "aborted")
        self.assertTrue(report.reason)
        # The repeat never reached the backend: exactly one grasp was executed.
        executed = [r["call"]["skill"] for r in report.records]
        self.assertEqual(executed.count("grasp"), 1)

    def test_failure_code_without_rescan_retry_stays_blocked(self):
        failing = [{"skill": "scan", "args": {}},
                   {"skill": "grasp", "args": {"object": "red_box"}},
                   {"skill": "place", "args": {"target": "left_pad"}}]
        pl = planner_for({"tidy": [failing]}, max_replans=1)
        backend = S.FakeBackend(script={"grasp": [(False, "hand_not_empty", "x")]},
                                scan_objects=WORLD["objects"])
        report = P.PlanRunner(pl, backend, world(), log=lambda *_a: None).run("tidy")
        self.assertEqual(report.status, "aborted")
        self.assertEqual([r["call"]["skill"] for r in report.records].count("grasp"), 1)

    def test_object_attempt_cap_forces_a_different_object(self):
        a = [{"skill": "scan", "args": {}},
             {"skill": "grasp", "args": {"object": "red_box"}},
             {"skill": "place", "args": {"target": "left_pad"}}]
        b = [{"skill": "scan", "args": {}},
             {"skill": "grasp", "args": {"object": "blue_box"}},
             {"skill": "place", "args": {"target": "left_pad"}}]
        pl = planner_for({"tidy": [a, a, b]})
        self.assertGreaterEqual(P.MAX_OBJECT_ATTEMPTS, 1)
        # Two recorded failures on red_box exhaust it, so the identical-call
        # escape hatch (scan first) cannot be used a third time.
        with self.assertRaises(P.PlanRejected):
            build(a, object_attempts={"red_box": P.MAX_OBJECT_ATTEMPTS})

    def test_replan_budget_is_bounded(self):
        bad = [{"skill": "scan", "args": {}},
               {"skill": "grasp", "args": {"object": "red_box"}},
               {"skill": "place", "args": {"target": "left_pad"}}]
        pl = planner_for({"tidy": [bad]}, max_replans=2)
        backend = S.FakeBackend(
            script={"grasp": [(False, "grasp_not_verified", "x")] * 10},
            scan_objects=WORLD["objects"])
        report = P.PlanRunner(pl, backend, world(), log=lambda *_a: None).run("tidy")
        self.assertEqual(report.status, "aborted")
        self.assertLessEqual(pl.replans_used, 2)
        # A safe stop: the arm went home and everything was stopped.
        skills = [r["call"]["skill"] for r in report.records]
        self.assertIn("home", skills)
        self.assertIn("abort", skills)


# --- runtime contract -------------------------------------------------------


class RuntimeContractTest(unittest.TestCase):
    def test_backend_refuses_a_call_whose_precondition_failed(self):
        backend = S.FakeBackend()
        result = backend.execute(S.SkillCall("place", {"target": "left_pad"}),
                                 world().context())
        self.assertFalse(result)
        self.assertEqual(result.code, "precondition_failed")

    def test_scan_effect_makes_the_world_fresh(self):
        w = world(scan_age_s=999.0)
        ctx = w.context()
        self.assertFalse(ctx.fresh)
        backend = S.FakeBackend(scan_objects={"crate": {"xyz": [0.3, 0.0, 0.2]}})
        result = backend.execute(S.SkillCall("scan", {}), ctx)
        self.assertTrue(result)
        S.apply_effect(S.SkillCall("scan", {}), result, ctx)
        S.apply_effect_world(S.SkillCall("scan", {}), result, w)
        self.assertTrue(ctx.fresh)
        self.assertIn("crate", w.objects)
        self.assertEqual(w.scan_age_s, 0.0)

    def test_registry_exposes_every_skill_the_product_needs(self):
        for name in ("scan", "move_to", "grasp", "lift", "place", "orient", "home", "abort"):
            self.assertIn(name, S.SKILLS)
        self.assertFalse(S.SKILLS["grasp"].retryable,
                         "a plan-level grasp retry needs new evidence")
        self.assertNotIn("pose", [a.name for a in S.SKILLS["move_to"].args])

    def test_retrying_backend_retries_only_retryable_skills(self):
        lift = S.SkillCall("lift", {"dz": 0.05})
        script = S.FakeBackend(script={"lift": [(False, "motion_timeout", "x")],
                                       "grasp": [(False, "grasp_not_verified", "y")]})
        backend = S.RetryingBackend(script, retries=2)
        ctx = S.PlanContext(held="red_box", fresh=True)
        self.assertTrue(backend.execute(lift, ctx))
        self.assertEqual(len(backend.attempts), 2)
        self.assertFalse(backend.execute(S.SkillCall("grasp", {"object": "red_box"}), ctx))
        self.assertEqual(len(backend.attempts), 3,
                         "grasp is not retryable: one call, no silent repeat")


# --- proposer transport -----------------------------------------------------


class _Handler:
    """Tiny OpenAI-compatible endpoint; no model, no network."""

    def __init__(self, content: str):
        self.content = content
        self.requests = []

    def __call__(self, handler_cls):
        outer = self

        class Handler(handler_cls):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                outer.requests.append(json.loads(self.rfile.read(length)))
                body = json.dumps({"choices": [{"message": {"content": outer.content}}]})
                data = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        return Handler


class ProposerTransportTest(unittest.TestCase):
    def _serve(self, content):
        import http.server
        import threading

        handler = _Handler(content)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler(http.server.BaseHTTPRequestHandler))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        return P.LLMProposer(base_url=base, model="test-model", timeout_s=5), handler

    def test_fenced_json_is_parsed(self):
        proposer, handler = self._serve(
            "```json\n" + json.dumps({"plan": [{"skill": "scan", "args": {}}]}) + "\n```")
        plan = build(proposer.propose(planner_for({})._request(world(), attempt=1)))
        self.assertEqual([c.skill for c in plan.calls], ["scan"])
        sent = handler.requests[0]
        self.assertEqual(sent["model"], "test-model")
        self.assertIn("Skill registry", sent["messages"][0]["content"])
        self.assertIn("instruction", sent["messages"][1]["content"])

    def test_non_json_reply_is_a_proposal_error(self):
        proposer, _ = self._serve("I would pick up the red box.")
        with self.assertRaises(P.ProposalError):
            proposer.propose(planner_for({})._request(world(), attempt=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)


# --- DeepSeek provider (fake server; the real key is never touched) -----------------

def test_deepseek_provider_reads_key_file_and_uses_json_mode(tmp_path, monkeypatch):
    import http.server
    import threading

    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = {"choices": [{"message": {"content": json.dumps(
                {"plan": [{"skill": "home", "args": {}}], "reason": "ok"})}}]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    key = tmp_path / "key.txt"
    key.write_text("sk-test-123\n")
    monkeypatch.setenv("OPENARM_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("OPENARM_LLM_BASE_URL", f"http://127.0.0.1:{srv.server_port}/v1")
    monkeypatch.setenv("OPENARM_LLM_API_KEY_FILE", str(key))
    monkeypatch.delenv("OPENARM_LLM_MODEL", raising=False)
    monkeypatch.delenv("OPENARM_LLM_API_KEY", raising=False)
    prop = P.LLMProposer()
    assert prop.model == "deepseek-chat" and prop.json_mode
    assert "sk-test" not in repr(vars(prop))                 # key not held in the object
    out = prop.propose(P.PlanningRequest("go home", {"objects": {}}))
    srv.shutdown()
    assert out["plan"][0]["skill"] == "home"
    assert seen["auth"] == "Bearer sk-test-123"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["model"] == "deepseek-chat"


def test_missing_key_file_is_a_proposal_error(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("OPENARM_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("OPENARM_LLM_API_KEY_FILE", str(tmp_path / "nope.txt"))
    monkeypatch.setenv("OPENARM_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(P.ProposalError) as ei:
        P.LLMProposer().propose(P.PlanningRequest("go home", {}))
    assert "key file" in str(ei.value)


def test_think_blocks_are_stripped():
    assert P._parse_json_content('<think>{"x": 1} maybe</think>{"plan": []}') == {"plan": []}
