#!/usr/bin/env python3
"""Tests for the closed-loop pick (pipeline/autonomy.py).

No ROS, no hardware: the loop talks to injected perceive/execute objects, and
these tests supply fakes for both. Everything here is deterministic -- the fake
executor keeps a virtual clock, so a 300 ms verification window costs nothing.

Run either way::

    python3 tests/test_autonomy.py
    python3 -m pytest tests/test_autonomy.py -q
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import autonomy as A  # noqa: E402


# --- helpers ----------------------------------------------------------------


def top_down_pose(x: float, y: float, z: float, yaw: float = 0.0) -> np.ndarray:
    """TCP pose whose approach axis (+Z) points straight down at the table."""
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    # Rx(pi) then yaw about the world Z
    R_x = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    R_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    T[:3, :3] = R_z @ R_x
    T[:3, 3] = [x, y, z]
    return T


def candidate(x: float = 0.25, y: float = 0.0, z: float = 0.22, score: float = 0.9,
              index: int = 0, seg: str = "1") -> A.GraspCandidate:
    T = top_down_pose(x, y, z)
    return A.GraspCandidate(seg_id=seg, index=index, score=score, T_cam=T, T_base=T)


def flat_trace(q: float, n: int = 15) -> List[A.FingerSample]:
    return [A.FingerSample(t=0.02 * i, q=q) for i in range(n)]


def rising_trace(start: float, end: float, n: int = 15) -> List[A.FingerSample]:
    qs = np.linspace(start, end, n)
    return [A.FingerSample(t=0.02 * i, q=float(q)) for i, q in enumerate(qs)]


class FakeGrip:
    def __init__(self, ok: bool = True, position: Optional[float] = None,
                 detail: str = "") -> None:
        self.ok = ok
        self.position = position
        self.detail = detail or ("ok" if ok else "failed")

    def __bool__(self) -> bool:
        return self.ok


class FakeExecutor:
    """Records every call; the fingers follow a scripted trace per close."""

    def __init__(
        self,
        close_traces: Optional[Sequence[float]] = None,
        *,
        fail_on_move: Sequence[str] = (),
        close_ok: bool = True,
    ) -> None:
        self.calls: List[Any] = []
        self.clock = 0.0
        self.close_traces = list(close_traces or [0.030])
        self.fail_on_move = set(fail_on_move)
        self.close_ok = close_ok
        self.closes: List[float] = []
        self.aborts = 0
        self._close_t0 = 0.0
        self._trace_value = 0.030
        self.pending_goal = False

    # clock
    def now(self) -> float:
        return self.clock

    def sleep(self, dt: float) -> None:
        self.clock += float(dt)

    # motion
    def move(self, name: str, T_base: np.ndarray) -> None:
        self.calls.append(("move", name))
        if name in self.fail_on_move:
            raise A.ExecutionError(f"stub plan failure for {name}")
        self.pending_goal = True
        self.clock += 0.5
        self.pending_goal = False

    def retreat(self) -> None:
        self.calls.append(("retreat",))

    # gripper
    def open_gripper(self) -> FakeGrip:
        self.calls.append(("open",))
        return FakeGrip(True, 0.044)

    def close_gripper(self, position_m: float) -> FakeGrip:
        self.calls.append(("close", round(float(position_m), 5)))
        self.closes.append(float(position_m))
        self._close_t0 = self.clock
        self._trace_value = self.close_traces[min(len(self.closes) - 1,
                                                  len(self.close_traces) - 1)]
        return FakeGrip(self.close_ok, position_m,
                        "reached" if self.close_ok else "no result")

    def finger_position(self) -> float:
        return self._trace_value

    def abort(self) -> None:
        self.aborts += 1
        self.pending_goal = False

    # inspection
    def names(self) -> List[str]:
        return [c[0] if c[0] != "move" else f"move:{c[1]}" for c in self.calls]


class FakePerceiver:
    """Scripted: one Perception per pick call, one centroid per verify call."""

    def __init__(self, pick: Sequence[A.Perception], verify_centroids: Sequence[Any]) -> None:
        self.pick = list(pick)
        self.verify = list(verify_centroids)
        self.calls: List[Dict[str, Any]] = []
        self._pick_i = 0
        self._verify_i = 0

    def __call__(self, prompt: str, *, attempt: int, purpose: str) -> A.Perception:
        self.calls.append({"prompt": prompt, "attempt": attempt, "purpose": purpose})
        if purpose == "pick":
            idx = min(self._pick_i, len(self.pick) - 1)
            self._pick_i += 1
            return self.pick[idx]
        idx = min(self._verify_i, len(self.verify) - 1)
        self._verify_i += 1
        return A.Perception(candidates=[], object_centroid_base=self.verify[idx])


def perception(cands: Sequence[A.GraspCandidate], centroid: Optional[Sequence[float]] = None,
               run_dir: Optional[Path] = None) -> A.Perception:
    return A.Perception(
        candidates=list(cands),
        object_centroid_base=None if centroid is None else np.asarray(centroid, dtype=float),
        run_dir=run_dir,
    )


def make_loop(perceiver: FakePerceiver, executor: FakeExecutor, **kwargs: Any) -> A.AutonomyLoop:
    params: Dict[str, Any] = dict(
        perceive=perceiver,
        execute=executor,
        hand_eye={"placeholder": False, "path": "test-hand-eye.yaml"},
        T_base_place=top_down_pose(0.33, 0.0, 0.20),
        commanded_close_m=0.004,
        sleep=executor.sleep,
        log=lambda *_: None,
    )
    params.update(kwargs)
    return A.AutonomyLoop(**params)


# --- geometry ---------------------------------------------------------------


class GeometryTest(unittest.TestCase):
    def test_gap_mapping(self) -> None:
        # measured on this robot: gap = 2 * (q - 0.002)
        self.assertAlmostEqual(A.finger_gap_m(0.012), 0.020, places=6)
        self.assertAlmostEqual(A.finger_gap_m(0.002), 0.0, places=6)
        self.assertAlmostEqual(A.finger_gap_m(0.001), 0.0, places=6)  # clamped
        self.assertAlmostEqual(A.finger_gap_m(0.044), 0.084, places=6)

    def test_close_position_for_width(self) -> None:
        # 20 mm object, 2 mm preload -> 18 mm gap -> q = 0.011
        self.assertAlmostEqual(A.close_position_for_width(0.020), 0.011, places=6)
        self.assertAlmostEqual(A.close_position_for_width(0.002), 0.002, places=6)
        self.assertLessEqual(A.close_position_for_width(0.5), A.FINGER_MAX_M)
        self.assertGreaterEqual(A.close_position_for_width(0.0), A.FINGER_MIN_M)

    def test_close_position_leaves_a_preload(self) -> None:
        q = A.close_position_for_width(0.030)
        self.assertLess(A.finger_gap_m(q), 0.030)
        self.assertGreater(A.finger_gap_m(q), 0.020)


# --- workspace --------------------------------------------------------------


class WorkspaceTest(unittest.TestCase):
    def test_contains_and_reason(self) -> None:
        box = A.DEFAULT_WORKSPACE
        self.assertTrue(box.contains([0.25, 0.0, 0.22]))
        self.assertTrue(box.contains([0.16, -0.06, 0.15]))   # corner, inclusive (approved box 2026-11-12)
        self.assertFalse(box.contains([0.05, 0.0, 0.22]))
        self.assertFalse(box.contains([0.25, 0.0, 0.60]))
        reason = box.reject_reason([0.25, 0.0, 0.60])
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertIn("outside workspace", reason)
        self.assertIn("z=0.600", reason)

    def test_plan_rejects_pregrasp_outside(self) -> None:
        # grasp at z=0.40, retreat along the gripper axis (up) -> 0.48 > zmax
        with self.assertRaises(A.WorkspaceError) as ctx:
            A.plan_candidate(candidate(z=0.40))
        self.assertIn("pregrasp", str(ctx.exception))

    def test_plan_poses(self) -> None:
        plan = A.plan_candidate(candidate(z=0.22), standoff_m=0.08, lift_m=0.025,
                                commit_lift_m=0.08)
        self.assertAlmostEqual(plan.pregrasp[2, 3], 0.30, places=6)   # above
        self.assertAlmostEqual(plan.grasp[2, 3], 0.22, places=6)
        self.assertAlmostEqual(plan.lift_short[2, 3], 0.245, places=6)
        self.assertAlmostEqual(plan.lift[2, 3], 0.30, places=6)
        self.assertIsNone(plan.place)


# --- mask centroid ----------------------------------------------------------


class MaskCentroidTest(unittest.TestCase):
    def setUp(self) -> None:
        self.K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 200.0], [0.0, 0.0, 1.0]])
        self.depth = np.full((400, 640), 0.5)  # flat plane 0.5 m from the lens
        self.mask = np.zeros((400, 640), dtype=bool)
        self.mask[190:210, 310:330] = True  # 20x20 patch around the principal point

    def test_identity_transform(self) -> None:
        c = A.mask_centroid_base(self.depth, self.mask, self.K, np.eye(4))
        assert c is not None
        self.assertAlmostEqual(float(c[2]), 0.5, places=3)   # axial depth
        self.assertAlmostEqual(float(c[0]), 0.0, places=2)   # centred in x
        self.assertAlmostEqual(float(c[1]), 0.0, places=2)

    def test_translation_and_rotation(self) -> None:
        T = np.eye(4)
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        T[:3, 3] = [0.1, -0.2, 0.8]
        c = A.mask_centroid_base(self.depth, self.mask, self.K, T)
        assert c is not None
        expected = T[:3, :3] @ np.array([0.0, 0.0, 0.5]) + T[:3, 3]
        np.testing.assert_allclose(c, expected, atol=0.01)

    def test_offset_pixel_back_projection(self) -> None:
        mask = np.zeros((400, 640), dtype=bool)
        mask[100:120, 420:440] = True  # 109.5 px right, 90.5 px above centre
        c = A.mask_centroid_base(self.depth, mask, self.K, np.eye(4), stride=1)
        assert c is not None
        self.assertAlmostEqual(float(c[0]), (429.5 - 320) * 0.5 / 500.0, places=3)
        self.assertAlmostEqual(float(c[1]), (109.5 - 200) * 0.5 / 500.0, places=3)

    def test_empty_mask_is_none(self) -> None:
        self.assertIsNone(
            A.mask_centroid_base(self.depth, np.zeros((400, 640), bool), self.K, np.eye(4))
        )

    def test_invalid_depth_is_none(self) -> None:
        depth = np.zeros((400, 640))  # no returns
        self.assertIsNone(A.mask_centroid_base(depth, self.mask, self.K, np.eye(4)))
        depth = np.full((400, 640), np.nan)
        self.assertIsNone(A.mask_centroid_base(depth, self.mask, self.K, np.eye(4)))

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            A.mask_centroid_base(self.depth, np.zeros((10, 10), bool), self.K, np.eye(4))

    def test_few_valid_points_is_none(self) -> None:
        mask = np.zeros((400, 640), dtype=bool)
        mask[200, 320] = True
        self.assertIsNone(
            A.mask_centroid_base(self.depth, mask, self.K, np.eye(4), min_points=50)
        )


# --- verify_grasp -----------------------------------------------------------


class VerifyGraspTest(unittest.TestCase):
    def test_likely_when_blocked_and_flat(self) -> None:
        v = A.verify_grasp(flat_trace(0.030), commanded_q=0.004)
        self.assertTrue(v.likely)
        self.assertTrue(v.settled)
        self.assertAlmostEqual(v.shortfall_m, 0.026, places=6)
        self.assertAlmostEqual(v.gap_m, 0.056, places=6)  # 2*(0.030-0.002)
        self.assertIn("shortfall", v.reason)

    def test_no_shortfall_is_not_a_grasp(self) -> None:
        v = A.verify_grasp(flat_trace(0.0043), commanded_q=0.004)
        self.assertFalse(v.likely)
        self.assertTrue(v.settled)
        self.assertIn("no_shortfall", v.reason)

    def test_one_millimetre_is_not_enough(self) -> None:
        v = A.verify_grasp(flat_trace(0.0052), commanded_q=0.004)
        self.assertFalse(v.likely)  # 1.2 mm < 2 mm threshold

    def test_creeping_object_is_ambiguous_not_likely(self) -> None:
        v = A.verify_grasp(rising_trace(0.030, 0.033), commanded_q=0.004)
        self.assertFalse(v.likely)
        self.assertFalse(v.settled)
        self.assertIn("not_settled", v.reason)

    def test_insufficient_samples(self) -> None:
        v = A.verify_grasp(flat_trace(0.030, n=3), commanded_q=0.004)
        self.assertFalse(v.likely)
        self.assertIn("insufficient_samples", v.reason)

    def test_free_space_reference_is_used(self) -> None:
        # Servo lands 0.8 mm *below* the command on air (q smaller = further
        # closed). A 1.5 mm shortfall against the command is a real 2.3 mm
        # shortfall against what the fingers actually do with nothing there.
        v_cmd = A.verify_grasp(flat_trace(0.0055), commanded_q=0.004)
        v_free = A.verify_grasp(flat_trace(0.0055), commanded_q=0.004, free_space_q=0.0032)
        self.assertFalse(v_cmd.likely)
        self.assertTrue(v_free.likely)
        self.assertAlmostEqual(v_free.reference_m, 0.0032, places=6)

    def test_no_samples_is_not_a_grasp(self) -> None:
        v = A.verify_grasp([], commanded_q=0.004)
        self.assertFalse(v.likely)
        self.assertEqual(v.sample_count, 0)


# --- verify_lift ------------------------------------------------------------


class VerifyLiftTest(unittest.TestCase):
    def test_object_rose_with_tcp(self) -> None:
        v = A.verify_lift([0.25, 0.0, 0.22], [0.25, 0.0, 0.245], [0.0, 0.0, 0.025])
        self.assertTrue(v.passed)
        self.assertAlmostEqual(v.along_m, 0.025, places=6)
        self.assertAlmostEqual(v.residual_m, 0.0, places=6)

    def test_static_object_fails(self) -> None:
        v = A.verify_lift([0.25, 0.0, 0.22], [0.25, 0.0, 0.221], [0.0, 0.0, 0.025])
        self.assertFalse(v.passed)
        self.assertIn("object moved", v.reason)

    def test_wrong_direction_fails(self) -> None:
        v = A.verify_lift([0.25, 0.0, 0.24], [0.25, 0.0, 0.22], [0.0, 0.0, 0.025])
        self.assertFalse(v.passed)

    def test_missing_observation_fails(self) -> None:
        v = A.verify_lift(None, [0.25, 0.0, 0.245], [0.0, 0.0, 0.025])
        self.assertFalse(v.passed)
        self.assertEqual(v.reason, "no_object_observation")

    def test_noise_tolerance(self) -> None:
        # 5 mm of lateral jitter on a 25 mm lift is inside the 8 mm slack
        ok = A.verify_lift([0.25, 0.0, 0.22], [0.255, 0.0, 0.245], [0.0, 0.0, 0.025])
        self.assertTrue(ok.passed)
        bad = A.verify_lift([0.25, 0.0, 0.22], [0.262, 0.0, 0.245], [0.0, 0.0, 0.025])
        self.assertFalse(bad.passed)

    def test_zero_lift_is_rejected(self) -> None:
        v = A.verify_lift([0.25, 0.0, 0.22], [0.25, 0.0, 0.22], [0.0, 0.0, 0.0])
        self.assertFalse(v.passed)
        self.assertEqual(v.reason, "zero_lift_commanded")


# --- ranking ----------------------------------------------------------------


class RankTest(unittest.TestCase):
    def grasps(self, poses: Sequence[np.ndarray], scores: Sequence[float]) -> Dict[str, Any]:
        return {
            "segments": {
                "1": {"grasps": [p.tolist() for p in poses], "scores": list(scores)},
            }
        }

    def test_orders_by_score(self) -> None:
        g = self.grasps(
            [top_down_pose(0.25, 0.0, 0.22), top_down_pose(0.30, 0.0, 0.22)],
            [0.2, 0.8],
        )
        cands, rejected = A.rank_candidates(g, np.eye(4))
        self.assertEqual(len(cands), 2)
        self.assertEqual(rejected, [])
        self.assertGreaterEqual(cands[0].score, cands[1].score)
        self.assertAlmostEqual(cands[0].score, 0.8, places=6)

    def test_rejects_outside_workspace(self) -> None:
        g = self.grasps([top_down_pose(0.60, 0.0, 0.22)], [0.9])
        cands, rejected = A.rank_candidates(g, np.eye(4))
        self.assertEqual(cands, [])
        self.assertEqual(len(rejected), 1)
        self.assertIn("outside workspace", rejected[0]["reason"])

    def test_drops_duplicates(self) -> None:
        a = top_down_pose(0.25, 0.0, 0.22)
        b = top_down_pose(0.2505, 0.0, 0.22)  # 0.5 mm away, same orientation
        c = top_down_pose(0.25, 0.05, 0.22)   # 50 mm away
        g = self.grasps([a, b, c], [0.9, 0.8, 0.7])
        cands, rejected = A.rank_candidates(g, np.eye(4))
        self.assertEqual(len(cands), 2)
        self.assertTrue(any("duplicate" in r["reason"] for r in rejected))

    def test_empty(self) -> None:
        cands, rejected = A.rank_candidates({"segments": {}}, np.eye(4))
        self.assertEqual(cands, [])
        self.assertEqual(rejected, [])


# --- the loop ---------------------------------------------------------------


class LoopTest(unittest.TestCase):
    def good_verify(self) -> List[Any]:
        return [[0.25, 0.0, 0.245]]  # object rose with the 25 mm lift

    def test_success_first_attempt(self) -> None:
        ex = FakeExecutor(close_traces=[0.030])
        pc = FakePerceiver([perception([candidate()], [0.25, 0.0, 0.22])], self.good_verify())
        res = make_loop(pc, ex).run("cup.")
        self.assertTrue(res)
        self.assertEqual(res.status, "succeeded")
        self.assertEqual(len(res.attempts), 1)
        self.assertEqual(res.attempts[0].outcome, "succeeded")
        self.assertAlmostEqual(res.attempts[0].commanded_q, 0.004, places=6)
        self.assertAlmostEqual(res.attempts[0].achieved_q, 0.030, places=6)
        self.assertIn("move:pregrasp", ex.names())
        self.assertIn("move:grasp", ex.names())
        self.assertIn("move:lift_short", ex.names())
        self.assertIn("move:lift", ex.names())
        self.assertIn("move:place", ex.names())
        self.assertEqual(ex.aborts, 1)
        self.assertFalse(ex.pending_goal)

    def test_no_place_skips_place(self) -> None:
        ex = FakeExecutor(close_traces=[0.030])
        pc = FakePerceiver([perception([candidate()], [0.25, 0.0, 0.22])], self.good_verify())
        res = make_loop(pc, ex, place=False).run("cup.")
        self.assertTrue(res)
        self.assertNotIn("move:place", ex.names())

    def test_empty_grasp_retries_a_different_candidate(self) -> None:
        ex = FakeExecutor(close_traces=[0.0043, 0.030])
        c1 = candidate(x=0.25, z=0.22, score=0.9, index=0)
        c2 = candidate(x=0.30, z=0.22, score=0.8, index=1)
        pc = FakePerceiver(
            [perception([c1, c2], [0.25, 0.0, 0.22])],
            [[0.25, 0.0, 0.24], [0.30, 0.0, 0.245]],
        )
        res = make_loop(pc, ex).run("cup.")
        self.assertTrue(res)
        self.assertEqual(len(res.attempts), 2)
        self.assertEqual(res.attempts[0].outcome, "grasp_not_verified")
        self.assertIn("no_shortfall", res.attempts[0].reason)
        self.assertEqual(res.attempts[1].outcome, "succeeded")
        # the retry used a different pose
        self.assertNotEqual(
            res.attempts[0].candidate.key(), res.attempts[1].candidate.key()
        )
        self.assertGreater(
            np.linalg.norm(
                res.attempts[1].candidate.xyz - res.attempts[0].candidate.xyz
            ),
            A.MIN_RETRY_SEPARATION_M,
        )
        # every failed attempt closed the jaws again before retrying
        self.assertTrue(any(name == "retreat" for name in ex.names()))

    def test_cap_at_two_retries_then_abort(self) -> None:
        ex = FakeExecutor(close_traces=[0.0043])
        cands = [candidate(x=0.25 + 0.02 * i, z=0.22, score=0.9 - 0.1 * i, index=i)
                 for i in range(4)]
        pc = FakePerceiver([perception(cands, [0.25, 0.0, 0.22])], [[0.25, 0.0, 0.22]])
        res = make_loop(pc, ex).run("cup.")
        self.assertFalse(res)
        self.assertEqual(res.status, "aborted")
        self.assertEqual(res.reason, "verification_failed_after_retries")
        self.assertEqual(len(res.attempts), A.MAX_RETRIES + 1)
        self.assertEqual(len({a.candidate.key() for a in res.attempts}), 3)
        self.assertGreaterEqual(ex.aborts, 1)
        self.assertFalse(ex.pending_goal)
        self.assertEqual(len(ex.closes), 3)

    def test_abort_log_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            ex = FakeExecutor(close_traces=[0.0043])
            cands = [candidate(x=0.25 + 0.02 * i, z=0.22, score=0.9 - 0.1 * i, index=i)
                     for i in range(3)]
            pc = FakePerceiver([perception(cands, [0.25, 0.0, 0.22], run_dir=run_dir)],
                               [[0.25, 0.0, 0.22]])
            res = make_loop(pc, ex).run("cup.")
            self.assertFalse(res)
            log = json.loads((run_dir / "autonomy_log.json").read_text())
            self.assertEqual(log["status"], "aborted")
            self.assertEqual(log["reason"], "verification_failed_after_retries")
            self.assertEqual(len(log["attempts"]), 3)
            for rec in log["attempts"]:
                self.assertIn(rec["outcome"], ("grasp_not_verified", "lift_not_verified"))
                self.assertIsNotNone(rec["candidate"]["xyz"])
                self.assertIsNotNone(rec["commanded_q"])
                self.assertIsNotNone(rec["achieved_q"])
                self.assertTrue(rec["grasp"]["reason"])

    def test_never_repeats_one_candidate(self) -> None:
        # only one candidate exists: attempt 2 must have nothing left to try
        ex = FakeExecutor(close_traces=[0.0043])
        pc = FakePerceiver([perception([candidate()], [0.25, 0.0, 0.22])], [[0.25, 0.0, 0.22]])
        res = make_loop(pc, ex).run("cup.")
        self.assertFalse(res)
        self.assertEqual(res.reason, "no_candidates_left")
        self.assertEqual(len(res.attempts), 1)

    def test_no_detections_aborts_before_motion(self) -> None:
        ex = FakeExecutor()
        pc = FakePerceiver([A.Perception(candidates=[])], [[0.0, 0.0, 0.0]])
        res = make_loop(pc, ex).run("cup.")
        self.assertFalse(res)
        self.assertEqual(res.reason, "no_detections")
        self.assertEqual(ex.calls, [])
        self.assertEqual(res.attempts, [])

    def test_lift_verification_failure_retries(self) -> None:
        ex = FakeExecutor(close_traces=[0.030])
        pc = FakePerceiver(
            [perception([candidate()], [0.25, 0.0, 0.22])],
            [[0.25, 0.0, 0.221]],  # object did not move
        )
        res = make_loop(pc, ex).run("cup.")
        self.assertFalse(res)
        self.assertEqual(res.attempts[0].outcome, "lift_not_verified")
        self.assertIn("retreat", ex.names())

    def test_plan_failure_moves_to_next_candidate(self) -> None:
        ex = FakeExecutor(close_traces=[0.030], fail_on_move=["pregrasp"])
        pc = FakePerceiver([perception([candidate()], [0.25, 0.0, 0.22])], self.good_verify())
        res = make_loop(pc, ex).run("cup.")
        self.assertFalse(res)
        self.assertEqual(res.reason, "no_candidates_left")
        self.assertEqual(res.attempts[0].outcome, "execute_failed")
        self.assertIn("stub plan failure", res.attempts[0].reason)
        self.assertGreaterEqual(ex.aborts, 1)

    def test_workspace_rejection_skips_candidate(self) -> None:
        ex = FakeExecutor(close_traces=[0.030])
        high = candidate(z=0.40, score=0.95, index=0)   # pregrasp out of the box
        low = candidate(z=0.22, score=0.80, index=1)
        pc = FakePerceiver([perception([high, low], [0.25, 0.0, 0.22])], self.good_verify())
        res = make_loop(pc, ex).run("cup.")
        self.assertTrue(res)
        self.assertEqual(res.attempts[0].outcome, "rejected_workspace")
        self.assertEqual(res.attempts[1].outcome, "succeeded")
        self.assertEqual(ex.closes[0], 0.004)  # only the accepted candidate moved

    def test_close_failure_aborts_the_attempt(self) -> None:
        ex = FakeExecutor(close_traces=[0.030], close_ok=False)
        pc = FakePerceiver([perception([candidate()], [0.25, 0.0, 0.22])], self.good_verify())
        res = make_loop(pc, ex).run("cup.")
        self.assertFalse(res)
        self.assertEqual(res.attempts[0].outcome, "close_failed")
        self.assertIn("no result", res.attempts[0].reason)

    def test_refuses_untrusted_hand_eye(self) -> None:
        ex = FakeExecutor()
        pc = FakePerceiver([perception([candidate()])], [[0.0, 0.0, 0.0]])
        loop = make_loop(pc, ex, hand_eye={"placeholder": True, "path": "hand_eye.yaml"})
        with self.assertRaises(RuntimeError) as ctx:
            loop.run("cup.")
        self.assertIn("placeholder: true", str(ctx.exception))
        self.assertEqual(ex.calls, [])

    def test_refuses_unsafe_scaling(self) -> None:
        ex = FakeExecutor()
        pc = FakePerceiver([perception([candidate()])], [[0.0, 0.0, 0.0]])
        for bad in (0.0, 0.5, 1.0):
            loop = make_loop(pc, ex, velocity_scale=bad)
            with self.assertRaises(RuntimeError):
                loop.run("cup.")
        self.assertEqual(ex.calls, [])

    def test_defaults_are_slow(self) -> None:
        self.assertEqual(A.DEFAULT_VELOCITY_SCALE, 0.05)
        self.assertEqual(A.DEFAULT_ACCEL_SCALE, 0.05)
        self.assertLessEqual(A.MAX_VELOCITY_SCALE, 0.5)

    def test_unexpected_exception_aborts(self) -> None:
        class Exploding(FakeExecutor):
            def move(self, name: str, T_base: np.ndarray) -> None:
                self.pending_goal = True   # goal was accepted and is running
                raise ValueError("boom")

        ex = Exploding()
        pc = FakePerceiver([perception([candidate()], [0.25, 0.0, 0.22])], self.good_verify())
        with self.assertRaises(ValueError):
            make_loop(pc, ex).run("cup.")
        self.assertGreaterEqual(ex.aborts, 1)
        # the hung goal must not be left running
        self.assertFalse(ex.pending_goal)

    def test_abort_cancels_an_in_flight_goal(self) -> None:
        class Failing(FakeExecutor):
            def move(self, name: str, T_base: np.ndarray) -> None:
                self.pending_goal = True
                raise A.ExecutionError("trajectory rejected")

        ex = Failing()
        pc = FakePerceiver([perception([candidate()], [0.25, 0.0, 0.22])], self.good_verify())
        res = make_loop(pc, ex).run("cup.")
        self.assertFalse(res)
        self.assertEqual(res.attempts[0].outcome, "execute_failed")
        self.assertFalse(ex.pending_goal)
        self.assertGreaterEqual(ex.aborts, 1)

    def test_log_written_with_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            ex = FakeExecutor(close_traces=[0.0043, 0.030])
            c1 = candidate(x=0.25, z=0.22, score=0.9, index=0)
            c2 = candidate(x=0.30, z=0.22, score=0.8, index=1)
            pc = FakePerceiver(
                [perception([c1, c2], [0.25, 0.0, 0.22], run_dir=run_dir)],
                [[0.25, 0.0, 0.24], [0.30, 0.0, 0.245]],
            )
            res = make_loop(pc, ex).run("cup.")
            self.assertTrue(res)
            log = json.loads((run_dir / "autonomy_log.json").read_text())
            self.assertEqual(log["status"], "succeeded")
            self.assertEqual(log["prompt"], "cup.")
            self.assertEqual(len(log["attempts"]), 2)
            first = log["attempts"][0]
            self.assertEqual(first["attempt"], 1)
            self.assertEqual(first["candidate"]["key"], "seg1#0")
            self.assertAlmostEqual(first["commanded_q"], 0.004, places=5)
            self.assertAlmostEqual(first["achieved_q"], 0.0043, places=5)
            self.assertIn("no_shortfall", first["grasp"]["reason"])
            self.assertEqual(first["outcome"], "grasp_not_verified")
            self.assertTrue(first["reason"])
            self.assertEqual(log["params"]["velocity_scale"], 0.05)
            self.assertIn("workspace", log["params"])

    def test_verification_window_samples(self) -> None:
        ex = FakeExecutor(close_traces=[0.030])
        pc = FakePerceiver([perception([candidate()], [0.25, 0.0, 0.22])], self.good_verify())
        loop = make_loop(pc, ex)
        samples = loop._sample_fingers(0.30)
        self.assertGreaterEqual(len(samples), A.VERIFY_MIN_SAMPLES)
        self.assertGreaterEqual(samples[-1].t, 0.30)


if __name__ == "__main__":
    unittest.main(verbosity=2)


# --- full set before motion (Bunty 361f73ad) ----------------------------------


class FullSetBeforeMotionTest(unittest.TestCase):
    """A refused drop never leads to an executed grasp: the pre-motion check runs before the first motion."""

    def test_refused_drop_moves_nothing(self) -> None:
        ex = FakeExecutor([0.012])
        per = FakePerceiver([perception([candidate(0.25, 0.0), candidate(0.27, 0.02, index=1)], [0.25, 0.0, 0.24])],
                            [[0.25, 0.0, 0.30]])
        seen = []

        def refuse(c, plan):
            seen.append(c.key())
            return False, "drop refused (test)"

        res = make_loop(per, ex, pre_motion_check=refuse, place=False).run("remote control.")
        self.assertFalse(res)
        self.assertTrue(seen)                                       # it was asked, every attempt
        self.assertEqual([c for c in ex.calls if c[0] in ("move", "open", "close")], [])
        self.assertTrue(all(a.outcome == "full_set_refused" for a in res.attempts))

    def test_first_refusal_then_pass_executes_only_the_passing_grasp(self) -> None:
        ex = FakeExecutor([0.012])
        per = FakePerceiver([perception([candidate(0.25, 0.0)], [0.25, 0.0, 0.24])], [[0.25, 0.0, 0.30]])
        answers = iter([(False, "refused"), (True, "ok")])
        calls_at_check = []

        def check(c, plan):
            calls_at_check.append(len(ex.calls))
            return next(answers)

        make_loop(per, ex, pre_motion_check=check, place=False).run("remote control.")
        self.assertEqual(calls_at_check, [0, 0])                    # nothing had moved at either check
        self.assertIn("move:grasp", ex.names())

    def test_plan_only_retries_and_reports(self) -> None:
        class Sel(FakeExecutor):
            def select_candidate(self, perception, tried, plan_fn=None, box=None, prompt=""):
                c = perception.candidates[0]
                return c, plan_fn(c), {"cache": None}

        ex = Sel()
        per = FakePerceiver([perception([candidate(0.25, 0.0)], [0.25, 0.0, 0.24])], [[0.25, 0.0, 0.30]])
        cand, plan, how = make_loop(per, ex, pre_motion_check=lambda c, p: (False, "drop refused")).plan_only("r.")
        self.assertIsNone(cand)
        self.assertFalse(how["full_set"]["ok"])
        self.assertIn("drop refused", how["reason"])
        self.assertEqual([c for c in ex.calls if c[0] in ("move", "open", "close")], [])
