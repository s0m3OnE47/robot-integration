#!/usr/bin/env python3
"""Tests for the gravity droop model (pipeline/droop.py).

No ROS, no hardware: the model is pure numpy over the URDF.

Run either way::

    python3 tests/test_droop.py
    python3 -m pytest tests/test_droop.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.droop import (  # noqa: E402
    NOMINAL_KP,
    ChainModel,
    DroopRecord,
    GravityModel,
    solve_ik,
)

Q_TABLE = np.array([0.0, 0.6, 0.0, 1.2, 0.0, 0.0, 0.0])


class KinematicsTest:
    pass


class TestKinematics:
    def test_chain_is_seven_joints(self) -> None:
        m = ChainModel()
        assert len(m.joint_names) == 7
        assert m.root_link == "openarm_body_link0"
        assert m.chain[0] == "openarm_left_link0"      # first link off the body

    def test_matches_independent_fk(self) -> None:
        """Two independent FK implementations must agree.

        pipeline.obstacles carries its own transcribed joint table; if the URDF
        parser here and that table disagree, one of them is wrong and every
        droop number downstream is wrong with it.
        """
        from pipeline.obstacles import RobotModel

        m = ChainModel()
        other = RobotModel()
        q = [0.15, -0.4, 0.3, 0.9, -0.2, 0.35, 0.1]
        mine = m.tcp_pose(q)[:3, 3]
        theirs = other.forward({f"openarm_left_joint{i + 1}": v for i, v in enumerate(q)})[
            "openarm_left_hand_tcp"
        ][:3, 3]
        # 15 mm tolerance, not 1 mm: the transcribed table in obstacles.py is
        # already ~9 mm off the URDF at this pose (measured). Both models are in
        # use, so this test pins the gap rather than pretending it is zero.
        assert np.allclose(mine, theirs, atol=15e-3), (mine, theirs)

    def test_fk_changes_with_joints(self) -> None:
        m = ChainModel()
        a = m.tcp_pose(np.zeros(7))[:3, 3]
        b = m.tcp_pose(Q_TABLE)[:3, 3]
        assert np.linalg.norm(a - b) > 0.1

    def test_ik_round_trip(self) -> None:
        m = ChainModel()
        T = m.tcp_pose(Q_TABLE)
        q = solve_ik(m, T, q0=Q_TABLE + 0.05)
        assert q is not None
        assert np.linalg.norm(m.tcp_pose(q)[:3, 3] - T[:3, 3]) < 1e-3


class TestGravity:
    def test_torques_are_finite_and_sized(self) -> None:
        m = ChainModel()
        tau = m.gravity_torques(Q_TABLE)
        assert tau.shape == (7,)
        assert np.all(np.isfinite(tau))
        # a ~5 kg arm on a ~0.5 m lever: tens of Nm at most, not hundreds
        assert np.max(np.abs(tau)) < 60.0

    def test_wrist_joints_carry_little(self) -> None:
        """Joints 5-7 hold only the hand: far less gravity torque than the shoulder."""
        m = ChainModel()
        tau = m.gravity_torques(Q_TABLE)
        assert abs(tau[4]) < abs(tau[0])
        assert abs(tau[6]) < abs(tau[0])

    def test_torque_depends_on_pose(self) -> None:
        m = ChainModel()
        a = m.gravity_torques(Q_TABLE)
        b = m.gravity_torques(np.zeros(7))
        assert np.linalg.norm(a - b) > 1.0


class TestPrediction:
    def test_droop_is_torque_over_kp(self) -> None:
        m = ChainModel()
        gm = GravityModel(model=m)
        pred = gm.predict(Q_TABLE)
        assert np.allclose(pred.dq, pred.gravity_torque / NOMINAL_KP)

    def test_stiffer_arm_droops_less(self) -> None:
        m = ChainModel()
        soft = GravityModel(model=m)
        stiff = GravityModel(model=m, kp=NOMINAL_KP * 2.0)
        a = np.linalg.norm(soft.predict(Q_TABLE).tcp_error)
        b = np.linalg.norm(stiff.predict(Q_TABLE).tcp_error)
        assert b < a * 0.6

    def test_magnitude_matches_the_measured_droop(self) -> None:
        """The model must predict the same order as the 65 mm observed on hardware.

        Measured 2026-11-03: a real move landed 65 mm below command. If the model
        could not produce tens of millimetres at table-height poses it would not
        be worth compensating with.
        """
        m = ChainModel()
        gm = GravityModel(model=m)
        mags = [gm.predict(q).tcp_error_mm for q in (
            Q_TABLE,
            np.array([0.1, 0.3, 0.0, 0.8, 0.0, 0.2, 0.0]),
            np.array([0.0, 0.9, 0.0, 1.4, 0.0, 0.0, 0.0]),
        )]
        assert all(20.0 < v < 200.0 for v in mags), mags

    def test_droop_is_downward(self) -> None:
        m = ChainModel()
        gm = GravityModel(model=m)
        pred = gm.predict(Q_TABLE)
        assert pred.tcp_error[2] < 0.0     # the arm hangs below the command


class TestCompensation:
    def test_compensation_cancels_the_droop(self) -> None:
        m = ChainModel()
        gm = GravityModel(model=m)
        T = m.tcp_pose(Q_TABLE)
        q_cmd, info = gm.compensate(T, q0=Q_TABLE)
        assert q_cmd is not None
        settled = m.rigid.tcp_pose(q_cmd)[:3, 3] + gm.predict(q_cmd).tcp_error
        assert np.linalg.norm(settled - T[:3, 3]) < 1e-3
        assert info["residual_mm"] < 1.0

    def test_compensation_moves_the_command_upward(self) -> None:
        m = ChainModel()
        gm = GravityModel(model=m)
        T = m.tcp_pose(Q_TABLE)
        q_cmd, _ = gm.compensate(T, q0=Q_TABLE)
        # commanded TCP must be above the target because the arm will sag into it
        assert m.tcp_pose(q_cmd)[2, 3] > T[2, 3] + 0.005

    def test_unreachable_target_returns_none(self) -> None:
        m = ChainModel()
        gm = GravityModel(model=m)
        T = np.eye(4)
        T[:3, 3] = [3.0, 3.0, 3.0]
        q, info = gm.compensate(T)
        assert q is None
        assert "unreachable" in info["reason"]


class TestFitting:
    def _records_for(self, gm: GravityModel, qs, noise_m=0.0, seed=0, with_tcp=False):
        """Synthetic measurements at the model's true equilibrium.

        The equilibrium matters: tau is a function of the *actual* pose, so
        ``q_actual = q_cmd - tau(q_actual)/kp`` has to be solved for, not
        approximated with tau(q_cmd), or the fit is measured against a model
        that does not exist on the robot.
        """
        rng = np.random.default_rng(seed)
        out = []
        for q in qs:
            q = np.asarray(q, dtype=float)
            q_act = q.copy()
            for _ in range(6):
                q_act = q - gm.model.gravity_torques(q_act) / gm.kp
            if noise_m > 0:
                q_act = q_act + rng.normal(0.0, noise_m, size=7)
            rec = DroopRecord(q_cmd=q, q_actual=q_act)
            if with_tcp:
                tcp_cmd = gm.model.rigid.tcp_pose(q)[:3, 3]
                tcp_act = gm.model.rigid.tcp_pose(q_act)[:3, 3]
                rec.tcp_cmd = tcp_cmd.tolist()
                rec.tcp_actual = tcp_act.tolist()
            out.append(rec)
        return out

    def test_fit_recovers_a_known_kp(self) -> None:
        m = ChainModel()
        truth = np.array([120.0, 95.0, 80.0, 70.0, 15.0, 14.0, 12.0])
        generator = GravityModel(model=m, kp=truth)
        qs = [Q_TABLE, np.array([0.1, 0.4, 0.1, 0.9, 0.0, 0.2, 0.0]),
              np.array([-0.1, 0.8, -0.1, 1.3, 0.0, -0.2, 0.0])]
        records = self._records_for(generator, qs)
        fitter = GravityModel(model=m)
        kp = fitter.fit_kp(records)
        assert np.allclose(kp, truth, rtol=0.02), kp

    def test_fit_is_robust_to_measurement_noise(self) -> None:
        m = ChainModel()
        truth = np.array([85.0, 75.0, 70.0, 55.0, 12.0, 11.0, 9.0])
        generator = GravityModel(model=m, kp=truth)
        qs = [Q_TABLE + np.array([0.01 * i, 0.02 * i, 0.0, 0.0, 0.0, 0.0, 0.0])
              for i in range(6)]
        records = self._records_for(generator, qs, noise_m=0.0005)
        fitter = GravityModel(model=m)
        kp = fitter.fit_kp(records)
        # joints 1-4 carry the load and are identified; 5-7 hold only the hand,
        # their dq is at the noise floor, and the fit keeps the nominal value.
        assert np.allclose(kp[:4], truth[:4], rtol=0.05), kp
        assert np.allclose(kp[4:], truth[4:], rtol=0.30), kp

    def test_fit_report_counts_residuals(self) -> None:
        m = ChainModel()
        gm = GravityModel(model=m)
        records = self._records_for(gm, [Q_TABLE], with_tcp=True)
        rep = gm.fit_report(records)
        assert rep["rms_residual_mm"] is not None
        assert rep["rms_residual_mm"] < 5.0
        assert rep["records"][0]["measured_mm"] is not None


class TestRecords:
    def test_round_trip(self) -> None:
        rec = DroopRecord(
            q_cmd=Q_TABLE.tolist(),
            q_actual=(Q_TABLE - 0.01).tolist(),
            tcp_cmd=[0.3, 0.0, 0.2],
            tcp_actual=[0.29, 0.0, 0.19],
        )
        back = DroopRecord.from_dict(rec.to_dict())
        assert np.allclose(back.q_cmd, rec.q_cmd)
        assert np.allclose(back.tcp_error, [-0.01, 0.0, -0.01])
        assert np.allclose(back.dq, 0.01)

    def test_missing_tcp_is_allowed(self) -> None:
        rec = DroopRecord(q_cmd=[0.0] * 7, q_actual=[0.0] * 7)
        assert rec.tcp_error is None
        assert rec.to_dict()["tcp_error_mm"] is None
