"""Actual corrected chains, real hand meshes and taped scene. No robot clients."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline.droop import G, NOMINAL_KP
from pipeline.held_weight import CAP_KG, Sample, equilibrium, held_weight, load_vector
from pipeline.marker_calib import SERIES_CLEARANCE_M
from pipeline.motor_specs import RATED
from pipeline.table_guard import GuardError, StaticScene, TrajectoryGuard, densify
from pipeline.weighing import LoadGuard, sweep, vertical, weigh_pose


def rig(arm):
    scene = StaticScene.load()
    assert scene.table_top_z == pytest.approx(.247)
    assert SERIES_CLEARANCE_M == .080 and CAP_KG == {"down": 2., "level": .8}
    g = LoadGuard(TrajectoryGuard(scene, arm, log=lambda *_: None))
    if arm == "left":
        assert {f.name for f in g.model.correction.fits} == {"A", "B", "AB"}
        assert g.hand
    else:
        assert g.model.correction is None
    return g


def trajectory(arm, rows):
    return NS(joint_names=[f"openarm_{arm}_joint{i}" for i in range(1, 8)],
              points=[NS(positions=q) for q in rows])


@pytest.mark.parametrize("arm", ["left", "right"])
def test_room(arm):
    g = rig(arm)
    m = g.model
    level, down = (weigh_pose(m, key) for key in ("level", "down"))
    for pose, load in CAP_KG.items():
        q = weigh_pose(m, pose)
        for kg in (0., load):
            g.cap = kg
            for step, rows in (("sweep", [q, *sweep(m, q)]), ("lift", [q, vertical(m, q, .025), q])):
                assert g("empty transit " + step, trajectory(arm, rows)).ok
                assert g.minimum >= .100
                print(arm, pose, kg, step, round(g.minimum*1000, 1), "mm")
    for kg in (0., .8):
        g.cap = kg
        assert g("empty transit down", trajectory(arm, [level, down])).ok
        assert g.minimum >= .100
        print(arm, "transit", kg, round(g.minimum*1000, 1), "mm")
    g.cap = 2.
    with pytest.raises(GuardError, match="motor limit"):
        g.check([down, level])
    assert g.minimum is None


@pytest.mark.parametrize("arm", ["left", "right"])
def test_planner_checks_every_equilibrium_and_fit(arm):
    g = rig(arm)
    m, g.cap = g.model, 2.
    seen = []
    g.check_body = lambda q: seen.append(q.copy()) or True
    rows = sweep(m, weigh_pose(m, "down"))
    g.check(rows)
    expected = []
    for cmd in densify(rows, g.guard.scene.clearance.max_step_rad)[0]:
        for kg in (0., g.cap):
            q = equilibrium(m, cmd, kg)
            assert np.all(abs((cmd-q)*NOMINAL_KP) < RATED)
            tau = m.gravity_torques(q) + kg*load_vector(m, q)
            if arm == "left":
                for fit in m.correction.fits:
                    joints = m._link_joints(q, fit, tau)
                    expected.append(joints)
                    if kg:
                        assert m.rigid.tcp_pose(joints)[2, 3] < m.rigid.tcp_pose(m.link_joints(q, fit))[2, 3]
            else:
                expected.append(q)
    np.testing.assert_allclose(seen, expected)
    g.check_body = lambda q: not np.allclose(q, expected[-1])
    with pytest.raises(GuardError, match="other arm"):
        g.check(rows)


@pytest.mark.parametrize("pose,kg", [("level", .7), ("down", 1.8)])
def test_blind_fit_error(pose, kg):
    m = rig("left").model
    cmd = weigh_pose(m, pose)
    centre = [.02, .01, -.01]
    for fit in [*m.correction.fits, None]:
        def sample(mass, stamp):
            q = cmd.copy()
            for _ in range(100):
                gravity = m.gravity_torques(q)
                joint = q if fit is None else m._link_joints(q, fit, gravity + mass*load_vector(m, q, centre))
                frames = m.rigid.fk(joint)
                axes, origin = m.joint_axes_world(q, frames)
                T = frames[m.tcp_link]
                r = T[:3, 3] + T[:3, :3] @ centre - origin
                tau = gravity + (axes * np.cross(r, [0, 0, mass*G])).sum(axis=1)
                goal = cmd - tau/NOMINAL_KP
                if max(abs(q-goal)) < 1e-7:
                    break
                q = .8*goal + .2*q
            else:
                pytest.fail("simulated joint did not settle")
            return Sample(q, tau, stamp, cmd, np.full(7, 30.), .02 if mass else .044)
        result = held_weight(m, (sample(kg, 90), sample(kg, 99)), (sample(0, 1), sample(0, 4)),
                             centre=centre, pose=pose, now=100)
        assert result["grams"] and abs(result["grams"]-kg*1000) < result["plus_minus_g"]


@pytest.mark.parametrize("arm", ["left", "right"])
def test_measured_box_after_pickup_passes_where_ball_refuses(arm):
    """B3: first check at a pickup end height uses the measured box, not a 75 mm ball."""
    from pipeline.droop import GravityModel
    from pipeline.table_guard import workspace_zmin
    scene = StaticScene.load()
    top, zmin = scene.table_top_z, workspace_zmin(scene) + .0005
    size = np.array([.15, .045, .011])             # remote example
    zg = max(zmin, top + size[2] / 2)
    centre = np.array([0, 0, zg - (top + size[2] / 2)])
    g0 = TrajectoryGuard(scene, arm, log=lambda *_: None)
    m = g0.model
    gm = GravityModel(model=m)
    side = 1 if arm == "left" else -1
    rel = np.eye(4)
    rel[:3, 3] = centre
    found = None
    for x in (.27, .33, .39):
        for y in (.05, .15, .25, .35):
            for yaw in range(-180, 180, 15):
                a = np.radians(yaw * side)
                T = np.eye(4)
                Y, Z = np.array([np.cos(a), np.sin(a), 0]), np.array([0, 0, -1.])
                T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = np.cross(Y, Z), Y, Z, (x, side * y, zg + .14)
                q, _ = gm.compensate(T, orient=True)
                if q is None:
                    continue
                try:
                    up = vertical(m, q, .025)
                except (GuardError, ValueError):
                    continue
                box = LoadGuard(TrajectoryGuard(scene, arm, log=lambda *_: None), box=(rel, size))
                box.cap = 2.
                try:
                    box.check([q, up])
                except GuardError as e:
                    assert "clearance" not in str(e) or "joint limits" in str(e) or "motor limit" in str(e)
                    continue
                found = (q, up, box)
                break
            if found:
                break
        if found:
            break
    assert found is not None, "no sampled pickup pose passed with the measured box"
    q, up, box = found
    assert box.minimum >= .080
    ball = LoadGuard(TrajectoryGuard(scene, arm, log=lambda *_: None), centre=centre,
                     radius=float(np.linalg.norm(size) / 2))
    ball.cap = 2.
    with pytest.raises(GuardError, match="clearance"):
        ball.check([q, up])
    badrow = rel.copy(); badrow[3, 3] = 2.
    sheared = rel.copy(); sheared[0, 1] = .4
    for bad in ((np.eye(4), [.1, 0, .02]), (np.eye(3), [.1, .05, .02]), (rel, [-.1, .05, .02]),
                (badrow, [.1, .05, .02]), (sheared, [.1, .05, .02])):
        with pytest.raises(ValueError, match="envelope"):
            LoadGuard(TrajectoryGuard(scene, arm, log=lambda *_: None), box=bad)
