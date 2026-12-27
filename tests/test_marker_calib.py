"""Marker calibration: solver, detection, printed block, and the measuring series on a pretend arm."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import fiducial_calib as script  # noqa: E402

from pipeline import marker_calib as mc  # noqa: E402
from pipeline.autonomy import ExecutionError, NotSent  # noqa: E402
from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel  # noqa: E402
from pipeline.obstacles import load_T_body_cam  # noqa: E402
from pipeline.table_guard import GuardError, StaticScene  # noqa: E402

DELTA = np.radians([-2.5, 3, 1, -1, .7, .4, .3])
BEND = np.array([.002, .003, .001, 0, 0, 0, 0])
CAM = [-.015, .013, .015, .02, .045, .03]        # the camera is really here, not where hand_eye.yaml says
TABLE = [.56, -.01, mc.SHOULDER_Z - mc.TABLE_DROP_M]
SLIP = mc.make_T(mc.rotvec_to_R([.05, .08, .1]), [.003, -.002, .004])


@pytest.fixture(scope="module")
def rig():
    m = ChainModel(BIMANUAL_URDF, arm="left")
    cam = mc.StereoCamera(np.array([[301, 0, 308], [0, 301, 196.8], [0, 0, 1.]]), .0792, load_T_body_cam(None))
    gm, scene = GravityModel(model=m), StaticScene.load()
    q0 = script.loading_pose(m)
    return NS(m=m, cam=cam, gm=gm, scene=scene, q0=q0, poses=script.named_poses(m, cam, scene, gm, q0),
              true=mc.Fit(DELTA, BEND, mc.NOMINAL_MOUNT @ SLIP, 0, 0, 0), real=cam.moved(CAM),
              table=(cam.T_body_cam @ cam.moved(CAM).T_cam_body @ [*TABLE, 1])[:3].tolist())


def marker_at(rig, q, fit=None):
    fit = fit or rig.true
    return rig.m.fk(fit.link_joints(rig.m, q))["openarm_left_hand"] @ fit.mount


def corners(rig, q, rng, fit=None, noise=0.3):
    T = marker_at(rig, q, fit)
    return rig.real.project(mc.CORNERS @ T[:3, :3].T + T[:3, 3]) + rng.normal(0, noise, (4, 4))


def series(rig, fit=None, seed=0):
    rng = np.random.default_rng(seed)
    return [mc.Shot(s, corners(rig, s, rng, fit), n) for n, q in rig.poses for s in [mc.settled(rig.gm, q)]]


# --- solver ----------------------------------------------------------------------------------------------


def test_the_solver_finds_offsets_bending_and_the_camera(rig):
    data = {"shots": [s.to_dict() for s in series(rig)]}
    fit, check, _ = mc.split(json.loads(json.dumps(data)))
    assert len(fit) == 20 and len(check) == 4
    r = mc.analyse(rig.m, rig.cam, fit, check, repeat=fit[:5], stops={6: DELTA[5], 7: DELTA[6]},
                   table_seen=rig.table)
    assert r["ok"], r["problems"]
    got = [r["fit"]["delta_deg"][f"J{j}"] for j in range(1, 8)]
    assert np.allclose(got, np.degrees(DELTA), atol=0.3)
    want = rig.true.tip_shift(rig.m, np.radians(r["at_joints_deg"])) * 1e3
    assert np.allclose(r["tip_shift_mm"], want, atol=2.0) and r["test_miss_mm"] < 2.0
    assert np.allclose(np.add(r["tip_shift_from_offsets_mm"], r["tip_shift_from_bending_mm"]), want, atol=2.5)
    assert np.allclose(r["camera"]["fitted"], rig.real.T_body_cam, atol=0.005)
    assert abs(r["table"]["fitted_z"] - TABLE[2]) < 0.002 < abs(r["table"]["seen"][2] - TABLE[2])


def test_without_the_table_the_camera_tilt_is_not_trusted(rig):
    fit, check, _ = mc.split({"shots": [s.to_dict() for s in series(rig)]})
    r = mc.analyse(rig.m, rig.cam, fit, check, repeat=fit[:5])
    assert r["test_miss_mm"] < 2.0 and r["problems"] == [
        "the table height is missing, so the camera's tilt and J1 cannot be told apart"]


def again(rig, move=0.0, noise=0.7, seed=1, n=mc.REPEATS):
    """Second visit of the first poses, with the block shifted by ``move`` m in a random direction."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=3)
    fit = mc.Fit(DELTA, BEND, rig.true.mount @ mc.make_T(np.eye(3), move * d / np.linalg.norm(d)), 0, 0, 0)
    return [mc.Shot(s, corners(rig, s, rng, fit, noise), n_) for n_, q in rig.poses[:n] for s in [mc.settled(rig.gm, q)]]


def test_a_slip_is_told_from_picture_noise(rig):
    s = mc.MarkerSolver(rig.m, rig.cam, table_seen=rig.table)
    first = series(rig)
    fit = s.solve(first)
    first = again(rig, seed=99)                            # as noisy as the worst pictures of 2026-12-28
    still = [mc.slip_mm(s, fit, list(zip(first, again(rig, 0, seed=k)))) for k in range(20)]
    moved = [mc.slip_mm(s, fit, list(zip(first, again(rig, 0.006, seed=k)))) for k in range(20)]
    assert max(still) < mc.MAX_SLIP_MM < min(moved) and abs(np.median(moved) - 6) < 1


def test_a_slipped_block_or_too_few_poses_is_not_a_good_result(rig):
    shots = series(rig)
    fit, check = [s for s in shots if s.name.startswith("pose")], [s for s in shots if s.name.startswith("check")]
    ok = again(rig, noise=0.3)

    def result(fit, repeat):
        return mc.analyse(rig.m, rig.cam, fit, check, repeat=repeat, table_seen=rig.table)
    assert result(fit, ok)["ok"]
    slipped = result(fit, again(rig, 0.006, noise=0.3))
    assert not slipped["ok"] and slipped["slip_mm"] > 3 and "moved" in slipped["problems"][0]
    few = result(fit, ok[:2])
    assert not few["ok"] and few["slip_mm"] is None and few["problems"][0].startswith("poses measured twice: 2,")
    assert not result(fit[:8], ok)["ok"]


def test_an_older_series_with_one_repeated_pose_still_loads(rig):
    d = {"shots": [s.to_dict() for s in series(rig)]}
    assert [len(mc.split({**d, "repeat": r})[2]) for r in (None, d["shots"][0], d["shots"][:5])] == [0, 1, 5]


# --- pictures --------------------------------------------------------------------------------------------


def test_the_marker_is_found_in_pictures_at_every_chosen_pose(rig):
    err = []
    for k, (_n, q) in enumerate(rig.poses):
        T = marker_at(rig, mc.settled(rig.gm, q))
        px, spread = mc.detect_many([mc.render(rig.cam, T, seed=10 * k + i) for i in range(5)])
        assert px is not None and spread < 0.5
        err.append(px - rig.cam.project(mc.CORNERS @ T[:3, :3].T + T[:3, 3]))
    assert np.sqrt(np.mean(np.square(err))) < 0.3 and np.abs(np.mean(err, axis=(0, 1))).max() < 0.05


def test_no_marker_or_two_markers_is_not_a_measurement(rig):
    L, R = mc.render(rig.cam, marker_at(rig, rig.q0))
    assert mc.detect(L, R) is not None
    grey = np.full_like(L, 110)
    assert mc.detect(L, grey) is None and mc.detect(grey, R) is None
    twice = np.vstack([L, L])
    assert mc.detect(twice, np.vstack([R, R])) is None
    assert mc.detect_many([(L, R)] * 4)[0] is None                   # too few pictures


# --- poses and block -------------------------------------------------------------------------------------


def test_the_poses_are_seen_and_far_from_the_table(rig):
    assert mc.visible(rig.cam, rig.m, mc.settled(rig.gm, rig.q0), max_deg=60)
    for _n, q in rig.poses:
        s = mc.settled(rig.gm, q)
        assert mc.visible(rig.cam, rig.m, s) and mc.clearance(rig.scene, rig.m, s) >= mc.SERIES_CLEARANCE_M


def test_the_printed_files_have_the_size_the_solver_uses(tmp_path):
    cv2 = pytest.importorskip("cv2")
    assert cv2
    T = script.block_mesh()
    edges = [(tuple(t[i]), tuple(t[(i + 1) % 3])) for t in T for i in range(3)]
    assert len(set(edges)) == len(edges) and all((b, a) in set(edges) for a, b in edges)   # closed, facing outwards
    vol = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6
    assert vol == pytest.approx(76 * 76 * 4 + 40 * 24 * 37)
    assert np.ptp(T[..., 0]) == pytest.approx(76) and T[..., 2].min() == 0
    assert script.main(["block", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "marker_block.stl").stat().st_size == 84 + 50 * len(T)
    pdf = (tmp_path / "marker_56mm_A4.pdf").read_bytes()
    s = 56 * 72 / 25.4
    assert f"{s:.4f} {s:.4f} re".encode() in pdf and b"/PrintScaling /None" in pdf
    xref = int(pdf.split(b"startxref\n")[1].split()[0])
    assert pdf[xref:].startswith(b"xref")


# --- the series ------------------------------------------------------------------------------------------


class FakeArm:
    """Goes where it is told, sags, and closes the fingers on the block when there is one."""

    def __init__(self, rig, block=True):
        self.rig, self.block, self.q, self.finger, self.moves = rig, block, np.zeros(7), 0.0, []
        self.aborted, self.refuse, self.fail_at, self.lose_at = False, set(), None, None
        self.only_from_load, self.forces, self.stops = None, [], []

    def current_joints(self):
        return list(mc.settled(self.rig.gm, self.q))

    def measured_joints(self, settle_s=0, window_s=0):
        return self.current_joints()

    def finger_position(self):
        return self.finger

    def unfold_if_needed(self, home_xyz):
        assert home_xyz[2] >= 0.42
        self.moves.append("unfold")

    def move_joints(self, name, q):
        if name in self.refuse or name == self.only_from_load and self.moves[-1] != "loading pose":
            raise NotSent(f"plan failed for {name}")
        if name == self.fail_at:
            raise ExecutionError("stopped on the way")
        if name == self.lose_at:
            self.block, self.finger = False, 0.0145
        self.moves.append(name)
        self.q = np.asarray(q, float)

    def open_gripper(self):
        self.finger = 0.044
        return True

    def squeeze(self, force_n, speed):
        assert speed <= 0.005
        self.forces.append(force_n)
        self.finger = self.stops.pop(0) if self.stops else 0.022 if self.block else 0.0005
        return NS(stalled=self.finger > 0.001, detail="")

    def abort(self):
        self.aborted = True


def leaning(turn):
    """The block turned in the jaws, degrees about the hand's y (far or near edge down) and z (left or right)."""
    return mc.Fit(DELTA, BEND, mc.make_T(mc.rotvec_to_R(np.radians([0, *turn])), np.zeros(3)) @ mc.NOMINAL_MOUNT, 0, 0, 0)


def run(rig, tmp_path, arm, answers=("GO",) * 9, slip_at=None, scene_ok=True, seen=lambda n: True, grips=()):
    """``grips``: per closing of the gripper, how the block is turned in it and which cameras see it."""
    lines, attached, it = [], [], iter(answers)
    guard = mc.SeriesGuard(NS(arm="left", model=rig.m, gravity=rig.gm, scene=rig.scene))
    rng, view = np.random.default_rng(3), [None, None]

    def look():
        name = arm.moves[-1]
        if not (arm.block and seen(name)):
            return None, 0.0
        if grips and arm.moves[-1] == "loading pose" and len(arm.moves) == 2:
            turn, eyes = grips[len(arm.forces) - 1]
            view[:] = mc.render(rig.real, marker_at(rig, mc.settled(rig.gm, arm.q), leaning(turn)))
            view[0] = view[0] if "left" in eyes else np.full_like(view[0], 90)
            view[1] = view[1] if "right" in eyes else np.full_like(view[1], 90)
            return mc.detect_many([view] * 10)
        gone = slip_at in arm.moves                        # from this pose on the block sits 6 mm further along
        fit = mc.Fit(DELTA, BEND, rig.true.mount @ mc.make_T(np.eye(3), [0.006, 0, 0]), 0, 0, 0) if gone else None
        return corners(rig, mc.settled(rig.gm, arm.q), rng, fit), 0.1

    code = mc.run_collect(arm, guard, look, rig.cam, rig.poses, rig.q0, tmp_path / "series.json",
                          scene_ok=lambda: scene_ok, attach=lambda on: attached.append(on) or True,
                          ask=lambda _p: next(it), log=lines.append, table_seen=rig.table,
                          look_side=lambda: mc.detect_side([view] * 10) if grips else None)
    return NS(code=code, text="\n".join(lines), attached=attached, guard=guard)


def test_a_whole_series_measures_solves_and_gives_the_block_back(rig, tmp_path):
    arm = FakeArm(rig)
    r = run(rig, tmp_path, arm, seen=lambda n: n != "pose 3")
    assert r.code == mc.OK, r.text
    assert arm.moves[0] == "unfold" and arm.moves[1] == arm.moves[-1] == "loading pose"
    assert r.attached == [True, False] and not r.guard.holding and arm.finger == 0.044
    d = json.loads((tmp_path / "series.json").read_text())
    assert len(d["shots"]) == 23 and d["skipped"] == [{"name": "pose 3", "why": "not measured"}]
    order = [m for m in arm.moves if m not in ("unfold", "loading pose")]
    assert order[-5:] == [m for m in order if m != "pose 3"][:5] == [s["name"] for s in d["repeat"]]
    out = []
    assert script.solve_file(tmp_path / "series.json", log=out.append) == 0
    text = "\n".join(out)
    assert "RESULT: good. Nothing has been applied" in text
    res = json.loads((tmp_path / "result.json").read_text())
    assert np.allclose([res["fit"]["delta_deg"][f"J{j}"] for j in range(1, 6)], np.degrees(DELTA[:5]), atol=0.4)


def test_a_block_that_slips_on_the_way_spoils_the_result(rig, tmp_path):
    r = run(rig, tmp_path, FakeArm(rig), slip_at=rig.poses[14][0])
    assert r.code == mc.OK
    out = []
    assert script.solve_file(tmp_path / "series.json", log=out.append) == 1
    assert "mm in the gripper during the series" in out[-1]


@pytest.mark.parametrize("n,moves,holding", [(0, 0, False), (1, 2, False), (2, 2, True)])
def test_every_part_needs_its_own_go(rig, tmp_path, n, moves, holding):
    arm = FakeArm(rig)
    r = run(rig, tmp_path, arm, ["GO"] * n + ["no"])
    assert r.code == mc.DECLINED and len(arm.moves) == moves and r.guard.holding is holding
    assert mc.HOLDING in r.text


def test_a_missed_block_is_noticed_and_the_gripper_opens_again(rig, tmp_path):
    arm = FakeArm(rig, block=False)
    r = run(rig, tmp_path, arm)
    assert r.code == mc.FAILED and "did not get hold" in r.text and arm.finger == 0.044 and r.attached == []


@pytest.mark.parametrize("bad,words", [
    (((30, 0), "left right"), ("too low", "limit is 25", "Hold it level this time")),
    (((0, 0), "right"), ("Only the right camera", "shadows")),
    (((0, 0), "left"), ("Only the left camera",)),
    (((0, 0), ""), ("The cameras do not see the marker",)),
])
def test_a_block_that_sits_badly_is_held_again_in_the_same_run(rig, tmp_path, bad, words):
    arm = FakeArm(rig)
    r = run(rig, tmp_path, arm, ["GO", "GO", "GO", "GO 30", "GO", "GO"], grips=[bad, ((0, 0), "left right")])
    assert r.code == mc.OK, r.text
    asked = next(x for x in r.text.splitlines() if "Hold the block. The gripper opens." in x)
    assert all(w in asked for w in words), asked
    assert arm.forces == [20, 30] and arm.moves.count("unfold") == 1 and r.attached == [True, False]
    # and it does not open while nobody has said that the block is held
    arm = FakeArm(rig)
    r = run(rig, tmp_path, arm, ["GO", "GO", "no"], grips=[bad])
    assert r.code == mc.DECLINED and arm.finger == 0.022 and r.attached == [] and not r.guard.holding


def test_a_good_grip_can_be_taken_again_too(rig, tmp_path):
    arm, good = FakeArm(rig), ((0, 0), "left right")
    r = run(rig, tmp_path, arm, ["GO", "GO", "again", "GO", "GO", "no"], grips=[((15, 0), "left right"), good])
    asked = [x for x in r.text.splitlines() if mc.AGAIN in x]
    assert "Better hold it again" in asked[0] and "sits well" in asked[1] and len(asked) == 2
    assert r.code == mc.DECLINED and len(arm.forces) == 2 and r.attached == [True, False, True] and r.guard.holding


@pytest.mark.parametrize("turn,edge", [((25, 0), "near"), ((-25, 0), "far"), ((0, 25), "right"), ((0, -25), "left")])
def test_the_lean_and_its_low_edge_are_told_from_both_or_one_camera(rig, turn, edge):
    hand = rig.m.fk(rig.true.link_joints(rig.m, rig.q0))["openarm_left_hand"]
    T = hand @ leaning(turn).mount
    edges = [T[:3, :3] @ c + T[:3, 3] for c in 0.5 * (mc.CORNERS + np.roll(mc.CORNERS, 1, 0))]
    e = min(edges, key=lambda p: p[2]) - T[:3, 3]          # where the lowest edge really is
    assert {"far": e[0], "near": -e[0], "left": e[1], "right": -e[1]}[edge] > 0.02
    left, right = mc.render(rig.real, T)
    both = mc.marker_pose(rig.real, mc.detect(left, right))[:3, 2]
    blank = np.full_like(left, 90)
    for n in (both, *(mc.side_normal(rig.real, mc.detect_side([f] * 5)[1]) for f in ((left, blank), (blank, right)))):
        tilt, name = mc.lean(n, hand)
        assert abs(tilt - 25) < 6 and edge in name, (tilt, name)


def test_a_lost_block_ends_the_series_and_keeps_what_was_measured(rig, tmp_path):
    arm = FakeArm(rig)
    arm.lose_at = rig.poses[5][0]
    r = run(rig, tmp_path, arm)
    assert r.code == mc.FAILED and "no longer in the gripper" in r.text and r.attached == [True, False]
    assert len(json.loads((tmp_path / "series.json").read_text())["shots"]) == 5


def test_a_refused_pose_is_skipped_but_a_failed_move_ends_the_series(rig, tmp_path):
    arm = FakeArm(rig)
    arm.refuse = {rig.poses[2][0]}
    arm.fail_at = rig.poses[4][0]
    r = run(rig, tmp_path, arm)
    assert r.code == mc.FAILED and arm.aborted and "stopped on the way" in r.text
    d = json.loads((tmp_path / "series.json").read_text())
    assert len(d["shots"]) == 3 and [s["name"] for s in d["skipped"]] == [rig.poses[2][0]]


def test_a_pose_that_cannot_be_reached_straight_is_reached_over_the_loading_pose(rig, tmp_path):
    arm = FakeArm(rig)
    arm.only_from_load = name = rig.poses[6][0]
    assert run(rig, tmp_path, arm).code == mc.OK
    assert arm.moves[arm.moves.index(name) - 1] == "loading pose"
    assert len(json.loads((tmp_path / "series.json").read_text())["shots"]) == 24


def test_nothing_moves_without_the_table_or_the_joints(rig, tmp_path):
    arm = FakeArm(rig)
    assert run(rig, tmp_path, arm, scene_ok=False).code == mc.REFUSED and arm.moves == []
    arm.current_joints = lambda: None
    assert run(rig, tmp_path, arm).code == mc.NO_STATE and arm.moves == []


def test_the_guard_keeps_the_held_block_away_from_the_table(rig):
    names = [f"openarm_left_joint{j}" for j in range(1, 8)]
    low = rig.q0 - np.radians([0, 0, 0, 27, 0, 0, 0])
    qs = [rig.q0 + (low - rig.q0) * k / 10 for k in range(11)]
    dist = min(mc.clearance(rig.scene, rig.m, mc.settled(rig.gm, q)) for q in qs)
    assert dist < mc.SERIES_CLEARANCE_M
    traj = NS(joint_names=names, points=[NS(positions=list(q)) for q in qs])
    seen = []
    inner = lambda n, t: seen.append(n) or "ok"  # noqa: E731
    inner.arm, inner.model, inner.gravity, inner.scene = "left", rig.m, rig.gm, rig.scene
    g = mc.SeriesGuard(inner)
    assert g("a", traj) == "ok"
    g.holding = True
    with pytest.raises(GuardError, match="from the table"):
        g("b", traj)
    assert seen == ["a", "b"]


class Grip(NS):
    def __bool__(self):
        return self.ok


def test_the_grip_force_comes_with_go_and_stays_in_range(rig, tmp_path):
    for word, force in (("GO", 20), ("GO 30", 30), ("GO 500", 35), ("go 1", 10)):
        arm = FakeArm(rig)
        run(rig, tmp_path, arm, ["GO", word, "no"])
        assert arm.forces == [force]
    arm = FakeArm(rig)
    assert run(rig, tmp_path, arm, ["GO", "GO x"]).code == mc.DECLINED and not arm.forces


def test_it_never_opens_by_itself_while_it_holds_something(rig, tmp_path):
    arm = FakeArm(rig)
    arm.stops = [0.040, 0.022]                             # first the plate, then the peg
    r = run(rig, tmp_path, arm, ["GO", "GO", "no"])
    assert r.code == mc.DECLINED and arm.finger == 0.040 and "caught the plate" in r.text
    arm = FakeArm(rig)
    arm.finger = 0.022
    r = run(rig, tmp_path, arm, ["GO", "no"])
    assert r.code == mc.DECLINED and arm.finger == 0.022 and "The gripper opens" in r.text


def test_a_gripper_that_does_not_close_ends_the_run(rig, tmp_path):
    arm = FakeArm(rig)
    arm.squeeze = lambda f, v: Grip(ok=False, stalled=False, detail="step not accepted")
    r = run(rig, tmp_path, arm)
    assert r.code == mc.FAILED and "did not close. step not accepted" in r.text and r.attached == []


@pytest.mark.parametrize("stop,force", [(0.022, 20), (0.022, 35), (0.014, 10), (None, 20), ("refused", 20)])
def test_the_gripper_closes_slowly_until_it_feels_something(stop, force, monkeypatch):
    rclpy = pytest.importorskip("rclpy")
    from pipeline.autonomy import FINGER_N_PER_M
    from pipeline.moveit_client import GripperResult, MoveItPickClient
    sent, now, q = [], [0.0], [0.0439]

    def send(goal):
        sent.append(goal.command.position[0])
        return NS(done=lambda: True, result=lambda: NS(accepted=stop != "refused" or len(sent) != 10))

    def spin(_n, timeout_sec):                             # the fingers follow 0.4 mm late, and stop at the block
        now[0] += timeout_sec + 1e-6
        q[0] = max(min(q[0], max(sent[-1], 0.0) + 0.0004), stop if isinstance(stop, float) else 0.0)

    def last(arm, p):
        sent.append(p)
        return GripperResult(True, arm, p, q[0], False, True, "stalled", "")

    monkeypatch.setattr("time.monotonic", lambda: now[0])
    monkeypatch.setattr(rclpy, "spin_until_future_complete", lambda *a, **k: None)
    monkeypatch.setattr(rclpy, "spin_once", spin)
    node = NS(_gripper_clients={"left": NS(wait_for_server=lambda timeout_sec: True, send_goal_async=send)},
              get_logger=lambda: NS(error=lambda _m: None), set_gripper=last)
    r = MoveItPickClient.squeeze_gripper(node, "left", lambda: q[0], force, mc.CLOSE_SPEED)
    steps = np.diff([0.0439] + sent)
    assert min(steps) >= -0.0004 - 1e-9                    # never a jump towards closed
    if stop == "refused":
        assert not r and len(sent) == 10
    elif stop is None:
        assert r and not r.stalled and r.position < mc.FINGER_NOTHING and 11 < now[0] < 12
    else:
        assert r.stalled and r.position == stop and np.isclose((stop - sent[-1]) * FINGER_N_PER_M, force)
        assert (stop - min(sent)) * FINGER_N_PER_M < max(force, 10) + 8 and 5 < now[0] < 9
