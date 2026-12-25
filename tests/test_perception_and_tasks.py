"""Perceiver adapter, fiducial calibration solver, and the instruction runner."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pipeline import skills as S
from pipeline.droop import BIMANUAL_URDF, ChainModel
from pipeline.kinematic_calib import (
    FiducialCalibrator, make_T, rotvec_to_R, R_to_rotvec, sample_calibration_poses,
    synthetic_observations,
)
from pipeline.perceive import detector_prompt, perception_from_run, segment_geometry

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "grasp_runs" / "20261101_075536"


# --- perception -----------------------------------------------------------------


def test_detector_prompt():
    assert detector_prompt("package_1") == "package."
    assert detector_prompt("red_box_12") == "red box."
    assert detector_prompt("") .endswith("shipping label.")
    assert detector_prompt("cup.") == "cup."


@pytest.mark.skipif(not (RUN / "depth.npy").is_file(), reason="recorded run not present")
def test_perception_from_recorded_run():
    from pipeline.obstacles import load_T_body_cam

    p = perception_from_run(RUN, load_T_body_cam(None))
    assert p.candidates, p.notes
    c = p.candidates[0]
    assert 0.25 < c.xyz[0] < 0.35 and 0.10 < c.xyz[1] < 0.18
    assert c.width_m is not None and 0.03 < c.width_m < 0.06
    seg = p.segments["1"]
    assert 0.09 < max(seg["extent_m"]) < 0.14          # a TV remote is ~12 cm long


def test_segment_geometry_label_direction():
    """Synthetic top view: package mask with a label patch on its +x side."""
    h, w = 120, 160
    depth = np.full((h, w), 0.6)
    seg = np.zeros((h, w), dtype=np.int32)
    seg[30:90, 40:120] = 1          # package (image x = right)
    seg[50:70, 95:115] = 2          # label inside it, towards image-right
    K = np.array([[300.0, 0, 80], [0, 300.0, 60], [0, 0, 1]])
    T = np.eye(4)                   # camera == body, looking down +z: image right = body +x
    out = segment_geometry(depth, seg, K, T, {"1": "package", "2": "shipping label"})
    assert "label_yaw_rad" in out["1"]
    assert abs(out["1"]["label_yaw_rad"]) < math.radians(10)       # label points +x
    assert abs(out["1"]["yaw_rad"]) < math.radians(5)              # long axis along x


# --- fiducial calibration -------------------------------------------------------


def test_rotvec_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        axis = rng.normal(size=3)
        r = axis / np.linalg.norm(axis) * rng.uniform(0.0, 3.0)
        assert np.allclose(R_to_rotvec(rotvec_to_R(r)), r, atol=1e-6)


@pytest.fixture(scope="module")
def cal_setup():
    from pipeline.obstacles import load_T_body_cam

    m = ChainModel(BIMANUAL_URDF, arm="left")
    return m, load_T_body_cam(None)


def test_fiducial_recovers_offsets_noise_free(cal_setup):
    m, Tc = cal_setup
    dt = np.radians([1.5, -2.0, 3.0, -1.0, 2.5, 0.0, 0.0])
    Tht = make_T(rotvec_to_R([0.1, -0.2, 0.3]), [0.01, 0.04, 0.03])
    obs = synthetic_observations(m, Tc, sample_calibration_poses(m, 15, spread_deg=30), dt, Tht)
    r = FiducialCalibrator(m, Tc).solve(obs)
    assert np.allclose(r.delta[:5], dt[:5], atol=math.radians(0.01))
    assert r.rms_pos_after_mm < 0.05


def test_fiducial_with_realistic_noise(cal_setup):
    m, Tc = cal_setup
    dt = np.radians([1.5, -2.0, 3.0, -1.0, 2.5, -1.5, 0.4])
    Tht = make_T(rotvec_to_R([0.1, -0.2, 0.3]), [0.01, 0.04, 0.03])
    obs = synthetic_observations(m, Tc, sample_calibration_poses(m, 30, spread_deg=35, seed=3), dt, Tht,
                                 pos_noise_m=0.003, rot_noise_rad=math.radians(1.0), seed=3)
    fixed = np.zeros(7)
    fixed[5:] = dt[5:]
    r = FiducialCalibrator(m, Tc, fixed_delta=fixed).solve(obs)
    err = np.degrees(np.abs(r.delta[:5] - dt[:5]))
    assert np.all(err < 1.0), err
    assert r.rms_pos_after_mm < r.rms_pos_before_mm


def test_j7_offset_is_reported_unidentifiable(cal_setup):
    m, Tc = cal_setup
    Tht = make_T(np.eye(3), [0.0, 0.04, 0.03])
    obs = synthetic_observations(m, Tc, sample_calibration_poses(m, 15), np.zeros(7), Tht)
    r = FiducialCalibrator(m, Tc, fit_joints=(1, 2, 3, 4, 5, 6, 7)).solve(obs)
    assert any("delta_J7" in w for w in r.weak_directions)


# --- skills / runner --------------------------------------------------------------


def test_confirming_backend_stops_on_no():
    b = S.ConfirmingBackend(S.FakeBackend(), ask=lambda _p: "n")
    with pytest.raises(S.OperatorStop):
        b.execute(S.SkillCall("scan", {}), S.WorldState().context())


def test_confirming_backend_passes_on_yes():
    b = S.ConfirmingBackend(S.FakeBackend(scan_objects={}), ask=lambda _p: "y")
    res = b.execute(S.SkillCall("scan", {}), S.WorldState().context())
    assert res.skill == "scan"


@pytest.mark.parametrize("wrap", [
    S.RetryingBackend, S.StopAtPregrasp, lambda b: S.ConfirmingBackend(b, ask=lambda _p: "y")])
def test_stop_reaches_the_arm_through_every_wrapper(wrap):
    inner = S.FakeBackend()
    assert wrap(inner).abort().ok
    assert [e[0] for e in inner.events] == ["abort"]


def test_a_failed_run_stops_cleanly_and_does_not_go_home_unasked():
    from pipeline import planner as P

    home = [{"plan": [{"skill": "home", "args": {}}], "reason": "t"}]
    inner = S.FakeBackend(script={"home": [(False, "exception", "unfold not cleared")] * 9})
    w = S.WorldState.from_dict({"frame": "openarm_body_link0", "scan_age_s": None, "objects": {},
                                "regions": {"home": {"xyz": [0.30, 0.30, 0.30]}}, "held": None})
    pl = P.Planner(P.ScriptedProposer({"go home": home}), log=lambda *_a: None)
    report = P.PlanRunner(pl, S.RetryingBackend(inner, retries=1), w, log=lambda *_a: None).run("go home")
    assert report.status == "aborted" and "operator decides" in report.reason
    assert [e[0] for e in inner.events] == ["home", "home", "abort"]      # the call and its one retry, then the stop


def test_run_instruction_simulated(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_instruction", ROOT / "scripts" / "run_instruction.py")
    ri = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ri)
    monkeypatch.setattr(ri, "OUT_ROOT", tmp_path)
    rc = ri.main(["orient the package on the belt label up", "--simulate",
                  "--proposals", str(ROOT / "tests" / "data" / "proposals_conveyor.json")])
    assert rc == 0
    rep = json.loads(next(tmp_path.glob("*/report.json")).read_text())
    assert rep["status"] == "succeeded"
    assert [r["call"]["skill"] for r in rep["records"]] == ["scan", "grasp", "lift", "orient", "place", "home"]


def test_run_instruction_refuses_regions_under_table(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_instruction", ROOT / "scripts" / "run_instruction.py")
    ri = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ri)
    monkeypatch.setattr(ri, "OUT_ROOT", tmp_path)
    world = json.loads((ROOT / "config" / "world_conveyor.json").read_text())
    world["regions"]["belt"]["xyz"][2] = 0.20     # the old default: under the table top
    wp = tmp_path / "w.json"
    wp.write_text(json.dumps(world))
    rc = ri.main(["anything", "--world", str(wp), "--simulate",
                  "--proposals", str(ROOT / "tests" / "data" / "proposals_conveyor.json")])
    assert rc == 2


def test_conveyor_world_regions_clear_the_table():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_instruction", ROOT / "scripts" / "run_instruction.py")
    ri = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ri)
    from pipeline.table_guard import StaticScene

    w = ri.load_world(ROOT / "config" / "world_conveyor.json")
    assert ri.validate_regions(w, StaticScene.load()) == []


def test_real_backend_scan_carries_label_yaw():
    from pipeline.autonomy import GraspCandidate, Perception

    T = np.eye(4)
    T[:3, 3] = [0.3, 0.1, 0.24]
    cand = GraspCandidate(seg_id="1", index=0, score=0.9, T_cam=np.eye(4), T_base=T, width_m=0.05)
    perception = Perception(candidates=[cand], segments={"1": {"xyz": [0.3, 0.1, 0.237], "yaw_rad": 0.2,
                                                               "label_yaw_rad": 1.0}})
    world = S.WorldState()
    rb = S.RealBackend(executor=None, perceive=lambda *a, **k: perception, hand_eye={}, world=world,
                       labeller=lambda s, c: f"package_{s}")
    res = rb.scan()
    obj = res.outputs["objects"]["package_1"]
    assert obj["label_yaw_rad"] == 1.0 and obj["label_up_possible"] is True
    assert obj["yaw_rad"] == pytest.approx(0.2)


# --- thin objects and place_on --------------------------------------------------


def _grasps_payload(z_list, tilt_deg=0.0):
    """CGN-shaped payload with grasps already in the BODY frame (T_base_cam = I)."""
    import math as _m
    from pipeline.grasp_select import apply_gripper_frame  # noqa: F401  (frame convention check)
    Ts = []
    for z in z_list:
        T = np.eye(4)
        c, s_ = _m.cos(_m.radians(tilt_deg)), _m.sin(_m.radians(tilt_deg))
        T[:3, :3] = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = [0.30, 0.12, z]
        Ts.append(T)
    return Ts


def test_raise_thin_grasps_rules(monkeypatch):
    from pipeline import perceive as P
    from pipeline.autonomy import GraspCandidate, WorkspaceBox
    from pipeline.table_guard import StaticScene, workspace_zmin

    sc = StaticScene.from_dict({"table": {"top_z": 0.2128, "x_near": 0.22, "x_far": 1.0,
                                          "y_min": -0.7, "y_max": 0.7}})
    box = WorkspaceBox(zmin=workspace_zmin(sc))
    cands = [GraspCandidate("1", i, 0.9 - i * 0.1, np.eye(4), T, 0.04)
             for i, T in enumerate(_grasps_payload([0.2185, 0.2300]))]
    monkeypatch.setattr(P, "rank_candidates", lambda g, T, box=None: (list(cands), []))
    remote = {"1": {"top_z": 0.2128 + 0.011}}
    kept, rej = P.raise_thin_grasps({}, np.eye(4), box, remote, 0.2128, scene=sc)
    zs = sorted(round(float(c.T_base[2, 3]), 4) for c in kept)
    # thin object (< 30 mm): both grasps go to the lowest table-safe height --
    # the low one raised, the high mid-height guess lowered (maximum finger overlap)
    assert zs == [round(box.zmin + P.GRASP_ABOVE_FLOOR_M, 4)] * 2
    tall = {"1": {"top_z": 0.2128 + 0.060}}                 # 60 mm box: high grasp left alone
    kept, rej = P.raise_thin_grasps({}, np.eye(4), box, tall, 0.2128, scene=sc)
    assert 0.23 in [round(float(c.T_base[2, 3]), 4) for c in kept]
    film = {"1": {"top_z": 0.2128 + 0.004}}                 # 4 mm: too thin to grip at all
    kept, rej = P.raise_thin_grasps({}, np.eye(4), box, film, 0.2128, scene=sc)
    assert kept == []
    assert any("too thin" in r["reason"] for r in rej)


def test_place_on_validation_and_release_height():
    world = S.WorldState.from_dict({"scan_age_s": 0.0, "held": "remote_control_1", "objects": {
        "remote_control_1": {"xyz": [0.30, 0.12, 0.218], "top_z": 0.224},
        "tape_2": {"xyz": [0.32, 0.0, 0.225], "top_z": 0.2378, "graspable": False}}, "regions": {}})
    ctx = world.context()
    assert S.check_call(S.SkillCall("place_on", {"support": "tape_2"}), ctx) == []
    assert any("itself" in v for v in S.check_call(S.SkillCall("place_on", {"support": "remote_control_1"}), ctx))

    class Ex:
        def __init__(self):
            self.moves = []

        def move(self, name, T):
            self.moves.append((name, np.asarray(T).copy()))

        def open_gripper(self):
            return True

    ex = Ex()
    rb = S.RealBackend(executor=ex, perceive=None, hand_eye={}, world=world, support_z=lambda: 0.2128)
    rb._held_offset = 0.2253 - 0.2128          # gripped 12.5 mm above the table
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.30, 0.12, 0.29]
    rb._last_pose = T
    res = rb.place_on("tape_2")
    names = [n for n, _ in ex.moves]
    assert names == ["place_above", "place", "retreat_up"]
    release = ex.moves[1][1]
    assert release[2, 3] == pytest.approx(0.2378 + 0.0125 + 0.010)   # support top + grip height + drop
    assert release[0, 3] == pytest.approx(0.32) and release[1, 3] == pytest.approx(0.0)
    assert res.evidence["support_top_z"] == pytest.approx(0.2378)


def test_scan_keeps_non_graspable_supports():
    from pipeline.autonomy import GraspCandidate, Perception

    T = np.eye(4)
    T[:3, 3] = [0.3, 0.12, 0.225]
    cand = GraspCandidate("1", 0, 0.9, np.eye(4), T, 0.04)
    perception = Perception(candidates=[cand], segments={
        "1": {"label": "remote control", "xyz": [0.3, 0.12, 0.22], "top_z": 0.224},
        "2": {"label": "tape", "xyz": [0.32, 0.0, 0.225], "top_z": 0.238}})
    rb = S.RealBackend(executor=None, perceive=lambda *a, **k: perception, hand_eye={}, world=S.WorldState(),
                       labeller=lambda s, c: {"1": "remote_control_1", "2": "tape_2"}[s])
    objs = rb.scan().outputs["objects"]
    assert objs["tape_2"]["graspable"] is False and objs["tape_2"]["top_z"] == 0.238
    assert objs["remote_control_1"]["graspable"] is True
