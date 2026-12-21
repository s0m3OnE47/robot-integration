"""Arm-health regressions using saved records, mock actions, and installed model files."""

import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from benchmarks.arm_health.inventory import Sample, load
from benchmarks.arm_health.test_freshness import exe
from pipeline import curobo_pick
from pipeline.autonomy import DEFAULT_WORKSPACE, LIVE_ZONE_1127_REARRANGED
from pipeline.live_gate import check_live_gate
from test_curobo_pick import FakeGuard, FakeReach, _cand, _executor, _plan_fn

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "docs/pick_place_trials"


@pytest.mark.parametrize(
    "batch,zone,accepted",
    [
        ("20261127_170503_rearr_stock10", DEFAULT_WORKSPACE, False),
        ("20261127_190646_closer10_final", LIVE_ZONE_1127_REARRANGED, True),
    ],
    ids=["stock-zone-refusal", "final-batch-pass"],
)
def test_motion_replays_recorded_trials_through_the_live_gate(batch, zone, accepted):
    directory = TRIALS / batch
    trials = [json.loads(path.read_text()) for path in sorted(directory.glob("T[0-9][0-9].json"))]
    assert len(trials) == 10
    assert all(trial["dry_run"] and trial["motion_sent"] == 0 for trial in trials)
    assert all(trial["ok"] is accepted for trial in trials)
    session = json.loads((directory / "session.json").read_text())
    box_key = (session.get("drop_map") or {}).get("box_key")
    recorded_time = datetime.strptime(batch[:15], "%Y%m%d_%H%M%S").timestamp()

    gate = check_live_gate(directory, zone, box_key, now=recorded_time)

    assert gate.ok is accepted, gate.reasons
    assert gate.evidence["trials"] == 10
    if accepted:
        assert min(gate.evidence["min_margin_mm"].values()) >= 5
    else:
        assert any(reason.startswith("dry-run trials failed:") for reason in gate.reasons)
        assert any("outside workspace" in trial["reason"] for trial in trials)


@pytest.mark.parametrize(
    "reply,refusal",
    [
        ({"success": True, "traj": {}}, "no approach phase"),
        ({"success": False, "status": "TIMEOUT"}, "MotionGen: TIMEOUT"),
    ],
    ids=["empty-success-reply", "timeout-reply"],
)
def test_curobo_refused_reply_tries_the_next_candidate(monkeypatch, reply, refusal):
    reach = FakeReach()
    successful_plan = reach.plan_grasp(np.zeros(7), np.eye(4))
    plan = Mock(side_effect=[reply, successful_plan])
    monkeypatch.setattr(reach, "plan_grasp", plan)
    guard = FakeGuard(refuse_first=False)
    executor, inner = _executor(reach, guard)
    perception = SimpleNamespace(candidates=[_cand(0), _cand(1, x=0.29)], run_dir=None, segments={})

    candidate, _, report = executor.select_candidate(perception, [], plan_fn=_plan_fn, box=DEFAULT_WORKSPACE)

    assert candidate.index == 1
    assert refusal in report["tried"][0]["refused"]
    assert plan.call_count == 2
    assert [call[0] for call in guard.calls] == ["curobo_approach", "curobo_grasp", "curobo_lift"]
    assert inner.requests == []


def test_curobo_refreshes_world_before_rechecking_cached_path(monkeypatch, tmp_path):
    reach = FakeReach()
    executor, inner = _executor(reach, FakeGuard(refuse_first=False))
    executor.scene_key = (("remote", 0.3, 0.0, 0.25, 0.0, None),)
    monkeypatch.setattr(curobo_pick, "model_key", lambda: "test-model")
    old_capture = tmp_path / "old"
    new_capture = tmp_path / "new"
    uploads = []
    monkeypatch.setattr(executor, "_world_for", lambda capture, mask: uploads.append(capture) or {})

    def collide(positions):
        assert uploads[-1] == new_capture
        return np.zeros(len(positions)), np.full(len(positions), 0.001)

    monkeypatch.setattr(reach, "collide", collide, raising=False)
    perception = SimpleNamespace(candidates=[_cand(0)], run_dir=old_capture, segments={})
    first, _, _ = executor.select_candidate(perception, [], plan_fn=_plan_fn, box=DEFAULT_WORKSPACE)
    perception = SimpleNamespace(candidates=[_cand(1, x=0.29)], run_dir=new_capture, segments={})

    second, _, report = executor.select_candidate(perception, [], plan_fn=_plan_fn, box=DEFAULT_WORKSPACE)

    assert first.index == 0 and second.index == 1
    assert report.get("cache") != "hit" and executor.cache_hits == 0
    assert uploads == [old_capture, new_capture, new_capture]
    assert len(reach.plans) == 2 and inner.requests == []


@pytest.fixture
def moveit_client_module():
    pytest.importorskip("rclpy")
    return pytest.importorskip("pipeline.moveit_client", exc_type=ImportError)


def test_moveit_gripper_refuses_missing_action_server(moveit_client_module):
    action = Mock()
    action.wait_for_server.return_value = False
    client = SimpleNamespace(_gripper_clients={"left": action}, get_logger=Mock())

    result = moveit_client_module.MoveItPickClient.set_gripper(client, "left", 0.004)

    assert not result and result.outcome == "not_ready"
    assert "/left_gripper_controller/gripper_cmd" in result.detail
    action.send_goal_async.assert_not_called()


def test_moveit_gripper_cancels_accepted_goal_without_result(moveit_client_module, monkeypatch):
    import rclpy

    module = moveit_client_module
    handle = Mock(accepted=True)
    handle.get_result_async.return_value.done.return_value = False
    action = Mock()
    action.wait_for_server.return_value = True
    action.send_goal_async.return_value.done.return_value = True
    action.send_goal_async.return_value.result.return_value = handle
    client = SimpleNamespace(_gripper_clients={"right": action}, get_logger=Mock())
    spin_complete = Mock()
    monkeypatch.setattr(rclpy, "spin_until_future_complete", spin_complete)
    monkeypatch.setattr(rclpy, "spin_once", Mock())
    clocks = iter([10.0, 10.0, 10.1])
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: next(clocks)))

    result = module.MoveItPickClient.set_gripper(client, "right", 0.004, timeout_sec=0.05)

    assert not result and result.outcome == "timeout"
    handle.cancel_goal_async.assert_called_once_with()
    spin_complete.assert_called_with(client, handle.cancel_goal_async.return_value, timeout_sec=1.0)
    goal = action.send_goal_async.call_args.args[0]
    assert goal.command.name == ["openarm_right_finger_joint1"]
    assert list(goal.command.position) == [0.004]


def test_moveit_gripper_mock_server_observes_cancellation(moveit_client_module, monkeypatch):
    import rclpy
    from rclpy.action import ActionServer, CancelResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor

    module = moveit_client_module
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
    monkeypatch.setattr(module, "ARM_GROUPS", {
        side: {**config, "gripper_action": f"/motion_health{config['gripper_action']}"}
        for side, config in module.ARM_GROUPS.items()
    })
    action_type = module.ParallelGripperCommand
    canceled = Event()
    stop = Event()

    def execute(goal):
        deadline = time.monotonic() + 6
        while not stop.wait(0.01) and time.monotonic() < deadline:
            if goal.is_cancel_requested:
                goal.canceled()
                canceled.set()
                return action_type.Result()
        goal.abort()
        return action_type.Result()

    with rclpy.init():
        client = module.MoveItPickClient(node_name="health_gripper_client")
        node = rclpy.create_node("health_mock_gripper_controller")
        server = ActionServer(
            node, action_type, module.ARM_GROUPS["right"]["gripper_action"],
            execute_callback=execute, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup(),
        )
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        thread = Thread(target=executor.spin, daemon=True)
        thread.start()
        try:
            missing = client.set_gripper("left", 0.004)
            assert not missing and missing.outcome == "not_ready"
            response = client.set_gripper("right", 0.004, timeout_sec=1.0)
            assert not response and response.outcome == "timeout"
            assert canceled.wait(2), "mock controller did not observe cancellation"
        finally:
            stop.set()
            executor.shutdown(timeout_sec=3)
            thread.join(timeout=3)
            server.destroy()
            node.destroy_node()
            client.destroy_node()


@pytest.fixture
def mock_bringup(monkeypatch):
    launch = pytest.importorskip("launch")
    module = pytest.importorskip("openarm_bringup.robot_launch", exc_type=ImportError)
    context = launch.LaunchContext()
    context.launch_configurations.update({
        "arm_type": "v10", "hardware_type": "mock", "use_fake_hardware": "false",
        "description_package": "openarm_description", "runtime_config_package": "openarm_bringup",
        "left_can_interface": "can0", "right_can_interface": "can1", "can_fd": "false",
        "arm_prefix": "inspection", "robot_controller": "joint_trajectory_controller",
        "controllers_file": "openarm_bimanual_moveit_controllers.yaml", "use_rviz": "true",
    })
    monkeypatch.setattr(module, "Node", lambda **kwargs: kwargs)
    return module, context


def test_ros_spawner_refuses_missing_controller_parameters(mock_bringup, tmp_path, monkeypatch):
    module, context = mock_bringup
    actions = module.start_robot(context)
    manager = next(action for action in actions if action["executable"] == "ros2_control_node")
    spawner = next(action for action in actions if action["executable"] == "spawner")
    arguments = spawner["arguments"]
    parameter_index = arguments.index("-p") + 1
    configured = Path(arguments[parameter_index])
    assert configured == Path(manager["parameters"][1]) and configured.is_file()
    manager_description = ET.fromstring(manager["parameters"][0]["robot_description"])
    assert {plugin.text for plugin in manager_description.findall("ros2_control/hardware/plugin")} == {
        "mock_components/GenericSystem"
    }

    missing = tmp_path / configured.name
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
    monkeypatch.setenv("ROS_HOME", str(tmp_path))
    from ament_index_python.packages import get_package_prefix

    program = Path(get_package_prefix("controller_manager")) / "lib/controller_manager/spawner"
    fault_args = arguments.copy()
    fault_args[parameter_index] = str(missing)
    result = subprocess.run(
        [str(program), *fault_args],
        text=True, capture_output=True, timeout=10,
    )

    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr and str(missing) in result.stderr


def test_can_observer_recovers_after_all_recorded_motors_go_quiet(exe, tmp_path):
    rows = load(ROOT / "benchmarks/arm_health/traces/second.csv.gz")
    first_after_gap = 100
    gap_ns = 400_000_000
    delayed = [
        row._replace(send_ns=row.send_ns + gap_ns, read_ns=row.read_ns + gap_ns)
        if row.cycle >= first_after_gap else row
        for row in rows
    ]
    capture = tmp_path / "all-motors-pause.csv.gz"
    with gzip.open(capture, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(Sample._fields)
        writer.writerows(delayed)

    run = subprocess.run(
        [sys.executable, "-m", "benchmarks.arm_health.observe", str(exe), "--replay", str(capture)],
        cwd=ROOT, text=True, capture_output=True, check=True, timeout=15,
    )

    events = [line.split() for line in run.stdout.splitlines()]
    first_arrival = min(row.read_ns for row in delayed if row.cycle == first_after_gap)
    motors = {f"{row.bus}/J{row.motor}" for row in delayed}
    assert len(events) == 32
    assert {(motor, int(timestamp), event) for motor, timestamp, event in events[:16]} == {
        (motor, first_arrival, "stale") for motor in motors
    }
    assert {(motor, int(timestamp), event) for motor, timestamp, event in events[16:]} == {
        (f"{row.bus}/J{row.motor}", row.read_ns, "recovered")
        for row in delayed if row.cycle == first_after_gap + 2
    }


def _robot_description(actions):
    publisher = next(action for action in actions if action["package"] == "robot_state_publisher")
    return publisher["parameters"][0]["robot_description"]


def _xml_structure(element):
    return element.tag, element.attrib, (element.text or "").strip(), [
        _xml_structure(child) for child in element
    ]


def _model_elements(root):
    return {
        (child.tag, child.get("name")): _xml_structure(child)
        for child in root if child.tag != "ros2_control"
    }


@pytest.mark.parametrize("snapshot", [
    "pipeline/model/openarm_v10_bimanual.urdf",
    "tests/data/openarm_v10_bimanual.urdf",
])
def test_urdf_deployed_v1_matches_full_planner_snapshot(mock_bringup, snapshot):
    module, context = mock_bringup
    installed = ET.fromstring(_robot_description(module.start_robot(context, use_moveit=True)))
    cached = ET.parse(ROOT / snapshot).getroot()
    assert installed.attrib == cached.attrib

    # Compare kinematics, limits, inertias, and visual/collision geometry. The
    # planning snapshots omit ros2_control, which does not describe geometry.
    assert _model_elements(installed) == _model_elements(cached)


@pytest.mark.parametrize("use_moveit", [False, True], ids=["standalone", "moveit"])
def test_rviz_mock_config_resolves_model_and_fixed_frame(mock_bringup, use_moveit):
    module, context = mock_bringup
    actions = module.start_robot(context, use_moveit=use_moveit)
    rviz = next(action for action in actions if action["package"] == "rviz2")
    publisher = next(action for action in actions if action["package"] == "robot_state_publisher")
    assert rviz["condition"].evaluate(context)
    assert rviz["namespace"] == publisher["namespace"]
    assert rviz["arguments"][0] == "-d"
    manager = yaml.safe_load(Path(rviz["arguments"][1]).read_text())["Visualization Manager"]
    description = _robot_description(actions)
    model = ET.fromstring(description)
    fixed_frame = manager["Global Options"]["Fixed Frame"]
    assert model.find(f"link[@name='{fixed_frame}']") is not None

    displays = {display["Class"]: display for display in manager["Displays"]}
    if use_moveit:
        config = displays["moveit_rviz_plugin/MotionPlanning"]
        parameters = rviz["parameters"][0]
        assert parameters[config["Robot Description"]] == description
    else:
        config = displays["rviz_default_plugins/RobotModel"]
        assert config["Description Source"] == "Topic"
        assert (config["Description Topic"]["Value"], "robot_description") in rviz["remappings"]
        assert "rviz_default_plugins/TF" in displays


def test_rviz_standalone_requests_latched_robot_description(mock_bringup):
    module, context = mock_bringup
    actions = module.start_robot(context)
    rviz = next(action for action in actions if action["package"] == "rviz2")
    displays = yaml.safe_load(Path(rviz["arguments"][1]).read_text())["Visualization Manager"]["Displays"]
    model = next(display for display in displays if display["Class"] == "rviz_default_plugins/RobotModel")
    assert model["Description Topic"]["Durability Policy"] == "Transient Local"


def test_rviz_moveit_default_planning_group_exists(mock_bringup):
    module, context = mock_bringup
    actions = module.start_robot(context, use_moveit=True)
    rviz = next(action for action in actions if action["package"] == "rviz2")
    displays = yaml.safe_load(Path(rviz["arguments"][1]).read_text())["Visualization Manager"]["Displays"]
    display = next(display for display in displays if display["Class"] == "moveit_rviz_plugin/MotionPlanning")
    semantic = ET.fromstring(rviz["parameters"][0]["robot_description_semantic"])
    group = display["Planning Request"]["Planning Group"]
    assert semantic.find(f"group[@name='{group}']") is not None
