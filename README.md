# OpenArm V1 · Dual-arm manipulation and test automation

**Aniket Dhere** · [System overview](https://github.com/s0m3OnE47/openarm) · [Mechanical design](https://github.com/s0m3OnE47/openarm_description) · [ROS 2](https://github.com/s0m3OnE47/openarm_ros2) · [CAN](https://github.com/s0m3OnE47/openarm_can)

I built this prototype on [Enactic’s OpenArm](https://github.com/enactic/openarm) to investigate how a robot can pick up everyday objects on a crowded desk. Each arm has seven joints and a gripper. My work connects a 3D-printed stereo head, perception, motion planning and motor diagnostics. Recorded scenes let me test a change against the same inputs before I try it on hardware.

**Hardware test** · [16 motors, 24,000 replies and a pause in the host sampler](benchmarks/arm_health/) · Python capture, C++17 timing monitor, recorded timing, replayed faults and model checks.

## Four engineering decisions

| Question | What I measured and changed | Evidence |
| --- | --- | --- |
| Does a timeout prove a reply was lost? | On Linux virtual CAN, one 500 Hz trial showed 60 empty slots but only 12 unanswered requests. Sequence numbers separated delayed replies from deliberate omissions. | [Benchmark, plots and tests](benchmarks/motor_can/) · [PDF](benchmarks/motor_can/OpenArm-CAN-Benchmark.pdf) |
| Why did a stationary remote appear to move? | A proposed camera correction shifted the remote sideways by 11 mm and increased the apparent desk tilt from 1.03° to 2.15°. The fitted calibration already included the rotation. I kept the original transform and added a regression test. | [Investigation](docs/CAMERA_FRAME_RECTIFICATION.md) · [Test](tests/test_hand_eye_rectified.py) |
| Can an operator check every joint with the arms mounted? | In simulation, moving the shoulder just 4° inward from hanging brought the hand into the stand. The 39 checks per arm run on the mounted robot. The full J1, J2 and J4 sweeps are done by hand, in poses the model check found clear of the desk, stand and head. | [Operator guide](docs/ZERO_GUIDE.md) · [Clearance checker](scripts/check_zero_clearance.py) |
| Did faster inference preserve the detections? | On an RTX 3080, mean time for segmentation, depth and grasp generation fell from 402 to 339 ms. The TensorRT and PyTorch runs both detected all 74 objects across 18 captures. | [Benchmark and accuracy checks](docs/TENSORRT_TEST_REPORT.md) |

[![Calibration guide with the selected motor in orange and the moving linkage in teal](docs/images/zero-guide/wrist.png)](docs/ZERO_GUIDE.md)

## From a stereo pair to a motion plan

1. **Perception.** A Jetson streams camera images to the workstation. The [perception pipeline](pipeline/README.md) combines object masks and stereo depth to reconstruct objects in the robot frame.
2. **Planning.** The planner evaluates candidate grasps, reachability and collisions. The [table guard](pipeline/table_guard.py) checks clearance before a descent. The [trial log](docs/PICK_PLACE_LOG.md) records both rejected and accepted plans.
3. **Hardware.** ROS 2 connects the arms to separate CAN buses. The [guided checks](pipeline/zero_guide.py) compare feedback with the model and flag incomplete measurements.

**Scope of the results.** A successful dry run means that a plan passed the software checks. Measuring physical pick success requires separate hardware trials. The [placement search](docs/drop_search/) and [diagnostic scripts](scratch/) document experiments on specific desk layouts.

## Run a small test offline

With Python 3 and pytest installed, run these commands from a fresh checkout. This example uses synthetic object positions and needs no submodules, GPU, camera or robot.

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_scene_cache.py
```

The six tests check when the planner can reuse a previous scene. Small measurement variations should match. Moving the remote, turning the box too far or changing an object label should invalidate the match.

### Reproduce the 11 mm camera shift

With NumPy and PyYAML installed, run the camera checks directly. The [recorded geometry](tests/fixtures/hand_eye/) includes the depth map and object labels for the remote control and box. The test prints the change in each object’s estimated position and the desk tilt under both calibration choices.

```sh
python3 tests/test_hand_eye_rectified.py
```

## Explore the 3D model

Install NumPy, PyYAML, PySide6 and VTK in your Python environment.

Start with the [visual zero guide](docs/ZERO_GUIDE.md). It opens in offline practice on the calibrated, two-arm model. No camera, controller or robot connection is needed for practice or the kinematics lab.

```bash
python3 scripts/calibrate_zero_soft.py
```

| Task | Start here |
| --- | --- |
| Find a motor, check its movement or review both stops | [Practice guide](docs/ZERO_GUIDE.md#find-a-motor-and-follow-the-movement) · [Steps and validation](pipeline/zero_guide.py) |
| Check the gripper | [J8 checks](docs/ZERO_GUIDE.md#what-each-step-checks) · [Status reader](pipeline/zero_reader.py) |
| Try a gripper target without vision | [FK / IK lab](docs/ZERO_GUIDE.md#try-a-gripper-target) · [Kinematics](pipeline/droop.py) |
| Inspect the neck, head, cameras and Jetson | [V1 assembly notes](https://github.com/s0m3OnE47/openarm_description/blob/main/docs/v1-head.md) · [Expanded robot model](pipeline/model/openarm_v10_bimanual.urdf) |
| Review the desk and operating limits | [Static scene](config/static_scene.yaml) · [Table and calibration notes](docs/TABLE_AND_CALIBRATION.md) · [Guard](pipeline/table_guard.py) |
| Verify a model change | [Offline tests](docs/ZERO_GUIDE.md#verify-a-model-change) · [Clearance checker](scripts/check_zero_clearance.py) |
| Work on perception and grasping | [Pipeline](pipeline/README.md) · [Calibration files](pipeline/calib/README.md) · [Test protocol](docs/TEST_PROTOCOL.md) |

## Related repositories

The [OpenArm workspace index](https://github.com/s0m3OnE47/openarm) links the five forks. The [ROS 2 manifest](https://github.com/s0m3OnE47/openarm_ros2/blob/main/openarm.repos) pins matching description and CAN revisions for reproducible builds. The integration guide uses the expanded V1 model stored here.

The zero guide can record disabled encoder feedback only after an explicit choice of arm and a preparation checklist. It never changes motor zeros. Its [movement test](docs/ZERO_GUIDE.md#movement-test) is the one part that moves the arm: 5° per motor, one at a time, on a button press. Other tools in the workspace can move hardware. Read the relevant procedure before using them.
