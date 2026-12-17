# OpenArm V1 integration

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

The zero guide can record disabled encoder feedback only after an explicit choice of arm and a preparation checklist. It never changes motor zeros. Other tools in the workspace can move hardware. Read the relevant procedure before using them.
