#!/usr/bin/env zsh
# MoveIt 2 for the Studio: isolated ROS domain, localhost only, no controllers, no CAN.
source /opt/ros/lyrical/setup.zsh
source ${OPENARM_ROS2_WS:-$HOME/Projects/Work/openarm_ros2}/install/setup.zsh
export ROS_DOMAIN_ID=43 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
if [[ $1 == worker ]]; then exec /usr/bin/python3 -u ${0:A:h}/moveit_worker.py; fi
exec ros2 launch openarm_bimanual_moveit_config move_group.launch.py use_fake_hardware:=true
