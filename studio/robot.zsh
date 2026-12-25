#!/usr/bin/env zsh
# Runs one robot script with ROS sourced, in the robot's ROS domain (the caller's ROS_DOMAIN_ID, default 0).
source /opt/ros/lyrical/setup.zsh
source ${OPENARM_ROS2_WS:-$HOME/Projects/Work/openarm_ros2}/install/setup.zsh
exec /usr/bin/python3 -u "$@"
