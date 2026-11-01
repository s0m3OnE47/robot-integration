#!/usr/bin/env zsh
# Bring up OpenArm with FAKE hardware, isolated from the real robot.
#
# Why: on 2026-11-01 a fake-hardware bringup was launched in the same
# ROS_DOMAIN_ID as a live real stack. Both controller managers then served
# /left_gripper_controller/gripper_cmd, so test goals intended for fake
# hardware were delivered to the REAL left gripper and drove it through a
# hard stop. Nothing in the ROS graph distinguishes the two; only the domain
# ID does. This script refuses to start unless it is isolated.
#
# Usage:
#   zsh scripts/fake_bringup.zsh              # domain 42
#   FAKE_DOMAIN=77 zsh scripts/fake_bringup.zsh

set -uo pipefail

FAKE_DOMAIN="${FAKE_DOMAIN:-42}"
REAL_DOMAIN="${REAL_DOMAIN:-0}"
OPENARM_ROS2="${OPENARM_ROS2:-$HOME/Projects/Work/openarm_ros2}"

if [[ "$FAKE_DOMAIN" == "$REAL_DOMAIN" ]]; then
  echo "REFUSING: FAKE_DOMAIN ($FAKE_DOMAIN) equals REAL_DOMAIN ($REAL_DOMAIN)." >&2
  echo "A fake controller manager in the real domain will answer real action calls." >&2
  exit 2
fi

# A live real stack anywhere in this shell's view means the domain is in use.
if pgrep -f "ros2_control_node" >/dev/null 2>&1; then
  echo "WARNING: a ros2_control_node is already running." >&2
  echo "If that is the REAL robot stack, stop it first (zsh scripts/teardown.sh)," >&2
  echo "otherwise fake goals may reach real hardware." >&2
  echo >&2
fi

echo "Starting FAKE hardware in ROS_DOMAIN_ID=$FAKE_DOMAIN (real robot is domain $REAL_DOMAIN)."
echo "Any tool you use against this stack must set ROS_DOMAIN_ID=$FAKE_DOMAIN too."
echo

set +u
source /opt/ros/lyrical/setup.zsh
source "$OPENARM_ROS2/install/setup.zsh"
set -u

export ROS_DOMAIN_ID="$FAKE_DOMAIN"
exec ros2 launch openarm_bringup openarm.bimanual.launch.py \
  arm_type:=v10 can_fd:=false use_fake_hardware:=true
