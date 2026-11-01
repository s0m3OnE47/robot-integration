#!/usr/bin/env zsh
# Bring up OpenArm bimanual (v10) + MoveIt move_group, then print how to run a pick.
#
# Usage:
#   zsh scripts/openarm_pick.zsh
#   zsh scripts/openarm_pick.zsh --run-dir outputs/grasp_runs/<ts>
#   zsh scripts/openarm_pick.zsh --run-dir outputs/grasp_runs/<ts> --execute --arm auto

set -euo pipefail

OPENARM_ROS2="${OPENARM_ROS2:-$HOME/Projects/Work/openarm_ros2}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "Configuring SocketCAN..."
openarm-can-configure-socketcan can0 || true
openarm-can-configure-socketcan can1 || true

# ROS/colcon setup scripts reference unset TRACE vars; nounset must be off while sourcing.
set +u
# shellcheck disable=SC1091
source /opt/ros/lyrical/setup.zsh
# shellcheck disable=SC1091
source "$OPENARM_ROS2/install/setup.zsh"
set -u
cd "$OPENARM_ROS2"

echo "Launching openarm_bringup bimanual (v10, can_fd:=false)..."
# The stock launch defaults are right_can_interface:=can0 / left:=can1, which is
# inverted on this robot: verified 2026-11-01 by nudging the can1 arm, the
# robot's RIGHT arm moved. So can0 = robot left, can1 = robot right.
ros2 launch openarm_bringup openarm.bimanual.launch.py \
  arm_type:=v10 can_fd:=false \
  left_can_interface:=can0 right_can_interface:=can1 &
bringup_pid=$!

echo "Launching MoveIt move_group..."
ros2 launch openarm_bimanual_moveit_config move_group.launch.py &
moveit_pid=$!

cleanup() {
  for pid in "$moveit_pid" "$bringup_pid"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

echo "Waiting for move_action / joint trajectory controllers..."
for i in {1..90}; do
  if ros2 action list 2>/dev/null | grep -q move_action; then
    if ros2 action list 2>/dev/null | grep -q left_joint_trajectory_controller; then
      echo "Controllers + MoveIt ready."
      break
    fi
  fi
  sleep 1
  if [[ "$i" -eq 90 ]]; then
    echo "Timed out waiting for MoveIt / controllers." >&2
    exit 1
  fi
done

echo
echo "Measure camera mount, then sync hand-eye:"
echo "  edit $OPENARM_ROS2/openarm_description/assets/robot/openarm_v1.0/config/camera/camera_mount.yaml"
echo "  cd $REPO_ROOT && python3 -m pipeline.sync_camera_mount"
echo "  (set placeholder: false before --execute)"
echo
echo "Dry-run pick plan (no motion):"
echo "  cd $REPO_ROOT"
echo "  python3 -m pipeline.execute_pick --run-dir <grasp_run_dir> --arm auto"
echo
echo "Execute on hardware:"
echo "  python3 -m pipeline.execute_pick --run-dir <grasp_run_dir> --arm auto --execute"
echo

if [[ "$#" -gt 0 ]]; then
  echo "Running: python3 -m pipeline.execute_pick $*"
  cd "$REPO_ROOT"
  python3 -m pipeline.execute_pick "$@"
  echo "Press Enter to tear down bringup..."
  read -r
else
  echo "Bringup running (bringup=$bringup_pid move_group=$moveit_pid). Press Enter to stop..."
  read -r
fi
