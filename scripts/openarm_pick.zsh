#!/usr/bin/env zsh
# Bring up OpenArm (same flow as ~/Projects/Work/demo/movearm.zsh), then print
# how to run a Contact-GraspNet pick.
#
# Usage:
#   zsh scripts/openarm_pick.zsh
#   zsh scripts/openarm_pick.zsh --run-dir outputs/grasp_runs/<ts>
#   zsh scripts/openarm_pick.zsh --run-dir outputs/grasp_runs/<ts> --execute

set -euo pipefail

OPENARM_ROS2="${OPENARM_ROS2:-$HOME/Projects/Work/openarm_ros2}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "Configuring SocketCAN..."
openarm-can-configure-socketcan can0 || true
openarm-can-configure-socketcan can1 || true

# shellcheck disable=SC1091
source "$OPENARM_ROS2/install/setup.zsh"
cd "$OPENARM_ROS2"

echo "Launching openarm_bringup (v10, can_fd:=false)..."
ros2 launch openarm_bringup openarm.launch.py arm_type:=v10 can_fd:=false &
launch_pid=$!

cleanup() {
  if kill -0 "$launch_pid" 2>/dev/null; then
    kill "$launch_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Waiting for joint_trajectory_controller..."
for i in {1..60}; do
  if ros2 action list 2>/dev/null | grep -q follow_joint_trajectory; then
    echo "Controllers ready."
    break
  fi
  sleep 1
  if [[ "$i" -eq 60 ]]; then
    echo "Timed out waiting for FollowJointTrajectory action." >&2
    exit 1
  fi
done

echo
echo "Fill hand-eye (set placeholder: false) before --execute:"
echo "  $REPO_ROOT/pipeline/calib/hand_eye.yaml"
echo
echo "Dry-run pick plan (no motion):"
echo "  cd $REPO_ROOT"
echo "  python3 -m pipeline.execute_pick --run-dir <grasp_run_dir>"
echo
echo "Execute on hardware:"
echo "  python3 -m pipeline.execute_pick --run-dir <grasp_run_dir> --execute"
echo

if [[ "$#" -gt 0 ]]; then
  echo "Running: python3 -m pipeline.execute_pick $*"
  cd "$REPO_ROOT"
  python3 -m pipeline.execute_pick "$@"
  echo "Press Enter to tear down bringup..."
  read -r
else
  echo "Bringup running (pid $launch_pid). Press Enter to stop..."
  read -r
fi
