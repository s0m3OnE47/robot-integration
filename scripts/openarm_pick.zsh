#!/usr/bin/env zsh
# Bring up OpenArm bimanual (v10) + MoveIt move_group, then print how to run a pick.
#
# Usage:
#   zsh scripts/openarm_pick.zsh
#   zsh scripts/openarm_pick.zsh --run-dir outputs/grasp_runs/<ts>
#   zsh scripts/openarm_pick.zsh --run-dir outputs/grasp_runs/<ts> --execute --arm auto
#   zsh scripts/openarm_pick.zsh --no-prompt     # no terminal: runs until it gets INT or TERM (Studio uses this)

set -euo pipefail

OPENARM_ROS2="${OPENARM_ROS2:-$HOME/Projects/Work/openarm_ros2}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Reject even argparse abbreviations before touching CAN or starting drivers.
for arg in "$@"; do
  if [[ "$arg" == --?* && "--execute" == "$arg"* ]]; then
    python3 "$REPO_ROOT/pipeline/pickup_guard.py" || exit 2
  fi
done

no_prompt=0
[[ "${1:-}" == "--no-prompt" ]] && { no_prompt=1; shift; }

# A second copy means two planners and two motor drivers on one robot.
# Studio's own plan-only MoveIt runs in ROS domain 43 and does not count.
old=()
for pid in $(pgrep -f '^[^ ]*/(move_group|ros2_control_node)( |$)'); do
  tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx 'ROS_DOMAIN_ID=43' || old+=("$pid")
done
if (( ${#old} )); then
  echo "An earlier bring-up is still running (${old[*]}). Nothing was started." >&2
  echo "Support raised arms (they go limp), run: zsh scripts/teardown.sh, then start this again." >&2
  exit 1
fi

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

# A script's background jobs ignore INT, the only signal that ends `ros2 launch` cleanly: env turns it back on.
echo "Launching openarm_bringup bimanual (v10, can_fd:=false)..."
# The stock launch defaults are right_can_interface:=can0 / left:=can1, which is
# inverted on this robot: verified 2026-11-01 by nudging the can1 arm, the
# robot's RIGHT arm moved. So can0 = robot left, can1 = robot right.
env --default-signal=INT ros2 launch openarm_bringup openarm.bimanual.launch.py \
  arm_type:=v10 can_fd:=false \
  left_can_interface:=can0 right_can_interface:=can1 &
bringup_pid=$!

echo "Launching MoveIt move_group..."
env --default-signal=INT ros2 launch openarm_bimanual_moveit_config move_group.launch.py &
moveit_pid=$!

scene_pid=""
family() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; family "$c"; done }
group=$(ps -o pgid= -p $$)
mine() { kill -0 "$1" 2>/dev/null && (( $(ps -o pgid= -p "$1" 2>/dev/null || echo 0) == group )) }
# The programs of both launches, noted while both run: a launch that dies leaves them behind without a parent.
nodes=()
note_nodes() {
  local now=($(family "$bringup_pid") $(family "$moveit_pid"))
  if kill -0 "$bringup_pid" 2>/dev/null && kill -0 "$moveit_pid" 2>/dev/null; then nodes=($now); fi
}
cleanup() {
  trap - EXIT
  trap '' INT TERM HUP
  # Every step must run. With -e the kill of a scene watcher that had already ended also ended this clean-up, and
  # systemd then killed the controller before it could switch the motors off (2026-12-28).
  set +e
  local pid i left=()
  local led=($(family "$bringup_pid") $(family "$moveit_pid"))
  local all=($led)
  for pid in $nodes; do
    (( ${led[(Ie)$pid]} )) || ! mine "$pid" || { all+=("$pid"); kill -INT "$pid" 2>/dev/null; }
  done
  # INT, not TERM: on TERM `ros2 launch` quits at once and leaves its nodes running
  # (2026-12-25: three move_group processes after three bring-ups).
  for pid in "$moveit_pid" "$bringup_pid"; do kill -INT "$pid" 2>/dev/null; done
  [[ -n "$scene_pid" ]] && kill "$scene_pid" 2>/dev/null
  # auto_session.py replaces our scene watcher with its own detached one.
  # Anchored: an unanchored pattern also matches any shell whose text mentions it.
  pkill -f '^[^ ]*python3 [^ ]*scripts/publish_static_scene\.py' 2>/dev/null
  # Wait for the motors to be disabled, so a new bring-up cannot overlap this one.
  echo "Stopping bring-up..."
  for i in {1..20}; do
    left=()
    for pid in "$moveit_pid" "$bringup_pid" $all; do mine "$pid" && left+=("$pid"); done
    (( ${#left} )) || break
    sleep 1
  done
  if (( ${#left} )); then
    echo "Bring-up still stopping (${left[*]}): run zsh scripts/teardown.sh before starting again." >&2
  else
    echo "Bring-up stopped."
  fi
}
trap cleanup EXIT
# A trap that only ran cleanup left the script sitting at `read` after Ctrl-C,
# with the robot stack dead: looked running, was not.
trap 'exit 130' INT TERM HUP

echo "Waiting for move_action / joint trajectory controllers..."
for i in {1..90}; do
  if ros2 action list 2>/dev/null | grep -q move_action; then
    if ros2 action list 2>/dev/null | grep -q left_joint_trajectory_controller; then
      echo "Controllers + MoveIt ready."
      # The measured table goes into the planning scene permanently, and is
      # re-added if move_group restarts. Without it MoveIt plans through the
      # table (docs/TABLE_AND_CALIBRATION.md). --dynamic: its height follows
      # each perception run, within +/-3 cm of the configured value.
      python3 "$REPO_ROOT/scripts/publish_static_scene.py" --watch --dynamic &
      scene_pid=$!
      break
    fi
  fi
  sleep 1
  if [[ "$i" -eq 90 ]]; then
    echo "Timed out waiting for MoveIt / controllers." >&2
    exit 1
  fi
done

note_nodes
if (( ! no_prompt )); then
echo
echo "Measure camera mount, then sync hand-eye:"
echo "  edit $OPENARM_ROS2/openarm_description/assets/robot/openarm_v1.0/config/camera/camera_mount.yaml"
echo "  cd $REPO_ROOT && python3 -m pipeline.sync_camera_mount"
echo "  Calibration flags alone cannot release the pickup lock."
echo
echo "Dry-run pick plan (no motion):"
echo "  cd $REPO_ROOT"
echo "  python3 -m pipeline.execute_pick --run-dir <grasp_run_dir> --arm auto"
echo
echo "Hardware pickup locked. See docs/PICKUP_LOCK.md."
echo
fi

if [[ "$#" -gt 0 ]]; then
  echo "Running: python3 -m pipeline.execute_pick $*"
  cd "$REPO_ROOT"
  python3 -m pipeline.execute_pick "$@"
  echo "Press Enter to tear down bringup..."
  read -r
elif (( no_prompt )); then
  echo "Bringup running (bringup=$bringup_pid move_group=$moveit_pid)."
  while kill -0 "$bringup_pid" 2>/dev/null && kill -0 "$moveit_pid" 2>/dev/null; do note_nodes; sleep 1; done
  echo "Part of the bring-up ended by itself. Stopping the rest." >&2
  exit 1
else
  echo "Bringup running (bringup=$bringup_pid move_group=$moveit_pid). Press Enter to stop..."
  read -r
fi
