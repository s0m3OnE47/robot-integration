#!/usr/bin/env zsh
# STOP EVERYTHING. Cancels active OpenArm motion goals, then kills pick processes.
#
# Usage:
#   zsh scripts/stop.sh          # cancel goals + kill pipeline clients
#   zsh scripts/stop.sh --list   # show what is running, change nothing
#
# Why this exists: Ctrl-C on a pick script only kills the *client*. The
# controller keeps executing the trajectory it already accepted. This cancels
# the goal so the arm holds where it is.

set -uo pipefail

OPENARM_ROS2="${OPENARM_ROS2:-$HOME/Projects/Work/openarm_ros2}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-stop}"

echo "================ OPENARM STOP ================"

# 1) Cancel accepted trajectories (the part Ctrl-C does not do).
set +u
source /opt/ros/lyrical/setup.zsh 2>/dev/null
source "$OPENARM_ROS2/install/setup.zsh" 2>/dev/null
set -u

if [[ "$MODE" == "--list" ]]; then
  python3 "$REPO_ROOT/scripts/estop.py" --list
else
  python3 "$REPO_ROOT/scripts/estop.py" --yes
fi
rc=$?

# 2) Kill anything that would send more goals.
if [[ "$MODE" != "--list" ]]; then
  echo
  for pat in "pipeline.execute_pick" "pipeline.compute_grasp" "openarm_smoke_move" "execute_pick"; do
    if pgrep -f "$pat" >/dev/null 2>&1; then
      echo "killing: $pat"
      pkill -f "$pat" 2>/dev/null || true
    fi
  done
  echo
  echo "Motion clients stopped."
fi

echo "=============================================="
if [[ $rc -ne 0 ]]; then
  echo "!! estop returned $rc -- check the arm, use the physical e-stop if unsure."
fi
exit $rc
