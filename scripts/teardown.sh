#!/usr/bin/env zsh
# Tear down the whole OpenArm bring-up: ros2_control, MoveIt, RViz, and the
# robot_state_publisher.
#
# Why this exists: killing only the `ros2 launch` wrapper (or only
# ros2_control_node) can leave robot_state_publisher and RViz2 orphaned. An
# orphaned robot_state_publisher keeps broadcasting /tf from stale joint data,
# and a second one then fights the live one -- RViz shows a pose that does not
# match the robot. This kills every process and then verifies none survived.
#
# Usage:
#   zsh scripts/teardown.sh           # tear down
#   zsh scripts/teardown.sh --check   # report only, kill nothing

set -uo pipefail

PATTERNS=(
  "ros2 launch openarm"
  "ros2_control_node"
  "robot_state_publisher"
  "rviz2"
  "move_group"
  "openarm_estop"
  "publish_static_scene.py"
)

GROUPS=(
  "openarm.bimanual.launch.py"
  "openarm_bimanual_moveit_config"
  "bringup2.zsh"
  "bringup.zsh"
)

log() { print -r -- "$@" }

alive() {
  local found=0
  for p in "${PATTERNS[@]}"; do
    if pgrep -f "$p" >/dev/null 2>&1; then
      found=1
      pgrep -af "$p" | grep -v "zsh -c" | sed 's/^/    /'
    fi
  done
  return $((1 - found))
}

if [[ "${1:-}" == "--check" ]]; then
  log "Running OpenArm processes:"
  if ! alive; then log "  (none)"; fi
  exit 0
fi

log "=== OPENARM TEARDOWN ==="

# 1) Graceful: SIGINT the launch wrappers so lifecycle deactivate runs and the
#    motors are disabled (arms go limp) rather than left holding on dead pids.
for g in "${GROUPS[@]}"; do
  pids=$(pgrep -f "$g" 2>/dev/null | grep -v "zsh -c")
  if [[ -n "$pids" ]]; then
    log "SIGINT $g -> $pids"
    print -r -- "$pids" | while read -r pid; do kill -INT "$pid" 2>/dev/null; done
  fi
done
sleep 4

# 2) The controller itself, if the wrapper is already gone.
pids=$(pgrep -f "ros2_control_node" 2>/dev/null | grep -v "zsh -c")
if [[ -n "$pids" ]]; then
  log "SIGINT ros2_control_node -> $pids"
  print -r -- "$pids" | while read -r pid; do kill -INT "$pid" 2>/dev/null; done
  sleep 4
fi

# 3) Whatever is left (RViz and rsp orphans) gets TERM then KILL.
for p in robot_state_publisher move_group rviz2 publish_static_scene.py; do
  pids=$(pgrep -f "$p" 2>/dev/null | grep -v "zsh -c")
  [[ -z "$pids" ]] && continue
  log "TERM $p -> $pids"
  print -r -- "$pids" | while read -r pid; do kill -TERM "$pid" 2>/dev/null; done
done
sleep 2

for p in ros2_control_node robot_state_publisher move_group rviz2; do
  pids=$(pgrep -f "$p" 2>/dev/null | grep -v "zsh -c")
  [[ -z "$pids" ]] && continue
  log "KILL $p -> $pids"
  print -r -- "$pids" | while read -r pid; do kill -9 "$pid" 2>/dev/null; done
done
sleep 1

log ""
log "Verification:"
if ! alive; then
  log "  clean -- nothing left running"
  exit 0
else
  log "  !! processes survived, see above"
  exit 1
fi
