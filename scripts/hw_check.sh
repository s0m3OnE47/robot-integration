#!/usr/bin/env bash
# Read-only hardware + software inventory for the OpenArm stack.
#
# Changes nothing: no CAN frames are sent, no interface is brought up, nothing is
# started or killed, the Jetson is only queried. Safe to run at any time, with
# or without the bring-up running.
#
#   bash scripts/hw_check.sh                 # PC + Jetson
#   bash scripts/hw_check.sh --no-jetson     # PC only
#   JETSON=aniket@192.168.50.168 bash scripts/hw_check.sh
#
# Output: outputs/hw_check/<timestamp>.txt and outputs/hw_check/latest.txt

set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OPENARM_ROS2="${OPENARM_ROS2:-$HOME/Projects/Work/openarm_ros2}"
JETSON="${JETSON:-aniket@192.168.50.168}"
JETSON_IP="${JETSON#*@}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/lyrical/setup.bash}"
DO_JETSON=1
[[ "${1:-}" == "--no-jetson" ]] && DO_JETSON=0

OUT_DIR="$REPO/outputs/hw_check"
mkdir -p "$OUT_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="$OUT_DIR/$TS.txt"

exec > >(tee "$OUT") 2>&1

sec()  { printf '\n==== %s ====\n' "$*"; }
run()  { printf '$ %s\n' "$*"; timeout "${T:-10}" bash -c "$*" 2>&1 | sed 's/^/  /'; }
have() { command -v "$1" >/dev/null 2>&1; }

sec "host"
run "date -Is; hostname; uname -srm"
run "cat /etc/os-release | grep -E '^(PRETTY_NAME|VERSION_ID)='"

sec "USB-CAN adapters (innomaker USB2CAN-X2 = candleLight/gs_usb, 1d50:606f, two channels)"
run "lsusb | grep -iE '1d50:606f|gs_usb|candle|innomaker|can' || echo 'NO USB-CAN ADAPTER ON USB'"
run "lsmod | grep -E '^(gs_usb|can|can_raw|can_dev)\\b' || echo 'gs_usb/can modules not loaded'"
run "for d in /sys/class/net/can*; do [ -e \"\$d\" ] || continue; n=\$(basename \$d); drv=\$(basename \$(readlink -f \$d/device/driver) 2>/dev/null); dev=\$(readlink -f \$d/device 2>/dev/null); echo \"\$n driver=\$drv dev=\$dev\"; done; ls /sys/class/net | grep -q '^can' || echo 'no can* interfaces'"

sec "CAN interfaces (state, bitrate, error counters)"
run "ip -br link | grep -E '^can' || echo 'no can* interfaces'"
for i in can0 can1; do
  if ip link show "$i" >/dev/null 2>&1; then
    run "ip -details -statistics link show $i"
  fi
done
echo "  expected: can0 = robot LEFT arm, can1 = robot RIGHT arm, state UP, bitrate 1000000, ERROR-ACTIVE"

sec "processes (bring-up, MoveIt, RViz, duplicates)"
run "pgrep -af 'ros2_control_node|robot_state_publisher|move_group|rviz2|ros2 launch openarm|openarm_estop|stream_to_pc|receive_stream' | grep -v pgrep || echo '(none running)'"
run "echo robot_state_publisher instances: \$(pgrep -fc '^[^ ]*robot_state_publisher')  move_group instances: \$(pgrep -fc '^[^ ]*move_group( |\$)')  ros2_control_node instances: \$(pgrep -fc '^[^ ]*ros2_control_node')"
echo "  expected with bring-up running: exactly 1 of each (2 robot_state_publishers fight over /tf -> RViz shows a wrong pose)"

sec "motor feedback (passive listen, 1.5 s per bus; empty if nothing is polling)"
if have python3; then
  for i in can0 can1; do
    if ip link show "$i" 2>/dev/null | grep -q 'state UP\|,UP'; then
      T=8 run "cd '$REPO' && python3 -c \"from pipeline import dm_can; s=dm_can.sniff('$i',1.5); print('\\n'.join(s.summary_lines()))\""
    else
      echo "  $i not UP, skipped"
    fi
  done
fi

sec "ROS 2"
run "ls /opt/ros 2>/dev/null || echo '/opt/ros empty'"
if [[ -f "$ROS_SETUP" ]]; then
  # shellcheck disable=SC1090
  set +u; source "$ROS_SETUP"; [[ -f "$OPENARM_ROS2/install/setup.bash" ]] && source "$OPENARM_ROS2/install/setup.bash"; set -u
  run "echo ROS_DISTRO=\$ROS_DISTRO ROS_DOMAIN_ID=\${ROS_DOMAIN_ID:-0}"
  T=15 run "ros2 node list"
  T=15 run "ros2 action list | grep -E 'move_action|execute_trajectory|follow_joint_trajectory|gripper'"
  T=15 run "ros2 control list_controllers 2>/dev/null || echo 'controller_manager not reachable'"
  T=10 run "ros2 topic echo --once /joint_states 2>/dev/null | head -40 || echo '/joint_states silent'"
  T=20 run "ros2 service call /get_planning_scene moveit_msgs/srv/GetPlanningScene '{components: {components: 4}}' 2>/dev/null | grep -oE \"id='[^']*'\" | sort | uniq -c | head -40 || echo 'planning scene not reachable'"
else
  echo "  $ROS_SETUP not found"
fi
run "ls -la $OPENARM_ROS2/install 2>/dev/null | head -5 || echo 'openarm_ros2 not built at $OPENARM_ROS2'"
run "cd $OPENARM_ROS2/openarm_description 2>/dev/null && git log --oneline -3 && git status --short | head -20"
run "grep -rn 'rpy=\"0 0 [-0-9.]*\"' $OPENARM_ROS2/openarm_description/urdf $OPENARM_ROS2/openarm_description/assets/robot/openarm_v1.0 2>/dev/null | grep -i joint1 | head; grep -rnE 'joint1.*(offset|rpy)|offset' $OPENARM_ROS2/openarm_description/assets/robot/openarm_v1.0/config 2>/dev/null | head -20"

sec "vendor tools"
run "which openarm-can-configure-socketcan openarm-can-zero-position-calibration candump cansend 2>&1"
run "python3 -c 'import openarm_can, sys; print(\"openarm_can\", getattr(openarm_can, \"__file__\", \"?\"))'"

sec "GPU + perception environment"
run "nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,temperature.gpu --format=csv"
run "ls /usr/local | grep -i cuda"
GSM="$REPO/Grounded-SAM-2/.venv/bin/python"
if [[ -x "$GSM" ]]; then
  T=60 run "'$GSM' -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"\")'"
else
  echo "  Grounded-SAM-2 venv missing at $GSM"
fi
run "ls -la '$REPO'/GroundingDINO/weights/*.pth '$REPO'/Grounded-SAM-2/checkpoints/*.pt '$REPO'/CREStereo-Pytorch/models/*.pth 2>&1 | awk '{print \$5, \$9}'"
run "ls ~/miniconda3/envs 2>/dev/null; ls -d $REPO/tools/curobo_spike 2>/dev/null"

sec "LLM endpoints (planner)"
run "curl -s -m 3 \${OPENARM_LLM_BASE_URL:-http://127.0.0.1:1234/v1}/models | head -c 600 || echo 'no OpenAI-compatible endpoint at \${OPENARM_LLM_BASE_URL:-http://127.0.0.1:1234/v1}'"
run "curl -s -m 3 http://127.0.0.1:11434/api/tags | head -c 600 || echo 'ollama not running'"

sec "network"
run "ip -br addr | grep -v '^lo'"
if [[ $DO_JETSON -eq 1 ]]; then
  run "ping -c 2 -W 1 $JETSON_IP"
  run "(exec 3<>/dev/tcp/$JETSON_IP/5001) 2>/dev/null && echo 'Jetson :5001 matrices port OPEN (stream_to_pc running)' || echo 'Jetson :5001 closed (stream not running)'"

  sec "Jetson ($JETSON)"
  SSH="ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new $JETSON"
  T=25 run "$SSH 'cat /proc/device-tree/model; echo; head -1 /etc/nv_tegra_release; uname -r; uptime'"
  T=25 run "$SSH 'nvpmodel -q 2>/dev/null | head -3; cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null | head -4'"
  T=25 run "$SSH 'ls -la /dev/video* 2>&1; v4l2-ctl --list-devices 2>&1 | head -20'"
  T=25 run "$SSH 'for d in /dev/video*; do v4l2-ctl -d \$d --list-formats-ext 2>/dev/null | head -12; done'"
  T=25 run "$SSH 'ls /opt/camera-calibration /opt/camera-calibration/data/calibration 2>&1 | head -30'"
  T=25 run "$SSH 'pgrep -af \"stream_to_pc|gst-launch|nvargus\" | grep -v pgrep || echo \"no stream process\"'"
  T=25 run "$SSH 'systemctl is-active nvargus-daemon 2>&1; ip -br link | grep -E \"^can\" || echo \"no can on jetson\"; ls /opt/ros 2>&1'"
  T=25 run "$SSH 'df -h / | tail -1; free -h | head -2'"
fi

sec "summary"
echo "  report: $OUT"
ln -sf "$TS.txt" "$OUT_DIR/latest.txt"
