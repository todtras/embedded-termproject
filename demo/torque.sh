#!/usr/bin/env bash
# 토크 켜기/끄기 (PC·Jetson 어디서나):  bash demo/torque.sh on | off
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
side=pc; [[ -d "$HOME/week9" || -d "$REPO/runtime/ros2_base" ]] && side=jetson
source_ros "$side" >/dev/null || exit 1
case "${1:-}" in
  on)  v=true ;;
  off) read -r -p "팔을 받쳤습니까? 토크를 끄면 팔이 떨어집니다 [y/N] " a
       [[ "$a" == y ]] || { echo "취소"; exit 1; }
       v=false ;;
  *)   echo "사용: bash demo/torque.sh on|off"; exit 1 ;;
esac
timeout 8 ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: $v}" | tail -2
