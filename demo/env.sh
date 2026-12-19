#!/usr/bin/env bash
# 12/21 시연 공통 환경. PC·Jetson 둘 다 `source demo/env.sh`로 씀 (스크립트들이 알아서 불러옴).
# 실습실 기본 경로(가이드 기준)를 먼저 찾고, 없으면 저장소 안 runtime/ 구성(팀원 노트북 방식)을 씀.
# 경로가 다르면 실행 전에 환경변수로 덮어쓰기: 예) ROS_SETUP=/opt/ros/humble/setup.bash bash demo/pc_run.sh

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export PYTHONUNBUFFERED=1

# ---- 최종 설정 (policies/FINAL_POLICY.md, 12/18 확정. 바꾸지 않음) ----
POLICY_DIR="policies/20261209/v57_s7"
CALIB="runs/real_logs/calib_20261209_rot180.yaml"
YOLO_MODEL="real/models/cube_yolo.pt"
POLICY_ARGS=(--policy "$POLICY_DIR/policy_final.zip" --config "$POLICY_DIR/config.yaml"
             --grip-offset 0.174 --place-cmd-z --joint-i-gain 0.3)
DETECTOR_ARGS=(--calib "$CALIB" --color green orange --yolo "$YOLO_MODEL" --offset-mm 9 7 --print)

say()  { printf '\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m[OK]\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m[주의]\033[0m %s\n' "$*"; }
fail() { printf '  \033[31m[실패]\033[0m %s\n' "$*"; }

first_existing() { for f in "$@"; do [[ -n "$f" && -e "$f" ]] && { echo "$f"; return 0; }; done; return 1; }

source_ros() {   # $1 = pc | jetson.  성공하면 0
  local s nounset=0
  # ROS setup.bash는 정의 안 된 변수를 참조해서 set -u(nounset) 상태로 source하면 실패함 → 잠시 끔
  [[ $- == *u* ]] && { nounset=1; set +u; }
  if [[ "$1" == pc ]]; then
    s=$(first_existing "${ROS_SETUP:-}" /opt/ros/humble/setup.bash "$REPO/runtime/ros-humble/setup.bash") \
      || { fail "ROS 2 humble setup.bash를 못 찾음 (ROS_SETUP=... 로 지정)"; [[ $nounset == 1 ]] && set -u; return 1; }
    # shellcheck disable=SC1090
    source "$s"
  else
    s=$(first_existing "${ROS_SETUP:-}" "$HOME/ros2_base/install/setup.bash" "$REPO/runtime/ros2_base/install/setup.bash" /opt/ros/humble/setup.bash) \
      || { fail "ROS 2 setup.bash를 못 찾음 (ROS_SETUP=... 로 지정)"; [[ $nounset == 1 ]] && set -u; return 1; }
    # shellcheck disable=SC1090
    source "$s"
    # arm_io(week9) · 카메라(week7) 워크스페이스. 팀원 방식이면 runtime/ws 하나에 둘 다 있음
    for w in "${WS_SETUPS:-}" "$HOME/week9/install/local_setup.bash" "$HOME/week7/install/local_setup.bash" \
             "$REPO/runtime/ws/install/local_setup.bash"; do
      # shellcheck disable=SC1090
      if [[ -n "$w" && -f "$w" ]]; then source "$w"; fi
    done
    if [[ -d "$REPO/runtime/sdk" ]]; then export PYTHONPATH="$REPO/runtime/sdk:$REPO/runtime/nvidia:${PYTHONPATH:-}"; fi
  fi
  if [[ $nounset == 1 ]]; then set -u; fi
  return 0
}

python_for() {   # $1 = pc | jetson → 쓸 python 경로 출력
  if [[ "$1" == pc ]]; then
    first_existing "${PY:-}" "$REPO/.venv/bin/python" || command -v python3
  else   # YOLO(ultralytics)가 있는 7주차 가상환경
    first_existing "${PY:-}" "$HOME/week7/.venv/bin/python3" "$REPO/.venv/bin/python3" || command -v python3
  fi
}
