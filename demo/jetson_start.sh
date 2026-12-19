#!/usr/bin/env bash
# [Jetson] 시연 준비 한 번에: 점검 → arm_io → 카메라 → 큐브 인식(YOLO) 을 띄우고 계속 실행.
#   bash demo/jetson_start.sh          # 실행 (Ctrl+C = 셋 다 종료)
#   bash demo/jetson_start.sh --show   # 큐브 인식 화면 창도 띄움 (모니터 앞에서 확인할 때)
# arm_io·카메라 출력은 logs/demo-*/ 에 저장, 화면에는 큐브 인식(--print) 출력만 나옴.
# 토크는 켜지 않음 (arm_io는 토크 OFF로 시작). 토크는 PC의 pc_run.sh가 실행 직전에 켬.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO"
EXTRA=()
[[ "${1:-}" == "--show" ]] && EXTRA=(--show)

say "== [Jetson] 시연 준비 점검 =="
source_ros jetson || exit 1
ok "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
bad=0

PORT=${ARM_PORT:-/dev/ttyACM0}
if [[ -r "$PORT" && -w "$PORT" ]]; then ok "로봇 USB $PORT"; else
  fail "$PORT 읽기/쓰기 불가 → 전원·USB 확인, 권한이면: sudo chmod 666 $PORT"; bad=1; fi

for f in "$CALIB" "$YOLO_MODEL" tools/cube_detector.py; do
  if [[ -f "$f" ]]; then ok "$f"; else fail "$f 없음 → git pull 또는 PC에서 scp"; bad=1; fi
done

PY=$(python_for jetson)
if "$PY" -c "import ultralytics, rclpy" 2>/dev/null; then ok "python $PY (ultralytics·rclpy)"; else
  fail "$PY 에서 ultralytics 또는 rclpy import 실패 (PY=... 로 7주차 venv python 지정)"; bad=1; fi

for pkg in week09_mujoco_ros week07_vision_control; do
  if ros2 pkg prefix "$pkg" >/dev/null 2>&1; then ok "패키지 $pkg"; else
    fail "패키지 $pkg 를 못 찾음 (week9/week7 install 경로 확인, WS_SETUPS=... 로 지정)"; bad=1; fi
done

# arm_io가 실제로 읽는 설치본 joints.yaml이 12/18 확정값인지
J="$(ros2 pkg prefix week09_mujoco_ros 2>/dev/null)/share/week09_mujoco_ros/config/joints.yaml"
if [[ -f "$J" ]]; then
  chk() { if grep -Eq "$1" "$J"; then ok "joints.yaml $2"; else warn "joints.yaml $2 아님 → 12/18 확정값과 다름 ($J)"; fi; }
  chk '^control_hz: *30' 'control_hz 30'
  chk '^write_acceleration: *50' 'write_acceleration 50'
  chk '^ +gripper: *254' '그리퍼 가속도 254'
  chk '^ +gripper: *6\.0' '그리퍼 최대속도 6.0'
else
  warn "설치된 joints.yaml을 못 찾음 ($J)"
fi

if pgrep -f '[a]rm_io|[t]op_camera_publisher|[c]ube_detector.py' >/dev/null; then
  fail "arm_io·카메라·큐브 인식 중 이미 실행 중인 것이 있음 (다른 터미널 확인 후 종료):"
  pgrep -af '[a]rm_io|[t]op_camera_publisher|[c]ube_detector.py' | sed 's/^/        /'
  bad=1
fi
[[ $bad == 0 ]] || { say "점검 실패 → 위 [실패] 항목을 고친 뒤 다시 실행"; exit 1; }

LOG="logs/demo-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$LOG"
pids=()
cleanup() {
  trap - EXIT INT TERM
  say "종료 중... (토크는 건드리지 않음. 끌 때는 팔을 받치고 bash demo/torque.sh off)"
  for ((i=${#pids[@]}-1; i>=0; i--)); do kill -INT "${pids[i]}" 2>/dev/null; done
  sleep 1.5
  for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null; done
  wait 2>/dev/null
}
trap cleanup EXIT
trap 'exit 0' INT TERM

wait_topic() {   # $1 토픽, $2 초
  for ((t=0; t<$2*2; t++)); do
    ros2 topic list 2>/dev/null | grep -qx "$1" && return 0
    sleep 0.5
  done
  return 1
}

say "== 1/3 arm_io 시작 (로그 $LOG/arm_io.log) =="
ros2 run week09_mujoco_ros arm_io >"$LOG/arm_io.log" 2>&1 &
pids+=($!)
if wait_topic /real/joint_states 15; then ok "/real/joint_states 나옴"; else
  fail "/real/joint_states가 15초 안에 안 나옴 → $LOG/arm_io.log 확인"; tail -5 "$LOG/arm_io.log"; exit 1; fi

say "== 2/3 카메라 시작 (로그 $LOG/camera.log) =="
ros2 run week07_vision_control top_camera_publisher >"$LOG/camera.log" 2>&1 &
pids+=($!)
if wait_topic /top_cam 15 || ros2 topic list 2>/dev/null | grep -q cam; then ok "카메라 토픽 나옴"; else
  warn "카메라 토픽 이름을 확인 못함 → 큐브 인식이 안 되면 $LOG/camera.log 확인"; fi

say "== 3/3 큐브 인식 (YOLO) 시작 =="
echo "  $PY tools/cube_detector.py ${DETECTOR_ARGS[*]} ${EXTRA[*]}"
"$PY" -u tools/cube_detector.py "${DETECTOR_ARGS[@]}" "${EXTRA[@]}" > >(tee "$LOG/detector.log") 2>&1 &
pids+=($!)
say "준비 완료. PC에서 bash demo/pc_check.sh 로 확인하세요. (Ctrl+C = 셋 다 종료)"
names=(arm_io 카메라 큐브인식)
while true; do
  for i in "${!pids[@]}"; do
    if ! kill -0 "${pids[i]}" 2>/dev/null; then
      fail "${names[i]} 프로세스가 끝났습니다. 로그 확인: $LOG  (셋 다 종료 후 다시 실행)"
      exit 1
    fi
  done
  sleep 1
done
