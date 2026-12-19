#!/usr/bin/env bash
# [PC] 최종 정책 실행 (policies/FINAL_POLICY.md 12/18 확정 명령 + --stop-at-hold)
# --stop-at-hold: HOLD가 되면 정책을 멈추고 그 자세 유지 (12/19 14:33 실물 성공 때 사용)
#   bash demo/pc_run.sh           # 실제 실행: 점검 → 토크 ON → 시작 자세 이동(y) → 정책 실행(y)
#   bash demo/pc_run.sh shadow    # 그림자 모드: 로봇에 안 보냄. 큐브를 손으로 옮겨 보며 확인 (Ctrl+C로 끝)
# 회차마다 다시 실행. HOLD에서 자동으로 끝남. 기록은 runs/real_logs/policy_*.csv.  Ctrl+C = 명령 중단 (마지막 목표 유지)
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO"
source_ros pc >/dev/null || exit 1
PY=$(python_for pc)

if [[ "${1:-}" == "shadow" ]]; then
  shift
  say "== 그림자 모드 (로봇 안 움직임) =="
  exec "$PY" tools/real_policy.py run "${POLICY_ARGS[@]}" "$@"
fi

"$PY" demo/preflight.py || {
  read -r -p "점검에 실패한 항목이 있습니다. 그래도 실행할까요? [y/N] " a
  [[ "$a" == y ]] || exit 1
}
say "== 토크 ON (현재 자세 유지) =="
timeout 8 ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}" | tail -1 \
  || echo "  토크 서비스 응답 없음 → Jetson에서 bash demo/torque.sh on"
say "== 최종 정책 실행 =="
echo "  python tools/real_policy.py run ${POLICY_ARGS[*]} --live --go-home --stop-at-hold $*"
exec "$PY" tools/real_policy.py run "${POLICY_ARGS[@]}" --live --go-home --stop-at-hold "$@"
