#!/usr/bin/env bash
# [PC] 시연 준비 점검 (로봇 안 움직임):  bash demo/pc_check.sh
# 파일·파이썬 환경 확인 → Jetson 토픽·큐브 위치·다른 제어기 확인.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO"
say "== [PC] 시연 준비 점검 =="
source_ros pc || exit 1
ok "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
bad=0
for f in "$POLICY_DIR/policy_final.zip" "$POLICY_DIR/config.yaml" tools/real_policy.py; do
  if [[ -f "$f" ]]; then ok "$f"; else fail "$f 없음 → git pull"; bad=1; fi
done
PY=$(python_for pc)
if "$PY" -c "import stable_baselines3, mujoco, rclpy" 2>/dev/null; then ok "python $PY (sb3·mujoco·rclpy)"; else
  fail "$PY 에서 stable_baselines3/mujoco/rclpy import 실패 (.venv 확인, PY=... 로 지정)"; bad=1; fi
if git rev-parse --git-dir >/dev/null 2>&1; then
  echo "  코드 버전: $(git log -1 --format='%h %ad %s' --date=short)"
  git diff --quiet -- tools pickplace policies || warn "tools/pickplace/policies에 커밋 안 된 수정이 있음 (git status 확인)"
fi
"$PY" demo/preflight.py || bad=1
if [[ $bad == 0 ]]; then say "점검 통과 → 큐브 놓고 bash demo/pc_run.sh"; else say "점검 실패 → 위 [실패] 항목 확인"; fi
exit $bad
