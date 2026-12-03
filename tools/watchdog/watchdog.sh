#!/bin/bash
# 학습 감시: 10분마다 확인해서 죽은 학습은 마지막 체크포인트에서 다시 시작 (A, 12/3).
# 결과는 로컬 C:/Users/user/runs_local/<이름> (드라이브가 끊겨도 저장은 계속됨),
# 끝나면 T:/runs/<이름>으로 복사 (replay buffer 빼고). 모든 학습이 끝나면 종료.
L=/c/Users/user/runs_local
P=/c/Users/user/venvs/termproject/Scripts/python
INTERVAL=${INTERVAL:-600}
COMMON=(--steps ${STEPS:-2000000} --every 10000 --checkpoint 100000 --save-buffer 100000
        --demos 300 --demo-ratio 0.25 --pretrain 5000 --curriculum 0.7)
LOG=$L/watchdog.log
export PYTHONIOENCODING=utf-8

# 이름|seed|--set 값들 (; 로 구분)
JOBS=(
  "20261202_A_v48_dr_delay24_2000k_s4|4|domain_rand.enabled=true;domain_rand.cube_pos_noise_m=0.0025;domain_rand.action_delay_steps=[2, 4]"
  "20261202_A_v48_dr_delay24_2000k_s5|5|domain_rand.enabled=true;domain_rand.cube_pos_noise_m=0.0025;domain_rand.action_delay_steps=[2, 4]"
  "20261202_A_v49_dr_delay13_2000k_s4|4|domain_rand.enabled=true;domain_rand.cube_pos_noise_m=0.0025;domain_rand.action_delay_steps=[1, 3]"
  "20261202_A_v50_dr_bias4_delay24_2000k_s6|6|domain_rand.enabled=true;domain_rand.cube_pos_noise_m=0.004;domain_rand.action_delay_steps=[2, 4]"
)
[ -n "$ONLY_EXTRA" ] && JOBS=()   # 두 번째 감시 인스턴스: jobs_extra.txt만
JF=${JOBS_FILE:-$L/jobs_extra.txt}; [ -f $JF ] && while IFS= read -r line; do [ -n "$line" ] && JOBS+=("$line"); done < $JF

say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $LOG; }

alive() {   # pid 파일의 Windows PID가 살아 있나
  local f=$1/pid
  [ -f $f ] || return 1
  tasklist //FI "PID eq $(cat $f)" 2>/dev/null | grep -qi python
}

start_job() {
  local name=$1 seed=$2 sets=$3 d=$L/$1
  mkdir -p $d/checkpoints
  local ck=$(ls $d/checkpoints 2>/dev/null | grep '^policy_[0-9]*_steps.zip$' | sort -t_ -k2 -n | tail -1)
  local args=()
  if [ -n "$ck" ]; then
    args=(--resume "$d/checkpoints/$ck")
  else
    IFS=';' read -ra S <<< "$sets"
    args=(--set "${S[@]}")
  fi
  (cd T:/ && nohup "$P" -m tests.sac_sanity "${COMMON[@]}" --seed $seed --out "$d" "${args[@]}" >> "$d/train.log" 2>&1 &
   sleep 3
   # 방금 띄운 python의 Windows PID (명령줄에 out 폴더가 들어 있는 것)
   powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*$name*' } | Select-Object -First 1).ProcessId" | tr -d '\r' > "$d/pid")
  say "시작 $name ${ck:-처음부터} (PID $(cat $d/pid))"
}

say "감시 시작 (${#JOBS[@]}개, ${INTERVAL}초마다)"
while true; do
  left=0
  for j in "${JOBS[@]}"; do
    IFS='|' read -r name seed sets <<< "$j"
    d=$L/$name
    if [ -f $d/policy_final.zip ]; then
      if [ ! -f $d/.copied ] && [ -d T:/runs ]; then
        mkdir -p T:/runs/$name && cp -r $d/checkpoints $d/policy_final.zip $d/config.yaml $d/progress.csv \
          $d/train.log T:/runs/$name/ 2>/dev/null
        cp $d/eval_seed0-9.json $d/resume_log.txt $d/run_info.json T:/runs/$name/ 2>/dev/null
        touch $d/.copied && say "끝 $name → T:/runs 복사 ($(grep EVAL $d/train.log | tail -1 | cut -c1-40))"
      fi
      [ -f $d/.copied ] || left=$((left+1))
      continue
    fi
    left=$((left+1))
    alive $d && continue
    if [ ! -d T:/tests ]; then say "드라이브 없음, $name 대기"; continue; fi
    [ -f $d/pid ] && say "죽어 있음 $name: $(grep -v Warn $d/train.log | tail -1 | cut -c1-120)"
    start_job "$name" "$seed" "$sets"
  done
  [ $left -eq 0 ] && { say "모두 끝"; break; }
  sleep $INTERVAL
done
