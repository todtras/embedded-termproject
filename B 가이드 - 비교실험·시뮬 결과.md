# B 가이드: 비교실험·시뮬 결과 (12/7 작성)

B(김성욱)가 맡은 보고서 4장(시뮬 결과)과 5장(비교실험)을 끝내기 위한 순서다. 팀가이드 4.4절 조건을 그대로 따른다.

- **브랜치**: `a/env`에서 새 브랜치 `b/compare`를 만들어 작업하고 push한다. (B의 `b/eval-dec02`는 12/7에 `a/env`로 합쳐졌다.)
- 명령은 모두 bash 문법이다. Windows에서는 Git Bash나 WSL에서 저장소 최상위 폴더로 이동해 실행한다.
- **AI Agent를 쓰면** 같은 폴더의 `B 에이전트 프롬프트.md`를 통째로 붙여 넣는다.

## 한눈에

| 할 일 | 시간 | 결과물 |
|---|---|---|
| 0. 받기·설치 확인 | 10분 | 테스트 통과 |
| 1. 기본 Reward 학습 (seed 5·7, 각 1M Step, 동시에) | 약 5~6시간 (그동안 3·4번 진행) | `policies/compare_baseline/s5`, `s7` |
| 2. 비교 평가·표·그래프 | 30분 | `results/compare/` 표 1개 + 학습 곡선 1장 |
| 3. 시뮬 Seed 0~9 결과표 | 5분 | `results/sim_eval/eval_seed0-9.csv` |
| 4. 10회 평가 영상 | 10~20분 | `[분반]_12조_텀프로젝트_시뮬레이션.mp4` |
| 5. 보고서 4·5장 채우기 | 1시간 | 보고서 문서 |

## 0. 받기·설치 확인

```bash
git fetch origin
git switch -c b/compare origin/a/env
# 팀가이드 "설치" 절의 가상환경 활성화 후
python -m pip install pytest
python -m pytest -q tests/test_fsm.py tests/test_success.py      # 37 passed
python -m tests.check_reward_fsm                                   # 끝까지 오류 없이
```

## 1. 기본 Reward 학습 (비교실험 B 쪽)

**무엇을 고정하나**: FSM 쪽 비교 대상은 A가 학습한 v57 seed 5·7의 **1M Step 체크포인트**다.
`policies/compare_fsm_v57/s5`, `s7`에 정책·config·학습 곡선(`progress.csv`)을 넣어 두었다.
B는 **Reward만 baseline으로 바꾸고** env·관측·Action·SAC 설정·도메인 랜덤화·시연·커리큘럼·Step 수·seed를 v57과 똑같이 둔다.

터미널 2개에서 seed만 바꿔 동시에 실행한다 (학습은 CPU만 쓴다. PC를 끄거나 절전되면 안 된다):

```bash
python -m pickplace.train --reward baseline --steps 1000000 --every 10000 --checkpoint 100000 \
  --seed 5 --demos 300 --demo-noise 0.3 --pretrain 5000 --demo-ratio 0.25 --curriculum 0.7 \
  --set "domain_rand.enabled=true" "domain_rand.cube_pos_noise_m=0.004" "domain_rand.action_delay_steps=[0, 3]" \
        "observation.include_command=true" \
        "domain_rand.driver={prob: 0.9, vel: [2.0, 2.0, 2.0, 2.5, 3.0, 3.0], vel_scale: [0.4, 1.5], acc: [4, 25], hz: 30}" \
  --out runs/B_baseline_v57cfg_1000k_s5
```

두 번째 터미널은 `--seed 7`, `--out runs/B_baseline_v57cfg_1000k_s7`로 바꾼다.

- 시작 직후 `runs/.../config.yaml`에 `reward: baseline`이 있는지 확인한다.
- 1만 Step마다 한 줄씩 진행 상황이 찍힌다. 속도는 A의 PC 기준 약 54 Step/s(1M에 약 5시간)다.
- 끝나면 `policy_final.zip`(= 1M)과 `eval_seed0-9.json`이 생긴다.
- `runs/`는 git에 안 올라간다. 끝나면 아래처럼 비교용 폴더로 복사한다.

```bash
for s in 5 7; do
  mkdir -p policies/compare_baseline/s$s
  cp runs/B_baseline_v57cfg_1000k_s$s/{policy_final.zip,config.yaml,progress.csv,run_info.json} policies/compare_baseline/s$s/
done
```

**중간에 꺼졌으면**: 마지막 체크포인트에서 이어 간다. `--out`을 같게 두고 `--resume runs/.../checkpoints/policy_<N>_steps.zip`를 붙인다.

## 2. 비교 평가·표·그래프

**평가 조건은 4개 정책 모두 같게**: 각 정책의 config에서 도메인 랜덤화만 끈 `config_eval.yaml`을 만들어 평가한다 (관측 차원이 달라지면 안 되므로 저장소 `config.yaml`을 쓰지 않는다).

```bash
for d in policies/compare_fsm_v57/s5 policies/compare_fsm_v57/s7 policies/compare_baseline/s5 policies/compare_baseline/s7; do
  python - "$d" <<'EOF'
import sys, yaml, pathlib
d = pathlib.Path(sys.argv[1]); cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
cfg["domain_rand"]["enabled"] = False
(d / "config_eval.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
EOF
done
python -m pickplace.evaluate --policy policies/compare_fsm_v57/s5/policy_1000000_steps.zip --config policies/compare_fsm_v57/s5/config_eval.yaml --out results/compare/fsm_s5
python -m pickplace.evaluate --policy policies/compare_fsm_v57/s7/policy_1000000_steps.zip --config policies/compare_fsm_v57/s7/config_eval.yaml --out results/compare/fsm_s7
python -m pickplace.evaluate --policy policies/compare_baseline/s5/policy_final.zip --config policies/compare_baseline/s5/config_eval.yaml --out results/compare/baseline_s5
python -m pickplace.evaluate --policy policies/compare_baseline/s7/policy_final.zip --config policies/compare_baseline/s7/config_eval.yaml --out results/compare/baseline_s7
```

**표 1개** (`results/compare/compare_table.md`):

| 방법 | seed | 학습 Step | 성공 (Seed 0~9) | 단계 도달률 (GRASP·LIFT·PLACE·HOLD) | 평균 소요 시간 | 주요 실패 원인 |
|---|---|---|---|---|---|---|
| 기본 Reward | 5 | 1M | | | | |
| 기본 Reward | 7 | 1M | | | | |
| FSM Reward | 5 | 1M | | | | |
| FSM Reward | 7 | 1M | | | | |

- 값은 각 `results/compare/*/eval_seed0-9.json`(`success`, `reach`)과 `.csv`(`sim_time_s`, `end_reason`)에서 옮긴다.

**학습 곡선 1장** (`results/compare/learning_curve.png`): 네 `progress.csv`에서 x = `step`, y = `success`(학습 중 성공률)와 `reach_LIFT`를 두 칸으로 그린다. 방법별 색 2개, seed는 실선·점선.

> 참고: 학습 중 성공률에는 커리큘럼(궤적 중간에서 시작) 에피소드가 섞여 있어 평가 성공률보다 높다. 두 방법이 같은 조건이라 비교에는 문제없다. 보고서에는 한 줄로 밝힌다.

## 3. 시뮬 Seed 0~9 결과표 (보고서 4장)

최종 정책은 12/17에 확정한다. 지금은 **1번 후보 `v56_s6`로 파이프라인을 만들어 두고**, 확정되면 경로만 바꿔 다시 돌린다.

```bash
python - policies/20261209/v56_s6 <<'EOF'
import sys, yaml, pathlib
d = pathlib.Path(sys.argv[1]); cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
cfg["domain_rand"]["enabled"] = False
(d / "config_eval.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
EOF
python -m pickplace.evaluate --policy policies/20261209/v56_s6/policy_final.zip --config policies/20261209/v56_s6/config_eval.yaml --out results/sim_eval/v56_s6
```

`eval_seed0-9.csv`의 열(시작 X·Y·yaw, 성공, 종료 원인, 소요 시간)이 보고서 4장 표와 그대로 맞는다. yaw는 rad이므로 도로 바꿔 적는다.

## 4. 10회 평가 영상

```bash
python -m pickplace.record_video --policy policies/20261209/v56_s6/policy_final.zip --config policies/20261209/v56_s6/config_eval.yaml --out results/sim_video/v56_s6
```

- `evaluation.mp4`를 열어 **영상의 동작으로** 성공을 직접 확인한다 (프로그램 표시만 믿지 않는다).
- 제출 파일명: `[분반]_12조_텀프로젝트_시뮬레이션.mp4`. 영상은 약 7 MB라 `results/sim_video/<정책>/`째로 git에 올린다 (12/9 v57_s7 8/10 영상이 올라가 있음). 다시 찍을 때마다 저장소가 커지니 최종본 위주로 올린다.
- MuJoCo는 한글이 들어간 경로의 모델 파일을 못 연다. Windows에서는 저장소를 영문 경로에 clone해서 실행한다.

## 5. 보고서 4·5장

- 4장: 3번 표 + 성공률 + 실패 Seed 원인 한 줄씩 + 영상 구간 표시.
- 5장: 2번 표·그래프 + "무엇을 고정하고 무엇만 바꿨는지" + 해석 + 최종 방법을 고른 이유.
- 질의응답 대비: "비교실험에서 무엇을 고정하고 무엇을 바꿨나요? 결과를 어떻게 해석했나요?"에 1분 안에 답할 수 있게.

## 6. 커밋

```bash
git add policies/compare_baseline results/compare results/sim_eval
git commit -m "B: baseline vs FSM 비교실험, 시뮬 Seed 0~9 평가"
git push -u origin b/compare
```

본인 계정으로 커밋한다 (개인 산출물 점수 근거). 끝나면 A에게 알려 `a/env`에 합친다.

## 주의

- `pickplace/env.py`, `reward_fsm.py`, `config.yaml`, `policies/20261209/`는 **건드리지 않는다**. 바꿀 일이 생기면 A에게 먼저 말한다.
- 결과 폴더가 이미 있으면 `evaluate`가 멈춘다. 다시 할 때는 `--out`을 새 이름으로.
- FSM 체크포인트는 학습 당시 임시 판정기로 학습됐고, 평가는 B의 공식 `SuccessJudge`로 한다. 두 판정 조건은 거의 같고, 4개 정책 모두 같은 판정기로 평가하므로 비교는 공정하다.
