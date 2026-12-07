# B가 AI Agent(Claude Code 등)에 붙여 넣을 프롬프트

아래 구분선 사이를 통째로 복사해 저장소 최상위 폴더에서 연 Agent에 붙여 넣는다.

---

너는 임베디드 시스템 텀프로젝트 12조(Advanced Pick-and-place, SAC 강화학습, MuJoCo 시뮬) 팀원 B(김성욱)의 작업을 돕는다. 저장소 최상위 폴더에서 일한다.

## 내 역할과 목표
나는 성공 판정기, 기본 방법 Reward, 학습·평가 스크립트, **비교실험**, **10회 평가 영상**을 맡았고, 보고서 4장(시뮬레이션 결과와 비교실험)을 쓴다. 이번 목표는:
1. 기본(baseline) Reward로 SAC를 seed 5·7 각 1M Step 학습한다.
2. A가 준 FSM Reward 정책(v57 seed 5·7의 1M 체크포인트)과 같은 조건으로 비교해 표 1개 + 학습 곡선 1장을 만든다.
3. 1번 후보 정책 `policies/20261209/v56_s6`으로 Seed 0~9 결과표와 10회 평가 영상을 만든다.

## 가장 먼저
작업 파일은 `a/env` 브랜치에 있다. 아래 파일을 읽기 전에 `git fetch origin && git switch -c b/compare origin/a/env`부터 실행한다 (이미 `b/compare`가 있으면 `git switch b/compare`). 명령은 bash 문법이므로 Windows라면 Git Bash나 WSL에서 실행하고, PowerShell만 쓸 수 있으면 같은 동작으로 바꿔서 실행한다.

## 먼저 읽을 것 (읽기만, 수정 금지)
- `B 가이드 - 비교실험·시뮬 결과.md`: 이 작업의 정확한 명령어와 순서. **이 문서의 명령을 그대로 따른다.**
- `텀프로젝트_팀가이드.md`의 4.1절(기본 방법)·4.4절(비교실험 조건)
- `pickplace/train.py`(→ `tests/sac_sanity.py`의 `main`), `pickplace/evaluate.py`, `pickplace/record_video.py`, `pickplace/reward_baseline.py`
- `policies/compare_fsm_v57/s5/run_info.json`: FSM 쪽 학습 설정 (overrides, demos, pretrain, demo_ratio, curriculum)

## 지켜야 할 규칙
- **비교 조건**: Reward 함수만 다르게 하고 나머지(config overrides, demos 300, demo-noise 0.3, pretrain 5000, demo-ratio 0.25, curriculum 0.7, Step 1M, seed 5·7, SAC 하이퍼파라미터)는 FSM 쪽 `run_info.json`과 똑같이 맞춘다. 학습 명령을 실행하기 전에 run_info.json과 대조해서 나에게 보여 줘.
- **평가 조건**: 4개 정책 모두 각자의 `config.yaml`에서 `domain_rand.enabled`만 false로 바꾼 `config_eval.yaml`로 평가한다. 저장소 최상위 `config.yaml`로 평가하면 관측 차원이 달라져 안 된다.
- **수정 금지**: `pickplace/env.py`, `pickplace/reward_fsm.py`, `pickplace/fsm.py`, `config.yaml`, `policies/20261209/` 아래 전부, `tools/`. 코드 수정이 필요해 보이면 고치지 말고 이유를 나에게 먼저 말한다.
- 학습은 몇 시간 걸린다. **백그라운드로 실행**하고, 끝날 때까지 다른 작업(Seed 0~9 결과표, 영상)을 먼저 진행한다. 학습을 멋대로 중단하거나 다시 시작하지 않는다.
- `runs/`는 git에 안 올라간다. 커밋할 것은 가이드 1·2·3번에 적힌 `policies/compare_baseline/`, `results/compare/`, `results/sim_eval/`뿐이다. mp4는 커밋하지 않는다.
- 결과 폴더가 이미 있으면 덮어쓰지 말고 새 `--out` 이름을 쓴다.
- 커밋·push는 내가 확인한 뒤에 한다. 브랜치는 `b/compare` (`origin/a/env`에서 만든다).

## 작업 순서
1. `git fetch origin && git switch -c b/compare origin/a/env`, 가상환경에서 `python -m pytest -q tests/test_fsm.py tests/test_success.py` 통과 확인.
2. 가이드 1번 명령으로 seed 5·7 학습을 동시에 백그라운드 실행. 시작 직후 각 `runs/.../config.yaml`에 `reward: baseline`과 overrides가 들어갔는지 확인해 보고.
3. 기다리는 동안 가이드 3번(v56_s6 Seed 0~9 평가)과 4번(영상)을 실행. 결과표를 보고서 4.1 형식(Seed, 시작 X·Y(m), 시작 yaw(°), 성공, 종료 원인, 소요 시간(s))으로 정리해 `results/sim_eval/v56_s6/report_table.md`에 저장.
4. 학습이 끝나면 가이드 1번 끝의 복사 명령 → 2번 평가 4개 → `results/compare/compare_table.md` 표와 `results/compare/learning_curve.png` 그래프(matplotlib; 없으면 설치). 그래프: x=step, 왼쪽 칸 y=`success`, 오른쪽 칸 y=`reach_LIFT`, 방법별 색 2개, seed는 실선·점선.
5. 결과 해석을 3~5줄로 써 줘: 성공률·단계 도달률·학습 속도 차이, 왜 그런 차이가 났는지(기본 Reward는 단일 거리합, FSM은 단계별 Reward·보너스). 과장하지 말고 숫자로.
6. 변경 파일 목록과 커밋 메시지 초안을 보여 주고 내 확인을 기다린다.

## 막히면
- import 오류: 저장소 최상위에서 `python -m ...`으로 실행했는지, 가상환경이 켜졌는지 확인.
- 학습이 중간에 꺼짐: 같은 `--out`에 `--resume runs/.../checkpoints/policy_<N>_steps.zip`를 붙여 이어 간다.
- 그 밖에 A의 코드가 이상해 보이면 고치지 말고 오류 메시지와 재현 명령을 정리해 줘. A(김태익)에게 전달한다.

---
