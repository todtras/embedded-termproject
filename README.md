# 임베디드 시스템 텀프로젝트 — Advanced Pick-and-place

팀: A 김태익(팀장) · B 김성욱 · C 송주은

- **먼저 읽기: [텀프로젝트_팀가이드.md](텀프로젝트_팀가이드.md)** — 역할, 설치, 인터페이스, 일정
- 과제 명세: `TERM_PROJECT.pdf` / 계획서: `텀프로젝트_계획서_초안.docx`
- 시작 코드: 12주차 제공 코드(완성본) — `config.yaml`, `models/`, `week12_sac/`, `run_on_cpu.py`

설치·실행은 팀가이드의 "설치" 절을 그대로 따라 한다.

## B의 수요일 준비

저장소 최상위에서 가상환경을 활성화합니다. 기존 FSM 테스트와 공식 성공 판정 테스트는 아래 명령으로 실행합니다. 테스트에는 `pytest`가 필요합니다.

```bash
python -m pytest -q tests/test_fsm.py tests/test_success.py
python -m tests.check_reward_fsm
```

### 학습과 평가

학습은 A의 SAC 구현과 옵션을 공유합니다. 기본 보상은 `fsm`이고 거리 기반 비교 실험은 `--reward baseline`으로 고릅니다. 아래는 학습·저장·재로딩 확인용 짧은 실행입니다. 실험마다 새 출력 폴더를 사용합니다.

```bash
python -m pickplace.train --steps 3000 --every 1000 --out runs/my_fsm_check
python -m pickplace.evaluate --policy runs/my_fsm_check/policy_final.zip
python -m pickplace.record_video --policy runs/my_fsm_check/policy_final.zip
```

A의 정책을 받으면 `policy_final.zip`과 그 실행의 `config.yaml`을 한 폴더에 놓고 마지막 두 명령의 모델 경로만 바꿉니다. 설정을 따로 보관했으면 `--config 경로`를 붙입니다. 결과는 모델 옆 `evaluation/`과 `recording/`에 생깁니다. 다시 실행할 때는 `--out 새폴더`를 지정합니다.

평가와 녹화 모두 seed 0~9를 처음부터 결정적으로 실행합니다. 두 모드 모두 `eval_seed0-9.json`과 `eval_seed0-9.csv`를 저장하며, 녹화에는 20 fps 탑뷰 `evaluation.mp4`가 추가됩니다. CSV의 시작 XY는 m, yaw는 rad, 경과 시간은 시뮬 초입니다.

### 실습 현장

카메라 5곳 검증, 그리퍼·손끝, 관절 지연, 실물 집기 결과는 [12월 2일 기록지](runs/real_measure.md)에 적습니다. ROS 2 장비에서 수행할 명령은 [실측 절차](tools/README_real_measure.md)에 있습니다.
