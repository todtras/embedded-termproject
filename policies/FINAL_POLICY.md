# 최종 정책 (12/17 결정, 12/18 리허설 결과에 따라 바뀔 수 있음)

## 결정

- **최종 정책: `policies/20261209/v57_s7/`** (`policy_final.zip` + 같은 폴더의 `config.yaml`, 관측 28차원)
- 근거: 12/9 실물 RL 성공 (정면·45°·모서리 → 목표에 놓기 → HOLD), 시뮬 Seed 0~9 8/10 (`results/sim_video/v57_s7/`), 실물 흉내 시뮬 30판 중 24~26 (`policies/20261209_PLAN.md`)
- 아직 `models/final/`로 복사하지 않음. 12/18 리허설 4회를 보고 확정한 뒤 복사·커밋한다.

## 실행 설정 (12/9 성공 때와 같음 + YOLO 인식)

Jetson (`~/week7/.venv` 켠 뒤, YOLO 모드):
```
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261209_rot180.yaml --color green --yolo real/models/cube_yolo.pt --offset-mm 9 7 --print
```
- YOLO 모델 `real/models/cube_yolo.pt`: 12/17 학습 (Roboflow 라벨 129장 `data/cube_yolo_rf/`, 검증 mAP50 0.995). **YOLO는 과제 규정상 필수라 빼지 않는다** (안 될 때는 `--conf`·보정·재학습으로 해결)
PC:
```
python tools/real_policy.py run --policy policies/20261209/v57_s7/policy_final.zip --config policies/20261209/v57_s7/config.yaml --live --go-home --grip-offset 0.174 --place-cmd-z --joint-i-gain 0.3
```
- Jetson `arm_io`: `joints.yaml`의 `write_acceleration`·`control_hz`는 12/18 부드럽게 하기 A/B로 정함 (기존 100 / 30). 정한 값을 여기에 적는다: 
- 주황 큐브면 `--color orange`, `--grip-offset`은 다시 잰다.
- 카메라가 움직였으면(큐브 인식이 자로 잰 값과 5 mm 넘게 다르면) `camera_calibration.py`로 다시 보정하고 `--calib` 경로를 바꾼다.

## 12/18 리허설에서 안 될 때 바꿀 순서

1. 같은 정책으로 실물 보정값부터 본다: 카메라 보정 → `--offset-mm` → `--grip-offset` (`--close-steps`는 `--scripted` 전용이라 RL 정책에는 효과 없음)
2. 그래도 안 되면 정책 교체: **`v56_s6` → `v55_s4`** (같은 폴더 구조, `--config`는 각 정책 폴더의 `config.yaml`)
3. 바꾼 정책·옵션은 이 문서의 "결정"과 "실행 설정"에 바로 고쳐 쓰고, 이유를 아래 기록에 남긴다.
4. 12/18 리허설이 끝나면 더 바꾸지 않는다 (12/21 검사 때 정책·파라미터 변경 금지).

## 12/18 정책 테스트 기록 (자세히는 `runs/real_logs/20261218_기록지.md`)

| 회차 | 정책 | 큐브 위치·각도 | 도달 단계 | 성공 | 시간 | 메모 |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |
| 4 | | | | | | |
