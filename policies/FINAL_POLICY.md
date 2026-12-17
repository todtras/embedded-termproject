# 최종 정책 (12/17 결정, 12/18 리허설 결과에 따라 바뀔 수 있음)

## 결정

- **최종 정책: `policies/20261209/v57_s7/`** (`policy_final.zip` + 같은 폴더의 `config.yaml`, 관측 28차원)
- 근거: 12/9 실물 RL 성공 (정면·45°·모서리 → 목표에 놓기 → HOLD), 시뮬 Seed 0~9 8/10 (`results/sim_video/v57_s7/`), 실물 흉내 시뮬 30판 중 24~26 (`policies/20261209_PLAN.md`)
- 아직 `models/final/`로 복사하지 않음. 12/18 리허설 4회를 보고 확정한 뒤 복사·커밋한다.

## 실행 설정 (12/9 성공 때와 같음)

Jetson:
```
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261209_rot180.yaml --color green --offset-mm 9 7 --print
```
PC:
```
python tools/real_policy.py run --policy policies/20261209/v57_s7/policy_final.zip --config policies/20261209/v57_s7/config.yaml --live --go-home --grip-offset 0.174 --place-cmd-z --joint-i-gain 0.3
```
- 주황 큐브면 `--color orange`, `--grip-offset`은 다시 잰다.
- 카메라가 움직였으면(큐브 인식이 자로 잰 값과 5 mm 넘게 다르면) `camera_calibration.py`로 다시 보정하고 `--calib` 경로를 바꾼다.

## 12/18 리허설에서 안 될 때 바꿀 순서

1. 같은 정책으로 실물 보정값부터 본다: 카메라 보정 → `--offset-mm` → `--grip-offset` (`--close-steps`는 `--scripted` 전용이라 RL 정책에는 효과 없음)
2. 그래도 안 되면 정책 교체: **`v56_s6` → `v55_s4`** (같은 폴더 구조, `--config`는 각 정책 폴더의 `config.yaml`)
3. 바꾼 정책·옵션은 이 문서의 "결정"과 "실행 설정"에 바로 고쳐 쓰고, 이유를 아래 기록에 남긴다.
4. 12/18 리허설이 끝나면 더 바꾸지 않는다 (12/21 검사 때 정책·파라미터 변경 금지).

## 12/18 리허설 기록

| 회차 | 정책 | 큐브 위치·각도 | 도달 단계 | 성공 | 시간 | 메모 |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |
| 4 | | | | | | |

## YOLO (12/18 현장에서 할 일)

- **12/17 밤 학습 완료**: `real/models/cube_yolo.pt` (Roboflow 라벨 `data/cube_yolo_rf/`, mAP50 0.995). 내일은 실물 확인만 하면 됨. 아래는 재학습이 필요할 때 순서
- 12/18에 팀 전원이 라벨링 → `python tools/train_cube_yolo.py --data data/yolo_captures_20261209` → `real/models/cube_yolo.pt` → `cube_detector.py --yolo real/models/cube_yolo.pt`로 실물 확인
- 한 장에 큐브가 여러 개인 사진(책상 위 안 쓰는 큐브)이 약 94장 → 큐브마다 다 라벨링. 빈 판 사진 10~20장 추가 촬영
- YOLO 모드가 되면 Jetson 명령에 `--yolo real/models/cube_yolo.pt`만 추가한다 (나머지 옵션 그대로). 안 되면 색 검출 설정(위 실행 설정)으로 리허설한다
