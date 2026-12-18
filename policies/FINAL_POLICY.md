# 최종 정책 (12/17 결정, **12/18 실물 시험 후 확정** — 12/21 검사에 이대로 쓴다)

## 결정

- **최종 정책: `policies/20261209/v57_s7/`** (`policy_final.zip` + 같은 폴더의 `config.yaml`, 관측 28차원)
- 근거: 12/9 실물 RL 성공 (정면·45°·모서리 → 목표에 놓기 → HOLD), 시뮬 Seed 0~9 8/10 (`results/sim_video/v57_s7/`), 실물 흉내 시뮬 30판 중 24~26 (`policies/20261209_PLAN.md`)
- 12/18 확정: 정책은 v57_s7 그대로. 시뮬 접촉을 고쳐 25만 Step 이어 학습한 `runs/v57_ft_solref`(PC)는 실물에서 더 나빠 쓰지 않는다.

## 실행 설정 (12/18 확정: 12/9 성공 때 + YOLO 인식 + 그리퍼 설정)

Jetson (`~/week7/.venv` 켠 뒤, YOLO 모드):
```
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261209_rot180.yaml --color green orange --yolo real/models/cube_yolo.pt --offset-mm 9 7 --print
```
- YOLO 모델 `real/models/cube_yolo.pt`: 12/17 학습 (Roboflow 라벨 129장 `data/cube_yolo_rf/`, 검증 mAP50 0.995). **YOLO는 과제 규정상 필수라 빼지 않는다** (안 될 때는 `--conf`·보정·재학습으로 해결)
PC:
```
python tools/real_policy.py run --policy policies/20261209/v57_s7/policy_final.zip --config policies/20261209/v57_s7/config.yaml --live --go-home --grip-offset 0.174 --place-cmd-z --joint-i-gain 0.3
```
- Jetson `arm_io` (`~/week9/week09_mujoco_ros/config/joints.yaml`, 저장소 사본 `jetson/week09_mujoco_ros/config/joints.yaml`):
  - `control_hz: 30.0`, `write_acceleration: 50` (12/18 A/B: 100보다 덜 덜컥거림)
  - **그리퍼만** `write_acceleration_joint: {gripper: 200}`, `max_vel_rad_s.gripper: 5.5` (12/18: 놓는 위치가 짧던 것 개선, 중앙 시작은 목표에 정확히 안착. 254/6.0은 너무 던짐, 150/4.5는 좌우 부족). `hardware_interface.py`의 관절별 가속도 코드가 있어야 적용됨
  - `zero_offset_rad` 전부 0 (12/18 pan 0점 보정 시도는 잡기가 나빠져 되돌림)
  - 확인: `grep -n "gripper: 5.5\|gripper: 200" ~/week9/week09_mujoco_ros/config/joints.yaml` 두 줄이 나와야 함
- 쓰지 않는 옵션: `--soft-release`, `--release-gate` (규칙 기반 우려, 실물에서도 순정보다 나쁨), `--goal-offset-mm` (시뮬에서 효과 없음), `--park` (가려질 때만 쓰는 시작 보조, 기본 끔)
- `--color green orange`는 두 색 모두 받는다. 큐브 색이 바뀌면 `--grip-offset`은 다시 잰다.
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
