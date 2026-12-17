# 프로젝트 현황 (AI 인수인계, 12/9 실습 후 기준)

팀장 A(김태익)가 Claude와 진행해 온 내용을 다른 사람의 AI Agent가 이어받을 수 있게 정리한 문서입니다.
Agent는 작업 전에 이 문서를 먼저 읽습니다. 자세한 근거는 각 줄에 적힌 파일에 있습니다.

## 1. 과제와 팀

- 과제: Advanced 단일 큐브 Pick-and-place. SAC 강화학습 정책으로 PhysicAI 로봇팔이 큐브(실물은 초록·주황)를 집어 목표 칸에 놓는다 (`TERM_PROJECT.pdf`)
- 팀 12조: A 김태익(팀장, 환경·FSM·Reward·통합), B 김성욱(판정기·학습·평가·비교실험·영상), C 송주은(카메라·실물 연동)
- 역할과 일정 전체: `텀프로젝트_팀가이드.md`
- 일정: 12/9 첫 실물 시험(**RL 성공**) → 12/10 개방일 → 12/16 반복 시험 → **12/17 정책 고정** → 12/18 리허설 4회 → **12/21 검사, 09:00까지 제출**
- 제출: `[분반]_12조_텀프로젝트_코드.zip`, `…_보고서.pdf`, `…_시뮬레이션.mp4` (실물 영상·결과표는 제출 안 함)
- 채점: 시뮬 영상 10회 중 8회+ 성공이면 10점 / 실물 4회 중 상위 3회 합산 30점 (회차당 완성도 5·안정성 3·관측 대응 2, 실패해도 부분 점수) / 설계 20 / 비교실험 10 / 문제 해결 10 / 개인 20

## 2. 저장소

- GitHub `todtras/embedded-termproject` (private, 팀원 모두 컨트리뷰터). **작업 브랜치는 `a/env`**
- `pickplace/`: 시뮬 환경(`env.py`), FSM 단계 판정(`fsm.py`), 관측(`observation.py`), Reward(`reward_fsm.py` 최종, `reward_baseline.py` 비교용), 성공 판정(`success.py`), 평가·영상(`evaluate.py`, `record_video.py`)
- `tools/`: 실물 정책 노드 `real_policy.py`, 큐브 인식 `cube_detector.py`, YOLO 사진 촬영 `yolo_capture.py`, 지연 측정 `latency_probe.py`, 실물 흉내 시뮬 `real_sim.py`, 관절 측정 `real_measure.py`
- `jetson/`: Jetson에서 빌드하는 ROS 2 패키지 (`week09_mujoco_ros` = `arm_io`, `week07_vision_control` = 카메라)
- `policies/20261209/`: 실물 후보 정책 (각 폴더에 `policy_final.zip` + `config.yaml`)
- `data/yolo_captures_20261209/`: YOLO 학습용 사진 (라벨 전)
- `runs/`: 학습 결과. git에 안 올라감 (`runs/real_logs`, `runs/real_measure.md`만 예외)

## 3. 시스템 구성

- Jetson: `arm_io`(서보 ↔ ROS), 카메라 `/top_cam`, `cube_detector.py`(색 검출 → 호모그래피 → 로봇 기준 좌표)
- PC(실습실, Ubuntu 22.04 + ROS 2 Humble): `real_policy.py`가 관측을 만들고 정책을 돌려 관절 목표각을 보냄
- 토픽: `/real/joint_states`(Jetson→PC), `/cube/pose`·`/cube/detected`(Jetson→PC, base_link, 0.2초 넘게 끊기면 미검출), `/joint_targets`(PC→Jetson), 서비스 `/robot/set_torque`
- 정책 주기 50 ms. Action = 손끝 목표 이동량 + 그리퍼 → PC에서 IK로 관절 목표각
- 환경 변수: `ROS_DOMAIN_ID=12`, `ROS_LOCALHOST_ONLY=0`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`. Jetson IP 192.168.5.6

## 4. 지금까지 한 것

1. **Reward 고정 (11/30)**: FSM 단계별 Reward (APPROACH → GRASP → LIFT → TRANSPORT → PLACE → HOLD). 그 뒤로 바꾸지 않음
2. **실물 측정 (12/2)**, `runs/real_measure.md`:
   - 명령 → 움직임 지연 약 150~200 ms (3 Step). 원인은 서보 속도 상한 0.35 rad/s
   - 그리퍼 0점 +0.256 rad 보정 필요 (`--grip-offset 0.256`)
   - 카메라 보정 오차: 작업 영역 2~4 mm (`runs/real_logs/calib_20261202.yaml`)
   - 관절 방향 부호: 시뮬과 같음
3. **Jetson 수정 (12/3)**: 속도 상한 2~3 rad/s, 가속도 100, sync write, 큐 1 → 지연이 1~2 Step으로 줄 것으로 예상 (아직 실측 안 함)
4. **후보 학습 (12/3~12/5)**: Reward는 같고, 학습 중에 섞는 조건만 다름 (지연 범위, 서보 드라이버 흉내, 관측에 직전 명령 포함, 카메라 오차 4 mm). 실물 값이 흔들리고 바뀌어서 범위로 학습. 지연을 3 Step 하나로 고정한 v52는 범위로 학습한 v56보다 확실히 약했음
5. **후보 선정**: 실물 흉내 시뮬(`real_sim`)에서 평가해 **v56_s6 → v57_s7 → v55_s4** (30판 중 24~26). 근거는 `policies/20261209_PLAN.md`, 학습 기록은 `runs/20261127_A_tuning_report.md`(A 로컬에만 있음). 학습은 12/5에 멈춤. 더 학습해도 안 오름
6. **B 브랜치 병합 (12/7)**: 공식 성공 판정기, 평가·영상 스크립트, 기본 Reward. B의 비교실험 안내는 `B 가이드 - 비교실험·시뮬 결과.md`, `B 에이전트 프롬프트.md`
7. **보고서 틀**: Claude Docs에 9장 구성으로 만들어 둠 (A가 링크 공유)

## 5. 12/9 실물 결과 (자세히는 `runs/real_logs/20261209_진행상황.md`)

- **RL 실물 성공**: v57_s7로 정면·45°·모서리에서 잡기 → 목표에 놓기 → HOLD
- 실물 큐브는 **초록·주황** (빨강 아님). `cube_detector.py`에 주황 추가, 색 범위 실측 튜닝, 판 가운데 빨간 기준점·손·테이프 띠 무시
- 카메라 보정이 180° 뒤집혀 있었음 → `runs/real_logs/calib_20261209_rot180.yaml` 사용 (`real/config/calib.yaml`, `calib_20261202.yaml`은 쓰지 않음)
- 실물 손끝이 시뮬 FK와 x −9, y −7, z +6 mm 차이. RL은 인식 쪽 `--offset-mm 9 7`로 맞춤
- 실물 전용 보정 3개 추가: 그리퍼 0점 `--grip-offset 0.174`, PLACE 높이 판정 `--place-cmd-z`, 관절 오차 적분 `--joint-i-gain 0.3`
- `joints.yaml` 범위 반올림 때문에 경계 명령이 거부되던 것 수정. 지연은 아직 다시 못 잼
- 최종 실행 설정:
  - Jetson: `python3 tools/cube_detector.py --calib runs/real_logs/calib_20261209_rot180.yaml --color green --offset-mm 9 7 --print`
  - PC: `python tools/real_policy.py run --policy policies/20261209/v57_s7/policy_final.zip --config policies/20261209/v57_s7/config.yaml --live --go-home --grip-offset 0.174 --place-cmd-z --joint-i-gain 0.3`
  - 큐브는 과제 범위 안(x 270~330, y ±60 mm)에만. 주황 큐브면 `--color orange`, `--grip-offset` 다시 재기
- **YOLO**: 과제 규정상 탐지는 YOLO여야 함. 사진 135장 촬영 → `data/yolo_captures_20261209/images/` (**라벨링 전**). 계획은 YOLO로 큐브 Box → 그 안에서 기존 윤곽선 방식으로 yaw 계산
  - 판 오른쪽 위 책상에 안 쓰는 큐브가 찍힌 사진이 많아 한 장에 여러 개 라벨링해야 함. 빈 판 사진 10~20장 더 필요

## 6. 알려진 문제와 해결법

| 문제 | 해결 |
|---|---|
| `ros2 daemon stop`이 멈추고 `ros2` 명령이 응답 없음 | PC(또는 WSL) 재시작. `pkill -9 -f ros2cli.daemon`, `rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_*`도 효과 있음 |
| `ros2 node list`에 상대 노드가 안 보이는데 토픽은 옴 | ROS 버전이 다를 때(Jazzy↔Humble) 생김. 실습실 PC는 Humble이라 괜찮음. 토픽이 오가면 진행 |
| Jetson에 `sequence size exceeds remaining buffer` | 위와 같은 원인. 토픽이 오가면 무시 |
| 명령을 보내도 로봇이 안 움직임 | 토크 OFF면 `arm_io`가 명령을 무시함. 또 관절 하나라도 허용 범위 밖이면 메시지 전체를 버림 (그리퍼 범위 -0.1745~1.745 rad) |
| 정책 로딩 시 `관측 차원` 오류 | `--config`에 그 정책 폴더의 `config.yaml`을 줘야 함 (후보들은 관측 28차원, 저장소 기본 config는 23차원) |
| Jetson에서 private 저장소 clone 실패 | 토큰 대신 PC가 저장소를 받아 필요한 파일만 scp로 보냄 (`12 9(수) PC 가이드.md` 0-1) |
| 정책이 큐브 반대쪽으로 감 | 카메라 보정이 180° 뒤집힌 파일. `calib_20261209_rot180.yaml` 사용 |
| 큐브 대신 손·빨간 기준점·테이프를 잡음 | `cube_detector.py` 최신 버전, `--color`를 실제 큐브 색으로 |
| 큐브 인식 x·y가 자로 잰 값과 5 mm 넘게 다름 | 카메라가 움직인 것. `camera_calibration.py`로 다시 보정 |

## 7. 최종 정책 (12/17)

- **v57_s7로 결정**. 실행 명령, 안 될 때 바꿀 순서(v56_s6 → v55_s4), 12/18 리허설 기록표, YOLO 할 일은 `policies/FINAL_POLICY.md`
- 12/10 이후 저장소 변경 없음. YOLO는 12/18 현장에서 라벨링·학습

## 7-1. 남은 일 (12/9 이후)

- 다음 개방일(12/10, 12/16): 과제 범위 안 5곳(가운데, 좌우 ±50, 앞뒤 280·320) × 각도로 성공률 측정 (30초 제한), 팔을 범위 안으로 펴고 지연 다시 측정
- YOLO: 라벨링(여러 개 라벨 가능한 도구, `data/yolo_captures_20261209/labels/`) → `tools/train_cube_yolo.py`로 학습 → `real/models/cube_yolo.pt` → `cube_detector.py --yolo`로 실물 확인. YOLO 모드 코드는 이미 있음 (학습 모델만 없음, 실물에서 아직 안 돌려 봄)
- 가이드·PLAN의 `--color red`, `--calib` 경로 갱신. `camera_calibration.py` 카메라 방향 옵션
- (선택) 처짐·관절 0점 오차를 넣어 재학습하면 실물 전용 보정 없이도 될 것 (2M Step 약 10시간, 12/16 전 한 번 가능)
- B: 기본 Reward 학습(seed 5·7, 1M), 비교 표·학습 곡선, 최종 정책 Seed 0~9 결과표와 시뮬 영상
- C: 카메라 보정점 보강(큐브 영역·목표 근처 10점+), 실물 시험 기록, 보고서 3·6장
- A: 정책 고정(12/17), 보고서 최종 편집

## 8. Agent 작업 규칙

- 로봇이 움직이는 명령(`--live`, 토크 ON)은 실행 전에 사람에게 확인
- 코드, `config.yaml`, `policies/`는 A와 상의 없이 고치지 않음
- 커밋은 본인 계정으로, `a/env`에 push하기 전 사람에게 확인
