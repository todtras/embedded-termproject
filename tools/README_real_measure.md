# 12/2 실측 절차 (`tools/real_measure.py`, 담당 A)

정책 없이 관절각만 읽어서 FSM 임계값·그리퍼 방향·지연을 잰다. 한 항목당 1~2분.

## 준비

- 실습실 PC에서 ROS 2 환경을 켜고 9주차 `arm_io`를 띄운다 → `/real/joint_states`가 나오는지 확인 (`ros2 topic hz /real/joint_states`).
- 이 저장소를 받고 `pip install numpy pyyaml mujoco` (분석에만 필요, 기록은 numpy만).
- 기록 파일은 `runs/real_logs/<항목>_<시각>.csv`로 쌓인다. 같은 항목을 다시 재면 **가장 최근 파일**로 분석한다.
- ⚠ 실물 관절각의 0점·부호가 시뮬과 같다고 가정한다. C의 변환이 있으면 변환한 값이 `/real/joint_states`에 나와야 한다.

## 순서

| # | 명령 | 할 일 | 로봇이 움직이나 |
|---|---|---|---|
| 1 | `python tools/real_measure.py record --label open` | 그리퍼를 완전히 연 채로 10초 | 아니요 |
| 2 | `python tools/real_measure.py record --label closed` | 큐브 없이 완전히 닫은 채로 10초 | 아니요 |
| 3 | `python tools/real_measure.py record --label grasp --seconds 15` | 연 상태에서 시작 → 큐브를 jaw 사이에 두고 닫기 → **막혀서 멈춘 뒤 3초 이상** 유지 | 그리퍼만 (평소 닫기 명령) |
| 4 | `python tools/real_measure.py record --label pan` | shoulder_pan만 천천히 **+ 방향**으로 30°. 위에서 jaw 방향이 시계/반시계 어느 쪽으로 도는지 **눈으로 보고 적기** | 손으로 또는 관절 명령 |
| 5 | `python tools/real_measure.py record --label roll` | wrist_roll만 천천히 **+ 방향**으로 30°. 마찬가지로 방향 적기 | 손으로 또는 관절 명령 |
| 6 | `python tools/real_measure.py record --label tip --seconds 5` | 손끝을 작업판 위 한 점에 두고 정지 → 두 jaw 사이 중심의 실제 x, y, z를 자로 재서 적기 (base_link 기준, mm) | 아니요 |
| 7 | `python tools/real_measure.py step --joint wrist_roll` | 현재 각 ↔ +0.1 rad를 1초씩 3번 왕복 (실행 전 y/N 확인) | **예** |
| 8 | `python tools/real_measure.py step --joint shoulder_lift --delta 0.05` | 큰 관절 지연도 한 번 | **예** |

- 7·8번은 `/joint_targets`에 직접 목표를 보낸다. **policy_node 등 다른 노드가 `/joint_targets`를 보내고 있으면 끄고** 실행. 움직임은 최대 ±0.15 rad로 제한돼 있다. 비상 정지 준비.
- Ctrl+C로 중간에 끝내도 그때까지 기록은 저장된다 (7·8번은 원래 각도로 되돌린 뒤 저장).

## 분석 (ROS 없이 아무 PC)

```
python tools/real_measure.py analyze runs/real_logs --md runs/real_logs/analysis.md
```

출력:
- 그리퍼 열림·닫힘·잡았을 때 각과 개도 → `open_rad`, `closed_rad`, `gripper_hold_min/max` 제안값
- 멈춘 뒤 vs 닫히는 중 Step당 변화 → `gripper_stall_rad` 제안값. **두 값이 구분 안 되면 ⚠ 표시** = 서보 멈춤으로 잡음을 판정할 수 없음 → A에게 바로 알리기
- pan·roll을 돌렸을 때 jaw가 위에서 시계/반시계 중 어느 쪽으로 **돌아야 하는지** (시뮬 FK 기준) → 4·5번에서 눈으로 본 것과 비교. 반대면 그 관절 부호가 시뮬과 반대
- 손끝 FK 위치 → 6번에서 자로 잰 값과 비교 (10 mm 넘게 다르면 관절 0점 확인)
- 계단 명령 응답 지연 (ms, Step) → 도메인 랜덤화 `action_delay_steps` 범위

결과 표를 `runs/real_measure.md`에 붙이고, 눈으로 본 방향과 자로 잰 손끝 위치를 같이 적는다. config 반영은 A가 한다 (12/2 밤 재학습).

## 시뮬 기준값 (검증용, `python tools/real_measure.py simlog runs/sim_logs` → `analyze runs/sim_logs`)

| 항목 | 시뮬 |
|---|---|
| 열림 / 닫힘 / 잡았을 때 | +0.800 / −0.175 / +0.062 rad (개도 0.24) |
| 멈춘 뒤 / 닫히는 중 Step당 변화 | 0.0003 / 0.074 rad |
| pan + 방향 | 위에서 jaw가 **시계** 방향 |
| wrist_roll + 방향 | 위에서 jaw가 **반시계** 방향 |
| 리셋 자세 손끝 FK | x 259.9, y −0.5, z 54.4 mm |
| 계단 명령 → 움직이기 시작 / 90% 도달 | 12 / 44 ms (시뮬 서보 자체 응답) |

## 정책 실물 시험 (`tools/real_policy.py`)

시뮬 `env.step()`과 같은 코드(관측·FSM·EEF 목표 누적·IK)로 실물을 움직인다. C의 `policy_node`가 준비되면 그쪽을 쓰고, 안 되면 이걸로 시험.

필요한 토픽 (팀가이드 2장):
- 입력: `/real/joint_states`, `/cube/pose` (PoseStamped, base_link, yaw 쿼터니언), `/cube/detected`
- 출력: `/joint_targets` (`--live`일 때만)

| # | 명령 | 할 일 | 로봇이 움직이나 |
|---|---|---|---|
| 1 | `python tools/real_policy.py run --policy <zip> --config <학습폴더>/config.yaml` | **그림자 모드.** 손으로 큐브·팔을 옮기며 단계(APPROACH→GRASP…)와 행동 방향이 말이 되는지 확인 | 아니요 |
| 2 | 위 명령 + `--live --go-home` | 시작 자세로 4초 동안 이동 → y/N → 정책 30초 실행 | **예** |

- 정책 파일 (12/1 기준):
  - DR 학습 최선 `runs/20261201_A_v15_yaw2_ingoal_ema_cur70_dr_1200k_s4/policy_final.zip`
  - DR 없음 최선 `runs/20261201_A_v31_noDR_base_1200k_s4/policy_final.zip` (비교용)
- 그리퍼 명령: 열림 0.80, 닫힘 0.00 rad (6주차 값). 실측이 다르면 `--grip-open-cmd`, `--grip-closed-cmd`로 바꿈.
- 매 Step 기록이 `runs/real_logs/policy_<시각>.csv`에 남음 → A가 실패 원인 분석에 씀.
- Ctrl+C = 명령 중단 (팔은 마지막 목표에서 멈춤). 비상 정지 준비.
- 큐브 pose가 0.2초 넘게 안 오면 미검출로 처리 (시뮬에서 잡는 동안 카메라를 안 믿는 것과 같음).
- 시뮬 검증: `python tools/real_policy.py sim --policy <zip> --config <학습폴더>/config.yaml` (ROS 불필요).
  - DR 없음 정책 9/10으로 env 평가와 같음 (실패 seed도 같음).
  - DR 정책은 4/10 (env 평가 5/10, 카메라 노이즈 난수 순서 차이).
- ⚠ ROS 부분은 실물에서 아직 안 돌려 봄 → 그림자 모드부터.
