## 실측 분석 (runs/real_logs)

파일: closed_201619.csv, grasp_201944.csv, open_201542.csv, pan_202734.csv, roll_203146.csv, step_shoulder_lift_203410.csv, step_shoulder_lift_203803.csv, step_wrist_roll_203331.csv, step_wrist_roll_203611.csv, step_wrist_roll_203743.csv, tip_202058.csv

### 그리퍼 각

| 항목 | 실측 | 현재 config |
|---|---|---|
| 완전 열림 `open_rad` | +2.256 | +0.800 |
| 빈 상태 완전 닫힘 `closed_rad` | +0.006 | -0.175 |
| 큐브를 잡고 멈춘 각 | +0.318 (개도 0.14) | 시뮬 개도 ≈ 0.24 |

### 서보 멈춤 (Step = 50 ms)

| 항목 | 값 (rad/Step) |
|---|---|
| 멈춘 뒤 Step당 변화 최대 | 0.0000 |
| 닫히는 중 Step당 변화 (중앙값 / 최소) | 0.0479 / 0.0053 |
| 현재 `gripper_stall_rad` | 0.0200 |

→ 멈춤(0.0000)과 닫힘(0.0479)이 구분됨. 제안 `gripper_stall_rad` = 0.0022
→ 제안 개도 범위 `gripper_hold_min/max` = 0.02 / 0.39 (실측 0.14~0.14, 현재 0.05 / 0.5)

### 그리퍼 방향 부호 (위에서 본 jaw 방향, 반시계 +)

| 돌린 관절 | 관절 변화 | FK jaw 방향 변화 | FSM `jaw_yaw` 변화 | 실물에서 눈으로 본 방향과 같아야 함 |
|---|---|---|---|---|
| shoulder_pan | +36.6° | -36.6° | -36.6° | 위에서 보면 jaw가 **시계** 방향 |
| wrist_roll | +25.3° | +39.5° | +25.4° | 위에서 보면 jaw가 **반시계** 방향 |

→ 실물에서 눈으로 본 방향이 표와 반대면 그 관절의 부호가 시뮬과 반대 (C의 관절 변환에서 부호를 뒤집어야 함).
→ FK 변화와 FSM 변화의 부호가 다르면 `fsm.jaw_yaw` 식 문제 → A가 수정.

### 손끝(잡는 점) FK

FK 계산 위치 (base_link, mm): x 290.0, y 16.4, z -12.6
→ 자로 잰 두 jaw 사이 중심과 비교해서 차이를 기록. 10 mm 넘게 다르면 관절 0점이나 `grasp_point_local_m` 확인 필요.

### 명령 → 응답 지연 (계단 명령)

| 파일 | 관절 | 움직이기 시작 (ms) | 90% 도달 (ms) | 왕복 수 |
|---|---|---|---|---|
| step_shoulder_lift_203803.csv | shoulder_lift | 168 | nan | 6 |
| step_wrist_roll_203743.csv | wrist_roll | 167 | nan | 6 |

→ 움직이기 시작까지 중앙값 168 ms ≈ 3.4 Step. 시뮬 자체 응답(simlog의 step 파일)과의 차이만큼이 도메인 랜덤화 `action_delay_steps`가 덮어야 할 지연.

### config 제안값 (A가 확인 후 반영)

```
advanced.gripper.open_rad: 2.256
advanced.gripper.closed_rad: 0.006
fsm.gripper_stall_rad: 0.0022
fsm.gripper_hold_min: 0.02
fsm.gripper_hold_max: 0.39
```
