# 12/2(수) Jetson(로봇팔 PC) 가이드

기준 문서: `12 2(수) 실물 실습 가이드.md`, 9주차 진행가이드 7장

Jetson은 **9주차 `arm_io` 하나만** 실행합니다 (`/dev/ttyACM0` 독점).
저장소 받기, pip 설치, 측정·정책 스크립트는 모두 노트북 WSL(Ubuntu-24.04)에서 합니다 (`12 2(수) PC 가이드.md`).

---

## [ENV] 새 터미널마다

```bash
cd ~/week9
source ~/ros2_base/install/setup.bash
source ~/week9/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

---

## 0. 준비 (실습 시작 시)

1. 로봇팔 전원 켜기, USB 연결 확인
   ```bash
   ls -l /dev/ttyACM0
   ```
   권한 오류가 나면: `sudo chmod 666 /dev/ttyACM0`
2. 비상 정지 = 로봇 전원. 누가 맡을지 정하기

### 0-1. `~/week9`가 지워졌을 때 — `arm_io`만 다시 빌드 (5분)

```bash
ls ~/week9/install/week09_mujoco_ros   # 있으면 건너뛰기
```

저장소의 `jetson/week09_mujoco_ros/`가 9주차 패키지에서 `arm_io`만 남긴 것입니다 (`arm_io.py`, `hardware_interface.py`, `joints.yaml` 원본 그대로, TODO 없음).

저장소가 **비공개**라 clone할 때 아이디·비밀번호를 묻습니다. GitHub는 비밀번호(패스키 포함)를 git에 받지 않으므로 **비밀번호 칸에 토큰**을 넣습니다.
- 토큰 만들기 (내 폰·노트북 브라우저): GitHub → Settings → Developer settings → Personal access tokens → **Fine-grained tokens** → Generate new token
  - Repository access: Only select repositories → `todtras/embedded-termproject`
  - Permissions → Repository → **Contents: Read-only** (PC에서 push까지 할 거면 Read and write)
  - Expiration: 7일 정도
- clone 때 Username = GitHub 아이디, Password = 토큰(`github_pat_...`) 붙여 넣기 (화면에 안 보이는 게 정상)
- 실습실 기기에 토큰이 남지 않게, 끝나면 GitHub에서 토큰 삭제

가져오기·빌드 (Jetson):
```bash
cd ~
git clone --depth 1 -b a/env https://github.com/todtras/embedded-termproject.git
mkdir -p ~/week9
cp -r ~/embedded-termproject/jetson/week09_mujoco_ros ~/week9/
cd ~/week9
source ~/ros2_base/install/setup.bash
python3 -c "import rclpy, yaml, sensor_msgs, std_srvs; print('ROS/PyYAML OK')"
python3 -c "import vassar_feetech_servo_sdk; print('Feetech SDK OK')"
colcon build --symlink-install --base-paths ./week09_mujoco_ros --packages-select week09_mujoco_ros
source ~/week9/install/setup.bash
ros2 pkg executables week09_mujoco_ros      # week09_mujoco_ros arm_io 나오면 OK
```
Feetech SDK가 없다고 나오면 SDK부터 다시 설치해야 합니다 (조교에게 문의).

## 1. 터미널 1 — `arm_io` (실습 끝까지 계속 실행)

```bash
# [ENV] 후
ros2 run week09_mujoco_ros arm_io
```
정상 로그:
- `Publishing measured positions on /real/joint_states`
- `Torque service: /robot/set_torque`
- `Servo torque is disabled on startup` ← **시작은 토크 OFF**

`arm_io` 외에 서보를 쓰는 노드(5·6주차 드라이버 등)는 띄우지 않기.

## 2. 터미널 2 — 확인·토크 조작

```bash
# [ENV] 후
ros2 topic hz /real/joint_states     # 약 20 Hz
ros2 node list                       # PC 노드(/cube_detector 등)도 보이면 연결 OK
```

토크 켜기 / 끄기 (노트북에서 불러도 같음):
```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"
```

`real_measure.py`, `real_policy.py`는 토크를 켜지 않으므로 **단계마다 여기서 직접 켜고 끕니다**.

| PC 단계 | 토크 | 로봇팔 상태 |
|---|---|---|
| 1. 카메라 보정 | 아무거나 | 카메라 시야 밖 자세로 정지 |
| 2. 그리퍼 open/closed/grasp | **ON** (명령으로 여닫을 때) | 그리퍼만 움직임. 닫은 채 오래 두지 않기 |
| 2. tip | OFF 후 손으로 자세 → 필요하면 ON으로 고정 | 정지 |
| 3. pan / roll 부호 | **OFF** (손으로 30° 돌림) | 한 관절씩 |
| 4. 지연 `step` | **ON** | 자동 ±0.1 rad 왕복. 비상 정지 대기 |
| 6. 정책 그림자 모드 | 아무거나 | 안 움직임 |
| 6. 정책 `--live` | **ON** | 30초/회 움직임. 비상 정지 대기 |

토크 OFF는 팔이 떨어질 수 있으니 **손으로 팔을 받친 상태에서**.

`/joint_targets` 보내는 노드가 하나인지 수시로 확인:
```bash
ros2 topic info /joint_targets       # Publisher 1개 이하
```

## 3. 정리

```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 팔 받치고
```
터미널 1 `arm_io` Ctrl+C → 로봇 전원 OFF.

## 막혔을 때

| 증상 | 확인 |
|---|---|
| `arm_io`가 포트 못 엶 | `ls -l /dev/ttyACM0`, 다른 프로세스가 쓰는지 `sudo fuser /dev/ttyACM0`, USB 다시 꽂기 |
| 노트북에서 `/real/joint_states` 안 보임 | 양쪽 `ROS_DOMAIN_ID=12`, `ROS_LOCALHOST_ONLY=0`, 같은 네트워크인지 (`ping <노트북 IP>`, 노트북 WSL이 mirrored인지) |
| 서비스 호출 무응답 | `ros2 service list \| grep torque`, `arm_io` 살아 있는지 |
| 서보가 뜨거움 | 토크 OFF 후 잠깐 쉬기, 그리퍼 닫은 채 두지 않기 |
