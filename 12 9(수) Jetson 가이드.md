# 12/9(수) Jetson(로봇팔 PC) 가이드

Jetson에서는 `arm_io`, 카메라(`/top_cam`), 큐브 인식(`cube_detector.py`)을 띄웁니다.
지연 측정과 정책 실행은 실습실 PC에서 합니다 (`12 9(수) PC 가이드.md`).
후보와 이유는 `policies/20261209_PLAN.md`, 12/2에 한 절차는 `12 2(수) Jetson 가이드.md`에 있습니다. 여기에는 바뀐 것만 적었습니다.

---

## 오늘 한눈에

**Jetson이 맡는 부분**
- head 카메라 색 검출로 큐브 위치와 방향(yaw)을 얻어 PC로 보낸다 (`/cube/pose`, `/cube/detected`)
- 로봇팔 관절값을 PC로 보낸다 (`/real/joint_states`)
- PC가 보낸 관절 목표각(`/joint_targets`)대로 서보를 움직인다

**12/2와 달라진 점**
- `arm_io` 속도 상한을 0.35에서 2~3 rad/s로, 서보 가속도를 30에서 100으로 올렸고, 관절 명령을 한 패킷(sync write)으로 보냅니다. 지연이 줄었을 것이라 PC에서 다시 잽니다. 팔이 빨라졌으니 **처음 움직일 때 주변을 비워 두세요**
- 카메라와 큐브 인식의 구독 큐를 1로 줄였습니다 (옛 프레임이 밀려 생기던 지연 제거)
- 그래서 `~/week9`, `~/week7`을 저장소 최신(a/env)으로 다시 빌드해야 합니다 (0절). Jetson에서 git이 안 되면 PC가 scp로 보내 줍니다

| 터미널 | 실행 | 비고 |
|---|---|---|
| 1 | `arm_io` | 계속 실행 |
| 2 | 확인·토크 조작 | |
| 3 | 카메라 `/top_cam` | 계속 실행 |
| 4 | 큐브 인식 `cube_detector.py` | 계속 실행 |
| (5) | 호모그래피 보정 | 카메라를 옮겼을 때만, 모니터 앞 |

---

## [ENV] 새 터미널마다

```bash
cd ~/week9
source ~/ros2_base/install/setup.bash
source ~/week9/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

---

## 0. 준비: 최신 코드로 다시 빌드 (15분)

1. 로봇팔 전원과 USB 확인: `ls -l /dev/ttyACM0` (권한 오류면 `sudo chmod 666 /dev/ttyACM0`)
2. 비상 정지는 로봇 전원입니다. 맡을 사람을 정합니다
3. 코드 받기. 먼저 git으로 시도합니다:
   ```bash
   cd ~
   [ -d embedded-termproject ] || git clone -b a/env https://github.com/todtras/embedded-termproject.git
   cd ~/embedded-termproject && git fetch && git checkout a/env && git pull
   git log --oneline -1
   ```
   **로그인을 묻거나 실패하면** 토큰을 만들 필요 없이 PC에 부탁합니다. PC가 저장소를 받아 필요한 파일만 scp로 보내 줍니다 (PC 가이드 0-1). Jetson 로그인 이름과 비밀번호를 PC 쪽에 알려 주고, 다 받았는지 확인합니다:
   ```bash
   ls ~/embedded-termproject/jetson ~/embedded-termproject/tools ~/embedded-termproject/runs/real_logs
   # week07_vision_control  week09_mujoco_ros / cube_detector.py / calib_20261202.yaml 이 보이면 OK
   ```
4. `arm_io` 다시 빌드 (예전 폴더는 지우고 새로 복사)
   ```bash
   rm -rf ~/week9/week09_mujoco_ros ~/week9/build ~/week9/install
   mkdir -p ~/week9 && cp -r ~/embedded-termproject/jetson/week09_mujoco_ros ~/week9/
   cd ~/week9 && source ~/ros2_base/install/setup.bash
   colcon build --symlink-install --base-paths ./week09_mujoco_ros --packages-select week09_mujoco_ros
   source ~/week9/install/setup.bash
   grep -A2 "max_vel_rad_s" ~/week9/week09_mujoco_ros/config/joints.yaml   # shoulder_pan: 2.0 이면 최신
   ```
   이 단계를 빼먹으면 옛 설정 그대로라 지연도 그대로입니다.
5. 카메라 패키지 다시 빌드
   ```bash
   # 지우기 전에 7주차 YOLO 모델·데이터 백업 (큐브 탐지를 YOLO로 바꿔야 해서 필요할 수 있음)
   mkdir -p ~/week7_backup && find ~/week7 \( -name '*.pt' -o -name '*.vision.json' -o -name 'dataset*' \) -not -path '*/.venv/*' -exec cp -r --parents {} ~/week7_backup \; ; find ~/week7_backup | head
   rm -rf ~/week7/week07_vision_control ~/week7/build ~/week7/install
   mkdir -p ~/week7 && cp -r ~/embedded-termproject/jetson/week07_vision_control ~/week7/
   cd ~/week7 && source ~/ros2_base/install/setup.bash
   colcon build --symlink-install --base-paths ./week07_vision_control --packages-select week07_vision_control
   ```

## 1. 터미널 1: `arm_io` (계속 실행)

```bash
# [ENV] 후
ros2 run week09_mujoco_ros arm_io
```
- 처음엔 토크 OFF 상태로 시작합니다 (`Servo torque is disabled on startup`)
- `arm_io` 말고 서보를 쓰는 노드는 띄우지 않습니다

## 2. 터미널 2: 확인·토크 조작

```bash
# [ENV] 후
ros2 topic hz /real/joint_states     # 약 20 Hz
ros2 node list                       # PC 노드도 보이면 연결 OK
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"    # 켜기
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 끄기 (팔 받치고)
```

| PC 단계 | 토크 | 로봇팔 |
|---|---|---|
| 1. 연결 확인 | 상관없음 | 정지 |
| 2. 지연 측정 `latency_probe.py` | OFF | 정지 |
| 2. 지연 측정 `--live` | **ON** | 관절 하나 ±0.1 rad. 비상 정지 대기 |
| 3. 그림자 모드 | 상관없음 | 안 움직임 |
| 4~6. `--live` 실행 | **ON** | 한 번에 30초씩 움직임. 비상 정지 대기 |

처음 토크를 켜고 첫 `--live`에서 떨림이 보이면 서보 가속도를 낮춥니다:
```bash
sed -i 's/^write_acceleration: 100/write_acceleration: 50/' ~/week9/week09_mujoco_ros/config/joints.yaml
```
터미널 1의 `arm_io`를 Ctrl+C로 끄고 다시 실행합니다. 지연이 조금 늘 수 있으니 PC에서 `--live`를 다시 돌려 달라고 하고, 바꾼 값은 PC 쪽 기록에 남깁니다.

## 3. 터미널 3: 카메라 `/top_cam` (계속 실행)

```bash
cd ~/week7
source ~/ros2_base/install/setup.bash
source ~/week7/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 run week07_vision_control top_camera_publisher
```
`Publishing Topcam on /top_cam (640x480, bgr8)`이 나오면 정상입니다. 안 되면 12/2 Jetson 가이드 3절 표를 봅니다.

## 4. 터미널 4: 큐브 인식 (계속 실행)

카메라를 12/2 위치 그대로 두었으면 12/2 보정 파일을 그대로 씁니다:
```bash
cd ~/embedded-termproject
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261202.yaml --color red --show --print   # 모니터 앞, 색 확인
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261202.yaml --color red --print          # 확인 후 창 없이
```
- 큐브를 작업판 가운데와 모서리에 놓고 `--print`의 x·y를 자로 잰 값과 비교합니다. **5 mm 안**이면 그대로 진행
- 크게 다르면 카메라가 움직인 것입니다. 5절에서 다시 보정하고 `--calib real/config/calib.yaml`로 실행합니다
- 색 맞추기(`--hsv`, `--min-area`)와 시차 보정(`--cam-*-mm`)은 12/2 Jetson 가이드 5절

## 5. (카메라를 옮겼을 때만) 호모그래피 보정, 모니터 앞

로봇팔은 카메라 시야 밖으로 치웁니다. 체커보드 한 칸은 60 mm, 빨간 기준점은 base_link (0.270, 0.000) m입니다.
```bash
cd ~/embedded-termproject
python3 camera_calibration.py --output real/config/calib.yaml
```
SPACE 고정 → 빨간 점 클릭 + **R** → 교점 클릭 + **A** + `dc dr` (5개 이상, 네 모서리 포함) → **C** 저장 → **Q**.
최대 오차가 5 mm를 넘으면 다시 합니다. 이번에는 큐브 영역과 목표(x 0.39 m) 근처 교점을 많이 찍어 주세요 (10점 이상). 자세한 키는 12/2 Jetson 가이드 4절.

## 6. 정리

```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 팔 받치고
```
터미널 4 → 3 → 1 순서로 Ctrl+C → 로봇 전원 OFF.
`joints.yaml`을 바꿨거나 새로 보정했으면 PC가 scp로 가져가 커밋합니다 (PC 가이드 7절). Jetson에서 git이 됐다면 Jetson에서 직접 커밋·push해도 됩니다.

## 막혔을 때

| 증상 | 확인 |
|---|---|
| `arm_io`가 포트를 못 엶 | `sudo fuser /dev/ttyACM0`, USB 다시 꽂기 |
| 팔이 예전처럼 느림 | `joints.yaml`의 `max_vel_rad_s`가 2.0인지 (0절 4), `arm_io`를 다시 실행했는지 |
| 움직일 때 떨리거나 덜컥거림 | 2절 `write_acceleration` 50 |
| PC에서 토픽이 안 보임 | 양쪽 `ROS_DOMAIN_ID=12`, `ROS_LOCALHOST_ONLY=0`, `ping` |
| `sequence size exceeds remaining buffer` | 다른 ROS 버전(Jazzy) 기기가 같은 도메인에 있을 때 뜸. 토픽이 오가면 무시해도 됨 |
| 서보가 뜨거움 | 토크 OFF 후 쉬기, 그리퍼를 닫은 채로 두지 않기 |
