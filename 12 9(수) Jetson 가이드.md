# 12/9(수) Jetson(로봇팔 PC) 가이드

기준 문서: `policies/20261209_PLAN.md`, 자세한 절차는 `12 2(수) Jetson 가이드.md` (바뀐 것만 여기 적음)

Jetson은 **`arm_io`**, **카메라 `/top_cam`**, **큐브 인식 `cube_detector.py`**를 실행합니다.
지연 측정·정책 실행은 실습실 PC에서 합니다 (`12 9(수) PC 가이드.md`).

12/2와 달라진 점:
- `arm_io` 속도 상한 0.35 → 2~3 rad/s, 서보 가속도 30 → 100, 관절 명령을 한 패킷(sync write)으로 → **처음 움직일 때 팔 주변 비우기**
- 카메라·큐브 인식 구독 큐 1 (옛 프레임이 밀려 생기던 지연 제거)
- 그래서 **`~/week9`, `~/week7`을 저장소 최신(a/env)으로 다시 빌드**해야 함 (0절)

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

## 0. 준비 — 최신 코드로 다시 빌드 (15분)

1. 로봇팔 전원, USB 확인: `ls -l /dev/ttyACM0` (권한 오류면 `sudo chmod 666 /dev/ttyACM0`)
2. 비상 정지 = 로봇 전원. 맡을 사람 정하기
3. 저장소 받기 (토큰 만드는 법은 12/2 Jetson 가이드 0-1)
   ```bash
   cd ~
   [ -d embedded-termproject ] || git clone -b a/env https://github.com/todtras/embedded-termproject.git
   cd ~/embedded-termproject && git fetch && git checkout a/env && git pull
   git log --oneline -1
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
5. 카메라 패키지 다시 빌드
   ```bash
   rm -rf ~/week7/week07_vision_control ~/week7/build ~/week7/install
   mkdir -p ~/week7 && cp -r ~/embedded-termproject/jetson/week07_vision_control ~/week7/
   cd ~/week7 && source ~/ros2_base/install/setup.bash
   colcon build --symlink-install --base-paths ./week07_vision_control --packages-select week07_vision_control
   ```

## 1. 터미널 1 — `arm_io` (계속 실행)

```bash
# [ENV] 후
ros2 run week09_mujoco_ros arm_io
```
- 시작은 토크 OFF (`Servo torque is disabled on startup`)
- `arm_io` 말고 서보를 쓰는 노드는 띄우지 않기

## 2. 터미널 2 — 확인·토크 조작

```bash
# [ENV] 후
ros2 topic hz /real/joint_states     # 약 20 Hz
ros2 node list                       # PC 노드도 보이면 연결 OK
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"    # 켜기
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 끄기 (팔 받치고)
```

| PC 단계 | 토크 | 로봇팔 |
|---|---|---|
| 1. 연결 확인 | 아무거나 | 정지 |
| 2. 지연 측정 `latency_probe.py` | OFF | 정지 |
| 2. 지연 측정 `--live` | **ON** | 관절 하나 ±0.1 rad. 비상 정지 대기 |
| 3. 그림자 모드 | 아무거나 | 안 움직임 |
| 4~6. `--live` 실행 | **ON** | 30초/회 움직임. 비상 정지 대기 |

**처음 토크 ON 후 첫 `--live`에서 떨림이 보이면** (서보 가속도가 커서):
```bash
sed -i 's/^write_acceleration: 100/write_acceleration: 50/' ~/week9/week09_mujoco_ros/config/joints.yaml
```
→ 터미널 1 `arm_io` Ctrl+C 후 다시 실행. 바꾼 값은 PC 쪽 기록에 남기기.

## 3. 터미널 3 — 카메라 `/top_cam` (계속 실행)

```bash
cd ~/week7
source ~/ros2_base/install/setup.bash
source ~/week7/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 run week07_vision_control top_camera_publisher
```
정상: `Publishing Topcam on /top_cam (640x480, bgr8)`. 안 되면 12/2 Jetson 가이드 3절 표.

## 4. 터미널 4 — 큐브 인식 (계속 실행)

**카메라를 12/2 위치 그대로 두었으면** 12/2 보정 파일을 그대로 씁니다:
```bash
cd ~/embedded-termproject
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261202.yaml --color red --show --print   # 모니터 앞, 색 확인
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261202.yaml --color red --print          # 확인 후 창 없이
```
- 큐브를 작업판 가운데·모서리에 놓고 `--print`의 x·y를 자로 잰 값과 비교. **5 mm 안**이면 그대로 진행
- 크게 다르면 카메라가 움직인 것 → 5절 보정 후 `--calib real/config/calib.yaml`로 다시 실행
- 색 맞추기(`--hsv`, `--min-area`), 시차 보정(`--cam-*-mm`)은 12/2 Jetson 가이드 5절

## 5. (카메라를 옮겼을 때만) 호모그래피 보정 — 모니터 앞

로봇팔은 카메라 시야 밖. 체커보드(한 칸 60 mm), 빨간 기준점 = base_link (0.270, 0.000) m.
```bash
cd ~/embedded-termproject
python3 camera_calibration.py --output real/config/calib.yaml
```
SPACE 고정 → 빨간 점 클릭 + **R** → 교점 클릭 + **A** + `dc dr` (5개 이상, 네 모서리 포함) → **C** 저장 → **Q**.
최대 오차 5 mm 넘으면 다시. 자세한 키는 12/2 Jetson 가이드 4절.

## 6. 정리

```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 팔 받치고
```
터미널 4 → 3 → 1 순서로 Ctrl+C → 로봇 전원 OFF.
`joints.yaml`을 바꿨거나 새로 보정했으면 그 파일을 USB로 PC에 옮겨 PC에서 커밋 (PC 가이드 7절).
끝나면 GitHub에서 토큰 삭제.

## 막혔을 때

| 증상 | 확인 |
|---|---|
| `arm_io`가 포트 못 엶 | `sudo fuser /dev/ttyACM0`, USB 다시 꽂기 |
| 팔이 예전처럼 느림 | `joints.yaml`의 `max_vel_rad_s`가 2.0인지 (0절 4), `arm_io` 다시 실행했는지 |
| 움직일 때 떨림·덜컥거림 | 2절 `write_acceleration` 50 |
| PC에서 토픽 안 보임 | 양쪽 `ROS_DOMAIN_ID=12`, `ROS_LOCALHOST_ONLY=0`, `ping` |
| 서보가 뜨거움 | 토크 OFF 후 쉬기, 그리퍼 닫은 채 두지 않기 |
