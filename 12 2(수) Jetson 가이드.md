# 12/2(수) Jetson(로봇팔 PC) 가이드

기준 문서: `12 2(수) 실물 실습 가이드.md`, 9주차 진행가이드 7장

Jetson은 **9주차 `arm_io`**(`/dev/ttyACM0` 독점)와 **카메라(CSI, Jetson에 연결됨)**를 실행합니다.
측정·정책 스크립트는 실습실 PC에서 합니다 (`12 2(수) PC 가이드.md`).

| 터미널 | 실행 | 비고 |
|---|---|---|
| 1 | `arm_io` | 계속 실행 |
| 2 | 확인·토크 조작 | |
| 3 | 카메라 `/top_cam` (7주차) | 계속 실행 |
| 4 | C의 호모그래피 보정 `camera_calibration.py` | **Jetson 모니터 앞**에서 한 번 (창 띄움) |
| 5 | 큐브 인식 `tools/cube_detector.py` → `/cube/pose` | 계속 실행 (처음엔 모니터 앞에서 색 맞추기) |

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

토크 켜기 / 끄기 (PC에서 불러도 같음):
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

## 3. 터미널 3 — 카메라 `/top_cam` (7주차 `top_camera_publisher`)

CSI 카메라(`vision.yaml`: `source: csi`, 640×480, 20 Hz)를 읽어 `/top_cam`으로 발행합니다. YOLO는 안 씁니다.

`~/week7`이 남아 있으면:
```bash
cd ~/week7
source ~/ros2_base/install/setup.bash
source ~/week7/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 run week07_vision_control top_camera_publisher
```

`~/week7`이 지워졌으면 — 저장소의 `jetson/week07_vision_control/`(7주차 제공 패키지 그대로)로 빌드:
```bash
cd ~/embedded-termproject && git pull            # 0-1에서 받은 저장소
mkdir -p ~/week7
cp -r ~/embedded-termproject/jetson/week07_vision_control ~/week7/
cd ~/week7
source ~/ros2_base/install/setup.bash
python3 -c "import cv2, cv_bridge, yaml; print('GStreamer' , 'YES' in cv2.getBuildInformation().split('GStreamer')[1][:40])"
colcon build --symlink-install --base-paths ./week07_vision_control --packages-select week07_vision_control
source ~/week7/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 run week07_vision_control top_camera_publisher
```
- 정상 로그: `Publishing Topcam on /top_cam (640x480, bgr8)`
- 확인 (터미널 2 또는 PC): `ros2 topic hz /top_cam` → 약 20 Hz
- `Topcam frame read failed`면 카메라 케이블, `ls /dev/video*`, 다른 프로그램이 카메라를 쓰는지 (7주차 `yolo_pose_live.py` 등 끄기)
- `GStreamer False`면 CSI를 못 엶 → 시스템 OpenCV(`/usr/bin/python3`)로 실행되는지 확인 (venv에서 pip `opencv-python`이 덮어쓰면 GStreamer 없음)

## 4. 터미널 4 — 호모그래피 보정 `camera_calibration.py` (C, 모니터 앞)

`/top_cam`을 받아 한 장을 멈추고, 체커보드 교점을 클릭해 픽셀 → base_link(m) 호모그래피를 만듭니다. **OpenCV 창을 띄우므로 SSH 말고 Jetson 모니터 앞 터미널에서** (`echo $DISPLAY` 값 있어야 함). 3절 카메라가 켜져 있어야 합니다.

준비:
- 카메라를 **최종 위치에 고정** (이후 건드리면 보정 다시)
- 작업판에 체커보드(한 칸 **60 mm**)와 빨간 기준점이 카메라에 다 보이게. 빨간 점 = base_link **(0.270, 0.000) m**
- 로봇팔은 카메라 시야 밖

```bash
cd ~/embedded-termproject && git pull            # camera_calibration.py 받기 (a/env)
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 camera_calibration.py --output real/config/calib.yaml
```
시스템 `python3`로 실행 (venv 아님 — `cv_bridge`·GUI OpenCV가 시스템에 있음).

창에서 하는 순서:
1. 체커보드와 빨간 점이 다 보이는지 확인 → **SPACE**로 화면 고정
2. 빨간 점 중심 클릭 → **R** (기준점)
3. 다른 교점 클릭 → **A** → 터미널에 `dc dr` 입력
   - `dc` = 빨간 점에서 **오른쪽으로** 몇 칸 (왼쪽이면 음수)
   - `dr` = 빨간 점에서 **아래로** 몇 칸 (위면 음수)
   - 예: 왼쪽 2칸, 아래 1칸 → `-2 1`
   - 화면 위쪽 = +X, 왼쪽 = +Y
4. 작업판 전체에 고르게 **5개 이상** 더 (기준점 포함 6개 이상, 네 모서리 쪽 꼭 포함). 잘못 찍으면 **U**
5. **C** → 계산·저장. 터미널에 점마다 오차, **RMS / 최대 오차(mm)** 출력 → B에게 불러 주기
   - OUTLIER가 나오거나 최대 오차가 5 mm를 넘으면 그 점을 다시 찍거나 점을 늘려서 다시
6. **Q** 종료

결과: `~/embedded-termproject/real/config/calib.yaml` (`H_pixel_to_base` 등). 정리 때 커밋:
```bash
cd ~/embedded-termproject
git add real/config/calib.yaml
git commit -m "real: 12/2 카메라 호모그래피 보정"
git push origin a/env
```
(Jetson에서 push하려면 토큰이 **Read and write**여야 함. 안 되면 파일을 USB로 PC에 옮겨서 PC에서 커밋)

> 보정점 오차가 작아도 실제 큐브 위치 오차가 ±5 mm 안이라는 보장은 아닙니다. 큐브 5곳 검증은 인식 노드(5절)가 생긴 뒤에.

## 5. 터미널 5 — 큐브 인식 `tools/cube_detector.py` (계속 실행)

`/top_cam` → 큐브 색 마스크 → 가장 큰 덩어리의 중심·회전 → 4절 `calib.yaml` 호모그래피로 base_link 좌표 → `/cube/pose`, `/cube/detected` (팀가이드 2.10 형식). 4절 보정이 먼저 끝나 있어야 합니다.

**처음엔 모니터 앞에서 `--show`로 색부터 맞추기:**
```bash
cd ~/embedded-termproject && git pull
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 tools/cube_detector.py --calib real/config/calib.yaml --color red --show --print
```
- `--color`는 **실제 큐브 색**으로: `red` / `green` / `blue` / `yellow`
- 창 왼쪽 = 영상 + 초록 상자, 오른쪽 = 마스크(흰색 = 큐브로 본 곳). **큐브만 하얗게** 나와야 함
- 큐브가 안 잡히거나 다른 게 잡히면: 창에서 **큐브를 클릭** → 터미널에 `HSV = (h, s, v)` 출력 → 그 값 주변으로 직접 범위 지정
  ```bash
  # 예: 큐브 HSV가 (5, 180, 150) 근처면
  python3 tools/cube_detector.py --calib real/config/calib.yaml --hsv 0 120 80 12 255 255 --show --print
  ```
  (빨강이 H 170~179 쪽이면 `--hsv 170 120 80 179 255 255`)
- 작은 잡음이 잡히면 `--min-area 150`처럼 올리기
- 터미널 `--print` 출력: `큐브 x=… mm y=… mm yaw=… deg` → PC 가이드 1절의 **5곳 오차 측정**에 이 값을 씀

**실습 중에는 창 없이 (SSH도 가능):**
```bash
python3 tools/cube_detector.py --calib real/config/calib.yaml --color red --print   # 위에서 맞춘 색 옵션 그대로
```

**위치가 바깥쪽일수록 한 방향으로 틀리면** (큐브 윗면이 작업면보다 25 mm 높아서 생기는 시차):
- 기본은 시뮬 카메라 위치 (x 290.8, y 38.2 mm, 높이 514 mm)로 보정함. 실제 카메라 위치를 자로 재서 넣기:
  `--cam-x-mm 290 --cam-y-mm 40 --cam-h-mm 500`
- 바깥쪽 오차가 남으면 `--feature-h-mm`를 20 → 25 (더 당김) / 15 (덜 당김)

확인 (PC 또는 터미널 2):
```bash
ros2 topic hz /cube/pose          # 약 20 Hz (큐브 보일 때만 발행)
ros2 topic echo /cube/pose --once # frame_id: base_link, x·y 미터
ros2 topic echo /cube/detected
```
- yaw는 정육면체라 90° 주기 → −45° ~ +45°로만 나오는 게 정상
- `영상 … != 보정 …` 경고가 뜨면 카메라 해상도가 보정 때와 다름 → 4절 보정 다시

## 6. 정리

```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 팔 받치고
```
터미널 5 → 3 → 1 순서로 Ctrl+C → 로봇 전원 OFF.

## 막혔을 때

| 증상 | 확인 |
|---|---|
| `arm_io`가 포트 못 엶 | `ls -l /dev/ttyACM0`, 다른 프로세스가 쓰는지 `sudo fuser /dev/ttyACM0`, USB 다시 꽂기 |
| PC에서 `/real/joint_states` 안 보임 | 양쪽 `ROS_DOMAIN_ID=12`, `ROS_LOCALHOST_ONLY=0`, 같은 네트워크인지 (`ping <PC IP>`) |
| 서비스 호출 무응답 | `ros2 service list \| grep torque`, `arm_io` 살아 있는지 |
| 서보가 뜨거움 | 토크 OFF 후 잠깐 쉬기, 그리퍼 닫은 채 두지 않기 |
