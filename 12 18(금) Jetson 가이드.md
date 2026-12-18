# 12/18(금) Jetson(로봇팔 PC) 가이드

Jetson에서는 `arm_io`, 카메라(`/top_cam`), 큐브 인식(`cube_detector.py`, **YOLO 모드**)을 띄웁니다.
정책 실행과 기록은 실습실 PC에서 합니다 (`12 18(금) PC 가이드.md`). 최종 정책과 실행 설정은 `policies/FINAL_POLICY.md`.
자세한 키·옵션은 `12 9(수) Jetson 가이드.md`, `12 2(수) Jetson 가이드.md`.

---

## 오늘 한눈에

**Jetson이 맡는 부분**
- 카메라 → YOLO로 큐브 박스 → 박스 안 색으로 중심·yaw → 로봇 좌표로 PC에 보냄 (`/cube/pose`, `/cube/detected`)
- 관절값을 PC로 보내고(`/real/joint_states`), PC가 보낸 관절 목표각(`/joint_targets`)대로 서보를 움직임

**12/9와 달라진 점**
- 큐브 인식에 **YOLO 모델 `real/models/cube_yolo.pt`** 를 씁니다 (12/17 학습, 저장소에 있음). 7주차 가상환경(`~/week7/.venv`, ultralytics 8.3.253)에서 실행
- 카메라 보정 파일은 **`runs/real_logs/calib_20261209_rot180.yaml`** (12/2 파일·`real/config/calib.yaml`은 180° 뒤집혀 있어 쓰지 않음)
- `jetson/` 패키지(`arm_io`, 카메라)는 12/9 이후 바뀐 게 없어 보통 다시 빌드 안 함

| 터미널 | 실행 | 비고 |
|---|---|---|
| 1 | `arm_io` | 계속 실행 |
| 2 | 확인·토크 조작 | |
| 3 | 카메라 `/top_cam` | 계속 실행 |
| 4 | 큐브 인식 `cube_detector.py --yolo` | 계속 실행 |

---

## [ENV] 새 터미널마다

```bash
cd ~/week9
source ~/ros2_base/install/setup.bash
source ~/week9/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

---

## 0. 준비 (10분)

1. 로봇 전원·USB: `ls -l /dev/ttyACM0` (권한 오류면 `sudo chmod 666 /dev/ttyACM0`). 비상 정지(로봇 전원) 담당을 정합니다
2. 코드 받기 (안 되면 PC 가이드 0-1처럼 PC가 scp로 보내 줌):
   ```bash
   cd ~/embedded-termproject && git fetch && git checkout a/env && git pull
   git log --oneline -1
   ls runs/real_logs/calib_20261209_rot180.yaml real/models/cube_yolo.pt
   ```
3. `arm_io` 설정이 저장소와 같은지만 확인합니다. 아무것도 안 나오면 다시 빌드할 필요 없음:
   ```bash
   diff ~/week9/week09_mujoco_ros/config/joints.yaml ~/embedded-termproject/jetson/week09_mujoco_ros/config/joints.yaml
   ```
   다르면 `12 9(수) Jetson 가이드.md` 0절 4 그대로 다시 빌드합니다.

## 1. 터미널 1: `arm_io` (계속 실행)

```bash
# [ENV] 후
ros2 run week09_mujoco_ros arm_io
```
토크 OFF로 시작합니다. `arm_io` 말고 서보를 쓰는 노드는 띄우지 않습니다.

## 2. 터미널 2: 확인·토크 조작

```bash
# [ENV] 후
ros2 topic hz /real/joint_states     # 약 20 Hz
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"    # 켜기
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 끄기 (팔 받치고)
```
PC의 `--live` 실행(정책 테스트·반복 테스트) 동안은 토크 ON, 비상 정지 대기.

## 3. 터미널 3: 카메라 (계속 실행)

```bash
cd ~/week7
source ~/ros2_base/install/setup.bash
source ~/week7/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 run week07_vision_control top_camera_publisher
```

## 4. 터미널 4: 큐브 인식, YOLO 모드 (계속 실행)

```bash
source ~/week7/.venv/bin/activate
cd ~/embedded-termproject
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261209_rot180.yaml --color green --yolo real/models/cube_yolo.pt --show --print   # 모니터 앞에서 확인
```
- 시작할 때 `YOLO real/models/cube_yolo.pt + 박스 안 색 green`이 나오는지 확인
- **위치 확인**: 큐브를 (300, 0), (300, 50), (300, −50), (280, 0), (320, 0) mm에 놓고 `--print`의 x·y를 자로 잰 값과 비교 → PC 기록지. 이때는 `--offset-mm`을 빼고 실행 (offset은 손끝 보정이라 자 비교에 안 넣음). **5 mm 안**이면 그대로
- 5 mm를 넘으면 카메라가 움직인 것 → `python3 camera_calibration.py --output real/config/calib.yaml`로 다시 보정 (키는 12/9 가이드 5절, 큐브 영역·목표 근처 교점 10점 이상), 이후 `--calib real/config/calib.yaml`
- 큐브가 없을 때 `detected False`, 손·그리퍼가 들어와도 엉뚱한 곳을 잡지 않는지 확인
- 확인이 끝나면 `--show` 없이, `--offset-mm 9 7`을 붙여 계속 실행:
  ```bash
  python3 tools/cube_detector.py --calib runs/real_logs/calib_20261209_rot180.yaml --color green --yolo real/models/cube_yolo.pt --offset-mm 9 7 --print
  ```
- 주황 큐브면 `--color orange`, 초록·주황 둘 다 받으려면 `--color green orange` (박스마다 초록 먼저 확인. 판에 두 색이 같이 있으면 초록이 이김)

## 4-1. 서보 가속도 바꾸기 (PC 1-1절 부드럽게 하기 A/B)

PC 쪽이 2회씩 비교하는 동안 값을 바꿔 줍니다. **팔을 받치고 토크 OFF → 값 변경 → 터미널 1의 `arm_io` Ctrl+C 후 다시 실행 → 토크 ON.**
```bash
F=~/week9/week09_mujoco_ros/config/joints.yaml
grep -E "^(write_acceleration|control_hz):" $F                                   # 지금 값 (100 / 30.0)
sed -i 's/^write_acceleration: .*/write_acceleration: 50/' $F                     # 50으로 (더 부드럽게는 30)
sed -i 's/^control_hz: .*/control_hz: 60.0/' $F                                   # (선택) 제어 주기 60 Hz
sed -i 's/^control_hz: .*/control_hz: 30.0/' $F                                   # 60이 별로면 되돌리기
grep -E "^(write_acceleration|control_hz):" $F                                   # 바뀐 값 확인
```
- `--symlink-install`로 빌드했으면 다시 빌드할 필요 없이 `arm_io` 재시작만 하면 됩니다. 값이 안 바뀐 것 같으면 `~/week9/install/week09_mujoco_ros/share/week09_mujoco_ros/config/joints.yaml`도 같은 값인지 확인 (다르면 0절 3처럼 다시 빌드)
- 확정한 값은 PC 기록지에 적고, PC가 정리 때 이 파일을 가져가 커밋합니다 (PC 가이드 4절)
- **정책 테스트(PC 2절)를 시작한 뒤에는 바꾸지 않습니다**

## 5. 정리

```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 팔 받치고
```
터미널 4 → 3 → 1 순서로 Ctrl+C → 로봇 전원 OFF.
새로 보정했으면 PC가 scp로 가져가 커밋합니다 (PC 가이드 4절). Jetson에서 git push가 되면 직접 해도 됩니다.

## 막혔을 때

| 증상 | 확인 |
|---|---|
| `arm_io`가 포트를 못 엶 | `sudo fuser /dev/ttyACM0`, USB 다시 꽂기 |
| `control_hz` 60에서 쓰기 실패 로그·끊김 | 30.0으로 되돌리고 `arm_io` 재시작 |
| PC에서 토픽이 안 보임 | 양쪽 `ROS_DOMAIN_ID=12`, `ROS_LOCALHOST_ONLY=0`, `ping 192.168.5.6` |
| `No module named ultralytics` | `source ~/week7/.venv/bin/activate` 했는지 |
| `No module named rclpy` (venv 안에서) | venv를 켠 **뒤에** `source ~/ros2_base/install/setup.bash` 했는지 |
| 큐브를 놓쳤다 잡았다 함 | `--conf 0.25`로 낮춰 봄 (바꾸면 기록) |
| 큐브 대신 손·기준점·마운트를 잡음 | `--color`가 실제 큐브 색인지 |
| x·y가 자와 5 mm 넘게 다름 | 카메라가 움직임 → 4절 다시 보정 |
| YOLO 모드가 느림 (`/cube/pose` 10 Hz 미만) | `--imgsz 480` (PC 기록지에 기록). **YOLO는 규정상 필수라 `--yolo`를 빼지 않음** |
| `sequence size exceeds remaining buffer` | 다른 ROS 버전 기기 때문. 토픽이 오가면 무시 |

잘 안될 때 증상별 대처와 원칙은 PC 가이드 맨 끝 **"갑자기 잘 안될 때"** 에 있습니다.
