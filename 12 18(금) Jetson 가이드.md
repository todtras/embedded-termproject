# 12/18(금) Jetson(로봇팔 PC) 가이드

Jetson에서는 `arm_io`, 카메라(`/top_cam`), 큐브 인식(`cube_detector.py`)을 띄우고, 오늘은 **YOLO 사진 추가 촬영과 학습**도 Jetson에서 합니다.
정책 실행과 기록은 실습실 PC에서 합니다 (`12 18(금) PC 가이드.md`). 최종 정책과 실행 설정은 `policies/FINAL_POLICY.md`.
12/9와 같은 절차는 줄였습니다. 자세한 키·옵션은 `12 9(수) Jetson 가이드.md`, `12 2(수) Jetson 가이드.md`.

> **12/17 밤 업데이트: YOLO 학습 끝남.** Roboflow export(129장, 박스 214개, 빈 판 15장)를 `data/cube_yolo_rf/`에 넣고 PC(RTX 4060 Ti, ultralytics 8.3.253 = Jetson과 같은 버전)에서 60 epoch 학습 → `real/models/cube_yolo.pt`.
> 검증 25장: Precision 0.998, Recall 1.0, mAP50 0.995, mAP50-95 0.82 (`runs/real_logs/yolo_20261217_*`). 빈 판·그리퍼 사진에서 오검출 없음.
> **그래서 내일은 사진 촬영·라벨링·학습(PC 3~5절, Jetson 5·6절)을 건너뛰고, `git pull` 후 YOLO 확인(PC 6절, Jetson 7절)부터** 합니다. 확인에서 실물 오차·검출이 나쁠 때만 사진 추가 → 라벨 → 재학습.

---

## 오늘 한눈에

**Jetson이 맡는 부분**
- 카메라로 큐브 위치·방향(yaw)을 구해 PC로 보낸다 (`/cube/pose`, `/cube/detected`)
- 관절값을 PC로 보내고(`/real/joint_states`), PC가 보낸 관절 목표각(`/joint_targets`)대로 서보를 움직인다
- 오늘 추가: 빈 판 등 사진 촬영(4절), YOLO 학습(6절), YOLO 모드 큐브 인식(7절)

**12/9와 달라진 점**
- `jetson/` 패키지(`arm_io`, 카메라)는 12/9 이후 바뀐 게 없습니다 → **보통 다시 빌드 안 함** (0절에서 확인만)
- `tools/cube_detector.py`가 바뀌었습니다 (YOLO 모드). 저장소만 최신으로 받으면 됩니다
- 카메라 보정 파일은 **`runs/real_logs/calib_20261209_rot180.yaml`** (12/2 파일·`real/config/calib.yaml`은 180° 뒤집혀 있어 쓰지 않음)

| 터미널 | 실행 | 비고 |
|---|---|---|
| 1 | `arm_io` | 계속 실행 |
| 2 | 확인·토크 조작 | |
| 3 | 카메라 `/top_cam` | 계속 실행 |
| 4 | 큐브 인식 `cube_detector.py` | 계속 실행. 오전엔 색 모드, YOLO 학습 뒤 YOLO 모드 |
| 5 | 사진 촬영 → YOLO 학습 | 4·6절에서만 |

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
   git log --oneline -1          # "12/18 가이드" 커밋이 보이면 최신
   ls runs/real_logs/calib_20261209_rot180.yaml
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
`--live` 실행 동안은 토크 ON, 비상 정지 대기. **6절 YOLO 학습 중에는 토크 OFF** (학습이 Jetson을 꽉 써서 서보 명령이 늦어질 수 있음).

## 3. 터미널 3: 카메라 (계속 실행)

```bash
cd ~/week7
source ~/ros2_base/install/setup.bash
source ~/week7/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 run week07_vision_control top_camera_publisher
```

## 4. 터미널 4: 큐브 인식, 색 모드 (오전 리허설용)

```bash
cd ~/embedded-termproject
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261209_rot180.yaml --color green --offset-mm 9 7 --show --print   # 모니터 앞에서 먼저
```
- **카메라 확인**: 큐브를 (300, 0), (300, ±50), (280, 0), (320, 0) mm에 놓고 `--print`의 x·y를 자로 잰 값과 비교합니다. 이때만 `--offset-mm`을 빼고 실행합니다 (offset은 손끝 보정이라 자 비교에는 안 넣음). **5 mm 안**이면 그대로
- 5 mm를 넘으면 카메라가 움직인 것 → `python3 camera_calibration.py --output real/config/calib.yaml`로 다시 보정 (키는 12/9 가이드 5절, 큐브 영역·목표 근처 교점 10점 이상), 이후 `--calib real/config/calib.yaml`
- 확인이 끝나면 `--show` 없이 `--offset-mm 9 7`을 붙여 계속 실행. 주황 큐브면 `--color orange`

## 5. 터미널 5: YOLO 사진 추가 촬영 (15분, 라벨링 전에)

12/9 사진 중 큐브 없는 장면은 119~134번 16장(팔 여러 자세·손)뿐이라 조금 더 찍습니다. 카메라·큐브 인식은 켠 채로 됩니다.
```bash
cd ~/embedded-termproject
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=12
python3 tools/yolo_capture.py --out data/yolo_captures_20261218/images
```
SPACE = 한 장, A = 1초 자동, U = 마지막 지우기, Q = 끝. 찍을 것 (합계 40~60장):
- 빈 판 (큐브 없음) 10장 정도: 팔이 시작 자세일 때, 큐브 범위 위에 내려왔을 때, 목표 칸 위에 있을 때
- 오늘 조명에서 초록·주황 큐브: 과제 범위 안 여러 위치 × 각도 (0°, 20°, 45°, 70°)
- 그리퍼가 큐브를 반쯤 가린 장면, 목표 칸(0.39, 0)에 놓인 큐브
- 책상 위 안 쓰는 큐브는 **치우고** 찍기 (라벨링이 쉬워짐)

찍은 뒤 PC로 보냅니다 (PC에서 Roboflow에 올림):
```bash
ls data/yolo_captures_20261218/images | wc -l
```
PC에서 `scp -r $J:~/embedded-termproject/data/yolo_captures_20261218 data/` (PC 가이드 4절).

## 6. YOLO 학습 (Jetson GPU, 20~40분)

라벨링이 끝나면 PC가 Roboflow export를 Jetson에 보내 줍니다 (`~/embedded-termproject/data/cube_yolo_rf/`). **토크 OFF**, 큐브 인식(터미널 4)도 잠시 끕니다.
```bash
source ~/week7/.venv/bin/activate        # ultralytics 8.3.253 + CUDA torch (12/9에 만든 환경)
cd ~/embedded-termproject
ls data/cube_yolo_rf                     # train valid (test) 와 data.yaml
python3 tools/train_cube_yolo.py --data data/cube_yolo_rf/train data/cube_yolo_rf/valid --device 0 --epochs 60
```
- 처음 줄의 `이미지 N장 (큐브 있음 M)`을 기록합니다. N이 라벨링한 장수와 다르면 export 폴더 구조 확인 (`images/`, `labels/` 같은 이름 짝)
- test 폴더가 있으면 `--data` 뒤에 같이 넣습니다
- `yolo11n.pt` 다운로드가 안 되면 (인터넷 없음) PC에서 받아 scp → `--model ~/yolo11n.pt`
- 끝나면 `완료: ... -> real/models/cube_yolo.pt`. 마지막 epoch 줄의 **mAP50, mAP50-95, P, R**을 기록지에 적습니다
- GPU 메모리 부족(`CUDA out of memory`)이면 `--imgsz 480`을 붙여 다시 실행. 그때는 7절 `cube_detector.py`에도 `--imgsz 480`

## 7. 터미널 4: 큐브 인식, YOLO 모드 (검사용)

```bash
source ~/week7/.venv/bin/activate
cd ~/embedded-termproject
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 tools/cube_detector.py --calib runs/real_logs/calib_20261209_rot180.yaml --color green --yolo real/models/cube_yolo.pt --show --print
```
- 시작할 때 `YOLO real/models/cube_yolo.pt + 박스 안 색 green` 이 나오는지 확인
- 4절과 같은 5곳에서 (`--offset-mm` 빼고) 자로 잰 값과 비교 → 기록지
- 큐브 없을 때 `detected False`, 손·그리퍼가 들어와도 엉뚱한 곳을 잡지 않는지 확인
- 확인 후 `--show` 없이 `--offset-mm 9 7`을 붙여 계속 실행 → PC에서 리허설
- 박스를 못 찾으면 `--conf 0.25`로 낮춰 봅니다 (바꾸면 기록)

## 8. 정리

```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"   # 팔 받치고
```
터미널 4 → 3 → 1 순서로 Ctrl+C → 로봇 전원 OFF.
`real/models/cube_yolo.pt`, 학습 결과 그래프(`runs/yolo/cube/results.png`), 새 보정 파일은 PC가 scp로 가져가 커밋합니다 (PC 가이드 8절). Jetson에서 git push가 되면 직접 해도 됩니다.

## 막혔을 때

| 증상 | 확인 |
|---|---|
| `arm_io`가 포트를 못 엶 | `sudo fuser /dev/ttyACM0`, USB 다시 꽂기 |
| PC에서 토픽이 안 보임 | 양쪽 `ROS_DOMAIN_ID=12`, `ROS_LOCALHOST_ONLY=0`, `ping 192.168.5.6` |
| 큐브 대신 손·기준점·테이프를 잡음 | `--color`가 실제 큐브 색인지, 저장소 최신 `cube_detector.py`인지 |
| x·y가 자와 5 mm 넘게 다름 | 카메라가 움직임 → 4절 다시 보정 |
| `No module named ultralytics` | `source ~/week7/.venv/bin/activate` 했는지 |
| `라벨 있는 사진이 없다` | export 안에 `images/이름.jpg`마다 `labels/이름.txt`가 있는지 |
| YOLO 모드가 느림 (`/cube/pose` 10 Hz 미만) | `--imgsz 480`. 그래도 느리면 색 모드로 리허설하고 기록 |
| `sequence size exceeds remaining buffer` | 다른 ROS 버전 기기 때문. 토픽이 오가면 무시 |
