"""[PC] 시연 직전 점검: Jetson 토픽이 잘 오는지, 큐브가 시작 범위에 있는지, 다른 제어기가 없는지 (로봇 안 움직임).
bash demo/pc_check.sh 가 부른다. 통과하면 종료 코드 0."""
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

OFFSET_MM = np.array([9.0, 7.0])     # Jetson --offset-mm 9 7 (손끝 보정). 자로 잰 위치 = pose - offset
SECONDS = 3.0


def main() -> int:
    rclpy.init()
    n = rclpy.create_node("demo_preflight")
    js, poses, det, frames = [], [], [], set()
    n.create_subscription(JointState, "/real/joint_states", lambda m: js.append(time.monotonic()), 10)

    def on_pose(m):
        poses.append((m.pose.position.x, m.pose.position.y))
        frames.add(m.header.frame_id)
    n.create_subscription(PoseStamped, "/cube/pose", on_pose, 10)
    n.create_subscription(Bool, "/cube/detected", lambda m: det.append(bool(m.data)), 10)
    end = time.monotonic() + SECONDS
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.02)

    bad = 0

    def check(cond, good, why, warn_only=False):
        nonlocal bad
        if cond:
            print(f"  \033[32m[OK]\033[0m {good}")
        elif warn_only:
            print(f"  \033[33m[주의]\033[0m {why}")
        else:
            print(f"  \033[31m[실패]\033[0m {why}")
            bad = 1

    hz_js, hz_pose = len(js) / SECONDS, len(poses) / SECONDS
    check(hz_js > 10, f"/real/joint_states {hz_js:.0f} Hz",
          f"/real/joint_states {hz_js:.0f} Hz → Jetson arm_io·ROS_DOMAIN_ID=12·네트워크 확인")
    check(hz_pose > 8, f"/cube/pose {hz_pose:.0f} Hz",
          f"/cube/pose {hz_pose:.0f} Hz → Jetson 큐브 인식이 떠 있는지, 큐브가 판 위에 있는지")
    if frames:
        check(frames == {"base_link"}, "frame_id base_link", f"frame_id {frames} (base_link여야 함)")
    if det:
        r = sum(det) / len(det)
        check(r > 0.9, f"검출 비율 {r:.0%}", f"검출 비율 {r:.0%} → 조명·큐브 색 확인 (--conf 조정은 기록 남기기)", warn_only=True)
    if poses:
        xy = np.asarray(poses[-10:]) * 1000.0 - OFFSET_MM
        c = np.median(xy, axis=0)
        inside = 270 <= c[0] <= 330 and abs(c[1]) <= 60
        check(inside, f"큐브 위치 X {c[0]:.0f}  Y {c[1]:+.0f} mm (시작 범위 X 270~330, Y ±60 안)",
              f"큐브 위치 X {c[0]:.0f}  Y {c[1]:+.0f} mm → 시작 범위(X 270~330, Y ±60) 밖", warn_only=True)
        check(np.ptp(xy, axis=0).max() < 6, "큐브 위치 안정 (흔들림 6 mm 미만)",
              f"큐브 위치가 흔들림 {np.ptp(xy, axis=0).max():.0f} mm → 손·그림자가 들어오지 않았는지", warn_only=True)

    pubs = n.count_publishers("/joint_targets")
    subs = n.count_subscribers("/joint_targets")
    check(pubs == 0, "/joint_targets 보내는 다른 제어기 없음",
          f"/joint_targets publisher {pubs}개 → 다른 real_policy·실행기를 먼저 끄기")
    check(subs >= 1, "arm_io가 /joint_targets 받는 중", "/joint_targets 받는 노드 없음 → Jetson arm_io 확인")
    n.destroy_node()
    rclpy.shutdown()
    return bad


if __name__ == "__main__":
    sys.exit(main())
