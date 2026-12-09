#!/usr/bin/env python3
"""큐브 인식 노드: /top_cam -> 색 마스크 -> 호모그래피(calib.yaml) -> /cube/pose, /cube/detected.

팀가이드 2.10 인터페이스:
  /cube/pose     PoseStamped, frame base_link, position (x, y, surface_z + half), orientation = yaw 쿼터니언,
                 header.stamp = 영상 촬영 시각
  /cube/detected Bool (매 프레임)

Jetson에서 시스템 python3로 실행 (cv_bridge 안 씀, numpy, OpenCV, PyYAML만):
  python3 tools/cube_detector.py --calib real/config/calib.yaml --color green --show --print   (red / orange / green / blue / yellow)
  --show  : 오버레이+마스크 창 (모니터 앞에서). 창을 클릭하면 그 픽셀 HSV 출력 -> 색 범위 조정
  --print : 1초마다 큐브 x, y(mm), yaw(deg) 출력 (자로 잰 값과 비교용)

yaw는 90도 주기 (정육면체)라 [-45, 45)도로 출력. 시뮬 env.cube_yaw()와 같은 base_link Z축 회전.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

# HSV (OpenCV: H 0~179). 빨강은 0 근처와 179 근처 두 범위.
COLORS = {
    "red":    [((0, 100, 70), (10, 255, 255)), ((170, 100, 70), (179, 255, 255))],
    # 12/9 실측 (실습실 조명, /top_cam): 주황 큐브 H 4~12 S 100~238 V 65~180 -> 큐브 90% 덮고 배경 0 px.
    # 손·책상(H 13~24)과 빨간 기준점(H 169~179, 1)은 안 걸림
    "orange": [((3, 110, 80), (14, 255, 255))],
    # 12/9 실측: 초록 큐브는 어둡다 H 52~68 S 68~135 V 59~72 -> 큐브 99% 덮고 배경 0 px.
    # 예전 범위(40~85)는 판 밖 청록 멀티탭(H 83~85)까지 잡았음
    "green":  [((45, 55, 40), (78, 255, 255))],
    "blue":   [((95, 100, 50), (130, 255, 255))],
    "yellow": [((18, 100, 100), (35, 255, 255))],
}

# 시뮬 top_view 카메라 (models/physicai_arm.xml). 실물 카메라 위치가 다르면 --cam-* 로 조정
SIM_CAM_XY = (0.29084, 0.03815)
SIM_CAM_HEIGHT_ABOVE_SURFACE = 0.5091 + 0.00485
SURFACE_Z = -0.0048495945       # config.yaml task.surface_z_m
CUBE_HALF = 0.0125


def color_mask(bgr: np.ndarray, ranges) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    k = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def to_base(H: np.ndarray, uv) -> np.ndarray:
    pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def detect(bgr, H, ranges, min_area_px=80, cam_xy=SIM_CAM_XY,
           cam_h=SIM_CAM_HEIGHT_ABOVE_SURFACE, feature_h=0.020,
           max_area_mm2=2500.0, max_aspect=2.0, ignore_uv=None, ignore_r_px=0):
    """큐브 크기·모양인 색 덩어리 중 가장 큰 것 -> ((x, y, yaw, 정보) 또는 None, 마스크).

    큐브(25 mm) 윗면은 작업면 기준 ~625 mm² (옆면까지 보여도 ~1000). 작업면 넓이가 max_area_mm2보다 크거나
    (손, 상자) 길쭉한(max_aspect 초과, 테이프 띠) 덩어리는 큐브로 안 본다.
    ignore_uv 둘레 ignore_r_px 안은 지운다 (보정용 빨간 기준점. 보정 때만 필요하고 인식에는 방해).

    호모그래피는 작업면(높이 0) 기준이라, 높이 feature_h에 있는 큐브 윗면은 카메라 바깥쪽으로 밀려 보인다 (시차).
    카메라 바로 아래 점 cam_xy 쪽으로 (1 - feature_h / cam_h)만큼 당겨서 보정.
    ponytail: 카메라 위치는 시뮬 값 가정. 5곳 검증에서 바깥쪽일수록 오차가 커지면 --cam-* / --feature-h-mm 조정.
    """
    mask = color_mask(bgr, ranges)
    if ignore_uv is not None and ignore_r_px > 0:
        cv2.circle(mask, (int(round(ignore_uv[0])), int(round(ignore_uv[1]))), int(ignore_r_px), 0, -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    def cube_like(c):
        area = cv2.contourArea(c)
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        if area < min_area_px or max(w, h) > max_aspect * max(min(w, h), 1.0):
            return False
        return cv2.contourArea(to_base(H, c).astype(np.float32)) * 1e6 <= max_area_mm2

    cands = [c for c in contours if cube_like(c)]
    if not cands:
        return None, mask
    c = max(cands, key=cv2.contourArea)
    area = cv2.contourArea(c)
    m = cv2.moments(c)
    uv = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    box = cv2.boxPoints(cv2.minAreaRect(c))                     # 4 꼭짓점 (픽셀)

    k = 1.0 - feature_h / cam_h
    cam = np.asarray(cam_xy, np.float64)
    xy = cam + (to_base(H, uv)[0] - cam) * k
    corners = cam + (to_base(H, box) - cam) * k                 # base_link 평면에서 변 방향으로 yaw
    edge = corners[1] - corners[0]
    yaw = math.atan2(edge[1], edge[0])
    yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4      # 90도 주기 -> [-45, 45)
    return (float(xy[0]), float(xy[1]), float(yaw), {"uv": uv, "box": box, "area": area}), mask


def load_h(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return np.asarray(data["H_pixel_to_base"], np.float64), (int(data["image_width"]), int(data["image_height"]))


def load_ref_uv(path: Path):
    """보정 때 찍은 빨간 기준점 픽셀 (없으면 None)."""
    ref = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("reference") or {}
    uv = ref.get("pixel_uv")
    return (float(uv[0]), float(uv[1])) if uv else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default="real/config/calib.yaml")
    ap.add_argument("--color", default="red", choices=sorted(COLORS))
    ap.add_argument("--hsv", nargs=6, type=int, metavar=("HLO", "SLO", "VLO", "HHI", "SHI", "VHI"),
                    help="색 범위 직접 지정 (--color 대신)")
    ap.add_argument("--min-area", type=int, default=80, help="큐브로 볼 최소 픽셀 면적")
    ap.add_argument("--max-area-mm2", type=float, default=2500.0,
                    help="큐브로 볼 최대 작업면 넓이 mm² (큐브 윗면 625, 손·상자 제외)")
    ap.add_argument("--ref-mask-px", type=int, default=12,
                    help="보정 파일의 빨간 기준점 둘레 이 반지름(px)은 무시. 0이면 끔")
    ap.add_argument("--cam-x-mm", type=float, default=SIM_CAM_XY[0] * 1000)
    ap.add_argument("--cam-y-mm", type=float, default=SIM_CAM_XY[1] * 1000)
    ap.add_argument("--cam-h-mm", type=float, default=SIM_CAM_HEIGHT_ABOVE_SURFACE * 1000,
                    help="작업면에서 카메라까지 높이")
    ap.add_argument("--feature-h-mm", type=float, default=20.0,
                    help="색 덩어리 중심의 작업면 위 높이 (윗면 25, 옆면까지 보이면 더 낮게). 0이면 시차 보정 끔")
    ap.add_argument("--offset-mm", type=float, nargs=2, default=(0.0, 0.0), metavar=("DX", "DY"),
                    help="발행 전에 큐브 x, y에 더할 값(mm). 실물 관절 0점 때문에 FK 손끝이 실제보다 치우친 만큼 "
                         "큐브도 같이 옮겨 로봇이 실제 큐브로 가게 함 (12/9 실측 약 +9 +7)")
    ap.add_argument("--topic", default="/top_cam")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--print", dest="print_", action="store_true")
    args = ap.parse_args()

    H, (cw, ch) = load_h(Path(args.calib).expanduser())
    ref_uv = load_ref_uv(Path(args.calib).expanduser())
    ranges = [(tuple(args.hsv[:3]), tuple(args.hsv[3:]))] if args.hsv else COLORS[args.color]
    cam_xy = (args.cam_x_mm / 1000, args.cam_y_mm / 1000)

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool

    rclpy.init()
    node = Node("cube_detector")
    pub_pose = node.create_publisher(PoseStamped, "/cube/pose", 10)
    pub_det = node.create_publisher(Bool, "/cube/detected", 10)
    st = {"last_print": 0.0, "frame": None, "warned": False}

    def on_click(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and st["frame"] is not None and x < st["frame"].shape[1]:
            h, s, v = cv2.cvtColor(st["frame"][y:y + 1, x:x + 1], cv2.COLOR_BGR2HSV)[0, 0]
            print(f"픽셀 ({x}, {y}) HSV = ({h}, {s}, {v})", flush=True)

    if args.show:
        cv2.namedWindow("cube_detector")
        cv2.setMouseCallback("cube_detector", on_click)

    def on_image(msg: Image) -> None:
        if msg.encoding != "bgr8":
            node.get_logger().error(f"bgr8만 지원 (받은 것: {msg.encoding})")
            return
        frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        frame = frame.reshape(msg.height, msg.width, 3)
        if (msg.width, msg.height) != (cw, ch) and not st["warned"]:
            node.get_logger().warning(f"영상 {msg.width}x{msg.height} != 보정 {cw}x{ch} -> 보정 다시")
            st["warned"] = True
        res, mask = detect(frame, H, ranges, args.min_area, cam_xy, args.cam_h_mm / 1000,
                           args.feature_h_mm / 1000, max_area_mm2=args.max_area_mm2,
                           ignore_uv=ref_uv, ignore_r_px=args.ref_mask_px)
        if res is not None and (args.offset_mm[0] or args.offset_mm[1]):
            res = (res[0] + args.offset_mm[0] / 1000, res[1] + args.offset_mm[1] / 1000, *res[2:])
        pub_det.publish(Bool(data=res is not None))
        if res is not None:
            x, y, yaw, _info = res
            p = PoseStamped()
            p.header.stamp = msg.header.stamp
            p.header.frame_id = "base_link"
            p.pose.position.x, p.pose.position.y = x, y
            p.pose.position.z = SURFACE_Z + CUBE_HALF
            p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            pub_pose.publish(p)
        now = time.monotonic()
        if args.print_ and now - st["last_print"] >= 1.0:
            st["last_print"] = now
            print("큐브 없음" if res is None else
                  f"큐브 x={res[0] * 1000:7.1f} mm  y={res[1] * 1000:7.1f} mm  yaw={math.degrees(res[2]):6.1f} deg  "
                  f"면적={res[3]['area']:.0f}px", flush=True)
        if args.show:
            view = frame.copy()
            if res is not None:
                cv2.drawContours(view, [np.intp(res[3]["box"])], 0, (0, 255, 0), 2)
                cv2.putText(view, f"({res[0] * 1000:.0f}, {res[1] * 1000:.0f}) mm {math.degrees(res[2]):.0f} deg",
                            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            st["frame"] = frame.copy()
            cv2.imshow("cube_detector", np.hstack([view, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
            cv2.waitKey(1)

    # 처리가 밀려도 가장 최근 프레임만 본다 (옛 프레임 큐 = 카메라 지연)
    latest = QoSProfile(depth=1, reliability=qos_profile_sensor_data.reliability,
                        durability=qos_profile_sensor_data.durability, history=qos_profile_sensor_data.history)
    node.create_subscription(Image, args.topic, on_image, latest)
    node.get_logger().info(f"{args.topic} -> /cube/pose, /cube/detected (색 {args.hsv or args.color}, 보정 {args.calib})")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
