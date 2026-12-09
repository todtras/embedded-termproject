#!/usr/bin/env python3
"""YOLO 학습용 사진만 찍는 도구 (라벨링은 나중에). /top_cam을 받아 jpg로 저장.

카메라를 직접 열지 않고 /top_cam 토픽을 받으므로 top_camera_publisher(와 cube_detector)를 켠 채로 쓴다.
Jetson에서 시스템 python3로 실행 (cv_bridge 안 씀):

    source ~/ros2_base/install/setup.bash        # /top_cam이 보이는 ROS 환경
    export ROS_DOMAIN_ID=12
    python3 tools/yolo_capture.py                  # 창 띄우고 키로 찍기
    python3 tools/yolo_capture.py --interval 1.0   # 시작부터 1초마다 자동 저장

키: SPACE = 한 장 저장 | A = 자동 저장 켜기/끄기 | U = 마지막 사진 지우기 | Q/ESC = 끝
저장: ~/week7/datasets/team_project/captures/img_0000.jpg ... (번호 이어서). 640×480 원본 그대로.
나중에 라벨링: 이 폴더 사진을 7주차 yolo_dataset_tool.py 방식(Box + 중심점)으로 라벨링.

찍는 요령 (100~200장): 큐브 위치(과제 범위 안 + 판 여기저기), 각도(0~90°), 주황·초록 둘 다,
그리퍼가 큐브를 반쯤 가린 장면, 손이 들어온 장면, 큐브 없는 빈 판(10~20장), 조명 조금씩 다르게.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_OUT = Path.home() / "week7/datasets/team_project/captures"


def next_index(out: Path) -> int:
    nums = [int(m.group(1)) for p in out.glob("img_*.jpg") if (m := re.fullmatch(r"img_(\d+)\.jpg", p.name))]
    return max(nums) + 1 if nums else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topic", default="/top_cam")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--interval", type=float, default=0.0, help="자동 저장 간격(초). 0 = 처음엔 꺼짐 (A키로 1초 간격 켜기)")
    p.add_argument("--max", type=int, default=0, help="이만큼 찍으면 끝 (0 = 제한 없음)")
    p.add_argument("--no-show", action="store_true", help="창 없이 (--interval 필요, Ctrl+C로 끝)")
    args = p.parse_args()
    if args.no_show and args.interval <= 0:
        sys.exit("--no-show는 --interval과 같이 쓰세요")

    import rclpy
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import Image

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    idx = next_index(out)
    saved: list[Path] = []
    latest = {"frame": None, "t": 0.0}

    rclpy.init()
    node = rclpy.create_node("yolo_capture")

    def on_image(msg) -> None:
        if msg.encoding != "bgr8":
            node.get_logger().error(f"bgr8만 지원 (받은 것: {msg.encoding})")
            return
        frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        latest["frame"] = frame.reshape(msg.height, msg.width, 3).copy()
        latest["t"] = time.monotonic()

    qos = QoSProfile(depth=1, reliability=qos_profile_sensor_data.reliability,
                     durability=qos_profile_sensor_data.durability, history=qos_profile_sensor_data.history)
    node.create_subscription(Image, args.topic, on_image, qos)

    def save(frame) -> None:
        nonlocal idx
        path = out / f"img_{idx:04d}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            print(f"저장 실패: {path}", flush=True)
            return
        saved.append(path)
        idx += 1
        print(f"저장 {path.name}  (이번 {len(saved)}장, 폴더 {len(list(out.glob('img_*.jpg')))}장)", flush=True)

    auto = args.interval if args.interval > 0 else 0.0
    next_auto = 0.0
    flash = 0.0
    print(f"저장 폴더: {out}  (다음 번호 {idx:04d})", flush=True)
    print("SPACE 저장 | A 자동 켜기/끄기 | U 마지막 지우기 | Q/ESC 끝" if not args.no_show else "Ctrl+C로 끝", flush=True)
    t_wait = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            frame, now = latest["frame"], time.monotonic()
            if frame is None or now - latest["t"] > 1.0:
                if now - t_wait > 3.0:
                    print(f"{args.topic} 영상이 안 옴 (top_camera_publisher, ROS_DOMAIN_ID 확인)", flush=True)
                    t_wait = now
                if args.no_show:
                    continue
                frame = np.zeros((480, 640, 3), np.uint8) if frame is None else frame
            elif auto > 0 and now >= next_auto:
                save(frame)
                next_auto = now + auto
                flash = now + 0.15
            if args.max and len(saved) >= args.max:
                print(f"{args.max}장 다 찍음", flush=True)
                break
            if args.no_show:
                continue
            view = frame.copy()
            if now < flash:
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (255, 255, 255), 8)
            status = f"saved {len(saved)} (next img_{idx:04d})  auto {'ON %.1fs' % auto if auto > 0 else 'OFF'}"
            cv2.putText(view, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(view, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.putText(view, "SPACE save | A auto | U undo | Q quit", (8, view.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow("yolo_capture", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key == 32 and latest["frame"] is not None:
                save(latest["frame"])
                flash = now + 0.15
            elif key in (ord("a"), ord("A")):
                auto = 0.0 if auto > 0 else (args.interval if args.interval > 0 else 1.0)
                next_auto = now
                print(f"자동 저장 {'켬 %.1f초' % auto if auto > 0 else '끔'}", flush=True)
            elif key in (ord("u"), ord("U")) and saved:
                last = saved.pop()
                last.unlink(missing_ok=True)
                idx -= 1
                print(f"지움 {last.name}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"끝: 이번에 {len(saved)}장, 폴더 {out}", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
