#!/usr/bin/env python3
"""
Homography calibration helper for the Advanced Pick-and-Place project.

Subscribes to the existing Week 7 camera topic (/top_cam), freezes one frame,
and lets the user click checkerboard intersections. The red printed reference
point is treated as base_link (X=0.270 m, Y=0.000 m).

Grid convention from TERM_PROJECT.pdf:
  - one checker cell = 0.060 m
  - image-up    -> +base_link X
  - image-left  -> +base_link Y

For each clicked point, enter:
  dc = number of cells to the RIGHT of the red point (positive right)
  dr = number of cells DOWN from the red point (positive down)

Then:
  X = 0.270 - dr * 0.060
  Y = 0.000 - dc * 0.060

Run after the Week 7 top_camera_publisher is publishing /top_cam:
  python3 camera_calibration.py --output real/config/calib.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class TopCameraSubscriber(Node):
    def __init__(self, topic: str):
        super().__init__("homography_calibration")
        self.bridge = CvBridge()
        self.latest_frame = None
        self.latest_frame_id = ""
        self.subscription = self.create_subscription(
            Image, topic, self._on_image, qos_profile_sensor_data
        )
        self.get_logger().info(f"Waiting for camera frames on {topic}")

    def _on_image(self, msg: Image) -> None:
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding="bgr8"
            )
            self.latest_frame_id = msg.header.frame_id
        except Exception as exc:
            self.get_logger().error(f"Could not convert camera image: {exc}")


def base_xy_from_grid(dc: int, dr: int, cell_m: float,
                      ref_x_m: float, ref_y_m: float) -> tuple[float, float]:
    """Convert grid offsets to base_link XY using the project axis convention."""
    x_m = ref_x_m - dr * cell_m
    y_m = ref_y_m - dc * cell_m
    return x_m, y_m


def draw_points(frame, reference, points, last_click):
    canvas = frame.copy()

    if reference is not None:
        u, v = reference
        cv2.circle(canvas, (int(u), int(v)), 8, (0, 0, 255), 2)
        cv2.putText(
            canvas, "RED REFERENCE (0.270, 0.000)",
            (int(u) + 10, int(v) - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2,
        )

    for i, item in enumerate(points):
        u, v = item["pixel"]
        cv2.circle(canvas, (int(u), int(v)), 6, (0, 255, 0), -1)
        cv2.putText(
            canvas, str(i), (int(u) + 7, int(v) - 7),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
        )

    if last_click is not None:
        u, v = last_click
        cv2.drawMarker(
            canvas, (int(u), int(v)), (255, 0, 0),
            markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2,
        )

    help_lines = [
        "SPACE: freeze live frame (before calibration)",
        "Click red dot, press R: set reference point",
        "Click grid intersection, press A: add point, then enter dc dr in terminal",
        "U: undo last added point   C: calculate/save   Q: quit",
    ]
    y = 22
    for line in help_lines:
        cv2.putText(
            canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.48, (255, 255, 0), 1, cv2.LINE_AA,
        )
        y += 20

    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a pixel-to-base_link Homography from /top_cam."
    )
    parser.add_argument("--topic", default="/top_cam")
    parser.add_argument("--output", default="real/config/calib.yaml")
    parser.add_argument("--cell-mm", type=float, default=60.0)
    parser.add_argument("--reference-x-mm", type=float, default=270.0)
    parser.add_argument("--reference-y-mm", type=float, default=0.0)
    parser.add_argument("--min-points", type=int, default=6)
    parser.add_argument("--ransac-threshold-mm", type=float, default=5.0)
    args = parser.parse_args()

    if args.min_points < 4:
        parser.error("--min-points must be at least 4 for a homography.")
    if args.cell_mm <= 0:
        parser.error("--cell-mm must be positive.")

    rclpy.init()
    node = TopCameraSubscriber(args.topic)
    window = "Homography Calibration - /top_cam"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        # Wait for the first image.
        while rclpy.ok() and node.latest_frame is None:
            rclpy.spin_once(node, timeout_sec=0.1)

        if node.latest_frame is None:
            print("ERROR: No image received. Check the /top_cam publisher.")
            return 2

        print("\n[1] Live camera preview")
        print("Check that the complete checkerboard and red reference dot are visible.")
        print("Press SPACE to freeze one frame. Press Q to quit.")
        frozen = None

        while rclpy.ok() and frozen is None:
            rclpy.spin_once(node, timeout_sec=0.01)
            if node.latest_frame is not None:
                cv2.imshow(window, node.latest_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 32 and node.latest_frame is not None:  # SPACE
                frozen = node.latest_frame.copy()
            elif key in (ord("q"), ord("Q")):
                return 0

        height, width = frozen.shape[:2]
        print(f"\nFrozen image: {width} x {height} pixels")
        print("IMPORTANT: use this same /top_cam resolution for YOLO pixel coordinates.")

        state = {
            "last_click": None,
            "reference": None,
            "points": [],
        }

        def on_mouse(event, x, y, flags, userdata):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["last_click"] = (float(x), float(y))

        cv2.setMouseCallback(window, on_mouse)

        cell_m = args.cell_mm / 1000.0
        ref_x_m = args.reference_x_mm / 1000.0
        ref_y_m = args.reference_y_mm / 1000.0

        print("\n[2] Select calibration intersections")
        print("A. Click the CENTER of the printed red reference dot, then press R.")
        print("B. Click another checkerboard intersection, press A, and enter dc dr.")
        print("   dc: cells to the RIGHT of red dot (+ right, - left)")
        print("   dr: cells DOWN from red dot (+ down, - up)")
        print("C. Add at least 5 more well-spread intersections (6 total including red dot).")
        print("D. Press C to calculate and save. U undoes the latest non-reference point.")

        while rclpy.ok():
            cv2.imshow(
                window,
                draw_points(frozen, state["reference"], state["points"], state["last_click"]),
            )
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), ord("Q")):
                print("Calibration cancelled.")
                return 0

            elif key in (ord("r"), ord("R")):
                if state["last_click"] is None:
                    print("First click the red reference dot.")
                    continue
                if state["reference"] is not None:
                    print("Reference point is already set. Restart to change it.")
                    continue

                state["reference"] = state["last_click"]
                state["points"].append({
                    "pixel": state["reference"],
                    "dc": 0,
                    "dr": 0,
                    "base_xy_m": [ref_x_m, ref_y_m],
                })
                print(
                    f"Reference saved at pixel {state['reference']} -> "
                    f"base_link ({ref_x_m:.3f}, {ref_y_m:.3f}) m"
                )

            elif key in (ord("a"), ord("A")):
                if state["reference"] is None:
                    print("Set the red reference point first (click red dot, press R).")
                    continue
                if state["last_click"] is None:
                    print("Click a checkerboard intersection first.")
                    continue

                try:
                    raw = input("Enter grid offsets 'dc dr' (e.g. -2 1): ").strip()
                    dc_str, dr_str = raw.replace(",", " ").split()[:2]
                    dc, dr = int(dc_str), int(dr_str)
                except Exception:
                    print("Invalid input. Enter two integers, for example: -2 1")
                    continue

                if dc == 0 and dr == 0:
                    print("The (0, 0) reference is already recorded.")
                    continue

                x_m, y_m = base_xy_from_grid(dc, dr, cell_m, ref_x_m, ref_y_m)
                state["points"].append({
                    "pixel": state["last_click"],
                    "dc": dc,
                    "dr": dr,
                    "base_xy_m": [x_m, y_m],
                })
                print(
                    f"Added pixel={state['last_click']}, grid=({dc}, {dr}), "
                    f"base_link=({x_m:.3f}, {y_m:.3f}) m; "
                    f"total={len(state['points'])}"
                )

            elif key in (ord("u"), ord("U")):
                if len(state["points"]) > 1:
                    removed = state["points"].pop()
                    print(f"Removed last point: pixel={removed['pixel']}")
                else:
                    print("Nothing to undo (the reference point is retained).")

            elif key in (ord("c"), ord("C")):
                if state["reference"] is None:
                    print("Set the red reference point first.")
                    continue
                if len(state["points"]) < args.min_points:
                    print(
                        f"Need at least {args.min_points} points; "
                        f"currently have {len(state['points'])}."
                    )
                    continue

                src = np.asarray(
                    [p["pixel"] for p in state["points"]], dtype=np.float64
                ).reshape(-1, 1, 2)
                dst = np.asarray(
                    [p["base_xy_m"] for p in state["points"]], dtype=np.float64
                ).reshape(-1, 1, 2)

                threshold_m = args.ransac_threshold_mm / 1000.0
                H, inlier_mask = cv2.findHomography(
                    src, dst, cv2.RANSAC, threshold_m
                )

                if H is None or inlier_mask is None:
                    print("Homography calculation failed. Check the clicked points.")
                    continue

                inliers = inlier_mask.ravel().astype(bool)
                if int(inliers.sum()) < args.min_points:
                    print(
                        f"Only {int(inliers.sum())} RANSAC inliers. "
                        f"Add more well-spread points or recheck the clicks/grid offsets."
                    )
                    continue

                predicted = cv2.perspectiveTransform(src, H).reshape(-1, 2)
                actual = dst.reshape(-1, 2)
                errors_mm = np.linalg.norm(predicted - actual, axis=1) * 1000.0
                inlier_errors = errors_mm[inliers]
                rms_mm = float(np.sqrt(np.mean(inlier_errors ** 2)))
                max_mm = float(np.max(inlier_errors))

                H_inv = np.linalg.inv(H)

                print("\nCalibration-point reprojection errors:")
                for i, (point, error, is_inlier) in enumerate(
                    zip(state["points"], errors_mm, inliers)
                ):
                    status = "INLIER" if is_inlier else "OUTLIER"
                    print(
                        f"  {i}: grid=({point['dc']}, {point['dr']}), "
                        f"error={error:.2f} mm, {status}"
                    )
                print(f"RMS error (inliers): {rms_mm:.2f} mm")
                print(f"Maximum error (inliers): {max_mm:.2f} mm")

                output = Path(args.output).expanduser()
                output.parent.mkdir(parents=True, exist_ok=True)

                result = {
                    "pixel_frame": "top_camera_pixel",
                    "target_frame": "base_link",
                    "units": "m",
                    "image_width": int(width),
                    "image_height": int(height),
                    "reference": {
                        "pixel_uv": [
                            float(state["reference"][0]),
                            float(state["reference"][1]),
                        ],
                        "base_xy_m": [ref_x_m, ref_y_m],
                        "checker_cell_m": cell_m,
                        "convention": (
                            "image-up=+X, image-left=+Y; "
                            "dc is right-positive, dr is down-positive"
                        ),
                    },
                    "H_pixel_to_base": H.tolist(),
                    "H_base_to_pixel": H_inv.tolist(),
                    "fit": {
                        "method": "RANSAC",
                        "threshold_mm": float(args.ransac_threshold_mm),
                        "inlier_count": int(inliers.sum()),
                        "point_count": len(state["points"]),
                        "rms_error_mm": rms_mm,
                        "max_error_mm": max_mm,
                    },
                    "points": [
                        {
                            "pixel_uv": [float(p["pixel"][0]), float(p["pixel"][1])],
                            "grid_offset_dc_dr": [int(p["dc"]), int(p["dr"])],
                            "base_xy_m": [
                                float(p["base_xy_m"][0]),
                                float(p["base_xy_m"][1]),
                            ],
                            "reprojection_error_mm": float(errors_mm[i]),
                            "inlier": bool(inliers[i]),
                        }
                        for i, p in enumerate(state["points"])
                    ],
                }

                output.write_text(
                    yaml.safe_dump(result, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                print(f"\nSaved calibration: {output.resolve()}")
                print(
                    "Next: validate cube center estimates at 5 or more known "
                    "work-surface positions. Calibration-point fit error alone "
                    "does not prove the real cube-position error is within 5 mm."
                )
                return 0

        return 0

    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
