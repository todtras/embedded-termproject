from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import numpy as np
import yaml

import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool


COLOR_RANGES = {
    "red": (
        (0, 100, 70), (10, 255, 255),
        (170, 100, 70), (179, 255, 255),
    ),
    "orange": ((5, 100, 70), (22, 255, 255)),
    "yellow": ((20, 100, 70), (38, 255, 255)),
    "green": ((35, 70, 50), (90, 255, 255)),
    "blue": ((90, 80, 50), (135, 255, 255)),
}


def load_calibration(path: str) -> dict:
    """Load and validate the saved pixel -> base_link Homography."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if data.get("target_frame") != "base_link":
        raise ValueError("calib.yaml target_frame must be 'base_link'.")
    if data.get("units") != "m":
        raise ValueError("calib.yaml units must be 'm'.")

    H = np.asarray(data.get("H_pixel_to_base"), dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        raise ValueError("H_pixel_to_base must be a finite 3x3 matrix.")
    if abs(np.linalg.det(H)) < 1e-12:
        raise ValueError("H_pixel_to_base is singular; recalibrate the camera.")

    width = int(data.get("image_width", 0))
    height = int(data.get("image_height", 0))
    if width <= 0 or height <= 0:
        raise ValueError("calib.yaml must contain valid image_width/image_height.")

    return {"H": H, "width": width, "height": height}


def load_task_geometry(config_path: Optional[str]) -> tuple[float, float]:
    """Return (surface_z_m, cube_half_size_m) from the team config."""
    default_surface_z = -0.0048495945
    default_half_size = 0.0125

    if not config_path:
        return default_surface_z, default_half_size

    path = Path(config_path).expanduser()
    if not path.is_file():
        print(
            f"WARNING: {path} not found; using default task geometry "
            f"surface_z={default_surface_z} m, half_size={default_half_size} m",
            file=sys.stderr,
        )
        return default_surface_z, default_half_size

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    task = cfg.get("task", {})
    obj = task.get("object", {})
    surface_z = float(task.get("surface_z_m", default_surface_z))
    half_size = float(obj.get("half_size_m", default_half_size))
    return surface_z, half_size


def make_color_mask(
    frame_bgr: np.ndarray,
    color: str,
    custom_hsv: Optional[list[int]],
) -> np.ndarray:
    """Create a cleaned binary mask for the selected cube color."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    if custom_hsv is not None:
        h1, s1, v1, h2, s2, v2 = custom_hsv
        if h1 <= h2:
            mask = cv2.inRange(
                hsv,
                np.array([h1, s1, v1], dtype=np.uint8),
                np.array([h2, s2, v2], dtype=np.uint8),
            )
        else:
            # Hue range crosses OpenCV's red wraparound (179 -> 0).
            mask_a = cv2.inRange(
                hsv,
                np.array([0, s1, v1], dtype=np.uint8),
                np.array([h2, s2, v2], dtype=np.uint8),
            )
            mask_b = cv2.inRange(
                hsv,
                np.array([h1, s1, v1], dtype=np.uint8),
                np.array([179, s2, v2], dtype=np.uint8),
            )
            mask = cv2.bitwise_or(mask_a, mask_b)
    else:
        ranges = COLOR_RANGES[color]
        mask = cv2.inRange(
            hsv,
            np.array(ranges[0], dtype=np.uint8),
            np.array(ranges[1], dtype=np.uint8),
        )
        if color == "red":
            mask2 = cv2.inRange(
                hsv,
                np.array(ranges[2], dtype=np.uint8),
                np.array(ranges[3], dtype=np.uint8),
            )
            mask = cv2.bitwise_or(mask, mask2)

    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def find_cube(mask: np.ndarray, min_area: float):
    """Return the largest valid colored contour and its geometry."""
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < min_area:
        return None

    moments = cv2.moments(contour)
    if abs(moments["m00"]) < 1e-9:
        return None

    center_u = float(moments["m10"] / moments["m00"])
    center_v = float(moments["m01"] / moments["m00"])
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype(np.float32)

    return {
        "contour": contour,
        "area": area,
        "center_uv": (center_u, center_v),
        "box_uv": box,
    }


def homography_point(H: np.ndarray, point_uv: tuple[float, float]) -> np.ndarray:
    """Transform one pixel point to the calibrated work-surface plane."""
    src = np.asarray(point_uv, dtype=np.float64).reshape(1, 1, 2)
    return cv2.perspectiveTransform(src, H).reshape(2)


def correct_feature_height(
    xy_plane: np.ndarray,
    camera_xy_m: np.ndarray,
    camera_height_m: float,
    feature_height_m: float,
) -> np.ndarray:
    """Correct planar Homography XY for a detected feature above the work plane."""
    if camera_height_m <= 0:
        raise ValueError("Camera height above work plane must be positive.")
    if feature_height_m < 0 or feature_height_m >= camera_height_m:
        raise ValueError("Feature height must be >=0 and lower than camera height.")

    scale = (camera_height_m - feature_height_m) / camera_height_m
    return camera_xy_m + (xy_plane - camera_xy_m) * scale


def cube_yaw_from_box(
    H: np.ndarray,
    box_uv: np.ndarray,
    camera_xy_m: np.ndarray,
    camera_height_m: float,
    feature_height_m: float,
) -> float:
    """Estimate base_link yaw, folded to the cube's 90-degree symmetry."""
    box_base = []
    for uv in box_uv:
        xy = homography_point(H, (float(uv[0]), float(uv[1])))
        xy = correct_feature_height(
            xy, camera_xy_m, camera_height_m, feature_height_m
        )
        box_base.append(xy)

    box_base = np.asarray(box_base, dtype=np.float64)
    c4 = 0.0
    s4 = 0.0

    # Four rectangle edges are combined using 4*theta because a square
    # is geometrically equivalent after each 90-degree rotation.
    for i in range(4):
        delta = box_base[(i + 1) % 4] - box_base[i]
        if np.linalg.norm(delta) < 1e-9:
            continue
        theta = math.atan2(float(delta[1]), float(delta[0]))
        c4 += math.cos(4.0 * theta)
        s4 += math.sin(4.0 * theta)

    if abs(c4) + abs(s4) < 1e-9:
        return 0.0

    yaw = 0.25 * math.atan2(s4, c4)
    return (yaw + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect a colored cube from /top_cam and publish base_link pose."
    )
    parser.add_argument("--calib", required=True, help="Path to real/config/calib.yaml")
    parser.add_argument("--config", default="config.yaml", help="Team task config.yaml")
    parser.add_argument("--topic", default="/top_cam")
    parser.add_argument("--color", choices=sorted(COLOR_RANGES), default="red")
    parser.add_argument(
        "--hsv",
        nargs=6,
        type=int,
        metavar=("H_MIN", "S_MIN", "V_MIN", "H_MAX", "S_MAX", "V_MAX"),
        help="Custom HSV range; OpenCV H=0..179, S/V=0..255.",
    )
    parser.add_argument("--min-area", type=float, default=150.0)
    parser.add_argument("--show", action="store_true", help="Show video and binary mask")
    parser.add_argument("--print", dest="print_values", action="store_true")
    parser.add_argument("--print-period", type=float, default=1.0)
    parser.add_argument("--cam-x-mm", type=float, default=290.8)
    parser.add_argument("--cam-y-mm", type=float, default=38.2)
    parser.add_argument("--cam-h-mm", type=float, default=514.0)
    parser.add_argument("--feature-h-mm", type=float, default=20.0)
    parser.add_argument("--no-parallax-correction", action="store_true")
    args = parser.parse_args()

    if args.min_area <= 0:
        parser.error("--min-area must be positive")
    if args.hsv is not None:
        h1, s1, v1, h2, s2, v2 = args.hsv
        if not (
            0 <= h1 <= 179 and 0 <= h2 <= 179
            and 0 <= s1 <= 255 and 0 <= s2 <= 255
            and 0 <= v1 <= 255 and 0 <= v2 <= 255
        ):
            parser.error("HSV must use H=0..179 and S/V=0..255")
    if not (args.cam_h_mm > args.feature_h_mm >= 0):
        parser.error("Require cam-h-mm > feature-h-mm >= 0")

    calibration = load_calibration(args.calib)
    surface_z_m, cube_half_size_m = load_task_geometry(args.config)
    H = calibration["H"]
    expected_size = (calibration["width"], calibration["height"])

    camera_xy_m = np.array(
        [args.cam_x_mm, args.cam_y_mm], dtype=np.float64
    ) / 1000.0
    camera_height_m = args.cam_h_mm / 1000.0
    feature_height_m = args.feature_h_mm / 1000.0

    rclpy.init()
    node = None

    class CubeDetector(Node):
        def __init__(self):
            super().__init__("cube_detector")
            self.bridge = CvBridge()
            self.pose_pub = self.create_publisher(PoseStamped, "/cube/pose", 10)
            self.detected_pub = self.create_publisher(Bool, "/cube/detected", 10)
            self.subscription = self.create_subscription(
                Image, args.topic, self.on_image, qos_profile_sensor_data
            )
            self.last_print = 0.0
            self.warned_size = False
            self.last_frame = None
            self.window = "Cube detector: frame | mask"

            if args.show:
                cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
                cv2.setMouseCallback(self.window, self.on_mouse)

            self.get_logger().info(
                f"Subscribing {args.topic}; publishing /cube/pose and "
                f"/cube/detected; color={args.color}, min_area={args.min_area:.1f}px"
            )
            self.get_logger().warning(
                "Parallax camera values are provisional guide defaults "
                "(290.8, 38.2, 514 mm; feature height 20 mm). Measure the real "
                "camera position and validate cube coordinates before policy use."
            )

        def on_mouse(self, event, x, y, flags, userdata):
            if event != cv2.EVENT_LBUTTONDOWN or self.last_frame is None:
                return

            height, width = self.last_frame.shape[:2]
            # The display is side-by-side; only clicks on the left image are sampled.
            if 0 <= x < width and 0 <= y < height:
                sample = self.last_frame[
                    max(0, y - 2):min(height, y + 3),
                    max(0, x - 2):min(width, x + 3),
                ]
                hsv_sample = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
                median = np.median(
                    hsv_sample.reshape(-1, 3), axis=0
                ).astype(int)
                print(f"HSV = ({median[0]}, {median[1]}, {median[2]})")

        def publish_detected(self, value: bool):
            msg = Bool()
            msg.data = value
            self.detected_pub.publish(msg)

        def on_image(self, msg: Image):
            try:
                frame = self.bridge.imgmsg_to_cv2(
                    msg, desired_encoding="bgr8"
                )
            except Exception as exc:
                self.get_logger().error(f"cv_bridge conversion failed: {exc}")
                self.publish_detected(False)
                return

            height, width = frame.shape[:2]
            if (width, height) != expected_size:
                if not self.warned_size:
                    self.get_logger().error(
                        f"Image size {width}x{height} != calibration size "
                        f"{expected_size[0]}x{expected_size[1]}. Restore the "
                        "original resolution or recalibrate; pose is not published."
                    )
                    self.warned_size = True
                self.publish_detected(False)
                return

            self.warned_size = False
            self.last_frame = frame
            mask = make_color_mask(frame, args.color, args.hsv)
            cube = find_cube(mask, args.min_area)
            display = frame.copy()

            if cube is None:
                self.publish_detected(False)
                if args.show:
                    self.show_frame(display, mask)
                return

            xy_on_plane = homography_point(H, cube["center_uv"])
            if args.no_parallax_correction:
                xy_base = xy_on_plane
                yaw_feature_height = 0.0
            else:
                xy_base = correct_feature_height(
                    xy_on_plane, camera_xy_m,
                    camera_height_m, feature_height_m
                )
                yaw_feature_height = feature_height_m

            yaw = cube_yaw_from_box(
                H, cube["box_uv"], camera_xy_m,
                camera_height_m, yaw_feature_height
            )

            pose = PoseStamped()
            pose.header = msg.header
            pose.header.frame_id = "base_link"
            pose.pose.position.x = float(xy_base[0])
            pose.pose.position.y = float(xy_base[1])
            pose.pose.position.z = float(surface_z_m + cube_half_size_m)
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)

            self.pose_pub.publish(pose)
            self.publish_detected(True)

            now = time.monotonic()
            if args.print_values and now - self.last_print >= args.print_period:
                self.last_print = now
                self.get_logger().info(
                    f"큐브 x={xy_base[0] * 1000.0:.1f} mm "
                    f"y={xy_base[1] * 1000.0:.1f} mm "
                    f"yaw={math.degrees(yaw):.1f} deg "
                    f"area={cube['area']:.0f}px"
                )

            if args.show:
                self.draw_detection(display, cube, xy_base, yaw)
                self.show_frame(display, mask)

        def draw_detection(self, frame, cube, xy_base, yaw):
            box = np.round(cube["box_uv"]).astype(np.int32)
            center = tuple(np.round(cube["center_uv"]).astype(int))
            cv2.drawContours(frame, [cube["contour"]], -1, (0, 255, 0), 2)
            cv2.polylines(frame, [box], True, (255, 0, 0), 2)
            cv2.circle(frame, center, 5, (0, 0, 255), -1)

            label = (
                f"x={xy_base[0] * 1000:.1f} "
                f"y={xy_base[1] * 1000:.1f} mm "
                f"yaw={math.degrees(yaw):.1f} deg"
            )
            cv2.putText(
                frame, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (0, 255, 0), 1, cv2.LINE_AA
            )

        def show_frame(self, frame, mask):
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            cv2.imshow(self.window, np.hstack((frame, mask_bgr)))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                raise KeyboardInterrupt

    try:
        node = CubeDetector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if args.show:
            cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
