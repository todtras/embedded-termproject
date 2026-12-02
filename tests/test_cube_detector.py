"""cube_detector.detect 자체 확인 (ROS 불필요): python tests/test_cube_detector.py"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from cube_detector import COLORS, detect  # noqa: E402

S = 0.0006            # m/px
U0, V0 = 320, 240     # 빨간 기준점 픽셀 = base (0.270, 0.000)
# C의 보정 규약: 화면 위 = +X, 화면 왼쪽 = +Y  →  x = 0.27 - (v - V0) S,  y = -(u - U0) S
H = np.array([[0, -S, 0.27 + V0 * S], [-S, 0, U0 * S], [0, 0, 1]], np.float64)


def base_to_px(x, y):
    return U0 - y / S, V0 - (x - 0.27) / S


def scene(x, y, yaw_deg, size=0.025):
    img = np.full((480, 640, 3), 200, np.uint8)
    half = size / 2
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    corners = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in
               [(-half, -half), (half, -half), (half, half), (-half, half)]]
    cv2.fillPoly(img, [np.round([base_to_px(*p) for p in corners]).astype(np.int32)], (0, 0, 220))
    return img


for x, y, yaw in [(0.30, 0.00, 0), (0.33, -0.05, 20), (0.27, 0.06, -35), (0.39, 0.0, 44)]:
    res, _ = detect(scene(x, y, yaw), H, COLORS["red"], feature_h=0.0)
    assert res is not None, (x, y, yaw)
    ex, ey = (res[0] - x) * 1000, (res[1] - y) * 1000
    dyaw = (math.degrees(res[2]) - yaw + 45) % 90 - 45
    assert abs(ex) < 1.0 and abs(ey) < 1.0, (x, y, ex, ey)
    assert abs(dyaw) < 2.0, (yaw, math.degrees(res[2]))

# 시차 보정: 카메라 바로 아래면 그대로, 바깥이면 카메라 쪽으로 당겨짐
cam = (0.30, 0.0)
res0, _ = detect(scene(0.30, 0.0, 0), H, COLORS["red"], cam_xy=cam, cam_h=0.5, feature_h=0.02)
res1, _ = detect(scene(0.36, 0.0, 0), H, COLORS["red"], cam_xy=cam, cam_h=0.5, feature_h=0.02)
assert abs(res0[0] - 0.30) < 0.001
assert abs(res1[0] - (0.30 + 0.06 * (1 - 0.02 / 0.5))) < 0.001

assert detect(np.full((480, 640, 3), 200, np.uint8), H, COLORS["red"])[0] is None
print("cube_detector OK")
