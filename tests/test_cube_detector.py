"""cube_detector.detect 자체 확인 (ROS 불필요): python tests/test_cube_detector.py"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from cube_detector import COLORS, detect, yolo_boxes, yolo_label  # noqa: E402

S = 0.0006            # m/px
U0, V0 = 320, 240     # 빨간 기준점 픽셀 = base (0.270, 0.000)
# C의 보정 규약: 화면 위 = +X, 화면 왼쪽 = +Y  →  x = 0.27 - (v - V0) S,  y = -(u - U0) S
H = np.array([[0, -S, 0.27 + V0 * S], [-S, 0, U0 * S], [0, 0, 1]], np.float64)


def base_to_px(x, y):
    return U0 - y / S, V0 - (x - 0.27) / S


def scene(x, y, yaw_deg, size=0.025, bgr=(0, 0, 220)):
    img = np.full((480, 640, 3), 200, np.uint8)
    half = size / 2
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    corners = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in
               [(-half, -half), (half, -half), (half, half), (-half, half)]]
    cv2.fillPoly(img, [np.round([base_to_px(*p) for p in corners]).astype(np.int32)], bgr)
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
# 주황·초록 큐브: 자기 색으로는 잡히고, 빨강으로는 안 잡힘
def hsv_bgr(h, s, v):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


# 12/9 실습실에서 잰 큐브 색 (중앙값)
for name, bgr in [("orange", hsv_bgr(10, 212, 167)), ("green", hsv_bgr(59, 118, 65))]:
    img = scene(0.33, -0.05, 20, bgr=bgr)
    res, _ = detect(img, H, COLORS[name], feature_h=0.0)
    assert res is not None and abs(res[0] - 0.33) < 0.001 and abs(res[1] + 0.05) < 0.001, (name, res)
    other = "green" if name == "orange" else "orange"
    assert detect(img, H, COLORS[other])[0] is None, name

# 주황 범위는 빨간 기준점 색(H 177)을 안 잡음
assert detect(scene(0.33, -0.05, 20, bgr=hsv_bgr(177, 183, 125)), H, COLORS["orange"])[0] is None

# 손처럼 큰 덩어리·테이프 같은 띠는 큐브보다 커도 무시, 기준점 마스크 안의 점도 무시
img = scene(0.33, -0.05, 20)
cv2.rectangle(img, (40, 40), (200, 200), (0, 0, 220), -1)           # 큰 덩어리 (손)
cv2.rectangle(img, (560, 20), (575, 300), (0, 0, 220), -1)          # 긴 띠
dot_uv = base_to_px(0.27, 0.0)
cv2.circle(img, (int(dot_uv[0]), int(dot_uv[1])), 25, (0, 0, 220), -1)  # 빨간 기준점 (큐브만큼 큼)
res, _ = detect(img, H, COLORS["red"], feature_h=0.0, ignore_uv=dot_uv, ignore_r_px=27)
assert res is not None and abs(res[0] - 0.33) < 0.001 and abs(res[1] + 0.05) < 0.001, res
img = np.full((480, 640, 3), 200, np.uint8)
cv2.circle(img, (int(dot_uv[0]), int(dot_uv[1])), 25, (0, 0, 220), -1)
assert detect(img, H, COLORS["red"])[0] is not None                  # 마스크 없으면 점을 큐브로 봄
assert detect(img, H, COLORS["red"], ignore_uv=dot_uv, ignore_r_px=27)[0] is None

# YOLO 후처리: 박스 안의 큐브만 본다. 박스 밖에 더 큰 빨간 물체(큐브 크기 필터는 통과하는 36 mm 방해물)가 있어도 무시
img = scene(0.33, -0.05, 20)
cv2.rectangle(img, (20, 20), (80, 80), (0, 0, 220), -1)
u, v = base_to_px(0.33, -0.05)
res, _ = detect(img, H, COLORS["red"], feature_h=0.0, roi=(u - 30, v - 30, u + 30, v + 30))
assert abs(res[0] - 0.33) < 0.001 and abs(res[1] + 0.05) < 0.001, res[:3]
assert detect(img, H, COLORS["red"], feature_h=0.0)[0][3]["area"] > 3000      # 박스 없으면 방해물을 잡음
assert detect(img, H, COLORS["red"], roi=(400, 300, 450, 350))[0] is None       # 박스 안에 큐브 없음

# 자동 라벨: 큐브 중심 근처, 크기 0~1
cx, cy, w, h = map(float, yolo_label(res[3], 640, 480).split()[1:])
assert abs(cx * 640 - u) < 3 and abs(cy * 480 - v) < 3 and 0 < w < 0.2 and 0 < h < 0.2, (cx, cy, w, h)

# YOLO 박스 고르기: 다른 색 큐브가 confidence가 더 높아도 색이 맞는 박스를 쓴다
class _A(list):
    def tolist(self): return list(self)


class _FakeYolo:
    def predict(self, *_, **__):
        boxes = type("B", (), {"xyxy": _A([(u - 30, v - 30, u + 30, v + 30), (500, 20, 540, 60), (0, 0, 9, 9)]),
                               "conf": _A([0.5, 0.9, 0.99]), "cls": _A([0.0, 0.0, 1.0])})
        return [type("R", (), {"boxes": boxes})]


two = scene(0.33, -0.05, 20)
cv2.rectangle(two, (505, 25), (535, 55), (0, 200, 0), -1)         # 판 옆에 둔 초록 큐브
rois = yolo_boxes(_FakeYolo(), two, 0, 0.4, 640)
assert [r[4] for r in rois] == [0.9, 0.5], rois                  # 다른 클래스 제외, 높은 순
hits = [detect(two, H, COLORS["red"], feature_h=0.0, roi=r)[0] for r in rois]
assert hits[0] is None and abs(hits[1][0] - 0.33) < 0.001, hits

print("cube_detector OK")
