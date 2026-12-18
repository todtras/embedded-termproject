"""관절 0점 보정: 실물 FK(관절각 → 손끝)가 실제 손끝과 맞도록 joints.yaml zero_offset_rad를 구한다.

12/18: 실물 FK가 실제보다 x +9, y +7 mm (12/9 실측)라 cube_detector --offset-mm 9 7로 큐브를 FK 쪽으로 옮겨 왔는데,
목표 (390, 0)은 안 옮겨져 큐브를 실제로 ~9 mm 짧게 놓음. 0점을 맞추면 --offset-mm 없이 큐브·손끝·목표가 같은 좌표가 된다.

방법: 그리퍼로 큐브(25 mm)를 쥔 채 토크를 끄고, 큐브를 판의 알려진 점(체커 꼭짓점)에 반듯이 놓는다.
그때 잡는 점(FK tip_xyz) = 큐브 중심 = (x, y, 작업면 + 12.5 mm). 점마다 관절각을 기록하고,
관절 0점 오차 d(pan, lift, elbow, wrist_flex)를 최소제곱으로 구한다.

  # PC (ROS + mujoco 환경). 1) 기록: 점마다 Enter
  python tools/joint_zero_calib.py record --out runs/real_logs/joint_zero_1218.csv
  # 2) 계산: 지금 오차, 보정 후 오차, joints.yaml에 넣을 값
  python tools/joint_zero_calib.py fit runs/real_logs/joint_zero_1218.csv

arm_io 규칙 (hardware_interface.py): 보고 각 q = (서보 각 - zero) * sign. 실제 각 = q + d 이면
새 zero = 예전 zero - d * sign.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickplace.env import ROBOT_JOINT_NAMES  # noqa: E402

# 빨간 점 (270, 0)에서 체커 한 칸 60 mm. 위 = +x, 왼쪽 = +y (탑뷰)
DEFAULT_POINTS = [
    ("빨간 점", 270.0, 0.0),
    ("빨간 점 위 1칸", 330.0, 0.0),
    ("목표 (위 2칸)", 390.0, 0.0),
    ("위 1칸 왼쪽 1칸", 330.0, 60.0),
    ("위 1칸 오른쪽 1칸", 330.0, -60.0),
]
# 기본은 pan·lift·elbow 3개. 측정점이 모두 같은 높이라 wrist_flex까지 넣으면 lift·elbow·wrist가 서로 바꿔치기돼
# 값이 불안정 (합성 데이터 확인). wrist_flex는 실행 중 lift·elbow로 정해지는 규칙(_wrist_flex_for)이라 3개로 충분.
FIT_JOINTS = (0, 1, 2)


def cmd_record(args) -> None:
    import rclpy
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = rclpy.create_node("joint_zero_calib")
    buf: list = []

    def on_js(msg) -> None:
        pos = dict(zip(msg.name, msg.position))
        if all(n in pos for n in ROBOT_JOINT_NAMES):
            buf.append([pos[n] for n in ROBOT_JOINT_NAMES])

    node.create_subscription(JointState, "/real/joint_states", on_js, 10)
    print("준비: 그리퍼로 큐브를 쥔 상태에서 토크를 끄세요 (팔 받치고):\n"
          '  ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"\n'
          "점마다: 큐브를 그 점(체커 꼭짓점) 중심에 반듯이(각도 0) 바닥에 붙여 놓고, 손을 뗀 뒤 Enter.\n"
          "건너뛰려면 s, 끝내려면 q.", flush=True)
    rows = []
    for name, x, y in DEFAULT_POINTS:
        ans = input(f"\n[{name}] ({x:.0f}, {y:.0f}) mm에 놓고 Enter: ").strip().lower()
        if ans == "q":
            break
        if ans == "s":
            continue
        buf.clear()
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not buf:
            print("  /real/joint_states를 못 받음 (arm_io 확인). 이 점은 건너뜀")
            continue
        q = np.median(np.array(buf), axis=0)
        rows.append([name, x, y, *q])
        print(f"  기록 ({len(buf)}개 평균): {np.round(q, 4)}")
    node.destroy_node()
    rclpy.shutdown()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "x_mm", "y_mm", *ROBOT_JOINT_NAMES])
        w.writerows(rows)
    print(f"\n{len(rows)}점 저장: {out}\n다음: python tools/joint_zero_calib.py fit {out}")


def _load(path: str):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    q = np.array([[float(r[n]) for n in ROBOT_JOINT_NAMES] for r in rows])
    xy = np.array([[float(r["x_mm"]), float(r["y_mm"])] for r in rows]) / 1000.0
    return [r["name"] for r in rows], q, xy


def cmd_fit(args) -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    from real_policy import PolicyController

    names, Q, XY = _load(args.csv)
    if len(names) < 3:
        sys.exit("최소 3점 필요 (4~5점 권장)")
    ctl = PolicyController(None, args.config)
    surface = float(ctl.cfg["task"]["surface_z_m"])
    half = float(ctl.cfg["task"]["object"]["half_size_m"])
    target = np.column_stack([XY, np.full(len(XY), surface + half)])

    def tips(d: np.ndarray) -> np.ndarray:
        out = []
        for q in Q:
            q2 = q.copy()
            q2[list(FIT_JOINTS)] += d
            out.append(ctl.tip_xyz(q2))
        return np.array(out)

    d = np.zeros(len(FIT_JOINTS))
    for _ in range(20):                       # Gauss-Newton (수치 자코비안)
        r = (tips(d) - target).ravel()
        J = np.zeros((r.size, d.size))
        for i in range(d.size):
            e = np.zeros_like(d)
            e[i] = 1e-4
            J[:, i] = ((tips(d + e) - target).ravel() - r) / 1e-4
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        d += step
        if np.max(np.abs(step)) < 1e-6:
            break

    before, after = tips(np.zeros_like(d)) - target, tips(d) - target
    print("점별 FK 오차 (FK − 실제, mm)       보정 전                 보정 후")
    for n, b, a in zip(names, before * 1000, after * 1000):
        print(f"  {n:<16} ({b[0]:+6.1f},{b[1]:+6.1f},{b[2]:+6.1f})   ({a[0]:+6.1f},{a[1]:+6.1f},{a[2]:+6.1f})")
    rb = np.sqrt((before ** 2).sum(1)).mean() * 1000
    ra = np.sqrt((after ** 2).sum(1)).mean() * 1000
    print(f"평균 거리 오차: 보정 전 {rb:.1f} mm → 보정 후 {ra:.1f} mm")

    names_j = [ROBOT_JOINT_NAMES[i] for i in FIT_JOINTS]
    print("\n관절 0점 오차 d (실제 = 보고 + d):")
    for n, v in zip(names_j, d):
        print(f"  {n:<14} {v:+.4f} rad ({np.degrees(v):+.2f}°)")
    if np.max(np.abs(d)) > np.radians(8):
        print("\n[경고] 8° 넘는 보정이 있음 → 측정 실수(큐브를 다른 꼭짓점에 놓음 등)일 가능성. 다시 재고 넣지 말 것")
    if ra > 4.0:
        print("[경고] 보정 후에도 평균 오차가 4 mm 넘음 → 측정이 들쭉날쭉. 점을 다시 재는 게 좋음")

    print("\njoints.yaml에 넣을 값 (sign이 모두 1, 지금 zero가 0일 때: 새 zero = 예전 zero − d):")
    print("zero_offset_rad:")
    for n in ROBOT_JOINT_NAMES:
        v = -d[names_j.index(n)] if n in names_j else 0.0
        print(f"  {n}: {v:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="점마다 관절각 기록 (ROS)")
    r.add_argument("--out", default=str(ROOT / "runs" / "real_logs" / f"joint_zero_{time.strftime('%m%d_%H%M')}.csv"))
    f = sub.add_parser("fit", help="기록으로 0점 계산 (mujoco)")
    f.add_argument("csv")
    f.add_argument("--config", default=str(ROOT / "policies" / "20261209" / "v57_s7" / "config.yaml"))
    args = p.parse_args()
    {"record": cmd_record, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
