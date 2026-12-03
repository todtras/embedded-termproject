"""실물 지연을 구간별로 재는 도구 (담당 A, 12/9 실물 시험용).

시뮬의 domain_rand.action_delay_steps(50 ms 단위)를 실측값에 맞추고, 어디서 지연이 생기는지 찾으려고 쓴다.
토픽은 real_policy.py와 같다: /real/joint_states, /cube/pose, /cube/detected 입력, /joint_targets 출력.

재는 것
  [수동] 로봇을 움직이지 않음 (기본)
    1. joint_states 주기·흔들림 (받은 시각 기준)과 header 시각과의 차이 (같은 PC 시계일 때만 의미 있음)
    2. /cube/pose 주기, 검출 비율, header 시각과의 차이 (카메라 → 내 PC 도착까지)
    3. ROS 전달 지연: 내가 보낸 /joint_targets를 내가 다시 받는 데 걸린 시간
  [--live] 관절 하나를 작게 움직임 (나머지 관절은 처음 자세 유지)
    4. 계단 응답: 목표를 +A, -A로 바꾸고 측정값이 처음 움직이기 시작할 때까지(순수 지연),
       50%·90% 도달 시간, 정상상태 오차
    5. 사인 추종: 사인 목표(진폭 A, 0.5 Hz)를 따라가는 지연을 상호상관으로 추정
       → 시뮬 action_delay_steps 추천값 (지연 ÷ 50 ms)

사용
  python tools/latency_probe.py                       # 수동만 (안전), 10초
  python tools/latency_probe.py --live                # + 어깨 회전(shoulder_pan) ±0.10 rad 계단·사인
  python tools/latency_probe.py --live --joint wrist_roll --amp 0.15
결과: runs/real_logs/latency_<시각>.json (+ 원시 기록 .csv)

주의: --live 전에 팔 주변을 비우고, 처음 자세가 안전한지 본다. Ctrl+C = 명령 중단(마지막 목표 유지).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).absolute().parents[1]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CONTROL_S = 0.05          # 시뮬 정책 주기 (action_delay_steps 단위)


def _stamp_s(stamp) -> float | None:
    """ROS header stamp → 초. 없거나 0이면 None."""
    try:
        s = float(stamp.sec) + float(stamp.nanosec) * 1e-9
    except AttributeError:
        return None
    return s if s > 0 else None


def _period_stats(times: list[float]) -> dict:
    if len(times) < 3:
        return {"count": len(times)}
    d = np.diff(np.asarray(times)) * 1000
    return {"count": len(times), "period_ms": round(float(np.mean(d)), 1), "jitter_ms": round(float(np.std(d)), 1),
            "max_gap_ms": round(float(np.max(d)), 1), "rate_hz": round(1000 / float(np.mean(d)), 1)}


def _ms_stats(vals: list[float]) -> dict | None:
    if not vals:
        return None
    v = np.asarray(vals) * 1000
    return {"mean_ms": round(float(np.mean(v)), 1), "p50_ms": round(float(np.median(v)), 1),
            "p90_ms": round(float(np.percentile(v, 90)), 1), "n": len(vals)}


def step_metrics(t: np.ndarray, y: np.ndarray, t_cmd: float, y0: float, y1: float, move_tol: float) -> dict:
    """계단 명령(t_cmd에 y0 → y1) 뒤 측정 y(t)의 지연 지표 (초)."""
    after = t >= t_cmd
    t, y = t[after] - t_cmd, y[after]
    span = y1 - y0
    if len(t) == 0 or abs(span) < 1e-9:
        return {}
    frac = (y - y0) / span
    out = {}
    moved = np.nonzero(np.abs(y - y0) > move_tol)[0]
    out["dead_s"] = float(t[moved[0]]) if len(moved) else None
    for name, f in (("t50_s", 0.5), ("t90_s", 0.9)):
        hit = np.nonzero(frac >= f)[0]
        out[name] = float(t[hit[0]]) if len(hit) else None
    tail = t >= t[-1] - 0.3
    out["steady_err_rad"] = float(np.mean(y[tail]) - y1) if np.any(tail) else None
    return out


def sine_lag(t_cmd: np.ndarray, cmd: np.ndarray, t_meas: np.ndarray, meas: np.ndarray, max_lag: float = 0.6) -> float | None:
    """명령과 측정을 5 ms 격자로 맞춰 상호상관 최대가 되는 지연 (초)."""
    if len(t_cmd) < 10 or len(t_meas) < 10:
        return None
    dt = 0.005
    grid = np.arange(max(t_cmd[0], t_meas[0]), min(t_cmd[-1], t_meas[-1]), dt)
    if len(grid) < 100:
        return None
    c = np.interp(grid, t_cmd, cmd)
    m = np.interp(grid, t_meas, meas)
    c, m = c - c.mean(), m - m.mean()
    best, best_lag = -np.inf, None
    for k in range(int(max_lag / dt) + 1):
        v = float(np.dot(c[: len(c) - k], m[k:])) / max(1, len(c) - k)
        if v > best:
            best, best_lag = v, k * dt
    return best_lag


def run(args) -> dict:
    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Bool
    except ImportError:
        sys.exit("rclpy가 없습니다. ROS 2 환경(source install/setup.bash)에서 실행하세요.")

    rclpy.init()
    node = Node("latency_probe")
    js_t, js_age, js_log = [], [], []          # 받은 시각, (받은 시각 - header), (시각, 관절 6개)
    pose_t, pose_age, det = [], [], []
    echo_lat, sent = [], {}
    st = {"q": None}

    def now_wall() -> float:
        return time.time()

    def on_js(msg) -> None:
        t = time.monotonic()
        pos = dict(zip(msg.name, msg.position))
        if not all(n in pos for n in JOINTS):
            return
        q = np.asarray([pos[n] for n in JOINTS], dtype=np.float64)
        st["q"] = q
        js_t.append(t)
        js_log.append((t, *q))
        s = _stamp_s(getattr(msg.header, "stamp", None))
        if s is not None:
            js_age.append(now_wall() - s)

    def on_pose(msg) -> None:
        pose_t.append(time.monotonic())
        s = _stamp_s(getattr(msg.header, "stamp", None))
        if s is not None:
            pose_age.append(now_wall() - s)

    def on_det(msg) -> None:
        det.append(bool(msg.data))

    def on_echo(msg) -> None:                 # 내가 보낸 명령이 돌아온 시각
        key = round(float(msg.position[0]), 9) if msg.position else None
        if key in sent:
            echo_lat.append(time.monotonic() - sent.pop(key))

    node.create_subscription(JointState, "/real/joint_states", on_js, 10)
    node.create_subscription(PoseStamped, args.pose_topic, on_pose, 10)
    node.create_subscription(Bool, "/cube/detected", on_det, 10)
    if args.live:
        node.create_subscription(JointState, "/joint_targets", on_echo, 10)
        pub = node.create_publisher(JointState, "/joint_targets", 10)

    def spin(sec: float) -> None:
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.002)

    cmd_log = []                               # (시각, 관절 6개 명령)

    def publish(q6) -> None:
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = list(JOINTS)
        msg.position = [float(v) for v in q6]
        t = time.monotonic()
        sent[round(float(q6[0]), 9)] = t
        if len(sent) > 200:
            sent.pop(next(iter(sent)))
        cmd_log.append((t, *q6))
        pub.publish(msg)

    result: dict = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args)}
    try:
        print(f"[수동] {args.passive_s:.0f}초 동안 토픽 기록...", flush=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.passive_s:
            spin(0.1)
        result["joint_states"] = {**_period_stats(js_t), "header_age": _ms_stats(js_age)}
        result["cube_pose"] = {**_period_stats(pose_t), "header_age": _ms_stats(pose_age),
                               "detected_ratio": round(float(np.mean(det)), 3) if det else None}
        if st["q"] is None:
            print("joint_states를 못 받았습니다. 토픽 이름과 드라이버를 확인하세요.")
            return result

        if args.live:
            j = JOINTS.index(args.joint)
            hold = st["q"].copy()
            print(f"[--live] {args.joint}를 ±{args.amp:.2f} rad 움직입니다. 처음 자세: {np.round(hold, 3)}")
            if input("움직입니다. 계속? [y/N] ").strip().lower() != "y":
                print("취소: 수동 결과만 저장")
                return result

            def hold_for(target, sec: float) -> None:
                end = time.monotonic() + sec
                nxt = time.monotonic()
                while time.monotonic() < end:
                    publish(target)
                    nxt += CONTROL_S
                    spin(max(0.0, nxt - time.monotonic()))

            hold_for(hold, 1.0)                # 처음 자세 유지 명령부터 (명령-측정 기준 맞추기)
            steps = []
            base = hold[j]
            for i in range(args.repeats):
                for sign in (+1, -1):
                    y0 = float(np.mean([r[1 + j] for r in js_log[-5:]]))
                    tgt = hold.copy()
                    tgt[j] = base + sign * args.amp
                    t_cmd = time.monotonic()
                    hold_for(tgt, args.step_s)
                    arr = np.asarray(js_log)
                    m = step_metrics(arr[:, 0], arr[:, 1 + j], t_cmd, y0, tgt[j], args.move_tol)
                    m["dir"] = sign
                    steps.append(m)
                    print(f"  계단 {i + 1}{'+' if sign > 0 else '-'}: 시작 {_fmt(m.get('dead_s'))} "
                          f"50% {_fmt(m.get('t50_s'))} 90% {_fmt(m.get('t90_s'))} "
                          f"오차 {m.get('steady_err_rad') or 0:+.4f} rad", flush=True)
                    hold_for(hold, args.step_s)
            result["step"] = {"joint": args.joint, "amp_rad": args.amp, "trials": steps}
            for k in ("dead_s", "t50_s", "t90_s"):
                v = [s[k] for s in steps if s.get(k) is not None]
                result["step"][k + "_median"] = round(float(np.median(v)), 3) if v else None

            print(f"  사인 추종 {args.sine_s:.0f}초 (0.5 Hz)...", flush=True)
            t_s = time.monotonic()
            nxt = t_s
            while time.monotonic() - t_s < args.sine_s:
                tgt = hold.copy()
                tgt[j] = base + args.amp * np.sin(2 * np.pi * 0.5 * (time.monotonic() - t_s))
                publish(tgt)
                nxt += CONTROL_S
                spin(max(0.0, nxt - time.monotonic()))
            hold_for(hold, 1.0)
            c = np.asarray([r for r in cmd_log if r[0] >= t_s])
            mm = np.asarray([r for r in js_log if r[0] >= t_s])
            lag = sine_lag(c[:, 0], c[:, 1 + j], mm[:, 0], mm[:, 1 + j]) if len(c) and len(mm) else None
            amp_ratio = float(np.std(mm[:, 1 + j]) / max(1e-9, np.std(c[:, 1 + j]))) if len(mm) > 10 else None
            result["sine"] = {"lag_s": lag, "amp_ratio": None if amp_ratio is None else round(amp_ratio, 3)}
            result["ros_echo"] = _ms_stats(echo_lat)

            # 시뮬 설정 추천: 순수 지연(데드타임)은 서보 큐 지연, 사인 지연은 서보 동특성까지 포함
            dead = result["step"].get("dead_s_median")
            ref = dead if dead is not None else lag
            if ref is not None:
                # 측정값에는 joint_states 샘플링 대기(평균 주기의 절반)가 들어 있다. 시뮬 관측은 즉시라 뺀다
                half = (result["joint_states"].get("period_ms") or 0.0) / 2000
                n = int(round(max(0.0, ref - half) / CONTROL_S))
                result["sim_suggest"] = {
                    "action_delay_steps": [max(0, n - 1), n + 1],
                    "note": f"측정 {ref * 1000:.0f} ms - joint_states 대기 {half * 1000:.0f} ms ≈ {n} Step(50 ms). "
                            "학습은 ±1 Step으로 무작위화 권장",
                }
    except KeyboardInterrupt:
        print("\nCtrl+C: 명령 중단 (마지막 목표 유지)")
    finally:
        _save(args.out, result, js_log, cmd_log)
        node.destroy_node()
        rclpy.shutdown()
    return result


def _fmt(v) -> str:
    return "  -  " if v is None else f"{v * 1000:4.0f} ms"


def _save(out_dir: str, result: dict, js_log, cmd_log) -> None:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    stem = d / f"latency_{time.strftime('%H%M%S')}"
    with open(f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "t"] + list(JOINTS))
        w.writerows([("meas", *r) for r in js_log] + [("cmd", *r) for r in cmd_log])
    with open(f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n요약:\n{json.dumps({k: v for k, v in result.items() if k != 'args'}, ensure_ascii=False, indent=1, default=float)}")
    print(f"기록: {stem}.json / .csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live", action="store_true", help="관절 하나를 움직여 명령 → 움직임 지연 측정")
    p.add_argument("--joint", default="shoulder_pan", choices=JOINTS)
    p.add_argument("--amp", type=float, default=0.10, help="계단·사인 진폭 (rad)")
    p.add_argument("--repeats", type=int, default=3, help="계단 왕복 횟수")
    p.add_argument("--step-s", type=float, default=1.5, help="계단 하나 유지 시간 (초)")
    p.add_argument("--sine-s", type=float, default=8.0)
    p.add_argument("--passive-s", type=float, default=10.0, help="수동 기록 시간 (초)")
    p.add_argument("--move-tol", type=float, default=0.01, help="'움직이기 시작' 판정 (rad)")
    p.add_argument("--pose-topic", default="/cube/pose")
    p.add_argument("--out", default=str(ROOT / "runs" / "real_logs"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
