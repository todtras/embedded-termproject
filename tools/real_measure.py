"""12/2 실물 실측 도구 (담당 A). 정책 없이 관절각만 읽어서 FSM 임계값·그리퍼 방향·지연을 잰다.

사용 순서 (자세한 절차는 tools/README_real_measure.md)
  1) 실습실 PC (ROS 2):  python tools/real_measure.py record --label open      → runs/real_logs/open_*.csv
                         python tools/real_measure.py step --joint wrist_roll   → 관절 하나를 작게 움직여 지연 측정 (확인 후 움직임)
  2) 아무 PC (ROS 불필요): python tools/real_measure.py analyze runs/real_logs  → 표 + config 제안값
  3) 검증용:              python tools/real_measure.py simlog runs/sim_logs      → 같은 형식의 시뮬 로그 (analyze 결과가 config와 맞는지)

CSV 형식 (실물·시뮬 같음): t, shoulder_pan, ..., gripper[, cmd_<joint>]
- 실물 JointState는 인덱스가 아니라 name으로 찾아 ROBOT_JOINT_NAMES 순서로 맞춘다 (팀가이드 2.1).
- 실물 관절각의 0점·부호가 시뮬과 같다는 가정. 다르면 C가 변환한 뒤의 값을 기록해야 한다.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))

ROBOT_JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
STEP_S = 0.05            # 정책 주기 50 ms (FSM의 "Step당 변화량"은 이 간격 기준)
LABELS = ("open", "closed", "grasp", "pan", "roll", "tip", "step")


def load_cfg() -> dict:
    import yaml
    return yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


# ---------------------------------------------------------------- FK (시뮬 모델)
class SimFK:
    """시뮬 모델로 관절각 → 잡는 점(tip_xyz)·jaw 방향. 실물 policy_node의 FK와 같은 정의."""

    def __init__(self, cfg: dict) -> None:
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "pick_scene.xml"))
        self.d = mujoco.MjData(self.m)
        jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ROBOT_JOINT_NAMES]
        self.adr = self.m.jnt_qposadr[jid]
        self.body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.tip_site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "moving_fingertip")
        self.local = np.asarray(cfg["advanced"]["grasp_point_local_m"], dtype=np.float64)

    def _set(self, q) -> None:
        self.d.qpos[self.adr] = q
        self.mj.mj_kinematics(self.m, self.d)

    def tip(self, q) -> np.ndarray:
        self._set(q)
        rot = self.d.xmat[self.body].reshape(3, 3)
        return self.d.xpos[self.body] + rot @ self.local

    def jaw_dir_deg(self, q) -> float:
        """위에서 본 (잡는 점 → 움직이는 jaw 끝) 방향, base_link xy 기준 각도. 반시계 +."""
        p = self.tip(q)
        v = self.d.site_xpos[self.tip_site] - p
        return float(np.degrees(np.arctan2(v[1], v[0])))


# ---------------------------------------------------------------- 기록 (ROS 2)
def _ros_node(name: str):
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
    except ImportError:
        sys.exit("rclpy가 없습니다. ROS 2 환경(source install/setup.bash)에서 실행하세요.")
    rclpy.init()
    node = Node(name)
    latest: dict = {}

    def on_js(msg) -> None:
        pos = dict(zip(msg.name, msg.position))
        if all(n in pos for n in ROBOT_JOINT_NAMES):
            latest["q"] = np.asarray([pos[n] for n in ROBOT_JOINT_NAMES], dtype=np.float64)
            latest["t"] = time.monotonic()
        elif "warned" not in latest:
            latest["warned"] = True
            node.get_logger().warn(f"JointState 이름이 다름: {list(msg.name)} (기대: {ROBOT_JOINT_NAMES})")

    node.create_subscription(JointState, "/real/joint_states", on_js, 10)
    return rclpy, node, JointState, latest


def _out_path(out_dir: str, label: str) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{label}_{time.strftime('%H%M%S')}.csv"


def cmd_record(args) -> None:
    rclpy, node, _, latest = _ros_node("real_measure_record")
    path = _out_path(args.out, args.label)
    print(f"[{args.label}] {args.seconds:.0f}초 기록 → {path}  (Ctrl+C로 일찍 끝내도 저장됨)")
    print("  할 일:", GUIDE[args.label])
    t0 = None
    rows = []
    try:
        end = time.monotonic() + args.seconds
        last_t = None
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.01)
            if "q" in latest and latest["t"] != last_t:
                last_t = latest["t"]
                t0 = t0 if t0 is not None else last_t
                rows.append([last_t - t0, *latest["q"]])
    except KeyboardInterrupt:
        pass
    _write(path, rows, [])
    print(f"  {len(rows)}줄 저장. joint_states 주기 ≈ {_rate(rows):.1f} Hz")
    node.destroy_node()
    rclpy.shutdown()


def cmd_step(args) -> None:
    """관절 하나에 작은 계단 명령을 주고 응답을 기록 → 명령-측정 지연 (팀가이드 5.6)."""
    rclpy, node, JointState, latest = _ros_node("real_measure_step")
    pub = node.create_publisher(JointState, "/joint_targets", 10)
    j = ROBOT_JOINT_NAMES.index(args.joint)
    t_wait = time.monotonic() + 3.0
    while "q" not in latest and time.monotonic() < t_wait:
        rclpy.spin_once(node, timeout_sec=0.05)
    if "q" not in latest:
        sys.exit("/real/joint_states가 안 들어옵니다. arm_io가 떠 있는지 확인하세요.")
    q0 = latest["q"].copy()
    delta = float(np.clip(args.delta, -0.15, 0.15))     # 안전: 최대 0.15 rad (~8.6°)
    print(f"현재 관절각: {np.round(q0, 3)}")
    print(f"{args.joint}를 {q0[j]:+.3f} → {q0[j] + delta:+.3f} rad로 {args.repeats}번 왕복합니다 "
          f"(다른 관절은 현재 값 유지). 주변을 비우고 비상 정지를 준비하세요.")
    if input("진행할까요? [y/N] ").strip().lower() != "y":
        return
    path = _out_path(args.out, f"step_{args.joint}")
    rows, t0 = [], time.monotonic()
    target = q0.copy()

    def run(seconds: float) -> None:
        end = time.monotonic() + seconds
        next_pub = time.monotonic()
        while time.monotonic() < end:
            now = time.monotonic()
            if now >= next_pub:                       # 정책처럼 50 ms마다 목표 발행
                msg = JointState()
                msg.header.stamp = node.get_clock().now().to_msg()
                # 잴 관절 하나만 보냄 (arm_io는 나머지 목표 유지). 6개 다 보내면 다른 관절이 허용 범위
                # 밖일 때(예: 그리퍼 닫힘이 하한 밖) arm_io가 명령 전체를 거부함
                msg.name = [args.joint]
                msg.position = [float(target[j])]
                pub.publish(msg)
                next_pub += STEP_S
            rclpy.spin_once(node, timeout_sec=0.002)
            if "q" in latest:
                rows.append([time.monotonic() - t0, *latest["q"], target[j]])

    try:
        run(1.0)
        for _ in range(args.repeats):
            target[j] = q0[j] + delta
            run(args.hold)
            target[j] = q0[j]
            run(args.hold)
    except KeyboardInterrupt:
        print("중단 — 원래 각도로 되돌립니다")
        target[j] = q0[j]
        run(1.0)
    _write(path, rows, [f"cmd_{args.joint}"])
    print(f"{len(rows)}줄 저장 → {path}")
    node.destroy_node()
    rclpy.shutdown()


def _write(path: Path, rows, extra_cols) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", *ROBOT_JOINT_NAMES, *extra_cols])
        w.writerows(rows)


def _rate(rows) -> float:
    if len(rows) < 2:
        return 0.0
    return (len(rows) - 1) / max(1e-9, rows[-1][0] - rows[0][0])


GUIDE = {
    "open": "그리퍼를 완전히 연 채로 가만히 둔다",
    "closed": "큐브 없이 그리퍼를 완전히 닫은 채로 가만히 둔다",
    "grasp": "그리퍼를 연 상태에서 시작 → 기록 중에 큐브를 jaw 사이에 두고 닫기 명령 → 큐브에 막혀 멈춘 뒤 3초 이상 유지",
    "pan": "다른 관절은 두고 shoulder_pan만 천천히 + 방향으로 30° 정도 돌린다 (위에서 jaw 방향이 어느 쪽으로 도는지 눈으로 확인)",
    "roll": "다른 관절은 두고 wrist_roll만 천천히 + 방향으로 30° 정도 돌린다 (위에서 jaw 방향이 어느 쪽으로 도는지 눈으로 확인)",
    "tip": "큐브를 잡을 때처럼 손끝을 작업판 위 한 점에 두고 가만히 둔다 → 두 jaw 사이 중심의 실제 x, y, z를 자로 잰다",
}


# ---------------------------------------------------------------- 분석 (ROS 불필요)
def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    t = np.asarray(data["t"], dtype=np.float64)
    q = np.stack([np.asarray(data[n], dtype=np.float64) for n in ROBOT_JOINT_NAMES], axis=1)
    cmd_cols = [n for n in data.dtype.names if n.startswith("cmd_")]
    cmd = np.asarray(data[cmd_cols[0]], dtype=np.float64) if cmd_cols else None
    return t, q, cmd


def resample(t: np.ndarray, q: np.ndarray, dt: float = STEP_S) -> np.ndarray:
    """정책 주기(50 ms)로 다시 뽑기: FSM은 Step마다 관절각을 본다."""
    if len(t) < 2:
        return q
    ts = np.arange(t[0], t[-1], dt)
    return np.stack([np.interp(ts, t, q[:, k]) for k in range(q.shape[1])], axis=1)


def analyze_gripper(files: dict, cfg: dict, out: list[str]) -> dict:
    g = {}
    for label in ("open", "closed"):
        if label in files:
            _, q, _ = load_csv(files[label][-1])
            g[label] = float(np.median(q[:, 5]))
    open_rad = g.get("open", float(cfg["advanced"]["gripper"]["open_rad"]))
    closed_rad = g.get("closed", float(cfg["advanced"]["gripper"]["closed_rad"]))
    sug = {}
    out.append("### 그리퍼 각\n")
    out.append("| 항목 | 실측 | 현재 config |\n|---|---|---|")
    out.append(f"| 완전 열림 `open_rad` | {g.get('open', float('nan')):+.3f} | {cfg['advanced']['gripper']['open_rad']:+.3f} |")
    out.append(f"| 빈 상태 완전 닫힘 `closed_rad` | {g.get('closed', float('nan')):+.3f} | {cfg['advanced']['gripper']['closed_rad']:+.3f} |")
    if "open" in g:
        sug["advanced.gripper.open_rad"] = round(open_rad, 3)
    if "closed" in g:
        sug["advanced.gripper.closed_rad"] = round(closed_rad, 3)

    if "grasp" in files:
        t, q, _ = load_csv(files["grasp"][-1])
        gq = resample(t, q)[:, 5]
        dq = np.abs(np.diff(gq))
        moving = dq > 0.005
        # 마지막 1.5초 = 큐브에 막혀 멈춘 구간
        n_hold = max(5, int(1.5 / STEP_S))
        held = gq[-n_hold:]
        held_d = np.abs(np.diff(held))
        span = open_rad - closed_rad
        ratio = (held - closed_rad) / span
        r = float(np.median(ratio))
        close_speed = dq[moving]
        out.append(f"| 큐브를 잡고 멈춘 각 | {np.median(held):+.3f} (개도 {r:.2f}) | 시뮬 개도 ≈ 0.24 |")
        out.append("\n### 서보 멈춤 (Step = 50 ms)\n")
        out.append("| 항목 | 값 (rad/Step) |\n|---|---|")
        out.append(f"| 멈춘 뒤 Step당 변화 최대 | {held_d.max() if len(held_d) else float('nan'):.4f} |")
        if len(close_speed):
            out.append(f"| 닫히는 중 Step당 변화 (중앙값 / 최소) | {np.median(close_speed):.4f} / {close_speed.min():.4f} |")
        out.append(f"| 현재 `gripper_stall_rad` | {cfg['fsm']['gripper_stall_rad']:.4f} |")
        hi = float(np.median(close_speed)) if len(close_speed) else 0.05
        lo = float(held_d.max()) if len(held_d) else 0.0
        if lo < hi:
            stall = float(np.sqrt(max(lo, 1e-4) * hi))            # 두 값 사이 (기하 평균)
            sug["fsm.gripper_stall_rad"] = round(stall, 4)
            out.append(f"\n→ 멈춤({lo:.4f})과 닫힘({hi:.4f})이 구분됨. 제안 `gripper_stall_rad` = {stall:.4f}")
        else:
            out.append(f"\n→ ⚠ 멈춘 뒤에도 닫히는 속도만큼 움직임 ({lo:.4f} ≥ {hi:.4f}). 서보 멈춤으로 잡음을 판정할 수 없음 → A와 상의")
        sug["fsm.gripper_hold_min"] = round(max(0.02, float(ratio.min()) - 0.15), 2)
        sug["fsm.gripper_hold_max"] = round(min(0.85, float(ratio.max()) + 0.25), 2)
        out.append(f"→ 제안 개도 범위 `gripper_hold_min/max` = {sug['fsm.gripper_hold_min']} / {sug['fsm.gripper_hold_max']}"
                   f" (실측 {ratio.min():.2f}~{ratio.max():.2f}, 현재 {cfg['fsm']['gripper_hold_min']} / {cfg['fsm']['gripper_hold_max']})")
    return sug


def analyze_direction(files: dict, fk: SimFK, cfg: dict, out: list[str]) -> None:
    out.append("\n### 그리퍼 방향 부호 (위에서 본 jaw 방향, 반시계 +)\n")
    out.append("| 돌린 관절 | 관절 변화 | FK jaw 방향 변화 | FSM `jaw_yaw` 변화 | 실물에서 눈으로 본 방향과 같아야 함 |")
    out.append("|---|---|---|---|---|")
    from pickplace.fsm import jaw_yaw
    off = float(cfg["fsm"]["wrist_roll_yaw_offset_rad"])
    for label, j in (("pan", 0), ("roll", 4)):
        if label not in files:
            continue
        _, q, _ = load_csv(files[label][-1])
        a, b = q[0], q[-1]
        dj = float(np.degrees(b[j] - a[j]))
        dfk = (fk.jaw_dir_deg(b) - fk.jaw_dir_deg(a) + 180.0) % 360.0 - 180.0
        dfsm = float(np.degrees(jaw_yaw(b, off) - jaw_yaw(a, off)))
        turn = "반시계" if dfk > 0 else "시계"
        out.append(f"| {ROBOT_JOINT_NAMES[j]} | {dj:+.1f}° | {dfk:+.1f}° | {dfsm:+.1f}° | 위에서 보면 jaw가 **{turn}** 방향 |")
    out.append("\n→ 실물에서 눈으로 본 방향이 표와 반대면 그 관절의 부호가 시뮬과 반대 (C의 관절 변환에서 부호를 뒤집어야 함).")
    out.append("→ FK 변화와 FSM 변화의 부호가 다르면 `fsm.jaw_yaw` 식 문제 → A가 수정.")


def analyze_tip(files: dict, fk: SimFK, out: list[str]) -> None:
    if "tip" not in files:
        return
    _, q, _ = load_csv(files["tip"][-1])
    p = fk.tip(np.median(q, axis=0)) * 1000
    out.append("\n### 손끝(잡는 점) FK\n")
    out.append(f"FK 계산 위치 (base_link, mm): x {p[0]:.1f}, y {p[1]:.1f}, z {p[2]:.1f}")
    out.append("→ 자로 잰 두 jaw 사이 중심과 비교해서 차이를 기록. 10 mm 넘게 다르면 관절 0점이나 `grasp_point_local_m` 확인 필요.")


def analyze_step(files: dict, out: list[str]) -> dict:
    sug = {}
    paths = [p for k, v in files.items() if k.startswith("step") for p in v]
    if not paths:
        return sug
    out.append("\n### 명령 → 응답 지연 (계단 명령)\n")
    out.append("| 파일 | 관절 | 움직이기 시작 (ms) | 90% 도달 (ms) | 왕복 수 |\n|---|---|---|---|---|")
    starts = []
    for path in paths:
        t, q, cmd = load_csv(path)
        if cmd is None:
            continue
        j = int(np.argmax(np.ptp(q, axis=0)))           # 가장 크게 움직인 관절
        edges = np.where(np.abs(np.diff(cmd)) > 1e-6)[0] + 1
        s_list, r_list = [], []
        for e in edges:
            nxt = edges[edges > e]
            end = nxt[0] if len(nxt) else len(t)
            seg_t, seg_q = t[e:end] - t[e], q[e:end, j]
            step = cmd[e] - cmd[e - 1]
            prog = (seg_q - q[e - 1, j]) / step
            s = np.where(prog > 0.1)[0]
            r = np.where(prog > 0.9)[0]
            if len(s):
                s_list.append(seg_t[s[0]] * 1000)
            if len(r):
                r_list.append(seg_t[r[0]] * 1000)
        if s_list:
            starts += s_list
            out.append(f"| {path.name} | {ROBOT_JOINT_NAMES[j]} | {np.median(s_list):.0f} | "
                       f"{np.median(r_list) if r_list else float('nan'):.0f} | {len(edges)} |")
    if starts:
        st = float(np.median(starts))
        steps = st / (STEP_S * 1000)
        out.append(f"\n→ 움직이기 시작까지 중앙값 {st:.0f} ms ≈ {steps:.1f} Step. "
                   "시뮬 자체 응답(simlog의 step 파일)과의 차이만큼이 도메인 랜덤화 `action_delay_steps`가 덮어야 할 지연.")
    return sug


def cmd_analyze(args) -> None:
    cfg = load_cfg()
    files: dict[str, list[Path]] = {}
    for p in sorted(Path(args.dir).glob("*.csv")):
        files.setdefault(p.stem.rsplit("_", 1)[0], []).append(p)
    if not files:
        sys.exit(f"{args.dir}에 CSV가 없습니다")
    fk = SimFK(cfg)
    out = [f"## 실측 분석 ({args.dir})\n", f"파일: {', '.join(p.name for v in files.values() for p in v)}\n"]
    sug = analyze_gripper(files, cfg, out)
    analyze_direction(files, fk, cfg, out)
    analyze_tip(files, fk, out)
    sug.update(analyze_step(files, out))
    if sug:
        out.append("\n### config 제안값 (A가 확인 후 반영)\n")
        out.append("```")
        out += [f"{k}: {v}" for k, v in sug.items()]
        out.append("```")
    text = "\n".join(out)
    print(text)
    if args.md:
        Path(args.md).write_text(text + "\n", encoding="utf-8")
        print(f"\n→ {args.md}에 저장 (runs/real_measure.md에 붙여 넣기)")


# ---------------------------------------------------------------- 시뮬 로그 (검증용)
def cmd_simlog(args) -> None:
    """시뮬에서 같은 시나리오를 돌려 같은 형식의 CSV를 만든다 → analyze가 config 값을 되찾는지 확인."""
    import mujoco
    from pickplace.env import PickPlaceEnv
    from tests.scripted_policy import ScriptedPolicy
    env = PickPlaceEnv()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dt = env.model.opt.timestep
    qa = env._qpos_adr

    def q_now():
        return env.data.qpos[qa].copy()

    # grasp: 스크립트 정책으로 잡을 때까지 + 3초 유지 (Step마다 기록)
    env.reset(seed=0)
    pol = ScriptedPolicy(env)
    rows, t, held = [], 0.0, 0
    for _ in range(400):
        a = pol()
        obs, r, te, tr, info = env.step(a)
        t += STEP_S
        rows.append([t, *q_now()])
        if env._tracker.grasped:
            held += 1
            a_hold = np.array([0, 0, 0, 0, 1.0])
            for _ in range(int(3.0 / STEP_S)):
                env.step(a_hold)
                t += STEP_S
                rows.append([t, *q_now()])
            break
    # 닫기 직전 열린 구간부터 남김 (실물 기록 절차와 같게)
    _write(out / "grasp_sim.csv", rows[-int(6.0 / STEP_S):], [])

    # open / closed: 관절을 직접 목표로 두고 안정될 때까지
    for label, target in (("open", 0.80), ("closed", -0.175)):
        env.reset(seed=1)
        env.data.ctrl[env._act[5]] = target
        rows, t = [], 0.0
        for _ in range(int(2.0 / dt)):
            mujoco.mj_step(env.model, env.data)
            t += dt
            if int(round(t / dt)) % 5 == 0:
                rows.append([t, *q_now()])
        _write(out / f"{label}_sim.csv", rows, [])

    # pan / roll: 관절 하나만 +0.5 rad 천천히 (기구학만, 물리 없이)
    env.reset(seed=1)
    q0 = q_now()
    for label, j in (("pan", 0), ("roll", 4)):
        rows = []
        for k, s in enumerate(np.linspace(0.0, 0.5, 30)):
            q = q0.copy()
            q[j] += s
            rows.append([k * 0.1, *q])
        _write(out / f"{label}_sim.csv", rows, [])

    # tip: 리셋 자세 그대로
    _write(out / "tip_sim.csv", [[0.0, *q0], [0.1, *q0]], [])

    # step: wrist_roll에 ±0.1 rad 계단 명령 (50 ms마다 같은 목표 유지) → 시뮬 서보 자체 응답
    env.reset(seed=1)
    j = 4
    base = env.data.ctrl[env._act].copy()
    rows, t = [], 0.0
    cmd = float(base[j])
    for phase in range(6):
        cmd = float(base[j]) + (0.1 if phase % 2 == 1 else 0.0)
        env.data.ctrl[env._act[j]] = cmd
        for _ in range(int(0.6 / dt)):
            mujoco.mj_step(env.model, env.data)
            t += dt
            rows.append([t, *q_now(), cmd])
    _write(out / "step_wrist_roll_sim.csv", rows[::2], ["cmd_wrist_roll"])
    print(f"시뮬 로그 저장 → {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="/real/joint_states 기록 (ROS 2)")
    r.add_argument("--label", required=True, choices=[k for k in GUIDE])
    r.add_argument("--seconds", type=float, default=10.0)
    r.add_argument("--out", default=str(ROOT / "runs" / "real_logs"))
    s = sub.add_parser("step", help="관절 하나에 계단 명령 → 지연 측정 (ROS 2, 로봇이 움직임)")
    s.add_argument("--joint", default="wrist_roll", choices=ROBOT_JOINT_NAMES[:5])
    s.add_argument("--delta", type=float, default=0.1, help="rad, 최대 ±0.15")
    s.add_argument("--hold", type=float, default=1.0, help="계단마다 유지 시간 s")
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--out", default=str(ROOT / "runs" / "real_logs"))
    a = sub.add_parser("analyze", help="기록한 CSV 분석 (ROS 불필요)")
    a.add_argument("dir")
    a.add_argument("--md", help="결과를 이 마크다운 파일로도 저장")
    g = sub.add_parser("simlog", help="시뮬에서 같은 형식 로그 생성 (분석 검증용)")
    g.add_argument("out")
    args = ap.parse_args()
    {"record": cmd_record, "step": cmd_step, "analyze": cmd_analyze, "simlog": cmd_simlog}[args.cmd](args)


if __name__ == "__main__":
    main()
