"""real_policy.py run(실물 ROS 경로)을 ROS 없이 끝까지 돌려 보는 점검 (담당 A).

rclpy·메시지 모듈을 가짜로 바꿔 끼우고, 뒤에서 시뮬 로봇이 실물처럼 토픽을 주고받는다.
cmd_run 코드(대기 → 시작 자세 이동 → y/N → 50 ms 주기 루프 → 기록)를 **고치지 않고 그대로** 실행한다.
시계도 가상(time.monotonic 대체)이라 빠르게 끝난다.

  실물처럼 넣는 것: 명령 150 ms 지연, /real/joint_states 48 ms마다(그리퍼 +0.256), 정상상태 오차 ±0.009 rad,
                    /cube/pose 30 Hz·100 ms 늦음·편향 3~4 mm·노이즈 1 mm·5% 빠짐, 시작 자세는 home이 아님

사용
  python tools/fake_ros_check.py --policy <zip> --config <config.yaml> --seeds 0 1 2
  python tools/fake_ros_check.py --scripted --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import builtins
import sys
import time as _time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from pickplace.env import GRIPPER, ROBOT_JOINT_NAMES, PickPlaceEnv  # noqa: E402


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ---------------------------------------------------------------- 가짜 메시지
class JointState:
    def __init__(self):
        self.header = _NS(stamp=None)
        self.name, self.position = [], []


class PoseStamped:
    def __init__(self):
        self.header = _NS(stamp=None, frame_id="base_link")
        self.pose = _NS(position=_NS(x=0.0, y=0.0, z=0.0), orientation=_NS(x=0.0, y=0.0, z=0.0, w=1.0))


class Bool:
    def __init__(self, data=False):
        self.data = data


# ---------------------------------------------------------------- 시뮬 세계 (실물 흉내)
class World:
    def __init__(self, robot: PickPlaceEnv, seed: int, delay_s=0.150, js_period=0.048, sag=0.009,
                 grip_offset=0.256, bias_mm=(3.0, 4.0), cam_noise_mm=1.0, cam_lat=0.100, cam_period=1 / 30,
                 dropout=0.05):
        from tests.check_reward_fsm import StandInJudge
        import mujoco
        self.mj = mujoco
        self.r = robot
        self.t = 0.0
        self.rng = np.random.default_rng(20_000 + seed)
        robot.reset(seed=seed)
        # 실물은 home이 아닌 접힌 자세에서 시작 → --go-home 경로까지 시험
        q0 = robot.data.qpos[robot._qpos_adr].copy()
        q0[:4] = np.asarray(robot.cfg["task"]["robot"]["initial_qpos"], dtype=np.float64)[:4]
        robot.data.qpos[robot._qpos_adr] = q0
        robot.data.qvel[:] = 0.0
        robot.data.ctrl[robot._act] = q0
        mujoco.mj_forward(robot.model, robot.data)
        self.judge = StandInJudge(robot.cfg)
        self.judge.env = robot
        self.judge.reset()
        self.success_t = None
        self.delay_s, self.js_period, self.off = delay_s, js_period, grip_offset
        self.cam_noise, self.cam_lat, self.cam_period, self.dropout = cam_noise_mm / 1000, cam_lat, cam_period, dropout
        self.sag = np.zeros(6)
        self.sag[1:3] = self.rng.choice([-1.0, 1.0], 2) * sag
        ang = self.rng.uniform(0, 2 * np.pi)
        self.bias = self.rng.uniform(*bias_mm) / 1000 * np.array([np.cos(ang), np.sin(ang)])
        self.g_lo, self.g_hi = robot._jnt_range[GRIPPER]
        self.pending_cmd = []          # (적용 시각, ctrl)
        self.pending_msg = []          # (전달 시각, topic, msg)
        self.next_js = self.rng.uniform(0, js_period)
        self.next_cam = self.rng.uniform(0, cam_period)
        self.next_judge = 0.05
        self.subs = {}
        self.n_cmd = 0

    def command(self, positions) -> None:
        cmd = np.asarray(positions, dtype=np.float64).copy()
        cmd[GRIPPER] = np.clip(cmd[GRIPPER] - self.off, self.g_lo, self.g_hi)
        self.pending_cmd.append((self.t + self.delay_s, cmd + self.sag))
        self.n_cmd += 1

    def _emit(self, topic, msg, at) -> None:
        self.pending_msg.append((at, topic, msg))

    def advance(self, dt: float) -> None:
        r = self.r
        end = self.t + dt
        h = r.model.opt.timestep
        while self.t + h <= end + 1e-9:
            while self.pending_cmd and self.pending_cmd[0][0] <= self.t:
                r.data.ctrl[r._act] = self.pending_cmd.pop(0)[1]
            self.mj.mj_step(r.model, r.data)
            self.t += h
            if self.t >= self.next_js:
                q = r.data.qpos[r._qpos_adr].copy()
                q[GRIPPER] += self.off
                m = JointState()
                m.name, m.position = list(ROBOT_JOINT_NAMES), [float(v) for v in q]
                self._emit("/real/joint_states", m, self.t + 0.002)
                self.next_js += self.js_period + self.rng.uniform(-0.003, 0.003)
            if self.t >= self.next_cam:
                self.next_cam += self.cam_period
                seen = self.rng.random() >= self.dropout
                if seen:
                    c = r.cube_position()
                    xy = c[:2] + self.bias + self.rng.normal(0, self.cam_noise, 2)
                    yaw = r.cube_yaw() + np.radians(self.rng.normal(0, 2.0))
                    m = PoseStamped()
                    m.pose.position.x, m.pose.position.y, m.pose.position.z = float(xy[0]), float(xy[1]), float(c[2])
                    m.pose.orientation.z, m.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
                    self._emit("/cube/pose", m, self.t + self.cam_lat)
                self._emit("/cube/detected", Bool(seen), self.t + self.cam_lat)
            if self.t >= self.next_judge:
                self.next_judge += 0.05
                self.mj.mj_forward(r.model, r.data)
                if self.judge.update(r._truth()) and self.success_t is None:
                    self.success_t = self.t
        self.t = max(self.t, end)
        due = [x for x in self.pending_msg if x[0] <= self.t]
        self.pending_msg = [x for x in self.pending_msg if x[0] > self.t]
        for _, topic, msg in sorted(due, key=lambda x: x[0]):
            for cb in self.subs.get(topic, []):
                cb(msg)


def install_fake_ros(world: World) -> None:
    class Node:
        def __init__(self, name):
            self.name = name
            self.warns = 0

        def create_subscription(self, typ, topic, cb, qos):
            world.subs.setdefault(topic, []).append(cb)

        def create_publisher(self, typ, topic, qos):
            assert topic == "/joint_targets", topic
            return _NS(publish=lambda msg: world.command(
                [dict(zip(msg.name, msg.position))[n] for n in ROBOT_JOINT_NAMES]))

        def get_clock(self):
            return _NS(now=lambda: _NS(to_msg=lambda: None))

        def get_logger(self):
            def warn(s):
                self.warns += 1
                if self.warns <= 3:
                    print("  [ROS warn]", s)
            return _NS(warn=warn)

        def destroy_node(self):
            pass

    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda: None
    rclpy.shutdown = lambda: None
    rclpy.spin_once = lambda node, timeout_sec=0.0: world.advance(max(timeout_sec, 0.002))
    node_mod = types.ModuleType("rclpy.node")
    node_mod.Node = Node
    rclpy.node = node_mod
    sys.modules.update({"rclpy": rclpy, "rclpy.node": node_mod})
    for mod, cls in (("geometry_msgs", PoseStamped), ("sensor_msgs", JointState), ("std_msgs", Bool)):
        pkg, sub = types.ModuleType(mod), types.ModuleType(mod + ".msg")
        setattr(sub, cls.__name__, cls)
        pkg.msg = sub
        sys.modules.update({mod: pkg, mod + ".msg": sub})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=str(ROOT / "runs" / "real_sim" / "fake_ros_logs"))
    a = ap.parse_args()

    import real_policy
    robot = PickPlaceEnv(config_path=a.config, domain_rand=True)
    builtins.input = lambda prompt="": (print(prompt + "y"), "y")[1]
    ok = 0
    for seed in a.seeds:
        world = World(robot, seed)
        install_fake_ros(world)
        real_policy.time = _NS(monotonic=lambda: world.t, strftime=lambda f: _time.strftime(f) + f"_s{seed}")
        argv = ["run", "--live", "--go-home", "--out", a.out] + (["--config", a.config] if a.config else [])
        argv += ["--scripted"] if a.scripted else ["--policy", a.policy]
        print(f"===== seed {seed} =====", flush=True)
        sys.argv = ["real_policy.py"] + argv
        real_policy.main()
        good = world.success_t is not None
        ok += good
        print(f"→ seed {seed}: {'성공' if good else '실패'}"
              f"{f' ({world.success_t:.1f}초, 시작 자세 이동 포함)' if good else ''}, 명령 {world.n_cmd}개", flush=True)
    print(f"\n가짜 ROS 전체 경로: {ok}/{len(a.seeds)} 성공")


if __name__ == "__main__":
    main()
