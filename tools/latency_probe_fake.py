"""latency_probe.py를 가짜 ROS(fake_ros_check.World)로 점검: 넣은 지연을 제대로 재는지 (담당 A).

  python tools/latency_probe_fake.py 0.15     # 서보 지연 150 ms 세계 → 추천 action_delay_steps [2, 4]
"""
import sys, builtins, time as _time
from pathlib import Path
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import fake_ros_check as F
from pickplace.env import PickPlaceEnv
import latency_probe as L
delay = float(sys.argv[1]) if len(sys.argv) > 1 else 0.150
robot = PickPlaceEnv(domain_rand=True)
w = F.World(robot, 0, delay_s=delay)
F.install_fake_ros(w)
# 가짜 Node의 publisher가 /joint_targets 구독자에게도 돌려주게 (ROS 전달 지연 확인용, 2 ms)
Node = sys.modules["rclpy.node"].Node
orig = Node.create_publisher
def cp(self, typ, topic, qos):
    p = orig(self, typ, topic, qos); f = p.publish
    def pub(msg): f(msg); w._emit(topic, msg, w.t + 0.002)
    p.publish = pub; return p
Node.create_publisher = cp
L.time = F._NS(monotonic=lambda: w.t, time=lambda: w.t, strftime=lambda f: _time.strftime(f) + "_fake")
builtins.input = lambda prompt="": (print(prompt + "y"), "y")[1]
sys.argv = ["latency_probe.py", "--live", "--passive-s", "3", "--out", str(ROOT / "runs" / "real_sim" / "latency_fake")]
L.main()
