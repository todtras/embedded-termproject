"""실물 조건을 흉내 낸 시뮬 시험 (담당 A, 12/9 실물 시험 전 점검용).

tools/real_policy.py의 PolicyController(실물에서 쓰는 그 코드)를 그대로 쓰고, 시뮬 로봇 쪽에
12/2 실측에서 나온 차이를 넣는다. 실물에서 실패할 원인을 미리 걸러내는 게 목적.

  서보 지연        명령이 3 Step(150 ms) 늦게 적용               --delay 3
  관절 상태 갱신   /real/joint_states가 48 ms마다 한 번 바뀜      --js-period 0.048
  정상상태 오차    어깨·팔꿈치가 명령보다 ±0.009 rad 모자람      --sag 0.009
  그리퍼 0점      실물 각 = 시뮬 각 + 0.256 (실물 명령 열림 1.056 / 닫힘 0.00)   --grip-offset 0.256
  카메라           보정 편향 3~4 mm(에피소드마다 방향 랜덤) + 매 프레임 1 mm 노이즈 + yaw 2°
                   + 100 ms 늦은 pose + 5% 미검출                  --bias-mm 3 4 --cam-lat 2 ...
  큐브 마찰·질량   config의 domain_rand 범위로 랜덤               --no-phys-dr 로 끔
  드라이버(arm_io) 받은 목표를 30 Hz로, 관절 속도 상한(rad/s)까지만 따라감   --drv-vel 0.35 ... (6개)
  서보 가속도      서보 내부 속도 프로파일 (STS 가속도 레지스터 30 ≈ 4.6 rad/s²)   --servo-acc 4.6

사용
  python tools/real_sim.py --policy <zip 경로> --config <학습 폴더 config.yaml>
  python tools/real_sim.py --scripted                 # 규칙 기반 대비책 (정책 없이)
  python tools/real_sim.py --policy <zip> --ideal     # 차이 전부 끔 = real_policy sim과 같아야 함
  python tools/real_sim.py --policy <zip> --sweep     # 요인별로 하나씩만 켜서 무엇이 성공률을 깎는지
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from pickplace.env import GRIPPER, PickPlaceEnv  # noqa: E402
from pickplace.fsm import Stage  # noqa: E402
from real_policy import PolicyController  # noqa: E402
from scripted_controller import ScriptedController  # noqa: E402

DEFAULT_SEEDS = list(range(10)) + list(range(100, 120))
REAL = dict(delay=3, js_period=0.048, sag=0.009, grip_offset=0.256, bias_mm=(3.0, 4.0),
            cam_noise_mm=1.0, yaw_noise_deg=2.0, cam_lat=2, dropout=0.05, phys_dr=True)
# 12/3 arm_io 동작. OLD = 12/2 측정 때 설정, NEW = 12/3 수정 후 (joints.yaml)
DRV_OLD = dict(drv_vel=(0.35, 0.35, 0.35, 0.45, 0.55, 0.60), drv_hz=30.0, servo_acc=4.6)
DRV_NEW = dict(drv_vel=(2.0, 2.0, 2.0, 2.5, 3.0, 3.0), drv_hz=30.0, servo_acc=15.3)
DRV_OFF = dict(drv_vel=None, drv_hz=30.0, servo_acc=None)
SERVO_SPEED = 3000 * 2 * np.pi / 4096       # write_speed 3000 step/s ≈ 4.6 rad/s
REAL.update(DRV_OFF)
IDEAL = dict(delay=0, js_period=0.0, sag=0.0, grip_offset=0.0, bias_mm=(0.0, 0.0),
             cam_noise_mm=0.0, yaw_noise_deg=0.0, cam_lat=0, dropout=0.0, phys_dr=False, **DRV_OFF)


# ====================================================================== 실물 흉내 시뮬
def run_episode(ctl: PolicyController, robot: PickPlaceEnv, seed: int, p: dict) -> dict:
    import mujoco
    from tests.check_reward_fsm import StandInJudge
    robot.reset(seed=seed)
    rng = np.random.default_rng(10_000 + seed)
    judge = StandInJudge(robot.cfg)
    judge.env = robot
    judge.reset()

    off = float(p["grip_offset"])
    ctl.grip_offset = off
    ctl.grip_open_cmd = robot._open_rad + off            # 실물 명령 단위 (0.80 + 0.256 = 1.056)
    ctl.grip_closed_cmd = 0.0 if off else robot._closed_rad
    g_lo, g_hi = robot._jnt_range[GRIPPER]

    sag = np.zeros(6)
    sag[1:3] = rng.choice([-1.0, 1.0], 2) * float(p["sag"])
    ang = rng.uniform(0, 2 * np.pi)
    bias = rng.uniform(*p["bias_mm"]) / 1000.0 * np.array([np.cos(ang), np.sin(ang)])

    def read_q() -> np.ndarray:
        q = robot.data.qpos[robot._qpos_adr].copy()
        q[GRIPPER] += off                                 # 실물 단위로 보고
        return q

    def camera():
        if rng.random() < p["dropout"]:
            return None
        c = robot.cube_position()
        xy = c[:2] + bias + rng.normal(0, p["cam_noise_mm"] / 1000.0, 2)
        return xy, robot.cube_yaw() + np.radians(rng.normal(0, p["yaw_noise_deg"]))

    q_js = read_q()
    dt = robot.model.opt.timestep
    t, next_js = 0.0, rng.uniform(0, max(p["js_period"], 1e-9))
    ctl.reset(q_js)
    delay = int(p["delay"])
    queue = [robot.data.ctrl[robot._act].copy()] * (delay + 1)
    cams = [camera()] * (int(p["cam_lat"]) + 1)
    driver = p.get("drv_vel") is not None
    if driver:
        vel = np.asarray(p["drv_vel"], dtype=np.float64)
        drv_dt = 1.0 / float(p["drv_hz"])
        next_drv = rng.uniform(0, drv_dt)
        drv = servo = queue[0].copy()
        sv = np.zeros(6)
        acc = None if p.get("servo_acc") is None else float(p["servo_acc"])
    stage, success, steps = 0, False, 0
    for steps in range(1, robot._max_steps + 1):
        if p["js_period"] <= 0:
            q_js = read_q()
        cam = cams[0]
        out = ctl.step(q_js, *(cam if cam is not None else (None, None)))
        stage = max(stage, out["stage"])
        cmd = out["command"].copy()
        cmd[GRIPPER] = np.clip(cmd[GRIPPER] - off, g_lo, g_hi)   # 실물 명령 → 시뮬 각
        queue = (queue + [cmd])[-(delay + 1):]
        if not driver:
            robot.data.ctrl[robot._act] = queue[0] + sag
        for _ in range(robot._frame_skip):
            if driver:
                if t >= next_drv:                          # arm_io 제어 주기: 속도 상한만큼 목표에 접근
                    next_drv += drv_dt
                    drv = drv + np.clip(queue[0] - drv, -vel * drv_dt, vel * drv_dt)
                if acc is None:
                    servo = drv
                else:                                      # 서보 내부: 가속도·속도 제한 프로파일
                    err = drv - servo
                    v_stop = np.sqrt(2 * acc * np.abs(err)) * np.sign(err)   # 멈출 수 있는 최대 속도
                    v_des = np.clip(v_stop, -SERVO_SPEED, SERVO_SPEED)
                    sv = sv + np.clip(v_des - sv, -acc * dt, acc * dt)
                    servo = servo + sv * dt
                robot.data.ctrl[robot._act] = servo + sag
            mujoco.mj_step(robot.model, robot.data)
            t += dt
            if p["js_period"] > 0 and t >= next_js:       # 48 ms마다 관절 상태 갱신 (±3 ms)
                q_js = read_q()
                next_js += p["js_period"] + rng.uniform(-0.003, 0.003)
        mujoco.mj_forward(robot.model, robot.data)
        cams = (cams + [camera()])[-(int(p["cam_lat"]) + 1):]
        if judge.update(robot._truth()):
            success = True
            break
    return {"seed": seed, "success": success, "max_stage": Stage(stage).name, "steps": steps,
            "phase": getattr(ctl, "phase", "")}


def evaluate(ctl, robot, seeds, p, verbose=False) -> dict:
    res = []
    for s in seeds:
        r = run_episode(ctl, robot, s, p)
        res.append(r)
        if verbose:
            print(f"  seed {s:3d}: {'성공' if r['success'] else '실패'}  최고 {r['max_stage']:<9} {r['phase']}",
                  flush=True)
    n = sum(r["success"] for r in res)
    stages = {}
    for r in res:
        stages[r["max_stage"]] = stages.get(r["max_stage"], 0) + 1
    return {"success": n, "n": len(seeds), "stages": stages, "episodes": res}


SWEEP = [("이상적(차이 없음)", {}),
         ("서보 지연 3", {"delay": 3}),
         ("관절상태 20 Hz", {"js_period": 0.048}),
         ("정상상태 오차", {"sag": 0.009}),
         ("그리퍼 0점", {"grip_offset": 0.256}),
         ("카메라 편향·노이즈·늦음·미검출", {"bias_mm": (3.0, 4.0), "cam_noise_mm": 1.0, "yaw_noise_deg": 2.0,
                                         "cam_lat": 2, "dropout": 0.05}),
         ("큐브 마찰·질량", {"phys_dr": True}),
         ("실물 전부", None)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", help="policy zip 경로 (.zip 포함/제외 둘 다 됨)")
    ap.add_argument("--scripted", action="store_true", help="규칙 기반 대비책")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=DEFAULT_SEEDS)
    ap.add_argument("--ideal", action="store_true", help="실물 차이 전부 끔")
    ap.add_argument("--sweep", action="store_true", help="요인별로 하나씩")
    ap.add_argument("--delay", type=int)
    ap.add_argument("--js-period", type=float)
    ap.add_argument("--sag", type=float)
    ap.add_argument("--grip-offset", type=float)
    ap.add_argument("--bias-mm", type=float, nargs=2)
    ap.add_argument("--cam-noise-mm", type=float)
    ap.add_argument("--cam-lat", type=int)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--driver", choices=["off", "old", "new"], help="arm_io 동작: old = 12/2 설정, new = 12/3 수정 후")
    ap.add_argument("--drv-vel", type=float, nargs=6, help="관절 속도 상한 (rad/s) 6개")
    ap.add_argument("--servo-acc", type=float, help="서보 가속도 (rad/s², 0 = 제한 없음)")
    ap.add_argument("--close-steps", type=int, default=16, help="규칙 기반: 그리퍼 닫고/열고 기다리는 Step")
    ap.add_argument("--i-gain", type=float, default=0.1, help="규칙 기반: 정상상태 오차 보정 이득 (0 = 끔)")
    ap.add_argument("--json", help="결과 저장 경로")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if not (a.policy or a.scripted):
        ap.error("--policy 또는 --scripted")

    p = dict(IDEAL if a.ideal else REAL)
    for k in ("delay", "js_period", "sag", "grip_offset", "cam_noise_mm", "cam_lat", "dropout"):
        if getattr(a, k) is not None:
            p[k] = getattr(a, k)
    if a.bias_mm is not None:
        p["bias_mm"] = tuple(a.bias_mm)
    if a.driver:
        p.update({"off": DRV_OFF, "old": DRV_OLD, "new": DRV_NEW}[a.driver])
    if a.drv_vel is not None:
        p["drv_vel"] = tuple(a.drv_vel)
    if a.servo_acc is not None:
        p["servo_acc"] = a.servo_acc or None

    if a.scripted:
        ctl = ScriptedController(a.config, close_steps=a.close_steps, i_gain=a.i_gain)
        name = f"규칙 기반 (close_steps {a.close_steps}, i_gain {a.i_gain})"
    else:
        ctl = PolicyController(a.policy, a.config)
        name = a.policy
    print(f"대상: {name}\nconfig: {a.config or '저장소 config.yaml'}", flush=True)

    robots = {}

    def robot_for(phys):
        if phys not in robots:
            robots[phys] = PickPlaceEnv(config_path=a.config, domain_rand=phys)
        return robots[phys]

    out = {"target": name, "config": a.config, "seeds": a.seeds, "results": []}
    t0 = time.time()
    cases = SWEEP if a.sweep else [("설정대로", None)]
    for label, delta in cases:
        pp = dict(p) if delta is None else {**IDEAL, **delta}
        r = evaluate(ctl, robot_for(bool(pp["phys_dr"])), a.seeds, pp, a.verbose)
        print(f"{label:<28} {r['success']:2d}/{r['n']}  최고 단계 {r['stages']}", flush=True)
        out["results"].append({"label": label, "params": {k: v for k, v in pp.items()}, **r})
    print(f"({time.time() - t0:.0f}초)")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
