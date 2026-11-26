"""reward_fsm 검증: 스크립트 궤적으로 단계별 Step 수·밀집 보상 합·보너스를 표로 본다.

    python -m tests.check_reward_fsm

확인할 것 (팀가이드 4.2 설계 원칙)
1. S0~S4 밀집 항이 0 이하인지
2. 성공 에피소드의 총 보상이 "아무것도 안 하고 버틴" 에피소드보다 훨씬 큰지
3. 놓쳤다가 다시 들어 올려도 단계 보너스를 다시 받지 않는지
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from pickplace.env import PickPlaceEnv
from pickplace.fsm import Stage
from pickplace.reward_fsm import compute_reward
from tests.scripted_policy import ScriptedPolicy, in_goal


class StandInJudge:
    """B의 success.py가 오기 전까지 쓰는 3.3 조건의 간단한 대역 (테스트 전용)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.h = float(cfg["task"]["object"]["half_size_m"])
        self.hold_steps = int(cfg["advanced"]["hold_steps"])
        self.env = None
        self.reset()

    def reset(self):
        self.lifted_flag = False
        self.hold_count = 0

    def update(self, truth):
        bottom = truth["cube_xyz"][2] - self.h - truth["surface_z"]
        both = truth["left_jaw_contact"] and truth["right_jaw_contact"]
        self.lifted_flag |= both and bottom >= 0.010
        released = (not truth["any_gripper_contact"]) and truth["grip_open"] >= 0.9
        resting = abs(bottom) < 0.002 and np.linalg.norm(truth["cube_lin_vel"]) < 0.01
        ok = self.lifted_flag and released and resting and in_goal(self.env)
        self.hold_count = self.hold_count + 1 if ok else 0
        return self.hold_count >= self.hold_steps


def make_env(config_path=None) -> PickPlaceEnv:
    env = PickPlaceEnv(config_path=config_path, reward_function=compute_reward,
                       success_judge_cls=StandInJudge)
    env._judge.env = env
    return env


def episode(env, policy_fn, seed):
    env.reset(seed=seed)
    per_stage = defaultdict(lambda: [0, 0.0])
    totals = defaultdict(float)
    ret = 0.0
    while True:
        obs, r, term, trunc, info = env.step(policy_fn())
        st = info["stage"]
        per_stage[st][0] += 1
        per_stage[st][1] += info["r_dense"]
        for k, v in info.items():
            if k.startswith("r_") and k != "r_total":
                totals[k] += v
        ret += r
        if term or trunc:
            return ret, per_stage, totals, info


def main():
    env = make_env()
    print("== 스크립트 궤적 (seed 0~4) ==")
    for seed in range(5):
        env.reset(seed=seed)
        policy = ScriptedPolicy(env)
        ret, per_stage, totals, info = episode(env, policy, seed)
        stages = "  ".join(f"{Stage(s).name[:5]}:{n}st/{d:+.1f}" for s, (n, d) in sorted(per_stage.items()))
        print(f"seed {seed}: return={ret:+7.1f} success={info['success']} steps={info['sim_time']/0.05:.0f} | {stages}")
        print(f"         terms: " + ", ".join(f"{k}={v:+.1f}" for k, v in sorted(totals.items())))

    print("== 가만히 있기 (action 0) ==")
    ret, per_stage, totals, info = episode(env, lambda: np.zeros(5, np.float32), 0)
    print(f"return={ret:+.1f} max_stage={info['max_stage']} reason={info['failure_reason']}")

    print("== 밀집 항 부호 검사 (무작위 행동 3 에피소드) ==")
    rng = np.random.default_rng(0)
    worst = defaultdict(lambda: -np.inf)
    for seed in range(3):
        env.reset(seed=seed)
        while True:
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 5).astype(np.float32))
            worst[info["stage"]] = max(worst[info["stage"]], info["r_dense"])
            if term or trunc:
                break
    for s, v in sorted(worst.items()):
        ok = v <= 0.0 or s == Stage.HOLD
        print(f"  {Stage(s).name}: max r_dense={v:+.3f} {'OK' if ok else 'VIOLATION'}")
        assert ok


if __name__ == "__main__":
    main()
