"""SAC + reward_fsm 짧은 학습으로 "보상이 학습 신호가 되는지"만 확인 (A 확인용, B의 train.py와 별개).

    python -m tests.sac_sanity --steps 30000 --out runs/sanity_fsm

5000 Step마다 최근 에피소드의 단계별 도달률(max_stage >= k 비율)과 평균 return을 출력한다.
학습이 되면 APPROACH→GRASP 도달률부터 올라가야 한다.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.type_aliases import ReplayBufferSamples

from pickplace.fsm import NUM_STAGES, Stage
from tests.check_reward_fsm import make_env


class StageRateCallback(BaseCallback):
    def __init__(self, every: int, log_path: Path) -> None:
        super().__init__()
        self.every = every
        self.max_stages: deque = deque(maxlen=50)
        self.returns: deque = deque(maxlen=50)
        self.successes: deque = deque(maxlen=50)
        self.cur_successes: deque = deque(maxlen=50)   # 커리큘럼(중간 시작) 에피소드 성공률
        self.ret = 0.0
        self.t0 = time.time()
        self.log_path = log_path
        log_path.write_text("step,episodes,return," + ",".join(f"reach_{s.name}" for s in Stage) + ",success,steps_per_s,cur_success\n",
                            encoding="utf-8")
        self.episodes = 0

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        self.ret += float(self.locals["rewards"][0])
        if self.locals["dones"][0] and info.get("curriculum_stage", -1) >= 0:
            self.cur_successes.append(info["success"])
            self.ret = 0.0
        elif self.locals["dones"][0]:              # 도달률·return은 처음부터 시작한 에피소드만
            self.max_stages.append(info["max_stage"])
            self.returns.append(self.ret)
            self.successes.append(info["success"])
            self.ret = 0.0
            self.episodes += 1
        if self.num_timesteps % self.every == 0 and self.max_stages:
            ms = np.array(self.max_stages)
            reach = [float(np.mean(ms >= k)) for k in range(NUM_STAGES)]
            sps = self.num_timesteps / (time.time() - self.t0)
            cur = float(np.mean(self.cur_successes)) if self.cur_successes else float("nan")
            print(f"[{self.num_timesteps:>7}] ep={self.episodes:4d} return={np.mean(self.returns):+8.1f} "
                  + " ".join(f"{Stage(k).name[:4]}={r:.2f}" for k, r in enumerate(reach))
                  + f" success={np.mean(self.successes):.2f} cur_success={cur:.2f} {sps:.0f} st/s", flush=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(f"{self.num_timesteps},{self.episodes},{np.mean(self.returns):.2f},"
                        + ",".join(f"{r:.3f}" for r in reach) + f",{np.mean(self.successes):.3f},{sps:.1f},{cur:.3f}\n")
        return True


def apply_overrides(cfg: dict, items: list[str]) -> None:
    """--set reward_fsm.stage_bonus=20 처럼 점 경로로 config 값을 바꾼다."""
    for item in items:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for name in parents:
            node = node[name]
        node[leaf] = yaml.safe_load(value)


def evaluate(model, env, seeds=range(10)) -> dict:
    """결정적 정책으로 seed 0~9 평가 (팀가이드 평가 Seed와 같음)."""
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        ret, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            ret += r
            done = term or trunc
        rows.append({"seed": seed, "return": ret, "max_stage": info["max_stage"],
                     "success": bool(info["success"]), "drops": info["drops"],
                     "failure_reason": info["failure_reason"]})
    ms = np.array([r["max_stage"] for r in rows])
    return {"success": int(sum(r["success"] for r in rows)), "episodes": len(rows),
            "reach": {Stage(k).name: float(np.mean(ms >= k)) for k in range(NUM_STAGES)},
            "mean_return": float(np.mean([r["return"] for r in rows])), "rows": rows}


class DemoMixReplayBuffer(ReplayBuffer):
    """시연을 따로 보관하고 매 배치의 demo_ratio만큼 시연에서 뽑는 replay buffer.

    3차 학습에서 시연이 큰 버퍼에 묻혀 효과가 사라짐 → 비율을 고정한다.
    """

    demo_ratio = 0.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.demo = ReplayBuffer(200_000, self.observation_space, self.action_space, device=self.device,
                                 n_envs=1, handle_timeout_termination=True)

    def sample(self, batch_size: int, env=None) -> ReplayBufferSamples:
        n_demo = int(round(batch_size * self.demo_ratio)) if self.demo.size() else 0
        if self.size() == 0:
            n_demo = batch_size
        if n_demo == 0:
            return super().sample(batch_size, env)
        demo = self.demo.sample(n_demo, env)
        if n_demo == batch_size:
            return demo
        own = super().sample(batch_size - n_demo, env)
        return ReplayBufferSamples(*(th_cat(a, b) for a, b in zip(own, demo)))


def th_cat(a, b):
    if a is None or b is None:          # 선택 필드(예: discounts)는 None일 수 있음
        return None
    return torch.cat([a, b], dim=0)


def add_demos(model, env, episodes: int, noise: float, seed0: int = 1000) -> dict:
    """스크립트 궤적(tests.scripted_policy)으로 에피소드를 만들어 replay buffer에 넣는다.

    탐색 문제(정확한 위치에서 닫고 버텨야 처음 보상이 바뀜)를 시연으로 풀어 준다.
    절반은 깨끗한 궤적, 절반은 위치·roll 행동에 가우시안 노이즈를 넣어 다양하게. 평가 seed(0~9)와 겹치지 않게 1000번대.
    성공한 에피소드만 넣는다.
    """
    from tests.scripted_policy import ScriptedPolicy
    rng = np.random.default_rng(seed0)
    kept = transitions = 0
    for k in range(episodes):
        obs, _ = env.reset(seed=seed0 + k)
        policy = ScriptedPolicy(env)
        sigma = noise if k % 2 else 0.0
        episode = []
        while True:
            action = policy()
            if sigma > 0:
                action = action.copy()
                action[:4] = np.clip(action[:4] + rng.normal(0.0, sigma, 4), -1.0, 1.0)
            next_obs, reward, term, trunc, info = env.step(action)
            episode.append((obs, next_obs, action, reward, term or trunc, trunc))
            obs = next_obs
            if term or trunc:
                break
        if not info["success"]:
            continue
        kept += 1
        target = getattr(model.replay_buffer, "demo", model.replay_buffer)
        for o, no, a, r, d, tr in episode:
            target.add(o[None], no[None], a[None], np.array([r]), np.array([d]),
                                    [{"TimeLimit.truncated": tr}])
            transitions += 1
    return {"episodes": episodes, "kept": kept, "transitions": transitions}


CURRICULUM_PHASES = ("descend", "close", "lift", "transport", "lower", "release")


class ScriptedStartWrapper(gym.Wrapper):
    """reset의 일부를 스크립트 궤적 중간 상태에서 시작 (reverse curriculum, 5차).

    확률 prob로 스크립트 정책을 무작위 단계(하강~놓기)까지 돌린 뒤 넘겨준다. FSM·보너스 상태는 실제 Step으로
    쌓였으므로 그대로 이어진다 (이미 받은 단계 보너스는 다시 안 받음). 에피소드 Step 수는 0부터 다시 센다.
    info["curriculum_stage"]: 넘겨받을 때의 FSM 단계, 일반 시작이면 -1.
    """

    def __init__(self, env, prob: float, seed: int = 0) -> None:
        super().__init__(env)
        self.prob = prob
        self.rng = np.random.default_rng(seed + 12345)
        self.start_stage = -1

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.start_stage = -1
        if self.rng.random() >= self.prob:
            return obs, info
        from tests.scripted_policy import ScriptedPolicy
        base = self.env.unwrapped
        policy = ScriptedPolicy(base)
        stop_phase = CURRICULUM_PHASES[self.rng.integers(len(CURRICULUM_PHASES))]
        extra = int(self.rng.integers(0, 8))
        info = {"stage": 0}
        for _ in range(200):
            action = policy()
            if policy.phase == stop_phase:
                if extra == 0:
                    break
                extra -= 1
            obs, _, term, trunc, info = self.env.step(action)
            if term or trunc:                       # 거의 없음: 그냥 일반 시작으로
                return self.env.reset(**kwargs)
        base._elapsed_steps = 0
        self.start_stage = int(info["stage"])
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        info["curriculum_stage"] = self.start_stage
        return obs, r, term, trunc, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--every", type=int, default=5000)
    parser.add_argument("--checkpoint", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/sanity_fsm")
    parser.add_argument("--set", nargs="*", action="extend", default=[],
                        help="config 덮어쓰기, 예: reward_fsm.stage_bonus=20 (여러 번 써도 모두 적용)")
    parser.add_argument("--demos", type=int, default=0, help="replay buffer에 미리 넣을 스크립트 시연 에피소드 수")
    parser.add_argument("--demo-noise", type=float, default=0.3, help="시연 절반에 넣는 행동 노이즈 표준편차")
    parser.add_argument("--demo-ratio", type=float, default=0.0,
                        help="0보다 크면 매 배치의 이 비율을 시연에서 뽑는다 (DemoMixReplayBuffer)")
    parser.add_argument("--pretrain", type=int, default=0, help="환경 상호작용 전에 시연만으로 할 gradient step 수")
    parser.add_argument("--curriculum", type=float, default=0.0,
                        help="reset을 스크립트 궤적 중간 상태에서 시작할 확률 (ScriptedStartWrapper)")
    args = parser.parse_args()
    torch.set_num_threads(1)          # 여러 학습을 동시에 돌릴 때 코어를 서로 뺏지 않게
    if sys.platform == "win32":       # 학습 중 Windows 절전 방지 (프로세스가 끝나면 자동 해제, 설정은 안 바꿈)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base = Path(__file__).absolute().parents[1] / "config.yaml"
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    apply_overrides(cfg, args.set)
    config_copy = out / "config.yaml"
    config_copy.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=base.parent).stdout.strip()
    except OSError:
        commit = "unknown"
    run_info = {"commit": commit, "seed": args.seed, "steps": args.steps, "overrides": args.set,
                "demos": args.demos, "demo_noise": args.demo_noise, "pretrain": args.pretrain,
                "demo_ratio": args.demo_ratio, "curriculum": args.curriculum}
    print(f"commit={commit} overrides={args.set}", flush=True)

    base_env = make_env(str(config_copy))
    env = ScriptedStartWrapper(base_env, args.curriculum, args.seed) if args.curriculum > 0 else base_env
    model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=1_000_000, learning_starts=2000,
                batch_size=256, gamma=0.99, tau=0.005, ent_coef="auto", train_freq=1, gradient_steps=1,
                policy_kwargs={"net_arch": [256, 256]}, seed=args.seed, device="cpu", verbose=0,
                replay_buffer_class=DemoMixReplayBuffer if args.demo_ratio > 0 else None)
    if args.demo_ratio > 0:
        model.replay_buffer.demo_ratio = args.demo_ratio
    if args.demos:
        run_info["demo_result"] = add_demos(model, base_env, args.demos, args.demo_noise)
        print(f"demos: {run_info['demo_result']}", flush=True)
    if args.pretrain:
        from stable_baselines3.common.logger import configure
        model.set_logger(configure(None, []))
        model.train(gradient_steps=args.pretrain, batch_size=model.batch_size)
        print(f"pretrained {args.pretrain} gradient steps on demos", flush=True)
    (out / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    callbacks = [StageRateCallback(args.every, out / "progress.csv"),
                 CheckpointCallback(args.checkpoint, str(out / "checkpoints"), name_prefix="policy")]
    model.learn(total_timesteps=args.steps, callback=callbacks)
    model.save(out / "policy_final.zip")

    result = evaluate(model, make_env(str(config_copy)))
    (out / "eval_seed0-9.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EVAL seed0-9: success {result['success']}/10 reach={result['reach']} "
          f"mean_return={result['mean_return']:+.1f}", flush=True)


if __name__ == "__main__":
    main()
