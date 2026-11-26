"""SAC + reward_fsm 짧은 학습으로 "보상이 학습 신호가 되는지"만 확인 (A 확인용, B의 train.py와 별개).

    python -m tests.sac_sanity --steps 30000 --out runs/sanity_fsm

5000 Step마다 최근 에피소드의 단계별 도달률(max_stage >= k 비율)과 평균 return을 출력한다.
학습이 되면 APPROACH→GRASP 도달률부터 올라가야 한다.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from pickplace.fsm import NUM_STAGES, Stage
from tests.check_reward_fsm import make_env


class StageRateCallback(BaseCallback):
    def __init__(self, every: int, log_path: Path) -> None:
        super().__init__()
        self.every = every
        self.max_stages: deque = deque(maxlen=50)
        self.returns: deque = deque(maxlen=50)
        self.successes: deque = deque(maxlen=50)
        self.ret = 0.0
        self.t0 = time.time()
        self.log_path = log_path
        log_path.write_text("step,episodes,return," + ",".join(f"reach_{s.name}" for s in Stage) + ",success,steps_per_s\n",
                            encoding="utf-8")
        self.episodes = 0

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        self.ret += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.max_stages.append(info["max_stage"])
            self.returns.append(self.ret)
            self.successes.append(info["success"])
            self.ret = 0.0
            self.episodes += 1
        if self.num_timesteps % self.every == 0 and self.max_stages:
            ms = np.array(self.max_stages)
            reach = [float(np.mean(ms >= k)) for k in range(NUM_STAGES)]
            sps = self.num_timesteps / (time.time() - self.t0)
            print(f"[{self.num_timesteps:>7}] ep={self.episodes:4d} return={np.mean(self.returns):+8.1f} "
                  + " ".join(f"{Stage(k).name[:4]}={r:.2f}" for k, r in enumerate(reach))
                  + f" success={np.mean(self.successes):.2f} {sps:.0f} st/s", flush=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(f"{self.num_timesteps},{self.episodes},{np.mean(self.returns):.2f},"
                        + ",".join(f"{r:.3f}" for r in reach) + f",{np.mean(self.successes):.3f},{sps:.1f}\n")
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--every", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/sanity_fsm")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = make_env()
    model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=300_000, learning_starts=2000,
                batch_size=256, gamma=0.99, tau=0.005, ent_coef="auto", train_freq=1, gradient_steps=1,
                policy_kwargs={"net_arch": [256, 256]}, seed=args.seed, device="cpu", verbose=0)
    model.learn(total_timesteps=args.steps, callback=StageRateCallback(args.every, out / "progress.csv"))
    model.save(out / "policy_final.zip")
    print("saved", out / "policy_final.zip")


if __name__ == "__main__":
    main()
