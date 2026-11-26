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

import numpy as np
import torch
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--every", type=int, default=5000)
    parser.add_argument("--checkpoint", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/sanity_fsm")
    parser.add_argument("--set", nargs="*", default=[], help="config 덮어쓰기, 예: reward_fsm.stage_bonus=20")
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
    (out / "run_info.json").write_text(json.dumps({"commit": commit, "seed": args.seed, "steps": args.steps,
                                                   "overrides": args.set}, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"commit={commit} overrides={args.set}", flush=True)

    env = make_env(str(config_copy))
    model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=1_000_000, learning_starts=2000,
                batch_size=256, gamma=0.99, tau=0.005, ent_coef="auto", train_freq=1, gradient_steps=1,
                policy_kwargs={"net_arch": [256, 256]}, seed=args.seed, device="cpu", verbose=0)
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
