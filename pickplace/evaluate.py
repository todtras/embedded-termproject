"""학습된 SAC를 원래 설정으로 seed 0~9에서 평가한다."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .env import PickPlaceEnv
from .fsm import Stage
from .policy import load_for_inference


def evaluate(model, env, seeds=range(10), on_step=None):
    rows = []
    for episode, seed in enumerate(seeds, 1):
        obs, _ = env.reset(seed=seed)
        x, y = env.cube_position()[:2]
        yaw = env.cube_yaw()
        total = 0.0
        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            steps += 1
            if on_step is not None:
                on_step(env, episode, seed, info)
            if terminated or truncated:
                break
        rows.append({
            "episode": episode, "seed": seed, "start_x_m": float(x), "start_y_m": float(y),
            "start_yaw_rad": float(yaw), "success": bool(info["success"]),
            "end_reason": "success" if info["success"] else info["failure_reason"],
            "failure_reason": info["failure_reason"], "steps": steps, "sim_time_s": info["sim_time"],
            "max_stage": info["max_stage"], "drops": info["drops"], "return": total,
        })
    max_stages = np.array([row["max_stage"] for row in rows])
    return {
        "success": sum(row["success"] for row in rows), "episodes": len(rows),
        "reach": {stage.name: float(np.mean(max_stages >= stage)) for stage in Stage},
        "mean_return": float(np.mean([row["return"] for row in rows])), "rows": rows,
    }


def run_cli(description, recorder=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="기본값은 모델과 같은 폴더의 config.yaml")
    parser.add_argument("--out", type=Path, help="결과를 저장할 새 폴더")
    args = parser.parse_args()
    config = args.config or args.policy.with_name("config.yaml")
    torch.set_num_threads(1)
    model = load_for_inference(args.policy)
    env = PickPlaceEnv(config_path=config, render_mode="rgb_array" if recorder else None)
    out = args.out or args.policy.parent / ("recording" if recorder else "evaluation")
    # 실패한 실행은 완료된 결과와 구분하고 이전 실행을 덮어쓰지 않는다.
    try:
        if out.exists():
            raise FileExistsError(f"이미 있는 결과 폴더입니다. --out 으로 새 경로를 지정하세요: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            dest = Path(tmp) / "result"
            dest.mkdir()
            if recorder:
                result = recorder(model, env, dest / "evaluation.mp4")
            else:
                result = evaluate(model, env)
            result.update(policy=str(args.policy.resolve()), config=str(config.resolve()),
                          domain_rand=env.cfg["domain_rand"]["enabled"])
            with (dest / "eval_seed0-9.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(result["rows"][0]))
                writer.writeheader()
                writer.writerows(result["rows"])
            (dest / "eval_seed0-9.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            dest.rename(out)
    finally:
        env.close()
    print(f"EVAL seed0-9: {result['success']}/{result['episodes']} -> {out}")


if __name__ == "__main__":
    run_cli(__doc__)
