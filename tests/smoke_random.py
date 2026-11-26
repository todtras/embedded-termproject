"""Random policy 600-step smoke test + seed determinism (팀가이드 3.4, 초기 환경 완료 기준)."""
import time
import numpy as np
from gymnasium.utils.env_checker import check_env
from pickplace.env import PickPlaceEnv


def main():
    env = PickPlaceEnv()
    check_env(env, skip_render_check=True)
    a, _ = env.reset(seed=3); b, _ = env.reset(seed=3)
    assert np.array_equal(a, b), "reset(seed) not deterministic"
    rng = np.random.default_rng(0)
    for ep in range(3):
        obs, info = env.reset(seed=ep)
        assert obs.shape == (23,) and obs.dtype == np.float32
        t0, steps, done = time.time(), 0, False
        while not done:
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 5).astype(np.float32))
            assert np.all(np.isfinite(obs)) and np.isfinite(r)
            steps += 1; done = term or trunc
        dt = time.time() - t0
        print(f"ep{ep}: steps={steps} term={term} trunc={trunc} reason={info['failure_reason']} "
              f"max_stage={info['max_stage']} cube={np.round(info['cube_xyz'],3)} {steps/dt:.0f} steps/s")
    env.close()
    print("smoke OK")


if __name__ == "__main__":
    main()
