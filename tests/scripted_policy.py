"""Scripted pick-and-place (정책 없이, 시뮬 진짜 값 사용) — 팀가이드 3.4 환경 검증용.

    python -m tests.scripted_policy            # seed 0~9 결과 표
    python -m tests.scripted_policy --seeds 3  # seed 3만

성공 판정은 B의 success.py가 들어오기 전까지 여기서 3.3 조건을 간단히 흉내 낸다.
"""

from __future__ import annotations

import argparse

import numpy as np

from pickplace.env import PickPlaceEnv
from pickplace.fsm import jaw_yaw, wrap90

SCALE = np.array([0.008, 0.008, 0.005])
HOVER_Z = 0.050
GRASP_Z = 0.012
CARRY_Z = 0.050
RELEASE_SHIFT = 0.009   # 그리퍼를 열 때 움직이는 jaw가 큐브를 jaw 방향으로 ~9 mm 끌고 감 → 미리 덜 간 곳에 놓는다


class ScriptedPolicy:
    def __init__(self, env: PickPlaceEnv) -> None:
        self.env = env
        self.roll_offset = float(env.cfg["fsm"]["wrist_roll_yaw_offset_rad"])
        self.goal = np.asarray(env.cfg["advanced"]["goal_xy"])
        self.half = float(env.cfg["task"]["object"]["half_size_m"])
        self.surface = float(env.cfg["task"]["surface_z_m"])
        self.phase = "hover"
        self.timer = 0
        self.roll_goal = 0.0

    def _action(self, gf_goal, roll_goal, close: bool) -> np.ndarray:
        env = self.env
        rep = getattr(env, "_action_repeat", 1)   # 행동이 rep Tick 반복되면 한 번에 목표까지 가도록 1/rep
        delta = (np.asarray(gf_goal) - env._eef_target) / SCALE / rep
        roll = (roll_goal - env._roll_target) / env._roll_scale / rep
        return np.clip(np.concatenate([delta, [roll], [1.0 if close else -1.0]]), -1, 1).astype(np.float32)

    def __call__(self) -> np.ndarray:
        env = self.env
        q = env.data.qpos[env._qpos_adr]
        cube, gf = env.cube_position(), env.eef_position()
        self.timer += 1
        if self.phase in ("hover", "descend"):
            # jaw 닫힘 방향을 큐브 면에 맞춘다 (90° 주기라 가장 가까운 쪽)
            self.roll_goal = float(q[4]) + wrap90(env.cube_yaw() - jaw_yaw(q, self.roll_offset))
            yaw = jaw_yaw(np.r_[q[0], 0, 0, 0, self.roll_goal, 0], self.roll_offset)
            u = np.array([np.cos(yaw), np.sin(yaw)])
            grasp_xy = cube[:2] - self.half * u        # 고정 jaw 안쪽 면(gripperframe)이 큐브 면에 닿게
        if self.phase == "hover":
            target = [*grasp_xy, HOVER_Z]
            if np.linalg.norm(gf[:2] - grasp_xy) < 0.002 and abs(env._roll_target - self.roll_goal) < 0.02 \
                    and self.timer > 5:
                self.phase, self.timer = "descend", 0
            return self._action(target, self.roll_goal, False)
        if self.phase == "descend":
            if abs(gf[2] - GRASP_Z) < 0.002:
                self.phase, self.timer = "close", 0
            return self._action([*grasp_xy, GRASP_Z], self.roll_goal, False)
        if self.phase == "close":
            if self.timer > 12:
                self.phase, self.timer = "lift", 0
            return self._action(env._eef_target, self.roll_goal, True)
        if self.phase == "lift":
            if gf[2] > CARRY_Z - 0.003:
                self.phase, self.timer = "transport", 0
            return self._action([*env._eef_target[:2], CARRY_Z], self.roll_goal, True)
        if self.phase in ("transport", "lower"):
            yaw = jaw_yaw(q, self.roll_offset)
            place_xy = self.goal - RELEASE_SHIFT * np.array([np.cos(yaw), np.sin(yaw)])
        if self.phase == "transport":
            err = place_xy - cube[:2]
            if np.linalg.norm(err) < 0.002:
                self.phase, self.timer = "lower", 0
            return self._action([*(gf[:2] + err), CARRY_Z], self.roll_goal, True)
        if self.phase == "lower":
            bottom = cube[2] - self.half - self.surface
            if bottom < 0.0045 or self.timer > 60:     # 바닥에 누르지 말고 3 mm 위에서 놓는다
                self.phase, self.timer = "release", 0
            err = place_xy - cube[:2]
            return self._action([*(gf[:2] + err), gf[2] - (bottom - 0.003)], self.roll_goal, True)
        if self.phase == "release":
            if self.timer > 10:
                self.phase, self.timer = "retreat", 0
            return self._action(env._eef_target, self.roll_goal, False)
        # retreat & wait
        return self._action([*env._eef_target[:2], 0.070], self.roll_goal, False)


def in_goal(env: PickPlaceEnv) -> bool:
    cube, yaw = env.cube_position(), env.cube_yaw()
    goal = np.asarray(env.cfg["advanced"]["goal_xy"])
    half_goal = float(env.cfg["advanced"]["goal_half_m"]) - 0.001
    h = float(env.cfg["task"]["object"]["half_size_m"])
    c, s = np.cos(yaw), np.sin(yaw)
    for dx, dy in [(h, h), (h, -h), (-h, h), (-h, -h)]:
        x, y = cube[0] + c * dx - s * dy, cube[1] + s * dx + c * dy
        if abs(x - goal[0]) > half_goal or abs(y - goal[1]) > half_goal:
            return False
    return True


def run(seed: int, env: PickPlaceEnv, frames: list | None = None) -> dict:
    env.reset(seed=seed)
    policy = ScriptedPolicy(env)
    max_lift = 0.0
    surface = float(env.cfg["task"]["surface_z_m"])
    for step in range(env._max_steps):
        obs, r, term, trunc, info = env.step(policy())
        max_lift = max(max_lift, env.cube_position()[2] - 0.0125 - surface)
        if frames is not None:
            frames.append(env.render())
        if term or trunc or (policy.phase == "retreat" and policy.timer > 50):
            break
    cube_vel = np.linalg.norm(env._cube_lin_vel())
    return {
        "seed": seed, "steps": step + 1, "phase": policy.phase, "max_stage": info["max_stage"],
        "stage": info["stage"], "drops": info["drops"], "max_lift_mm": max_lift * 1000,
        "in_goal": in_goal(env), "resting": cube_vel < 0.01, "failure": info["failure_reason"],
        "cube": np.round(env.cube_position(), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    args = parser.parse_args()
    env = PickPlaceEnv()
    ok = 0
    for seed in args.seeds:
        res = run(seed, env)
        good = res["in_goal"] and res["resting"] and res["max_lift_mm"] >= 10
        ok += good
        print(("OK  " if good else "FAIL"), res)
    print(f"{ok}/{len(args.seeds)} scripted pick-and-place succeeded")


if __name__ == "__main__":
    main()


def record(seed: int, path: str) -> None:
    """성공 1회 영상 (탑뷰 카메라, 20 fps)."""
    import cv2
    env = PickPlaceEnv(render_mode="rgb_array")
    frames: list = []
    res = run(seed, env, frames)
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), env.metadata["render_fps"], (w, h))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()
    print(res, "->", path)
