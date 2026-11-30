"""팀 가이드 4.1의 거리 기반 비교 보상."""

import numpy as np


def compute_reward(stage, prev_stage, truth, success, failure, cfg):
    weights = cfg["reward_baseline"]
    cube = np.asarray(truth["cube_xyz"])
    # 목표 XYZ는 큐브가 목표 중심의 바닥에 놓였을 때의 중심 좌표.
    goal = np.array([*truth["goal_xy"], truth["surface_z"] + cfg["task"]["object"]["half_size_m"]])
    distance = np.linalg.norm(truth["tip_xyz"] - cube) + np.linalg.norm(cube - goal)
    terms = {
        "dense": -float(weights["distance_weight"]) * float(distance),
        "success": float(weights["success"]) if success else 0.0,
        "failure": -float(weights["failure"]) if failure else 0.0,
    }
    return sum(terms.values()), terms
