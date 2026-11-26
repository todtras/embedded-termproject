"""FSM 단계별 Reward (팀가이드 4.2, 담당 A).

설계 원칙
- S0~S4 밀집 항은 0 이하(남은 거리·미완료 벌점)만 둔다 → 한 단계에 머물며 보상을 "농사"짓지 못한다.
- 양수 밀집 항은 HOLD(성공 직전 40 Step)에만.
- 단계 진입 보너스는 에피소드에서 그 단계에 **처음** 도달할 때만 준다 (truth["new_max_stage"]).
  놓쳤다가(GRASP 복귀) 다시 들어 올려 보너스를 반복해서 받는 순환을 막는다.
- 각 항을 r_* 로 돌려줘서 어떤 항이 학습을 지배하는지 로그로 보이게 한다.
"""

from __future__ import annotations

import numpy as np

from .fsm import Stage, wrap90

W_DIST = 2.0        # 거리 1 m당 -2 /step → 10 cm면 -0.2
W_YAW = 0.5         # 정렬 오차 rad당 -0.5 (최대 π/4 → -0.39)
W_INCOMPLETE = 0.5  # "안 되어 있으면" 벌점 (접촉, 열림, 비접촉)
W_VEL = 0.1         # 운반 중 큐브 속도 벌점
W_HOLD_VEL = 5.0
HOLD_REWARD = 1.0
PLACE_NEAR_FLOOR_M = 0.005


def compute_reward(stage: int, prev_stage: int, truth: dict, success: bool,
                   failure: bool, cfg: dict) -> tuple[float, dict[str, float]]:
    rc = cfg["reward_fsm"]
    # 가중치는 config reward_fsm에 있으면 그 값, 없으면 위 기본값 (튜닝 실험용)
    w_dist = float(rc.get("w_dist", W_DIST))
    w_yaw = float(rc.get("w_yaw", W_YAW))
    w_inc = float(rc.get("w_incomplete", W_INCOMPLETE))
    fsm = cfg["fsm"]
    h = float(cfg["task"]["object"]["half_size_m"])
    tip = np.asarray(truth["tip_xyz"])
    cube = np.asarray(truth["cube_xyz"])
    goal = np.asarray(truth["goal_xy"])
    speed = float(np.linalg.norm(truth["cube_lin_vel"]))
    bottom = float(cube[2] - h - truth["surface_z"])

    terms = {"r_dense": 0.0, "r_bonus": 0.0, "r_drop": 0.0, "r_success": 0.0, "r_failure": 0.0}
    if stage == Stage.APPROACH:
        hover = cube + np.array([0.0, 0.0, float(fsm["hover_height_m"])])
        yaw_err = abs(wrap90(truth["wrist_roll"] - truth["pan"]
                             - float(fsm["wrist_roll_yaw_offset_rad"]) - truth["cube_yaw"]))
        terms["r_dense"] = -w_dist * float(np.linalg.norm(tip - hover)) - w_yaw * yaw_err
    elif stage == Stage.GRASP:
        both = truth["left_jaw_contact"] and truth["right_jaw_contact"]
        terms["r_dense"] = -w_dist * float(np.linalg.norm(tip - cube)) - w_inc * (not both)
    elif stage == Stage.LIFT:
        terms["r_dense"] = -w_dist * max(0.0, float(fsm["lift_success_m"]) - bottom)
    elif stage == Stage.TRANSPORT:
        terms["r_dense"] = -w_dist * float(np.linalg.norm(cube[:2] - goal)) - W_VEL * speed
    elif stage == Stage.PLACE:
        # 열림·비접촉 벌점은 큐브가 바닥 근처(밑면 5 mm 이하)일 때만: 내리는 동안은 쥐고 있어야 하므로
        # 항상 벌점을 주면 높은 곳에서 떨어뜨리는 쪽을 배운다.
        near_floor = bottom <= PLACE_NEAR_FLOOR_M
        terms["r_dense"] = (-w_dist * max(0.0, bottom)
                            - w_inc * (1.0 - float(truth["grip_open"])) * near_floor
                            - w_inc * float(truth["any_gripper_contact"]) * near_floor)
    elif stage == Stage.HOLD:
        terms["r_dense"] = HOLD_REWARD - W_HOLD_VEL * speed

    if stage > prev_stage and truth.get("new_max_stage", True):
        terms["r_bonus"] = float(rc["stage_bonus"]) * int(stage)
    if stage < prev_stage:
        terms["r_drop"] = -float(rc["drop_penalty"])
    if success:
        terms["r_success"] = float(rc["success"])
    if failure:
        terms["r_failure"] = -float(rc["failure"])
    return float(sum(terms.values())), terms
