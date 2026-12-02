"""FSM 단계별 Reward (팀가이드 4.2, 담당 A).

설계 원칙
- S0~S4 밀집 항은 0 이하(남은 거리·미완료 벌점)만 둔다 → 한 단계에 머물며 보상을 "농사"짓지 못한다.
- 밀집 항은 모든 단계에서 0 이하. 양수는 단계 보너스와 성공 보상뿐 (11/28: HOLD +1/step은 성공보다 버티기가 이득이 됨).
- 단계 진입 보너스는 아직 보너스를 받지 않은 단계에 들어갈 때만 준다 (truth["bonus_stage"] = 이미 받은 최고 단계).
  놓쳤다가(GRASP 복귀) 다시 들어 올려 보너스를 반복해서 받는 순환을 막는다.
- 보너스는 시뮬 진짜 값이 그 단계를 확인할 때만 준다 (stage_confirmed). FSM은 실물 신호만 쓰므로
  속을 수 있다: 11/27 튜닝 학습에서 큐브를 안 들고 HOLD까지 가는 정책이 나왔다.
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
PLACE_NEAR_FLOOR_M = 0.005
# 11/28 4차: GRASP 단계 보강 (3차까지 정책이 큐브 7 cm 위에서 그리퍼만 닫고 안 내려감)
W_GRASP_DIST = 10.0    # GRASP 단계 거리 가중치 (다른 단계 2.0보다 강하게) → 5 cm 내려가면 +0.5 /step
W_CLOSE_FAR = 0.2      # 큐브에서 GRASP_CLOSE_DIST_M 넘게 떨어져서 닫으면 벌점
GRASP_CLOSE_DIST_M = 0.015


def stage_confirmed(stage: int, truth: dict, cfg: dict) -> bool:
    """시뮬 진짜 값으로 그 단계가 실제로 맞는지 (보너스 지급 조건)."""
    h = float(cfg["task"]["object"]["half_size_m"])
    cube = np.asarray(truth["cube_xyz"])
    bottom = float(cube[2] - h - truth["surface_z"])
    holding = bool(truth["left_jaw_contact"] and truth["right_jaw_contact"])
    goal_dist = float(np.linalg.norm(cube[:2] - np.asarray(truth["goal_xy"])))
    if stage <= Stage.GRASP:
        return True
    if stage == Stage.LIFT:
        return holding
    if stage == Stage.TRANSPORT:
        return holding and bottom >= float(cfg["fsm"]["lift_success_m"]) - 0.005
    if stage == Stage.PLACE:
        return holding and goal_dist <= float(cfg["fsm"]["transport_xy_tol_m"]) + 0.010
    # HOLD: 놓았고, 바닥에 있고, 큐브 네 모서리가 모두 목표 영역 안 (성공 판정 3.3과 같은 기준)
    return ((not truth["any_gripper_contact"]) and bottom < 0.003
            and cube_in_goal(cube, float(truth["cube_yaw"]), np.asarray(truth["goal_xy"]), h,
                             float(cfg["advanced"]["goal_half_m"])))


def cube_in_goal(cube, yaw: float, goal, h: float, goal_half: float, margin: float = 0.001) -> bool:
    c, s = np.cos(yaw), np.sin(yaw)
    for dx, dy in ((h, h), (h, -h), (-h, h), (-h, -h)):
        x, y = cube[0] + c * dx - s * dy, cube[1] + s * dx + c * dy
        if abs(x - goal[0]) > goal_half - margin or abs(y - goal[1]) > goal_half - margin:
            return False
    return True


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
        # 11/28: 결정적 정책이 큐브 중심에서 ~16 mm(기준 10 mm)에 멈춤 → 기울기 보강용 가중치 (기본은 w_dist 그대로)
        w_appr = float(rc.get("w_approach_dist", w_dist))
        # 11/29 12차: 정렬 오차 15~16°(기준 10°)에서 행동 0으로 멈춘 정책 2건 → 정렬 가중치 따로 (기본은 w_yaw 그대로)
        w_appr_yaw = float(rc.get("w_approach_yaw", w_yaw))
        # 11/29 15차: 결정적 정책이 xy 13~15 mm(기준 10 mm), 정렬 1~2°에서 행동 0으로 멈춤 (밀어 주면 GRASP로 넘어감)
        # → FSM 전이 조건인 xy 거리만 따로 한 번 더 벌점 (기본 0 = 예전과 같음)
        w_appr_xy = float(rc.get("w_approach_xy", 0.0))
        terms["r_dense"] = (-w_appr * float(np.linalg.norm(tip - hover)) - w_appr_yaw * yaw_err
                            - w_appr_xy * float(np.linalg.norm(tip[:2] - cube[:2])))
    elif stage == Stage.GRASP:
        w_grasp = float(rc.get("w_grasp_dist", W_GRASP_DIST))
        w_close_far = float(rc.get("w_close_far", W_CLOSE_FAR))
        dist = float(np.linalg.norm(tip - cube))
        jaws = int(truth["left_jaw_contact"]) + int(truth["right_jaw_contact"])
        closing_far = bool(truth.get("grip_close_cmd", False)) and dist > GRASP_CLOSE_DIST_M
        yaw_err = abs(wrap90(truth["wrist_roll"] - truth["pan"]
                             - float(fsm["wrist_roll_yaw_offset_rad"]) - truth["cube_yaw"]))
        terms["r_dense"] = (-w_grasp * dist
                            - w_inc * (1.0 - 0.5 * jaws)          # 한쪽만 닿아도 절반
                            - w_close_far * closing_far
                            - w_yaw * yaw_err)
    elif stage == Stage.LIFT:
        holding = bool(truth["left_jaw_contact"] and truth["right_jaw_contact"])
        terms["r_dense"] = -w_dist * max(0.0, float(fsm["lift_success_m"]) - bottom) - w_inc * (not holding)
    elif stage == Stage.TRANSPORT:
        # 11/28 8차: 목표 12~14 mm 앞에서 멈춤(기울기 약함), 운반 중 놓아도 FSM이 TRANSPORT에 머물러 벌점 없음
        w_tr = float(rc.get("w_transport_dist", w_dist))
        holding = bool(truth["left_jaw_contact"] and truth["right_jaw_contact"])
        terms["r_dense"] = (-w_tr * float(np.linalg.norm(cube[:2] - goal)) - W_VEL * speed
                            - w_inc * (not holding))
    elif stage == Stage.PLACE:
        # 열림·비접촉 벌점은 큐브가 바닥 근처(밑면 5 mm 이하)일 때만: 내리는 동안은 쥐고 있어야 하므로
        # 항상 벌점을 주면 높은 곳에서 떨어뜨리는 쪽을 배운다.
        near_floor = bottom <= PLACE_NEAR_FLOOR_M
        goal_dist = float(np.linalg.norm(cube[:2] - goal))
        # 11/29 10차: DR 카메라 편향(±5 mm)으로 FSM이 PLACE에 일찍 들어가면 정책이 xy를 안 고치고 바로 내려
        # 목표 중심 11~15 mm(허용 12.5 mm 밖)에 놓았다. 가중치 2는 너무 약해서 TRANSPORT와 같은 세기로.
        w_pl = float(rc.get("w_place_dist", w_dist))
        # 11/30 18차: DR 정책이 큐브 밑면 4~16 mm 높이에서 열어 떨어뜨림 → 떨어지며 10~20 mm 밀려 목표 밖.
        # 쥐고 있는데 바닥 근처가 아닌 곳에서 열기 명령이면 벌점 (기본 0 = 예전과 같음)
        w_rel_high = float(rc.get("w_release_high", 0.0))
        holding = bool(truth["left_jaw_contact"] and truth["right_jaw_contact"])
        release_high = holding and (not truth.get("grip_close_cmd", True)) and bottom > PLACE_NEAR_FLOOR_M
        terms["r_dense"] = (-w_dist * max(0.0, bottom)
                            - w_rel_high * release_high
                            - w_pl * goal_dist              # 11/28: 목표 밖에 떨어뜨리는 것도 벌점
                            - w_inc * (1.0 - float(truth["grip_open"])) * near_floor
                            - w_inc * float(truth["any_gripper_contact"]) * near_floor
                            # 11/29 12차: 중심 거리만으로는 경계 1~1.5 mm 밖에 놓는 걸 못 고침 (회전한 큐브는 허용이 7~9 mm)
                            # → 바닥 근처인데 네 모서리가 목표 밖이면 미완료 벌점 (성공 판정과 같은 기준)
                            - w_inc * near_floor * (not cube_in_goal(cube, float(truth["cube_yaw"]), goal, h,
                                                                     float(cfg["advanced"]["goal_half_m"]))))
    elif stage == Stage.HOLD:
        # 11/28 6차: HOLD 진입은 FSM(실물 신호)만 보므로 목표 밖에 떨어뜨려도 들어온다. 예전엔 그래도 +1/step이라
        # 남은 ~540 Step 동안 +540 > 성공 +100 → "아무 데나 떨어뜨리고 버티기"를 배웠다.
        # 양수는 시뮬 진짜 값이 HOLD를 확인할 때만, 아니면 목표 거리 + 미완료 벌점.
        # 11/28 7차: 확인된 HOLD에 +1/step을 줘도 성공(에피소드 종료)보다 600 Step 버티기가 이득이었다
        # (return +675 > 성공 +272). → HOLD 밀집은 0 이하, 양수는 성공 보상 +100만.
        ok = stage_confirmed(Stage.HOLD, truth, cfg)
        terms["r_dense"] = (-w_dist * float(np.linalg.norm(cube[:2] - goal)) - w_inc * (not ok)
                            - W_HOLD_VEL * speed)

    if stage > prev_stage and stage > truth.get("bonus_stage", -1) and stage_confirmed(stage, truth, cfg):
        terms["r_bonus"] = float(rc["stage_bonus"]) * int(stage)
    if stage < prev_stage:
        terms["r_drop"] = -float(rc["drop_penalty"])
    if success:
        terms["r_success"] = float(rc["success"])
    if failure:
        terms["r_failure"] = -float(rc["failure"])
    return float(sum(terms.values())), terms
