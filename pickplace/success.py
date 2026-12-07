"""에피소드의 실제 접촉, 큐브 위치와 속도로 집기 성공을 판정한다."""

import numpy as np

from .reward_fsm import cube_in_goal


class SuccessJudge:
    def __init__(self, cfg):
        self.half_size = float(cfg["task"]["object"]["half_size_m"])
        self.goal_half = float(cfg["advanced"]["goal_half_m"])
        self.hold_steps = int(cfg["advanced"]["hold_steps"])
        self.open_min = max(0.90, float(cfg["fsm"]["gripper_open_min"]))
        self.reset()

    def reset(self):
        self.lifted_flag = False
        self.hold_count = 0

    def update(self, truth: dict) -> bool:
        cube = truth["cube_xyz"]
        bottom = cube[2] - self.half_size - truth["surface_z"]
        if truth["left_jaw_contact"] and truth["right_jaw_contact"] and bottom >= 0.010:
            self.lifted_flag = True

        released = not truth["any_gripper_contact"] and truth["grip_open"] >= self.open_min
        resting = abs(bottom) < 0.002 and np.linalg.norm(truth["cube_lin_vel"]) < 0.01
        if (self.lifted_flag and released and resting
                and cube_in_goal(cube, truth["cube_yaw"], truth["goal_xy"], self.half_size, self.goal_half)):
            self.hold_count += 1
        else:
            self.hold_count = 0
        return self.hold_count >= self.hold_steps
