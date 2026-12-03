"""Stage FSM for Advanced pick-and-place (팀가이드 2.2~2.5, 3.2).

시뮬과 실물이 이 파일을 그대로 import 한다. MuJoCo 객체·ROS 메시지·접촉 정보는 받지 않고
`Signals`(실물에서도 얻을 수 있는 값)만 입력으로 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np


class Stage(IntEnum):
    APPROACH = 0   # 큐브 상공(hover)으로 이동 + 손목 정렬
    GRASP = 1      # 하강 + 그리퍼 닫기
    LIFT = 2       # 들어 올리기
    TRANSPORT = 3  # 목표 상공으로 운반
    PLACE = 4      # 내려놓기 + 그리퍼 열기 + 후퇴
    HOLD = 5       # 2초 유지


NUM_STAGES = len(Stage)


def wrap90(angle: float) -> float:
    """Wrap an angle to [-pi/4, pi/4): a cube looks the same every 90 degrees."""
    return float((angle + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0)


def jaw_yaw(q: np.ndarray, roll_offset: float) -> float:
    """base_link XY에서 jaw가 닫히는 방향(고정 jaw → 움직이는 jaw)의 yaw.

    시뮬 실측: yaw = wrist_roll - shoulder_pan - offset (offset 0.045). pan도 들어가야 한다:
    팔이 옆을 향하면 roll 0이어도 jaw 방향이 돌아간다 (스폰 범위 끝에서 최대 ~12°).
    실물의 pan·roll 부호는 C가 확인.
    """
    return float(q[4]) - float(q[0]) - roll_offset


@dataclass
class Signals:
    q: np.ndarray                    # (6,) 관절각 rad, ROBOT_JOINT_NAMES 순서
    tip_xyz: np.ndarray              # (3,) 손끝 위치 (base_link, m)
    cube_xy: Optional[np.ndarray]    # (2,) 카메라 큐브 중심, None = 미검출
    cube_yaw: Optional[float]        # 큐브 yaw (90° 주기 의미만 있음)
    grip_close_cmd: bool             # 직전 Action의 a4 > 0
    # (5,) 명령 목표 − 측정: [(EEF 목표 − EEF)×10 (3), roll 목표 − roll, 그리퍼 명령 ±1].
    # 지연(12/2 실측 150 ms) 때문에 아직 적용 안 된 명령을 정책이 알 수 있게 하는 실험용 (observation.include_command)
    cmd_offset: Optional[np.ndarray] = None


def grip_open_ratio(gripper_rad: float, open_rad: float, closed_rad: float) -> float:
    """0 = 완전 닫힘, 1 = 완전 열림 (팀가이드 2.3)."""
    return float(np.clip((gripper_rad - closed_rad) / (open_rad - closed_rad), 0.0, 1.0))


class StageTracker:
    """Advance the stage from `Signals` once per control step."""

    def __init__(self, cfg: dict) -> None:
        fsm = cfg["fsm"]
        adv = cfg["advanced"]
        task = cfg["task"]
        self.hysteresis = int(fsm["hysteresis_steps"])
        self.hover_height = float(fsm["hover_height_m"])
        self.approach_xy_tol = float(fsm["approach_xy_tol_m"])
        self.approach_yaw_tol = float(fsm["approach_yaw_tol_rad"])
        self.lift_success = float(fsm["lift_success_m"])
        self.transport_xy_tol = float(fsm["transport_xy_tol_m"])
        self.hold_min = float(fsm["gripper_hold_min"])
        self.hold_max = float(fsm["gripper_hold_max"])
        self.stall_rad = float(fsm["gripper_stall_rad"])
        self.grasp_max_dist = float(fsm["grasp_max_dist_m"])
        self.open_min = float(fsm["gripper_open_min"])
        self.place_clear = float(fsm["place_clear_m"])
        # 11/29: 카메라 추정 EMA 계수 (1.0 = 필터 없음). DR 노이즈 3 mm/Step을 정책이 그대로 쫓아서 APPROACH에서 정체
        self.ema_alpha = float(fsm.get("camera_ema_alpha", 1.0))
        self.roll_offset = float(fsm["wrist_roll_yaw_offset_rad"])
        self.open_rad = float(adv["gripper"]["open_rad"])
        self.closed_rad = float(adv["gripper"]["closed_rad"])
        self.goal_xy = np.asarray(adv["goal_xy"], dtype=np.float64)
        self.surface_z = float(task["surface_z_m"])
        self.half = float(task["object"]["half_size_m"])
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.stage = Stage.APPROACH
        self.stage_changed = 0
        self.grasped = False
        self.cube_xyz_est = np.zeros(3, dtype=np.float64)
        self.cube_yaw_est = 0.0
        self.grip_open = 1.0
        self._have_estimate = False
        self._grasp_offset: Optional[np.ndarray] = None
        self._counter = 0          # 다음 단계 전이 조건이 연속으로 맞은 Step 수
        self._drop_counter = 0     # 놓침 조건이 연속으로 맞은 Step 수
        self._prev_grip_rad: Optional[float] = None

    # --------------------------------------------------------------- helpers
    def _update_estimate(self, sig: Signals, grasped: bool) -> None:
        """관측용 큐브 위치 규칙 (팀가이드 2.5)."""
        tip = np.asarray(sig.tip_xyz, dtype=np.float64)
        if grasped and not self.grasped:
            # 잡은 Step: 직전 추정값 기준으로 손끝-큐브 오프셋 고정
            self._grasp_offset = self.cube_xyz_est - tip
        if grasped and self._grasp_offset is not None:
            self.cube_xyz_est = tip + self._grasp_offset
        elif sig.cube_xy is not None:
            meas = np.asarray([sig.cube_xy[0], sig.cube_xy[1], self.surface_z + self.half])
            if self._have_estimate and self.ema_alpha < 1.0:
                self.cube_xyz_est = self.cube_xyz_est + self.ema_alpha * (meas - self.cube_xyz_est)
            else:
                self.cube_xyz_est = meas                 # 첫 검출은 그대로
            self._have_estimate = True
            if sig.cube_yaw is not None:
                self.cube_yaw_est = float(sig.cube_yaw)
        if not grasped:
            self._grasp_offset = None

    def _next_condition(self, sig: Signals) -> bool:
        tip = np.asarray(sig.tip_xyz, dtype=np.float64)
        cube = self.cube_xyz_est
        if self.stage == Stage.APPROACH:
            if not self._have_estimate:
                return False
            xy_err = float(np.linalg.norm(tip[:2] - cube[:2]))
            yaw_err = abs(wrap90(jaw_yaw(sig.q, self.roll_offset) - self.cube_yaw_est))
            return xy_err < self.approach_xy_tol and yaw_err < self.approach_yaw_tol
        if self.stage == Stage.GRASP:
            return self.grasped
        if self.stage == Stage.LIFT:
            # 손끝 Z가 "큐브 밑면 20 mm"에 해당하는 높이 이상 (잡은 순간 오프셋 기준)
            bottom = cube[2] - self.half - self.surface_z
            return self.grasped and bottom >= self.lift_success
        if self.stage == Stage.TRANSPORT:
            return self.grasped and float(np.linalg.norm(cube[:2] - self.goal_xy)) < self.transport_xy_tol
        if self.stage == Stage.PLACE:
            top = self.surface_z + 2.0 * self.half
            return (not sig.grip_close_cmd) and self.grip_open >= self.open_min \
                and float(tip[2]) >= top + self.place_clear
        return False

    def _grasp_condition(self, sig: Signals) -> bool:
        """잡음 = 닫기 명령 중 + 개도가 큐브 폭 범위에서 **멈춤** (+ 새로 잡을 땐 손끝이 큐브 근처).

        11/27 튜닝 학습에서 정책이 "닫히는 도중 잠깐 지나가는 개도"로 grasped를 만들어 큐브를 안 들고
        HOLD까지 가는 것을 발견 → 멈춤(서보가 큐브에 막힘)과 개도 상한, 손끝-큐브 거리를 추가.
        실물에서도 관절각·FK만으로 계산된다.
        """
        grip_rad = float(sig.q[5])
        prev, self._prev_grip_rad = self._prev_grip_rad, grip_rad
        stalled = prev is not None and abs(grip_rad - prev) < self.stall_rad
        in_band = self.hold_min <= self.grip_open <= self.hold_max
        if self.grasped:
            # 이미 잡은 동안은 멈춤을 다시 요구하지 않는다. 11/28: 들어 올릴 때 서보가 조금 움직여 한 Step만
            # grasped가 꺼지면 그 Step엔 카메라도 가려져 추정이 멈추고, 다음 Step에 틀린 오프셋으로 다시 고정됨
            # (9차 학습에서 추정 오차 ~19 mm → 목표 위인데 PLACE로 못 넘어감).
            return sig.grip_close_cmd and in_band
        if not (sig.grip_close_cmd and in_band and stalled):
            return False
        near = float(np.linalg.norm(np.asarray(sig.tip_xyz) - self.cube_xyz_est)) <= self.grasp_max_dist
        return self._have_estimate and near

    # ----------------------------------------------------------------- update
    def update(self, sig: Signals) -> Stage:
        self.stage_changed = 0
        self.grip_open = grip_open_ratio(float(sig.q[5]), self.open_rad, self.closed_rad)
        grasped = self._grasp_condition(sig)
        self._update_estimate(sig, grasped)
        self.grasped = grasped

        # 놓침 → GRASP로 복귀
        if Stage.LIFT <= self.stage <= Stage.PLACE:
            # 11/29: LIFT/TRANSPORT는 "잡음이 풀림"(열기 명령 포함)이면 놓침. 예전엔 닫기 명령 + 완전 닫힘만 봐서
            # 정책이 그리퍼를 열어 놓치면 LIFT에 갇혔다 (10차 학습: 큐브를 작업 영역 밖으로 밀어냄).
            # PLACE는 여는 게 정상 동작이라 예전 조건(닫기 명령인데 완전 닫힘) 유지.
            if self.stage <= Stage.TRANSPORT:
                dropped = not grasped
            else:
                dropped = sig.grip_close_cmd and self.grip_open < self.hold_min
            self._drop_counter = self._drop_counter + 1 if dropped else 0
            if self._drop_counter >= self.hysteresis:
                self.stage = Stage.GRASP
                self.stage_changed = -1
                self._counter = 0
                self._drop_counter = 0
                return self.stage

        if self.stage < Stage.HOLD and self._next_condition(sig):
            self._counter += 1
            if self._counter >= self.hysteresis:
                self.stage = Stage(int(self.stage) + 1)
                self.stage_changed = 1
                self._counter = 0
                self._drop_counter = 0
        else:
            self._counter = 0
        return self.stage
