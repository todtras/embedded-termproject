"""규칙 기반 대비책 제어기 (담당 A). 학습 정책이 실물에서 안 될 때 쓴다.

tests/scripted_policy.py와 같은 순서(위에서 정렬 → 내려가기 → 잡기 → 들기 → 옮기기 → 내려놓기 → 놓기 → 물러나기)지만
시뮬 진짜 값 없이 **실물에서 얻는 값만** 쓴다: 관절각(FK) + 카메라 큐브 xy·yaw. 실물 실행은
  python tools/real_policy.py run --scripted [--live --go-home]
시뮬 시험은 tools/real_sim.py --scripted.
"""

from __future__ import annotations

import numpy as np

from pickplace.fsm import Signals, jaw_yaw, wrap90
from real_policy import PolicyController


class ScriptedController(PolicyController):
    """tests/scripted_policy.py와 같은 순서지만 **실물에서 얻을 수 있는 값만** 쓴다:
    관절각(FK) + 카메라 큐브 xy·yaw (잡은 뒤엔 카메라를 안 씀). 시뮬 진짜 값 사용 없음."""

    HOVER_Z, GRASP_Z, CARRY_Z, RETREAT_Z = 0.050, 0.012, 0.050, 0.070
    RELEASE_SHIFT = 0.009
    PLACE_ABOVE = 0.003
    EMPTY_GRIP = 0.08         # 닫았는데 개도가 이보다 작으면 큐브가 없다 (쥐면 ≈0.24, 빈손 0)
    MAX_RETRY = 2       # 집은 높이보다 3 mm 위에서 놓기 (바닥 누르지 않게)

    def __init__(self, config_path=None, close_steps: int = 16, settle_tol: float = 0.003,
                 i_gain: float = 0.1, **kw) -> None:
        super().__init__(None, config_path, **kw)
        self.roll_offset = float(self.cfg["fsm"]["wrist_roll_yaw_offset_rad"])
        self.goal = np.asarray(self.cfg["advanced"]["goal_xy"], dtype=np.float64)
        self.half = float(self.cfg["task"]["object"]["half_size_m"])
        self.close_steps = int(close_steps)
        self.tol = float(settle_tol)
        self.i_gain = float(i_gain)      # 정상상태 오차 보정: 측정 손끝이 목표에 못 미치면 목표를 조금씩 더 밀어줌

    def reset(self, q) -> None:
        super().reset(q)
        self.phase, self.timer = "hover", 0
        self.cube_xy = None
        self.cube_yaw_s = None
        self.roll_goal = None
        self.grasp_xy = None
        self.place_target = None
        self.off = np.zeros(2)
        self.retries = 0
        self.corr = np.zeros(3)
        self._gf = None

    def _retry(self) -> None:
        self.retries += 1
        self.phase, self.timer = "reopen", 0

    def _action(self, gf_goal, close: bool) -> np.ndarray:
        k = self.kin
        goal = np.asarray(gf_goal, dtype=np.float64)
        gf = self._gf
        if self.i_gain > 0 and gf is not None and np.linalg.norm(goal - gf) < 0.015:
            # 목표 근처에서만 적분 (멀리 이동 중엔 지연 때문에 오차가 커서 쌓지 않음)
            self.corr = np.clip(self.corr + self.i_gain * (goal - gf), -0.012, 0.012)
        delta = (goal + self.corr - self.eef_target) / k._action_scale
        roll = 0.0 if self.roll_goal is None else (self.roll_goal - self.roll_target) / k._roll_scale
        return np.clip(np.concatenate([delta, [roll], [1.0 if close else -1.0]]), -1, 1)

    def act(self, obs, sig: Signals, q) -> np.ndarray:
        self.timer += 1
        gf = self.eef_xyz(q)
        self._gf = gf
        if sig.cube_xy is not None:                       # 카메라 평활 (잡기 전만 들어옴)
            a = 0.3 if self.cube_xy is not None else 1.0
            self.cube_xy = sig.cube_xy if self.cube_xy is None else (1 - a) * self.cube_xy + a * sig.cube_xy
            self.cube_yaw_s = sig.cube_yaw
        if self.cube_xy is None:                          # 아직 큐브를 못 봄 → 제자리
            self.roll_goal = self.roll_target if self.roll_goal is None else self.roll_goal
            return self._action(self.eef_target, False)

        if self.phase == "hover":
            if self.roll_goal is None or self.timer % 10 == 0:
                # jaw 닫힘 방향을 큐브 면에 맞춤 (90° 주기). 지연 때문에 측정 roll 대신 roll 목표 기준
                self.roll_goal = self.roll_target + wrap90(self.cube_yaw_s - jaw_yaw(
                    np.r_[q[:4], self.roll_target, 0.0], self.roll_offset))
            yaw = jaw_yaw(np.r_[q[0], 0, 0, 0, self.roll_goal, 0], self.roll_offset)
            self.grasp_xy = self.cube_xy - self.half * np.array([np.cos(yaw), np.sin(yaw)])
            if (np.linalg.norm(gf[:2] - self.grasp_xy) < self.tol and abs(q[4] - self.roll_goal) < 0.04
                    and self.timer > 5):
                self.phase, self.timer = "descend", 0
            return self._action([*self.grasp_xy, self.HOVER_Z], False)
        if self.phase == "descend":
            if abs(gf[2] - self.GRASP_Z) < 0.002 and np.linalg.norm(gf[:2] - self.grasp_xy) < self.tol:
                self.phase, self.timer = "close", 0
                self.off = self.cube_xy - gf[:2]          # 잡은 순간 큐브-그리퍼 xy 차이 (이후 카메라 안 씀)
            return self._action([*self.grasp_xy, self.GRASP_Z], False)
        empty = self.tracker.grip_open < self.EMPTY_GRIP    # 다 닫힘 = 큐브 없음
        if self.phase in ("lift", "transport", "lower") and empty and self.retries < self.MAX_RETRY:
            self._retry()                                  # 들다/옮기다 놓침 → 처음부터
        if self.phase == "reopen":
            if self.timer > self.close_steps and gf[2] > self.HOVER_Z - 0.005:
                self.phase, self.timer = "hover", 0
                self.cube_xy, self.roll_goal = None, None   # 카메라로 큐브 다시 찾기
            return self._action([*(self.eef_target - self.corr)[:2], self.HOVER_Z], False)
        if self.phase == "close":
            if self.timer > self.close_steps:
                if empty and self.retries < self.MAX_RETRY:
                    self._retry()                          # 헛잡음 → 다시
                    return self._action([*(self.eef_target - self.corr)[:2], self.HOVER_Z], False)
                self.phase, self.timer = "lift", 0
            return self._action(self.eef_target - self.corr, True)
        if self.phase == "lift":
            if gf[2] > self.CARRY_Z - 0.003:
                self.phase, self.timer = "transport", 0
            return self._action([*(self.eef_target - self.corr)[:2], self.CARRY_Z], True)
        if self.phase in ("transport", "lower"):
            # 손목을 돌려 큐브를 목표 영역 축에 나란히 (비스듬하면 모서리가 영역 밖으로 나감)
            self.roll_goal = self.roll_target - wrap90(jaw_yaw(np.r_[q[:4], self.roll_target, 0.0], self.roll_offset))
            yaw = jaw_yaw(np.r_[q[:4], self.roll_goal, 0.0], self.roll_offset)
            place_xy = self.goal - self.RELEASE_SHIFT * np.array([np.cos(yaw), np.sin(yaw)])
            tip = sig.tip_xyz                              # 잡은 큐브 중심 = grasp point (FK)
            self.place_target = place_xy - (tip[:2] - gf[:2])
            settled = abs(q[4] - self.roll_goal) < 0.03
        if self.phase == "transport":
            if np.linalg.norm(tip[:2] - place_xy) < 0.002 and settled:
                self.phase, self.timer = "lower", 0
            return self._action([*self.place_target, self.CARRY_Z], True)
        if self.phase == "lower":
            z = self.GRASP_Z + self.PLACE_ABOVE
            if gf[2] < z + 0.0015 or self.timer > 80:
                self.phase, self.timer = "release", 0
            return self._action([*self.place_target, z], True)
        if self.phase == "release":
            if self.timer > self.close_steps:
                self.phase, self.timer = "retreat", 0
            return self._action(self.eef_target - self.corr, False)
        return self._action([*(self.eef_target - self.corr)[:2], self.RETREAT_Z], False)
