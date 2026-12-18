"""학습한 정책을 실물에서 돌리는 도구 (담당 A, 12/2 정책 시험용).

시뮬 env.step()과 **같은 순서·같은 코드**로 관측 → 정책 → EEF 목표 누적 → IK → 관절 명령을 만든다.
관측(observation.py), FSM(fsm.py), IK·FK(env의 시뮬 모델)를 그대로 import 하므로 시뮬과 어긋날 곳은
입력(관절각, 카메라 큐브 위치·yaw)과 출력(서보)뿐이다.

C의 policy_node가 준비되면 그쪽을 쓰고, 안 되면 이 스크립트로 시험한다. 토픽은 팀가이드 2장 규격 그대로:
  입력  /real/joint_states (JointState, name으로 매칭), /cube/pose (PoseStamped, base_link, yaw 쿼터니언),
        /cube/detected (Bool)
  출력  /joint_targets (JointState, 6관절 name + position)  ← --live 일 때만

사용
  1) 시뮬 검증 (ROS 불필요):  python tools/real_policy.py sim --policy <zip>
       → 이 스크립트의 제어 경로로 시뮬 로봇을 움직여 seed 0~9 성공 수 (env.step 평가와 같아야 함)
  2) 그림자 모드 (실물, 서보에 안 보냄):  python tools/real_policy.py run --policy <zip>
       → 손으로 큐브를 옮겨 보며 단계·행동이 말이 되는지 확인. 기본값이 그림자 모드.
  3) 실제 실행:  python tools/real_policy.py run --policy <zip> --live --go-home
  4) 대비책:     python tools/real_policy.py run --scripted [--live --go-home]   (학습 정책 대신 규칙 기반)
       → 시작 자세로 천천히 이동 후, y/N 확인하고 정책 실행. Ctrl+C = 즉시 명령 중단(마지막 목표 유지).
매 Step 기록: runs/real_logs/policy_<시각>.csv (단계, 관절, 손끝, 큐브 추정, 행동, 명령)
"""

from __future__ import annotations

import argparse
import dataclasses
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))

from pickplace.env import GRIPPER, ROBOT_JOINT_NAMES, WRIST_ROLL, PickPlaceEnv  # noqa: E402
from pickplace.fsm import Signals, Stage, StageTracker  # noqa: E402
from pickplace.observation import build_observation  # noqa: E402

STEP_S = 0.05            # 정책 주기 50 ms (시뮬 frame_skip 25 × 2 ms)
STALE_S = 0.2            # 이보다 오래된 큐브 pose는 미검출로 본다 (팀가이드 2장)


class PolicyController:
    """관절각 + 카메라 값 → 관절 명령. ROS와 무관한 핵심 (시뮬 검증과 실물이 같이 쓴다)."""

    def __init__(self, policy_path: str, config_path: str | None = None,
                 grip_closed_cmd: float | None = None, grip_open_cmd: float | None = None,
                 grip_offset: float = 0.0, fk_corr_mm=(0.0, 0.0, 0.0), place_cmd_z: bool = False,
                 joint_i_gain: float = 0.0, joint_i_max: float = 0.06,
                 soft_release: bool = False, release_gap_mm: float = 3.0, release_open_steps: int = 10,
                 release_gate: bool = False, release_tol_mm: float = 5.0, release_wait_steps: int = 20,
                 release_ramp_steps: int = 1, release_hold_steps: int = 10,
                 release_lift_mm: float = 35.0, release_lift_step_mm: float = 3.0,
                 goal_offset_mm=(0.0, 0.0)) -> None:
        from pickplace.policy import load_for_inference
        # 시뮬 모델은 FK·IK 계산용으로만 쓴다 (물리 Step 안 함)
        self.kin = PickPlaceEnv(config_path=config_path)
        self.cfg = self.kin.cfg
        # 12/18 실물: 순정 정책이 놓은 큐브가 정책이 생각한 위치(놓는 순간 추정)보다 x로 ~13 mm 로봇 쪽에 떨어짐
        # (policy_125303/125705/130225/132008). goal_offset이면 정책 관측·FSM에 들어가는 목표 좌표만 옮긴다
        # (행동은 정책 그대로 = 관측 보정, --offset-mm과 같은 종류). 기본 0 = 예전과 같음.
        self.goal_offset = np.asarray(goal_offset_mm, dtype=np.float64) / 1000.0
        if np.any(self.goal_offset != 0.0):
            import copy
            self.cfg = copy.deepcopy(self.cfg)
            g = np.asarray(self.cfg["advanced"]["goal_xy"], dtype=np.float64) + self.goal_offset
            self.cfg["advanced"]["goal_xy"] = [float(g[0]), float(g[1])]
        self.model = None if policy_path is None else load_for_inference(policy_path)
        self.tracker = StageTracker(self.cfg)
        self.grip_open_cmd = self.kin._open_rad if grip_open_cmd is None else float(grip_open_cmd)
        self.grip_closed_cmd = self.kin._closed_rad if grip_closed_cmd is None else float(grip_closed_cmd)
        # 실물 그리퍼 각 - grip_offset = 시뮬 그리퍼 각 (FSM·관측용). 12/2 실측: 큐브 쥔 각 실물 0.318 / 시뮬 0.062
        self.grip_offset = float(grip_offset)
        # 실물 손끝 = 시뮬 FK + fk_corr. 서보 0점이 시뮬과 달라 FK가 실제 손끝에서 치우친 만큼 (12/9 실측:
        # FK가 x +9, y +7 mm 크고 z 6 mm 낮음 → --fk-corr-mm -9 -7 6). 관측·FSM은 보정된 손끝을 보고,
        # IK에는 보정을 뺀 목표를 넣어 실제 손끝이 목표에 가게 한다. 기본 0 = 예전과 같음.
        self.fk_corr = np.asarray(fk_corr_mm, dtype=np.float64) / 1000.0
        # 12/9 실물: 놓은 뒤 팔을 뻗은 채(x 384) 올리면 서보가 24 mm 처져 (명령 46 / 실제 22 mm) PLACE → HOLD 조건
        # (손끝 40 mm 이상)을 못 넘었다. True면 PLACE 단계에서만 손끝 높이를 max(실제, 직전 명령의 FK)로 판정한다.
        # 관측(정책 입력)은 그대로 실제 값. 시뮬·학습에는 영향 없음.
        self.place_cmd_z = bool(place_cmd_z)
        self._last_cmd = None
        # 12/9 실물: 큐브 가까이 낮게 뻗은 자세에서 서보가 명령보다 덜 가서(팔꿈치 0.03 rad, 손끝 6~10 mm) 정책이
        # 작은 행동만 내며 APPROACH에 멈췄다. joint_i_gain > 0이면 관절 0~4(pan·lift·elbow·wrist_flex·roll)에
        # 적분 보정: 직전 Step의 원래 명령 − 실제 관절각을 누적해 보내는 명령에 더한다 (±joint_i_max rad).
        # 팔이 움직이는 중(원래 명령이 Step당 0.01 rad 넘게 바뀜)에는 지연 때문에 생기는 오차라 누적하지 않는다.
        # 정책 관측·FSM은 그대로 실제 관절각을 본다. 0 = 끔 (예전과 같음).
        self.joint_i_gain = float(joint_i_gain)
        self.joint_i_max = float(joint_i_max)
        self._jint = np.zeros(5)
        # 12/18 실물: 정책이 PLACE에서 손끝 35~41 mm 높이, 최대 속도로 내려가는 중에 열기 명령을 내고 동시에
        # 손끝이 뒤로 ~12 mm 빠져 큐브를 던지듯 놓았다 (policy_125303/125705). soft_release면 PLACE에서 정책이
        # 처음 '열기'를 낼 때 이어받는다: 큐브 추정 xy를 goal_xy로 맞추며 큐브 밑면이 바닥 + gap까지 천천히 하강 → 0.2초 정지 →
        # 그리퍼를 release_open_steps Step에 걸쳐 천천히 열기 → 수직 상승 → HOLD가 되면 정책에 돌려줌.
        self.soft_release = bool(soft_release)
        self.release_gap = float(release_gap_mm) / 1000.0
        self.release_open_steps = max(1, int(release_open_steps))
        self.release_phase = ""
        self._rel_t = 0
        self._rel_grip0 = 0.0
        # (Jetson 12/18, --release-gate: --soft-release와 함께 쓰지 않음. 실물 로그 반영: 연 뒤 수직 상승) 정책이 큐브 밑면 ~14 mm 높이에서 열기 시작하고, 열리는 동안 손끝이 17 mm 뒤로 빠져 큐브가
        # 떨어지며 비뚤어졌다 (12/9 로그도 같음). release_gate면 PLACE 단계의 놓기만 바꾼다 (정책·관측은 그대로):
        #  1) 정책이 열기를 내도 손끝이 "GRASP 단계 최저 높이 + release_tol"까지 내려올 때까지 그리퍼는 닫힌 채 (최대 release_wait_steps)
        #  2) 열기 시작하면 release_hold_steps 동안 팔 관절을 고정하고, 그리퍼는 release_ramp_steps에 걸쳐 천천히 연다
        self.release_gate = bool(release_gate)
        self.release_tol = float(release_tol_mm) / 1000.0
        self.release_wait_steps = int(release_wait_steps)
        self.release_ramp_steps = max(1, int(release_ramp_steps))
        self.release_hold_steps = max(self.release_ramp_steps, int(release_hold_steps))   # 열기 단계 최소 Step
        self._grasp_z = None        # GRASP 단계 손끝 최저 높이 (큐브가 바닥에 있을 때)
        self._phys_closed = False   # 실제로 보낸 그리퍼 명령이 닫힘인지
        self._rel_wait = 0
        self._rel_prev_z = None
        self._rel_k = None          # 놓기 진행 Step (None = 아직 안 놓음)
        self._rel_phase = ""        # "" → open (팔 고정, 열기) → lift (수직 상승) → done
        self._rel_eef = None
        self.release_lift = float(release_lift_mm) / 1000.0
        self.release_lift_step = float(release_lift_step_mm) / 1000.0
        self._rel_q = None
        self.eef_target = np.zeros(3)
        self.roll_target = 0.0
        self.grip_close_cmd = False
        self.steps = 0
        # task.control.action_repeat: 정책은 N Tick마다 한 번 결정, 사이 Tick은 같은 행동 (env.step과 같음)
        self.action_repeat = max(1, int(self.cfg.get("task", {}).get("control", {}).get("action_repeat", 1)))
        self._held = None    # (obs, action)

    # -------------------------------------------------- kinematics (시뮬 모델)
    def _set_q(self, q: np.ndarray) -> None:
        import mujoco
        k = self.kin
        k.data.qpos[k._qpos_adr] = q
        mujoco.mj_kinematics(k.model, k.data)

    def tip_xyz(self, q: np.ndarray) -> np.ndarray:
        self._set_q(q)
        return self.kin.grasp_point_position() + self.fk_corr

    def eef_xyz(self, q: np.ndarray) -> np.ndarray:
        self._set_q(q)
        return self.kin.eef_position() + self.fk_corr

    def home_q(self, q_now: np.ndarray) -> np.ndarray:
        """시뮬 reset과 같은 시작 자세: home_eef_xyz, roll 0, 그리퍼 열림."""
        k = self.kin
        self._set_q(q_now)
        for seed in (q_now[:3], np.zeros(3)):     # 뻗은 자세에서 출발하면 못 풀 수 있어 중립 자세로 재시도
            q3 = np.array(seed, dtype=np.float64)
            for _ in range(4):
                q3, err = k._solve_ik(k._home_eef - self.fk_corr, q3)
            if err <= 1.0e-3:
                break
        if err > 1.0e-3:
            raise RuntimeError(f"home 자세 IK 실패 ({err * 1000:.1f} mm)")
        return np.array([*q3, k._wrist_flex_for(q3[1], q3[2]), 0.0, self.grip_open_cmd])

    def park_q(self, q_now: np.ndarray, eef_xyz) -> np.ndarray:
        """카메라를 가리지 않는 대기 자세: EEF를 eef_xyz(m)로, roll 0, 그리퍼 열림."""
        k = self.kin
        self._set_q(q_now)
        goal = np.asarray(eef_xyz, dtype=np.float64) - self.fk_corr
        for seed in (q_now[:3], np.zeros(3)):
            q3 = np.array(seed, dtype=np.float64)
            for _ in range(6):
                q3, err = k._solve_ik(goal, q3)
            if err <= 2.0e-3:
                break
        if err > 2.0e-3:
            raise RuntimeError(f"대기 자세 IK 실패 ({err * 1000:.1f} mm) → --park-xyz-mm 조정")
        return np.array([*q3, k._wrist_flex_for(q3[1], q3[2]), 0.0, self.grip_open_cmd])

    def lift_q(self, q_now: np.ndarray, dz: float = 0.03) -> np.ndarray:
        """지금 자세에서 손끝만 dz 위로 (손목·roll·그리퍼는 그대로). 놓은 큐브를 치지 않고 홈으로 가기 전에 쓴다."""
        k = self.kin
        self._set_q(q_now)
        q3 = q_now[:3].copy()
        goal = self.eef_xyz(q_now) - self.fk_corr + np.array([0.0, 0.0, dz])
        for _ in range(8):
            q3, _ = k._solve_ik(goal, q3)
        up = np.array([*q3, k._wrist_flex_for(q3[1], q3[2]), q_now[WRIST_ROLL], q_now[GRIPPER]])
        # 뻗은 자세에선 3 cm를 다 못 올릴 수 있음 (도달 한계) → 손끝이 1 cm 이상 올라가면 그대로 쓰고, 아니면 바로 홈으로
        if self.tip_xyz(up)[2] - self.tip_xyz(q_now)[2] < 0.01:
            return q_now.copy()
        return up

    # -------------------------------------------------- episode
    def reset(self, q: np.ndarray) -> None:
        """env.reset과 같이: EEF 목표 = 현재 EEF, roll 목표 = 현재 roll, 그리퍼 열기 명령."""
        self.tracker.reset()
        self.eef_target = self.eef_xyz(q)
        self.roll_target = float(q[WRIST_ROLL])
        self.grip_close_cmd = False
        self.steps = 0
        self._held = None
        self._last_cmd = None
        self._jint = np.zeros(5)
        self.release_phase = ""
        self._rel_t = 0
        self._grasp_z = None
        self._phys_closed = False
        self._rel_wait = 0
        self._rel_prev_z = None
        self._rel_k = None
        self._rel_q = None
        self._rel_phase = ""
        self._rel_eef = None

    def _release_override(self, action: np.ndarray, q: np.ndarray, stage: int):
        """soft_release: 행동을 덮어쓰고 (행동, 그리퍼 명령값 또는 None)을 돌려준다."""
        tr, k = self.tracker, self.kin
        ph = self.release_phase
        if ph == "" and stage == Stage.PLACE and self.grip_close_cmd and action[4] <= 0.0:
            ph, self._rel_t = "descend", 0
        elif ph in ("descend", "settle") and stage != Stage.PLACE:
            ph = ""                                    # 놓침 등으로 PLACE를 벗어나면 정책에 돌려줌
        elif ph in ("open", "lift") and stage == Stage.HOLD:
            ph = "done"
        if ph in ("", "done"):
            self.release_phase = ph
            return action, None
        self._rel_t += 1
        a = np.zeros(5)
        grip_cmd = None
        if ph in ("descend", "settle"):
            # 잡은 큐브의 추정 xy를 목표 xy로 천천히 맞춤 (Step당 최대 2.4 mm)
            exy = tr.goal_xy - np.asarray(tr.cube_xyz_est[:2], dtype=np.float64)
            a[:2] = np.clip(exy / k._action_scale[:2], -0.3, 0.3)
        if ph == "descend":
            a[4] = 1.0
            bottom = float(tr.cube_xyz_est[2]) - tr.half            # 큐브 밑면 (잡은 오프셋 기준 추정)
            dz = (tr.surface_z + self.release_gap) - bottom
            lag = float(self.eef_target[2] - self.eef_xyz(q)[2])      # 명령이 실제보다 얼마나 아래인가
            if dz < -0.001 and lag > -0.015 and self._rel_t <= 30:  # 최대 1.5초, 명령이 15 mm 넘게 앞서면 멈춤
                a[2] = float(np.clip(dz / k._action_scale[2], -0.6, 0.0))
            else:
                ph, self._rel_t = "settle", 0
                # 하강 중 쌓인 명령(실제보다 아래 = 바닥을 누르는 목표)을 버림: 그대로 두면 큐브를 놓는 순간
                # 팔이 그 목표로 튀며 큐브를 끌고 간다 (시뮬 seed 9: 여는 동안 손끝·큐브가 10 mm 밀림)
                self.eef_target = self.eef_xyz(q).copy()
                a[:2] = 0.0
        elif ph == "settle":
            a[4] = 1.0
            if self._rel_t >= 4:                                    # 0.2초 정지 (흔들림 가라앉힘)
                ph, self._rel_t = "open", 0
                self._rel_grip0 = float(q[GRIPPER])                 # 큐브 쥔 실제 각에서부터 열기 시작
        if ph == "open":
            a[4] = -1.0
            f = min(1.0, self._rel_t / self.release_open_steps)
            grip_cmd = self._rel_grip0 + (self.grip_open_cmd - self._rel_grip0) * f
            if self._rel_t >= self.release_open_steps + 4:
                ph, self._rel_t = "lift", 0
        elif ph == "lift":
            a[4] = -1.0
            a[2] = 0.6
            if self._rel_t > 40:                                    # 2초 올려도 HOLD가 안 되면 정책에 돌려줌
                ph = "done"
        self.release_phase = ph
        if ph == "done":
            return action, None
        return a, grip_cmd

    def _apply_release_gate(self, sig: Signals, stage: int, prev_target: np.ndarray, command: np.ndarray,
                            q: np.ndarray) -> np.ndarray:
        """--release-gate: PLACE에서 놓는 동작만 바꾼다 (설명은 __init__). command를 고쳐서 돌려준다."""
        k = self.kin
        if stage == Stage.GRASP:                                    # 큐브가 바닥에 있을 때 손끝 최저 높이 = 놓을 높이
            z = float(sig.tip_xyz[2])
            self._grasp_z = z if self._grasp_z is None else min(self._grasp_z, z)
            self._rel_k, self._rel_wait, self._rel_prev_z = None, 0, None   # (다시) 잡는 중 → 놓기 상태 초기화
            self._rel_phase = ""
        if self._rel_k is None:
            wants_open = not self.grip_close_cmd
            if not (wants_open and self._phys_closed and self._grasp_z is not None and stage == Stage.PLACE):
                return command
            z = float(sig.tip_xyz[2])
            low = z <= self._grasp_z + self.release_tol
            # 바닥에 닿아 더 안 내려감 (손 안에서 큐브가 조금 밀려 손끝이 tol보다 높게 멈출 때)
            stalled = (self._rel_prev_z is not None and self._rel_prev_z - z < 0.0005
                       and z <= self._grasp_z + 3.0 * self.release_tol)
            self._rel_prev_z = z
            if not (low or stalled) and self._rel_wait < self.release_wait_steps:
                self._rel_wait += 1
                command[GRIPPER] = self.grip_closed_cmd                # 아직 높음: 닫은 채 정책대로 내려감
                return command
            self._rel_k, self._rel_phase = 0, "open"
            self._rel_q = (self._last_cmd if self._last_cmd is not None else command)[:5].copy()
            self._rel_eef = self.eef_xyz(q).copy()
        if self._rel_phase == "open":
            # 팔 고정 + 열기. 실제 개도(관절각)가 open_min을 넘으면 수직 상승으로
            frac = min(1.0, (self._rel_k + 1) / self.release_ramp_steps)
            command[:5] = self._rel_q
            command[GRIPPER] = self.grip_closed_cmd + (self.grip_open_cmd - self.grip_closed_cmd) * frac
            self.eef_target = prev_target                               # 고정 끝나고 튀지 않게 목표도 그대로
            self._rel_k += 1
            if (self.tracker.grip_open >= 0.9 and self._rel_k >= self.release_ramp_steps) \
                    or self._rel_k >= self.release_hold_steps + 10:
                self._rel_k, self._rel_phase = 0, "lift"
        elif self._rel_phase == "lift":
            # 12/18 실물 로그: 바닥 높이에서 열자마자 정책이 팔을 옆으로 움직여(x·y 10~14 mm) 놓은 큐브를 쳤다.
            # → xy·roll 고정한 채 손끝이 큐브 위로 (잡은 높이 + release_lift) 올라갈 때까지 수직으로만 올린다.
            k = self.kin
            self._rel_k += 1
            tgt = self._rel_eef.copy()
            tgt[2] = min(float(k._eef_high[2]), tgt[2] + self.release_lift_step * self._rel_k)
            self._set_q(q)
            current = np.asarray(q[:3], dtype=np.float64)
            q3, _ = k._solve_ik(tgt - self.fk_corr, current)
            q3 = np.clip(q3, current - k._max_joint_delta, current + k._max_joint_delta)
            command[:3] = q3
            command[3] = k._wrist_flex_for(q3[1], q3[2])
            command[4] = self._rel_q[4]
            command[GRIPPER] = self.grip_open_cmd
            self.eef_target = tgt
            if float(sig.tip_xyz[2]) >= self._grasp_z + self.release_lift or self._rel_k >= 40:
                self._rel_phase = "done"                                # 정책에 돌려줌
        if not self.soft_release:                                       # 실행 화면 '놓기=' 표시용 (soft와 같이 안 씀)
            self.release_phase = f"gate-{self._rel_phase}" if self._rel_phase else (
                "gate-wait" if self._rel_wait and self._rel_k is None else "")
        return command

    def signals(self, q: np.ndarray, cube_xy, cube_yaw) -> Signals:
        visible = not self.tracker.grasped          # 잡는 동안은 카메라를 안 믿음 (시뮬과 같음)
        q = np.array(q, dtype=np.float64)
        q[GRIPPER] -= self.grip_offset              # 실물 그리퍼 0점 → 시뮬 기준
        cmd = np.array([*((self.eef_target - self.eef_xyz(q)) * 10.0), self.roll_target - float(q[WRIST_ROLL]),
                        1.0 if self.grip_close_cmd else -1.0])        # env.command_offset과 같은 식
        return Signals(q=q, tip_xyz=self.tip_xyz(q), cmd_offset=cmd,
                       cube_xy=None if (cube_xy is None or not visible) else np.asarray(cube_xy, dtype=np.float64),
                       cube_yaw=None if (cube_yaw is None or not visible) else float(cube_yaw),
                       grip_close_cmd=self.grip_close_cmd)

    def act(self, obs, sig: Signals, q: np.ndarray) -> np.ndarray:
        """행동 결정. 기본은 학습 정책; 규칙 기반 대비책(tools/real_sim.py)이 이것만 바꿔 쓴다."""
        action, _ = self.model.predict(obs, deterministic=True)
        return action

    def step(self, q: np.ndarray, cube_xy, cube_yaw) -> dict:
        """한 Step: FSM 갱신 → 관측 → 정책 → 명령. env.step에서 '물리 Step 뒤'와 '다음 행동'을 합친 것."""
        k = self.kin
        sig = self.signals(q, cube_xy, cube_yaw)
        fsm_sig = sig
        if self.place_cmd_z and self._last_cmd is not None and self.tracker.stage == Stage.PLACE:
            tip = np.array(sig.tip_xyz, dtype=np.float64)
            tip[2] = max(tip[2], float(self.tip_xyz(self._last_cmd)[2]))
            fsm_sig = dataclasses.replace(sig, tip_xyz=tip)
        stage = int(self.tracker.update(fsm_sig))   # FSM은 매 Tick 갱신 (env._tick과 같음)
        if self._held is None or self.steps % self.action_repeat == 0:
            obs = build_observation(sig, self.tracker, self.cfg)
            action = np.clip(np.asarray(self.act(obs, sig, q), dtype=np.float64), -1.0, 1.0)
            self._held = (obs, action)
        else:
            obs, action = self._held
        grip_cmd = None
        if self.soft_release:
            action, grip_cmd = self._release_override(action, q, stage)

        # 이하 env.step과 같은 식
        prev = self.eef_target.copy()
        target = np.clip(prev + action[:3] * k._action_scale, k._eef_low, k._eef_high)
        self._set_q(q)
        current = np.asarray(q[:3], dtype=np.float64)
        q3, err = k._solve_ik(target - self.fk_corr, current)
        rejected = err > k._max_accepted_ik_error
        if rejected:
            target = prev
            q3, _ = k._solve_ik(target - self.fk_corr, current)
        self.eef_target = target
        q3 = np.clip(q3, current - k._max_joint_delta, current + k._max_joint_delta)
        lo, hi = k._jnt_range[WRIST_ROLL]
        self.roll_target = float(np.clip(self.roll_target + action[3] * k._roll_scale, lo, hi))
        self.grip_close_cmd = bool(action[4] > 0.0)
        command = np.array([*q3, k._wrist_flex_for(q3[1], q3[2]), self.roll_target,
                            self.grip_closed_cmd if self.grip_close_cmd else self.grip_open_cmd])
        if grip_cmd is not None:
            command[5] = grip_cmd
        if self.release_gate:
            command = self._apply_release_gate(sig, stage, prev, command, q)
        self._phys_closed = bool(command[GRIPPER] == self.grip_closed_cmd)
        desired = command.copy()
        if self.joint_i_gain > 0.0:
            if self._last_cmd is not None:
                jerr = self._last_cmd[:5] - np.asarray(q[:5], dtype=np.float64)
                settled = np.abs(desired[:5] - self._last_cmd[:5]) < 0.01
                self._jint = np.clip(self._jint + np.where(settled, self.joint_i_gain * jerr, 0.0),
                                     -self.joint_i_max, self.joint_i_max)
            command[:5] = np.clip(desired[:5] + self._jint, k._jnt_range[:5, 0], k._jnt_range[:5, 1])
        self._last_cmd = desired
        self.steps += 1
        return {"stage": stage, "stage_name": Stage(stage).name, "obs": obs, "action": action,
                "command": command, "desired": desired, "tip": sig.tip_xyz, "cube_est": self.tracker.cube_xyz_est.copy(),
                "grasped": bool(self.tracker.grasped), "grip_open": float(self.tracker.grip_open),
                "ik_error": float(err), "ik_rejected": bool(rejected)}


# ====================================================================== 기록
class StepLog:
    COLS = (["t", "stage", "grasped", "grip_open", "ik_err_mm", "cube_seen"]
            + [f"q_{n}" for n in ROBOT_JOINT_NAMES] + ["tip_x", "tip_y", "tip_z", "est_x", "est_y", "est_z"]
            + [f"a{i}" for i in range(5)] + [f"cmd_{n}" for n in ROBOT_JOINT_NAMES] + ["cube_x", "cube_y", "cube_yaw"])

    def __init__(self, out_dir: str) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"policy_{time.strftime('%H%M%S')}.csv"
        self.f = self.path.open("w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(self.COLS)

    def write(self, t: float, q, out: dict, cube_xy, cube_yaw) -> None:
        cx = ("", "") if cube_xy is None else (f"{cube_xy[0]:.4f}", f"{cube_xy[1]:.4f}")
        self.w.writerow([f"{t:.3f}", out["stage_name"], int(out["grasped"]), f"{out['grip_open']:.3f}",
                         f"{out['ik_error'] * 1000:.1f}", int(cube_xy is not None),
                         *(f"{v:.4f}" for v in q), *(f"{v:.4f}" for v in out["tip"]),
                         *(f"{v:.4f}" for v in out["cube_est"]), *(f"{v:+.3f}" for v in out["action"]),
                         *(f"{v:.4f}" for v in out["command"]), *cx,
                         "" if cube_yaw is None else f"{cube_yaw:.4f}"])
        self.f.flush()

    def close(self) -> None:
        self.f.close()


# ====================================================================== 시뮬 검증
def cmd_sim(args) -> None:
    """시뮬 로봇을 '실물'처럼 취급: 관절각·카메라 값만 읽고, 명령을 ctrl에 넣어 물리 Step.
    env.step 평가와 성공 수가 같으면 이 제어 경로가 학습 때와 같다는 뜻."""
    import mujoco
    ctl = PolicyController(args.policy, args.config, soft_release=args.soft_release,
                           release_gap_mm=args.release_gap_mm, release_open_steps=args.release_open_steps,
                           release_gate=args.release_gate, release_tol_mm=args.release_tol_mm,
                           release_wait_steps=args.release_wait_steps, release_ramp_steps=args.release_ramp_steps,
                           release_hold_steps=args.release_hold_steps,
                           release_lift_mm=args.release_lift_mm, goal_offset_mm=tuple(args.goal_offset_mm))
    robot = PickPlaceEnv(config_path=args.config, domain_rand=args.dr)
    ok = 0
    for seed in args.seeds:
        robot.reset(seed=seed)
        q = robot.data.qpos[robot._qpos_adr].copy()
        ctl.reset(q)
        queue = [robot.data.ctrl[robot._act].copy()] * (robot._action_delay + 1)   # DR 서보 지연 (env와 같음)
        success = False
        stage = 0
        for _ in range(robot._max_steps):
            q = robot.data.qpos[robot._qpos_adr].copy()
            cube = robot.cube_position()
            out = ctl.step(q, robot._camera_xy(cube), robot.cube_yaw())
            stage = max(stage, out["stage"])
            queue = (queue + [out["command"]])[-(robot._action_delay + 1):]
            robot.data.ctrl[robot._act] = queue[0]
            for _ in range(robot._frame_skip):
                mujoco.mj_step(robot.model, robot.data)
            mujoco.mj_forward(robot.model, robot.data)
            if robot._judge.update(robot._truth()):
                success = True
                break
        ok += int(success)
        print(f"seed {seed}: {'성공' if success else '실패'}  최고 단계 {Stage(stage).name}", flush=True)
    print(f"{ok}/{len(args.seeds)} 성공 (real_policy 제어 경로, DR {'켬' if args.dr else '끔'})")


# ====================================================================== 실물 (ROS 2)
def _yaw_from_quat(o) -> float:
    return float(np.arctan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z)))


def cmd_run(args) -> None:
    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Bool
    except ImportError:
        sys.exit("rclpy가 없습니다. ROS 2 환경(source install/setup.bash)에서 실행하세요.")

    grip = dict(grip_closed_cmd=args.grip_closed_cmd, grip_open_cmd=args.grip_open_cmd, grip_offset=args.grip_offset,
                fk_corr_mm=tuple(args.fk_corr_mm), place_cmd_z=args.place_cmd_z,
                joint_i_gain=args.joint_i_gain, joint_i_max=args.joint_i_max,
                soft_release=args.soft_release, release_gap_mm=args.release_gap_mm,
                release_open_steps=args.release_open_steps,
                release_gate=args.release_gate, release_tol_mm=args.release_tol_mm,
                release_wait_steps=args.release_wait_steps, release_ramp_steps=args.release_ramp_steps,
                release_hold_steps=args.release_hold_steps,
                release_lift_mm=args.release_lift_mm, goal_offset_mm=tuple(args.goal_offset_mm))
    if args.scripted:                       # 규칙 기반 대비책 (정책 없이)
        sys.path.insert(0, str(ROOT / "tools"))
        from scripted_controller import ScriptedController
        ctl = ScriptedController(args.config, close_steps=args.close_steps, **grip)
    elif args.policy:
        ctl = PolicyController(args.policy, args.config, **grip)
    else:
        sys.exit("--policy <zip> 또는 --scripted 중 하나가 필요합니다.")
    rclpy.init()
    node = Node("real_policy")
    st = {"q": None, "pose": None, "pose_t": 0.0, "detected": True}

    def on_js(msg) -> None:
        pos = dict(zip(msg.name, msg.position))
        if all(n in pos for n in ROBOT_JOINT_NAMES):
            st["q"] = np.asarray([pos[n] for n in ROBOT_JOINT_NAMES], dtype=np.float64)

    def on_pose(msg) -> None:
        st["pose"] = (msg.pose.position.x, msg.pose.position.y, _yaw_from_quat(msg.pose.orientation))
        st["pose_t"] = time.monotonic()      # 받은 시각 기준 (PC 시계 차이 문제를 피함)

    def on_det(msg) -> None:
        st["detected"] = bool(msg.data)

    node.create_subscription(JointState, "/real/joint_states", on_js, 10)
    node.create_subscription(PoseStamped, args.pose_topic, on_pose, 10)
    node.create_subscription(Bool, "/cube/detected", on_det, 10)
    pub = node.create_publisher(JointState, "/joint_targets", 10)

    def spin(sec: float) -> None:
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.002)

    def publish(q6) -> None:
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = list(ROBOT_JOINT_NAMES)
        msg.position = [float(v) for v in q6]
        pub.publish(msg)

    def move_to(target, seconds: float, start=None) -> None:
        """start(기본: 지금 관절각)에서 target까지 관절 공간 직선으로 천천히 이동."""
        start = st["q"].copy() if start is None else np.asarray(start, dtype=np.float64)
        n = max(1, int(seconds / STEP_S))
        for i in range(1, n + 1):
            publish(start + (target - start) * i / n)
            spin(STEP_S)

    def cube_now():
        fresh = st["pose"] is not None and (time.monotonic() - st["pose_t"]) <= STALE_S
        if not (fresh and st["detected"]):
            return None, None
        x, y, yaw = st["pose"]
        return np.array([x, y]), yaw

    print("관절각·큐브 pose 기다리는 중...", flush=True)
    t0 = time.monotonic()
    parked = False
    while st["q"] is None or cube_now()[0] is None:
        spin(0.1)
        # 12/18 실물: 앞 회차가 홈 자세로 끝나면 팔(그리퍼)이 시작 범위 가운데 큐브를 가려 pose가 안 옴.
        # --park면 카메라를 가리지 않는 대기 자세로 옮긴 뒤 다시 기다린다.
        if (args.park and args.live and not parked and st["q"] is not None
                and time.monotonic() - t0 > 2.0):
            park = ctl.park_q(st["q"], np.asarray(args.park_xyz_mm) / 1000.0)
            print(f"큐브가 안 보임 (팔에 가렸을 수 있음) → 대기 자세로 {args.home_seconds:.0f}초 동안 이동: {np.round(park, 3)}")
            if input("움직입니다. 계속? [y/N] ").strip().lower() != "y":
                sys.exit("취소")
            move_to(park, args.home_seconds)
            spin(1.0)
            parked = True
            t0 = time.monotonic()
        if time.monotonic() - t0 > 10.0:
            print(f"  10초 동안 못 받음: joint_states {'OK' if st['q'] is not None else '없음'}, "
                  f"cube pose {'OK' if cube_now()[0] is not None else '없음/오래됨'}", flush=True)
            t0 = time.monotonic()
    xy, yaw = cube_now()
    seed_pose = (xy.copy(), float(yaw))     # 홈 자세에서 가려질 때 첫 관측으로 쓸 값 (큐브는 잡기 전엔 안 움직임)
    tip = ctl.tip_xyz(st["q"])
    print(f"시작: 관절 {np.round(st['q'], 3)}\n      손끝 FK {np.round(tip * 1000, 1)} mm, "
          f"큐브 ({xy[0] * 1000:.1f}, {xy[1] * 1000:.1f}) mm yaw {np.degrees(yaw):.1f}°", flush=True)

    if args.live:
        if args.go_home:
            home = ctl.home_q(st["q"])
            print(f"시작 자세로 {args.home_seconds:.0f}초 동안 이동: {np.round(home, 3)}")
            if input("움직입니다. 계속? [y/N] ").strip().lower() != "y":
                sys.exit("취소")
            move_to(home, args.home_seconds)
            spin(1.0)
        if input("정책을 실행합니다 (Ctrl+C = 멈춤). 계속? [y/N] ").strip().lower() != "y":
            sys.exit("취소")
    else:
        print("그림자 모드: /joint_targets에 보내지 않음. 큐브·팔을 손으로 옮기며 단계·행동을 확인하세요.")

    # 12/18 실물(policy_132910): input() 동안은 콜백이 안 돌아 시작 직후 큐브 pose가 오래된 값 → 첫 7 Step(0.35초)을
    # '큐브 모름' 상태로 돌았다. 시뮬은 첫 Step부터 카메라 값이 있으므로 학습에 없던 상황이라 정책이 손목을 최대로
    # 돌려(roll 0.58 rad) 큐브를 가로로 잡으려 했다. → 새 pose를 받은 뒤에 시작한다.
    # 12/18: 홈 자세에서 그리퍼가 큐브를 가리면 새 pose가 안 와 여기서 멈췄다. 1초 안에 안 오면 홈으로 가기 전에 본
    # 위치(seed_pose)를 첫 관측으로 쓴다. 정책의 큐브 추정은 안 보이는 동안 마지막 값을 유지하고, 보이면 카메라로 갱신됨.
    spin(0.2)
    t0 = time.monotonic()
    use_seed = False
    while cube_now()[0] is None:
        spin(0.05)
        if time.monotonic() - t0 > 1.0:
            use_seed = True
            print(f"  큐브가 지금 안 보임 (홈 자세에서 가림) → 홈 이동 전 위치 ({seed_pose[0][0] * 1000:.1f}, "
                  f"{seed_pose[0][1] * 1000:.1f}) mm, yaw {np.degrees(seed_pose[1]):.1f}°로 시작. 그 사이 큐브를 옮겼으면 Ctrl+C",
                  flush=True)
            break
    log = StepLog(args.out)
    ctl.reset(st["q"])
    last_stage = -1
    last_rel = ""
    reached_hold = False
    stop_at_hold = args.stop_at_hold or args.home_after is not None
    t_start = time.monotonic()
    next_t = t_start
    try:
        for _ in range(args.max_steps):
            next_t += STEP_S
            q = st["q"].copy()
            cube_xy, cube_yaw = cube_now()
            if use_seed and cube_xy is None and ctl.steps == 0:
                cube_xy, cube_yaw = seed_pose
            out = ctl.step(q, cube_xy, cube_yaw)
            if args.live:
                publish(out["command"])
            log.write(time.monotonic() - t_start, q, out, cube_xy, cube_yaw)
            if out["stage"] != last_stage or ctl.steps % 20 == 0:
                est = out["cube_est"] * 1000
                print(f"[{ctl.steps:4d}] {out['stage_name']:<9} 잡음={int(out['grasped'])} 개도={out['grip_open']:.2f} "
                      f"손끝={np.round(out['tip'] * 1000, 0)} 추정큐브=({est[0]:.0f},{est[1]:.0f}) "
                      f"행동={np.round(out['action'], 2)} 카메라={'O' if cube_xy is not None else 'X'}"
                      f"{' IK거부' if out['ik_rejected'] else ''}"
                      f"{'  규칙=' + ctl.phase if hasattr(ctl, 'phase') else ''}"
                      f"{'  놓기=' + ctl.release_phase if ctl.release_phase else ''}", flush=True)
                last_stage = out["stage"]
            if ctl.release_phase != last_rel:
                print(f"[{ctl.steps:4d}] 부드럽게 놓기: {last_rel or '-'} → {ctl.release_phase or '-'}  "
                      f"손끝z={out['tip'][2] * 1000:.0f} mm 그리퍼명령={out['command'][5]:.2f}", flush=True)
                last_rel = ctl.release_phase
            if out["stage"] == Stage.HOLD and stop_at_hold:
                print("HOLD 도달 → 정책 종료 (마지막 목표 유지)", flush=True)
                reached_hold = True
                break
            spin(max(0.0, next_t - time.monotonic()))
            if time.monotonic() - next_t > 0.025:
                node.get_logger().warn(f"주기 밀림 {1000 * (time.monotonic() - next_t):.0f} ms")
        if reached_hold and args.live and args.home_after is not None:
            # 12/18: HOLD 뒤 정책은 학습 범위 밖(시뮬은 HOLD 2초 후 끝)이라 팔을 휘저어 놓은 큐브를 칠 수 있다.
            # 정책을 멈추고 몇 초 그대로 둔 뒤, 손끝을 3 cm 올리고 시작 자세(home)로 천천히 돌아간다.
            print(f"{args.home_after:.1f}초 대기 후 홈 자세로 이동 (Ctrl+C = 중단)", flush=True)
            spin(args.home_after)
            last = np.asarray(out["command"], dtype=np.float64)
            up = ctl.lift_q(last)
            move_to(up, 1.0, start=last)
            move_to(ctl.home_q(up), args.home_seconds, start=up)
            spin(0.5)
            print("홈 자세 도착", flush=True)
    except KeyboardInterrupt:
        print("\nCtrl+C: 명령 중단 (마지막 목표 유지)")
    finally:
        log.close()
        print(f"기록: {log.path}")
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim", help="시뮬 로봇으로 이 제어 경로 검증 (ROS 불필요)")
    s.add_argument("--policy", required=True)
    s.add_argument("--config", default=None, help="기본: 저장소 config.yaml (학습 폴더의 config.yaml 권장)")
    s.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    s.add_argument("--dr", action="store_true", help="시뮬 로봇에 도메인 랜덤화 켜기")
    r = sub.add_parser("run", help="실물 (ROS 2). 기본은 그림자 모드")
    r.add_argument("--policy", help="학습 정책 zip (또는 --scripted)")
    r.add_argument("--scripted", action="store_true", help="학습 정책 대신 규칙 기반 대비책 (tools/scripted_controller.py)")
    r.add_argument("--close-steps", type=int, default=16, help="--scripted: 그리퍼 닫고/열고 기다리는 Step (16 = 0.8초)")
    r.add_argument("--config", default=None, help="학습 폴더의 config.yaml 권장 (FSM 값이 학습 때와 같게)")
    r.add_argument("--live", action="store_true", help="/joint_targets로 실제 명령 보내기")
    r.add_argument("--go-home", action="store_true", help="시작 전에 시뮬 reset 자세로 천천히 이동 (--live 필요)")
    r.add_argument("--home-seconds", type=float, default=4.0)
    r.add_argument("--max-steps", type=int, default=600, help="600 = 30초 (시뮬 에피소드 길이)")
    r.add_argument("--stop-at-hold", action="store_true", help="HOLD가 되면 정책을 멈춤 (마지막 목표 유지)")
    r.add_argument("--home-after", type=float, default=None, metavar="SEC",
                   help="HOLD에서 정책을 멈추고 SEC초 뒤 손끝 3 cm 올린 다음 홈 자세로 이동 (--live, --stop-at-hold 포함). "
                        "이동 시간은 --home-seconds")
    r.add_argument("--pose-topic", default="/cube/pose")
    r.add_argument("--park", action="store_true",
                   help="시작할 때 큐브가 2초 안 보이면 (팔에 가림) 카메라를 안 가리는 대기 자세로 옮긴 뒤 다시 기다림 (--live)")
    r.add_argument("--park-xyz-mm", type=float, nargs=3, default=(170.0, 0.0, 80.0), metavar=("X", "Y", "Z"),
                   help="--park 대기 자세의 EEF 위치 (mm). 시작 범위 x 270~330보다 로봇 쪽")
    r.add_argument("--grip-open-cmd", type=float, default=1.056,
                   help="실물 그리퍼 열림 명령. 시뮬 열림 0.80 + grip-offset 0.256 (6주차 값 0.80은 시뮬 기준 덜 열림)")
    r.add_argument("--grip-closed-cmd", type=float, default=0.00, help="실물 그리퍼 닫힘 명령 (6주차 0.00)")
    r.add_argument("--grip-offset", type=float, default=0.256,
                   help="실물 그리퍼 각 - 시뮬 그리퍼 각 (12/2 실측: 큐브 쥔 각 0.318 - 시뮬 0.062)")
    r.add_argument("--fk-corr-mm", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("DX", "DY", "DZ"),
                   help="실물 손끝 = 시뮬 FK + 이 값(mm). 12/9 실측 -9 -7 6 (빨간 점·한 칸 앞 점, 큐브 잡은 높이)")
    r.add_argument("--place-cmd-z", action="store_true",
                   help="PLACE→HOLD 높이 조건을 명령 손끝 높이로도 인정 (뻗은 자세 서보 처짐 대응, 12/9)")
    r.add_argument("--joint-i-gain", type=float, default=0.0,
                   help="관절 오차 적분 보정 게인 (Step당, 0 = 끔). 서보 처짐으로 APPROACH에 멈출 때 0.3 정도 (12/9)")
    r.add_argument("--joint-i-max", type=float, default=0.06, help="관절 적분 보정 한계 (rad). 12/9 실측 정지 오차 최대 0.049")
    r.add_argument("--out", default=str(ROOT / "runs" / "real_logs"))
    for sp in (s, r):
        sp.add_argument("--soft-release", action="store_true",
                        help="PLACE에서 정책이 열기를 내면 이어받아: 바닥 근처까지 천천히 하강 → 정지 → 천천히 열기 → 수직 상승 (12/18)")
        sp.add_argument("--release-gap-mm", type=float, default=3.0, help="--soft-release: 놓을 때 큐브 밑면 높이 (바닥 위 mm)")
        sp.add_argument("--release-open-steps", type=int, default=10, help="--soft-release: 그리퍼 여는 데 쓰는 Step (10 = 0.5초)")
        sp.add_argument("--goal-offset-mm", type=float, nargs=2, default=(0.0, 0.0), metavar=("DX", "DY"),
                        help="정책 관측·FSM의 목표 좌표에 더할 값(mm). 행동은 정책 그대로 (관측 보정). "
                             "12/18 순정 로그: 놓은 큐브가 x로 ~13 mm 짧음. 단 시뮬에서 목표를 옮기면 정책이 불안정 "
                             "(학습 내내 목표 고정이라): 10 mm → 큐브는 ~3 mm만 더 가고 7판 중 2판 실패. 기본 0 = 끔")
        sp.add_argument("--release-gate", action="store_true",
                        help="(--soft-release 대신) 정책 움직임은 그대로, 바닥 가까이 올 때까지 그리퍼를 닫아 두고 열 때 팔 고정 + 천천히 열기 (Jetson 12/18)")
        sp.add_argument("--release-tol-mm", type=float, default=5.0, help="--release-gate: GRASP 단계 손끝 최저 높이 + 이 값 이하에서 열기")
        sp.add_argument("--release-wait-steps", type=int, default=20, help="--release-gate: 높이 기다리는 최대 Step (20 = 1초)")
        sp.add_argument("--release-ramp-steps", type=int, default=1,
                        help="--release-gate: 그리퍼 명령을 이 Step에 걸쳐 열기 (1 = 바로. 실물은 서보 속도 한계로 어차피 ~0.4초)")
        sp.add_argument("--release-hold-steps", type=int, default=10, help="--release-gate: 열 때 팔 고정 최소 Step (실제로 열릴 때까지, 최대 +10)")
        sp.add_argument("--release-lift-mm", type=float, default=35.0,
                        help="--release-gate: 연 뒤 손끝이 잡은 높이 + 이 값이 될 때까지 수직으로만 올리고 정책에 돌려줌")
    args = p.parse_args()
    if any(args.goal_offset_mm):
        print(f"[주의] --goal-offset-mm {args.goal_offset_mm[0]:+.1f} {args.goal_offset_mm[1]:+.1f}: "
              "정책에 주는 목표 좌표를 옮깁니다 (검사에서 쓸지는 따로 결정)", flush=True)
    if args.soft_release and args.release_gate:
        p.error("--soft-release와 --release-gate는 같이 쓰지 않습니다 (하나만)")
    {"sim": cmd_sim, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
