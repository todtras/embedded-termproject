"""학습한 정책을 실물 로봇에서 실행한다.

시뮬 env.step()과 같은 순서(관측, 정책, EEF 목표 누적, IK, 관절 명령)로 명령을 만든다.
관측·FSM·IK는 시뮬 코드를 그대로 import 하므로 시뮬과 다른 부분은 입력(관절각, 카메라)과 출력(서보)뿐이다.

토픽
  입력  /real/joint_states (JointState), /cube/pose (PoseStamped, base_link), /cube/detected (Bool)
  출력  /joint_targets (JointState, 6관절)   --live 일 때만

사용
  1) 시뮬 검증 (ROS 불필요):  python tools/real_policy.py sim --policy <zip>
       이 제어 경로로 시뮬 로봇을 움직여 seed 0~9 성공 수 확인 (env.step 평가와 같아야 함)
  2) 그림자 모드 (서보에 안 보냄):  python tools/real_policy.py run --policy <zip>
  3) 실제 실행:  python tools/real_policy.py run --policy <zip> --live --go-home
  4) 규칙 기반:  python tools/real_policy.py run --scripted [--live --go-home]
  5) 여러 회차 연속:  3)에 --repeat (HOLD → 2초 → 대기 자세, 큐브 놓고 y → 홈 → 다음 회차)
  Ctrl+C = 명령 중단 (마지막 목표 유지)
매 Step 기록: runs/real_logs/policy_<시각>.csv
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

STEP_S = 0.05            # 정책 주기 50 ms (시뮬 frame_skip 25 x 2 ms)
STALE_S = 0.2            # 이보다 오래된 큐브 pose는 미검출로 본다


class PolicyController:
    """관절각과 카메라 값을 받아 관절 명령을 만든다 (ROS와 무관, 시뮬 검증과 실물이 같이 씀)."""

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
        # 관측·FSM에 들어가는 목표 좌표만 옮기는 보정 (실물에서 놓는 위치가 일정하게 짧을 때)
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
        # 실물 그리퍼 각 - grip_offset = 시뮬 그리퍼 각 (FSM·관측용)
        self.grip_offset = float(grip_offset)
        # 실물 손끝 = 시뮬 FK + fk_corr (서보 0점 차이 보정). IK에는 보정을 뺀 목표를 넣는다
        self.fk_corr = np.asarray(fk_corr_mm, dtype=np.float64) / 1000.0
        # PLACE에서 손끝 높이를 max(실제, 직전 명령의 FK)로 판정 (팔을 뻗으면 서보가 처져 HOLD 조건을 못 넘음)
        self.place_cmd_z = bool(place_cmd_z)
        self._last_cmd = None
        # 관절 0~4 적분 보정: 서보가 명령보다 덜 간 만큼 누적해 명령에 더한다 (팔이 멈춰 있을 때만, 0 = 끔)
        self.joint_i_gain = float(joint_i_gain)
        self.joint_i_max = float(joint_i_max)
        self._jint = np.zeros(5)
        # soft_release: PLACE에서 정책이 처음 열기를 내면 제어를 넘겨받아
        # 바닥 근처까지 천천히 내리고, 잠시 멈춘 뒤 천천히 열고, 수직으로 올린다
        self.soft_release = bool(soft_release)
        self.release_gap = float(release_gap_mm) / 1000.0
        self.release_open_steps = max(1, int(release_open_steps))
        self.release_phase = ""
        self._rel_t = 0
        self._rel_grip0 = 0.0
        # release_gate: 정책 움직임은 그대로 두고 PLACE의 놓기만 바꾼다 (soft_release와 같이 쓰지 않음)
        #  1) 손끝이 GRASP 때 높이 + release_tol까지 내려올 때까지 그리퍼를 닫아 둔다
        #  2) 열 때는 팔을 고정하고 천천히 연 뒤 수직으로 올린다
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
        self._rel_phase = ""        # "", open(팔 고정, 열기), lift(수직 상승), done
        self._rel_eef = None
        self.release_lift = float(release_lift_mm) / 1000.0
        self.release_lift_step = float(release_lift_step_mm) / 1000.0
        self._rel_q = None
        self.eef_target = np.zeros(3)
        self.roll_target = 0.0
        self.grip_close_cmd = False
        self.steps = 0
        # 정책은 action_repeat Tick마다 한 번 결정 (env.step과 같음)
        self.action_repeat = max(1, int(self.cfg.get("task", {}).get("control", {}).get("action_repeat", 1)))
        self._held = None    # (obs, action)

    # -------------------------------------------------- kinematics (시뮬 모델)
    def _set_q(self, q: np.ndarray) -> None:
        """시뮬 모델에 관절각을 넣고 순기구학만 계산."""
        import mujoco
        k = self.kin
        k.data.qpos[k._qpos_adr] = q
        mujoco.mj_kinematics(k.model, k.data)

    def tip_xyz(self, q: np.ndarray) -> np.ndarray:
        """관절각 -> 잡는 점 위치 (보정 포함, m)."""
        self._set_q(q)
        return self.kin.grasp_point_position() + self.fk_corr

    def eef_xyz(self, q: np.ndarray) -> np.ndarray:
        """관절각 -> EEF(gripperframe) 위치 (보정 포함, m)."""
        self._set_q(q)
        return self.kin.eef_position() + self.fk_corr

    def home_q(self, q_now: np.ndarray) -> np.ndarray:
        """시뮬 reset과 같은 시작 자세의 관절각 (home_eef_xyz, roll 0, 그리퍼 열림)."""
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
        """카메라를 가리지 않는 대기 자세의 관절각 (EEF를 eef_xyz로)."""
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
        """지금 자세에서 손끝만 dz 올린 관절각. 못 올리면 지금 자세 그대로."""
        k = self.kin
        self._set_q(q_now)
        q3 = q_now[:3].copy()
        goal = self.eef_xyz(q_now) - self.fk_corr + np.array([0.0, 0.0, dz])
        for _ in range(8):
            q3, _ = k._solve_ik(goal, q3)
        up = np.array([*q3, k._wrist_flex_for(q3[1], q3[2]), q_now[WRIST_ROLL], q_now[GRIPPER]])
        # 뻗은 자세에서는 다 못 올릴 수 있어 1 cm 미만이면 포기
        if self.tip_xyz(up)[2] - self.tip_xyz(q_now)[2] < 0.01:
            return q_now.copy()
        return up

    # -------------------------------------------------- episode
    def reset(self, q: np.ndarray) -> None:
        """에피소드 시작. env.reset처럼 목표를 현재 자세로 맞춘다."""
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
        """soft_release 단계 진행. 반환: (덮어쓴 행동, 그리퍼 명령값 또는 None)."""
        tr, k = self.tracker, self.kin
        ph = self.release_phase
        if ph == "" and stage == Stage.PLACE and self.grip_close_cmd and action[4] <= 0.0:
            ph, self._rel_t = "descend", 0
        elif ph in ("descend", "settle") and stage != Stage.PLACE:
            ph = ""                                    # PLACE를 벗어나면 정책에 돌려줌
        elif ph in ("open", "lift") and stage == Stage.HOLD:
            ph = "done"
        if ph in ("", "done"):
            self.release_phase = ph
            return action, None
        self._rel_t += 1
        a = np.zeros(5)
        grip_cmd = None
        if ph in ("descend", "settle"):
            # 큐브 추정 xy를 목표 xy로 천천히 맞춤
            exy = tr.goal_xy - np.asarray(tr.cube_xyz_est[:2], dtype=np.float64)
            a[:2] = np.clip(exy / k._action_scale[:2], -0.3, 0.3)
        if ph == "descend":
            a[4] = 1.0
            bottom = float(tr.cube_xyz_est[2]) - tr.half            # 큐브 밑면 높이 (추정)
            dz = (tr.surface_z + self.release_gap) - bottom
            lag = float(self.eef_target[2] - self.eef_xyz(q)[2])      # 명령 - 실제 높이
            if dz < -0.001 and lag > -0.015 and self._rel_t <= 30:  # 최대 1.5초
                a[2] = float(np.clip(dz / k._action_scale[2], -0.6, 0.0))
            else:
                ph, self._rel_t = "settle", 0
                # 바닥 아래로 쌓인 목표를 버린다 (남겨 두면 여는 순간 팔이 튀어 큐브를 끌고 감)
                self.eef_target = self.eef_xyz(q).copy()
                a[:2] = 0.0
        elif ph == "settle":
            a[4] = 1.0
            if self._rel_t >= 4:                                    # 0.2초 정지
                ph, self._rel_t = "open", 0
                self._rel_grip0 = float(q[GRIPPER])                 # 지금 쥔 각에서부터 열기
        if ph == "open":
            a[4] = -1.0
            f = min(1.0, self._rel_t / self.release_open_steps)
            grip_cmd = self._rel_grip0 + (self.grip_open_cmd - self._rel_grip0) * f
            if self._rel_t >= self.release_open_steps + 4:
                ph, self._rel_t = "lift", 0
        elif ph == "lift":
            a[4] = -1.0
            a[2] = 0.6
            if self._rel_t > 40:                                    # 2초 안에 HOLD가 안 되면 정책에 돌려줌
                ph = "done"
        self.release_phase = ph
        if ph == "done":
            return action, None
        return a, grip_cmd

    def _apply_release_gate(self, sig: Signals, stage: int, prev_target: np.ndarray, command: np.ndarray,
                            q: np.ndarray) -> np.ndarray:
        """release_gate 적용: PLACE에서 놓는 동작만 바꾼 command를 반환."""
        k = self.kin
        if stage == Stage.GRASP:                                    # 잡을 때의 최저 높이를 놓을 높이로 기억
            z = float(sig.tip_xyz[2])
            self._grasp_z = z if self._grasp_z is None else min(self._grasp_z, z)
            self._rel_k, self._rel_wait, self._rel_prev_z = None, 0, None
            self._rel_phase = ""
        if self._rel_k is None:
            wants_open = not self.grip_close_cmd
            if not (wants_open and self._phys_closed and self._grasp_z is not None and stage == Stage.PLACE):
                return command
            z = float(sig.tip_xyz[2])
            low = z <= self._grasp_z + self.release_tol
            # 바닥에 닿아 더 안 내려가는 경우도 열기 시작
            stalled = (self._rel_prev_z is not None and self._rel_prev_z - z < 0.0005
                       and z <= self._grasp_z + 3.0 * self.release_tol)
            self._rel_prev_z = z
            if not (low or stalled) and self._rel_wait < self.release_wait_steps:
                self._rel_wait += 1
                command[GRIPPER] = self.grip_closed_cmd                # 아직 높으면 닫은 채 유지
                return command
            self._rel_k, self._rel_phase = 0, "open"
            self._rel_q = (self._last_cmd if self._last_cmd is not None else command)[:5].copy()
            self._rel_eef = self.eef_xyz(q).copy()
        if self._rel_phase == "open":
            # 팔 고정하고 열기. 충분히 열리면 lift로
            frac = min(1.0, (self._rel_k + 1) / self.release_ramp_steps)
            command[:5] = self._rel_q
            command[GRIPPER] = self.grip_closed_cmd + (self.grip_open_cmd - self.grip_closed_cmd) * frac
            self.eef_target = prev_target
            self._rel_k += 1
            if (self.tracker.grip_open >= 0.9 and self._rel_k >= self.release_ramp_steps) \
                    or self._rel_k >= self.release_hold_steps + 10:
                self._rel_k, self._rel_phase = 0, "lift"
        elif self._rel_phase == "lift":
            # 놓은 큐브를 치지 않게 xy·roll 고정하고 수직으로만 올린다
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
        if not self.soft_release:                                       # 화면 표시용
            self.release_phase = f"gate-{self._rel_phase}" if self._rel_phase else (
                "gate-wait" if self._rel_wait and self._rel_k is None else "")
        return command

    def signals(self, q: np.ndarray, cube_xy, cube_yaw) -> Signals:
        """실물 관절각·카메라 값 -> FSM 입력 (그리퍼 각은 시뮬 기준으로 변환)."""
        visible = not self.tracker.grasped          # 잡는 동안은 카메라 값을 쓰지 않음 (시뮬과 같음)
        q = np.array(q, dtype=np.float64)
        q[GRIPPER] -= self.grip_offset              # 실물 그리퍼 각을 시뮬 기준으로
        cmd = np.array([*((self.eef_target - self.eef_xyz(q)) * 10.0), self.roll_target - float(q[WRIST_ROLL]),
                        1.0 if self.grip_close_cmd else -1.0])        # env.command_offset과 같은 식
        return Signals(q=q, tip_xyz=self.tip_xyz(q), cmd_offset=cmd,
                       cube_xy=None if (cube_xy is None or not visible) else np.asarray(cube_xy, dtype=np.float64),
                       cube_yaw=None if (cube_yaw is None or not visible) else float(cube_yaw),
                       grip_close_cmd=self.grip_close_cmd)

    def act(self, obs, sig: Signals, q: np.ndarray) -> np.ndarray:
        """관측 -> 행동 (5,). 규칙 기반 제어기는 이 메서드만 바꾼다."""
        action, _ = self.model.predict(obs, deterministic=True)
        return action

    def step(self, q: np.ndarray, cube_xy, cube_yaw) -> dict:
        """한 Step: FSM 갱신, 관측, 정책, 관절 명령 계산. 반환: 명령과 로그용 값 dict."""
        k = self.kin
        sig = self.signals(q, cube_xy, cube_yaw)
        fsm_sig = sig
        if self.place_cmd_z and self._last_cmd is not None and self.tracker.stage == Stage.PLACE:
            tip = np.array(sig.tip_xyz, dtype=np.float64)
            tip[2] = max(tip[2], float(self.tip_xyz(self._last_cmd)[2]))
            fsm_sig = dataclasses.replace(sig, tip_xyz=tip)
        stage = int(self.tracker.update(fsm_sig))   # FSM은 매 Tick 갱신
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
    """Step마다 상태·행동·명령을 CSV로 기록."""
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
    """시뮬 로봇을 실물처럼 다뤄(관절각·카메라 값만 읽고 ctrl로 명령) 이 제어 경로를 검증한다."""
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
        queue = [robot.data.ctrl[robot._act].copy()] * (robot._action_delay + 1)   # 서보 지연 (env와 같음)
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
    """쿼터니언 -> yaw (rad)."""
    return float(np.arctan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z)))


def cmd_run(args) -> None:
    """실물 실행 (ROS 2). 기본은 명령을 보내지 않는 그림자 모드."""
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
    if args.scripted:                       # 정책 없이 규칙 기반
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
        st["pose_t"] = time.monotonic()      # 받은 시각 기준 (기기 간 시계 차이 회피)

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
        """start(기본: 현재 관절각)에서 target까지 관절 공간에서 천천히 이동."""
        start = st["q"].copy() if start is None else np.asarray(start, dtype=np.float64)
        n = max(1, int(seconds / STEP_S))
        for i in range(1, n + 1):
            publish(start + (target - start) * i / n)
            spin(STEP_S)

    def cube_now():
        """최근 큐브 pose (xy, yaw). 오래됐거나 미검출이면 (None, None)."""
        fresh = st["pose"] is not None and (time.monotonic() - st["pose_t"]) <= STALE_S
        if not (fresh and st["detected"]):
            return None, None
        x, y, yaw = st["pose"]
        return np.array([x, y]), yaw

    def go_home(last, target=None) -> None:
        """지금 명령 자세에서 손끝을 3 cm 올린 뒤 홈 자세(또는 target)로 이동."""
        last = np.asarray(last, dtype=np.float64)
        up = ctl.lift_q(last)
        move_to(up, 1.0, start=last)
        move_to(ctl.home_q(up) if target is None else target, args.home_seconds, start=up)
        spin(0.5)
        print("홈 자세 도착" if target is None else "대기 자세 도착", flush=True)

    rest = {"q": None}      # --repeat 회차 사이 대기 자세 (홈 자세에서 손끝을 로봇 쪽으로 당긴 고정 자세)

    def run_policy(use_seed: bool, seed_pose) -> dict:
        """정책 1회 실행. 반환: result = hold(성공) / timeout(30초 안에 HOLD 못 함) / ctrlc, 마지막 명령, 걸린 시간."""
        log = StepLog(args.out)
        ctl.reset(st["q"])
        last_stage = -1
        last_rel = ""
        reached_hold = False
        res = {"result": "timeout", "command": None, "t": None, "stage": "-"}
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
                res["command"] = out["command"]
                res["stage"] = out["stage_name"]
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
                    res["t"] = time.monotonic() - t_start
                    print(f"HOLD 도달 ({res['t']:.1f}초) → 정책 종료 (마지막 목표 유지)", flush=True)
                    reached_hold = True
                    res["result"] = "hold"
                    break
                spin(max(0.0, next_t - time.monotonic()))
                if time.monotonic() - next_t > 0.025:
                    node.get_logger().warn(f"주기 밀림 {1000 * (time.monotonic() - next_t):.0f} ms")
            if not reached_hold:
                res["t"] = time.monotonic() - t_start
                if args.repeat:
                    print(f"{args.max_steps * STEP_S:.0f}초 안에 HOLD 못 함 → 실패 (마지막 단계 {res['stage']})", flush=True)
            if reached_hold and args.live and home_after is not None:
                # HOLD 이후는 학습하지 않은 구간이라 정책을 멈추고, 손끝을 올린 뒤 홈(--repeat: 대기) 자세로 간다
                print(f"{home_after:.1f}초 대기 후 {'대기' if args.repeat else '홈'} 자세로 이동 (Ctrl+C = 중단)", flush=True)
                spin(home_after)
                go_home(out["command"], rest["q"] if args.repeat else None)
        except KeyboardInterrupt:
            print("\nCtrl+C: 명령 중단 (마지막 목표 유지)")
            res["result"] = "ctrlc"
        finally:
            log.close()
            print(f"기록: {log.path}")
        return res

    def ask_next(n: int):
        """다음 회차 큐브 배치 확인. y = 시작 신호, q = 종료(None). 대기 자세에서 본 큐브 (xy, yaw) 반환."""
        while True:
            ans = input(f"\n[{n}회차] 큐브를 시작 범위에 놓고 손을 뺐으면 y (= 시작 신호, 홈 자세로 간 뒤 바로 정책 실행), 끝내려면 q: ").strip().lower()
            if ans == "q":
                return None
            if ans != "y":
                continue
            spin(0.3)
            t0 = time.monotonic()
            while cube_now()[0] is None and time.monotonic() - t0 < 2.0:
                spin(0.05)
            if cube_now()[0] is None:
                print("  큐브가 안 보입니다 (/cube/pose가 안 옴, 시작 범위 밖이거나 조명). 확인하고 다시 y", flush=True)
                continue
            xy, yaw = cube_now()
            print(f"  큐브 ({xy[0] * 1000:.1f}, {xy[1] * 1000:.1f}) mm yaw {np.degrees(yaw):.1f}°", flush=True)
            return (xy.copy(), float(yaw))

    def start_repeat_trial(seed_pose) -> dict:
        """--repeat 2회차부터: 홈 자세로 이동 → 새 pose (홈에서 가리면 대기 자세에서 본 위치) → 정책."""
        home = ctl.home_q(st["q"])
        print(f"  시작 자세로 {args.home_seconds:.0f}초 동안 이동", flush=True)
        move_to(home, args.home_seconds)
        spin(1.0)
        t0 = time.monotonic()
        use_seed = False
        while cube_now()[0] is None:
            spin(0.05)
            if time.monotonic() - t0 > 1.0:
                use_seed = True
                print(f"  큐브가 지금 안 보임 (홈 자세에서 가림) → 대기 자세에서 본 위치 ({seed_pose[0][0] * 1000:.1f}, "
                      f"{seed_pose[0][1] * 1000:.1f}) mm, yaw {np.degrees(seed_pose[1]):.1f}°로 시작", flush=True)
                break
        return run_policy(use_seed, seed_pose)

    if args.repeat and not (args.live and args.go_home):
        sys.exit("--repeat는 --live --go-home과 같이 써야 합니다.")
    stop_at_hold = args.stop_at_hold or args.home_after is not None or args.repeat
    home_after = 2.0 if (args.repeat and args.home_after is None) else args.home_after

    results = []
    try:
        # ---------------- 1회차: 기존 1회 실행과 같은 순서
        print("관절각·큐브 pose 기다리는 중...", flush=True)
        t0 = time.monotonic()
        parked = False
        while st["q"] is None or cube_now()[0] is None:
            spin(0.1)
            # 팔이 큐브를 가려 pose가 안 오면 (--park) 대기 자세로 옮긴 뒤 다시 기다림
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
        seed_pose = (xy.copy(), float(yaw))     # 홈 자세에서 가려질 경우 첫 관측으로 쓸 값
        if args.repeat:
            # 홈 자세는 시작 범위 큐브를 가릴 수 있어, 회차 사이에는 손끝을 로봇 쪽(-x)으로 당기고 조금 올린 고정 자세에서 기다린다
            home0 = ctl.home_q(st["q"])
            goal = ctl.kin._home_eef + np.array([-args.rest_back_mm, 0.0, args.rest_up_mm]) / 1000.0 + ctl.fk_corr
            rest["q"] = ctl.park_q(home0, goal)
            print(f"회차 사이 대기 자세 (홈에서 뒤로 {args.rest_back_mm:.0f} mm, 위로 {args.rest_up_mm:.0f} mm): "
                  f"{np.round(rest['q'], 3)}, EEF {np.round(goal * 1000)} mm", flush=True)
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

        # input() 동안 쌓인 오래된 pose 대신 새 pose를 받은 뒤 시작한다 (첫 Step부터 큐브 위치가 있어야 함).
        # 1초 안에 안 오면 홈 이동 전에 본 위치를 첫 관측으로 쓴다.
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
        results.append(run_policy(use_seed, seed_pose))

        # ---------------- 2회차부터 (--repeat): HOLD → 2초 → 대기 자세, 큐브 배치 확인 → 홈 → 다시 실행
        while args.repeat and results[-1]["result"] != "ctrlc":
            if results[-1]["result"] == "timeout":
                if input("손끝을 3 cm 올리고 대기 자세로 이동합니다 (그리퍼 열림). 계속? [y=이동 / 그 외=종료] ").strip().lower() != "y":
                    break
                try:
                    go_home(results[-1]["command"] if results[-1]["command"] is not None else st["q"], rest["q"])
                except KeyboardInterrupt:
                    print("\nCtrl+C: 이동 중단")
                    break
            seen = ask_next(len(results) + 1)
            if seen is None:
                break
            try:
                results.append(start_repeat_trial(seen))
            except KeyboardInterrupt:
                print("\nCtrl+C: 홈 이동 중단")
                break
    except KeyboardInterrupt:
        print("\nCtrl+C: 종료")
    finally:
        if args.repeat and results:
            print("\n===== 회차 요약 =====")
            for i, r in enumerate(results, 1):
                name = {"hold": "HOLD 도달", "timeout": "실패 (시간 초과)", "ctrlc": "Ctrl+C 중단"}[r["result"]]
                took = "" if r["t"] is None else f"{r['t']:.1f}초"
                print(f"{i}회차: {name}  {took}  마지막 단계 {r['stage']}")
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
    r.add_argument("--repeat", action="store_true",
                   help="여러 회차 연속 실행 (--live --go-home 필요, --stop-at-hold 포함). HOLD 뒤 2초(--home-after로 변경) 대기 → "
                        "손끝 3 cm 올리고 대기 자세(홈 자세에서 로봇 쪽으로 물러난 고정 자세, 카메라 안 가림)로 이동 → "
                        "큐브 배치 확인(y = 홈 자세로 간 뒤 다음 회차 시작, q = 종료). 빼면 기존처럼 1회만")
    r.add_argument("--rest-back-mm", type=float, default=100.0,
                   help="--repeat 대기 자세: 홈 EEF(250, 0, 60 mm)에서 로봇 쪽(-x)으로 물러날 거리")
    r.add_argument("--rest-up-mm", type=float, default=40.0, help="--repeat 대기 자세: 홈 EEF보다 올릴 높이")
    r.add_argument("--pose-topic", default="/cube/pose")
    r.add_argument("--park", action="store_true",
                   help="시작할 때 큐브가 2초 안 보이면 (팔에 가림) 카메라를 안 가리는 대기 자세로 옮긴 뒤 다시 기다림 (--live)")
    r.add_argument("--park-xyz-mm", type=float, nargs=3, default=(170.0, 0.0, 80.0), metavar=("X", "Y", "Z"),
                   help="--park 대기 자세의 EEF 위치 (mm)")
    r.add_argument("--grip-open-cmd", type=float, default=1.056,
                   help="실물 그리퍼 열림 명령 (시뮬 열림 0.80 + grip-offset)")
    r.add_argument("--grip-closed-cmd", type=float, default=0.00, help="실물 그리퍼 닫힘 명령")
    r.add_argument("--grip-offset", type=float, default=0.256,
                   help="실물 그리퍼 각 - 시뮬 그리퍼 각 (큐브를 쥐었을 때 기준)")
    r.add_argument("--fk-corr-mm", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("DX", "DY", "DZ"),
                   help="실물 손끝 = 시뮬 FK + 이 값(mm)")
    r.add_argument("--place-cmd-z", action="store_true",
                   help="PLACE->HOLD 높이 조건을 명령 손끝 높이로도 인정 (뻗은 자세 서보 처짐 대응)")
    r.add_argument("--joint-i-gain", type=float, default=0.0,
                   help="관절 오차 적분 보정 게인 (Step당, 0 = 끔)")
    r.add_argument("--joint-i-max", type=float, default=0.06, help="관절 적분 보정 한계 (rad)")
    r.add_argument("--out", default=str(ROOT / "runs" / "real_logs"))
    for sp in (s, r):
        sp.add_argument("--soft-release", action="store_true",
                        help="PLACE에서 정책이 열기를 내면 넘겨받아 천천히 내리고, 열고, 수직으로 올림")
        sp.add_argument("--release-gap-mm", type=float, default=3.0, help="--soft-release: 놓을 때 큐브 밑면 높이 (바닥 위 mm)")
        sp.add_argument("--release-open-steps", type=int, default=10, help="--soft-release: 그리퍼 여는 데 쓰는 Step (10 = 0.5초)")
        sp.add_argument("--goal-offset-mm", type=float, nargs=2, default=(0.0, 0.0), metavar=("DX", "DY"),
                        help="정책 관측·FSM의 목표 좌표에 더할 값(mm). 학습 때 목표가 고정이라 크게 옮기면 불안정")
        sp.add_argument("--release-gate", action="store_true",
                        help="(--soft-release 대신) 바닥 가까이 올 때까지 그리퍼를 닫아 두고, 열 때 팔 고정")
        sp.add_argument("--release-tol-mm", type=float, default=5.0, help="--release-gate: GRASP 단계 손끝 최저 높이 + 이 값 이하에서 열기")
        sp.add_argument("--release-wait-steps", type=int, default=20, help="--release-gate: 높이 기다리는 최대 Step (20 = 1초)")
        sp.add_argument("--release-ramp-steps", type=int, default=1,
                        help="--release-gate: 그리퍼 명령을 이 Step에 걸쳐 열기 (1 = 바로)")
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
