"""Advanced pick-and-place MuJoCo environment (팀가이드 2장, 3.1).

week12_sac/env.py 기반. 바뀐 점:
- 큐브 1개 (파란 큐브와 관련 코드 제거), 모델은 models/pick_scene.xml
- Action 5D: EEF ΔXYZ(목표 누적) + 손목 roll Δ + 그리퍼 이진 명령
- wrist_flex = pitch_sum - (lift + elbow) 로 그리퍼 pitch를 일정하게 유지
- 접촉 시 substep 조기 종료 없음, 600 Step
- Obs 23D (observation.py), Stage는 fsm.py, Reward·성공 판정은 주입
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from .fsm import Signals, Stage, StageTracker, grip_open_ratio
from .observation import build_observation, observation_space

ENVIRONMENT_VERSION = "advanced_pickplace_v0"
SERVO_SPEED = 3000 * 2 * np.pi / 4096       # 서보 write_speed 3000 step/s ≈ 4.6 rad/s (driver DR)
ROBOT_JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
)
IK_JOINT_NAMES = ROBOT_JOINT_NAMES[:3]
WRIST_FLEX, WRIST_ROLL, GRIPPER = 3, 4, 5
FIXED_JAW_BODY = "gripper"
MOVING_JAW_BODY = "moving_jaw_so101_v1"

RewardFn = Callable[..., tuple[float, dict[str, float]]]


def project_directory() -> Path:
    return Path(__file__).absolute().parents[1]


def _id(model: mujoco.MjModel, kind: Any, name: str) -> int:
    object_id = int(mujoco.mj_name2id(model, kind, name))
    if object_id < 0:
        raise ValueError(f"MuJoCo model does not contain {name!r}")
    return object_id


def zero_reward(stage, prev_stage, truth, success, failure, cfg):
    """Placeholder until reward_fsm.py / reward_baseline.py are plugged in."""
    return 0.0, {}


class _NoSuccess:
    """Placeholder until B's success.SuccessJudge is plugged in."""
    lifted_flag = False
    hold_count = 0

    def __init__(self, cfg): ...
    def reset(self) -> None: ...
    def update(self, truth: dict) -> bool:
        return False


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        *,
        config_path: Optional[str] = None,
        model_path: Optional[str] = None,
        reward_function: Optional[RewardFn] = None,
        success_judge_cls: Optional[type] = None,
        render_mode: Optional[str] = None,
        domain_rand: Optional[bool] = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.render_mode = render_mode
        self.environment_version = ENVIRONMENT_VERSION
        self.config_path = Path(config_path or project_directory() / "config.yaml").absolute()
        self.model_path = Path(model_path or project_directory() / "models" / "pick_scene.xml").absolute()
        with self.config_path.open("r", encoding="utf-8") as stream:
            self.cfg = yaml.safe_load(stream) or {}
        task, adv = self.cfg["task"], self.cfg["advanced"]
        self._reward_function = reward_function or zero_reward
        self._judge = (success_judge_cls or _NoSuccess)(self.cfg)

        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        m = self.model
        self._eef_site = _id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._tip_site = _id(m, mujoco.mjtObj.mjOBJ_SITE, "moving_fingertip")
        self._camera_id = _id(m, mujoco.mjtObj.mjOBJ_CAMERA, "top_view")
        self._floor_geom = _id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._cube_body = _id(m, mujoco.mjtObj.mjOBJ_BODY, "object_cube")
        self._cube_geom = _id(m, mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        cube_joint = _id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")
        self._cube_qpos = int(m.jnt_qposadr[cube_joint])
        self._cube_dof = int(m.jnt_dofadr[cube_joint])
        fixed_jaw = _id(m, mujoco.mjtObj.mjOBJ_BODY, FIXED_JAW_BODY)
        self._gripper_body = fixed_jaw
        moving_jaw = _id(m, mujoco.mjtObj.mjOBJ_BODY, MOVING_JAW_BODY)
        self._fixed_jaw_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == fixed_jaw}
        self._moving_jaw_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == moving_jaw}

        joint_ids = np.asarray([_id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ROBOT_JOINT_NAMES])
        self._qpos_adr = m.jnt_qposadr[joint_ids].astype(np.int32)
        self._dof_adr = m.jnt_dofadr[joint_ids].astype(np.int32)
        self._act = np.asarray([_id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ROBOT_JOINT_NAMES])
        self._jnt_range = m.jnt_range[joint_ids].copy()

        self._surface_z = float(task["surface_z_m"])
        self._half = float(task["object"]["half_size_m"])
        self._cube_center_z = self._surface_z + self._half + 0.0005
        ws = task["workspace"]
        self._eef_low = np.asarray([ws["eef_x"][0], ws["eef_y"][0], ws["eef_z"][0]])
        self._eef_high = np.asarray([ws["eef_x"][1], ws["eef_y"][1], ws["eef_z"][1]])
        self._cube_low = np.asarray([ws["cube_x"][0], ws["cube_y"][0]])
        self._cube_high = np.asarray([ws["cube_x"][1], ws["cube_y"][1]])
        ep = task["episode"]
        self._max_steps = int(ep["max_steps"])
        self._min_cube_z = self._surface_z + float(ep["minimum_cube_z_above_surface_m"])
        self._max_cube_z = self._surface_z + float(ep["maximum_cube_z_above_surface_m"])
        ctrl = task["control"]
        self._action_scale = np.asarray(ctrl["action_scale_m"], dtype=np.float64)
        self._frame_skip = int(ctrl["frame_skip"])
        # 12/3 실험: 결정 1번의 행동을 이 Tick 수만큼 반복 (1 = 기존). 지연(서보 ~3 Tick)을 결정 1번 안으로 줄이려는 것
        self._action_repeat = max(1, int(ctrl.get("action_repeat", 1)))
        self._ik_iterations = int(ctrl["ik_iterations"])
        self._ik_damping = float(ctrl["ik_damping"])
        self._max_joint_delta = float(ctrl["max_joint_delta_rad"])
        self._max_accepted_ik_error = float(ctrl["max_accepted_ik_error_m"])

        self._spawn = {k: np.asarray(v, dtype=np.float64) for k, v in adv["spawn"].items()}
        self._goal_xy = np.asarray(adv["goal_xy"], dtype=np.float64)
        self._home_eef = np.asarray(adv["home_eef_xyz"], dtype=np.float64)
        pitch = adv["pitch_by_x"]
        self._grasp_local = np.asarray(adv["grasp_point_local_m"], dtype=np.float64)
        self._pitch_x = np.asarray(pitch["x"], dtype=np.float64)
        self._pitch_rad = np.asarray(pitch["rad"], dtype=np.float64)
        self._pitch_sum = float(self._pitch_rad[0])
        self._roll_scale = float(adv["wrist_roll_scale_rad"])
        self._open_rad = float(adv["gripper"]["open_rad"])
        self._closed_rad = float(adv["gripper"]["closed_rad"])
        # 시뮬 전용 접촉 보정: 서보 힘 그대로(3.35 N·m)면 jaw가 큐브를 뚫고 닫힌다 (tests/grasp_physics.py)
        sim = adv["sim_contact"]
        grip_force = float(sim["gripper_force_nm"])
        self.model.actuator_forcerange[_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")] = (-grip_force, grip_force)
        self.model.geom_solref[self._cube_geom] = (float(sim["cube_solref_timeconst"]), 1.0)
        self.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if sim["elliptic_cone"] else mujoco.mjtCone.mjCONE_PYRAMIDAL
        self.model.opt.impratio = float(sim["impratio"])

        # 도메인 랜덤화 (팀가이드 2.11, 5.6). domain_rand=None이면 config의 enabled를 따른다.
        dr = self.cfg.get("domain_rand", {})
        self._dr = dr
        self._dr_enabled = bool(dr.get("enabled", False)) if domain_rand is None else bool(domain_rand)
        self._nominal_friction = self.model.geom_friction[self._cube_geom].copy()
        self._nominal_mass = float(self.model.body_mass[self._cube_body])
        self._nominal_inertia = self.model.body_inertia[self._cube_body].copy()
        self._action_delay = 0
        self._camera_bias = np.zeros(2)
        self._driver = None
        self._ctrl_queue: deque = deque()
        self._initial_qpos = np.asarray(task["robot"]["initial_qpos"], dtype=np.float64)

        self._tracker = StageTracker(self.cfg)
        self.observation_space = observation_space(self.cfg)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = max(1, round(1.0 / (m.opt.timestep * self._frame_skip)))

        self._eef_target = self._home_eef.copy()
        self._roll_target = 0.0
        self._grip_close_cmd = False
        self._elapsed_steps = 0
        self._max_stage = 0
        self._bonus_stage = 0
        self._drops = 0
        self._last_ik_error = 0.0
        self._ik_rejected = False
        self._renderer: Optional[mujoco.Renderer] = None

    # ------------------------------------------------------------ kinematics
    def pitch_for(self, eef_x: float) -> float:
        """그리퍼 pitch(= lift + elbow + wrist_flex): 집는 곳은 수직, 목표 쪽은 앞으로 기울임."""
        return float(np.interp(eef_x, self._pitch_x, self._pitch_rad))

    def _wrist_flex_for(self, lift: float, elbow: float) -> float:
        lo, hi = self._jnt_range[WRIST_FLEX]
        return float(np.clip(self._pitch_sum - (lift + elbow), lo, hi))

    def _solve_ik(self, target: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, float]:
        """3-joint damped least squares on gripperframe, wrist_flex coupled to keep pitch."""
        m, ik = self.model, self._ik_data
        ik.qpos[:] = self.data.qpos
        ik.qvel[:] = 0.0
        self._pitch_sum = self.pitch_for(float(target[0]))
        q = np.asarray(start, dtype=np.float64).copy()
        jac = np.zeros((3, m.nv))
        err = float("inf")
        for _ in range(self._ik_iterations):
            ik.qpos[self._qpos_adr[:3]] = q
            ik.qpos[self._qpos_adr[WRIST_FLEX]] = self._wrist_flex_for(q[1], q[2])
            mujoco.mj_kinematics(m, ik)
            e = target - ik.site_xpos[self._eef_site]
            err = float(np.linalg.norm(e))
            if err < 1.0e-5:
                break
            mujoco.mj_comPos(m, ik)
            jac[:] = 0.0
            mujoco.mj_jacSite(m, ik, jac, None, self._eef_site)
            j = jac[:, self._dof_adr[:3]].copy()
            j[:, 1] -= jac[:, self._dof_adr[WRIST_FLEX]]
            j[:, 2] -= jac[:, self._dof_adr[WRIST_FLEX]]
            dq = j.T @ np.linalg.solve(j @ j.T + self._ik_damping ** 2 * np.eye(3), e)
            q = np.clip(q + np.clip(dq, -0.12, 0.12), self._jnt_range[:3, 0], self._jnt_range[:3, 1])
        return q, err

    def _set_arm_qpos(self, q3: np.ndarray, roll: float, grip: float) -> None:
        q = np.asarray([*q3, self._wrist_flex_for(q3[1], q3[2]), roll, grip])
        self.data.qpos[self._qpos_adr] = q
        self.data.qvel[self._dof_adr] = 0.0
        self.data.ctrl[self._act] = q

    # ------------------------------------------------------------- positions
    def eef_position(self) -> np.ndarray:
        return self.data.site_xpos[self._eef_site].copy()

    def grasp_point_position(self) -> np.ndarray:
        """두 jaw 사이, 잡은 큐브 중심이 오는 점 (gripper body에 고정). FSM·관측의 tip_xyz."""
        rot = self.data.xmat[self._gripper_body].reshape(3, 3)
        return self.data.xpos[self._gripper_body] + rot @ self._grasp_local

    def moving_tip_position(self) -> np.ndarray:
        return self.data.site_xpos[self._tip_site].copy()

    def cube_position(self) -> np.ndarray:
        return self.data.xpos[self._cube_body].copy()

    def cube_yaw(self) -> float:
        w, x, y, z = self.data.qpos[self._cube_qpos + 3:self._cube_qpos + 7]
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    def _cube_lin_vel(self) -> np.ndarray:
        return self.data.qvel[self._cube_dof:self._cube_dof + 3].copy()

    def _jaw_contacts(self) -> tuple[bool, bool, bool]:
        fixed = moving = other = False
        for c in self.data.contact[: self.data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if self._cube_geom not in (g1, g2):
                continue
            g = g2 if g1 == self._cube_geom else g1
            if g in self._fixed_jaw_geoms:
                fixed = True
            elif g in self._moving_jaw_geoms:
                moving = True
            elif g != self._floor_geom:
                other = True
        return fixed, moving, other

    def _place_cube(self, xy: np.ndarray, yaw: float) -> None:
        a = self._cube_qpos
        self.data.qpos[a:a + 7] = (xy[0], xy[1], self._cube_center_z,
                                   np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        self.data.qvel[self._cube_dof:self._cube_dof + 6] = 0.0

    # -------------------------------------------------------------- signals
    def _signals(self) -> Signals:
        q = self.data.qpos[self._qpos_adr].copy()
        cube = self.cube_position()
        visible = not self._tracker.grasped   # 잡는 동안 그리퍼에 가려짐 (2.3)
        return Signals(
            q=q,
            tip_xyz=self.grasp_point_position(),
            cube_xy=self._camera_xy(cube) if visible else None,
            cube_yaw=self.cube_yaw() if visible else None,
            grip_close_cmd=self._grip_close_cmd,
            cmd_offset=self.command_offset(q),
        )

    def command_offset(self, q: np.ndarray) -> np.ndarray:
        """명령 목표 − 측정 (Signals.cmd_offset). EEF 위치는 현재 data 기준 (q와 같은 시점)."""
        return np.array([*((self._eef_target - self.eef_position()) * 10.0),
                         self._roll_target - float(q[WRIST_ROLL]), 1.0 if self._grip_close_cmd else -1.0])

    def _camera_xy(self, cube: np.ndarray) -> np.ndarray:
        """카메라 큐브 위치: 에피소드마다 고정 편향(보정 오차) + 매 Step 노이즈."""
        xy = cube[:2].copy()
        if self._dr_enabled:
            xy += self._camera_bias + self.np_random.normal(0.0, float(self._dr["obs_noise_m"]), 2)
        return xy

    def _randomize(self) -> None:
        m, dr = self.model, self._dr
        m.geom_friction[self._cube_geom] = self._nominal_friction
        m.body_mass[self._cube_body] = self._nominal_mass
        m.body_inertia[self._cube_body] = self._nominal_inertia
        self._action_delay = 0
        self._camera_bias = np.zeros(2)
        self._driver = None
        if not self._dr_enabled:
            return
        drv = dr.get("driver")
        # 12/4: 실물 arm_io(30 Hz, 관절 속도 상한) + 서보 가속도 제한 (tools/real_sim.py와 같은 식)
        if drv and self.np_random.uniform() < float(drv.get("prob", 1.0)):
            scale = self.np_random.uniform(*drv.get("vel_scale", [1.0, 1.0]))
            self._driver = {"vel": np.asarray(drv["vel"], dtype=np.float64) * scale,
                            "dt": 1.0 / float(drv.get("hz", 30.0)),
                            "acc": float(self.np_random.uniform(*drv["acc"])) if drv.get("acc") else None}
        rng = self.np_random
        m.geom_friction[self._cube_geom, 0] = self._nominal_friction[0] * rng.uniform(*dr["friction"])
        mass = rng.uniform(*dr["cube_mass_g"]) / 1000.0
        m.body_mass[self._cube_body] = mass
        m.body_inertia[self._cube_body] = self._nominal_inertia * (mass / self._nominal_mass)
        lo, hi = dr["action_delay_steps"]
        self._action_delay = int(rng.integers(lo, hi + 1))
        bias = float(dr["cube_pos_noise_m"])          # 호모그래피 보정 오차 (C 목표 ±5 mm)
        self._camera_bias = rng.uniform(-bias, bias, 2)

    def _driver_substep(self, target: np.ndarray) -> None:
        """물리 한 단계 전: arm_io가 속도 상한만큼 목표에 다가가고, 서보가 가속도 제한으로 따라감."""
        d, dt = self._driver, float(self.model.opt.timestep)
        if d["t"] >= d["next"]:
            d["next"] += d["dt"]
            d["drv"] = d["drv"] + np.clip(target - d["drv"], -d["vel"] * d["dt"], d["vel"] * d["dt"])
        if d["acc"] is None:
            d["servo"] = d["drv"]
        else:
            acc, err = d["acc"], d["drv"] - d["servo"]
            v_des = np.clip(np.sqrt(2 * acc * np.abs(err)) * np.sign(err), -SERVO_SPEED, SERVO_SPEED)
            d["sv"] = d["sv"] + np.clip(v_des - d["sv"], -acc * dt, acc * dt)
            d["servo"] = d["servo"] + d["sv"] * dt
        d["t"] += dt
        self.data.ctrl[self._act] = d["servo"]

    def _truth(self) -> dict[str, Any]:
        fixed, moving, other = self._jaw_contacts()
        q = self.data.qpos[self._qpos_adr]
        return {
            "tip_xyz": self.grasp_point_position(),
            "eef_xyz": self.eef_position(),
            "moving_tip_xyz": self.moving_tip_position(),
            "cube_xyz": self.cube_position(),
            "cube_yaw": self.cube_yaw(),
            "cube_lin_vel": self._cube_lin_vel(),
            "grip_open": grip_open_ratio(float(q[GRIPPER]), self._open_rad, self._closed_rad),
            "wrist_roll": float(q[WRIST_ROLL]),
            "pan": float(q[0]),
            "grip_close_cmd": bool(self._grip_close_cmd),
            "left_jaw_contact": fixed,     # 고정 jaw (gripper body)
            "right_jaw_contact": moving,   # 움직이는 jaw
            "any_gripper_contact": fixed or moving or other,
            "surface_z": self._surface_z,
            "goal_xy": self._goal_xy.copy(),
        }

    def _failure_state(self, cube: np.ndarray) -> tuple[bool, Optional[str]]:
        if np.any(cube[:2] < self._cube_low) or np.any(cube[:2] > self._cube_high):
            return True, "out_of_bounds"
        if cube[2] < self._min_cube_z or cube[2] > self._max_cube_z:
            return True, "invalid_height"
        return False, None

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)
        self._randomize()
        q3 = self._initial_qpos[:3].copy()
        # 바닥과 겹치지 않도록 정적 IK로 home 자세를 먼저 잡는다 (물리 없이 qpos 직접 설정)
        for _ in range(4):
            self._set_arm_qpos(q3, 0.0, self._open_rad)
            mujoco.mj_forward(self.model, self.data)
            q3, err = self._solve_ik(self._home_eef, q3)
        if err > 1.0e-3:
            raise RuntimeError(f"home_eef_xyz unreachable (IK error {err * 1000:.1f} mm)")
        self._set_arm_qpos(q3, 0.0, self._open_rad)

        xy = np.asarray(options.get("cube_xy", [
            self.np_random.uniform(*self._spawn["x"]),
            self.np_random.uniform(*self._spawn["y"]),
        ]), dtype=np.float64)
        yaw = float(options.get("cube_yaw", self.np_random.uniform(*self._spawn["yaw"])))
        self._place_cube(xy, yaw)
        mujoco.mj_forward(self.model, self.data)

        self.data.time = 0.0
        self._eef_target = self.eef_position()
        self._roll_target = 0.0
        self._grip_close_cmd = False
        self._elapsed_steps = 0
        self._max_stage = 0
        self._bonus_stage = 0
        self._drops = 0
        self._last_ik_error = 0.0
        self._ik_rejected = False
        self._tracker.reset()
        self._judge.reset()
        # 서보 지연: 명령(ctrl)을 action_delay Step 늦게 적용
        self._ctrl_queue = deque([self.data.ctrl[self._act].copy()] * (self._action_delay + 1))
        if self._driver is not None:
            d = self._driver
            d["t"], d["next"] = 0.0, float(self.np_random.uniform(0.0, d["dt"]))
            d["drv"] = self.data.ctrl[self._act].copy()
            d["servo"] = d["drv"].copy()
            d["sv"] = np.zeros_like(d["drv"])
        sig = self._signals()
        self._tracker.update(sig)
        obs = build_observation(sig, self._tracker, self.cfg)
        return obs, self._info(False, None, {}, 0.0)

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (5,):
            raise ValueError(f"action must have shape (5,), got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action contains NaN or infinity")
        action = np.clip(action, -1.0, 1.0)

        reward, terms = 0.0, {}
        for _ in range(self._action_repeat):   # 같은 행동을 action_repeat Tick 동안 (보상은 합)
            sig, r, t, success, failure_reason, terminated, truncated = self._tick(action)
            reward += r
            for k, v in t.items():
                terms[k] = terms.get(k, 0.0) + v
            if terminated or truncated:
                break
        obs = build_observation(sig, self._tracker, self.cfg)
        return obs, float(reward), terminated, truncated, self._info(success, failure_reason, terms, float(reward))

    def _tick(self, action: np.ndarray):
        """제어 1 Tick (50 ms): 목표 누적 → IK → 지연 큐 → 물리 → FSM·보상."""
        # EEF 목표 = 직전 목표 + Δ (측정 위치가 아니라 목표를 누적, 2.7)
        previous_target = self._eef_target.copy()
        target = np.clip(previous_target + action[:3] * self._action_scale,
                         self._eef_low, self._eef_high)
        current = self.data.qpos[self._qpos_adr[:3]].copy()
        q3, err = self._solve_ik(target, current)
        self._last_ik_error = err
        self._ik_rejected = err > self._max_accepted_ik_error
        if self._ik_rejected:
            target = previous_target            # 도달 불가 목표는 누적하지 않는다
            q3, _ = self._solve_ik(target, current)
        self._eef_target = target
        q3 = np.clip(q3, current - self._max_joint_delta, current + self._max_joint_delta)

        lo, hi = self._jnt_range[WRIST_ROLL]
        self._roll_target = float(np.clip(self._roll_target + action[3] * self._roll_scale, lo, hi))
        self._grip_close_cmd = bool(action[4] > 0.0)
        command = np.array([*q3, self._wrist_flex_for(q3[1], q3[2]), self._roll_target,
                            self._closed_rad if self._grip_close_cmd else self._open_rad])
        self._ctrl_queue.append(command)
        while len(self._ctrl_queue) > self._action_delay + 1:
            self._ctrl_queue.popleft()
        self.data.ctrl[self._act] = self._ctrl_queue[0]

        for _ in range(self._frame_skip):      # 접촉해도 끝까지 (3.1-4)
            if self._driver is not None:
                self._driver_substep(self._ctrl_queue[0])
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._elapsed_steps += 1

        prev_stage = int(self._tracker.stage)
        sig = self._signals()
        stage = int(self._tracker.update(sig))
        if self._tracker.stage_changed < 0:
            self._drops += 1
        self._max_stage = max(self._max_stage, stage)

        truth = self._truth()
        truth["bonus_stage"] = self._bonus_stage   # 이미 단계 보너스를 받은 최고 단계 (reward_fsm)
        success = bool(self._judge.update(truth))
        failure, failure_reason = self._failure_state(truth["cube_xyz"])
        terminated = bool(success or failure)
        truncated = bool(self._elapsed_steps >= self._max_steps and not terminated)
        if truncated:
            failure_reason = "timeout"
        reward, terms = self._reward_function(stage, prev_stage, truth, success, failure, self.cfg)
        if terms.get("r_bonus", 0.0) > 0.0:
            self._bonus_stage = stage
        return sig, float(reward), terms, success, failure_reason, terminated, truncated

    def _info(self, success: bool, failure_reason: Optional[str],
              terms: dict[str, float], reward: float) -> dict[str, Any]:
        info = {
            "stage": int(self._tracker.stage),
            "stage_changed": int(self._tracker.stage_changed),
            "max_stage": int(self._max_stage),
            "success": bool(success),
            "failure_reason": failure_reason,
            "lifted_flag": bool(getattr(self._judge, "lifted_flag", False)),
            "hold_count": int(getattr(self._judge, "hold_count", 0)),
            "drops": int(self._drops),
            "sim_time": self._elapsed_steps * self.model.opt.timestep * self._frame_skip,
            "is_success": bool(success),          # SB3 호환
            # 디버깅용 (B의 로그는 위 키만 쓴다)
            "cube_xyz": self.cube_position(),
            "tip_xyz": self.grasp_point_position(),
            "eef_xyz": self.eef_position(),
            "eef_target": self._eef_target.copy(),
            "grasped": bool(self._tracker.grasped),
            "ik_error": float(self._last_ik_error),
            "ik_rejected": bool(self._ik_rejected),
        }
        for name, value in terms.items():
            info[name if name.startswith("r_") else f"r_{name}"] = float(value)
        info["r_total"] = float(reward)
        return info

    # ------------------------------------------------------------- render
    def render(self) -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera="top_view")
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
