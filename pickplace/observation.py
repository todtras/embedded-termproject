"""23D policy observation (팀가이드 2.6). 시뮬과 실물이 그대로 import 한다."""

from __future__ import annotations

from gymnasium import spaces
import numpy as np

from .fsm import NUM_STAGES, Signals, StageTracker, jaw_yaw

OBSERVATION_SIZE = 23
OBSERVATION_LAYOUT = {
    "joint_positions": (0, 6),
    "tip_xyz": (6, 9),
    "cube_xyz_est": (9, 12),
    "yaw_error_sin_cos_4x": (12, 14),
    "goal_xy": (14, 16),
    "grip_open": (16, 17),
    "stage_one_hot": (17, 23),
}


COMMAND_SIZE = 5     # observation.include_command가 켜지면 뒤에 붙는 Signals.cmd_offset


def include_command(cfg: dict | None) -> bool:
    return bool(((cfg or {}).get("observation") or {}).get("include_command", False))


def observation_size(cfg: dict | None = None) -> int:
    return OBSERVATION_SIZE + (COMMAND_SIZE if include_command(cfg) else 0)


def observation_space(cfg: dict | None = None) -> spaces.Box:
    return spaces.Box(low=-10.0, high=10.0, shape=(observation_size(cfg),), dtype=np.float32)


def build_observation(sig: Signals, tracker: StageTracker, cfg: dict) -> np.ndarray:
    # 11/28: 큐브 yaw 대신 "jaw yaw − 큐브 yaw" (정렬 오차). 4차까지 정책이 관절각에서 jaw yaw를 직접 계산해야 해서
    # 손목 정렬을 못 배우고 APPROACH에 머묾. 차이를 주면 sin 부호가 곧 roll 방향. 실물에서도 q와 카메라 yaw로 계산.
    psi = jaw_yaw(sig.q, float(cfg["fsm"]["wrist_roll_yaw_offset_rad"])) - tracker.cube_yaw_est
    stage = np.zeros(NUM_STAGES, dtype=np.float64)
    stage[int(tracker.stage)] = 1.0
    vector = np.concatenate((
        np.asarray(sig.q, dtype=np.float64),
        np.asarray(sig.tip_xyz, dtype=np.float64),
        tracker.cube_xyz_est,
        [np.sin(4.0 * psi), np.cos(4.0 * psi)],
        np.asarray(cfg["advanced"]["goal_xy"], dtype=np.float64),
        [tracker.grip_open],
        stage,
    ))
    if vector.shape != (OBSERVATION_SIZE,):
        raise RuntimeError(f"unexpected observation shape: {vector.shape}")
    if include_command(cfg):
        if sig.cmd_offset is None:
            raise RuntimeError("observation.include_command인데 Signals.cmd_offset이 없음")
        vector = np.concatenate((vector, np.asarray(sig.cmd_offset, dtype=np.float64)))
    if not np.all(np.isfinite(vector)):
        raise RuntimeError("observation contains NaN or infinity")
    return vector.astype(np.float32)
