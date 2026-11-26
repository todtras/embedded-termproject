"""23D policy observation (팀가이드 2.6). 시뮬과 실물이 그대로 import 한다."""

from __future__ import annotations

from gymnasium import spaces
import numpy as np

from .fsm import NUM_STAGES, Signals, StageTracker

OBSERVATION_SIZE = 23
OBSERVATION_LAYOUT = {
    "joint_positions": (0, 6),
    "tip_xyz": (6, 9),
    "cube_xyz_est": (9, 12),
    "cube_yaw_sin_cos_4x": (12, 14),
    "goal_xy": (14, 16),
    "grip_open": (16, 17),
    "stage_one_hot": (17, 23),
}


def observation_space() -> spaces.Box:
    return spaces.Box(low=-10.0, high=10.0, shape=(OBSERVATION_SIZE,), dtype=np.float32)


def build_observation(sig: Signals, tracker: StageTracker, cfg: dict) -> np.ndarray:
    psi = tracker.cube_yaw_est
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
    if not np.all(np.isfinite(vector)):
        raise RuntimeError("observation contains NaN or infinity")
    return vector.astype(np.float32)
