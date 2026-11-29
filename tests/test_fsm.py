"""fsm.py 단위 테스트 (MuJoCo 없이, Signals만으로). 실물도 같은 코드를 쓰므로 동작을 여기서 고정한다.

    python -m pytest tests/test_fsm.py -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from pickplace.fsm import Signals, Stage, StageTracker, grip_open_ratio, jaw_yaw, wrap90
from pickplace.observation import OBSERVATION_SIZE, build_observation

CFG = yaml.safe_load((Path(__file__).absolute().parents[1] / "config.yaml").read_text(encoding="utf-8"))
SURF = CFG["task"]["surface_z_m"]
H = CFG["task"]["object"]["half_size_m"]
OPEN = CFG["advanced"]["gripper"]["open_rad"]
CLOSED = CFG["advanced"]["gripper"]["closed_rad"]
OFFSET = CFG["fsm"]["wrist_roll_yaw_offset_rad"]
HYST = CFG["fsm"]["hysteresis_steps"]
CUBE = np.array([0.30, 0.02])
HOLD_RAD = 0.06          # 시뮬에서 큐브를 쥐었을 때 그리퍼 각


def sig(tip, grip_rad=OPEN, close=False, cube_xy=CUBE, cube_yaw=0.0, pan=0.0, roll=None):
    roll = OFFSET + pan + (cube_yaw or 0.0) if roll is None else roll   # 기본: jaw가 큐브에 정렬됨
    q = np.array([pan, 0.0, 0.0, 0.0, roll, grip_rad])
    return Signals(q=q, tip_xyz=np.asarray(tip, float),
                   cube_xy=None if cube_xy is None else np.asarray(cube_xy, float),
                   cube_yaw=cube_yaw, grip_close_cmd=close)


def run(tracker, s, n):
    for _ in range(n):
        tracker.update(s)
    return tracker.stage


def to_lift(tr):
    """APPROACH → GRASP → LIFT 까지 진행 (잡은 상태로 끝남)."""
    above = [*CUBE, SURF + H + 0.03]
    at = [*CUBE, SURF + H]
    assert run(tr, sig(above), HYST) == Stage.GRASP
    # 첫 Step은 그리퍼가 아직 움직이는 중(열림→쥔 각)이라 잡음으로 안 봄 → HYST + 1
    assert run(tr, sig(at, HOLD_RAD, True, cube_xy=None), HYST) == Stage.GRASP
    assert run(tr, sig(at, HOLD_RAD, True, cube_xy=None), 1) == Stage.LIFT


# ----------------------------------------------------------------- helpers
def test_wrap90_period():
    for a in np.linspace(-4, 4, 41):
        assert -np.pi / 4 <= wrap90(a) < np.pi / 4
        assert wrap90(a) == pytest.approx(wrap90(a + np.pi / 2), abs=1e-9)


def test_grip_open_ratio_bounds():
    assert grip_open_ratio(OPEN, OPEN, CLOSED) == 1.0
    assert grip_open_ratio(CLOSED, OPEN, CLOSED) == 0.0
    assert grip_open_ratio(5.0, OPEN, CLOSED) == 1.0
    held = grip_open_ratio(HOLD_RAD, OPEN, CLOSED)
    assert held > CFG["fsm"]["gripper_hold_min"]          # 쥐고 있으면 grasped 판정이 나야 함


def test_jaw_yaw_includes_pan():
    q = np.array([0.2, 0, 0, 0, 0.5, 0])
    assert jaw_yaw(q, OFFSET) == pytest.approx(0.5 - 0.2 - OFFSET)


# -------------------------------------------------------------- transitions
def test_approach_needs_hysteresis():
    tr = StageTracker(CFG)
    above = [*CUBE, SURF + H + 0.03]
    run(tr, sig(above), HYST - 1)
    assert tr.stage == Stage.APPROACH
    tr.update(sig(above))
    assert tr.stage == Stage.GRASP and tr.stage_changed == 1


def test_approach_counter_resets_when_condition_breaks():
    tr = StageTracker(CFG)
    above, far = [*CUBE, 0.05], [0.25, 0.0, 0.05]
    run(tr, sig(above), HYST - 1)
    tr.update(sig(far))
    run(tr, sig(above), HYST - 1)
    assert tr.stage == Stage.APPROACH


def test_approach_blocked_by_yaw_misalignment():
    tr = StageTracker(CFG)
    above = [*CUBE, 0.05]
    run(tr, sig(above, roll=OFFSET + 0.4), 10)       # 23° 틀어짐
    assert tr.stage == Stage.APPROACH


def test_approach_yaw_uses_90deg_symmetry_and_pan():
    tr = StageTracker(CFG)
    above = [*CUBE, 0.05]
    # 큐브 yaw 0, 팔이 0.3 rad 돌아가 있고 roll은 90° + pan 보정 → 정렬된 것으로 봐야 함
    run(tr, sig(above, pan=0.3, roll=0.3 + OFFSET + np.pi / 2), HYST)
    assert tr.stage == Stage.GRASP
    # pan을 무시한 roll이면 0.3 rad(17°) 틀어짐 → 통과하면 안 됨
    tr2 = StageTracker(CFG)
    run(tr2, sig(above, pan=0.3, roll=OFFSET), 10)
    assert tr2.stage == Stage.APPROACH


def test_approach_without_detection_never_advances():
    tr = StageTracker(CFG)
    run(tr, sig([*CUBE, 0.05], cube_xy=None, cube_yaw=None), 10)
    assert tr.stage == Stage.APPROACH


def test_full_sequence_to_hold():
    tr = StageTracker(CFG)
    to_lift(tr)
    goal = np.array(CFG["advanced"]["goal_xy"])
    lifted = [*CUBE, SURF + H + 0.03]
    assert run(tr, sig(lifted, HOLD_RAD, True, cube_xy=None), HYST) == Stage.TRANSPORT
    over_goal = [*goal, SURF + H + 0.03]
    assert run(tr, sig(over_goal, HOLD_RAD, True, cube_xy=None), HYST) == Stage.PLACE
    # 놓고 위로 빠짐 (열기 명령, 완전 열림, 손끝이 윗면 + 15 mm 이상)
    retreat = [*goal, SURF + 2 * H + 0.02]
    assert run(tr, sig(retreat, OPEN, False, cube_xy=goal), HYST) == Stage.HOLD
    assert run(tr, sig(retreat, OPEN, False, cube_xy=goal), 50) == Stage.HOLD   # 마지막 단계에서 멈춤


def test_lift_requires_height():
    tr = StageTracker(CFG)
    to_lift(tr)
    low = [*CUBE, SURF + H + 0.010]                    # 밑면 10 mm < 20 mm
    assert run(tr, sig(low, HOLD_RAD, True, cube_xy=None), 10) == Stage.LIFT


def test_drop_returns_to_grasp_once():
    tr = StageTracker(CFG)
    to_lift(tr)
    tip = [*CUBE, SURF + H + 0.03]
    changes = []
    for _ in range(HYST + 3):
        tr.update(sig(tip, CLOSED, True, cube_xy=None))   # 닫기 명령인데 완전히 닫힘 = 놓침
        changes.append(tr.stage_changed)
    assert tr.stage == Stage.GRASP
    assert changes.count(-1) == 1


def test_open_gripper_in_grasp_is_not_grasped():
    tr = StageTracker(CFG)
    run(tr, sig([*CUBE, 0.05]), HYST)
    run(tr, sig([*CUBE, SURF + H], OPEN, False), 10)
    assert tr.stage == Stage.GRASP and not tr.grasped


# ------------------------------------------------------- cube estimate (2.5)
def test_estimate_follows_camera_then_tip():
    tr = StageTracker(CFG)
    tr.update(sig([0.25, 0, 0.05]))
    np.testing.assert_allclose(tr.cube_xyz_est, [*CUBE, SURF + H])
    run(tr, sig([*CUBE, 0.05]), HYST)                       # → GRASP
    tip0 = np.array([CUBE[0] + 0.001, CUBE[1], SURF + H + 0.002])
    tr.update(sig(tip0, HOLD_RAD, True))                    # 닫히는 중 (아직 안 멈춤)
    assert not tr.grasped
    tr.update(sig(tip0, HOLD_RAD, True, cube_xy=None))      # 멈춤 = 잡은 Step: 오프셋 고정
    assert tr.grasped
    offset = np.array([*CUBE, SURF + H]) - tip0
    tip1 = tip0 + [0.05, 0.01, 0.03]
    tr.update(sig(tip1, HOLD_RAD, True, cube_xy=None))
    np.testing.assert_allclose(tr.cube_xyz_est, tip1 + offset)


def test_estimate_holds_last_value_when_lost():
    tr = StageTracker(CFG)
    tr.update(sig([0.25, 0, 0.05], cube_yaw=0.3))
    tr.update(sig([0.25, 0, 0.05], cube_xy=None, cube_yaw=None))
    np.testing.assert_allclose(tr.cube_xyz_est, [*CUBE, SURF + H])
    assert tr.cube_yaw_est == pytest.approx(0.3)


def test_reset_clears_state():
    tr = StageTracker(CFG)
    to_lift(tr)
    tr.reset()
    assert tr.stage == Stage.APPROACH and not tr.grasped and tr.stage_changed == 0


# ---------------------------------------------------------- observation (2.6)
def test_observation_layout():
    tr = StageTracker(CFG)
    s = sig([0.25, 0.01, 0.05], cube_yaw=0.2)
    tr.update(s)
    obs = build_observation(s, tr, CFG)
    assert obs.shape == (OBSERVATION_SIZE,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs[6:9], [0.25, 0.01, 0.05], atol=1e-6)
    np.testing.assert_allclose(obs[9:12], [*CUBE, SURF + H], atol=1e-6)
    np.testing.assert_allclose(obs[12:14], [0.0, 1.0], atol=1e-6)      # jaw가 큐브에 정렬됨 → 오차 0
    s_mis = sig([0.25, 0.01, 0.05], cube_yaw=0.2, roll=OFFSET + 0.2 + 0.1)  # 0.1 rad 틀어짐
    obs_mis = build_observation(s_mis, tr, CFG)
    np.testing.assert_allclose(obs_mis[12:14], [np.sin(0.4), np.cos(0.4)], atol=1e-6)
    np.testing.assert_allclose(obs[14:16], CFG["advanced"]["goal_xy"], atol=1e-6)
    assert obs[16] == pytest.approx(1.0)
    assert obs[17:23].tolist() == [1, 0, 0, 0, 0, 0]


def test_observation_yaw_is_90deg_invariant():
    tr = StageTracker(CFG)
    a = build_observation(*(lambda s: (s, (tr.update(s), tr)[1]))(sig([0.25, 0, 0.05], cube_yaw=0.2)), CFG)
    tr2 = StageTracker(CFG)
    s2 = sig([0.25, 0, 0.05], cube_yaw=0.2 + np.pi / 2)
    tr2.update(s2)
    b = build_observation(s2, tr2, CFG)
    np.testing.assert_allclose(a[12:14], b[12:14], atol=1e-6)


# ------------------------------------------------ 11/27: grasped 속이기 방지
def _closing(tr, tip, angles):
    for a in angles:
        tr.update(sig(tip, a, True))


def test_closing_through_band_is_not_grasped():
    """닫히는 도중 개도 범위를 지나가는 것만으로는 잡은 게 아니다 (튜닝 학습에서 발견된 속임수)."""
    tr = StageTracker(CFG)
    at = [*CUBE, SURF + H]
    run(tr, sig([*CUBE, 0.05]), HYST)
    _closing(tr, at, [0.69, 0.47, 0.22, -0.04, -0.17, -0.175])     # 시뮬에서 빈손으로 닫을 때 실제 각
    assert tr.stage == Stage.GRASP and not tr.grasped


def test_stalled_wide_open_is_not_grasped():
    tr = StageTracker(CFG)
    at = [*CUBE, SURF + H]
    run(tr, sig([*CUBE, 0.05]), HYST)
    run(tr, sig(at, 0.6, True), 10)            # grip_open ≈ 0.79 > hold_max
    assert tr.stage == Stage.GRASP and not tr.grasped


def test_grasp_far_from_cube_is_not_grasped():
    tr = StageTracker(CFG)
    run(tr, sig([*CUBE, 0.05]), HYST)
    far = [CUBE[0] + 0.05, CUBE[1], SURF + H]
    run(tr, sig(far, HOLD_RAD, True), 10)
    assert tr.stage == Stage.GRASP and not tr.grasped


def test_grasp_stays_while_servo_moves_slightly():
    """잡은 뒤 그리퍼 각이 조금씩 움직여도(멈춤 아님) grasped 유지 + 추정은 손끝을 계속 따라감 (9차 학습 버그)."""
    tr = StageTracker(CFG)
    to_lift(tr)
    tip = np.array([*CUBE, SURF + H])
    offset = tr.cube_xyz_est - tip
    for k in range(6):
        tip = tip + [0.0, 0.0, 0.004]
        angle = HOLD_RAD + (0.03 if k % 2 else -0.03)        # 한 Step 변화 0.06 rad > stall 0.02
        tr.update(sig(tip, angle, True, cube_xy=None))
        assert tr.grasped
        np.testing.assert_allclose(tr.cube_xyz_est, tip + offset)


@pytest.mark.parametrize("to_transport", [False, True])
def test_opening_gripper_in_lift_or_transport_returns_to_grasp(to_transport):
    """LIFT/TRANSPORT 중 그리퍼를 열어 놓치면 GRASP로 복귀 (10차 학습: 열어서 놓친 뒤 LIFT에 갇혀 큐브를 밀어냄)."""
    tr = StageTracker(CFG)
    to_lift(tr)
    tip = [*CUBE, SURF + H + 0.03]
    if to_transport:
        assert run(tr, sig(tip, HOLD_RAD, True, cube_xy=None), HYST) == Stage.TRANSPORT
    assert run(tr, sig(tip, OPEN, False, cube_xy=CUBE), HYST - 1) != Stage.GRASP   # hysteresis 전엔 유지
    assert run(tr, sig(tip, OPEN, False, cube_xy=CUBE), 1) == Stage.GRASP


def test_camera_estimate_is_smoothed():
    """카메라 추정 EMA (11/29: DR 노이즈 3 mm/Step에서 정책이 흔들리는 추정을 쫓음). 첫 검출은 그대로."""
    cfg = {**CFG, "fsm": {**CFG["fsm"], "camera_ema_alpha": 0.3}}
    tr = StageTracker(cfg)
    far = [0.25, -0.05, SURF + H + 0.05]
    tr.update(sig(far, cube_xy=CUBE))
    np.testing.assert_allclose(tr.cube_xyz_est[:2], CUBE)
    rng = np.random.default_rng(0)
    est = []
    for _ in range(300):
        tr.update(sig(far, cube_xy=CUBE + rng.normal(0.0, 0.003, 2)))
        est.append(tr.cube_xyz_est[:2].copy())
    assert np.std(np.asarray(est) - CUBE) < 0.0018        # 원래 3 mm → α=0.3이면 약 1.3 mm
    # 큐브가 옮겨지면 몇 Step 안에 따라감
    moved = CUBE + [0.02, 0.0]
    for _ in range(15):
        tr.update(sig(far, cube_xy=moved))
    np.testing.assert_allclose(tr.cube_xyz_est[:2], moved, atol=0.0005)


def test_camera_ema_default_is_off():
    cfg = {**CFG, "fsm": {k: v for k, v in CFG["fsm"].items() if k != "camera_ema_alpha"}}
    tr = StageTracker(cfg)
    far = [0.25, -0.05, SURF + H + 0.05]
    tr.update(sig(far, cube_xy=CUBE))
    tr.update(sig(far, cube_xy=CUBE + [0.01, 0.0]))
    np.testing.assert_allclose(tr.cube_xyz_est[:2], CUBE + [0.01, 0.0])
