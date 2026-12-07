"""공식 성공 판정의 경계와 MuJoCo 집기·밀기 궤적."""

import numpy as np
import pytest

from pickplace.env import PickPlaceEnv
from tests.scripted_policy import ScriptedPolicy, in_goal


@pytest.fixture
def env():
    with PickPlaceEnv(domain_rand=False) as simulation:
        yield simulation


@pytest.mark.parametrize("seed", range(10))
def test_scripted_pick_succeeds(env, seed):
    env.reset(seed=seed)
    policy = ScriptedPolicy(env)
    while True:
        _, _, terminated, truncated, info = env.step(policy())
        if terminated or truncated:
            break
    assert info["success"] and info["lifted_flag"]
    assert info["hold_count"] == env.cfg["advanced"]["hold_steps"]


def test_pushed_cube_rests_in_goal_without_success(env):
    # 작업판에서 큐브에 수평 외력을 가해 목표 안으로 보낸다.
    env.reset(seed=0, options={"cube_xy": [0.30, 0], "cube_yaw": 0})
    assert not in_goal(env)
    for step in range(env.cfg["task"]["episode"]["max_steps"]):
        env.data.xfrc_applied[env._cube_body, 0] = 0.14 if 5 <= step < 8 else 0.0
        _, _, terminated, truncated, info = env.step(np.zeros(5))
        assert not info["success"] and not info["lifted_flag"]
        if terminated or truncated:
            break
    assert in_goal(env) and np.linalg.norm(env._cube_lin_vel()) < 0.01
    assert truncated and info["failure_reason"] == "timeout"


def test_hold_requires_uninterrupted_release_and_all_four_corners(env):
    env.reset(seed=0)
    judge = env._judge
    truth = env._truth()
    h = env.cfg["task"]["object"]["half_size_m"]
    floor = truth["surface_z"]
    truth.update(cube_xyz=np.array([*truth["goal_xy"], floor + h + 0.011]),
                 left_jaw_contact=True, right_jaw_contact=False, any_gripper_contact=True)
    assert not judge.update(truth) and not judge.lifted_flag
    truth["right_jaw_contact"] = True
    assert not judge.update(truth) and judge.lifted_flag

    truth.update(left_jaw_contact=False, right_jaw_contact=False, any_gripper_contact=False,
                 cube_yaw=np.pi / 4, cube_lin_vel=np.zeros(3), grip_open=1.0)
    truth["cube_xyz"][2] = floor + h
    for _ in range(judge.hold_steps - 1):
        assert not judge.update(truth)
    truth["cube_xyz"][0] += 0.010  # 중심은 안이지만 회전한 모서리는 밖이다.
    assert not judge.update(truth) and judge.hold_count == 0
    truth["cube_xyz"][0] -= 0.010
    truth["grip_open"] = 0.89
    assert not judge.update(truth) and judge.hold_count == 0
    truth["grip_open"] = 1.0
    truth["any_gripper_contact"] = True
    assert not judge.update(truth) and judge.hold_count == 0
    truth["any_gripper_contact"] = False
    truth["cube_lin_vel"][0] = 0.01
    assert not judge.update(truth) and judge.hold_count == 0
    truth["cube_lin_vel"][0] = 0.0
    for _ in range(judge.hold_steps - 1):
        assert not judge.update(truth)
    assert judge.update(truth)
    env.reset(seed=1)
    assert not judge.lifted_flag and judge.hold_count == 0
