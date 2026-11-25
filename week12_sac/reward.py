"""Design the reward from the positions before and after one action."""

import numpy as np

# 12조 설계: "손끝을 초록 큐브 뒤(파랑 반대편) 준비점으로 보낸 뒤, 초록을 파랑 쪽으로 밀어 붙인다."
# 피하고 싶은 행동: 큐브를 옆/반대로 밀어 작업영역 밖으로 내보내기, 근처에서 시간만 끌기.
BEHIND_M = 0.03        # 준비점 = 초록 중심 - 3 cm * (초록→파랑 단위벡터), config behind_distance_m와 같음
W_APPROACH = 20.0      # 손끝→준비점 거리 1 cm 감소당 +0.2
W_PUSH = 50.0          # 초록→파랑 거리 1 cm 감소당 +0.5 (실제 밀기를 더 크게)
TIME_COST = 0.01       # Step마다 -0.01, 빨리 끝내도록
SUCCESS_BONUS = 10.0   # 두 큐브 접촉
FAILURE_PENALTY = 5.0  # 큐브 이탈


def _prepush_point(p: dict) -> np.ndarray:
    green, blue = p["green_xyz"], p["blue_xyz"]
    direction = blue[:2] - green[:2]
    direction = direction / max(float(np.linalg.norm(direction)), 1.0e-9)
    return np.array([*(green[:2] - BEHIND_M * direction), green[2]])


def _tip_to_prepush(p: dict) -> float:
    return float(np.linalg.norm(p["tip_xyz"] - _prepush_point(p)))


def _green_to_blue(p: dict) -> float:
    return float(np.linalg.norm(p["green_xyz"][:2] - p["blue_xyz"][:2]))


def week12_reward(step: dict) -> tuple[float, dict[str, float]]:
    """Return the total reward and the scores that make up that total.

    before / after contain eef_xyz (gripperframe), tip_xyz (moving_fingertip),
    green_xyz and blue_xyz (cube centers). All are XYZ arrays in base_link,
    in meters. Action is the normalized XYZ request, not displacement.
    success and failure are booleans determined by the environment.
    """
    before, after = step["before"], step["after"]
    terms = {
        "approach": W_APPROACH * (_tip_to_prepush(before) - _tip_to_prepush(after)),
        "push": W_PUSH * (_green_to_blue(before) - _green_to_blue(after)),
        "time": -TIME_COST,
        "success": SUCCESS_BONUS if step["success"] else 0.0,
        "failure": -FAILURE_PENALTY if step["failure"] else 0.0,
    }
    terms = {name: float(value) for name, value in terms.items()}
    return sum(terms.values()), terms


if __name__ == "__main__":
    # 한 Step 예시: 손끝이 준비점에 1 cm 다가가고, 초록이 파랑 쪽으로 1 cm 이동
    z = 0.0077
    before = {"tip_xyz": np.array([0.25, 0.0, z]), "eef_xyz": np.zeros(3),
              "green_xyz": np.array([0.30, 0.0, z]), "blue_xyz": np.array([0.37, 0.0, z])}
    after = {"tip_xyz": np.array([0.26, 0.0, z]), "eef_xyz": np.zeros(3),
             "green_xyz": np.array([0.31, 0.0, z]), "blue_xyz": np.array([0.37, 0.0, z])}
    total, terms = week12_reward({"before": before, "after": after, "action": np.zeros(3),
                                  "success": False, "failure": False})
    print(terms, total)
    # 준비점도 초록과 함께 1 cm 이동 → 손끝-준비점 거리 변화 0 → approach 0
    assert abs(terms["approach"]) < 1e-9 and abs(terms["push"] - 0.5) < 1e-9
    assert abs(total - 0.49) < 1e-9
    print("reward self-check OK")
