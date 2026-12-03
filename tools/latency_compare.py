"""지연을 줄이는 옵션이 정책 성공률을 얼마나 바꾸는지 시뮬로 비교 (담당 A, 12/3).

tools/real_sim.py의 실물 흉내 조건(센서 주기·처짐·그리퍼 0점·카메라·물리 DR)은 모두 켠 채,
서보 쪽 조건만 바꿔 같은 30판을 돌린다.

  전송 지연     명령이 드라이버에 닿기까지 (50 ms Step). 12/2 계단 응답과 맞춰 보면 드라이버 모델을 넣었을 때 1~2 Step
  드라이버      arm_io가 목표를 30 Hz로 관절 속도 상한까지만 따라감 (old = 0.35~0.6 rad/s, new = 2~3 rad/s)
  서보 가속도   STS 가속도 레지스터 (old 30 ≈ 4.6 rad/s², new 100 ≈ 15 rad/s²)

  python tools/latency_compare.py --policy <zip> --config <yaml> [--scripted] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from pickplace.env import PickPlaceEnv  # noqa: E402
import real_sim as R  # noqa: E402

CASES = [
    ("지금까지의 시뮬 가정 (지연 3, 드라이버 없음)", dict(delay=3, **R.DRV_OFF)),
    ("12/2 실물 재현 (지연 2 + old 드라이버)", dict(delay=2, **R.DRV_OLD)),
    ("속도 상한만 올림 (지연 2, 가속도 old)", dict(delay=2, drv_vel=R.DRV_NEW["drv_vel"], drv_hz=30.0, servo_acc=R.DRV_OLD["servo_acc"])),
    ("12/3 수정 전부 (지연 2 + new 드라이버)", dict(delay=2, **R.DRV_NEW)),
    ("수정 + 전송 지연 1 Step", dict(delay=1, **R.DRV_NEW)),
    ("수정 + 전송 지연 0", dict(delay=0, **R.DRV_NEW)),
    ("드라이버 없음 + 지연 0 (상한)", dict(delay=0, **R.DRV_OFF)),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=R.DEFAULT_SEEDS)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.scripted:
        ctl = R.ScriptedController(a.config)
        name = "규칙 기반"
    else:
        ctl = R.PolicyController(a.policy, a.config)
        name = a.policy
    robot = PickPlaceEnv(config_path=a.config, domain_rand=True)
    out = {"target": name, "config": a.config, "results": []}
    print(f"대상: {name}", flush=True)
    t0 = time.time()
    for label, delta in CASES:
        p = {**R.REAL, **delta}
        r = R.evaluate(ctl, robot, a.seeds, p)
        print(f"  {label:<36} {r['success']:2d}/{r['n']}  최고 단계 {r['stages']}", flush=True)
        out["results"].append({"label": label, "params": p, "success": r["success"], "n": r["n"], "stages": r["stages"]})
    print(f"({time.time() - t0:.0f}초)")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
