# 12/2 실물 시험용 정책

| 폴더 | 학습 | 시뮬 평가 (30판) |
|---|---|---|
| **`dr_mild_2m`** | DR 약하게 (dr_mild와 같음), **200만 Step** | **27/30** (약한 DR 시뮬), 17/30 (전체 DR 시뮬). **오늘 1순위** |
| `dr_best` | DR 켬 (카메라 편향 ±5 mm, 지연 0~2 Step, 마찰·무게), 120만 Step | 15/30 (전체 DR 시뮬). 3순위 |
| `dr_mild` | DR 약하게 (카메라 편향 ±2.5 mm, 지연 0~1 Step, 마찰·무게), 120만 Step | 24/30 (같은 약한 DR 시뮬). 2순위 |
| `nodr_best` | DR 없음, 120만 Step | 27/30 (DR 없는 시뮬) |

```
python tools/real_policy.py run --policy policies/20261202/dr_best/policy_final.zip --config policies/20261202/dr_best/config.yaml
```
(그림자 모드. 실제 실행은 `--live --go-home` 추가. 자세한 건 `tools/README_real_measure.md`)

## 오늘(12/2) 돌려볼 순서

1. **`dr_mild_2m` 먼저** — 약한 DR 90%, 전체 DR에서도 57%로 다른 후보를 모두 이김. 실측 오차가 커도 이걸로 시작.
2. `dr_mild_2m`이 잡기 전에 자주 헤매거나 이상하면 → **`dr_mild`** (80%) → **`dr_best`** (전체 DR 50%) 순으로 바꿔 보기.
3. `nodr_best`는 비교용. 실물에선 오차 때문에 떨어질 가능성이 커서 시간 남을 때만.

순서는 어느 정책이든 같아요:
1. 그림자 모드(로봇 안 움직임)로 명령이 이상하지 않은지 확인
2. `--live --go-home`으로 실제 실행, 한 정책당 3~5번
3. 로그(`runs/real_logs/policy_*.csv`)는 지우지 말고 커밋해 주세요 → 밤에 실패 원인 분석·재학습에 씀

```
python tools/real_policy.py run --policy policies/20261202/dr_mild_2m/policy_final.zip --config policies/20261202/dr_mild_2m/config.yaml
python tools/real_policy.py run --policy policies/20261202/dr_mild_2m/policy_final.zip --config policies/20261202/dr_mild_2m/config.yaml --live --go-home
```

(오후 2시쯤 학습 중인 정책 평가가 끝나요. 더 좋은 게 나오면 이 README가 바뀌어 있을 거예요. 실습 전에 `git pull` 해 주세요.)
