# 12/2 실물 시험용 정책

| 폴더 | 학습 | 시뮬 평가 (30판) |
|---|---|---|
| `dr_best` | DR 켬 (카메라 편향 ±5 mm, 지연 0~2 Step, 마찰·무게), 120만 Step | 15/30 (DR 시뮬) |
| `nodr_best` | DR 없음, 120만 Step | 27/30 (DR 없는 시뮬) |

```
python tools/real_policy.py run --policy policies/20261202/dr_best/policy_final.zip --config policies/20261202/dr_best/config.yaml
```
(그림자 모드. 실제 실행은 `--live --go-home` 추가. 자세한 건 `tools/README_real_measure.md`)
