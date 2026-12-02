# 팀원 PC에서 학습 돌리기 (12/3~)

A의 PC에서 돌리는 것과 **겹치지 않는** 작업만 모아 둔 안내예요. 학습은 CPU만 씁니다(GPU 필요 없음). 학습 1개 = 코어 1개.

## 왜 하는지
12/2 실측에서 실물 지연이 약 150 ms(3 Step), 카메라 오차가 3~4 mm로 나왔어요. 기존 정책은 이 지연에서 시뮬 성공 0/30이라 다시 학습해야 해요.
같은 설정이라도 seed에 따라 성공률이 ±10%p씩 달라서, **seed를 많이 돌려서 가장 좋은 걸 고르는 것**이 가장 확실한 방법이에요.

## 나눠 맡기

| 어디서 | 학습 | 목적 |
|---|---|---|
| A PC (돌고 있음) | 편향 2.5 mm + 지연 2~4, seed 4·5 | 기본 |
| A PC | 편향 2.5 mm + 지연 1~3, seed 4 | 지연을 줄였을 때 대비 |
| A PC | 편향 4 mm + 지연 2~4, seed 6 | 실측 오차 기준 |
| **팀원 PC** | 편향 4 mm + 지연 2~4, seed 7·8·9 | 실측 기준 레시피 seed 늘리기 |
| **팀원 PC** | 위 + 행동 크기 0.6배(천천히 움직임), seed 4·5 | 지연이 클 때 천천히 움직이는 게 나은지 |
| **팀원 PC** | 편향 4 mm + 지연 3 고정, seed 4 | 지연 범위를 좁히면 학습이 쉬운지 |

각 200만 Step. A PC 기준 1개당 9시간쯤(동시 4개). 더 빠른 PC면 더 짧아요.

## 준비 (처음 한 번)

필요한 것: Windows, Git, **Python 3.12** (python.org에서 설치할 때 "Add python.exe to PATH" 체크).
저장소가 비공개라 **A가 GitHub 저장소에 협업자로 초대**해 줘야 clone돼요(또는 A가 준 토큰 사용).

PowerShell을 열고:
```powershell
git clone -b a/env https://github.com/todtras/embedded-termproject.git
cd embedded-termproject
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
- `python --version`이 3.12.x인지 먼저 확인. 다른 버전이면 `py -3.12 -m venv .venv`.
- `pip install`은 torch 때문에 몇 분 걸려요.
- 프롬프트 앞에 `(.venv)`가 보이면 준비된 상태예요. **아래 명령은 모두 이 창에서** 실행하세요(새 창을 열면 `Set-ExecutionPolicy`와 `Activate.ps1`을 다시).

**절전 끄기:** 설정 → 시스템 → 전원 → "절전 모드" 를 "안 함"으로. PC가 잠들면 학습이 멈춰요.

확인 (1분 안에 끝나야 함):
```powershell
python -m tests.sac_sanity --steps 2000 --every 1000 --out runs/smoke
```

## 실행

```powershell
powershell -ExecutionPolicy Bypass -File tools\train_helper.ps1
```
6개가 한꺼번에 뒤에서 시작돼요. 코어가 6개보다 적으면 `tools\train_helper.ps1`의 `$jobs`에서 아래쪽 줄을 지우고 돌려 주세요(위쪽 seed 7·8·9가 우선).

진행 확인:
```powershell
Get-Content runs\20261203_H_bias4_delay24_s7.log -Tail 2
```
첫 줄 `overrides=[...]`에 `cube_pos_noise_m=0.004`, `action_delay_steps=[2, 4]`가 있어야 해요.
`success=` 값이 시간이 지나며 오르면 정상이에요.

**끝났는지 보기:** 로그 마지막 줄이 `EVAL seed0-9: success .../10 ...`이면 끝난 거예요. `[2000000]`까지 가기 전엔 진행 중.
한 번에 보기:
```powershell
Get-ChildItem runs\20261203_H_*.log | Where-Object Name -notlike '*.err.log' | ForEach-Object { $_.Name; Get-Content $_ -Tail 1 }
```
`.log`에 아무것도 안 쌓이면 같은 이름의 `.err.log`를 열어서 오류 내용을 A에게 보내 주세요.

중간에 PC를 꺼야 하면 그냥 끄면 돼요(이어서 하기는 안 됨, 처음부터 다시).
PowerShell 창은 닫아도 학습은 계속돼요. 멈추려면 작업 관리자에서 `python.exe`를 끝내면 돼요.

## 끝나면 보내 줄 것

`runs\20261203_H_*` 폴더마다 아래 4개 파일만 (체크포인트 폴더는 빼도 됨):
`policy_final.zip`, `config.yaml`, `progress.csv`, `eval_seed0-9.json`
+ 같은 이름의 `.log` 파일. 압축해서 A에게 보내 주면 A가 평가해서 실물 후보를 고릅니다.
