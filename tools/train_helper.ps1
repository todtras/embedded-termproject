# 팀원 PC 학습 일괄 실행 (Windows PowerShell). 저장소 루트에서:
#   powershell -ExecutionPolicy Bypass -File tools\train_helper.ps1
# 작업마다 python 1개가 코어 1개를 씀 (GPU 안 씀). 동시에 돌릴 개수 = 물리 코어 수 - 2 정도까지 OK.
# 로그: runs\<이름>.log   결과: runs\<이름>\ (policy_final.zip, config.yaml, progress.csv, eval_seed0-9.json)

$py = "python"   # 가상환경을 쓰면 그 python 경로로 바꾸기
$common = @("-m", "tests.sac_sanity", "--steps", "2000000", "--every", "10000",
            "--demos", "300", "--demo-ratio", "0.25", "--pretrain", "5000", "--curriculum", "0.7")
$dr4 = @("domain_rand.enabled=true", "domain_rand.cube_pos_noise_m=0.004", "`"domain_rand.action_delay_steps=[2, 4]`"")
$slow = "`"task.control.action_scale_m=[0.005, 0.005, 0.003]`""

# 이름, seed, 추가 --set 값
$jobs = @(
    @{ name = "20261203_H_bias4_delay24_s7";      seed = 7; set = $dr4 },
    @{ name = "20261203_H_bias4_delay24_s8";      seed = 8; set = $dr4 },
    @{ name = "20261203_H_bias4_delay24_s9";      seed = 9; set = $dr4 },
    @{ name = "20261203_H_bias4_delay24_slow_s4"; seed = 4; set = $dr4 + $slow },
    @{ name = "20261203_H_bias4_delay24_slow_s5"; seed = 5; set = $dr4 + $slow },
    @{ name = "20261203_H_bias4_delay33_s4";      seed = 4;
       set = @("domain_rand.enabled=true", "domain_rand.cube_pos_noise_m=0.004", "`"domain_rand.action_delay_steps=[3, 3]`"") }
)

New-Item -ItemType Directory -Force runs | Out-Null
foreach ($j in $jobs) {
    $argList = $common + @("--seed", "$($j.seed)", "--out", "runs/$($j.name)", "--set") + $j.set
    Start-Process -FilePath $py -ArgumentList $argList -WindowStyle Hidden `
        -RedirectStandardOutput "runs\$($j.name).log" -RedirectStandardError "runs\$($j.name).err.log"
    Write-Host "시작: $($j.name)"
    Start-Sleep -Seconds 5
}
Write-Host "`n진행 확인: Get-Content runs\<이름>.log -Tail 2   (첫 줄 overrides=[...]에 위 설정이 다 있는지 꼭 확인)"
