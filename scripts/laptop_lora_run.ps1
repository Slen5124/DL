# 노트북: 5단계 전처리 → (성공하면) 학습을 이어서 실행 (docs/laptop.md 6절).
#   powershell -ExecutionPolicy Bypass -File scripts\laptop_lora_run.ps1                 # 전처리 + 학습
#   powershell -ExecutionPolicy Bypass -File scripts\laptop_lora_run.ps1 -SkipPrep       # 학습만
# 로그: outputs\lora\laptop_v1\prep.log, train.log (UTF-8), 오류 출력 *.err, 단계 기록 run_all.log
param(
    [string]$Config = "configs\laptop_lora.yaml",
    [switch]$SkipPrep
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$PY = "$env:USERPROFILE\anaconda3\envs\pg-train\python.exe"
$env:HF_HOME = "$Root\hf_cache"
$env:PYTHONUTF8 = "1"
$Log = "outputs\lora\laptop_v1"
New-Item -ItemType Directory -Force $Log | Out-Null

function Write-Step([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "MM-dd HH:mm:ss"), $msg
    Write-Output $line
    Add-Content -Path "$Log\run_all.log" -Value $line -Encoding UTF8
}

if (-not $SkipPrep) {
    Write-Step "전처리 시작 ($Config)"
    & $PY scripts\lora_prep.py --config $Config --log "$Log\prep.log" 2> "$Log\prep.err"
    if ($LASTEXITCODE -ne 0) {
        Write-Step "전처리 실패 (종료 코드 $LASTEXITCODE) → 학습 안 함. $Log\prep.err 확인"
        exit $LASTEXITCODE
    }
    Write-Step "전처리 끝"
}
Write-Step "학습 시작"
& $PY scripts\lora_train.py --config $Config --log "$Log\train.log" 2> "$Log\train.err"
if ($LASTEXITCODE -ne 0) {
    Write-Step "학습 실패 (종료 코드 $LASTEXITCODE). $Log\train.err 확인"
    exit $LASTEXITCODE
}
Write-Step "학습 끝"
