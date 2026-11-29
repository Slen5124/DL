# 노트북: 4단계 화면을 LoRA를 켠 채로 (configs/laptop_app.yaml). 브라우저 http://127.0.0.1:7860
#   powershell -ExecutionPolicy Bypass -File scripts\laptop_app.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\laptop_app.ps1 -Port 7861 -NoPreload
# 끄기: 이 창에서 Ctrl+C
param(
    [int]$Port = 7860,
    [switch]$NoPreload
)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$PY = "$env:USERPROFILE\anaconda3\envs\pg-train\python.exe"
$env:HF_HOME = "$Root\hf_cache"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$args2 = @("-m", "pg.app", "--config", "configs\laptop_app.yaml", "--port", "$Port")
if ($NoPreload) { $args2 += "--no-preload" }
Write-Output "4단계 화면 (LoRA 켬): http://127.0.0.1:$Port  — 모델 미리 불러오기 약 25초 뒤 열림, 끄기 Ctrl+C"
& $PY @args2
