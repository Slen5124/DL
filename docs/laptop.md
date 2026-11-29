# 노트북에서 5단계 LoRA 학습 (서버가 안 될 때)

노트북: Windows, RTX 4060 Laptop 8GB, anaconda. 프로젝트 `C:\yunhan\DL\privacy-guard`.
서버 설정(`configs/default.yaml`)은 그대로 두고, 노트북은 `configs/laptop_lora.yaml`(default 위에 덮어쓰기)을 쓴다.
테스트용 `.venv`(Python 3.13)는 그대로, 학습은 conda 환경 `pg-train`(Python 3.10, 파드와 같은 버전).
데이터·가중치·결과는 전부 프로젝트 안 git 제외 폴더: `data_ext/`, `hf_cache/`, `models/`, `paddle_cache/`, `outputs/`.

| 항목 | 파드 | 노트북 |
|---|---|---|
| 장면 상한 / 장면당 샘플 | 3,000 / 3~4 | 1,000 / 3 |
| 배치 × 누적 | 8 × 1 | 2 × 4 (실효 8) |
| 단계 / 저장 | 4,000 / 1,000마다 | 2,000 / 500마다 |
| 정밀도 | bf16, 고정 가중치 fp32 | fp16, 고정 가중치 fp16, gradient checkpointing |
| 결과 | `models/lora/korean_v1/` | `models/lora/laptop_v1/` |

모든 명령은 **노트북 PowerShell**, 프로젝트 폴더에서. 새 창을 열 때마다 0번을 먼저.

## 0. 매번 (새 PowerShell 창)
```powershell
cd C:\yunhan\DL\privacy-guard
$PY = "$env:USERPROFILE\anaconda3\envs\pg-train\python.exe"
$env:HF_HOME = "$PWD\hf_cache"
$env:PYTHONUTF8 = "1"
```

## 1. 디스크·GPU 드라이버 확인
```powershell
Get-PSDrive C | Select-Object @{n='남은GB';e={[math]::Round($_.Free/1GB,1)}}     # 40GB 이상 필요
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv               # 드라이버 525 이상이면 cu124 torch OK
```

## 2. conda 환경 + 설치
```powershell
conda create -y -n pg-train python=3.10
& $PY -m pip install --upgrade pip
& $PY -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $PY -m pip install -e ".[dev]" "diffusers>=0.27" "transformers>=4.40" accelerate peft safetensors "huggingface_hub>=0.23" paddlepaddle "paddleocr>=3,<4"
$v = & $PY -c "import importlib.metadata as m; print(m.version('paddlex'))"; & $PY -m pip install "paddlex[ocr-core]==$v"
& $PY -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python-headless
& $PY -m pip install --force-reinstall --no-deps opencv-contrib-python==4.10.0.84
& $PY -c "import torch, diffusers, peft, paddle, cv2; print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('diffusers', diffusers.__version__, 'peft', peft.__version__, 'paddle', paddle.__version__, 'cv2', cv2.__version__)"
& $PY -m pytest -q
```

## 3. 가중치 받기 (SD 1.5 인페인팅 fp16, LaMa, YuNet, PaddleOCR → hf_cache·models·paddle_cache)
```powershell
& $PY scripts\download_models.py --only-lora
```
LaMa 줄에 "config sha256과 일치"가 나와야 한다 (아니면 B 정답이 Telea가 되므로 전처리가 멈춤).

## 4. GIST 받기 (13.9GB + 풀기)
```powershell
& $PY scripts\gist_download.py --csv-only          # 표만 먼저, points 형식 확인
& $PY scripts\gist_download.py --log outputs\lora\gist_download.log
```
끊기면 같은 명령을 다시 실행 (이어받음). 압축 파일은 자동으로 지우지 않음. 풀린 것 확인 후 공간이 필요하면:
`(Get-ChildItem data_ext\gist\GIST_Signboard\scene_images).Count` 가 5185 근처면 `Remove-Item data_ext\gist\GIST_Signboard\scene_images.tar`

## 5. 전처리
```powershell
& $PY scripts\lora_prep.py --config configs\laptop_lora.yaml --limit 20
```
확인: `outputs\lora\laptop_v1\prep_check\` — `polys_*.jpg`(다각형이 글자 위에? 어긋나면 `--exif on`),
`samples.jpg`(왼쪽 입력+구멍 / 오른쪽 정답), `blur_dropped.jpg`(버린 흐린 영역), `stats.json`.
전체 (백그라운드, 창을 닫아도 계속):
```powershell
Start-Process -FilePath $PY -WorkingDirectory $PWD -WindowStyle Hidden -RedirectStandardError outputs\lora\laptop_v1\prep.err -ArgumentList "scripts\lora_prep.py --config configs\laptop_lora.yaml --log outputs\lora\laptop_v1\prep.log"
Get-Content outputs\lora\laptop_v1\prep.log -Wait -Tail 20 -Encoding UTF8      # 보기 (Ctrl+C는 보기만 끔)
```

## 6. 학습
메모리·속도 확인 (검증 그림 없이 20단계, 마지막 줄 '속도·메모리: … 최대 GPU 메모리 …GB … 들어감/넘침 위험'):
```powershell
& $PY scripts\lora_train.py --config configs\laptop_lora.yaml --steps 20 --no-val --out-dir models\lora\smoke
```
넘침 위험이거나 'CUDA out of memory'면 `configs\laptop_lora.yaml`의 `attention: slicing`으로 바꿔 다시.
전체 (백그라운드):
```powershell
Start-Process -FilePath $PY -WorkingDirectory $PWD -WindowStyle Hidden -RedirectStandardError outputs\lora\laptop_v1\train.err -ArgumentList "scripts\lora_train.py --config configs\laptop_lora.yaml --log outputs\lora\laptop_v1\train.log"
Get-Content outputs\lora\laptop_v1\train.log -Wait -Tail 20 -Encoding UTF8
```
- 돌고 있는지: `Get-Process python | Select-Object Id, CPU, StartTime` / GPU: `nvidia-smi`
- 멈추기: `Stop-Process -Id <Id>` (저장된 step_XXXX는 남음)
- 오류가 나면 `train.err` 끝부분: `Get-Content outputs\lora\laptop_v1\train.err -Tail 40`
- 검증 그림: `outputs\lora\laptop_v1\val_step_0500.jpg` … (입력 | 기본 SD | LoRA)
- 학습 중 노트북이 잠들지 않게 전원 연결 + 덮개 닫지 않기 (Windows 설정 > 전원 > 절전 '안 함')

### 전처리 → 학습 이어서 (한 번에)
전처리가 성공하면 학습이 자동으로 시작된다 (실패하면 학습 안 함). 최소화된 창으로 띄우고, 그 창을 닫으면 멈춘다:
```powershell
Start-Process powershell -WindowStyle Minimized -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File scripts\laptop_lora_run.ps1"
Get-Content outputs\lora\laptop_v1\run_all.log -Encoding UTF8                     # 단계 기록 (전처리 시작/끝, 학습 시작/끝)
Get-Content outputs\lora\laptop_v1\prep.log -Wait -Tail 5 -Encoding UTF8          # 전처리 진행 (50장마다 남은 시간)
Get-Content outputs\lora\laptop_v1\train.log -Wait -Tail 5 -Encoding UTF8         # 학습 진행 (10단계마다 남은 시간)
```
학습만 다시: `... -File scripts\laptop_lora_run.ps1 -SkipPrep`

## 7. 비교
```powershell
& $PY scripts\compare_lora.py --config configs\laptop_lora.yaml --metric --log outputs\lora\compare_laptop.log
& $PY scripts\compare_lora.py --config configs\laptop_lora.yaml --region outputs\<2단계폴더>\<사진폴더>:<요소id>
```
결과 `outputs\lora\compare_laptop\MMDD_HHMM\` (fail_rate.md, metric_examples.jpg, region_01_side.jpg …).
- 모델(기본·단계)마다 파이프라인을 GPU에서 내리고 시작 (로그 `[i/n] … 시작 — GPU 사용 …GB`, 7GB 넘으면 ★경고),
  5영역마다 `초/영역 · 남은 분`. 모델당 약 7분 (100영역, 노트북).
- 일부 단계만: `--steps 2000` (쉼표로 여러 개), `--no-base`. 시드는 영역 번호라 나눠 돌려도 같은 조건.
- 발표용 한 장: `--showcase 2000` → `showcase.jpg` (기본 SD 가짜 글자 vs LoRA 빈 간판 8곳, 탈락률 제목)

## 8. 4단계 화면을 LoRA를 켠 채로 (사진 올리기 → 분석 → 선택 → 처리 → 결과·발표용 내보내기)
설정 `configs/laptop_app.yaml` (default 위에 덮어쓰기, 서버 설정은 그대로):
`use_lora: true` + `lora_path: models/lora/laptop_v1/final`, SD 파이프라인 하나를 기본 SD·LoRA가 같이 씀(`share_pipeline` —
따로 두면 2벌 약 4.4GB), SAM ViT-B, VAE slicing, 한글 글꼴 맑은 고딕(compare.png·발표용 그림).

처음 한 번:
```powershell
& $PY -m pip install gradio==6.32.0 pyzbar                                         # pg-train에 화면·QR 해독
& $PY scripts\download_models.py --only-sam --config configs\laptop_app.yaml        # SAM ViT-B (0.36GB)
```
화면 띄우기 (한 줄) → 브라우저 **http://127.0.0.1:7860** (미리 불러오기 약 25초 뒤), 끄기는 그 창에서 Ctrl+C:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\laptop_app.ps1
```
노트북 실측 (간판 사진 1장, 1920×1440): 미리 불러오기 22초(GPU 3.8GB), 분석 18~24초, 처리(요소 9곳, 재분석 포함) 173초,
발표용 내보내기 1초. 최대 GPU 할당 5.35GB(분석 때) / 예약 6.8GB, 분석·처리를 두 번 해도 늘지 않음.
사진 면적 10%가 넘는 간판은 기본이 '지우기'(경고) — 화면에서 '새로 생성'을 고르면 LoRA로 생성.

## 서버가 돌아오면
노트북 LoRA를 파드로 옮겨 쓰기: `docs/server.md` 8-1절 (게이트웨이 거쳐 `models/lora/korean_v1/final`로, 게이트웨이 사본은
바로 지움, 파드에서는 `--config configs/pod_lora.yaml`). 서버에서 다시 학습하면 `docs/server.md` 8절 그대로.
