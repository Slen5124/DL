# 딥노이드 서버 사용 명령 정리

구조: **연구실 PC → (ssh) → 게이트웨이 서버 → (`bash ~/attach.sh`) → GPU 파드(H200)**

| 이름 | 값 |
|---|---|
| 게이트웨이 | `ssh djung@155.230.117.43 -p 31112` (비밀번호는 연구실 노션 문서) |
| 파드 접속 | 게이트웨이에서 `bash ~/attach.sh` |
| 네임스페이스 | `p-knu` |
| 우리가 쓰는 파드 | `djung-gpu-shell-v1-worker-0` (교수님 파드, 교수님 허락 받고 사용) |
| 파드 안 작업 폴더 | `/workspace/yunhan/DL` |
| 가중치 캐시 | `/workspace/yunhan/DL/hf_cache` |
| 게이트웨이 백업 폴더 | `~/yunhan-backups/dl/` |
| 게이트웨이 사진 옮기기 폴더 | `~/yunhan-transfer/dl/` |
| 이미지 | `nvcr.io/nvidia/pytorch:23.10-py3` |

## 공용 파드 규칙 (꼭 지킬 것)
- 이 게이트웨이와 파드는 **HOI 연구도 같이 쓴다.** 파드에서는 `/workspace/yunhan/DL`,
  게이트웨이에서는 `~/yunhan-backups/dl/`과 `~/yunhan-transfer/dl/` **밖은 건드리지 않는다.**
- 파드의 기본 파이썬에 pip 설치하지 않는다. `setup.sh`가 `/workspace/yunhan/DL/.venv`에만 설치한다.
- `kubectl delete pytorchjob ...`은 **절대 실행하지 않는다** (교수님 파드가 통째로 지워짐).
- 학습 끝나면 결과물을 바로 게이트웨이로 복사한다 (파드가 지워지면 사라짐).

---

## 1. 들어가기
연구실 PC (PowerShell):
```powershell
ssh djung@155.230.117.43 -p 31112
```
게이트웨이에서 파드로:
```bash
bash ~/attach.sh
```

## 2. 처음 한 번 (파드 안)
```bash
cd /workspace/yunhan
ls                       # DL 폴더가 이미 있는지 먼저 확인
git clone https://github.com/Slen5124/DL.git
cd DL
bash setup.sh
```
clone 비밀번호 자리에는 GitHub 개인 액세스 토큰.

게이트웨이에 백업·옮기기 폴더 (게이트웨이에서, 처음 한 번):
```bash
mkdir -p ~/yunhan-backups/dl ~/yunhan-transfer/dl
```

## 3. 매번 파드에 들어온 뒤
```bash
cd /workspace/yunhan/DL
source .venv/bin/activate
export HF_HOME=/workspace/yunhan/DL/hf_cache
git pull                 # PC에서 push한 최신 코드 받기
```

### SAM 윤곽 마스크 (처음 한 번)
SAM 1 ViT-H(`facebook/sam-vit-huge`, 약 2.5GB)를 hf_cache에 받는다. 설치된 transformers의 SamModel을 그대로 쓴다.
```bash
cd /workspace/yunhan/DL && source .venv/bin/activate && export HF_HOME=$PWD/hf_cache
python -c "import transformers; print(transformers.__version__); from transformers import SamModel, SamProcessor; print('SamModel ok')"
python scripts/download_models.py --only-sam
python scripts/smoke_sam.py          # 합성 이미지로 확인 → outputs/smoke_sam/outline.jpg, run_log 한 줄
```

## 4. 사진 넣기 (PC → 게이트웨이 → 파드)
PC (PowerShell):
```powershell
scp -P 31112 -r C:\yunhan\personal\DL\raw djung@155.230.117.43:~/yunhan-transfer/dl/
```
게이트웨이:
```bash
kubectl cp ~/yunhan-transfer/dl/raw p-knu/djung-gpu-shell-v1-worker-0:/workspace/yunhan/DL/raw
```

## 5. 결과 빼오기 (파드 → 게이트웨이 → PC)
게이트웨이 (날짜 폴더로 저장해서 덮어쓰기 방지):
```bash
D=$(date +%m%d_%H%M)
kubectl cp p-knu/djung-gpu-shell-v1-worker-0:/workspace/yunhan/DL/outputs ~/yunhan-backups/dl/$D
echo $D
```
PC (PowerShell, `<날짜>`는 위에서 출력된 값):
```powershell
scp -P 31112 -r djung@155.230.117.43:~/yunhan-backups/dl/<날짜> C:\yunhan\personal\DL\outputs\
```

## 6. 확인용
```bash
kubectl get pods -n p-knu                                   # 파드 상태 (게이트웨이)
kubectl exec -it djung-gpu-shell-v1-worker-0 -n p-knu -- nvidia-smi   # GPU 사용 현황
```
`nvidia-smi`에서 다른 사람 프로세스가 GPU를 쓰고 있으면, 큰 학습은 그게 끝난 뒤 돌린다.

## 7. 4단계 화면 (Gradio) 열기
앱은 파드 안 `127.0.0.1:7860`에만 열린다 (공개 링크 없음). PC 브라우저까지는 터널로 잇는다:
**PC 브라우저 → (ssh -L) → 게이트웨이 127.0.0.1:17860 → (kubectl port-forward) → 파드 127.0.0.1:7860**

창 1 · 파드 (게이트웨이에서 `bash ~/attach.sh`):
```bash
cd /workspace/yunhan/DL && source .venv/bin/activate && export HF_HOME=$PWD/hf_cache
python -m pg.app --port 7860        # 모델을 다 불러온 뒤 "Running on local URL: http://127.0.0.1:7860"
```
창 2 · 게이트웨이 (새 ssh 창. 공용이라 17860번 사용):
```bash
kubectl auth can-i create pods/portforward -n p-knu      # yes 여야 함
kubectl port-forward -n p-knu pod/djung-gpu-shell-v1-worker-0 17860:7860
```
창 3 · PC (PowerShell):
```powershell
ssh -N -L 7860:127.0.0.1:17860 djung@155.230.117.43 -p 31112
```
PC 브라우저: `http://127.0.0.1:7860`. 끝낼 때는 창 3 → 2 → 1 순서로 Ctrl+C.
세션 파일은 파드 `outputs/ui_sessions/` 아래에만 생긴다 (화면의 '세션 파일 지우기'로 지움).

화면 동작만 확인할 때는 파드 없이 연구실 PC에서 (모델 없이 가짜 분석·처리):
```powershell
cd C:\yunhan\personal\DL\privacy-guard
.venv\Scripts\python.exe scripts\ui_fake_demo.py          # 브라우저: http://127.0.0.1:7861
```

### 정답 표시 모드 (평가용 정답 만들기, 모델 없음)
사진 폴더는 프로젝트 안(예: `raw/eval`)에 둔다. 정답은 `<사진 폴더>/../labels/<사진 이름>.json`
(예: `raw/labels/`, git 제외). 사진은 복사하지 않는다. 창 2·3은 위와 같고, 창 1만 바꾼다:
```bash
cd /workspace/yunhan/DL && git pull && source .venv/bin/activate
python -m pg.app --label raw/eval --labeler 이름 --port 7860
```
- 끌어서 사각형 → 종류(위치 / 신원 / 둘 다). 위험 없는 사진은 [이 사진은 위험 없음]
- [이전] [다음]·목록으로 넘길 때, 그리고 고칠 때마다 자동 저장. 목록의 ✓ = 표시한 사진
- 좌표는 EXIF 회전 반영 방향(2단계 작업 사본과 같음), 사진 크기 대비 0~1 비율
- 정답 백업: 파드 `raw/labels` → 5절과 같은 방법으로 게이트웨이 `~/yunhan-backups/dl/` → PC

PC에서 합성 사진으로 확인 (정답은 `outputs\label_demo\labels`):
```powershell
.venv\Scripts\python.exe scripts\ui_fake_demo.py --label    # 브라우저: http://127.0.0.1:7861
```

### 발표용 내보내기 (처리 전 사진의 실제 개인정보 가림)
화면에서 처리한 뒤 **[발표용 내보내기]** → 파드 `outputs/slides/<세션>/` 에 `photo_01_side.png`(전후 나란히),
`_before.jpg`(가림), `_after.jpg`(처리 결과 그대로), `_zooms.png`(바뀐 곳 확대), `_story.png`(6패널) + `panels/`.
얼굴도 가리려면 옆의 체크. 여러 사진을 한 번에 (파드):
```bash
cd /workspace/yunhan/DL && source .venv/bin/activate
python scripts/export_slides.py --analysis outputs/analyze_XXXX --process outputs/process_XXXX
python scripts/export_slides.py --session outputs/ui_sessions/1123_120518 outputs/ui_sessions/1123_121036
# 옵션: --out outputs/slides/이름  --redact-faces  --no-redact(가림 끔)  --no-story
```
가져오기는 5절과 같은 방법 (`outputs` 전체 복사 → PC `outputs\<날짜>\slides\`).
가림은 처리 전 그림에만: 이름·휴대폰·카드번호·주민번호·예약번호, 택배·배달 스티커·화면·표·약 봉투·사원증·신분증·카드의
주소 줄, 확정·추정 번호판(판 영역). 간판·주소판·정류장·동호수판·가게 전화는 가리지 않는다 (무엇이 위험했는지 보여야 하므로).

## 8. 5단계 LoRA (한국 간판, GIST-Signboard)
데이터·가중치·결과는 모두 `/workspace/yunhan/DL` 안 (`data_ext/`, `models/lora/`, `outputs/lora/`). 파드 `.venv`만 사용.
출처 표기: GIST-Signboard (K-STR-Bench), CC BY 4.0 — 받은 폴더의 `NOTICE.txt`, README "외부 데이터 출처".

매번 (파드):
```bash
cd /workspace/yunhan/DL && git pull && source .venv/bin/activate && export HF_HOME=$PWD/hf_cache
mkdir -p outputs/lora/korean_v1
```

| 순서 | 명령 (파드) | 예상 시간 | 결과 |
|---|---|---|---|
| 받기 | `nohup python scripts/gist_download.py > outputs/lora/gist_download.log 2>&1 &` | 15~40분 | `data_ext/gist/GIST_Signboard/` (13.9GB + 풀린 장면) |
| 전처리 확인 | `python scripts/lora_prep.py --limit 20` | 2~5분 | `outputs/lora/korean_v1/prep_check/` |
| 전처리 | `nohup python scripts/lora_prep.py > outputs/lora/korean_v1/prep.log 2>&1 &` | 30~60분 | `data_ext/lora/korean_v1/` (manifest·stats·val) |
| 학습 확인 | `python scripts/lora_train.py --steps 50 --out-dir models/lora/smoke` | 3~5분 | 저장·검증 그림 한 번 |
| 학습 | `nohup python scripts/lora_train.py > outputs/lora/korean_v1/train.log 2>&1 &` | 40~60분 | `models/lora/korean_v1/step_*/`, `final/` |
| 비교 | `nohup python scripts/compare_lora.py --metric > outputs/lora/compare.log 2>&1 &` | 15~20분 | `outputs/lora/compare/MMDD_HHMM/fail_rate.md` |

- 진행 보기: `tail -f <로그>` (Ctrl+C는 보기만 끔), 돌고 있는지: `ps aux | grep -E "gist_download|lora_" | grep -v grep`
- 받기가 끊기면 같은 명령을 다시 (이어받음). 압축 파일은 자동으로 지우지 않는다. 풀린 것 확인 후 직접:
  `ls data_ext/gist/GIST_Signboard/scene_images | wc -l` 이 5185 근처면 `rm data_ext/gist/GIST_Signboard/scene_images.tar`
- 전처리 확인 그림: `polys_*.jpg`(글자 다각형이 글자 위에 있어야 함 — 어긋나면 `--exif on`), `samples.jpg`(왼쪽 입력+구멍, 오른쪽 정답),
  `blur_dropped.jpg`(버린 흐린 영역 — 선명한 것이 많으면 config `lora.data.blur.lap_var_min`을 낮춤)
- 학습 중 검증 그림: `outputs/lora/korean_v1/val_step_1000.jpg` … (입력 | 기본 SD | LoRA)
- 다른 단계를 최종으로: `rm -r models/lora/korean_v1/final && cp -r models/lora/korean_v1/step_3000 models/lora/korean_v1/final`
- 사진 비교 (2단계 사진 폴더의 요소 id 또는 원본 좌표 상자):
  `python scripts/compare_lora.py --region outputs/analyze_XXXX/<사진폴더>:3 --region outputs/analyze_XXXX/<사진폴더>:box=100,200,400,300`
- 처리에 켜기: `configs/default.yaml`의 `switches.use_lora: true` (간판 기본이 '새로 생성'으로 바뀜, 얼굴 등 `lora_classes`에 없는 클래스는 기본 SD)
- 끝나면 결과 백업 (5절): `outputs/lora`, 그리고 가중치 `models/lora/korean_v1`도 게이트웨이로
  (`kubectl cp p-knu/djung-gpu-shell-v1-worker-0:/workspace/yunhan/DL/models/lora ~/yunhan-backups/dl/$D-lora`)

### 8-1. 노트북에서 학습한 LoRA를 파드로 옮겨 쓰기 (서버가 돌아왔을 때)
노트북 `models\lora\laptop_v1\final` → 게이트웨이(잠깐만) → 파드 `models/lora/korean_v1/final`. 게이트웨이 사본은 확인 후 바로 지운다.

1) **노트북 PowerShell** — 보내기 전 해시 기록
```powershell
cd C:\yunhan\DL\privacy-guard
Get-ChildItem models\lora\laptop_v1\final                                   # pytorch_lora_weights.safetensors (약 12.8MB), FROM.txt, train_info.json
certutil -hashfile models\lora\laptop_v1\final\pytorch_lora_weights.safetensors SHA256
scp -P 31112 -r models\lora\laptop_v1\final djung@155.230.117.43:~/yunhan-transfer/dl/lora_laptop_v1_final
```
2) **게이트웨이** — 파드에 이미 `korean_v1/final`이 있는지 먼저 확인 (있으면 덮어쓰지 말고 이름을 바꿔 보관)
```bash
kubectl exec -n p-knu djung-gpu-shell-v1-worker-0 -- ls /workspace/yunhan/DL/models/lora/korean_v1 2>/dev/null
# final이 있으면 (파드에서): mv models/lora/korean_v1/final models/lora/korean_v1/final_pod_$(date +%m%d)
kubectl exec -n p-knu djung-gpu-shell-v1-worker-0 -- mkdir -p /workspace/yunhan/DL/models/lora/korean_v1
kubectl cp ~/yunhan-transfer/dl/lora_laptop_v1_final p-knu/djung-gpu-shell-v1-worker-0:/workspace/yunhan/DL/models/lora/korean_v1/final
```
3) **파드** — 도착 확인 (해시가 1)과 같아야 함)
```bash
cd /workspace/yunhan/DL && ls models/lora/korean_v1/final && sha256sum models/lora/korean_v1/final/pytorch_lora_weights.safetensors
```
4) **게이트웨이** — 해시가 같으면 사본 바로 지우기 (지울 대상 확인 후)
```bash
ls ~/yunhan-transfer/dl/lora_laptop_v1_final && rm -r ~/yunhan-transfer/dl/lora_laptop_v1_final
```
5) **파드** — LoRA 켜고 사용 (`default.yaml`은 그대로, `configs/pod_lora.yaml`이 `use_lora: true`)
```bash
source .venv/bin/activate && export HF_HOME=$PWD/hf_cache
python -m pg.app --config configs/pod_lora.yaml                         # 4단계 화면 (7절 접속 방법 그대로)
python -m pg.process --analysis outputs/analyze_XXXX --config configs/pod_lora.yaml   # 3단계 처리
```
파드는 메모리가 넉넉하니 노트북 설정(`laptop_app.yaml`: 파이프라인 같이 쓰기·SAM ViT-B)은 쓰지 않아도 된다.
노트북 LoRA는 장면 1,000·2,000단계 학습 (탈락률 기본 SD 58% → 13%). 파드에서 전체(3,000·4,000단계)로 다시 학습하면 8절 그대로.
