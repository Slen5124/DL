# 딥노이드 서버 사용 명령 정리

구조: **연구실 PC → (ssh) → 게이트웨이 서버 → (kubectl) → GPU 파드(H200)**

| 이름 | 값 |
|---|---|
| 게이트웨이 | `ssh djung@155.230.117.43 -p 31112` (비밀번호는 연구실 노션 문서) |
| 네임스페이스 | `p-knu` |
| 우리가 쓰는 파드 | `djung-gpu-shell-v1-worker-0` (교수님 파드, 교수님 허락 받고 사용) |
| 파드 안 작업 폴더 | `/app/DL` |
| 게이트웨이 백업 폴더 | `~/yunhan/` |
| 이미지 | `nvcr.io/nvidia/pytorch:23.10-py3` |

## 공용 파드 규칙 (꼭 지킬 것)
- 우리 파일은 **`/app/DL` 안에만** 둔다. `/app`의 다른 폴더는 건드리지 않는다.
- 파드의 기본 파이썬에 pip 설치하지 않는다. `setup.sh`가 `/app/DL/.venv`에만 설치한다.
- `kubectl delete pytorchjob ...`은 **절대 실행하지 않는다** (교수님 파드가 통째로 지워짐).
- 학습 끝나면 결과물을 바로 게이트웨이로 복사한다 (파드가 지워지면 사라짐).
- 게이트웨이는 연구실 공용 계정이므로 `~/yunhan/` 밖은 건드리지 않는다.

---

## 1. 들어가기
연구실 PC (PowerShell):
```powershell
ssh djung@155.230.117.43 -p 31112
```
게이트웨이에서 파드로:
```bash
kubectl exec -it djung-gpu-shell-v1-worker-0 -n p-knu -- /bin/bash
```

## 2. 처음 한 번 (파드 안)
```bash
cd /app
ls                       # DL 폴더가 이미 있는지 먼저 확인
git clone https://github.com/Slen5124/DL.git
cd DL
bash setup.sh
```
clone 비밀번호 자리에는 GitHub 개인 액세스 토큰.

게이트웨이에 백업 폴더 (게이트웨이에서, 처음 한 번):
```bash
mkdir -p ~/yunhan/data ~/yunhan/outputs
```

## 3. 매번 파드에 들어온 뒤
```bash
cd /app/DL
source .venv/bin/activate
export HF_HOME=/app/DL/hf_cache
git pull                 # PC에서 push한 최신 코드 받기
```

## 4. 사진 넣기 (PC → 게이트웨이 → 파드)
PC (PowerShell):
```powershell
scp -P 31112 -r C:\yunhan\personal\DL\raw djung@155.230.117.43:~/yunhan/data/
```
게이트웨이:
```bash
kubectl cp ~/yunhan/data/raw p-knu/djung-gpu-shell-v1-worker-0:/app/DL/raw
```

## 5. 결과 빼오기 (파드 → 게이트웨이 → PC)
게이트웨이 (날짜 폴더로 저장해서 덮어쓰기 방지):
```bash
D=$(date +%m%d_%H%M)
kubectl cp p-knu/djung-gpu-shell-v1-worker-0:/app/DL/outputs ~/yunhan/outputs/$D
echo $D
```
PC (PowerShell, `<날짜>`는 위에서 출력된 값):
```powershell
scp -P 31112 -r djung@155.230.117.43:~/yunhan/outputs/<날짜> C:\yunhan\personal\DL\outputs\
```

## 6. 확인용
```bash
kubectl get pods -n p-knu                                   # 파드 상태 (게이트웨이)
kubectl exec -it djung-gpu-shell-v1-worker-0 -n p-knu -- nvidia-smi   # GPU 사용 현황
```
`nvidia-smi`에서 다른 사람 프로세스가 GPU를 쓰고 있으면, 큰 학습은 그게 끝난 뒤 돌린다.
