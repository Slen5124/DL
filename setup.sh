#!/usr/bin/env bash
# 서버 환경 준비 (딥노이드 H200 컨테이너 기준). 재시작 후에도 이것 하나만 다시 실행하면 됨.
#   bash setup.sh              # 전체
#   SKIP_SD=1 bash setup.sh    # SD 1.5 가중치는 나중에 받기
set -euo pipefail
cd "$(dirname "$0")"

# NVIDIA 공식 이미지(nvcr.io/nvidia/pytorch)는 pip 설치 버전을 고정하는 설정(PIP_CONSTRAINT)이 걸려 있어
# 우리 가상환경에 다른 PyTorch를 설치할 때 충돌한다. 이 스크립트 안에서만 해제한다.
unset PIP_CONSTRAINT || true

export HF_HOME="${HF_HOME:-$PWD/hf_cache}"
echo "[1/6] 가중치 캐시 위치: $HF_HOME"

echo "[2/6] 시스템 패키지 (QR 해독용 zbar)"
if ! ldconfig -p 2>/dev/null | grep -q libzbar; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq libzbar0 >/dev/null || echo "  (zbar 설치 실패: QR 해독만 안 됨, 나머지는 진행)"
  fi
fi

echo "[3/6] 파이썬 환경"
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda env list | grep -q "^privacy " || conda create -y -q -n privacy python=3.10
  conda activate privacy
  ACTIVATE="conda activate privacy"
else
  PY=python3
  "$PY" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10 이상 필요"'
  # 공용 파드의 기본 파이썬은 건드리지 않고, 프로젝트 폴더 안 가상환경(.venv)에만 설치
  if [ ! -d .venv ]; then
    if ! "$PY" -m venv .venv 2>/dev/null; then
      rm -rf .venv
      echo "  venv 도구가 없어 설치합니다 (python3-venv)"
      apt-get update -qq && apt-get install -y -qq python3-venv >/dev/null
      "$PY" -m venv .venv
    fi
  fi
  source .venv/bin/activate
  ACTIVATE="source $PWD/.venv/bin/activate"
fi
python -m pip install -q --upgrade pip

echo "[4/6] PyTorch (CUDA 12.4 빌드, 최신 드라이버에서도 동작)"
python -m pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

echo "[5/6] 프로젝트 + 모델 패키지"
python -m pip install -q -e ".[dev,heic,models]"

echo "[6/6] 가중치 미리 받기"
if [ "${SKIP_SD:-0}" = "1" ]; then
  python scripts/download_models.py --skip-sd || echo "  (일부 가중치 실패: 위 메시지 확인)"
else
  python scripts/download_models.py || echo "  (일부 가중치 실패: 위 메시지 확인)"
fi

echo "---- 확인 ----"
python - << 'PY'
import torch
ok = torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0) if ok else "사용 불가", "| torch", torch.__version__)
PY
pytest -q

cat << MSG

완료. 새 터미널에서는 먼저 아래 두 줄을 실행하세요:
  $ACTIVATE
  export HF_HOME=$HF_HOME
MSG
