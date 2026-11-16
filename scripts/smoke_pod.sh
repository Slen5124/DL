#!/usr/bin/env bash
# 파드에서 2단계 분석을 빠르게 확인한다. (파드 안, /workspace/yunhan/DL 에서)
#   bash scripts/smoke_pod.sh                 # outputs/ocr_test.png 만
#   bash scripts/smoke_pod.sh 사진폴더         # + 폴더 안 사진들
# 결과: outputs/smoke_MMDD_HHMM/ , 요약: outputs/run_log.txt
set -uo pipefail
cd "$(dirname "$0")/.."

if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
else
  echo "(.venv 없음: bash setup.sh 먼저)"; exit 1
fi
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"
mkdir -p outputs

ARGS=()
if [ -f outputs/ocr_test.png ]; then
  ARGS+=(--image outputs/ocr_test.png)
else
  echo "(outputs/ocr_test.png 없음: 건너뜀)"
fi
if [ -n "${1:-}" ]; then
  if [ -d "$1" ]; then ARGS+=(--dir "$1"); else echo "(폴더 없음: $1)"; fi
fi
if [ ${#ARGS[@]} -eq 0 ]; then
  echo "입력 사진이 없습니다."; exit 1
fi

# 이번 실행 중에 ~/.paddlex 를 건드렸는지 보려고 시작 시각 표시 파일을 남긴다
MARK=outputs/.smoke_start
touch "$MARK"

OUT="outputs/smoke_$(date +%m%d_%H%M)"
python -m pg.analyze "${ARGS[@]}" --out "$OUT"
echo "결과 폴더: $OUT"

echo
echo "---- run_log.txt 마지막 20줄 ----"
tail -n 20 outputs/run_log.txt

echo
echo "---- PaddleOCR 캐시 위치 확인 ----"
if [ -d paddle_cache ]; then
  echo "OK  paddle_cache/ 있음 ($(du -sh paddle_cache 2>/dev/null | cut -f1))"
else
  echo "??  paddle_cache/ 없음 (OCR이 안 돌았거나 캐시 설정이 안 먹힘)"
fi
if [ -d "$HOME/.paddlex" ]; then
  NEW=$(find "$HOME/.paddlex" -newer "$MARK" 2>/dev/null | head -n 5)
  if [ -n "$NEW" ]; then
    echo "!!  이번 실행 중 ~/.paddlex 사용됨 (캐시 설정이 안 먹힘):"
    echo "$NEW"
  else
    echo "OK  ~/.paddlex 는 있지만 이번 실행에서는 안 씀 (예전 테스트 때 생긴 것, $(du -sh "$HOME/.paddlex" 2>/dev/null | cut -f1))"
  fi
else
  echo "OK  ~/.paddlex 없음"
fi
rm -f "$MARK"

echo
echo "---- 결과 요약 (summary.txt) ----"
python scripts/summarize.py "$OUT"
