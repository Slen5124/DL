#!/usr/bin/env bash
# 파드에서 3단계(처리)를 빠르게 확인한다. (파드 안, /workspace/yunhan/DL 에서)
#   bash scripts/smoke_pod_process.sh outputs/smoke_1116_1500          # 2단계 결과 폴더 (사진 여러 장)
#   bash scripts/smoke_pod_process.sh outputs/smoke_1116_1500/street   # 사진 하나
# 결과: outputs/process_MMDD_HHMM/ , 요약: outputs/run_log.txt
set -uo pipefail
cd "$(dirname "$0")/.."

if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
else
  echo "(.venv 없음: bash setup.sh 먼저)"; exit 1
fi
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"
mkdir -p outputs

CPUS=$(python -c "from pg.models import available_cpus; print(available_cpus())" 2>/dev/null || echo 8)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$CPUS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$CPUS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$CPUS}"

IN="${1:-}"
if [ -z "$IN" ] || [ ! -d "$IN" ]; then
  echo "2단계 결과 폴더를 지정하세요. 예: bash scripts/smoke_pod_process.sh \$(ls -dt outputs/smoke_* | head -1)"
  exit 1
fi

echo "---- LaMa 가중치 확인 ----"
python - << 'PY'
from pg.config import load_config
from pg.models import verify_weights
e = load_config()["process"]["erase"]
ok, msg = verify_weights(e["model"], e.get("sha256"), e.get("md5"))
print(("OK  " if ok else "!!  ") + f"{e['model']}: {msg}" + ("" if ok else " → Telea로 대체 (python scripts/download_models.py --only-lama)"))
PY

OUT="outputs/process_$(date +%m%d_%H%M)"
python -m pg.process --analysis "$IN" --out "$OUT"
echo "결과 폴더: $OUT"

echo
echo "---- run_log.txt 마지막 줄 ----"
tail -n 15 outputs/run_log.txt

echo
echo "---- 사진별 요소 처리 요약 ----"
python - "$OUT" << 'PY'
import json, sys
from pathlib import Path
for rep in sorted(Path(sys.argv[1]).glob("*/report.json")):
    r = json.loads(rep.read_text(encoding="utf-8"))
    if "error" in r:
        print(f"== {r['image_id']}: 오류 {r['error']}"); continue
    b, a = r["scores"]["before"], r["scores"]["after"]
    sa = f"{a['location']:.1f} / {a['identity']:.1f}" if a else "재분석 없음"
    t = r.get("tier_counts") or {}
    k = (r["scores"] or {}).get("after_known")
    nf = r.get("new_found") or []
    print(f"== {r['image_id']}  위치/신원 {b['location']:.1f} / {b['identity']:.1f} → {sa}  ({r['seconds']}s, 재분석 {r['reanalysis_rounds']})"
          f"  확정 {t.get('confirmed', 0)} 추정 {t.get('inferred', 0)} 약함 {t.get('weak', 0)}")
    if nf:
        print(f"  새로 발견 {len(nf)}: " + ", ".join(f"{n['class']}({n['tier']})" for n in nf)
              + (f" → 제외 점수 {k['location']:.1f} / {k['identity']:.1f}" if k else ""))
    tiers = r.get("tiers") or {}
    for e in r["elements"]:
        last = e["steps"][-1] if e["steps"] else {}
        why = "; ".join(s.get("reason", "") for s in e["steps"] if s.get("reason"))
        tag = {"confirmed": "확정", "inferred": "추정", "weak": "약함"}.get(e.get("tier") or tiers.get(str(e["id"]), ""), "-")
        print(f"  #{e['id']:>2} {tag:<2} {e['class']:<16} {e['requested']:>8} → {e['applied']:<8} 시도 {e['attempts']} "
              f"crop {e.get('crop_size') or '-'} {('잔여 ' if e['residual'] else '')}{('| ' + why) if why else ''}"
              f"{(' | ' + e['note']) if e.get('note') else ''}")
PY
