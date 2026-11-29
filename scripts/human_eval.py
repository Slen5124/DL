"""사람 평가 ↔ 우리 점수: 순위 상관(전체 / 글자 거의 못 읽은 사진 제외), 평가자 일치도, 어긋난 사진,
보정(교차 검증, config 후보만), 산점도. 모델 없음 (CPU, .venv에서 가능).

    python scripts/human_eval.py --set prelim52
    python scripts/human_eval.py --set v2 --folds 5

입력 outputs/sets/<세트>/analysis/ (scripts/analyze_set.py), outputs/sets/<세트>/ratings/*.json (python -m pg.app --rate)
결과 outputs/sets/<세트>/eval/MMDD_HHMM/ (report.md, scatter.png, calibrated_candidate.yaml, results.json)
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pg import photoset as PS  # noqa: E402
from pg.config import load_config  # noqa: E402
from pg.human_eval import run_eval  # noqa: E402
from pg.lora.logutil import make_logger  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="세트 이름 (outputs/sets/<세트>)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--folds", type=int, default=None, help="교차 검증 겹 수 (기본 config human_eval.cv_folds)")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    log = make_logger(a.log)
    name = PS.safe_set_name(a.set)
    adir, rdir = PS.analysis_dir(name), PS.ratings_dir(name)
    if not any(adir.glob("*/analysis.json")):
        ap.error(f"{adir}에 분석 결과가 없어요 (scripts/analyze_set.py 먼저)")
    if not any(rdir.glob("*.json")):
        log(f"알림: {rdir}에 평가 파일이 없어요 → 상관·보정 없이 표만 만듭니다")
        rdir.mkdir(parents=True, exist_ok=True)
    out = PS.eval_dir(name) / f"{datetime.now():%m%d_%H%M}"
    res = run_eval(adir, rdir, out, load_config(a.config), log=log, k=a.folds)
    log(f"결과: {out} (report.md, scatter.png, calibrated_candidate.yaml)")
    for r in res["correlations"][:1] + res["correlations"][4:5]:
        log(f"  {r['pair']}: ρ 전체 {r['rho_all']:.2f} / 못 읽은 사진 제외 {r['rho_readable']:.2f}"
            if r["rho_all"] == r["rho_all"] else f"  {r['pair']}: 평가 부족")
    return 0


if __name__ == "__main__":
    sys.exit(main())
