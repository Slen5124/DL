r"""사진 세트 2단계 분석 (사람 평가와 맞춰 볼 점수·반경·특정 단계). 사진 폴더는 읽기만 (프로젝트 밖이어도 됨).

    python scripts/analyze_set.py --photos D:\사진\DATA --set prelim52 --config configs/laptop_analyze.yaml
    python scripts/analyze_set.py --photos D:\사진\v2 --set v2

하위 폴더까지 찾고 같은 이름은 처음 것만 (pg.photoset). 결과 outputs/sets/<세트>/analysis/<사진 이름>/,
사진 목록 outputs/sets/<세트>/photos.json. 이미 분석한 사진은 건너뜀 (--redo로 다시).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pg import photoset as PS  # noqa: E402
from pg.config import load_config  # noqa: E402
from pg.lora.logutil import make_logger  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", required=True, help="사진 폴더 (읽기만)")
    ap.add_argument("--set", default=None, help="세트 이름 (기본: 폴더 이름)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--redo", action="store_true", help="이미 분석한 사진도 다시")
    ap.add_argument("--list-only", action="store_true", help="사진 목록·수만 보고 끝")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    log = make_logger(a.log)
    folder = Path(a.photos)
    files, skipped = PS.list_set_images(folder)
    name = PS.safe_set_name(a.set) if a.set else PS.default_set_name(folder)
    out = PS.analysis_dir(name)
    PS.write_photo_list(name, folder, files)
    log(f"세트 {name}: 사진 {len(files)}장 (같은 이름 중복 {len(skipped)}개 건너뜀) → {out}")
    for s in skipped:
        log(f"  중복 건너뜀 {s}")
    if a.list_only:
        return 0
    todo = [p for p in files if a.redo or not (out / p.stem / "analysis.json").is_file()]
    log(f"분석할 사진 {len(todo)}장 (이미 있음 {len(files) - len(todo)}장)")
    if not todo:
        return 0
    from pg.analyze import run
    from pg.models import limit_threads
    limit_threads()
    t0 = time.perf_counter()
    run(todo, out, load_config(a.config), log_path=ROOT / "outputs" / "run_log.txt")
    log(f"끝: {len(todo)}장 {time.perf_counter() - t0:.0f}초 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
