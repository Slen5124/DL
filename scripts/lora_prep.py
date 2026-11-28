"""5단계 LoRA 학습 데이터 만들기 (파드). GIST 장면 → A/B 샘플 + manifest + 검증 영역.

    python scripts/lora_prep.py --limit 20     # 빠른 확인 (장면 20개, outputs/lora/korean_v1/prep_check 확인)
    python scripts/lora_prep.py                # 전체 (config lora.data.max_scenes 기본 3000장)

설정은 configs/default.yaml의 lora.data. 결과 data_ext/lora/korean_v1/, 요약 outputs/run_log.txt 한 줄.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pg.lora.logutil import make_logger  # noqa: E402

from pg.config import load_config  # noqa: E402
from pg.lora import prep  # noqa: E402


log = make_logger()          # main에서 --log가 있으면 파일에도


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="학습 장면을 앞에서 이만큼만 (빠른 확인)")
    ap.add_argument("--check", type=int, default=6, help="글자 다각형 확인 그림 수")
    ap.add_argument("--exif", choices=["on", "off"], default=None, help="config lora.data.exif_transpose 덮어쓰기")
    ap.add_argument("--allow-telea", action="store_true", help="LaMa가 없어도 진행 (권장 안 함)")
    ap.add_argument("--log", default=None, help="로그 파일 (UTF-8, 백그라운드 실행용)")
    a = ap.parse_args()
    global log
    log = make_logger(a.log)

    cfg = load_config(a.config)
    if a.exif:
        cfg["lora"]["data"]["exif_transpose"] = a.exif == "on"
    from pg.models import limit_threads
    limit_threads()
    eng = prep.real_engines(cfg, a.allow_telea, log)
    s = prep.run_prep(cfg, eng, limit=a.limit, check=a.check, log=log)
    line = prep.summary_line(s)
    log(line)
    (ROOT / "outputs").mkdir(exist_ok=True)
    with open(ROOT / "outputs" / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%m%d_%H%M} {line}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
