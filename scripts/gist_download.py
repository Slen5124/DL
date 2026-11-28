"""GIST-Signboard 장면 원본 + 표만 받기 → data_ext/gist/ (git 제외). 파드에서 nohup으로 실행.

    python scripts/gist_download.py                 # 받기(이어받기 가능) → 압축 풀기 → 표 확인
    python scripts/gist_download.py --csv-only      # 표만 (몇 MB, points 형식 먼저 보기)
    python scripts/gist_download.py --inspect-only  # 받은 표만 다시 확인
    python scripts/gist_download.py --no-extract    # 받기만

압축 파일(scene_images.tar)은 지우지 않는다. 풀린 것을 확인한 뒤 직접 지운다 (docs/server.md 8절).
끝나면 outputs/run_log.txt에 한 줄.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pg.lora.logutil import make_logger  # noqa: E402

from pg.lora import gist  # noqa: E402


log = make_logger()          # main에서 --log가 있으면 파일에도


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_ext/gist", help="저장 폴더 (프로젝트 기준 상대경로 가능)")
    ap.add_argument("--csv-only", action="store_true")
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--inspect-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="남은 공간이 부족해 보여도 진행")
    ap.add_argument("--log", default=None, help="로그 파일 (UTF-8, 백그라운드 실행용)")
    a = ap.parse_args()
    global log
    log = make_logger(a.log)

    out = Path(a.out)
    out = out if out.is_absolute() else ROOT / out
    sub = out / gist.SUBDIR
    t0 = time.time()
    status = "ok"

    if not a.inspect_only:
        if not a.csv_only:
            ok, free = gist.check_space(out)
            log(f"남은 공간 {free:.1f}GB (필요 약 {gist.NEED_FREE_GB:.0f}GB)")
            if not ok and not a.force:
                log("공간 부족 → 중단 (--force로 무시)")
                return 2
        gist.write_notice(out)
        log(f"받기 시작: {gist.REPO_ID} {gist.allow_patterns(a.csv_only)} → {out}")
        try:
            gist.download(out, csv_only=a.csv_only)
        except Exception as ex:                    # 네트워크 끊김 등: 다시 실행하면 이어받음
            log(f"받기 실패: {type(ex).__name__}: {ex}")
            log("같은 명령을 다시 실행하면 이어받습니다.")
            return 1
        log(f"받기 완료 ({(time.time() - t0) / 60:.1f}분)")

        tar_path = sub / gist.SCENE_TAR
        if not a.csv_only and not a.no_extract:
            if tar_path.exists():
                gist.extract(tar_path, sub, log=log)
            else:
                log(f"압축 파일 없음: {tar_path}")
                status = "no_tar"

    n_img = gist.count_images(sub) if sub.exists() else 0
    log(f"장면 이미지 수: {n_img}")
    for name in gist.CSV_FILES:
        p = sub / name
        if p.exists():
            for line in gist.inspect_csv(p):
                log(line)
        else:
            log(f"표 없음: {p}")
            status = "missing_csv"

    mins = (time.time() - t0) / 60
    (ROOT / "outputs").mkdir(exist_ok=True)
    with open(ROOT / "outputs" / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%m%d_%H%M} gist_download {status} 이미지 {n_img}장 {mins:.1f}분 → {sub}\n")
    log(f"끝 ({status}, {mins:.1f}분)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
