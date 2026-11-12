"""갤러리 사진 일괄 전처리 (평가 데이터용, 한 번 실행).

입력 폴더 구조 (주인 기호별 하위 폴더):
    raw/A/*.jpg|png|heic
    raw/B/...
출력:
    clean/A_001_original.jpg, clean/A_001_work.jpg ...
    clean/_duplicates/        중복·연사로 판정된 것 (삭제하지 않고 옮겨둠)
    meta/gps.csv              위치 정답 (비공개, 실험 후 삭제)
    meta/mapping.csv          새 이름 ↔ 원래 파일명 (비공개)
    meta/sources.csv          사진별 주인 기호, 출처

원본(raw/)은 읽기만 하고 절대 수정하지 않는다.
타인 얼굴 블러는 얼굴 모델이 붙는 2차에서 추가한다.

사용 예:
    python scripts/prep_gallery.py --raw raw --clean clean --meta meta
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image  # noqa: E402

from pg.preprocess import dhash, hamming, prepare_input  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--clean", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--dup-threshold", type=int, default=6, help="해시 거리 이하이면 중복으로 판정")
    args = ap.parse_args()

    raw, clean, meta = Path(args.raw), Path(args.clean), Path(args.meta)
    if clean.resolve() == raw.resolve() or raw.resolve() in clean.resolve().parents:
        sys.exit("clean 폴더는 raw 폴더와 달라야 합니다 (원본 보호).")
    clean.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    dup_dir = clean / "_duplicates"

    gps_rows, map_rows, src_rows = [], [], []
    n_ok = n_dup = n_err = 0

    for owner_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        owner = owner_dir.name
        kept_hashes: list[int] = []
        files = sorted(p for p in owner_dir.iterdir() if p.suffix.lower() in EXTS)
        for idx, f in enumerate(files, start=1):
            photo_id = f"{owner}_{idx:03d}"
            try:
                prep = prepare_input(f, clean, stem=photo_id, max_side=args.max_side)
            except Exception as ex:  # 읽기 실패 등은 건너뛰고 기록
                print(f"[건너뜀] {f.name}: {ex}")
                n_err += 1
                continue

            h = dhash(Image.open(prep.work_path))
            if any(hamming(h, k) <= args.dup_threshold for k in kept_hashes):
                dup_dir.mkdir(exist_ok=True)
                for p in (prep.work_path, prep.original_path):
                    shutil.move(str(p), dup_dir / p.name)
                n_dup += 1
                status = "duplicate"
            else:
                kept_hashes.append(h)
                n_ok += 1
                status = "kept"

            map_rows.append([photo_id, f.name, status])
            src_rows.append([photo_id, owner, "gallery", status])
            if prep.gps:
                gps_rows.append([photo_id, prep.gps[0], prep.gps[1]])

    with open(meta / "gps.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(["photo_id", "lat", "lon"]); w.writerows(gps_rows)
    with open(meta / "mapping.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(["photo_id", "original_filename", "status"]); w.writerows(map_rows)
    with open(meta / "sources.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(["photo_id", "owner", "source", "status"]); w.writerows(src_rows)

    print(f"완료: 사용 {n_ok}장, 중복 {n_dup}장, 실패 {n_err}장, GPS 있음 {len(gps_rows)}장")
    print("meta/gps.csv 와 meta/mapping.csv 는 비공개로 보관하세요 (깃 업로드 금지).")


if __name__ == "__main__":
    main()
