"""GIST-Signboard (Hugging Face hoonisone/K-STR-Bench 안의 GIST_Signboard) 받기·풀기·확인.

- 장면 원본(scene_images.tar, 약 13.9GB)과 표(scene.csv, signboard.csv, text.v1.0.csv)만 받는다
  (공식 `python -m kstrbench.download --mode all`은 저장소 전체 22GB).
- 라이선스: GIST_Signboard 이미지·주석 CC BY 4.0 → 받은 폴더에 NOTICE.txt를 남긴다.
- Python 3.10 호환 (tarfile의 filter='data'는 3.10 일부 버전에 없어서 경로 검사를 직접 한다).
"""
from __future__ import annotations

import csv
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Callable, Optional

REPO_ID = "hoonisone/K-STR-Bench"
SUBDIR = "GIST_Signboard"
CSV_FILES = ["scene.csv", "signboard.csv", "text.v1.0.csv"]
SCENE_TAR = "scene_images.tar"
TAR_GB = 13.9
NEED_FREE_GB = 32.0           # 압축 파일 13.9 + 풀린 장면 약 14 + 여유

NOTICE = """GIST-Signboard (K-STR-Bench의 GIST_Signboard 부분)
출처: https://huggingface.co/datasets/hoonisone/K-STR-Bench
라이선스: CC BY 4.0 (GIST_Signboard 이미지·주석). https://creativecommons.org/licenses/by/4.0/
인용:
  Han, Myounghun and Hong, Jin-Hyuk. K-STR-Bench: A Challenge-Aware Benchmark Suite for Korean
  Scene Text Recognition. Asian Conference on Computer Vision (ACCV), 2026.
사용: privacy-guard 5단계 LoRA 학습 데이터(간판 장면 구멍 채우기). 데이터 자체는 재배포하지 않음.
원본 장면의 얼굴·번호판은 데이터셋에서 이미 블러 처리됨.
"""


def allow_patterns(csv_only: bool = False) -> list[str]:
    """snapshot_download에 넘길 경로 패턴 (저장소 루트 기준). csv_only면 표만 (몇 MB)."""
    pats = [f"{SUBDIR}/{n}" for n in CSV_FILES] + [f"{SUBDIR}/labels/*"]
    if not csv_only:
        pats.append(f"{SUBDIR}/{SCENE_TAR}")
    return pats


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def check_space(path: Path, need_gb: float = NEED_FREE_GB) -> tuple[bool, float]:
    f = free_gb(path)
    return f >= need_gb, f


def write_notice(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "NOTICE.txt"
    p.write_text(NOTICE, encoding="utf-8")
    return p


def download(out: Path, csv_only: bool = False, snapshot: Optional[Callable] = None) -> Path:
    """out 아래에 GIST_Signboard/... 그대로 받는다 (이어받기 가능). snapshot: 테스트용 가짜."""
    if snapshot is None:
        from huggingface_hub import snapshot_download as snapshot
    out.mkdir(parents=True, exist_ok=True)
    snapshot(repo_id=REPO_ID, repo_type="dataset", local_dir=str(out),
             allow_patterns=allow_patterns(csv_only))
    return out / SUBDIR


def _is_within(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def safe_members(tf: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    """폴더 밖으로 나가는 경로·링크·장치 파일은 건너뛴다 (일반 파일과 폴더만)."""
    keep = []
    for m in tf.getmembers():
        if not (m.isfile() or m.isdir()):
            continue
        if m.name.startswith(("/", "\\")) or ".." in Path(m.name).parts:
            continue
        if not _is_within(dest, dest / m.name):
            continue
        keep.append(m)
    return keep


def extract(tar_path: Path, dest: Optional[Path] = None, log: Callable[[str], None] = print,
            every: int = 500) -> int:
    """tar를 dest(기본: tar가 있는 폴더)에 푼다. 다 풀면 .extracted_<이름> 표시 파일 → 다시 실행하면 건너뜀."""
    dest = Path(dest) if dest is not None else tar_path.parent
    marker = dest / f".extracted_{tar_path.stem}"
    if marker.exists():
        log(f"이미 풀림 ({marker.name}) → 건너뜀")
        return -1
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}   # 3.10.12+ 이중 안전장치
    with tarfile.open(tar_path) as tf:
        members = safe_members(tf, dest)
        log(f"압축 풀기: {tar_path.name} → {dest} (항목 {len(members)}개)")
        for m in members:
            tf.extract(m, dest, **kw)
            n += 1
            if every and n % every == 0:
                log(f"  {n}/{len(members)}")
    marker.write_text(str(n), encoding="utf-8")
    log(f"풀기 완료: {n}개")
    return n


def count_images(root: Path) -> int:
    return sum(1 for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def inspect_csv(path: Path, rows: int = 2, max_len: int = 300) -> list[str]:
    """표의 열 이름과 첫 몇 줄 (points 형식 확인용), 전체 줄 수."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    out = [f"== {path.name}"]
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        out.append(f"열: {r.fieldnames}")
        n = 0
        for row in r:
            if n < rows:
                for k, v in row.items():
                    v = str(v)
                    out.append(f"  [{n}] {k} = {v[:max_len]}{'…' if len(v) > max_len else ''}")
            n += 1
    out.append(f"줄 수: {n}")
    return out
