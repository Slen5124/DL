"""사진 세트: 사진 폴더(프로젝트 밖이어도 읽기만) ↔ 세트 이름별 결과 폴더.

    outputs/sets/<세트>/photos.json      사진 목록 (이름 → 원본 경로)
    outputs/sets/<세트>/analysis/        2단계 분석 결과 (사진마다 <이름>/analysis.json)
    outputs/sets/<세트>/ratings/<평가자>.json   사람 평가 (pg.rate)
    outputs/sets/<세트>/eval/MMDD_HHMM/  분석·보정 결과 (pg.human_eval)

사진 폴더를 바꿔 끼우기만 하면 된다 (예비 평가 prelim52 → 본 평가 v2). 원본은 복사·수정하지 않는다.
하위 폴더까지 찾고, 같은 이름(확장자·대소문자 무시)은 처음 것만 쓴다 (zip을 풀어 겹친 사진 등).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from pg.config import PROJECT_ROOT

SETS_ROOT = PROJECT_ROOT / "outputs" / "sets"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}


def list_set_images(folder: Path, recursive: bool = True) -> tuple[list[Path], list[str]]:
    """→ (사진 목록 이름순, 건너뛴 중복 '이름: 경로'). 이름 = 파일 stem."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"사진 폴더가 없어요: {folder}")
    it = folder.rglob("*") if recursive else folder.iterdir()
    files = sorted((p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                   key=lambda p: (len(p.relative_to(folder).parts), str(p).lower()))   # 얕은 폴더 먼저
    seen: dict[str, Path] = {}
    skipped = []
    for p in files:
        k = p.stem.lower()
        if k in seen:
            skipped.append(f"{p.stem}: {p}")
            continue
        seen[k] = p
    return sorted(seen.values(), key=lambda p: p.stem.lower()), skipped


def safe_set_name(name: str) -> str:
    n = re.sub(r"[^\w\-.가-힣]+", "_", str(name).strip()).strip("._")
    if not n:
        raise ValueError(f"세트 이름이 비었어요: {name!r}")
    return n


def default_set_name(folder: Path) -> str:
    return safe_set_name(Path(folder).resolve().name)


def set_dir(name: str, root: Optional[Path] = None) -> Path:
    return Path(root or SETS_ROOT) / safe_set_name(name)


def analysis_dir(name: str, root: Optional[Path] = None) -> Path:
    return set_dir(name, root) / "analysis"


def ratings_dir(name: str, root: Optional[Path] = None) -> Path:
    return set_dir(name, root) / "ratings"


def eval_dir(name: str, root: Optional[Path] = None) -> Path:
    return set_dir(name, root) / "eval"


def write_photo_list(name: str, folder: Path, files: list[Path], root: Optional[Path] = None) -> Path:
    d = set_dir(name, root)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "photos.json"
    p.write_text(json.dumps({"set": name, "folder": str(Path(folder).resolve()),
                             "photos": {f.stem: str(f) for f in files}}, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    return p
