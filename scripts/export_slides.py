"""발표용 그림 묶음을 여러 사진에 한 번에 (처리 전 사진은 발표용 가림, 처리 후는 그대로).

    # 2단계·3단계 결과 폴더 (사진 하나 폴더든, 여러 사진이 든 폴더든 — 사진 폴더 이름으로 짝을 맞춤)
    python scripts/export_slides.py --analysis outputs/analyze_1120_1400 --process outputs/process_1120_1500
    # 4단계 세션 폴더 여러 개
    python scripts/export_slides.py --session outputs/ui_sessions/1123_120518 outputs/ui_sessions/1123_121036
    # 둘 다 섞어도 됨. 옵션: --out (기본 outputs/slides/MMDD_HHMM), --no-redact, --redact-faces, --no-story

사진마다 photo_01_side.png / _before.jpg / _after.jpg / _zooms.png / _story.png (+ panels/) — 파일 이름에
원래 사진 이름을 쓰지 않는다 (번호만). 어떤 번호가 어떤 폴더인지는 화면에만 출력한다 (파일로 남기지 않음).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pg.config import load_config  # noqa: E402
from pg.slides import export_photo, pair_source, session_source  # noqa: E402


def photo_dirs(path: Path) -> list[Path]:
    path = Path(path)
    if (path / "analysis.json").exists():
        return [path]
    return sorted(p for p in path.iterdir() if p.is_dir() and (p / "analysis.json").exists())


def match_pairs(analysis: Path, process: Path) -> list[tuple[Path, Path]]:
    """2단계 사진 폴더 ↔ 3단계 사진 폴더 (같은 이름). 둘 다 사진 하나 폴더면 그대로 짝."""
    a_dirs = photo_dirs(analysis)
    if (Path(process) / "report.json").exists():
        if len(a_dirs) != 1:
            raise SystemExit("--process 가 사진 하나 폴더면 --analysis 도 사진 하나 폴더여야 해요")
        return [(a_dirs[0], Path(process))]
    out = []
    for a in a_dirs:
        p = Path(process) / a.name
        if (p / "report.json").exists() and (p / "safe.jpg").exists():
            out.append((a, p))
        else:
            print(f"건너뜀: {a.name} (3단계 결과 없음)")
    return out


def run(cfg: dict[str, Any], out: Path, analysis: Optional[Path] = None, process: Optional[Path] = None,
        sessions: Optional[list[Path]] = None, redact: Optional[bool] = None, redact_faces: Optional[bool] = None,
        story: bool = True) -> list[dict[str, Any]]:
    sources = []
    if analysis is not None or process is not None:
        if analysis is None or process is None:
            raise SystemExit("--analysis 와 --process 는 같이 주세요")
        sources += [("pair", a, p) for a, p in match_pairs(analysis, process)]
    sources += [("session", Path(s), None) for s in (sessions or [])]
    if not sources:
        raise SystemExit("내보낼 사진이 없어요 (--analysis/--process 또는 --session)")
    results = []
    for k, (kind, a, p) in enumerate(sources, 1):
        stem = f"photo_{k:02d}"
        src = pair_source(a, p) if kind == "pair" else session_source(a)
        res = export_photo(src, out, stem, cfg, redact, redact_faces, story)
        print(f"{stem} ← {a}{'' if p is None else ' + ' + str(p)} | 그림 {len(res['files'])}개 | 가림 {res['redacted']}곳")
        results.append({"stem": stem, **res})
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="발표용 그림 묶음 (처리 전 사진은 실제 개인정보 가림)")
    ap.add_argument("--analysis", default=None, help="2단계 결과 폴더 (사진 하나 또는 여러 사진)")
    ap.add_argument("--process", default=None, help="3단계 결과 폴더 (같은 이름의 사진 폴더로 짝을 맞춤)")
    ap.add_argument("--session", nargs="*", default=[], help="4단계 세션 폴더 (outputs/ui_sessions/<시각>) 여러 개")
    ap.add_argument("--out", default=None, help="출력 폴더 (기본 outputs/slides/MMDD_HHMM)")
    ap.add_argument("--redact-before", dest="redact", action="store_const", const=True, default=None,
                    help="처리 전 사진의 실제 개인정보 가림 (기본 켜짐)")
    ap.add_argument("--no-redact", dest="redact", action="store_const", const=False, help="가림 끄기")
    ap.add_argument("--redact-faces", action="store_true", default=None, help="처리 전 사진의 얼굴도 가림")
    ap.add_argument("--no-story", action="store_true", help="6패널 story 그림 생략")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out) if args.out else ROOT / "outputs" / "slides" / f"{datetime.now():%m%d_%H%M}"
    res = run(cfg, out, Path(args.analysis) if args.analysis else None, Path(args.process) if args.process else None,
              [Path(s) for s in args.session], args.redact, args.redact_faces, not args.no_story)
    print(f"저장: {out} (사진 {len(res)}장)")


if __name__ == "__main__":
    main()
