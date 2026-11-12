"""파이프라인 진입점.

지금(1차)은 요소 목록(JSON)을 받아 5~6단계(정보 항목, 두 축 점수)를 실행한다.
1~4단계(탐지, OCR, CLIP, 마스크)는 2차에서 analyze_image에 연결한다.

사용 예:
    python -m pg.pipeline --elements examples/delivery_photo.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Protocol

from pg.config import load_config
from pg.schema import Analysis, Element, load_elements
from pg.score import analyze


class Stage(Protocol):
    """1~4단계 모듈이 따라야 할 형태: 요소 목록을 받아 칸을 채워 돌려준다."""
    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]: ...


def analyze_elements(elements: list[Element], cfg: dict[str, Any] | None = None, image_id: str = "") -> Analysis:
    cfg = cfg or load_config()
    return analyze(elements, cfg, image_id)


def analyze_image(image_path: str | Path, stages: list[Stage], cfg: dict[str, Any] | None = None) -> Analysis:
    """1~4단계 모듈을 순서대로 실행한 뒤 5~6단계로 넘긴다. (2차에서 stages 구현)"""
    cfg = cfg or load_config()
    elements: list[Element] = []
    for stage in stages:
        elements = stage(Path(image_path), elements, cfg)
    return analyze(elements, cfg, Path(image_path).stem)


def _print_summary(a: Analysis) -> None:
    for ax, s in a.scores.items():
        label = "위치" if ax == "location" else "신원"
        reasons = ", ".join(f"{r['type']}({r['value']})" for r in s.top_reasons) or "-"
        print(f"{label} {s.score:5.1f} [{s.band}]  근거: {reasons}")
    print("요소별:")
    for e in a.elements:
        c = e.contribution
        print(f"  #{e.id:<2} {e.cls:<17} 위치 {c['location']:5.1f}  신원 {c['identity']:5.1f}  "
              f"{e.level:<6} 추천 {e.action}{'  (확인 필요)' if e.needs_review else ''}")


def main() -> None:
    ap = argparse.ArgumentParser(description="요소 목록으로 두 축 점수 계산")
    ap.add_argument("--elements", required=True, help="요소 목록 JSON")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="결과 JSON 저장 경로")
    args = ap.parse_args()

    cfg = load_config(args.config)
    a = analyze_elements(load_elements(args.elements), cfg, Path(args.elements).stem)
    _print_summary(a)
    if args.out:
        a.save(args.out)
        print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
