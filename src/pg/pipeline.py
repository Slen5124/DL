"""파이프라인 진입점.

- analyze_elements: 요소 목록 → 5~6단계(정보 항목, 두 축 점수)
- analyze_image: 작업 사본 이미지 → 1~4단계 Stage들 → 5~6단계
- 사진 폴더를 한 번에 돌리고 결과 파일을 남기려면 `python -m pg.analyze` 사용

사용 예:
    python -m pg.pipeline --elements examples/delivery_photo.json
"""
from __future__ import annotations

import argparse
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pg.config import load_config
from pg.schema import Analysis, Element, load_elements
from pg.score import analyze

# 실행 순서. text_scan은 G-DINO가 놓친 글자 영역 후보 (CLIP이 클래스 결정, clip_reclass는 G-DINO 후보만 봄).
# clip_confirm(OCR 뒤 '기타' 확인)은 config modules.clip_reclass를 따른다.
STAGE_ORDER = ["gdino", "qr", "face", "scene", "text_scan", "clip_reclass", "ocr", "clip_confirm", "mask"]
_MODULE_KEY = {"clip_confirm": "clip_reclass"}


def enabled_modules(cfg: dict[str, Any]) -> list[str]:
    mods = cfg.get("modules", {}) or {}
    return [k for k in STAGE_ORDER if mods.get(_MODULE_KEY.get(k, k), True)]


class Stage(Protocol):
    """1~4단계 모듈이 따라야 할 형태: 요소 목록을 받아 칸을 채워 돌려준다.

    선택: name(로그용 이름), extras(dict: "note", "warnings", "rejected") 속성.
    """
    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]: ...


@dataclass
class StageRun:
    elements: list[Element]
    timings: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)        # 한 줄 요약
    tracebacks: list[str] = field(default_factory=list)    # 자세한 오류 (errors.txt용)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)     # CLIP이 '기타'로 뺀 후보
    reclassified: dict[int, list[str]] = field(default_factory=dict)   # CLIP 재분류: id → [원래, 바뀐]


def stage_name(stage: Any) -> str:
    return getattr(stage, "name", None) or getattr(stage, "__name__", None) or type(stage).__name__


def run_stages(image_path: str | Path, stages: list[Stage], cfg: dict[str, Any]) -> StageRun:
    """Stage들을 순서대로 실행. 한 단계가 실패해도 오류만 기록하고 직전 요소 목록으로 다음 단계를 계속한다."""
    run = StageRun(elements=[])
    for stage in stages:
        name = stage_name(stage)
        t0 = time.perf_counter()
        try:
            run.elements = stage(Path(image_path), list(run.elements), cfg)
        except Exception as ex:
            msg = " ".join(f"{name}: {type(ex).__name__}: {ex}".split())
            run.errors.append(msg[:300])
            run.tracebacks.append(f"[{name}]\n{traceback.format_exc()}")
        run.timings[name] = round(time.perf_counter() - t0, 3)
        ex_ = getattr(stage, "extras", None) or {}
        run.warnings += list(ex_.get("warnings", []) or [])
        run.rejected += list(ex_.get("rejected", []) or [])
        run.reclassified.update(ex_.get("reclassified", {}) or {})
        if ex_.get("note"):
            run.notes.append(str(ex_["note"]))
    return run


def build_stages(cfg: dict[str, Any]) -> list[Stage]:
    """config modules에서 켜진 모듈만 STAGE_ORDER 순서로. 모델은 처음 쓸 때 로드된다."""
    from pg.detect.face import FaceStage
    from pg.detect.gdino import GDinoStage
    from pg.detect.qr import QrStage
    from pg.detect.scene import SceneStage
    from pg.detect.text_scan import TextScanStage
    from pg.mask import MaskStage
    from pg.verify.clip_reclass import ClipConfirmStage, ClipReclassStage
    from pg.verify.ocr import OcrStage

    reclass = ClipReclassStage()
    made = {"gdino": GDinoStage(), "qr": QrStage(), "face": FaceStage(), "scene": SceneStage(),
            "text_scan": TextScanStage(), "clip_reclass": reclass, "ocr": OcrStage(), "clip_confirm": ClipConfirmStage(reclass),
            "mask": MaskStage()}
    return [made[k] for k in enabled_modules(cfg)]


def analyze_elements(elements: list[Element], cfg: dict[str, Any] | None = None, image_id: str = "") -> Analysis:
    cfg = cfg or load_config()
    return analyze(elements, cfg, image_id)


def analyze_image(image_path: str | Path, stages: list[Stage] | None = None,
                  cfg: dict[str, Any] | None = None) -> Analysis:
    """작업 사본(전처리된 이미지) → 1~4단계 → 5~6단계. stages가 없으면 config대로 만든다.
    마스크가 이미지와 같은 폴더의 masks/에 저장되므로 원본 사진 경로를 넘기지 말 것."""
    cfg = cfg or load_config()
    stages = build_stages(cfg) if stages is None else stages
    run = run_stages(image_path, stages, cfg)
    return analyze(run.elements, cfg, Path(image_path).stem)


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
