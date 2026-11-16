"""2단계: 글자 위험물(text_risk=true) 상자를 잘라 PaddleOCR 3.x로 읽기.

- 대상: 글자 위험물 + CLIP이 애매한 '기타'로 본 요소 (OCR 뒤 clip_confirm에서 정보가 있는지 확인)
- 상자를 ocr.margin(10%)만큼 넓혀 자르고, 너무 작으면 확대 (min_short_side, max_upscale),
  긴 변이 max_long_side보다 크면 축소
- 자른 이미지들을 predict 한 번에 리스트로 넣는다 (모델은 한 번만 로드)
- ocr_text: 줄을 위→아래, 왼→오 순으로 공백으로 이음 / ocr_conf: 평균
- text_polygons: crop 좌표 → 작업 사본 좌표로 되돌림 / patterns: find_patterns
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import time

import numpy as np
from PIL import Image

from pg.detect.boxes import expand_box
from pg.schema import Element
from pg.info import pattern_opts
from pg.verify.clip_reclass import is_pending_other
from pg.verify.patterns import find_patterns

Line = tuple[list[list[float]], str, float]          # (다각형, 글자, 확신도)
# 자른 RGB 배열 목록 → 사진마다 줄 목록
Engine = Callable[[Sequence[np.ndarray]], list[list[Line]]]


def upscale_factor(w: int, h: int, min_short: int, max_up: float) -> float:
    short = min(w, h)
    if short <= 0 or short >= min_short:
        return 1.0
    return min(max_up, min_short / short)


def resize_factor(w: int, h: int, min_short: int, max_up: float, max_long: int) -> float:
    """작으면 확대, 긴 변이 max_long을 넘으면 축소 (축소가 우선)."""
    f = upscale_factor(w, h, min_short, max_up)
    if max_long and max(w, h) * f > max_long:
        f = max_long / max(w, h)
    return f


def to_original(poly: Sequence[Sequence[float]], x0: float, y0: float, f: float) -> list[list[float]]:
    return [[round(x0 + px / f, 1), round(y0 + py / f, 1)] for px, py in poly]


def order_lines(lines: list[Line]) -> list[Line]:
    """줄 순서: 세로 중심이 비슷한(줄 높이 절반 이내) 것끼리 한 줄로 보고 왼→오, 줄은 위→아래."""
    if not lines:
        return []

    def stats(l: Line):
        ys = [p[1] for p in l[0]]
        xs = [p[0] for p in l[0]]
        return (min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs)

    info = [(l, *stats(l)) for l in lines]
    med_h = float(np.median([h for _, _, h, _ in info])) or 1.0
    info.sort(key=lambda t: t[1])
    rows: list[list] = []
    for item in info:
        if rows and abs(item[1] - rows[-1][0][1]) <= med_h / 2:
            rows[-1].append(item)
        else:
            rows.append([item])
    return [it[0] for row in rows for it in sorted(row, key=lambda t: t[3])]


def fill_element(e: Element, lines: list[Line], x0: float, y0: float, f: float,
                 opts: Optional[dict] = None) -> None:
    lines = order_lines([l for l in lines if l[1].strip()])
    e.text_polygons = [to_original(p, x0, y0, f) for p, _, _ in lines]
    e.ocr_text = " ".join(t.strip() for _, t, _ in lines)
    e.ocr_conf = round(float(np.mean([s for _, _, s in lines])), 4) if lines else 0.0
    e.patterns = find_patterns(e.ocr_text, **(opts or {}))


def default_engine(cfg: dict[str, Any]) -> Engine:
    from pg.models import paddle_ocr_batch
    o = cfg.get("ocr", {}) or {}
    return lambda crops: paddle_ocr_batch(crops, o)


class OcrStage:
    name = "ocr"

    def __init__(self, engine: Optional[Engine] = None):
        self.engine = engine
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        o = cfg.get("ocr", {}) or {}
        targets = [e for e in elements
                   if e.bbox and (cfg["classes"].get(e.cls, {}).get("text_risk", False) or is_pending_other(e))]
        if not targets:
            return elements
        img = Image.open(image_path).convert("RGB")
        W, H = img.size
        crops, metas = [], []
        for e in targets:
            x0, y0, x1, y1 = expand_box(e.bbox, o.get("margin", 0.10), W, H)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            crop = img.crop((x0, y0, x1, y1))
            f = resize_factor(crop.width, crop.height, o.get("min_short_side", 48), o.get("max_upscale", 4.0),
                              o.get("max_long_side", 1280))
            if f != 1.0:
                crop = crop.resize((max(1, round(crop.width * f)), max(1, round(crop.height * f))), Image.BICUBIC)
            crops.append(np.asarray(crop))
            metas.append((e, x0, y0, f))
        if not crops:
            return elements

        engine = self.engine or default_engine(cfg)
        t0 = time.perf_counter()
        results = engine(crops)
        dt = time.perf_counter() - t0
        if len(results) != len(crops):
            raise RuntimeError(f"OCR 결과 수({len(results)})가 입력 수({len(crops)})와 다름")
        opts = pattern_opts(cfg)
        for (e, x0, y0, f), lines in zip(metas, results):
            fill_element(e, lines, x0, y0, f, opts)
        read = sum(1 for e, *_ in metas if e.ocr_text)
        self.extras["note"] = f"ocr 읽음 {read}/{len(crops)} crop {len(crops)}개 {dt / len(crops):.2f}s/crop"
        return elements
