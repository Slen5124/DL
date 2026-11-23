"""2단계: 글자 위험물(text_risk=true) 상자를 잘라 PaddleOCR 3.x로 읽기.

- 대상: 글자 위험물 + CLIP이 애매한 '기타'로 본 요소 (OCR 뒤 clip_confirm에서 정보가 있는지 확인)
- 상자를 ocr.margin(10%, 문서류는 doc_margin 15%)만큼 넓혀 자르고, 너무 작으면 확대 (min_short_side, max_upscale),
  긴 변이 max_long_side보다 크면 축소. 단, 긴 문서(영수증)는 줄이지 않고 겹치는 조각으로 나눠 읽는다 (doc_tile).
- 자른 이미지들을 predict 한 번에 리스트로 넣는다 (모델은 한 번만 로드)
- 다시 읽기(ocr.retry): 읽힌 글자가 retry_below_chars 미만이거나 확신도가 confidence.ocr_min 미만이면
  (1) 짧은 변을 retry_min_short_side까지 키워 한 묶음으로 → (2) 그래도 안 되면 좌우로 뒤집어(거울 속 글자) 한 묶음으로.
  글자가 더 많이 읽힌 결과를 쓴다. 뒤집어 읽은 결과는 한글 음절 2개 이상이거나 패턴이 있을 때만 인정 → ocr_mirrored=True (다각형 좌표는 되돌림)
- text_lines: 못 읽은 줄까지 모든 줄 (작업 사본 좌표) / ocr_text: 글자 있는 줄을 위→아래, 왼→오 순으로 공백으로 이음
- ocr_conf: 글자 있는 줄의 평균 / text_polygons: 글자 있는 줄의 다각형 / patterns: find_patterns
- 문서류·결제 카드는 줄마다 민감한 줄 표시 (verify.lines.mark_sensitive)
"""
from __future__ import annotations

import copy
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image

from pg.detect.boxes import expand_box, iou
from pg.info import pattern_opts
from pg.schema import Element, TextLine
from pg.verify.clip_reclass import is_pending_other
from pg.verify.lines import mark_sensitive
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


def count_chars(text: str) -> int:
    return len(re.findall(r"[가-힣A-Za-z0-9]", text))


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


def fill_from_lines(e: Element, lines: list[Line], opts: Optional[dict] = None) -> None:
    """작업 사본 좌표의 줄 목록(못 읽은 줄 포함)으로 요소의 글자 칸을 채운다."""
    lines = order_lines(list(lines))
    e.text_lines = [TextLine([[float(x), float(y)] for x, y in p], str(t).strip(), round(float(s), 4))
                    for p, t, s in lines]
    read = [l for l in lines if str(l[1]).strip()]
    e.text_polygons = [[[float(x), float(y)] for x, y in p] for p, _, _ in read]
    e.ocr_text = " ".join(str(t).strip() for _, t, _ in read)
    e.ocr_conf = round(float(np.mean([s for _, _, s in read])), 4) if read else 0.0
    e.patterns = find_patterns(e.ocr_text, **(opts or {}))


def fill_element(e: Element, lines: list[Line], x0: float, y0: float, f: float,
                 opts: Optional[dict] = None) -> None:
    """crop 좌표 줄 → 작업 사본 좌표로 되돌려 채움 (예전 함수, 테스트·다른 모듈 호환)."""
    fill_from_lines(e, [(to_original(p, x0, y0, f), t, s) for p, t, s in lines], opts)


def read_chars(e: Element, cfg: dict[str, Any]) -> int:
    """'읽힌 글자 수': 확신도가 ocr_min 이상일 때 글자(한글·영문·숫자) 수, 아니면 0."""
    if not e.ocr_text.strip() or e.ocr_conf < cfg["confidence"]["ocr_min"]:
        return 0
    return count_chars(e.ocr_text)


def default_engine(cfg: dict[str, Any]) -> Engine:
    from pg.models import paddle_ocr_batch
    o = cfg.get("ocr", {}) or {}
    return lambda crops: paddle_ocr_batch(crops, o)


@dataclass
class Job:
    """자른 이미지 하나: 작업 사본 (x0,y0)에서 잘라 f배, 조각이면 (ox,oy)만큼 떨어진 곳 (확대된 좌표), flip이면 좌우 뒤집음."""
    e: Element
    x0: float
    y0: float
    f: float
    w: int = 0                    # 확대된 crop 전체 가로 (뒤집기 되돌릴 때)
    ox: float = 0.0
    oy: float = 0.0
    flip: bool = False

    def to_work(self, poly) -> list[list[float]]:
        out = []
        for px, py in poly:
            px = float(px) + self.ox
            py = float(py) + self.oy
            if self.flip:
                px = self.w - px
            out.append([round(self.x0 + px / self.f, 1), round(self.y0 + py / self.f, 1)])
        return out


def _is_doc(e: Element, cfg: dict[str, Any]) -> bool:
    return e.cls in (cfg.get("line_classes", []) or [])


def _crop_box(e: Element, img: Image.Image, cfg: dict[str, Any]):
    o = cfg.get("ocr", {}) or {}
    margin = o.get("doc_margin", o.get("margin", 0.10)) if _is_doc(e, cfg) else o.get("margin", 0.10)
    return expand_box(e.bbox, margin, img.width, img.height)


def first_jobs(e: Element, img: Image.Image, cfg: dict[str, Any]) -> list[tuple[Job, np.ndarray]]:
    """첫 읽기. 긴 문서는 줄이지 않고 겹치는 조각으로."""
    o = cfg.get("ocr", {}) or {}
    x0, y0, x1, y1 = _crop_box(e, img, cfg)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return []
    crop = img.crop((x0, y0, x1, y1))
    w, h = crop.size
    max_long = int(o.get("max_long_side", 1280) or 0)
    up = upscale_factor(w, h, o.get("min_short_side", 48), o.get("max_upscale", 4.0))
    if not (_is_doc(e, cfg) and o.get("doc_tile", True) and max_long and max(w, h) * up > max_long):
        f = resize_factor(w, h, o.get("min_short_side", 48), o.get("max_upscale", 4.0), max_long)
        if f != 1.0:
            crop = crop.resize((max(1, round(w * f)), max(1, round(h * f))), Image.BICUBIC)
        return [(Job(e, x0, y0, f, crop.width), np.asarray(crop))]
    # 조각 나누기: 짧은 변은 max_long 이하로, 긴 변 방향으로 max_long 길이 조각을 overlap만큼 겹치게
    f = min(up, max_long / min(w, h)) if min(w, h) * up > max_long else up
    ov = float(o.get("doc_tile_overlap", 0.15))
    n_max = max(1, int(o.get("doc_max_tiles", 6)))
    step = max_long * (1 - ov)
    if max(w, h) * f > max_long + step * (n_max - 1):          # 조각이 너무 많으면 그만큼만 줄임
        f = (max_long + step * (n_max - 1)) / max(w, h)
    big = crop.resize((max(1, round(w * f)), max(1, round(h * f))), Image.BICUBIC) if f != 1.0 else crop
    arr = np.asarray(big)
    L = arr.shape[1] if w >= h else arr.shape[0]
    n = 1 if L <= max_long else int(math.ceil((L - max_long) / step)) + 1
    jobs = []
    for i in range(n):
        s = int(round(min(i * step, max(0, L - max_long))))
        if w >= h:
            jobs.append((Job(e, x0, y0, f, arr.shape[1], ox=s), arr[:, s:s + max_long]))
        else:
            jobs.append((Job(e, x0, y0, f, arr.shape[1], oy=s), arr[s:s + max_long, :]))
    return jobs


def retry_job(e: Element, img: Image.Image, cfg: dict[str, Any], flip: bool) -> Optional[tuple[Job, np.ndarray]]:
    o = cfg.get("ocr", {}) or {}
    x0, y0, x1, y1 = _crop_box(e, img, cfg)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop = img.crop((x0, y0, x1, y1))
    w, h = crop.size
    f = resize_factor(w, h, o.get("retry_min_short_side", 128), o.get("retry_max_upscale", 8.0),
                      o.get("max_long_side", 1280))
    if f != 1.0:
        crop = crop.resize((max(1, round(w * f)), max(1, round(h * f))), Image.BICUBIC)
    if flip:
        crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
    return Job(e, x0, y0, f, crop.width, flip=flip), np.asarray(crop)


def _bbox(poly) -> list[float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def merge_tile_lines(lines: list[Line], iou_th: float = 0.5) -> list[Line]:
    """조각 겹침 부분에서 두 번 읽힌 줄은 하나로 (글자가 긴 쪽, 같으면 확신도 높은 쪽)."""
    kept: list[Line] = []
    for l in sorted(lines, key=lambda l: (-count_chars(l[1]), -l[2])):
        if any(iou(_bbox(l[0]), _bbox(k[0])) >= iou_th for k in kept):
            continue
        kept.append(l)
    return kept


def run_jobs(engine: Engine, jobs: list[tuple[Job, np.ndarray]]) -> dict[int, list[Line]]:
    """요소 id → 작업 사본 좌표 줄 목록."""
    if not jobs:
        return {}
    results = engine([a for _, a in jobs])
    if len(results) != len(jobs):
        raise RuntimeError(f"OCR 결과 수({len(results)})가 입력 수({len(jobs)})와 다름")
    out: dict[int, list[Line]] = {}
    for (job, _), lines in zip(jobs, results):
        out.setdefault(job.e.id, [])
        out[job.e.id] += [(job.to_work(p), str(t), float(s)) for p, t, s in lines]
    return out


def mirror_plausible(e: Element) -> bool:
    """뒤집어 읽은 결과를 인정할지: 한글 음절 2개 이상이거나 개인정보 패턴이 하나라도 있을 때만.
    글자 수가 늘었다는 것만으로는 인정하지 않음 (거울이 없는 사진에서 'ㅁl0' 같은 잡글자가 나오는 경우)."""
    return len(re.findall(r"[가-힣]", e.ocr_text)) >= 2 or bool(e.patterns)


def needs_retry(e: Element, cfg: dict[str, Any]) -> bool:
    o = cfg.get("ocr", {}) or {}
    return read_chars(e, cfg) < int(o.get("retry_below_chars", 2))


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
        jobs = [j for e in targets for j in first_jobs(e, img, cfg)]
        if not jobs:
            return elements
        engine = self.engine or default_engine(cfg)
        opts = pattern_opts(cfg)

        t0 = time.perf_counter()
        first = run_jobs(engine, jobs)
        dt = time.perf_counter() - t0
        done = [e for e in targets if e.id in first]
        tiles = len(jobs) - len(done)
        for e in done:
            fill_from_lines(e, merge_tile_lines(first[e.id]) if tiles else first[e.id], opts)
        note = f"ocr 읽음 {sum(1 for e in done if e.ocr_text)}/{len(done)} crop {len(jobs)}개 {dt / len(jobs):.2f}s/crop"
        if tiles:
            note += f" (문서 조각 +{tiles})"

        if o.get("retry", True):
            note += self._retry(engine, img, [e for e in done if needs_retry(e, cfg)], cfg, opts)
        for e in done:
            mark_sensitive(e, cfg)
        self.extras["note"] = note
        return elements

    def _retry(self, engine: Engine, img: Image.Image, need: list[Element], cfg: dict[str, Any], opts) -> str:
        """(1) 확대해서 → (2) 뒤집어서. 글자가 더 많이 읽힌 결과만 받아들인다."""
        if not need:
            return ""
        t0 = time.perf_counter()
        n_up = n_flip = 0

        def better(e: Element, lines: list[Line], flip: bool) -> Optional[Element]:
            c = copy.copy(e)
            fill_from_lines(c, lines, opts)
            if read_chars(c, cfg) <= read_chars(e, cfg):
                return None
            if flip and not mirror_plausible(c):       # 뒤집어 읽은 결과는 더 엄격하게
                return None
            return c

        for flip in (False, True):
            todo = [e for e in need if needs_retry(e, cfg)]
            jobs = [j for j in (retry_job(e, img, cfg, flip) for e in todo) if j is not None]
            if not jobs:
                continue
            res = run_jobs(engine, jobs)
            for e in todo:
                c = better(e, res.get(e.id, []), flip)
                if c is None:
                    continue
                e.text_lines, e.text_polygons = c.text_lines, c.text_polygons
                e.ocr_text, e.ocr_conf, e.patterns = c.ocr_text, c.ocr_conf, c.patterns
                e.ocr_mirrored = flip
                if flip:
                    n_flip += 1
                else:
                    n_up += 1
        return (f" | 다시 읽기 {len(need)}개 (확대 성공 {n_up}, 뒤집기 성공 {n_flip}) "
                f"{time.perf_counter() - t0:.2f}s")
