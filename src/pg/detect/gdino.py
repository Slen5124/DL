"""1단계: Grounding DINO tiny로 위험물 14종 탐지 (+ 직접 구현한 SAHI 타일, NMS).

- 프롬프트는 config classes.*.prompts를 소문자로 바꿔 " . "로 이어 넣는다 (prompts_per_pass개씩 나눠서).
- 모델이 돌려준 문구를 그 회차의 프롬프트와 비교해 클래스로 매핑한다.
- 모델에는 클래스 기준값 중 최솟값을 주고, 나온 뒤 클래스별 det_threshold로 다시 거른다.
- 합치기: 클래스별 NMS → 클래스 무관 NMS(cross_class_iou, 거의 같은 상자면 확신도 높은 쪽만)
  → 포함 관계 제거(contain_ratio, contain_keep_pairs 조합은 둘 다 남김).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image

from pg.detect.boxes import clip_box, next_id, nms, remove_contained, round_box
from pg.schema import GDINO_CLASSES, Element

# (이미지, 프롬프트 문장, 상자 기준값, 문구 기준값) → [(문구, 상자, 확신도)]
Runner = Callable[[Image.Image, str, float, float], list[tuple[str, list[float], float]]]

_TOK = re.compile(r"[a-z0-9]+")


@dataclass
class Det:
    cls: str
    box: list[float]
    score: float
    phrase: str = ""


def prompt_pairs(cfg: dict[str, Any]) -> list[tuple[str, str]]:
    """[(소문자 프롬프트, 클래스)] (14종 순서대로)."""
    out = []
    for cls in GDINO_CLASSES:
        for p in cfg["classes"].get(cls, {}).get("prompts", []) or []:
            out.append((p.lower().strip(), cls))
    return out


def build_passes(pairs: list[tuple[str, str]], per_pass: int) -> list[list[tuple[str, str]]]:
    if not per_pass or per_pass <= 0:
        return [pairs] if pairs else []
    return [pairs[i:i + per_pass] for i in range(0, len(pairs), per_pass)]


def pass_text(pairs: list[tuple[str, str]]) -> str:
    return " . ".join(p for p, _ in pairs) + " ."


def _tokens(s: str) -> list[str]:
    return _TOK.findall(s.lower())


def map_phrase(phrase: str, pairs: list[tuple[str, str]]) -> Optional[str]:
    """모델이 돌려준 문구 → 클래스. 정확히 같으면 그 클래스, 아니면 단어가 가장 많이 겹치는(Jaccard) 프롬프트.
    겹치는 단어가 하나도 없으면 None."""
    ph = _tokens(phrase)
    if not ph:
        return None
    for p, c in pairs:
        if _tokens(p) == ph:
            return c
    pset = set(ph)
    best, best_s = None, 0.0
    for p, c in pairs:
        t = set(_tokens(p))
        s = len(pset & t) / len(pset | t)
        if s > best_s:
            best, best_s = c, s
    return best


def tile_boxes(w: int, h: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """SAHI 타일 좌표. 사진이 타일보다 작으면 빈 목록 (전체 사진 한 번이면 충분)."""
    if w <= tile and h <= tile:
        return []
    step = max(1, int(tile * (1 - overlap)))

    def starts(n: int) -> list[int]:
        if n <= tile:
            return [0]
        s = list(range(0, n - tile, step))
        s.append(n - tile)
        return sorted(set(s))

    return [(x, y, min(x + tile, w), min(y + tile, h)) for y in starts(h) for x in starts(w)]


def filter_by_threshold(dets: list[Det], cfg: dict[str, Any]) -> list[Det]:
    return [d for d in dets if d.score >= cfg["classes"].get(d.cls, {}).get("det_threshold", 0.0)]


def merge_detections(dets: list[Det], class_iou: float, cross_iou: float,
                     contain_ratio: Optional[float] = None, keep_pairs=()) -> list[Det]:
    """클래스별 NMS → 클래스 무관 NMS → 포함 관계 제거(contain_ratio, keep_pairs 예외). 확신도 높은 순."""
    kept: list[Det] = []
    for cls in dict.fromkeys(d.cls for d in dets):
        group = [d for d in dets if d.cls == cls]
        kept += [group[i] for i in nms([d.box for d in group], [d.score for d in group], class_iou)]
    final = [kept[i] for i in nms([d.box for d in kept], [d.score for d in kept], cross_iou)]
    if contain_ratio:
        final = [final[i] for i in remove_contained([d.box for d in final], [d.score for d in final],
                                                    [d.cls for d in final], contain_ratio, keep_pairs)]
    return sorted(final, key=lambda d: d.score, reverse=True)


def min_threshold(cfg: dict[str, Any]) -> float:
    return min(cfg["classes"][c]["det_threshold"] for c in GDINO_CLASSES if c in cfg["classes"])


class GDinoStage:
    name = "gdino"

    def __init__(self, runner: Optional[Runner] = None):
        self.runner = runner
        self.extras: dict[str, Any] = {}

    def _runner(self, cfg: dict[str, Any]) -> Runner:
        if self.runner is not None:
            return self.runner
        from pg.models import gdino_predict
        model_id = cfg["gdino"]["model"]
        return lambda img, text, bt, tt: gdino_predict(model_id, img, text, bt, tt)

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        g = cfg["gdino"]
        run = self._runner(cfg)
        img = Image.open(image_path).convert("RGB")
        W, H = img.size
        passes = build_passes(prompt_pairs(cfg), g.get("prompts_per_pass", 0))

        regions: list[tuple[int, int, int, int]] = [(0, 0, W, H)]
        sahi = g.get("sahi", {}) or {}
        if sahi.get("enabled"):
            regions += tile_boxes(W, H, sahi.get("tile", 1024), sahi.get("overlap", 0.2))

        box_th = min_threshold(cfg)
        dets: list[Det] = []
        for (x0, y0, x1, y1) in regions:
            crop = img if (x0, y0, x1, y1) == (0, 0, W, H) else img.crop((x0, y0, x1, y1))
            for pairs in passes:
                for phrase, box, score in run(crop, pass_text(pairs), box_th, g.get("text_threshold", 0.25)):
                    cls = map_phrase(phrase, pairs)
                    if cls is None:
                        continue
                    b = clip_box([box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0], W, H)
                    if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                        continue
                    dets.append(Det(cls, b, float(score), phrase))

        raw = len(dets)
        dets = merge_detections(filter_by_threshold(dets, cfg), g.get("nms_iou", 0.5), g.get("cross_class_iou", 0.8),
                                g.get("contain_ratio"), g.get("contain_keep_pairs", []) or [])
        self.extras["note"] = f"gdino 후보 {raw}→{len(dets)}"

        out = list(elements)
        nid = next_id(out)
        for d in dets:
            out.append(Element(id=nid, cls=d.cls, source="grounding_dino", bbox=round_box(d.box),
                               det_conf=round(d.score, 4)))
            nid += 1
        return out
