"""1단계 보조: 글자 위치 찾기(검출만)로 G-DINO가 놓친 글자 영역(거울 속 간판 등)을 후보로 추가.

1. 작업 사본 전체에 글자 위치 찾기 1회 (PP-OCRv5 검출 모델, OCR과 같은 가중치)
2. 점수 det_score 이상, 높이 min_box_h 이상인 글자 상자를 가까운 것끼리 묶음 (줄 높이 × merge_gap)
3. 묶음 면적의 skip_overlap 이상이 기존 요소(창밖 풍경 제외) 안이면 버림
4. 면적 큰 순으로 최대 max_candidates개, expand만큼 넓혀 CLIP으로 클래스 결정
   - CLIP 1등이 14종이 아니거나(기타) 확률이 clip_min_prob 미만이면 버림 (rejected: text_scan_other)
   - source="text_scan", det_conf = CLIP 확률, clip_agree = (확률 ≥ clip_agree_prob)
text_scan 후보는 inferred가 될 수 없다 (info.inferred_eligible): 읽어서 정보가 나오면 confirmed, 아니면 weak.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image

from pg.detect.boxes import clip_box, expand_box, next_id, round_box
from pg.detect.scene import Scorer, default_scorer
from pg.schema import GDINO_CLASSES, Element

# 이미지 목록 → 이미지마다 [(다각형, 점수)]
Detector = Callable[[Sequence[np.ndarray]], list[list[tuple[list, float]]]]


def default_detector(cfg: dict[str, Any]) -> Detector:
    from pg.models import text_det_batch
    o = cfg.get("ocr", {}) or {}
    return lambda imgs: text_det_batch(imgs, o)


def _tcfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("text_scan", {}) or {}


def poly_box(poly) -> list[float]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def group_boxes(boxes: list[list[float]], gap: float) -> list[list[float]]:
    """가까운 글자 상자끼리 묶음 (각 상자를 자기 높이 × gap 만큼 넓혀 겹치면 같은 묶음)."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = []
    for b in boxes:
        h = (b[3] - b[1]) * gap
        grown.append([b[0] - h, b[1] - h, b[2] + h, b[3] + h])
    for i in range(n):
        for j in range(i + 1, n):
            a, b = grown[i], grown[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                parent[find(i)] = find(j)
    groups: dict[int, list[float]] = {}
    for i, b in enumerate(boxes):
        r = find(i)
        g = groups.get(r)
        groups[r] = list(b) if g is None else [min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3])]
    return list(groups.values())


def candidate_regions(dets: list[tuple[list, float]], elements: list[Element], cfg: dict[str, Any]) -> list[list[float]]:
    t = _tcfg(cfg)
    boxes = [poly_box(p) for p, s in dets if s >= float(t.get("det_score", 0.5))]
    boxes = [b for b in boxes if b[3] - b[1] >= float(t.get("min_box_h", 8))]
    groups = group_boxes(boxes, float(t.get("merge_gap", 1.0)))
    existing = [e.bbox for e in elements if e.bbox and e.cls != "window_view"]
    th = float(t.get("skip_overlap", 0.5))
    groups = [g for g in groups if not any(_inside(g, b) >= th for b in existing)]
    groups.sort(key=lambda g: (g[2] - g[0]) * (g[3] - g[1]), reverse=True)
    return groups[:int(t.get("max_candidates", 20))]


def _inside(g: list[float], b: list[float]) -> float:
    """묶음 g의 면적 중 b 안에 든 비율."""
    ix = max(0.0, min(g[2], b[2]) - max(g[0], b[0]))
    iy = max(0.0, min(g[3], b[3]) - max(g[1], b[1]))
    area = max(1e-6, (g[2] - g[0]) * (g[3] - g[1]))
    return ix * iy / area


class TextScanStage:
    name = "text_scan"

    def __init__(self, detector: Optional[Detector] = None, scorer: Optional[Scorer] = None):
        self.detector = detector
        self.scorer = scorer
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        from pg.verify.clip_reclass import OTHER, _top3, label_probs, label_texts
        self.extras = {}
        t = _tcfg(cfg)
        img = Image.open(image_path).convert("RGB")
        W, H = img.size
        dets = (self.detector or default_detector(cfg))([np.asarray(img)])[0]
        regions = candidate_regions(dets, elements, cfg)
        if not regions:
            self.extras["note"] = f"text_scan 글자 {len(dets)} 후보 0"
            return elements
        boxes = [expand_box(r, float(t.get("expand", 0.15)), W, H) for r in regions]
        crops = [img.crop(tuple(b)) for b in boxes]
        texts, labels = label_texts(cfg)
        logits = (self.scorer or default_scorer(cfg))(crops, texts)
        out = list(elements)
        nid = next_id(out)
        rejected, added = [], 0
        for b, row in zip(boxes, logits):
            probs = label_probs(row, labels)
            top, p = max(probs.items(), key=lambda kv: kv[1])
            box = round_box(clip_box(list(b), W, H))
            if top == OTHER or top not in GDINO_CLASSES or p < float(t.get("clip_min_prob", 0.35)):
                rejected.append({"id": None, "class": top, "source": "text_scan", "bbox": box,
                                 "det_conf": round(float(p), 3), "reason": "text_scan_other",
                                 "clip_top3": _top3(probs)})
                continue
            out.append(Element(id=nid, cls=top, source="text_scan", bbox=box, det_conf=round(float(p), 3),
                               clip_label=top, clip_agree=bool(p >= float(t.get("clip_agree_prob", 0.5)))))
            nid += 1
            added += 1
        if rejected:
            self.extras["rejected"] = rejected
        self.extras["note"] = f"text_scan 글자 {len(dets)} 후보 {len(regions)} 추가 {added}"
        return out
