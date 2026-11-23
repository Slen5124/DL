"""1단계 보조: 글자 위치 찾기(검출만)로 G-DINO가 놓친 글자 영역(거울 속 간판 등)을 후보로 추가.

1. 작업 사본 전체에 글자 위치 찾기 1회 (PP-OCRv5 검출 모델, OCR과 같은 가중치)
2. 점수 det_score 이상, 높이 min_box_h 이상인 글자 상자를 가까운 것끼리 묶음: 같은 줄은 가로 틈 ≤ 작은 줄 높이 ×
   merge_gap, 위아래 줄은 세로 틈 ≤ 높이 × line_gap, 글자 높이 비 ≤ max_height_ratio.
   묶음 하나가 사진 면적 × max_group_area를 넘으면 더 엄격하게 다시 나누고, 그래도 크면 글자 상자 하나씩(큰 것은 버림)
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


def _near(a: list[float], b: list[float], gap: float, line_gap: float, max_ratio: float) -> bool:
    """두 글자 상자를 한 묶음으로 볼지. 기준 길이는 둘 중 작은 줄 높이 (큰 글자가 작은 글자를 끌어오지 않게).
    - 글자 높이 비가 max_ratio를 넘으면 따로 (멀리 큰 간판과 작은 글자)
    - 같은 줄: 세로로 작은 높이의 절반 이상 겹치고, 가로 틈이 높이 × gap 이하
    - 위아래 줄: 가로로 겹치고, 세로 틈이 높이 × line_gap 이하"""
    ha, hb = a[3] - a[1], b[3] - b[1]
    h = max(1e-6, min(ha, hb))
    if max(ha, hb) / h > max_ratio:
        return False
    v_overlap = min(a[3], b[3]) - max(a[1], b[1])
    h_overlap = min(a[2], b[2]) - max(a[0], b[0])
    if v_overlap >= 0.5 * h:
        return -h_overlap <= h * gap
    if h_overlap > 0:
        return -v_overlap <= h * line_gap
    return False


def group_boxes(boxes: list[list[float]], gap: float, line_gap: float = 0.6, max_ratio: float = 2.0) -> list[list[float]]:
    """가까운 글자 상자끼리 묶음 (_near 조건, 이어지면 같은 묶음). 면적 제한 없음 (limited_groups 참고)."""
    return [_union(m) for m in _member_groups(boxes, gap, line_gap, max_ratio)]


def _union(members: list[list[float]]) -> list[float]:
    return [min(b[0] for b in members), min(b[1] for b in members), max(b[2] for b in members), max(b[3] for b in members)]


def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def limited_groups(boxes: list[list[float]], gap: float, line_gap: float, max_ratio: float,
                   max_area: float) -> list[list[float]]:
    """묶음 하나가 max_area(픽셀²)를 넘으면 그 묶음의 글자들을 더 엄격하게(틈 절반) 다시 묶고, 3번 해도 크면
    글자 상자 하나씩. 글자 상자 하나가 이미 max_area보다 크면 버림 (사진 대부분을 덮는 후보 방지)."""
    def split(members: list[list[float]], g: float, lg: float, depth: int) -> list[list[float]]:
        u = _union(members)
        if _area(u) <= max_area:
            return [u]
        if len(members) == 1:
            return []
        if depth >= 3:
            return [m for m in members if _area(m) <= max_area]
        out = []
        for sub in _member_groups(members, g / 2, lg / 2, max_ratio):
            out += split(sub, g / 2, lg / 2, depth + 1)
        return out
    out = []
    for members in _member_groups(boxes, gap, line_gap, max_ratio):
        out += split(members, gap, line_gap, 0)
    return out


def _member_groups(boxes: list[list[float]], gap: float, line_gap: float, max_ratio: float) -> list[list[list[float]]]:
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if _near(boxes[i], boxes[j], gap, line_gap, max_ratio):
                parent[find(i)] = find(j)
    groups: dict[int, list[list[float]]] = {}
    for i, b in enumerate(boxes):
        groups.setdefault(find(i), []).append(b)
    return list(groups.values())


def candidate_regions(dets: list[tuple[list, float]], elements: list[Element], cfg: dict[str, Any],
                      image_size: Optional[tuple[int, int]] = None) -> list[list[float]]:
    """image_size(작업 사본 W, H)를 주면 묶음 하나의 면적을 사진 면적 × max_group_area 이하로 제한."""
    t = _tcfg(cfg)
    boxes = [poly_box(p) for p, s in dets if s >= float(t.get("det_score", 0.5))]
    boxes = [b for b in boxes if b[3] - b[1] >= float(t.get("min_box_h", 8))]
    gap, lg, mr = float(t.get("merge_gap", 1.0)), float(t.get("line_gap", 0.6)), float(t.get("max_height_ratio", 2.0))
    if image_size:
        max_area = float(t.get("max_group_area", 0.05)) * image_size[0] * image_size[1]
        groups = limited_groups(boxes, gap, lg, mr, max_area)
    else:
        groups = group_boxes(boxes, gap, lg, mr)
    existing = [e.bbox for e in elements if e.bbox and e.cls != "window_view"]
    th = float(t.get("skip_overlap", 0.5))
    groups = [g for g in groups if not any(_inside(g, b) >= th for b in existing)]
    groups.sort(key=_area, reverse=True)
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
        regions = candidate_regions(dets, elements, cfg, (W, H))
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
