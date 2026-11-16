"""3단계: CLIP 재분류 (OCR보다 먼저 실행).

G-DINO 후보 상자를 잘라 14종 설명 문장 + '기타' 문장들과 비교한다.
- 라벨 확률: 라벨마다 문장 logit 중 최댓값 → 라벨끼리 softmax
- '기타' 제외: 기타가 1등 + 확률 ≥ reject_threshold + 2등과 차이 ≥ reject_margin 일 때만. 애매하면 남긴다.
- 재분류: 같은 그룹(reclass_groups: 카드류, 표지판류) 안에서만 1등 클래스로 바꾼다.
- clip_label에는 1등 라벨(기타면 "other")을 적는다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from pg.detect.boxes import expand_box
from pg.detect.scene import Scorer, default_scorer, softmax
from pg.schema import GDINO_CLASSES, Element

OTHER = "other"


def label_texts(cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(문장 목록, 문장별 라벨) — 라벨은 14종 클래스 이름 또는 'other'."""
    c = cfg["clip"]
    texts, labels = [], []
    for cls in GDINO_CLASSES:
        for t in c["class_texts"].get(cls, []) or []:
            texts.append(t)
            labels.append(cls)
    for t in c.get("other_texts", []) or []:
        texts.append(t)
        labels.append(OTHER)
    return texts, labels


def label_probs(logits_row: np.ndarray, text_labels: list[str]) -> dict[str, float]:
    order = list(dict.fromkeys(text_labels))
    row = np.asarray(logits_row, dtype=float)
    best = np.array([max(row[i] for i, l in enumerate(text_labels) if l == lab) for lab in order])
    return dict(zip(order, softmax(best).tolist()))


def group_of(cls: str, cfg: dict[str, Any]) -> list[str]:
    for members in (cfg["clip"].get("reclass_groups", {}) or {}).values():
        if cls in members:
            return list(members)
    return []


def decide(cls: str, probs: dict[str, float], cfg: dict[str, Any]) -> tuple[bool, str, str]:
    """(제외 여부, 새 클래스, 1등 라벨)."""
    c = cfg["clip"]
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top, p1 = ranked[0]
    p2 = ranked[1][1] if len(ranked) > 1 else 0.0
    if top == OTHER and p1 >= c.get("reject_threshold", 0.6) and p1 - p2 >= c.get("reject_margin", 0.15):
        return True, cls, top
    new = top if top in group_of(cls, cfg) else cls
    return False, new, top


class ClipReclassStage:
    name = "clip"

    def __init__(self, scorer: Optional[Scorer] = None):
        self.scorer = scorer
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        cands = [e for e in elements if e.source == "grounding_dino" and e.bbox]
        if not cands:
            return elements
        img = Image.open(image_path).convert("RGB")
        W, H = img.size
        margin = cfg["clip"].get("crop_margin", 0.05)
        crops, targets = [], []
        for e in cands:
            x0, y0, x1, y1 = expand_box(e.bbox, margin, W, H)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            crops.append(img.crop((x0, y0, x1, y1)))
            targets.append(e)
        if not crops:
            return elements

        texts, labels = label_texts(cfg)
        logits = (self.scorer or default_scorer(cfg))(crops, texts)
        rejected_ids: set[int] = set()
        rejected: list[dict] = []
        changed = 0
        for e, row in zip(targets, logits):
            probs = label_probs(row, labels)
            reject, new_cls, top = decide(e.cls, probs, cfg)
            top3 = {k: round(v, 3) for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]}
            if reject:
                rejected_ids.add(e.id)
                d = e.to_dict()
                d["clip_label"] = top
                d["clip_top3"] = top3
                rejected.append(d)
                continue
            if new_cls != e.cls:
                changed += 1
            e.cls = new_cls
            e.clip_label = top

        self.extras["rejected"] = rejected
        self.extras["note"] = f"clip 제외 {len(rejected)} 재분류 {changed}"
        return [e for e in elements if e.id not in rejected_ids]
