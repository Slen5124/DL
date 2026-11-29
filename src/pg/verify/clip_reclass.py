"""3단계: CLIP 재분류 (OCR 앞) + CLIP '기타' 확인 (OCR 뒤).

ClipReclassStage (OCR 앞): G-DINO 후보 상자를 잘라 14종 설명 문장 + '기타' 문장들과 비교한다.
라벨 확률 = 라벨마다 문장 logit 최댓값 → 라벨끼리 softmax.

  CLIP 1등                                         처리                          clip_agree
  기타, 확실 (≥ reject_threshold, 2등과 ≥ margin)   OCR 전에 제외 (clip_other_sure)      -
  기타, 애매                                        남겨서 OCR까지 → ClipConfirmStage     False
  같은 클래스 또는 같은 그룹(reclass_groups)        1등 클래스로                         True
  다른 그룹, 1등 ≥ cross_group_threshold 이고
    G-DINO 클래스가 CLIP 상위 3위 밖                 CLIP 1등 클래스로                    False
    (확률 top3_min_prob 미만이면 3위 안이어도 밖으로 봄)
  그 외                                             클래스 유지                          False

ClipConfirmStage (OCR 뒤): 애매한 기타(clip_label="other", clip_agree=False)는
그 요소에서 나오는 정보 항목(info.element_info)이 0개면 제외 (clip_other_no_info).
한글 상호명처럼 패턴은 없어도 동네 단서가 되는 글자는 남고, 영어 기념판 문구는 빠진다.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from pg.detect.boxes import expand_box
from pg.detect.scene import Scorer, default_scorer, softmax
from pg.info import element_info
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


@dataclass
class Decision:
    reject: bool          # OCR 전에 바로 제외 (확실한 기타)
    new_cls: str
    top: str              # CLIP 1등 라벨 (clip_label)
    agree: bool           # CLIP이 G-DINO 클래스(또는 같은 그룹)에 동의
    pending: bool = False # 애매한 기타 → OCR 뒤 다시 판단


def decide(cls: str, probs: dict[str, float], cfg: dict[str, Any]) -> Decision:
    c = cfg["clip"]
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top, p1 = ranked[0]
    p2 = ranked[1][1] if len(ranked) > 1 else 0.0
    floor = float(c.get("top3_min_prob", 0.0))
    top3 = [k for k, v in ranked[:3] if v >= floor]     # 0에 가까운 3위는 '3위 안'으로 치지 않음
    if top == OTHER:
        if p1 >= c.get("reject_threshold", 0.6) and p1 - p2 >= c.get("reject_margin", 0.15):
            return Decision(True, cls, top, False)
        return Decision(False, cls, top, False, pending=True)
    if top == cls or top in group_of(cls, cfg):
        return Decision(False, top, top, True)
    if p1 >= c.get("cross_group_threshold", 0.45) and cls not in top3:
        return Decision(False, top, top, False)
    return Decision(False, cls, top, False)


def _top3(probs: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 3) for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]}


def _rejected_record(e: Element, reason: str, top3: Optional[dict] = None) -> dict:
    d = e.to_dict()
    d["reason"] = reason
    if top3 is not None:
        d["clip_top3"] = top3
    return d


class ClipReclassStage:
    name = "clip"

    def __init__(self, scorer: Optional[Scorer] = None):
        self.scorer = scorer
        self.extras: dict[str, Any] = {}
        self.top3: dict[int, dict] = {}      # 요소 id → CLIP 상위 3개 (ClipConfirmStage 기록용)

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        self.top3 = {}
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
                continue                      # 너무 작음: CLIP 안 돌림 (clip_agree = None 유지)
            crops.append(img.crop((x0, y0, x1, y1)))
            targets.append(e)
        if not crops:
            return elements

        texts, labels = label_texts(cfg)
        logits = (self.scorer or default_scorer(cfg))(crops, texts)
        rejected_ids: set[int] = set()
        rejected: list[dict] = []
        changed = pending = 0
        reclassified: dict[int, list[str]] = {}
        for e, row in zip(targets, logits):
            probs = label_probs(row, labels)
            d = decide(e.cls, probs, cfg)
            self.top3[e.id] = _top3(probs)
            e.clip_label = d.top
            e.clip_agree = d.agree
            if d.reject:
                rejected_ids.add(e.id)
                rejected.append(_rejected_record(e, "clip_other_sure", self.top3[e.id]))
                continue
            if d.new_cls != e.cls:
                changed += 1
                reclassified[e.id] = [e.cls, d.new_cls]       # analysis.json run.reclassified (원래→바뀐)
                e.cls = d.new_cls
            pending += d.pending

        self.extras["rejected"] = rejected
        self.extras["reclassified"] = reclassified
        self.extras["note"] = f"clip 제외 {len(rejected)} 재분류 {changed} 보류 {pending}"
        return [e for e in elements if e.id not in rejected_ids]


def is_pending_other(e: Element) -> bool:
    return e.source == "grounding_dino" and e.clip_label == OTHER and e.clip_agree is False


class ClipConfirmStage:
    """OCR 뒤: 애매한 기타 중 정보 항목이 0개인 요소를 제외."""
    name = "clip_confirm"

    def __init__(self, reclass: Optional[ClipReclassStage] = None):
        self.reclass = reclass               # 있으면 rejected.json에 CLIP 상위 3개도 기록
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        rejected, keep = [], []
        for e in elements:
            if is_pending_other(e) and not element_info(e, cfg):
                top3 = self.reclass.top3.get(e.id) if self.reclass else None
                rejected.append(_rejected_record(e, "clip_other_no_info", top3))
            else:
                keep.append(e)
        if rejected:
            self.extras["rejected"] = rejected
            self.extras["note"] = f"clip 확인 후 제외 {len(rejected)}"
        return keep
