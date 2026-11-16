"""1단계: CLIP으로 사진 전체의 창밖 풍경·랜드마크 점수.

window_texts + scene_other_texts에 대한 softmax에서 window_texts 확률 합 = 점수.
점수 ≥ clip.scene_threshold 이면 window_view 요소 추가 (bbox = 사진 전체, det_conf = 점수).
창문 영역은 아직 모르므로 기본 처리는 keep (config actions.default.window_view).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image

from pg.detect.boxes import next_id
from pg.schema import Element

# (이미지 목록, 문장 목록) → logit (N, T)
Scorer = Callable[[Sequence[Image.Image], Sequence[str]], np.ndarray]


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def window_score(logits_row: np.ndarray, n_window: int) -> float:
    return float(softmax(logits_row)[:n_window].sum())


def default_scorer(cfg: dict[str, Any]) -> Scorer:
    from pg.models import clip_logits
    model_id = cfg["clip"]["model"]
    return lambda images, texts: clip_logits(model_id, images, texts)


class SceneStage:
    name = "scene"

    def __init__(self, scorer: Optional[Scorer] = None):
        self.scorer = scorer
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        c = cfg["clip"]
        scorer = self.scorer or default_scorer(cfg)
        win, other = list(c["window_texts"]), list(c["scene_other_texts"])
        img = Image.open(image_path).convert("RGB")
        W, H = img.size
        s = window_score(scorer([img], win + other)[0], len(win))
        self.extras["note"] = f"창밖 {s:.2f}"
        out = list(elements)
        if s >= c.get("scene_threshold", 0.5):
            out.append(Element(id=next_id(out), cls="window_view", source="scene",
                               bbox=[0.0, 0.0, float(W), float(H)], det_conf=round(s, 4)))
        return out
