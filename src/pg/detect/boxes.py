"""상자 계산 공용 함수 (numpy만 사용, 모델 없음)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from pg.schema import Element


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(boxes: Sequence[Sequence[float]], scores: Sequence[float], iou_th: float) -> list[int]:
    """확신도 높은 순으로 남기고, 이미 남긴 상자와 iou_th 이상 겹치면 버린다. 남긴 인덱스를 돌려준다."""
    if len(boxes) == 0:
        return []
    b = np.asarray(boxes, dtype=float)
    s = np.asarray(scores, dtype=float)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    order = s.argsort(kind="stable")[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        ix = np.clip(np.minimum(b[i, 2], b[rest, 2]) - np.maximum(b[i, 0], b[rest, 0]), 0, None)
        iy = np.clip(np.minimum(b[i, 3], b[rest, 3]) - np.maximum(b[i, 1], b[rest, 1]), 0, None)
        inter = ix * iy
        ov = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[ov < iou_th]
    return keep


def containment(a: Sequence[float], b: Sequence[float]) -> float:
    """겹친 면적 ÷ 작은 상자 면적 (작은 상자가 큰 상자 안에 얼마나 들어가 있나)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def remove_contained(boxes: Sequence[Sequence[float]], scores: Sequence[float], classes: Sequence[str],
                     ratio: float, keep_pairs: Sequence[Sequence[str]] = ()) -> list[int]:
    """작은 상자가 큰 상자 안에 ratio 이상 들어가 있으면 확신도 낮은 쪽을 버린다.
    keep_pairs의 클래스 조합(순서 무관)은 둘 다 남긴다. 남긴 인덱스를 확신도 순으로 돌려준다."""
    pairs = {frozenset(p) for p in keep_pairs}
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    for i in order:
        drop = any(containment(boxes[i], boxes[j]) >= ratio and frozenset((classes[i], classes[j])) not in pairs
                   for j in keep)
        if not drop:
            keep.append(i)
    return keep


def clip_box(box: Sequence[float], w: int, h: int) -> list[float]:
    x1, y1, x2, y2 = box
    return [max(0.0, min(float(x1), w)), max(0.0, min(float(y1), h)),
            max(0.0, min(float(x2), w)), max(0.0, min(float(y2), h))]


def expand_box(box: Sequence[float], margin: float, w: int, h: int) -> tuple[int, int, int, int]:
    """상자를 가로·세로 margin 비율만큼 넓히고 사진 안으로 자른 정수 좌표."""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return (max(0, int(np.floor(x1 - mx))), max(0, int(np.floor(y1 - my))),
            min(w, int(np.ceil(x2 + mx))), min(h, int(np.ceil(y2 + my))))


def next_id(elements: list[Element]) -> int:
    return max((e.id for e in elements), default=0) + 1


def round_box(box: Sequence[float]) -> list[float]:
    return [round(float(v), 1) for v in box]
