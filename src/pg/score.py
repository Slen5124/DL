"""6단계: 위치·신원 두 축 점수 (0~100), 요소별 기여도, 추천 처리.

축 점수 = 100 × (1 − Π(1 − p)),  p = 정보 가중치 × 확신도 계수
name_combo가 있으면 신원 축에서 이름·전화·소속을 따로 세지 않고 조합 하나로 대체한다.
요소 기여도 = (전체 점수) − (그 요소를 뺀 점수)
"""
from __future__ import annotations

from typing import Any

from pg.info import build_info_items
from pg.schema import AXES, Analysis, AxisScore, Element, InfoItem


def item_p(item: InfoItem, axis: str, cfg: dict[str, Any]) -> float:
    w = cfg["info_weights"].get(item.type, {}).get(axis, 0.0)
    return max(0.0, min(1.0, w * item.conf))


def _active_items(items: list[InfoItem], axis: str, cfg: dict[str, Any]) -> list[InfoItem]:
    if axis == "identity" and any(i.type == "name_combo" for i in items):
        replaced = {"name", *cfg["combo"]["name_with"]}
        return [i for i in items if i.type not in replaced]
    return [i for i in items if i.type != "name_combo"] if axis == "location" else items


def axis_score(items: list[InfoItem], axis: str, cfg: dict[str, Any]) -> tuple[float, list[tuple[InfoItem, float]]]:
    active = [(i, item_p(i, axis, cfg)) for i in _active_items(items, axis, cfg)]
    active = [(i, p) for i, p in active if p > 0]
    keep = 1.0
    for _, p in active:
        keep *= (1.0 - p)
    return 100.0 * (1.0 - keep), active


def band(score: float, cfg: dict[str, Any]) -> str:
    b = cfg["bands"]
    if score < b["green_below"]:
        return "green"
    if score < b["yellow_below"]:
        return "yellow"
    return "red"


def _scores(items: list[InfoItem], cfg: dict[str, Any]) -> dict[str, float]:
    return {ax: axis_score(items, ax, cfg)[0] for ax in AXES}


def analyze(elements: list[Element], cfg: dict[str, Any], image_id: str = "") -> Analysis:
    items, review = build_info_items(elements, cfg)
    base = _scores(items, cfg)

    scores: dict[str, AxisScore] = {}
    for ax in AXES:
        s, active = axis_score(items, ax, cfg)
        top = sorted(active, key=lambda t: t[1], reverse=True)[:3]
        reasons = [{"type": i.type, "value": i.value, "p": round(p, 3), "sources": i.sources} for i, p in top]
        scores[ax] = AxisScore(round(s, 1), band(s, cfg), reasons)

    lv = cfg["element_levels"]
    for e in elements:
        without, _ = build_info_items(elements, cfg, exclude_ids={e.id})
        after = _scores(without, cfg)
        e.contribution = {ax: round(base[ax] - after[ax], 1) for ax in AXES}
        m = max(e.contribution.values())
        e.level = "red" if m >= lv["red_at"] else "orange" if m >= lv["orange_at"] else "yellow" if m > 0 else "none"
        e.needs_review = e.id in review
        if m > 0:
            e.action = cfg["actions"]["default"].get(e.cls, "blur")
        elif e.needs_review:
            e.action = "review"
        else:
            e.action = "keep"

    return Analysis(image_id=image_id, elements=elements, info_items=items, scores=scores, review=review)


def rescore(elements: list[Element], cfg: dict[str, Any]) -> dict[str, float]:
    """사용자가 처리 방식을 바꿀 때 실시간 점수: keep이 아닌 요소는 지워진 것으로 본다."""
    removed = {e.id for e in elements if e.action not in ("keep", "review")}
    items, _ = build_info_items(elements, cfg, exclude_ids=removed)
    return {ax: round(v, 1) for ax, v in _scores(items, cfg).items()}
