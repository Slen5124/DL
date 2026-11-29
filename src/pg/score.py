"""6단계: 위치·신원 두 축 점수 (0~100), 요소별 기여도, 추천 처리.

축 점수 = 100 × (1 − Π(1 − p)),  p = 정보 가중치 × 확신도 계수
name_combo가 있으면 신원 축에서 이름·전화·소속을 따로 세지 않고 조합 하나로 대체한다.
요소 기여도 = (전체 점수) − (그 요소를 뺀 점수)
추천 처리는 후보 등급(risk_tier)으로 정한다: confirmed → actions.default, inferred → actions.default_inferred
(없으면 default), weak → keep. 문서류·결제 카드는 민감한 줄이 없으면 전체 교체(replace).
블러는 기본 처리가 아니다 (작은 얼굴도 새로 생성). 얼굴은 원본 짧은 변이 faces.min_identifiable_px 미만이면
알아볼 수 없음 → 정보 없음, weak, keep.
"""
from __future__ import annotations

from typing import Any, Optional

from pg.info import build_info_items, risk_tier
from pg.schema import AXES, Analysis, AxisScore, Element, InfoItem


def item_p(item: InfoItem, axis: str, cfg: dict[str, Any]) -> float:
    w = cfg["info_weights"].get(item.type, {}).get(axis, 0.0)
    if item.type == "face" and w > 0:
        # 얼굴 여러 개는 항목 하나: min(max_p, w + step × (n − 1)) × 확신도
        f = cfg.get("faces", {}) or {}
        n = max(1, len(item.sources))
        w = min(f.get("max_p", 0.30), w + f.get("step", 0.05) * (n - 1))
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


def area_ratio(bbox: Optional[list[float]], image_size: Optional[tuple[int, int]]) -> float:
    """상자 면적 / 사진 면적 (같은 좌표계). 모르면 0."""
    if not bbox or not image_size or not image_size[0] or not image_size[1]:
        return 0.0
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]) / (image_size[0] * image_size[1])


def replace_too_large(bbox: Optional[list[float]], image_size: Optional[tuple[int, int]], cfg: dict[str, Any],
                      cls: str = "") -> bool:
    """교체(SD)하기엔 넓은 상자인지 (actions.replace_max_area, 사진 면적 대비). replace_area_exempt 클래스(얼굴)는 예외."""
    if cls and cls in (((cfg.get("actions", {}) or {}).get("replace_area_exempt")) or []):
        return False
    lim = float((cfg.get("actions", {}) or {}).get("replace_max_area", 0.10))
    return lim > 0 and area_ratio(bbox, image_size) > lim


def large_fallback(cls: str, cfg: dict[str, Any]) -> str:
    """넓은 상자의 교체 대신 기본 처리: 지우기(LaMa). 지우기가 허용 안 되면 교체 그대로 (블러는 기본값으로 쓰지 않음)."""
    allowed = ((cfg.get("actions", {}) or {}).get("allowed", {}) or {}).get(cls, ["keep", "erase", "replace", "blur"])
    return "erase" if "erase" in allowed else "replace"


def face_unidentifiable(e: Element, cfg: dict[str, Any], scale: float = 1.0) -> bool:
    """사람이 알아볼 수 없을 만큼 작은 얼굴 (원본 짧은 변 < faces.min_identifiable_px). 정보 없음, 약한 후보, 기본 유지.
    info.element_info는 risk_tier가 weak인 얼굴에 얼굴 정보를 만들지 않는다."""
    if e.cls != "face" or not e.bbox:
        return False
    short = min(e.bbox[2] - e.bbox[0], e.bbox[3] - e.bbox[1]) / (scale or 1.0)
    return short < float((cfg.get("faces", {}) or {}).get("min_identifiable_px", 24))


def sign_action(e: Element, act: str, cfg: dict[str, Any]) -> str:
    """간판(actions.sign_default.classes)의 기본 처리: switches.use_lora면 with_lora(교체), 아니면 without_lora
    (글자만 지우기). 글자 다각형이 하나도 없으면 글자만 지우기 대신 교체. keep(약한 후보)은 그대로."""
    sd = (cfg.get("actions", {}) or {}).get("sign_default", {}) or {}
    if act == "keep" or e.cls not in (sd.get("classes") or []):
        return act
    lora = bool((cfg.get("switches", {}) or {}).get("use_lora", False))
    want = str(sd.get("with_lora" if lora else "without_lora", act))
    if want == "erase_text" and not (any(len(l.polygon) >= 3 for l in e.text_lines) or e.text_polygons):
        return "replace"
    return want


def default_action(e: Element, cfg: dict[str, Any], scale: float = 1.0,
                   image_size: Optional[tuple[int, int]] = None) -> str:
    """등급과 클래스로 정한 기본 처리. scale = 작업 사본 / 원본 (얼굴 크기 판단용).
    image_size(작업 사본 W, H)를 주면 넓은 상자(replace_max_area 초과)의 교체는 지우기(얼굴은 블러)로."""
    tier = e.risk_tier or risk_tier(e, cfg)
    if tier == "weak":
        return "keep"
    acts = cfg.get("actions", {}) or {}
    default = acts.get("default", {}) or {}
    act = default.get(e.cls, "keep")
    if tier == "inferred":
        act = (acts.get("default_inferred", {}) or {}).get(e.cls, act)
    if act == "erase" and e.cls in (cfg.get("line_classes", []) or []):
        has_lines = any(l.sensitive for l in e.text_lines) if e.text_lines else bool(e.text_polygons)
        if not has_lines:
            act = "replace"                       # 지울 줄이 없으면 전체를 새로 그림
    act = sign_action(e, act, cfg)
    if act == "replace" and replace_too_large(e.bbox, image_size, cfg, e.cls):
        act = large_fallback(e.cls, cfg)
    return act


def scores_excluding(elements: list[Element], cfg: dict[str, Any], exclude_ids: set[int]) -> dict[str, float]:
    """일부 요소를 뺀 두 축 점수 (처리 후 '새로 발견' 제외 점수 등)."""
    items, _ = build_info_items(elements, cfg, exclude_ids=exclude_ids)
    return {ax: round(v, 1) for ax, v in _scores(items, cfg).items()}


def analyze(elements: list[Element], cfg: dict[str, Any], image_id: str = "", scale: float = 1.0,
            image_size: Optional[tuple[int, int]] = None) -> Analysis:
    """scale: 작업 사본 / 원본 비율 (얼굴 SD 교체 크기 기준). 모르면 1.0.
    image_size: 작업 사본 [가로, 세로] (추정 위험의 가장자리·면적 조건). 모르면 그 조건은 건너뜀.
    등급(risk_tier)을 먼저 계산해 요소에 저장하고, 점수·기여도·rescore는 저장된 등급을 쓴다."""
    for e in elements:
        if e.cls == "face":
            e.risk_tier = ""                          # 크기로 다시 정함 (예전 값이 남지 않게)
        e.risk_tier = "weak" if face_unidentifiable(e, cfg, scale) else risk_tier(e, cfg, image_size)
    items, review = build_info_items(elements, cfg)
    base = _scores(items, cfg)

    scores: dict[str, AxisScore] = {}
    for ax in AXES:
        s, active = axis_score(items, ax, cfg)
        top = sorted(active, key=lambda t: t[1], reverse=True)[:3]
        reasons = [{"type": i.type, "value": i.value, "p": round(p, 3), "sources": i.sources} for i, p in top]
        scores[ax] = AxisScore(round(s, 1), band(s, cfg), reasons)

    # 얼굴은 상한이 있어 하나씩 빼면 기여도가 0으로 보임 → 얼굴 전부를 뺐을 때 줄어드는 점수를 얼굴 수로 나눔
    face_ids = {sid for i in items if i.type == "face" for sid in i.sources}
    face_share: dict[str, float] = {}
    if face_ids:
        no_faces, _ = build_info_items(elements, cfg, exclude_ids=face_ids)
        after = _scores(no_faces, cfg)
        face_share = {ax: (base[ax] - after[ax]) / len(face_ids) for ax in AXES}

    lv = cfg["element_levels"]
    for e in elements:
        if e.id in face_ids:
            diff = face_share
        else:
            without, _ = build_info_items(elements, cfg, exclude_ids={e.id})
            after = _scores(without, cfg)
            diff = {ax: base[ax] - after[ax] for ax in AXES}
        # 조합 정보(이름+전화) 때문에 음수가 나올 수 있음 → 0 아래로는 표시하지 않음
        e.contribution = {ax: max(0.0, round(diff[ax], 1)) for ax in AXES}
        m = max(e.contribution.values())
        e.level = "red" if m >= lv["red_at"] else "orange" if m >= lv["orange_at"] else "yellow" if m > 0 else "none"
        e.needs_review = e.id in review
        e.action = default_action(e, cfg, scale, image_size)

    from pg.explain import explain
    return Analysis(image_id=image_id, elements=elements, info_items=items, scores=scores, review=review,
                    explain=explain(items, elements, cfg))


def rescore(elements: list[Element], cfg: dict[str, Any]) -> dict[str, float]:
    """사용자가 처리 방식을 바꿀 때 실시간 점수: keep이 아닌 요소는 지워진 것으로 본다."""
    removed = {e.id for e in elements if e.action not in ("keep", "review")}
    items, _ = build_info_items(elements, cfg, exclude_ids=removed)
    return {ax: round(v, 1) for ax, v in _scores(items, cfg).items()}
