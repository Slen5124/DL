"""5단계: 위험 요소를 '노출된 정보 항목'으로 바꾸고 중복을 합친다.

규칙 요약
- 탐지 기준값보다 낮은 요소는 무시
- 글자 기반 정보는 OCR로 읽힐 때만 인정 (ocr_min)
- 확신도 계수 = 탐지 계수 × (글자 기반이면) OCR 계수
- 계수가 review_below보다 낮으면 점수에서 빼고 '확인 필요'로 표시
- 같은 (type, value)는 하나로 합치고 근거 요소 id를 모은다
- 이름 + (전화 or 소속)이 있으면 name_combo 항목을 추가 (점수에서 대체 처리)
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from pg.schema import Element, InfoItem, PatternHit
from pg.verify.patterns import find_patterns, qr_patterns

# 패턴 → 정보 항목
PATTERN_TO_INFO = {
    "road_address": "exact_address",
    "apt_unit": "unit_number",
    "dong": "neighborhood_clue",
    "vehicle_plate": "vehicle_plate",
    "phone_full": "phone_full",
    "phone_partial": "phone_partial",
    "card_number": "critical_id",
    "rrn": "critical_id",
    "boarding_pass": "critical_id",
    "booking_ref": "booking_ref",
    "name": "name",
}

# 글자가 읽히면 그 자체로 동네 단서가 되는 클래스 (상호, 정류장, 약국·병원, 가게 지점)
CLUE_TEXT_CLASSES = {"shop_sign", "transit_sign", "medicine", "receipt", "address_sign"}


def _compact(text: str, n: int = 24) -> str:
    return re.sub(r"\s+", "", text)[:n]


def hangul_count(text: str) -> int:
    return len(re.findall(r"[가-힣]", text))


# 앞뒤에 문자·숫자·점·하이픈·물결·쉼표가 붙지 않은 독립 숫자 3~4자리 ("1203", "B 302")
_UNIT_NUM = re.compile(r"(?<![\w.\-~,])\d{3,4}(?![\w.\-~,])")
# 숫자나 영문 바로 뒤의 동·호·층 ("101동", "3층", "1203호", "B동") — "천호역", "호텔", "동물병원"은 아님
_UNIT_WORD = re.compile(r"[0-9A-Za-z]\s?[동호층]")


def looks_like_unit(text: str) -> bool:
    """동·호수 글자 대체 규칙. 날짜("01222.06.20~303.03.18"), 긴 숫자("591435"), "IP-217", "1-1"은 제외."""
    return bool(_UNIT_NUM.search(text) or _UNIT_WORD.search(text))


def pattern_opts(cfg: dict[str, Any]) -> dict[str, Any]:
    """find_patterns에 넘길 config 보조 설정."""
    p = cfg.get("patterns", {}) or {}
    return {"name_stopwords": p.get("en_name_stopwords"), "myeon_stopwords": p.get("myeon_suffix_stopwords"),
            "booking_stopwords": p.get("booking_stopwords")}


def clip_says_other_class(e: Element) -> bool:
    """CLIP이 G-DINO와 다른 클래스라고 본 경우 (clip_agree=False, clip_label이 'other'가 아님).
    애매한 기타(clip_label='other')는 여기 해당하지 않음 → (b) 안내 문구 규칙만 적용해 확인 단계와 점수가 같게 판단.
    clip_agree가 True·None이면 해당하지 않음 (예전처럼)."""
    return e.clip_agree is False and e.clip_label != "other"


def is_place_text(text: str, cfg: dict[str, Any]) -> bool:
    """자유 글자가 동네 단서가 될 만한가: 일반 안내·경고 단어(generic_sign_words)를 뺀 뒤 한글이 2글자 이상.
    OCR이 "주 의"처럼 띄어 읽는 경우가 있어 공백을 지운 글자에서 비교한다."""
    rest = re.sub(r"\s+", "", text)
    for w in (cfg.get("patterns", {}) or {}).get("generic_sign_words", []) or []:
        rest = re.sub(re.escape(re.sub(r"\s+", "", str(w))), "", rest, flags=re.I)
    return hangul_count(rest) >= 2


def class_info_allowed(e: Element, cfg: dict[str, Any]) -> bool:
    """신원 클래스(evidence_required_for)는 CLIP이 동의하지 않으면(clip_agree=False)
    클래스만으로 생기는 정보를 인정하지 않는다. None(CLIP 안 돌림)은 예전처럼 인정."""
    return not (e.cls in cfg.get("evidence_required_for", []) and e.clip_agree is False)


def det_factor(e: Element, cfg: dict[str, Any]) -> float:
    full = cfg["confidence"]["det_full"]
    return max(0.0, min(1.0, e.det_conf / full))


def ocr_factor(e: Element, cfg: dict[str, Any]) -> float:
    full = cfg["confidence"]["ocr_full"]
    return max(0.0, min(1.0, e.ocr_conf / full))


def is_detected(e: Element, cfg: dict[str, Any]) -> bool:
    th = cfg["classes"].get(e.cls, {}).get("det_threshold", 0.0)
    return e.det_conf >= th


def is_readable(e: Element, cfg: dict[str, Any]) -> bool:
    return bool(e.ocr_text.strip()) and e.ocr_conf >= cfg["confidence"]["ocr_min"]


def element_info(e: Element, cfg: dict[str, Any]) -> list[tuple[str, str, float]]:
    """요소 하나에서 나오는 (정보 type, value, 확신도 계수) 목록."""
    out: list[tuple[str, str, float]] = []
    det = det_factor(e, cfg)
    text_conf = det * ocr_factor(e, cfg)
    readable = is_readable(e, cfg)

    # 1) 글자 패턴 (읽힐 때만)
    pats: list[PatternHit] = list(e.patterns)
    if readable and not pats:
        pats = find_patterns(e.ocr_text, **pattern_opts(cfg))
    phone_is_place = e.cls in (cfg.get("phone_as_location_for", []) or [])
    if readable:
        for p in pats:
            if p.type in ("phone_full", "phone_partial") and phone_is_place:
                # 간판·정류장·주소판의 전화번호는 개인 신원이 아니라 가게·장소 단서
                out.append(("neighborhood_clue", "phone:" + p.value, text_conf))
            elif p.type in PATTERN_TO_INFO and p.type != "boarding_pass":
                out.append((PATTERN_TO_INFO[p.type], p.value, text_conf))

    # 2) QR 해독 결과 (해독됐으면 내용이 확실하므로 탐지 계수만)
    if e.qr_data:
        for p in qr_patterns(e.qr_data):
            if p.type in PATTERN_TO_INFO:
                out.append((PATTERN_TO_INFO[p.type], p.value, det))

    found_types = {t for t, _, _ in out}

    # 3) 클래스 자체가 주는 정보
    if readable and e.cls in CLUE_TEXT_CLASSES and "exact_address" not in found_types:
        # 영수증은 첫 단어(가게 이름)만, 나머지는 글자 전체를 단서 값으로.
        # 자유 글자는 (a) CLIP이 다른 클래스라고 보지 않았고 (b) 안내·경고 단어를 뺀 한글이 2글자 이상일 때만.
        # 영어만 있는 글자·안내문은 패턴으로 확인될 때만 인정.
        clue = e.ocr_text.split()[0] if e.cls == "receipt" else e.ocr_text
        if not clip_says_other_class(e) and is_place_text(clue, cfg):
            out.append(("neighborhood_clue", "text:" + _compact(clue), text_conf))
    # 동·호수 글자 대체: 이 요소에서 다른 패턴(번호판·전화·주소 등)이 하나도 안 나왔을 때만
    if (readable and e.cls == "apt_unit" and not pats and "unit_number" not in found_types
            and looks_like_unit(e.ocr_text)):
        out.append(("unit_number", "text:" + _compact(e.ocr_text), text_conf))
    allowed = class_info_allowed(e, cfg)
    if e.cls == "id_document" and allowed:
        out.append(("critical_id", f"id_document:{e.id}", det))
    if e.cls == "id_badge" and allowed:
        out.append(("affiliation", f"badge:{e.id}", det))
    if e.cls in cfg.get("assume_name_for", []) and "name" not in found_types and allowed:
        out.append(("name", f"assumed:{e.id}", det))
    if e.cls == "face":
        out.append(("face", f"face:{e.id}", det))
    if e.cls == "window_view":
        out.append(("neighborhood_clue", "window_view", det))
    return one_clue_per_element(out)


def one_clue_per_element(out: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    """한 요소에서 나온 neighborhood_clue는 하나만 (간판의 상호명과 전화번호가 위치 점수를 두 번 올리지 않게).
    확신도가 가장 높은 것, 같으면 상호명 글자(text:) 쪽. 다른 요소의 단서끼리는 따로 센다."""
    clues = [x for x in out if x[0] == "neighborhood_clue"]
    if len(clues) <= 1:
        return out
    best = max(clues, key=lambda x: (x[2], x[1].startswith("text:")))
    return [x for x in out if x[0] != "neighborhood_clue" or x is best]


def build_info_items(
    elements: Iterable[Element], cfg: dict[str, Any], exclude_ids: set[int] | None = None
) -> tuple[list[InfoItem], list[int]]:
    """정보 항목 목록과 '확인 필요' 요소 id 목록을 돌려준다."""
    exclude_ids = exclude_ids or set()
    review_below = cfg["confidence"]["review_below"]
    merged: dict[tuple[str, str], InfoItem] = {}
    review: list[int] = []

    for e in elements:
        if e.id in exclude_ids or not is_detected(e, cfg):
            continue
        low = False
        for itype, value, conf in element_info(e, cfg):
            if conf < review_below:
                low = True
                continue
            key = (itype, value)
            if key in merged:
                it = merged[key]
                it.conf = max(it.conf, conf)
                if e.id not in it.sources:
                    it.sources.append(e.id)
            else:
                merged[key] = InfoItem(itype, value, conf, [e.id])
        if low and not any(e.id in it.sources for it in merged.values()):
            review.append(e.id)

    items = list(merged.values())
    items.extend(_combo_items(items, cfg))
    return items, review


def _combo_items(items: list[InfoItem], cfg: dict[str, Any]) -> list[InfoItem]:
    names = [i for i in items if i.type == "name"]
    partners = [i for i in items if i.type in cfg["combo"]["name_with"]]
    if not names or not partners:
        return []
    n = max(names, key=lambda i: i.conf)
    p = max(partners, key=lambda i: i.conf)
    sources = sorted(set(n.sources) | set(p.sources))
    return [InfoItem("name_combo", f"{n.value}+{p.type}", min(n.conf, p.conf), sources)]
