"""5단계: 위험 요소를 '노출된 정보 항목'으로 바꾸고 중복을 합친다.

규칙 요약
- 탐지 기준값보다 낮은 요소는 무시
- 글자 기반 정보는 OCR로 읽힐 때만 인정 (ocr_min)
- 확신도 계수 = 탐지 계수 × (글자 기반이면) OCR 계수
- 계수가 review_below보다 낮으면 점수에서 빼고 '확인 필요'로 표시
- 같은 (type, value)는 하나로 합치고 근거 요소 id를 모은다
- 이름 + (전화 or 소속)이 있으면 name_combo 항목을 추가 (점수에서 대체 처리)
- 후보 등급(risk_tier): confirmed(읽어서 정보가 나옴) / inferred(CLIP 동의 + 못 읽음 → config inferred_info로
  클래스별 정보 항목, 값 "inferred:{id}", 확신도 = 탐지 계수) / weak(나머지, 점수 없음)
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from pg.schema import Element, InfoItem, PatternHit
from pg.verify.patterns import find_patterns, phone_kind, qr_patterns

PHONE_TYPES = ("phone_full", "phone_partial", "phone_rep")

# 패턴 → 정보 항목 (전화번호는 phone_info에서 업체/개인으로 나눔)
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
    "card_masked": "card_masked",
    "business_no": "neighborhood_clue",          # 값은 "bizno:번호" (가게 번호라 신원이 아니라 위치 단서)
}

# 글자가 읽히면 그 자체로 동네 단서가 되는 클래스 (상호, 정류장, 약국·병원, 가게 지점)
CLUE_TEXT_CLASSES = {"shop_sign", "transit_sign", "medicine", "receipt", "address_sign"}


def _compact(text: str, n: int = 24) -> str:
    return re.sub(r"\s+", "", text)[:n]


def hangul_count(text: str) -> int:
    return len(re.findall(r"[가-힣]", text))


# 숫자나 영문 바로 뒤의 동·호·층 ("101동", "3층", "1203호", "B동") — "천호역", "호텔", "동물병원"은 아님
_UNIT_WORD = re.compile(r"[0-9A-Za-z]\s?[동호층]")
# 문서번호·연도·날짜가 있는 글자는 동·호수가 아님
_UNIT_EXCLUDE = [
    re.compile(r"제\s?[0-9A-Za-z][0-9A-Za-z\-]*\s?호"),          # 제ABC-2022-109호
    re.compile(r"\d\s?-\s?\d+\s?호"),                           # …-109호
    re.compile(r"(19|20)\d{2}\s?년"),                            # 2002년
    re.compile(r"\d{2,4}\s?[./-]\s?\d{1,2}\s?[./-]\s?\d{1,2}"),  # 2026.01.01, 26-1-1
    re.compile(r"\d{1,2}\s?월\s?\d{1,2}\s?일"),                   # 1월 1일
]


# 숫자만 있는 문 번호판: 공백을 지운 글자 전체가 영문 0~1자 + 숫자 3~4자리 ("1203", "B302", "B 302")
_UNIT_PLATE_ONLY = re.compile(r"[A-Za-z]?\d{3,4}")


def looks_like_unit(text: str) -> bool:
    """동·호수 글자 대체 규칙 (apt_unit 요소에만 쓰임).
    - 아파트 현관 번호판처럼 글자 전체가 숫자 번호뿐이면 인정 ("1203", "B 302")
    - 그 밖에는 숫자·영문 바로 뒤의 동·호·층만. 문서번호·연도·날짜가 있으면 제외."""
    if _UNIT_PLATE_ONLY.fullmatch(re.sub(r"\s+", "", text)):
        return True
    if any(rx.search(text) for rx in _UNIT_EXCLUDE):
        return False
    return bool(_UNIT_WORD.search(text))


def pattern_opts(cfg: dict[str, Any]) -> dict[str, Any]:
    """find_patterns에 넘길 config 보조 설정."""
    p = cfg.get("patterns", {}) or {}
    return {"name_stopwords": p.get("en_name_stopwords"), "myeon_stopwords": p.get("myeon_suffix_stopwords"),
            "booking_stopwords": p.get("booking_stopwords"), "ko_name_stopwords": p.get("ko_name_stopwords")}


def clip_says_other_class(e: Element, cfg: dict[str, Any] | None = None) -> bool:
    """CLIP이 G-DINO와 다른 클래스라고 본 경우: clip_agree=False이고, clip_label이 'other'가 아니며
    요소 클래스와 다르고 같은 그룹(clip.reclass_groups)도 아님.
    clip_label이 클래스와 같거나 같은 그룹이면 확률이 낮아 clip_agree=False여도 '반대'로 보지 않는다
    (예: text_scan 간판 후보 — CLIP 1등이 shop_sign인데 확률이 기준 미만). clip_agree 값은 그대로 둔다.
    애매한 기타(clip_label='other')는 해당하지 않음 → (b) 안내 문구 규칙만. clip_agree가 True·None이면 해당하지 않음."""
    if e.clip_agree is not False or e.clip_label == "other":
        return False
    if e.clip_label == e.cls:
        return False
    groups = (((cfg or {}).get("clip", {}) or {}).get("reclass_groups", {}) or {}).values()
    return not any(e.cls in g and e.clip_label in g for g in groups)


# (b) 짧은 이름 규칙을 쓰는 간판류
SHORT_NAME_CLASSES = {"shop_sign", "transit_sign", "address_sign"}


def _pcfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("patterns", {}) or {}


def strip_generic(text: str, cfg: dict[str, Any]) -> str:
    """공백을 지운 뒤 안내·경고 단어를 지운 글자 (OCR이 "주 의"처럼 띄어 읽어도 걸리게)."""
    rest = re.sub(r"\s+", "", text)
    for w in _pcfg(cfg).get("generic_sign_words", []) or []:
        rest = re.sub(re.escape(re.sub(r"\s+", "", str(w))), "", rest, flags=re.I)
    return rest


def is_sentence(text: str, cfg: dict[str, Any]) -> bool:
    """문장 어미로 끝나는가 ("~계십니까?", "~하세요", "~합니다")."""
    t = text.rstrip()
    t2 = t.rstrip("!?.~ ")
    for end in _pcfg(cfg).get("sentence_endings", []) or []:
        end = str(end)
        if t.endswith(end) or (end[-1] not in "?." and t2.endswith(end)):
            return True
    return False


def has_place_suffix(text: str, cfg: dict[str, Any]) -> bool:
    """(a) 상호·지명 접미어. 2글자 이상은 어디에 있어도, 한 글자는 '한글 2~6글자 단어의 끝'일 때만."""
    p = _pcfg(cfg)
    suffixes = [str(s) for s in p.get("place_suffixes", []) or []]
    stop = {str(s) for s in p.get("place_suffix_stopwords", []) or []}
    rest = strip_generic(text, cfg)
    if any(s in rest for s in suffixes if len(s) >= 2):
        return True
    singles = {s for s in suffixes if len(s) == 1}
    for tok in text.split():
        if re.search(r"\d", tok):           # "06시", "50분", "01일(시)06시" 같은 숫자 섞인 단어는 지명 아님
            continue
        h = "".join(re.findall(r"[가-힣]", tok))
        if 2 <= len(h) <= 6 and h[-1] in singles and h not in stop and not h.endswith("으로"):
            return True
    return False


def is_place_text(text: str, cfg: dict[str, Any], e: Element | None = None) -> bool:
    """자유 글자가 '장소 이름처럼 생긴 글자'인가 (동네 단서로 인정할지).
    - 안내·경고 단어를 뺀 한글이 2글자 미만이면 아님
    - 문장 어미로 끝나면 아님
    - (a) 상호·지명 접미어가 있으면 인정
    - 한글 20글자 초과면 (a) 없이는 문장으로 보고 아님
    - (b) 간판류 + CLIP 동의 + 한글 2~12글자면 인정"""
    hc = hangul_count(strip_generic(text, cfg))
    if hc < 2 or is_sentence(text, cfg):
        return False
    if has_place_suffix(text, cfg):
        return True
    if hc > 20:
        return False
    return bool(e is not None and e.cls in SHORT_NAME_CLASSES and e.clip_agree is True and hc <= 12)


def _header_regex(word: str) -> re.Pattern:
    """머리글 단어를 글자 사이 띄어쓰기와 상관없이 찾는 정규식 ("[영 수 증]")."""
    chars = [re.escape(c) for c in re.sub(r"\s+", "", word)]
    return re.compile(r"\s*".join(chars), re.I)


def receipt_store_name(text: str, cfg: dict[str, Any]) -> str | None:
    """영수증 가게 이름: 머리글 단어(띄어 읽기 포함)와 한글 1글자 이하 단어를 건너뛰고,
    문장 어미가 아니고 안내 단어를 뺀 한글이 2~12글자인 첫 단어."""
    t = text
    for w in _pcfg(cfg).get("receipt_header_words", []) or []:
        t = _header_regex(str(w)).sub(" ", t)
    for tok in t.split():
        tok = tok.strip("[](){}<>-_|:;,.·*#=~!?\"'")
        if hangul_count(tok) <= 1 or is_sentence(tok, cfg):
            continue
        if 2 <= hangul_count(strip_generic(tok, cfg)) <= 12:
            return tok
    return None


def phone_info(p: PatternHit, e: Element, cfg: dict[str, Any], conf: float) -> tuple[str, str, float] | None:
    """전화번호 → 정보 항목. 대표번호(15xx·16xx·18xx)는 전국 공통이라 정보 없음(None).
    지역번호는 업체 번호(위치 단서). 휴대폰은 개인 물건 클래스(phone_identity_for)에서만 신원,
    간판류(phone_as_location_for)·그 밖의 클래스는 위치 단서."""
    if p.type == "phone_rep":
        return None
    personal = e.cls in (cfg.get("phone_identity_for", []) or [])
    place = e.cls in (cfg.get("phone_as_location_for", []) or [])
    if phone_kind(p) == "business" or place or not personal:
        return ("neighborhood_clue", "phone:" + p.value, conf)
    return (PATTERN_TO_INFO[p.type], p.value, conf)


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
    if readable:
        for p in pats:
            if p.type in PHONE_TYPES:
                item = phone_info(p, e, cfg, text_conf)
                if item:
                    out.append(item)
            elif p.type == "business_no":
                out.append(("neighborhood_clue", "bizno:" + p.value, text_conf))
            elif p.type == "waybill":                # 운송장 번호: 송장·배달 스티커만 (배송 조회로 받는 사람 정보 일부)
                if e.cls in (cfg.get("waybill_classes", []) or []):
                    out.append(("waybill", p.value, text_conf))
            elif p.type == "phone_local":            # 라벨 뒤 지역번호 없는 가게 번호: 간판류·스티커류만
                if e.cls in (cfg.get("phone_local_for", []) or []):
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
        # 자유 글자는 CLIP이 다른 클래스라고 보지 않았고(clip_says_other_class 아님) 장소 이름처럼 생겼을 때만.
        # 영수증은 머리글을 건너뛴 가게 이름 한 단어, 나머지는 글자 전체가 장소 이름 같아야 함.
        # 영어만 있는 글자·안내문·문장은 패턴으로 확인될 때만 인정.
        if not clip_says_other_class(e, cfg):
            if e.cls == "receipt":
                clue = receipt_store_name(e.ocr_text, cfg)
            else:
                clue = e.ocr_text if is_place_text(e.ocr_text, cfg, e) else None
            if clue:
                out.append(("neighborhood_clue", "text:" + _compact(clue), text_conf))
    # 영어 건물·상호 이름 → 약한 동네 단서 (다른 동네 단서가 없을 때만)
    if (readable and e.cls in EN_NAME_CLASSES and e.clip_agree is True
            and not any(t in ("neighborhood_clue", "exact_address") for t, _, _ in out)):
        name = en_place_name(e.ocr_text, cfg)
        if name:
            out.append(("weak_clue", "en:" + _compact(name.upper()), text_conf))
    # 동·호수 글자 대체: 이 요소에서 다른 패턴(번호판·전화·주소 등)이 하나도 안 나왔을 때만
    if (readable and e.cls == "apt_unit" and not pats and "unit_number" not in found_types
            and looks_like_unit(e.ocr_text)):
        out.append(("unit_number", "text:" + _compact(e.ocr_text), text_conf))
    allowed = class_info_allowed(e, cfg)
    if e.cls == "id_document" and allowed:
        out.append(("critical_id", f"id_document:{e.id}", det))
    if e.cls == "id_badge" and allowed:
        out.append(("affiliation", f"badge:{e.id}", det))
    # 가정된 이름: 글자가 하나라도 읽힌 물건만 (글자 없는 물체는 이름이 있다고 볼 근거가 없음)
    if e.cls in cfg.get("assume_name_for", []) and "name" not in found_types and allowed and readable:
        out.append(("name", f"assumed:{e.id}", det))
    if e.cls == "face" and e.risk_tier != "weak" and e.clip_agree is not False:
        # 얼굴은 사진 전체에서 항목 하나로 묶임 (점수는 score.item_p에서 얼굴 수로 계산).
        # 알아볼 수 없을 만큼 작은 얼굴(score.face_unidentifiable → weak)과 2차 확인(눈·코·입, CLIP)에
        # 실패한 얼굴(clip_agree=False, detect.face)은 정보 없음 → 약한 후보
        out.append(("face", "faces", det))
    if e.cls == "window_view":
        out.append(("neighborhood_clue", "window_view", det))
    return one_clue_per_element(out)


EN_NAME_CLASSES = {"shop_sign", "address_sign"}
_EN_WORD = re.compile(r"[A-Z][A-Za-z0-9&'.\-]*")


def en_place_name(text: str, cfg: dict[str, Any]) -> str | None:
    """영어 건물·상호 이름: 글자 전체가 대문자로 시작하는 영어 단어 1~3개(문자 3개 이상).
    단어가 전부 en_place_stopwords(OPEN, CAFE …)이면 아님."""
    words = text.split()
    if not 1 <= len(words) <= 3 or not all(_EN_WORD.fullmatch(w) for w in words):
        return None
    if len(re.findall(r"[A-Za-z]", text)) < 3:
        return None
    stop = {str(w).upper() for w in _pcfg(cfg).get("en_place_stopwords", []) or []}
    if all(w.upper().strip(".'&-") in stop for w in words):
        return None
    return " ".join(words)


# ---------------- 후보 등급 ----------------

CLASS_ONLY_PREFIXES = ("id_document:", "badge:", "assumed:")     # 글자를 읽지 않아도 클래스만으로 생기는 정보


def _icfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("inferred", {}) or {}


def read_chars(e: Element, cfg: dict[str, Any]) -> int:
    """읽힌 글자(한글·영문·숫자) 수. OCR 확신도가 ocr_min 미만이면 0."""
    if not is_readable(e, cfg):
        return 0
    return len(re.findall(r"[가-힣A-Za-z0-9]", e.ocr_text))


def is_read(e: Element, cfg: dict[str, Any]) -> bool:
    """'읽음' = (다시 읽기 뒤) 읽힌 글자가 inferred.min_chars(2) 이상이고 확신도 기준 이상."""
    return read_chars(e, cfg) >= int(_icfg(cfg).get("min_chars", 2))


def big_enough(e: Element, cfg: dict[str, Any]) -> bool:
    if not e.bbox:
        return False
    x1, y1, x2, y2 = e.bbox
    return min(x2 - x1, y2 - y1) >= float(_icfg(cfg).get("min_short_side", 16))


def touches_edge(e: Element, image_size: tuple[int, int], margin: float) -> bool:
    """상자가 사진 가장자리(가로·세로 × margin) 안에 닿는가 = 잘린 물체."""
    W, H = image_size
    x1, y1, x2, y2 = e.bbox
    return x1 <= W * margin or y1 <= H * margin or x2 >= W * (1 - margin) or y2 >= H * (1 - margin)


def presence_risk(e: Element, cfg: dict[str, Any]) -> bool:
    """존재 자체가 위험한 물건 (판 클래스 plate_classes + 송장·배달 스티커 presence_risk_classes):
    CLIP이 동의하고 확정 정보가 없으면 읽힌 글자 수와 상관없이 추정 위험."""
    return e.cls in set((cfg.get("plate_classes", []) or []) + (cfg.get("presence_risk_classes", []) or []))


def clip_supports(e: Element, cfg: dict[str, Any]) -> bool:
    """추정 위험의 CLIP 조건: clip_agree=True. 존재 위험 물건(presence_risk_classes)은 CLIP 1등 라벨이 지금 클래스와
    같아도 인정 — 다른 그룹에서 CLIP 1등 클래스로 재분류된 경우(G-DINO 'medicine' → CLIP 'parcel_mail')는
    clip_agree가 False로 남지만 CLIP 자신은 그 클래스라고 본 것. CLIP이 다른 클래스라고 보면 해당 없음."""
    if e.clip_agree is True:
        return True
    return e.cls in (cfg.get("presence_risk_classes", []) or []) and bool(e.clip_label) and e.clip_label == e.cls


def inferred_eligible(e: Element, cfg: dict[str, Any], image_size: Optional[tuple[int, int]] = None) -> bool:
    """추정 위험이 될 수 있는 요소: CLIP 동의 + 대상 클래스 + 크기 + 탐지 확신도 기준.
    사진 크기(image_size, 작업 사본)를 알면 가장자리에 잘린 상자·사진 대비 너무 작은 상자도 제외.
    text_scan 후보는 제외 (글자가 있어서 찾은 후보라 '읽어서 정보가 나오면 confirmed, 아니면 weak')."""
    c = _icfg(cfg)
    if not (e.source != "text_scan" and clip_supports(e, cfg)
            and e.cls in (c.get("classes", []) or []) and big_enough(e, cfg)):
        return False
    if e.det_conf < float(c.get("min_det_conf", 0.0)):
        return False
    if image_size and image_size[0] > 0 and image_size[1] > 0:
        if touches_edge(e, image_size, float(c.get("edge_margin", 0.0))):
            return False
        x1, y1, x2, y2 = e.bbox
        if (x2 - x1) * (y2 - y1) < float(c.get("min_area_ratio", 0.0)) * image_size[0] * image_size[1]:
            return False
    return True


def risk_tier(e: Element, cfg: dict[str, Any], image_size: Optional[tuple[int, int]] = None) -> str:
    """confirmed | inferred | weak. image_size(작업 사본 [가로, 세로])를 주면 가장자리·면적 조건도 본다."""
    if not is_detected(e, cfg):
        return "weak"
    rb = cfg["confidence"]["review_below"]
    base = element_info(e, cfg)
    scored = [x for x in base if x[2] >= rb]
    if e.cls in ("face", "window_view"):
        return "confirmed" if scored else "weak"
    if e.cls == "qr_code":
        if scored:
            return "confirmed"
        return "inferred" if (not e.qr_data and big_enough(e, cfg)) else "weak"
    if any(not v.startswith(CLASS_ONLY_PREFIXES) for _, v, _ in scored):
        return "confirmed"                           # 글자·QR에서 정보가 읽힘
    plate = presence_risk(e, cfg)
    if inferred_eligible(e, cfg, image_size) and (not is_read(e, cfg) or (base and not scored) or plate):
        # 못 읽음, 또는 읽은 정보가 모두 확신도 미달, 또는 판·송장류인데 확정 정보 없음(엉터리로 읽힘)
        return "inferred"
    if scored:
        return "confirmed"                           # 클래스만으로 생긴 정보 (CLIP을 안 돌린 예전 결과 등)
    return "weak"


def inferred_items(e: Element, cfg: dict[str, Any], have: set[str]) -> list[tuple[str, str, float]]:
    """추정 위험 요소의 정보 항목 (이미 나온 종류는 빼고). 확신도 계수 = 탐지 계수."""
    types = ((cfg.get("inferred_info", {}) or {}).get(e.cls, []) or [])
    det = det_factor(e, cfg)
    return [(t, f"inferred:{e.id}", det) for t in types if t not in have]


def one_clue_per_element(out: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    """한 요소에서 나온 neighborhood_clue는 하나만 (간판의 상호명과 전화번호가 위치 점수를 두 번 올리지 않게).
    확신도가 가장 높은 것, 같으면 상호명 글자(text:) 쪽. 다른 요소의 단서끼리는 따로 센다."""
    clues = [x for x in out if x[0] == "neighborhood_clue"]
    if clues:                                       # 동네 단서가 있으면 약한 단서는 뺌
        out = [x for x in out if x[0] != "weak_clue"]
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
        info = element_info(e, cfg)
        tier = e.risk_tier or risk_tier(e, cfg)       # score.analyze가 사진 크기로 미리 계산해 둔 등급 우선
        if tier == "inferred":
            info = info + inferred_items(e, cfg, {t for t, _, _ in info})
            review.append(e.id)                       # 추정 위험은 '확인 필요'
        for itype, value, conf in info:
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
        if low and tier != "inferred" and not any(e.id in it.sources for it in merged.values()):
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
