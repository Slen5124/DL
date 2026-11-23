"""후보 등급(risk_tier)·추정 위험 점수·기본 처리·새 패턴·민감한 줄·마스크 테스트.
모두 가짜 예시 (실제 사진의 이름·주소·전화번호 없음)."""
import copy

import numpy as np
import pytest

from pg.config import load_config
from pg.info import element_info, en_place_name, risk_tier
from pg.mask import element_mask
from pg.schema import Element, TextLine
from pg.score import analyze, default_action
from pg.verify.lines import mark_sensitive
from pg.verify.patterns import find_patterns

CFG = load_config()


def el(i, cls, text="", det=0.6, ocr=0.95, bbox=None, source="grounding_dino", **kw):
    return Element(id=i, cls=cls, source=source, bbox=bbox or [10, 10, 110, 60], det_conf=det,
                   ocr_text=text, ocr_conf=ocr if text else 0.0, **kw)


def types(e):
    return {t for t, _, _ in element_info(e, CFG)}


# ---------------- 등급 ----------------

def test_unreadable_agreed_address_sign_is_inferred_and_scored():
    a = analyze([el(1, "address_sign", "A", clip_agree=True)], CFG)       # 한 글자만 읽힘 = 못 읽음
    e = a.elements[0]
    assert e.risk_tier == "inferred" and e.needs_review and a.review == [1]
    assert e.action == "erase"                                             # 판 통째로 LaMa
    assert [(i.type, i.value) for i in a.info_items] == [("exact_address", "inferred:1")]
    assert a.scores["location"].score == pytest.approx(90.0, abs=0.1)     # 확신도 = 탐지 계수(0.6/0.5 → 1)


def test_inferred_needs_clip_agreement_and_size():
    assert risk_tier(el(1, "address_sign", "", clip_agree=None), CFG) == "weak"
    assert risk_tier(el(1, "address_sign", "", clip_agree=False, clip_label="shop_sign"), CFG) == "weak"
    tiny = el(1, "address_sign", "", clip_agree=True, bbox=[10, 10, 60, 24])   # 짧은 변 14 < 16
    assert risk_tier(tiny, CFG) == "weak"
    a = analyze([tiny], CFG)
    assert a.scores["location"].score == 0.0 and a.elements[0].action == "keep"


def test_read_but_no_info_is_weak():
    a = analyze([el(1, "shop_sign", "OPEN", clip_agree=True)], CFG)
    assert a.elements[0].risk_tier == "weak" and a.elements[0].action == "keep"
    assert a.scores["location"].score == 0.0
    # 확신도 미달은 '못 읽음' → 추정
    assert risk_tier(el(1, "shop_sign", "가나다라", ocr=0.3, clip_agree=True), CFG) == "inferred"


def test_confirmed_from_text():
    a = analyze([el(1, "shop_sign", "행복약국", clip_agree=True)], CFG)
    assert a.elements[0].risk_tier == "confirmed" and a.elements[0].action == "replace"
    assert not a.elements[0].needs_review


def test_text_scan_candidates_never_inferred():
    # 보완 A: text_scan + CLIP address_sign + 글자 없음 → weak, 점수 없음
    e = el(1, "address_sign", "", source="text_scan", clip_agree=True, clip_label="address_sign")
    a = analyze([e], CFG)
    assert a.elements[0].risk_tier == "weak" and a.scores["location"].score == 0.0
    assert a.elements[0].action == "keep"
    # 글자에서 주소 패턴 → confirmed
    e2 = el(2, "address_sign", "테스트로 12", source="text_scan", clip_agree=True)
    a2 = analyze([e2], CFG)
    assert a2.elements[0].risk_tier == "confirmed" and a2.scores["location"].score > 80


def test_screen_inferred_has_no_score_but_is_processed():
    # 보완 B: screen → inferred_info []
    a = analyze([el(1, "screen", "", clip_agree=True)], CFG)
    e = a.elements[0]
    assert e.risk_tier == "inferred" and e.needs_review and e.action == "replace"
    assert a.info_items == [] and a.scores["identity"].score == 0.0


def test_undecoded_qr_is_inferred_fake_qr():
    a = analyze([Element(1, "qr_code", "qr", [10, 10, 60, 60], 1.0)], CFG)
    e = a.elements[0]
    assert e.risk_tier == "inferred" and e.action == "fake_qr" and e.needs_review
    assert a.scores["location"].score == 0.0 and a.scores["identity"].score == 0.0
    decoded = analyze([Element(1, "qr_code", "qr", [10, 10, 60, 60], 1.0, qr_data="tel 010-0000-1234")], CFG)
    assert decoded.elements[0].risk_tier == "confirmed"


def test_inferred_parcel_and_badge_items():
    a = analyze([el(1, "parcel_mail", "", clip_agree=True)], CFG)
    assert {i.type for i in a.info_items} == {"name"}          # 문서류는 못 읽으면 이름만 (주소 가정 안 함)
    assert a.elements[0].action == "replace"                              # 못 읽은 문서 → 빈 종이
    # CLIP 반대·애매는 예전처럼 이름 가정 금지
    assert "name" not in types(el(1, "parcel_mail", "", clip_agree=False, clip_label="other"))
    b = analyze([el(1, "id_badge", "", clip_agree=True)], CFG)
    assert {i.type for i in b.info_items} == {"affiliation"}   # 추정 이름 없음 → name_combo(0.85) 안 생김


def test_id_document_and_payment_card_defaults():
    doc = analyze([el(1, "id_document", "", clip_agree=True, det=0.8)], CFG)
    assert doc.elements[0].action == "replace" and doc.scores["identity"].score == pytest.approx(95.0, abs=0.1)
    card = analyze([el(1, "payment_card", "", clip_agree=True, det=0.8)], CFG)
    assert card.elements[0].risk_tier == "inferred" and card.elements[0].action == "replace"
    assert card.scores["identity"].score == pytest.approx(95.0, abs=0.1)


def test_document_action_depends_on_sensitive_lines():
    line = TextLine([[20, 20], [100, 20], [100, 30], [20, 30]], "TEL 010-0000-1234", 0.95, True, "pattern:phone_full")
    e = el(1, "receipt", "하늘분식 TEL 010-0000-1234", clip_agree=True, text_lines=[line])
    e.risk_tier = "confirmed"
    assert default_action(e, CFG) == "erase"
    e.text_lines = [TextLine(line.polygon, "하늘분식", 0.95, False, "")]
    assert default_action(e, CFG) == "replace"                            # 지울 줄이 없으면 전체 새로


def test_face_size_decides_replace_or_keep():
    big = Element(1, "face", "face", [0, 0, 50, 60], 0.9)                 # 작업 50px, scale 0.5 → 원본 100px
    small = Element(2, "face", "face", [100, 0, 140, 50], 0.9)            # 원본 80px
    a = analyze([big, small], CFG, scale=0.5)
    acts = {e.id: e.action for e in a.elements}
    assert acts == {1: "replace", 2: "replace"}                          # 원본 80px 얼굴도 새로 생성 (예전: 블러)


# ---------------- 영어 이름 (weak_clue) ----------------

def test_english_place_name_weak_clue():
    a = analyze([el(1, "shop_sign", "MAPLE HOUSE", clip_agree=True)], CFG)
    assert [(i.type, i.value) for i in a.info_items] == [("weak_clue", "en:MAPLEHOUSE")]
    assert a.scores["location"].score == pytest.approx(17.5, abs=0.1)
    assert a.elements[0].risk_tier == "confirmed"
    assert en_place_name("CAFE OPEN", CFG) is None                         # 일반 단어뿐
    assert en_place_name("Hello there my friend", CFG) is None             # 4단어
    assert en_place_name("ok", CFG) is None
    assert "weak_clue" not in types(el(1, "shop_sign", "MAPLE HOUSE", clip_agree=None))
    assert "weak_clue" not in types(el(1, "receipt", "MAPLE HOUSE", clip_agree=True))
    # 한글 상호명 단서가 있으면 약한 단서는 안 붙음
    assert types(el(1, "shop_sign", "MAPLE 행복약국", clip_agree=True)) == {"neighborhood_clue"}


# ---------------- 새 패턴 ----------------

def test_card_masked_and_business_no():
    hits = {(h.type, h.value) for h in find_patterns("카드 1234-56**-****-7890 승인")}
    assert ("card_masked", "123456******7890") in hits
    assert not [h for h in find_patterns("****-****-****-1234") if h.type == "card_masked"]   # 숫자 4개뿐
    biz = find_patterns("사업자 123-45-67890")
    assert [(h.type, h.value) for h in biz] == [("business_no", "1234567890")]               # 전화로 안 잡힘
    a = analyze([el(1, "receipt", "카드 1234-56**-****-7890", clip_agree=True)], CFG)
    assert a.scores["identity"].score == pytest.approx(35.0, abs=0.1)
    info = element_info(el(1, "receipt", "사업자 123-45-67890", clip_agree=True), CFG)
    assert ("neighborhood_clue", "bizno:1234567890") in {(t, v) for t, v, _ in info}


# ---------------- 민감한 줄 ----------------

def _lines(*texts, conf=0.95):
    out = []
    for k, t in enumerate(texts):
        y = 10 + k * 15
        out.append(TextLine([[10, y], [100, y], [100, y + 10], [10, y + 10]], t, conf if t else 0.0))
    return out


def test_receipt_sensitive_lines():
    e = el(1, "receipt", "", text_lines=_lines("[영수증]", "하늘분식", "2026-01-01 12:30", "합계 12,000원",
                                               "카드 1234-56**-****-7890", "사업자 123-45-67890", "", "승인 12345678"))
    e.ocr_text = " ".join(l.text for l in e.text_lines if l.text)
    e.ocr_conf = 0.95
    mark_sensitive(e, CFG)
    reasons = [l.reason for l in e.text_lines]
    assert reasons[0] == "" and reasons[2] == "" and reasons[3] == ""     # 머리글, 날짜·시간, 금액
    assert reasons[1] == "store"
    assert reasons[4] == "pattern:card_masked" and reasons[5] == "pattern:business_no"
    assert reasons[6] == "unread" and reasons[7] == "digits"


def test_payment_card_lines_and_other_classes():
    e = el(1, "payment_card", "", text_lines=_lines("BANK", "5432 12", "HONG GILDONG", "VALID 12/30"))
    mark_sensitive(e, CFG)
    assert [l.reason for l in e.text_lines] == ["", "card_digits", "card_name", "card_digits"]
    s = el(2, "shop_sign", "", text_lines=_lines("", "010-0000-1234"))
    mark_sensitive(s, CFG)
    assert not any(l.sensitive for l in s.text_lines)                     # 간판은 줄 표시 안 함 (판 통째로)


# ---------------- 마스크 ----------------

def test_masks_plate_whole_lines_band_and_region():
    cfg = copy.deepcopy(CFG)
    cfg["mask"]["dilate"] = {k: 0 for k in cfg["mask"]["dilate"]}
    plate = el(1, "address_sign", "테스트로 12", bbox=[50, 20, 150, 70],
               text_polygons=[[[60, 30], [80, 30], [80, 40], [60, 40]]])
    m, t = element_mask(plate, (200, 100), cfg)
    assert t == "bbox" and m[22, 52] and m[45, 145] and m[17, 45]          # 판 전체 + 8% 넓힘 (구석 포함)
    rc = el(2, "receipt", "", bbox=[20, 10, 120, 90], text_lines=[
        TextLine([[40, 40], [60, 40], [60, 50], [40, 50]], "010-0000-1234", 0.95, True, "pattern:phone_full"),
        TextLine([[40, 70], [60, 70], [60, 80], [40, 80]], "김밥", 0.95, False, "")])
    m, t = element_mask(rc, (200, 100), cfg)
    assert t == "lines" and m[45, 22] and m[45, 118]                       # 문서 폭 전체 띠
    assert not m[75, 50] and not m[20, 50]                                 # 민감하지 않은 줄·빈 곳은 그대로
    m, t = element_mask(rc, (200, 100), cfg, region="whole")
    assert t == "bbox" and m[75, 50] and m[20, 50]                         # 전체 교체는 상자 전체
