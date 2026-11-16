from pathlib import Path

import pytest

from pg.config import load_config
from pg.info import build_info_items
from pg.schema import Element, load_elements
from pg.score import analyze, rescore

CFG = load_config()
EX = Path(__file__).resolve().parents[1] / "examples" / "delivery_photo.json"


def el(i, cls, text="", det=0.9, ocr=0.95, **kw):
    return Element(id=i, cls=cls, source="grounding_dino", det_conf=det, ocr_text=text, ocr_conf=ocr, **kw)


def test_delivery_example_matches_spec():
    """대화에서 정한 예시: 동네 단서 3개 → 위치 약 73, 전화 일부 → 신원 20."""
    a = analyze(load_elements(EX), CFG)
    assert a.scores["location"].score == pytest.approx(72.5, abs=0.1)
    assert a.scores["identity"].score == pytest.approx(20.0, abs=0.1)
    assert a.scores["location"].band == "red"
    assert a.scores["identity"].band == "green"
    sticker = next(e for e in a.elements if e.id == 1)
    assert sticker.contribution["identity"] == pytest.approx(20.0, abs=0.1)
    assert sticker.contribution["location"] == pytest.approx(14.8, abs=0.2)


def test_same_address_counted_once():
    els = [el(1, "parcel_mail", "서울 마포구 망원로 12"), el(2, "delivery_sticker", "망원로 12")]
    items, _ = build_info_items(els, CFG)
    addr = [i for i in items if i.type == "exact_address"]
    assert len(addr) == 1 and sorted(addr[0].sources) == [1, 2]


def test_name_combo_replaces_parts_on_identity():
    els = [el(1, "parcel_mail", "받는분: 김민수 서울 마포구 망원로 12 010-1234-5678")]
    a = analyze(els, CFG)
    # combo 0.85 + 주소 신원 0.2 → 1 - 0.15*0.8 = 0.88
    assert a.scores["identity"].score == pytest.approx(88.0, abs=0.1)
    assert a.scores["location"].score == pytest.approx(90.0, abs=0.1)


def test_unreadable_text_gives_nothing():
    a = analyze([el(1, "shop_sign", "행복약국", ocr=0.2)], CFG)
    assert a.scores["location"].score == 0.0


def test_low_confidence_goes_to_review():
    # 탐지는 기준값을 넘지만 계수가 낮음: 0.32/0.5 * 0.55/0.9 ≈ 0.39 < 0.40
    a = analyze([el(1, "shop_sign", "행복약국", det=0.32, ocr=0.55)], CFG)
    assert a.review == [1]
    # 예전 action "review" → 이제 등급 weak(추천 keep) + 확인 필요 표시
    assert a.elements[0].action == "keep" and a.elements[0].needs_review and a.elements[0].risk_tier == "weak"
    assert a.scores["location"].score == 0.0


def test_below_threshold_ignored():
    a = analyze([el(1, "id_document", det=0.10)], CFG)
    assert a.scores["identity"].score == 0.0 and a.review == []


def test_id_document_is_critical():
    a = analyze([el(1, "id_document", det=0.8)], CFG)
    assert a.scores["identity"].score == pytest.approx(95.0, abs=0.1)
    assert a.elements[0].level == "red" and a.elements[0].action == "replace"     # 신분증은 카드 전체 SD 교체


def test_card_number_luhn_drives_identity():
    good = analyze([el(1, "payment_card", "4111 1111 1111 1111")], CFG)
    bad = analyze([el(1, "payment_card", "4111 1111 1111 1112")], CFG)
    assert good.scores["identity"].score == pytest.approx(95.0, abs=0.1)
    assert bad.scores["identity"].score == 0.0


def test_qr_boarding_pass():
    e = Element(id=1, cls="qr_code", source="qr", det_conf=1.0,
                qr_data="M1KIM/MINSU           EABC123 ICNNRTKE 0705 123Y012A0012 100")
    a = analyze([e], CFG)
    assert a.scores["identity"].score == pytest.approx(95.0, abs=0.1)


def test_rescore_after_user_choice():
    els = load_elements(EX)
    a = analyze(els, CFG)
    for e in a.elements:
        e.action = "keep"
    a.elements[0].action = "blur"   # 배달 스티커만 처리
    s = rescore(a.elements, CFG)
    assert s["identity"] == 0.0
    assert s["location"] == pytest.approx(57.8, abs=0.1)


def test_more_clues_raise_location():
    one = analyze([el(1, "shop_sign", "행복약국")], CFG).scores["location"].score
    two = analyze([el(1, "shop_sign", "행복약국"), el(2, "transit_sign", "망원역 2번 출구")], CFG).scores["location"].score
    assert two > one
