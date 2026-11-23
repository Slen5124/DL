"""밤 거리 사진에서 찾은 문제: 판 클래스 엉터리 읽기, CLIP '다른 클래스' 판정, 지역번호 없는 가게 번호 — 가짜 예시만."""
from __future__ import annotations

from pg.config import load_config
from pg.info import clip_says_other_class, element_info, risk_tier
from pg.schema import Element
from pg.score import analyze
from pg.verify.patterns import find_patterns, find_phone

CFG = load_config()
SIZE = (1600, 1200)


def el(cls, text, agree=True, label=None, source="grounding_dino", det=0.50, bbox=(500, 600, 700, 660), eid=1):
    return Element(eid, cls, source, list(bbox), det, ocr_text=text, ocr_conf=0.9 if text else 0.0,
                   patterns=find_patterns(text), clip_agree=agree, clip_label=label or cls)


def kinds(e):
    return {t for t, _, _ in element_info(e, CFG)}


# ---------------- 1. 판 클래스 ----------------

def test_garbled_plate_is_inferred():
    e = el("license_plate", "4=4068-")                                   # 패턴 안 맞는 엉터리 읽기
    a = analyze([e], CFG, "t", image_size=SIZE)
    x = a.elements[0]
    assert x.risk_tier == "inferred" and x.action == "erase"
    assert [(i.type, i.value) for i in a.info_items] == [("vehicle_plate", "inferred:1")]


def test_readable_plate_is_confirmed():
    a = analyze([el("license_plate", "12가3456")], CFG, "t", image_size=SIZE)
    assert a.elements[0].risk_tier == "confirmed"
    assert any(i.type == "vehicle_plate" and i.value != "inferred:1" for i in a.info_items)


def test_plate_rule_keeps_other_conditions():
    assert risk_tier(el("license_plate", "4=4068-", agree=False), CFG, SIZE) == "weak"   # CLIP 동의 필요
    assert risk_tier(el("license_plate", "4=4068-", det=0.35), CFG, SIZE) == "weak"      # 확신도 0.40 미만
    assert risk_tier(el("license_plate", "4=4068-", bbox=(0, 600, 200, 660)), CFG, SIZE) == "weak"  # 가장자리
    assert risk_tier(el("apt_unit", "#@!"), CFG, SIZE) == "inferred"
    assert risk_tier(el("address_sign", "--"), CFG, SIZE) == "inferred"


def test_other_classes_keep_read_but_empty_as_weak():
    assert risk_tier(el("shop_sign", "OPEN", det=0.6), CFG, SIZE) == "weak"


# ---------------- 2. CLIP '다른 클래스' ----------------

def test_same_label_low_prob_is_not_other_class():
    e = el("shop_sign", "수부동산 코마트", agree=False, label="shop_sign", source="text_scan", det=0.42)
    assert not clip_says_other_class(e, CFG)
    assert "neighborhood_clue" in kinds(e)
    assert risk_tier(e, CFG, SIZE) == "confirmed"
    g = el("shop_sign", "수부동산 코마트", agree=False, label="address_sign", source="text_scan")   # 같은 그룹(sign)
    assert not clip_says_other_class(g, CFG) and "neighborhood_clue" in kinds(g)


def test_other_label_still_blocks_clue():
    e = el("shop_sign", "수부동산 코마트", agree=False, label="ticket", source="text_scan", det=0.42)
    assert clip_says_other_class(e, CFG)
    assert "neighborhood_clue" not in kinds(e)
    assert not clip_says_other_class(el("shop_sign", "x", agree=False, label="other"), CFG)


def test_text_scan_still_cannot_be_inferred():
    e = el("shop_sign", "", agree=True, source="text_scan", det=0.9)
    assert risk_tier(e, CFG, SIZE) == "weak"
    p = el("license_plate", "4=4068-", source="text_scan", det=0.9)         # 판 클래스라도 text_scan은 추정 불가
    assert risk_tier(p, CFG, SIZE) == "weak"


# ---------------- 3. 지역번호 없는 가게 번호 ----------------

def test_local_shop_number_after_label():
    e = el("shop_sign", "T.954-8207", det=0.6)
    assert ("neighborhood_clue", "phone:9548207") in {(t, v) for t, v, _ in element_info(e, CFG)}
    for t in ("TEL 954-8207", "☎ 954-8207", "전화 954-8207"):
        assert [h.type for h in find_phone(t)] == ["phone_local"], t
    st = el("delivery_sticker", "TEL 954-8207", det=0.6)
    assert ("neighborhood_clue", "phone:9548207") in {(t, v) for t, v, _ in element_info(st, CFG)}


def test_bare_numbers_are_not_phones():
    assert find_phone("954-8207") == []
    assert find_phone("2026-1103") == []
    assert [h.type for h in find_phone("TEL 010-1234-5678")] == ["phone_full"]   # 전체 번호는 예전대로
    assert "neighborhood_clue" not in kinds(el("shop_sign", "954-8207", det=0.6))
    assert "neighborhood_clue" not in kinds(el("receipt", "T.954-8207", det=0.6))    # 간판·스티커류만
