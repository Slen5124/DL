"""사람이 읽는 설명: 위치 반경·단계, 신원 특정 단계 (가짜 요소·정보 항목만)."""
from __future__ import annotations

import pytest

from pg import explain as X
from pg.config import load_config
from pg.schema import Element, InfoItem, PatternHit
from pg.score import analyze


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def el(i, cls, tier="confirmed"):
    e = Element(id=i, cls=cls, source="gdino", bbox=[0, 0, 10, 10])
    e.risk_tier = tier
    return e


def it(t, v, src, conf=1.0):
    return InfoItem(t, v, conf, list(src))


def loc(items, els, cfg, inferred=False):
    return X.location_explain(items, {e.id: e for e in els}, cfg, inferred)


def ide(items, els, cfg, inferred=False):
    return X.identity_explain(items, {e.id: e for e in els}, cfg, inferred)


# ---------------- A. 위치 반경 ----------------

def test_single_clue_radius_and_level(cfg):
    els = [el(1, "shop_sign"), el(2, "address_sign"), el(3, "transit_sign"), el(4, "window_view")]
    cases = [
        ([it("exact_address", "서울 …로 12", [2])], 20, "building"),
        ([it("neighborhood_clue", "bizno:123-45-67890", [1])], 50, "block"),
        ([it("neighborhood_clue", "phone:02-123-4567", [1])], 100, "block"),
        ([it("neighborhood_clue", "text:진원서적", [1])], 300, "neighborhood"),
        ([it("neighborhood_clue", "text:천호", [3])], 500, "neighborhood"),
        ([it("weak_clue", "en:SEOULTOWER", [1])], 500, "neighborhood"),
        ([it("neighborhood_clue", "text:진관1로", [2])], 1000, "district"),
        ([it("neighborhood_clue", "역삼동", [1])], 1500, "district"),
        ([it("neighborhood_clue", "window_view", [4])], 2000, "district"),
        ([it("neighborhood_clue", "text:GS25역삼점", [1])], 20000, "city"),
    ]
    for items, r, lv in cases:
        out = loc(items, els, cfg)
        assert out["radius_m"] == r and out["level"] == lv, (items[0].value, out)
        assert out["reasons"][0]["sources"] == items[0].sources


def test_no_clue_is_unknown_and_plate_or_unit_alone_has_no_radius(cfg):
    els = [el(1, "license_plate"), el(2, "apt_unit")]
    assert loc([], els, cfg)["level"] == "unknown"
    out = loc([it("vehicle_plate", "12가3456", [1]), it("unit_number", "1203호", [2])], els, cfg)
    assert out["radius_m"] is None and out["level_name"] == "알 수 없음"


def test_home_rule_unit_plus_address(cfg):
    els = [el(1, "parcel_mail"), el(2, "parcel_mail")]
    out = loc([it("exact_address", "…로 12", [1]), it("unit_number", "101동 1203호", [2])], els, cfg)
    assert out["radius_m"] == 10 and out["level"] == "home" and out["level_name"] == "집"
    assert out["reasons"][0]["kind"] == "home" and out["reasons"][0]["sources"] == [1, 2]


def test_combination_shrinks_by_distinct_kinds_with_floor(cfg):
    els = [el(1, "shop_sign"), el(2, "shop_sign"), el(3, "transit_sign"), el(4, "window_view")]
    shop = it("neighborhood_clue", "text:가게", [1])
    shop2 = it("neighborhood_clue", "text:다른가게", [2])
    assert loc([shop, shop2], els, cfg)["radius_m"] == 300                     # 같은 종류는 안 좁힘
    two = loc([shop, it("neighborhood_clue", "text:천호", [3])], els, cfg)
    assert two["radius_m"] == pytest.approx(180) and two["level"] == "neighborhood"
    three = loc([shop, it("neighborhood_clue", "text:천호", [3]), it("neighborhood_clue", "window_view", [4])], els, cfg)
    assert three["radius_m"] == pytest.approx(108) and three["level"] == "block"
    assert [r["kind"] for r in three["reasons"]] == ["shop_name", "station", "window"]
    many = loc([it("exact_address", "a", [1]), it("neighborhood_clue", "bizno:1", [1]),
                it("neighborhood_clue", "phone:02", [2]), it("neighborhood_clue", "text:천호", [3])], els, cfg)
    assert many["radius_m"] == 20                                               # 하한 20m
    chain = loc([shop, it("neighborhood_clue", "text:스타벅스", [2])], els, cfg)
    assert chain["radius_m"] == 300                                             # 넓은 단서(체인점)는 안 좁힘


def test_confirmed_vs_inferred(cfg):
    els = [el(1, "shop_sign"), el(2, "address_sign", tier="inferred")]
    items = [it("neighborhood_clue", "text:가게", [1]), it("exact_address", "inferred:2", [2])]
    c, w = loc(items, els, cfg), loc(items, els, cfg, inferred=True)
    assert c["radius_m"] == 300 and not c["estimated"]
    assert w["radius_m"] == 20 and w["level"] == "building" and w["reasons"][0]["estimated"]


# ---------------- B. 신원 단계 ----------------

def test_identity_levels(cfg):
    els = [el(i, "parcel_mail") for i in range(1, 6)] + [el(9, "face")]
    assert ide([], els, cfg)["level"] == 0
    assert ide([it("face", "faces", [9])], els, cfg)["level"] == 1
    assert ide([it("phone_full", "010-1234-5678", [1])], els, cfg)["level_name"] == "검색 가능"
    for t in ("name", "affiliation", "booking_ref", "vehicle_plate"):
        assert ide([it(t, "x", [1])], els, cfg)["level"] == 2
    combo = ide([it("name", "홍길동", [1]), it("phone_full", "010", [1]), it("name_combo", "홍길동+phone_full", [1])],
                els, cfg)
    assert combo["level"] == 3 and combo["reasons"][0]["type"] == "name_combo"
    addr = ide([it("name", "홍길동", [1]), it("exact_address", "…로 1", [2])], els, cfg)
    assert addr["level"] == 3 and addr["reasons"][0]["label"] == "이름 + 주소" and addr["reasons"][0]["sources"] == [1, 2]
    assert ide([it("face", "faces", [9]), it("name", "a", [1])], els, cfg)["level"] == 3
    assert ide([it("critical_id", "id_document:3", [3]), it("name", "a", [1])], els, cfg)["level"] == 4


def test_identity_assumed_name_is_estimated(cfg):
    els = [el(1, "parcel_mail"), el(2, "parcel_mail")]
    items = [it("name", "assumed:1", [1]), it("exact_address", "…로 1", [2])]
    assert ide(items, els, cfg)["level"] == 0
    w = ide(items, els, cfg, inferred=True)
    assert w["level"] == 3 and w["estimated"]


# ---------------- 연결·문장 ----------------

def _shop(i, text, cfg):
    e = Element(id=i, cls="shop_sign", source="gdino", bbox=[10, 10, 300, 80], det_conf=0.8, ocr_text=text,
                ocr_conf=0.95, clip_label="shop_sign", clip_agree=True)
    return e


def test_analyze_fills_explain_and_to_dict(cfg):
    els = [_shop(1, "진원서적", cfg)]
    a = analyze(els, cfg, image_size=(1000, 800))
    ex = a.to_dict()["explain"]
    assert ex["location"]["confirmed"]["level"] in ("neighborhood", "block")
    assert set(ex["identity"]) == {"confirmed", "with_inferred"}
    line = X.summary_line(ex)
    assert line.startswith("위치: 반경 약") and "· 신원: 0단계 없음" in line
    assert "진원서적" not in line and not any("진원서적" in r for r in X.reason_lines(ex))   # 원문 없음


def test_explain_after_actions_and_change_line(cfg):
    e = Element(id=1, cls="address_sign", source="gdino", bbox=[10, 10, 200, 80], det_conf=0.8,
                ocr_text="서울 강동구 천호대로 1000", ocr_conf=0.95, clip_agree=True, clip_label="address_sign",
                patterns=[PatternHit("road_address", "천호대로 1000")])
    a = analyze([e], cfg, image_size=(1000, 800))
    assert a.explain["location"]["confirmed"]["radius_m"] == 20
    e.action = "erase"
    after = X.explain_after_actions([e], cfg)
    assert after["location"]["confirmed"]["level"] == "unknown"
    line = X.change_line(a.explain, after)
    assert line.startswith("위치 반경 약 20m(건물) → 처리 후 알 수 없음") and "신원 0단계 없음 → 0단계 없음" in line


def test_summary_line_mentions_inferred_difference(cfg):
    els = [el(1, "shop_sign"), el(2, "address_sign", tier="inferred")]
    items = [it("neighborhood_clue", "text:가게", [1]), it("exact_address", "inferred:2", [2])]
    line = X.summary_line(X.explain(items, els, cfg))
    assert line == "위치: 반경 약 300m (동네 수준) [추정 포함 20m] · 신원: 0단계 없음"


def test_radius_text():
    assert X.radius_text(10) == "10m" and X.radius_text(108) == "110m" and X.radius_text(1500) == "1.5km"
    assert X.radius_text(2000) == "2km" and X.radius_text(20000) == "20km" and X.radius_text(None) == "?"


# ---------------- 표시 ----------------

def _ex(cfg, radius_item=True):
    els = [el(1, "address_sign"), el(2, "parcel_mail")]
    items = [it("exact_address", "a", [1]), it("name", "n", [2])] if radius_item else []
    return X.explain(items, els, cfg)


def test_compare_strip_adds_two_lines(cfg):
    from PIL import Image, ImageFont
    from pg.process.__main__ import add_explain_strip, explain_strip_lines
    lines = explain_strip_lines(_ex(cfg), _ex(cfg, False))
    assert lines[0] == "처리 전  위치: 반경 약 20m (건물 수준) · 신원: 3단계 특정 가능"
    assert lines[1] == "처리 후  위치: 알 수 없음 · 신원: 0단계 없음"
    sheet = Image.new("RGB", (800, 300), "white")
    font = ImageFont.load_default()
    assert add_explain_strip(sheet, _ex(cfg), _ex(cfg, False), font, korean=True).height > 300
    assert add_explain_strip(sheet, _ex(cfg), None, font, korean=False).height == 300    # 한글 글꼴 없으면 안 붙임
    assert add_explain_strip(sheet, None, None, font, korean=True).height == 300


def test_ui_explain_html_shows_now_and_expected(cfg):
    from pg import ui_logic as L
    h = L.explain_html(_ex(cfg), _ex(cfg, False))
    assert "지금" in h and "예상" in h and "건물 수준" in h and "0단계 없음" in h
    assert "예상" not in L.explain_html(_ex(cfg), _ex(cfg))          # 같으면 한 줄만
