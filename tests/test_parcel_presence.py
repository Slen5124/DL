"""송장·배달 스티커: 존재 자체가 위험(추정), 재분류된 CLIP 1등, 운송장 번호, 다시 읽기 확대 (가짜 요소만)."""
from __future__ import annotations

import pytest
from PIL import Image

from pg.config import load_config
from pg.info import build_info_items, element_info, risk_tier
from pg.schema import Element, TextLine
from pg.score import analyze
from pg.verify.lines import line_reason
from pg.verify.ocr import retry_job
from pg.verify.patterns import find_patterns, find_waybill

CFG = load_config()
SIZE = (2048, 1536)


def parcel(text="CC771 S", conf=0.92, agree=True, label="parcel_mail", cls="parcel_mail", det=0.62):
    return Element(id=1, cls=cls, source="grounding_dino", bbox=[255, 716, 942, 1315], det_conf=det, ocr_text=text,
                   ocr_conf=conf, clip_label=label, clip_agree=agree,
                   text_lines=[TextLine([[300, 800], [800, 800], [800, 840], [300, 840]], text, conf)])


# ---------------- 존재 위험 → 추정 ----------------

def test_parcel_clip_agree_garbled_text_is_inferred_with_name():
    e = parcel()
    assert risk_tier(e, CFG, SIZE) == "inferred"          # 예전: 글자 "CC771 S"를 읽어서 '못 읽음'이 아님 → weak
    a = analyze([e], CFG, image_size=SIZE)
    assert e.risk_tier == "inferred" and e.needs_review
    names = [i for i in a.info_items if i.type == "name"]
    assert names and all(i.value.startswith(("assumed:", "inferred:")) for i in names)
    assert a.scores["identity"].score > 0
    assert e.action != "keep"                              # 기본 처리 (민감한 줄 없으면 전체 교체)
    assert a.explain["identity"]["with_inferred"]["level"] == 2 and a.explain["identity"]["confirmed"]["level"] == 0


def test_reclassified_parcel_clip_top_label_counts_as_agree():
    """세션 1129_161507: G-DINO medicine → CLIP 1등 parcel_mail(다른 그룹, clip_agree=False), OCR 확신도 0.47."""
    e = parcel(text="R (60/02101 lon", conf=0.47, agree=False)
    assert risk_tier(e, CFG, SIZE) == "inferred"
    items, review = build_info_items([e], CFG)
    assert [(i.type, i.value) for i in items] == [("name", "inferred:1")] and review == [1]


def test_clip_says_other_class_stays_weak():
    assert risk_tier(parcel(agree=False, label="receipt"), CFG, SIZE) == "weak"
    assert risk_tier(parcel(agree=False, label="other"), CFG, SIZE) == "weak"


def test_size_edge_and_confidence_conditions_unchanged():
    """세션과 같은 경우(재분류, 못 읽음)에서 크기·가장자리·확신도 조건에 걸리면 추정이 아니라 weak."""
    def reclassified(**kw):
        return parcel(text="R (60/02101", conf=0.47, agree=False, **kw)
    small = reclassified()
    small.bbox = [300, 300, 310, 310]
    assert risk_tier(small, CFG, SIZE) == "weak"            # 짧은 변 16px 미만
    edge = reclassified()
    edge.bbox = [0, 716, 600, 1315]
    assert risk_tier(edge, CFG, SIZE) == "weak"             # 가장자리에 잘림
    assert risk_tier(reclassified(det=0.35), CFG, SIZE) == "weak"   # 탐지 확신도 0.40 미만
    # CLIP 동의 + 글자를 읽은 송장은 조건에 걸려도 예전처럼 '가정된 이름'(클래스 정보)으로 confirmed
    tiny = parcel()
    tiny.bbox = [300, 300, 310, 310]
    assert risk_tier(tiny, CFG, SIZE) == "confirmed"


def test_other_classes_keep_old_rule():
    """receipt는 존재 위험 클래스가 아님: 읽은 글자가 있으면 (정보가 없어도) 예전처럼 weak."""
    e = parcel(cls="receipt", label="receipt", text="CC771 S")
    assert risk_tier(e, CFG, SIZE) == "weak"
    r = parcel(cls="medicine", label="parcel_mail", agree=False)
    assert risk_tier(r, CFG, SIZE) == "weak"                # CLIP이 다른 클래스라고 봄


def test_delivery_sticker_also_presence_risk():
    e = parcel(cls="delivery_sticker", label="delivery_sticker", text="A-12 xx")
    assert risk_tier(e, CFG, SIZE) == "inferred"


# ---------------- 운송장 번호 ----------------

@pytest.mark.parametrize("text,digits", [
    ("운송장번호 6123-4567-8901", "612345678901"),
    ("6123 4567 8901", "612345678901"),
    ("등기 1234567890123", "1234567890123"),
    ("CJ 412-345-678-901", "412345678901"),
])
def test_waybill_found(text, digits):
    assert [h.value for h in find_waybill(text)] == [digits]


@pytest.mark.parametrize("text", [
    "2026-11-29", "20261129 1430", "12,000원", "120000원", "합계 1234567890 원", "010-1234-5678", "01012345678",
    "02-1234-5678", "031-123-4567", "1588-1234", "123-45-67890", "테헤란로 12 010-1234-5678",
    "1234 5678 9012 3456", "123456789",
])
def test_not_waybill(text):
    assert find_waybill(text) == []


def test_waybill_is_identity_only_on_parcel_and_sensitive_line():
    e = parcel(text="운송장 6123-4567-8901", conf=0.95)
    info = element_info(e, CFG)
    assert ("waybill", "612345678901", pytest.approx(1.0 * (0.95 / 0.9 if 0.95 < 0.9 else 1.0))) in [
        (t, v, pytest.approx(c)) for t, v, c in info]
    a = analyze([e], CFG, image_size=SIZE)
    assert e.risk_tier == "confirmed" and a.scores["identity"].score >= 60
    assert a.explain["identity"]["confirmed"]["level"] == 2
    assert any(r["label"] == "운송장 번호" for r in a.explain["identity"]["confirmed"]["reasons"])
    assert line_reason(e.text_lines[0], e, CFG, None) == "pattern:waybill"
    r = parcel(cls="receipt", label="receipt", text="승인 6123-4567-8901", conf=0.95)
    assert not any(t == "waybill" for t, _, _ in element_info(r, CFG))   # 영수증의 승인번호는 운송장 아님


def test_card_number_not_double_counted_as_waybill():
    hits = find_patterns("4111 1111 1111 1")          # 13자리 카드 모양
    assert not ({"card_number", "waybill"} <= {h.type for h in hits})


# ---------------- 다시 읽기 확대 ----------------

def test_retry_upscales_big_parcel_box():
    img = Image.new("RGB", SIZE, "white")
    big = parcel()
    job, arr = retry_job(big, img, CFG, flip=False)
    assert job.f >= 2.0 - 1e-6 and max(arr.shape[:2]) <= 2560    # 예전: 짧은 변이 128 이상이라 1배 (그대로 다시 읽음)
    sign = parcel(cls="shop_sign", label="shop_sign")
    job2, _ = retry_job(sign, img, CFG, flip=False)
    assert job2.f == pytest.approx(1.0)                            # 다른 클래스는 그대로


# ---------------- CLIP 재분류: 0에 가까운 3위 ----------------

def test_near_zero_third_place_does_not_keep_gdino_class():
    from pg.verify.clip_reclass import decide
    probs = {"parcel_mail": 0.742, "delivery_sticker": 0.253, "medicine": 0.001, "other": 0.001, "receipt": 0.0005}
    d = decide("medicine", probs, CFG)
    assert d.new_cls == "parcel_mail" and d.top == "parcel_mail" and d.agree is False   # 예전: medicine 유지
    keep = decide("medicine", {"parcel_mail": 0.5, "medicine": 0.3, "receipt": 0.2}, CFG)
    assert keep.new_cls == "medicine"                                                    # 의미 있는 3위 안이면 유지


def test_parcel_always_retried_when_no_pattern():
    from pg.schema import PatternHit
    from pg.verify.ocr import needs_retry
    e = parcel(text="Weon! S L 8Z1250", conf=0.8)
    assert needs_retry(e, CFG) and not needs_retry(e, CFG, flip=True)      # 확대는 꼭, 뒤집기는 예전 조건만
    e.patterns = [PatternHit("waybill", "612345678901")]
    assert not needs_retry(e, CFG)                                         # 이미 패턴이 있으면 안 함
    assert not needs_retry(parcel(cls="shop_sign", label="shop_sign", text="진원서적", conf=0.9), CFG)
