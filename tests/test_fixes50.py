"""테스트 사진 50장 결과로 고친 규칙 (모델 없음)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pg.config import load_config
from pg.info import element_info
from pg.schema import Element
from pg.score import analyze
from pg.verify.clip_reclass import ClipReclassStage, decide, label_texts
from pg.verify.patterns import find_patterns

CFG = load_config()
ROOT = Path(__file__).resolve().parents[1]


def el(i, cls, text="", det=0.9, ocr=0.95, **kw):
    kw.setdefault("bbox", [0, 0, 100, 50])
    return Element(id=i, cls=cls, source="grounding_dino", det_conf=det, ocr_text=text, ocr_conf=ocr, **kw)


def types(text):
    return {(h.type, h.value) for h in find_patterns(text)}


def has(text, ptype):
    return any(t == ptype for t, _ in types(text))


# ---------------- 1. 표지판 전화 → 위치 단서, 한 요소 단서 하나 ----------------

def test_sign_phone_is_location_not_identity():
    a = analyze([el(1, "shop_sign", "우산전기 010-3063-2584", clip_agree=True)], CFG)
    assert a.scores["identity"].score == 0
    clues = [i for i in a.info_items if i.type == "neighborhood_clue"]
    assert len(clues) == 1                                         # 상호명·전화 중 하나만
    assert clues[0].value == "text:우산전기010-3063-2584"            # 확신도 같으면 상호명 글자 쪽
    one = analyze([el(1, "shop_sign", "우산전기", clip_agree=True)], CFG)
    assert a.scores["location"].score == one.scores["location"].score   # 단서 하나 기준


def test_sign_phone_only_becomes_phone_clue():
    # 영어 간판 + 전화: 자유 글자 단서는 없고 전화 단서 하나
    info = element_info(el(1, "transit_sign", "TAXI 010-3063-2584", clip_agree=True), CFG)
    assert [(t, v) for t, v, _ in info] == [("neighborhood_clue", "phone:01030632584")]


def test_parcel_phone_still_identity():
    a = analyze([el(1, "parcel_mail", "받는분 김민수 010-1234-5678", clip_agree=True)], CFG)
    assert any(i.type == "name_combo" for i in a.info_items)
    assert a.scores["identity"].score > 80


def test_two_signs_two_clues():
    a = analyze([el(1, "shop_sign", "우산전기 010-3063-2584", clip_agree=True),
                 el(2, "shop_sign", "행복약국", clip_agree=True)], CFG)
    assert len([i for i in a.info_items if i.type == "neighborhood_clue"]) == 2


# ---------------- 2. 한영 병기 도로명 ----------------

def test_road_with_romanization():
    assert ("road_address", "우산초교길 34-17") in types("우산초교길 Usanchogyo-gil 34-17")
    assert ("road_address", "진관1로 11") in types("진관1로 Jingwan 1-ro 11")
    assert ("road_address", "망원로 12") in types("망원로 12")
    assert not has("도로 공사 중 Road 12", "road_address")


# ---------------- 3. 동·호수 글자 대체 ----------------

def unit(text):
    return "unit_number" in {t for t, _, _ in element_info(el(1, "apt_unit", text), CFG)}


def test_apt_unit_rejects_dates_codes_and_plates():
    assert not unit("01222.06.20~303.03.18")          # 018
    assert not unit("19,10.14 -19.23 591435 광명시장")  # 020
    assert not unit("IP-217")                          # 045
    assert not unit("12가 3456")                        # 019: 번호판 패턴이 나왔으면 적용 안 함
    assert not unit("천호역") and not unit("호텔") and not unit("동물병원")


def test_apt_unit_accepts_units():
    for t in ["1203", "B 302", "3층", "101동", "1203호", "B동"]:
        assert unit(t), t


# ---------------- 4. 안내 단어 띄어쓰기 ----------------

def test_generic_words_ignore_spaces():
    def clue(text):
        return "neighborhood_clue" in {t for t, _, _ in element_info(el(1, "transit_sign", text, clip_agree=True), CFG)}
    assert not clue("발빠짐 주 의!")
    assert clue("신 림 역")


# ---------------- 5. 번호판 ----------------

def test_plate_noise_and_old_format():
    assert ("vehicle_plate", "75루9546") in types("75루 © 9546")
    assert ("vehicle_plate", "12가3456") in types("12-가-3456")
    # 구형: 지역명 + 가운데 글자는 아무 한글 ('그'는 목록에 없지만 지역명이 있어 인정)
    assert ("vehicle_plate", "경기7그3789") in types("경기7 그 -3789")
    assert ("vehicle_plate", "서울12가3456") in types("서울 12 가 3456")
    assert not has("101동 1203호", "vehicle_plate")
    assert not has("12그 3456", "vehicle_plate")           # 신형은 목록 글자만


# ---------------- 6. 예약번호 ----------------

def test_booking_ref_window_and_stopwords():
    assert ("booking_ref", "ABC123") in types("Booking Ref: ABC123")
    t = "ELECTRONIC TICKET AND BAGGAGE RECEIPT Booking Ref: K7XQ2M Passenger LEVINE/JOHN MR"
    refs = {v for k, v in types(t) if k == "booking_ref"}
    assert refs == {"K7XQ2M"}
    assert not has("BOARDING PASS Booking LEVINE/JOHN", "booking_ref")          # 이름 표기
    assert not has("Booking TICKET", "booking_ref")                             # 금지어
    assert not has("Booking reference is printed below for LEVINE", "booking_ref")  # 20자 밖
    assert ("booking_ref", "QWERTY") in types("예약번호 QWERTY")


# ---------------- 7. CLIP 그룹 ----------------

def test_plate_in_sign_group():
    assert "license_plate" in CFG["clip"]["reclass_groups"]["sign"]
    d = decide("apt_unit", {"license_plate": 0.7, "apt_unit": 0.2, "other": 0.1}, CFG)
    assert (d.new_cls, d.agree) == ("license_plate", True)


# ---------------- 8. 원래→바뀐 기록과 표시 ----------------

def test_reclassified_recorded_and_shown(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (200, 100)).save(p)
    _, labels = label_texts(CFG)
    row = np.array([5.0 if l == "parcel_mail" else (-5.0 if l == "address_sign" else 0.0) for l in labels])
    stage = ClipReclassStage(lambda crops, texts: np.stack([row] * len(crops)))
    e = el(1, "address_sign", "받는분 김민수")
    stage(p, [e], CFG)
    assert e.cls == "parcel_mail" and stage.extras["reclassified"] == {1: ["address_sign", "parcel_mail"]}

    spec = importlib.util.spec_from_file_location("summarize", ROOT / "scripts" / "summarize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = analyze([e], CFG, "p1").to_dict()
    a["run"] = {"reclassified": {"1": ["address_sign", "parcel_mail"]}}
    d = tmp_path / "out" / "p1"
    d.mkdir(parents=True)
    (d / "analysis.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    assert "address_sign→parcel_mail" in mod.summarize(tmp_path / "out")
