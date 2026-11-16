"""파드 smoke 결과로 고친 오탐·속도 규칙 테스트 (모델 없음)."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pg.config import load_config
from pg.detect.boxes import containment, remove_contained
from pg.detect.gdino import Det, merge_detections
from pg.info import build_info_items, element_info
from pg import models
from pg.models import available_cpus, ocr_model_summary, paddle_options
from pg.schema import Element
from pg.score import analyze
from pg.verify.clip_reclass import ClipConfirmStage
from pg.verify.ocr import OcrStage, resize_factor

CFG = load_config()
ROOT = Path(__file__).resolve().parents[1]


def el(i, cls, text="", det=0.9, ocr=0.95, **kw):
    kw.setdefault("bbox", [0, 0, 100, 50])
    return Element(id=i, cls=cls, source="grounding_dino", det_conf=det, ocr_text=text, ocr_conf=ocr, **kw)


def info_types(elements):
    items, _ = build_info_items(elements, CFG)
    return {i.type for i in items}


# ---------------- 신원 클래스 증거 요구 ----------------

def test_identity_thresholds_raised():
    for c in ["id_document", "payment_card", "id_badge", "medicine", "ticket"]:
        assert CFG["classes"][c]["det_threshold"] == pytest.approx(0.40)
    assert set(CFG["evidence_required_for"]) == {"id_document", "payment_card", "id_badge", "medicine", "ticket",
                                                 "parcel_mail"}


def test_id_document_needs_clip_agreement():
    assert "critical_id" not in info_types([el(1, "id_document", clip_agree=False)])
    assert "critical_id" in info_types([el(1, "id_document", clip_agree=True)])
    assert "critical_id" in info_types([el(1, "id_document")])           # None = CLIP 안 돌림 → 예전처럼


def test_medicine_without_agreement_no_assumed_name_but_ocr_pattern_ok():
    # 001 사례: CLIP이 동의 안 한 신원 클래스 → 가정된 이름 없음, 신원 0
    a = analyze([el(1, "medicine", "Room service", clip_agree=False)], CFG)
    assert a.scores["identity"].score == 0
    # OCR 패턴으로 확인된 이름은 인정
    assert "name" in info_types([el(1, "medicine", "성명: 홍길동", clip_agree=False)])
    assert "affiliation" not in info_types([el(1, "id_badge", clip_agree=False)])
    # 증거 요구 대상이 아닌 클래스(shop_sign 등)는 클래스 정보 자체가 없음 → 영향 없음
    assert "name" not in info_types([el(1, "shop_sign", "행복약국", clip_agree=False)])


def test_parcel_mail_needs_clip_agreement():
    # 003 사례: CLIP이 id_badge로 본 parcel_mail → 가정된 이름 없음
    assert "parcel_mail" in CFG["evidence_required_for"]
    assert "name" not in info_types([el(1, "parcel_mail", clip_agree=False)])
    assert analyze([el(1, "parcel_mail", clip_agree=False)], CFG).scores["identity"].score == 0
    # OCR 이름 패턴이 있으면 인정
    assert "name" in info_types([el(1, "parcel_mail", "받는분 김민수", clip_agree=False)])
    # 동의했거나 CLIP을 안 돌렸으면 예전처럼 가정된 이름
    # 동의했거나 CLIP을 안 돌렸으면 예전처럼 가정된 이름 (단, 글자가 읽혀야 함)
    assert "name" in info_types([el(1, "parcel_mail", "택배 TRK 0000", clip_agree=True)])
    assert "name" in info_types([el(1, "parcel_mail", "택배 TRK 0000")])


# ---------------- 동네 단서·동호수 ----------------

def test_english_only_sign_is_not_neighborhood_clue():
    # 001 사례: 영어 기념판 문구
    for cls in ["address_sign", "transit_sign", "shop_sign"]:
        assert element_info(el(1, cls, "This tree planted on Arbor Day"), CFG) == []
    assert analyze([el(1, "address_sign", "This tree planted on Arbor Day")], CFG).scores["location"].score == 0


def test_korean_sign_and_english_with_pattern():
    assert ("neighborhood_clue" in {t for t, _, _ in element_info(el(1, "shop_sign", "행복약국"), CFG)})
    assert "neighborhood_clue" not in {t for t, _, _ in element_info(el(1, "shop_sign", "약 STORE"), CFG)}  # 한글 1자
    # 영어 글자라도 패턴(주소)으로 확인되면 인정
    assert "exact_address" in {t for t, _, _ in element_info(el(1, "address_sign", "This way 망원로 12"), CFG)}
    # 영수증: 한글 1글자 이하 단어(STARBUCKS)는 건너뛰고 첫 가게 이름 단어
    assert [(t, v) for t, v, _ in element_info(el(1, "receipt", "STARBUCKS 망원점 4,500"), CFG)] == [
        ("neighborhood_clue", "text:망원점")]


def test_apt_unit_text_rule():
    def unit(text):
        return "unit_number" in {t for t, _, _ in element_info(el(1, "apt_unit", text), CFG)}
    assert not unit("Name Room No")
    assert not unit("1-1")                 # 003 사례: 지하철 문 번호
    assert not unit("12")
    assert unit("1203")                    # 숫자만 있는 문 번호판
    assert unit("B 302")
    assert unit("1203호")
    assert unit("3층")
    assert unit("101동")
    assert not unit("호")                  # 결정 ③: 숫자·영문 바로 뒤일 때만


# ---------------- 포함 관계 ----------------

def test_containment_ratio():
    assert containment([0, 0, 100, 100], [10, 10, 50, 50]) == pytest.approx(1.0)
    assert containment([0, 0, 100, 100], [200, 200, 250, 250]) == 0.0


def test_contained_removed_except_keep_pairs():
    pairs = CFG["gdino"]["contain_keep_pairs"]
    big, small = [0, 0, 200, 100], [20, 20, 120, 80]      # 작은 상자가 큰 상자 안 (IoU 0.3 < 0.8)
    # 005 사례: medicine 안의 apt_unit → 낮은 쪽 제거
    out = merge_detections([Det("medicine", big, 0.45), Det("apt_unit", small, 0.41)], 0.5, 0.8, 0.7, pairs)
    assert [d.cls for d in out] == ["medicine"]
    # 작은 쪽이 확신도가 높으면 큰 쪽 제거
    out = merge_detections([Det("receipt", big, 0.35), Det("shop_sign", small, 0.6)], 0.5, 0.8, 0.7, pairs)
    assert [d.cls for d in out] == ["shop_sign"]
    # 예외 조합은 순서와 상관없이 둘 다 남김
    for a, b in [("parcel_mail", "delivery_sticker"), ("ticket", "screen"), ("payment_card", "receipt")]:
        out = merge_detections([Det(a, big, 0.5), Det(b, small, 0.45)], 0.5, 0.8, 0.7, pairs)
        assert sorted(d.cls for d in out) == sorted([a, b])
    # 안 겹치면 둘 다
    keep = remove_contained([big, [300, 0, 400, 100]], [0.5, 0.4], ["receipt", "shop_sign"], 0.7, pairs)
    assert sorted(keep) == [0, 1]


# ---------------- 애매한 기타: OCR 뒤 정보 유무 ----------------

def pending(i, cls, text, **kw):
    return el(i, cls, text, clip_label="other", clip_agree=False, **kw)


def test_confirm_keeps_pattern_drops_plaque_and_free_text(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (200, 100)).save(p)
    els = [pending(1, "shop_sign", "행복약국 망원로 12"),             # 패턴(주소)으로 확인된 정보 → 남음
           pending(2, "address_sign", "This tree planted on Arbor Day"),  # 정보 0개 → 제외
           pending(3, "id_document", ""),                            # 동의 없음 + 글자 없음 → 제외
           el(4, "address_sign", "This tree planted on Arbor Day", clip_label="address_sign", clip_agree=True),
           pending(5, "shop_sign", "행복약국"),                       # 애매한 기타 + 한글 상호명 → 단서라서 남음
           pending(6, "transit_sign", "발빠짐 주의!")]                # 애매한 기타 + 안내 문구 → 제외
    stage = ClipConfirmStage()
    out = stage(p, els, CFG)
    assert [e.id for e in out] == [1, 4, 5]                       # 애매한 기타가 아니면 대상 아님
    assert [(r["id"], r["reason"]) for r in stage.extras["rejected"]] == [(2, "clip_other_no_info"),
                                                                         (3, "clip_other_no_info"),
                                                                         (6, "clip_other_no_info")]


# ---------------- OCR 속도 ----------------

def test_ocr_resize_factor():
    assert resize_factor(1600, 330, 48, 4.0, 1280) == pytest.approx(0.8)
    assert resize_factor(24, 12, 48, 4.0, 1280) == pytest.approx(4.0)
    assert resize_factor(500, 100, 48, 4.0, 1280) == 1.0


def test_ocr_downscale_coords_and_note(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (1600, 400)).save(p)
    big = Element(1, "shop_sign", "grounding_dino", [0, 0, 1500, 300], 0.6)       # crop (0,0)-(1600,330) → ×0.8
    doc = pending(2, "id_document", "", bbox=[100, 340, 200, 390])                  # 애매한 기타는 text_risk 아니어도 OCR
    shapes = []

    def engine(crops):
        shapes.extend(c.shape for c in crops)
        return [[([[80, 40], [160, 40], [160, 80], [80, 80]], "행복약국", 0.9)], []]

    stage = OcrStage(engine)
    no_retry = dict(CFG, ocr=dict(CFG["ocr"], retry=False))      # 가짜 엔진이 항상 2개를 돌려줌 → 다시 읽기는 끔
    stage(p, [big, doc], no_retry)
    assert shapes[0][:2] == (264, 1280) and len(shapes) == 2
    assert big.text_polygons[0][0] == [100.0, 50.0] and big.text_polygons[0][2] == [200.0, 100.0]
    assert stage.extras["note"].startswith("ocr 읽음 1/2 crop 2개") and "s/crop" in stage.extras["note"]


def test_paddle_options_speed_settings():
    kw = paddle_options(CFG["ocr"])
    assert kw["text_detection_model_name"] == "PP-OCRv5_mobile_det"
    assert kw["enable_mkldnn"] is False and kw["lang"] == "korean"
    assert 1 <= kw["cpu_threads"] <= CFG["ocr"]["max_threads"]
    o = dict(CFG["ocr"], cpu_threads=3)
    assert paddle_options(o)["cpu_threads"] == 3


def test_korean_rec_model_always_passed():
    # det_model을 지정하면 lang이 무시되므로 인식 모델을 항상 명시해야 함 (파드에서 중국어 모델이 쓰였던 문제)
    assert CFG["ocr"]["rec_model"] == "korean_PP-OCRv5_mobile_rec"
    assert paddle_options(CFG["ocr"])["text_recognition_model_name"] == "korean_PP-OCRv5_mobile_rec"
    o = dict(CFG["ocr"], rec_model=None)
    assert paddle_options(o)["text_recognition_model_name"] == "korean_PP-OCRv5_mobile_rec"
    assert ocr_model_summary(CFG["ocr"]) == "OCR det=PP-OCRv5_mobile_det rec=korean_PP-OCRv5_mobile_rec"


# ---------------- CPU 수 (cgroup) ----------------

@pytest.fixture
def affinity128(monkeypatch):
    monkeypatch.setattr(models, "_affinity_count", lambda: 128)


def test_available_cpus_cgroup_v2(tmp_path, affinity128):
    (tmp_path / "cpu.max").write_text("800000 100000\n")
    assert available_cpus(tmp_path) == 8
    (tmp_path / "cpu.max").write_text("150000 100000\n")          # 1.5개 → 올림
    assert available_cpus(tmp_path) == 2
    (tmp_path / "cpu.max").write_text("max 100000\n")             # 무제한 → affinity
    assert available_cpus(tmp_path) == 128


def test_available_cpus_cgroup_v1_and_none(tmp_path, affinity128):
    d = tmp_path / "cpu"
    d.mkdir()
    (d / "cpu.cfs_quota_us").write_text("400000\n")
    (d / "cpu.cfs_period_us").write_text("100000\n")
    assert available_cpus(tmp_path) == 4
    (d / "cpu.cfs_quota_us").write_text("-1\n")
    assert available_cpus(tmp_path) == 128
    assert available_cpus(tmp_path / "없음") == 128                 # cgroup 파일 없음


def test_ocr_threads_capped(monkeypatch):
    monkeypatch.setattr(models, "available_cpus", lambda *a, **k: 32)
    assert models.ocr_threads({"max_threads": 8}) == 8
    assert models.ocr_threads({"max_threads": 8, "cpu_threads": 12}) == 12   # 직접 지정하면 그 값
    monkeypatch.setattr(models, "available_cpus", lambda *a, **k: 4)
    assert models.ocr_threads({"max_threads": 8}) == 4


def test_limit_threads_setdefault(monkeypatch):
    monkeypatch.setattr(models, "available_cpus", lambda *a, **k: 8)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "2")                      # 이미 정해진 값은 그대로
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    assert models.limit_threads() == 8
    import os
    assert os.environ["OMP_NUM_THREADS"] == "8" and os.environ["MKL_NUM_THREADS"] == "2"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "8"


# ---------------- summarize ----------------

def test_summarize_writes_table(tmp_path):
    spec = importlib.util.spec_from_file_location("summarize", ROOT / "scripts" / "summarize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    a = analyze([el(1, "shop_sign", "행복약국 망원점입니다 아주 긴 간판 글자 테스트용 문장", clip_label="shop_sign",
                    clip_agree=True), el(2, "id_document", clip_agree=None)], CFG, "p1")
    d = tmp_path / "p1"
    d.mkdir()
    (d / "analysis.json").write_text(json.dumps(a.to_dict(), ensure_ascii=False), encoding="utf-8")
    (d / "rejected.json").write_text(json.dumps([{"id": 3, "class": "ticket", "det_conf": 0.45,
                                                  "reason": "clip_other_no_info", "clip_top3": {"other": 0.4},
                                                  "ocr_text": "This tree"}]), encoding="utf-8")
    text = mod.summarize(tmp_path)
    assert "== p1 ==" in text and "신원 근거: critical_id" in text
    assert "clip_other_no_info" in text and "…" in text            # ocr_text 30자에서 자름
    assert " O " in text and " - " in text                         # clip_agree 표시


# ---------------- 자유 글자 동네 단서: CLIP 반대·안내 문구 ----------------

def clue_types(text, cls="shop_sign", **kw):
    return {t for t, _, _ in element_info(el(1, cls, text, **kw), CFG)}


def test_generic_warning_sign_not_clue():
    # 003 사례: 지하철 안전 문구
    assert "neighborhood_clue" not in clue_types("발빠짐 주의!", "transit_sign", clip_agree=True)
    assert "neighborhood_clue" not in clue_types("금연 안내", "shop_sign", clip_agree=True)
    assert "neighborhood_clue" in clue_types("금연 구역 안내", "shop_sign", clip_agree=True)   # '구역'은 목록 밖 (2글자)
    assert "neighborhood_clue" not in clue_types("OPEN 할인 이벤트", "shop_sign", clip_agree=True)


def test_pending_other_korean_shop_kept_and_scored(tmp_path):
    # 애매한 기타로 보류된 한글 상호명: 확인 단계에서 남고, 같은 element_info라 점수에도 동네 단서로 반영
    p = tmp_path / "w.jpg"
    Image.new("RGB", (200, 100)).save(p)
    shop = pending(1, "shop_sign", "행복약국")
    out = ClipConfirmStage()(p, [shop], CFG)
    assert [e.id for e in out] == [1]
    assert "neighborhood_clue" in clue_types("행복약국", clip_label="other", clip_agree=False)
    a = analyze(out, CFG)
    assert any(r["type"] == "neighborhood_clue" for r in a.scores["location"].top_reasons)
    assert a.elements[0].contribution["location"] > 0
    # 애매한 기타 + 안내 문구 → 단서 없음 → 확인 단계에서 제외
    assert "neighborhood_clue" not in clue_types("발빠짐 주의!", "transit_sign", clip_label="other", clip_agree=False)
    assert ClipConfirmStage()(p, [pending(2, "transit_sign", "발빠짐 주의!")], CFG) == []


def test_clip_other_class_hotel_notice_not_clue():
    # CLIP이 ticket으로 본 호텔 안내문 (다른 클래스라고 판단) → 자유 글자 단서 없음 (지금과 같음)
    text = "프런트 내선 0번 룸서비스 이용 시간 오전 7시"
    assert "neighborhood_clue" not in clue_types(text, "shop_sign", clip_label="ticket", clip_agree=False)


def test_clip_disagree_free_text_not_clue():
    # 005 사례: 호텔 룸서비스 안내문 (CLIP 반대)
    text = "룸서비스를 원하시면 프런트로 전화 걸어주시면 됩니다"
    assert "neighborhood_clue" not in clue_types(text, "medicine", clip_agree=False)
    assert analyze([el(1, "shop_sign", text, clip_agree=False)], CFG).scores["location"].score == 0
    # 패턴으로 확인된 정보는 CLIP이 반대해도 인정
    assert "exact_address" in clue_types("망원로 12", "shop_sign", clip_agree=False)


def test_place_names_still_clue():
    assert "neighborhood_clue" in clue_types("810 암사 천호 812 강동구청", "transit_sign", clip_agree=True)
    assert "neighborhood_clue" in clue_types("신림 Sillim 신대방", "transit_sign", clip_agree=True)
    assert "neighborhood_clue" in clue_types("행복약국")                      # clip_agree None → 예전처럼
    assert "neighborhood_clue" in clue_types("신림역 출구", "transit_sign", clip_agree=True)  # 안내 단어 빼도 '신림역'


def test_summarize_full_option(tmp_path):
    spec = importlib.util.spec_from_file_location("summarize", ROOT / "scripts" / "summarize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    long = "가나다라마바사아자차카타파하 " * 5
    a = analyze([el(1, "shop_sign", long, clip_agree=True)], CFG, "p1")
    d = tmp_path / "p1"
    d.mkdir()
    (d / "analysis.json").write_text(json.dumps(a.to_dict(), ensure_ascii=False), encoding="utf-8")
    short, full = mod.summarize(tmp_path), mod.summarize(tmp_path, full=True)
    whole = " ".join(long.split())
    assert whole in full and whole not in short
    assert whole[:30] + "…" in short
