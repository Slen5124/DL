"""2단계(탐지·검증·마스크) 테스트. 모델 없이 가짜 탐지기·가짜 CLIP·가짜 OCR로 돈다."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pg.analyze import run as analyze_run
from pg.config import load_config
from pg.detect.boxes import nms
from pg.detect.face import FaceStage
from pg.detect.gdino import (Det, GDinoStage, build_passes, map_phrase, merge_detections, prompt_pairs,
                             tile_boxes)
from pg.detect.qr import QrStage, merge_codes
from pg.detect.scene import SceneStage
from pg.mask import MaskStage, dilate, element_mask
from pg.schema import Element
from pg.score import analyze
from pg.verify.clip_reclass import ClipConfirmStage, ClipReclassStage, decide, label_probs, label_texts
from pg.verify.ocr import OcrStage, order_lines

CFG = load_config()


# ---------------- 가짜 모델 ----------------

def fake_gdino(dets):
    """실제 모델처럼 '이번 회차 프롬프트에 있는 문구'만 돌려준다."""
    def runner(img, text, box_th, text_th):
        prompts = {p.strip(" .") for p in text.split(" . ")}
        return [(ph, box, sc) for ph, box, sc in dets if ph in prompts and sc >= box_th]
    return runner


def clip_row(cfg, label_logits, default=0.0):
    """라벨별 logit을 문장별 logit 행으로 펼침."""
    _, labels = label_texts(cfg)
    return np.array([label_logits.get(l, default) for l in labels], dtype=float)


def probs_for(top, p_top, second, p_second, rest=0.0):
    return {top: p_top, second: p_second, "receipt": rest}


# ---------------- 박스·NMS·SAHI ----------------

def test_nms_keeps_highest():
    keep = nms([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], [0.5, 0.9, 0.3], 0.5)
    assert sorted(keep) == [1, 2]


def test_cross_class_nms_removes_near_duplicate():
    a = Det("shop_sign", [0, 0, 100, 50], 0.6)
    b = Det("address_sign", [1, 1, 100, 50], 0.4)          # 거의 같은 상자, 다른 클래스
    c = Det("license_plate", [0, 0, 100, 80], 0.5)         # IoU 0.625 < 0.8 → 남음
    out = merge_detections([a, b, c], class_iou=0.5, cross_iou=0.8)
    assert [d.cls for d in out] == ["shop_sign", "license_plate"]


def test_tile_boxes_cover_edges():
    tiles = tile_boxes(2500, 1000, 1024, 0.2)
    assert max(t[2] for t in tiles) == 2500 and max(t[3] for t in tiles) == 1000
    assert all(t[2] - t[0] <= 1024 and t[3] - t[1] <= 1024 for t in tiles)
    assert tile_boxes(800, 600, 1024, 0.2) == []


def test_prompt_passes_default_10():
    assert CFG["gdino"]["prompts_per_pass"] == 10
    pairs = prompt_pairs(CFG)
    passes = build_passes(pairs, 10)
    assert len(passes) == math.ceil(len(pairs) / 10)
    assert all(p == p.lower() for p, _ in pairs)


def test_map_phrase():
    pairs = [("shop sign", "shop_sign"), ("bus stop sign", "transit_sign"), ("driver's license", "id_document")]
    assert map_phrase("bus stop sign", pairs) == "transit_sign"
    assert map_phrase("sign", pairs) == "shop_sign"                 # 더 많이 겹치는 쪽
    assert map_phrase("driver ' s license", pairs) == "id_document" # 토크나이저가 쪼갠 문구
    assert map_phrase("banana", pairs) is None


def test_gdino_stage_threshold_and_mapping(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (400, 300), "white").save(p)
    dets = [("license plate", [10, 10, 80, 40], 0.30),      # 0.35 미만 → 버림
            ("receipt", [100, 100, 150, 200], 0.40)]
    els = GDinoStage(fake_gdino(dets))(p, [], CFG)
    assert [(e.cls, e.source) for e in els] == [("receipt", "grounding_dino")]


def test_qr_merge_prefers_decoded():
    codes = [{"box": [0, 0, 50, 50], "data": "", "kind": "QRCODE"},
             {"box": [1, 1, 50, 50], "data": "hello", "kind": "QRCODE"},
             {"box": [100, 100, 150, 150], "data": "", "kind": "QRCODE"}]
    out = merge_codes(codes, 0.5)
    assert len(out) == 2 and out[0]["data"] == "hello"


# ---------------- CLIP 재분류 ----------------

def test_label_probs_uses_max_sentence():
    labels = ["a", "a", "b"]
    p = label_probs(np.array([0.0, 5.0, 5.0]), labels)
    assert p["a"] == pytest.approx(0.5) and p["b"] == pytest.approx(0.5)


def test_other_rejected_only_when_clear():
    assert decide("receipt", {"other": 0.8, "receipt": 0.2}, CFG).reject is True
    # 애매함: 기타 1등이지만 확률이 기준값 미만 → 남기고 OCR 뒤 확인 (pending)
    d = decide("receipt", {"other": 0.5, "receipt": 0.3, "screen": 0.2}, CFG)
    assert (d.reject, d.pending, d.agree, d.top) == (False, True, False, "other")
    # 애매함: 기준값은 넘지만 2등과 차이가 작음
    cfg = copy.deepcopy(CFG)
    cfg["clip"]["reject_threshold"] = 0.4
    d = decide("receipt", {"other": 0.5, "receipt": 0.45, "screen": 0.05}, cfg)
    assert d.reject is False and d.pending and d.new_cls == "receipt"


def test_reclass_within_group_only():
    # 카드류·표지판류: 같은 그룹이면 1등으로, 동의(agree)
    d = decide("id_badge", {"payment_card": 0.7, "id_badge": 0.3}, CFG)
    assert (d.new_cls, d.agree) == ("payment_card", True)
    assert decide("shop_sign", {"transit_sign": 0.6, "shop_sign": 0.4}, CFG).new_cls == "transit_sign"
    assert decide("apt_unit", {"address_sign": 0.6, "apt_unit": 0.4}, CFG).new_cls == "address_sign"
    # 같은 클래스 1등이면 동의
    assert decide("receipt", {"receipt": 0.5, "ticket": 0.3, "screen": 0.2}, CFG).agree is True
    # 다른 그룹 1등이지만 G-DINO 클래스가 상위 3위 안 → 유지, 동의 안 함
    d = decide("shop_sign", {"payment_card": 0.7, "shop_sign": 0.3}, CFG)
    assert (d.reject, d.new_cls, d.top, d.agree) == (False, "shop_sign", "payment_card", False)


def test_cross_group_switch():
    # medicine으로 잡힌 표지판: CLIP 1등 transit_sign 0.5 (≥0.45), medicine은 상위 3위 밖 → transit_sign
    probs = {"transit_sign": 0.5, "ticket": 0.2, "shop_sign": 0.15, "medicine": 0.1, "other": 0.05}
    d = decide("medicine", probs, CFG)
    assert (d.new_cls, d.agree) == ("transit_sign", False)
    # 1등 확률이 기준 미만이면 유지
    probs = {"transit_sign": 0.4, "ticket": 0.25, "shop_sign": 0.2, "medicine": 0.1, "other": 0.05}
    assert decide("medicine", probs, CFG).new_cls == "medicine"
    # G-DINO 클래스가 3위 안이면 유지
    probs = {"transit_sign": 0.5, "ticket": 0.2, "medicine": 0.15, "shop_sign": 0.1, "other": 0.05}
    d = decide("medicine", probs, CFG)
    assert (d.new_cls, d.agree) == ("medicine", False)


def test_clip_stage_records_label_and_rejects(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (400, 300), "white").save(p)
    els = [Element(1, "shop_sign", "grounding_dino", [10, 10, 100, 60], 0.6),
           Element(2, "receipt", "grounding_dino", [150, 150, 250, 250], 0.5),
           Element(3, "face", "face", [300, 20, 350, 80], 0.9)]          # G-DINO가 아니면 대상 아님
    rows = [clip_row(CFG, {"transit_sign": 5.0}), clip_row(CFG, {"other": 6.0})]
    stage = ClipReclassStage(lambda crops, texts: np.stack(rows[:len(crops)]))
    out = stage(p, els, CFG)
    assert [(e.id, e.cls, e.clip_label, e.clip_agree) for e in out] == [
        (1, "transit_sign", "transit_sign", True), (3, "face", "", None)]
    assert [(r["id"], r["reason"]) for r in stage.extras["rejected"]] == [(2, "clip_other_sure")]


# ---------------- OCR ----------------

def test_ocr_coords_batch_and_upscale(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (400, 300), "white").save(p)
    big = Element(1, "shop_sign", "grounding_dino", [100, 100, 200, 150], 0.6)   # crop (90,95)-(210,155)
    small = Element(2, "license_plate", "grounding_dino", [10, 10, 30, 20], 0.6) # crop (8,9)-(32,21) → ×4
    obj = Element(3, "id_document", "grounding_dino", [250, 50, 350, 120], 0.6)  # text_risk=false → OCR 안 함
    calls = []

    def engine(crops):
        calls.append([c.shape for c in crops])
        return [[([[10, 5], [50, 5], [50, 25], [10, 25]], "101동 1203호", 0.9)],
                [([[8, 4], [40, 4], [40, 20], [8, 20]], "12가 3456", 0.8),
                 ([[8, 30], [40, 30], [40, 44], [8, 44]], "", 0.1)]]                  # 빈 글자는 버림

    out = OcrStage(engine)(p, [big, small, obj], CFG)
    assert len(calls) == 1 and len(calls[0]) == 2                       # 한 번의 호출에 묶음
    assert calls[0][0][:2] == (60, 120) and calls[0][1][:2] == (48, 96)  # (세로, 가로), 작은 것은 4배
    b, s, o = out
    assert b.text_polygons == [[[100.0, 100.0], [140.0, 100.0], [140.0, 120.0], [100.0, 120.0]]]
    assert ("apt_unit" in {h.type for h in b.patterns}) and b.ocr_conf == pytest.approx(0.9)
    assert s.text_polygons[0][0] == [10.0, 10.0] and s.text_polygons[0][2] == [18.0, 14.0]
    assert s.ocr_text == "12가 3456" and "vehicle_plate" in {h.type for h in s.patterns}
    assert o.ocr_text == "" and o.text_polygons == []


def test_ocr_reading_order_and_mean_conf():
    lines = [([[60, 0], [100, 0], [100, 10], [60, 10]], "B", 0.8),
             ([[0, 30], [40, 30], [40, 40], [0, 40]], "C", 0.6),
             ([[0, 1], [40, 1], [40, 11], [0, 11]], "A", 1.0)]
    assert [t for _, t, _ in order_lines(lines)] == ["A", "B", "C"]


# ---------------- 마스크 ----------------

def test_mask_rules(tmp_path):
    W, H = 200, 100
    # 간판·판은 이제 판 통째로(bbox) → 글자 다각형 규칙은 줄 기록이 없는 문서류(예전 파일)로 확인
    text = Element(1, "ticket", "grounding_dino", [10, 10, 90, 50], 0.6,
                   text_polygons=[[[20, 20], [60, 20], [60, 30], [20, 30]]])
    no_text = Element(2, "receipt", "grounding_dino", [100, 10, 150, 60], 0.6)
    face = Element(3, "face", "face", [150, 40, 190, 90], 0.9)
    cfg = copy.deepcopy(CFG)
    cfg["mask"]["dilate"] = {"text": 0, "bbox": 0, "ellipse": 0}

    m, t = element_mask(text, (W, H), cfg)
    assert t == "text" and m[25, 40] and not m[45, 85]        # 글자 영역만 (상자 구석은 아님)
    m, t = element_mask(no_text, (W, H), cfg)
    assert t == "bbox" and m[55, 145]                          # 글자 못 읽으면 상자
    m, t = element_mask(face, (W, H), cfg)
    assert t == "ellipse" and m[65, 170] and not m[41, 151]    # 타원: 가운데 O, 구석 X


def test_dilate_grows_by_pixels():
    m = np.zeros((20, 20), bool)
    m[10, 10] = True
    d = dilate(m, 2)
    assert d.sum() == 25 and d[8, 8] and not d[7, 10]


def test_mask_stage_writes_png(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (120, 80), "white").save(p)
    e = Element(1, "license_plate", "grounding_dino", [10, 10, 50, 30], 0.6)
    MaskStage()(p, [e], CFG)
    assert e.mask == "masks/01_license_plate.png" and e.mask_type == "bbox"
    with Image.open(tmp_path / e.mask) as im:
        assert im.size == (120, 80) and im.mode == "L"


# ---------------- window_view ----------------

def test_window_view_default_keep():
    assert CFG["actions"]["default"]["window_view"] == "keep"
    assert "replace" not in CFG["actions"]["allowed"]["window_view"]
    a = analyze([Element(1, "window_view", "scene", [0, 0, 100, 100], 0.8)], CFG)
    e = a.elements[0]
    assert e.contribution["location"] > 0 and e.action == "keep"


# ---------------- 전체 연결 ----------------

def make_scene(path: Path):
    img = Image.new("RGB", (400, 300), (235, 235, 235))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 200, 80], fill=(30, 60, 160))
    d.rectangle([220, 150, 330, 210], fill=(200, 200, 60))
    d.rectangle([50, 200, 150, 280], fill=(250, 250, 250), outline=(0, 0, 0))
    img.save(path)


class Boom:
    name = "boom"

    def __call__(self, image_path, elements, cfg):
        raise RuntimeError("일부러 실패")


def test_end_to_end_with_fakes(tmp_path):
    src = tmp_path / "in" / "street.jpg"
    src.parent.mkdir()
    make_scene(src)
    before = src.read_bytes()

    gdino = GDinoStage(fake_gdino([("shop sign", [20, 20, 200, 80], 0.6),
                                   ("business card", [220, 150, 330, 210], 0.55),
                                   ("receipt", [50, 200, 150, 280], 0.5),
                                   ("ticket", [210, 90, 330, 140], 0.45),
                                   ("storefront signboard", [160, 230, 340, 290], 0.42)]))
    # CLIP 후보 순서 = 확신도 순 (shop, card, receipt, ticket, shop2)
    # receipt: 확실한 기타 → OCR 전 제외 / ticket·shop2: 애매한 기타 → OCR 뒤 정보 유무로 판단
    rows = [clip_row(CFG, {"transit_sign": 5.0}), clip_row(CFG, {"payment_card": 5.0}),
            clip_row(CFG, {"other": 6.0}), clip_row(CFG, {"other": 1.0, "ticket": 0.6}),
            clip_row(CFG, {"other": 1.0, "shop_sign": 0.6})]
    clip = ClipReclassStage(lambda crops, texts: np.stack(rows[:len(crops)]))
    win = len(CFG["clip"]["window_texts"])
    scene = SceneStage(lambda imgs, texts: np.array([[5.0] * win + [0.0] * (len(texts) - win)]))
    face = FaceStage(lambda rgb, th, fcfg: [([340, 20, 380, 70], 0.95), ([0, 0, 5, 5], 0.2)])
    qr = QrStage(lambda rgb, q: ([{"box": [350, 230, 390, 270], "data": "hello", "kind": "QRCODE"}], []))
    ocr = OcrStage(lambda crops: [[([[5, 5], [100, 5], [100, 30], [5, 30]], "망원역 버스정류장", 0.95)],
                                  [([[5, 5], [60, 5], [60, 20], [5, 20]], "010-1234-5678", 0.9)],
                                  [([[5, 5], [90, 5], [90, 20], [5, 20]], "This tree planted on Arbor Day", 0.95)],
                                  [([[5, 5], [90, 5], [90, 20], [5, 20]], "행복약국 망원로 12", 0.95)]][:len(crops)])
    stages = [gdino, qr, face, Boom(), scene, clip, ocr, ClipConfirmStage(clip), MaskStage()]

    out = tmp_path / "out"
    log = tmp_path / "run_log.txt"
    res = analyze_run([src], out, CFG, stages=stages, log_path=log)

    assert src.read_bytes() == before                       # 원본 그대로
    d = out / "street"
    for f in ["elements.json", "analysis.json", "overlay.png", "rejected.json", "errors.txt",
              "street_work.jpg"]:
        assert (d / f).exists(), f

    a = json.loads((d / "analysis.json").read_text(encoding="utf-8"))
    classes = sorted(e["class"] for e in a["elements"])
    assert classes == ["face", "payment_card", "qr_code", "shop_sign", "transit_sign", "window_view"]
    assert a["image"]["work_size"] == [400, 300] and a["image"]["original_size"] == [400, 300]
    assert a["image"]["scale"] == 1.0 and a["image"]["mask_space"] == "work"
    assert a["scores"]["location"]["score"] > 0 and a["scores"]["identity"]["score"] > 0
    assert any("boom" in e for e in a["run"]["errors"])     # 실패해도 다음 단계 계속
    for e in a["elements"]:
        assert e["mask"] and (d / e["mask"]).exists()
    by_cls = {e["class"]: e for e in a["elements"]}
    assert by_cls["transit_sign"]["mask_type"] == "bbox"            # 판 통째로 (글자 다각형 아님)
    assert by_cls["face"]["mask_type"] == "ellipse"
    assert by_cls["window_view"]["action"] == "keep"
    assert by_cls["qr_code"]["qr_data"] == "hello"
    # 애매한 기타 + 주소 패턴이 있는 간판 → 남음
    assert (by_cls["shop_sign"]["clip_label"], by_cls["shop_sign"]["clip_agree"]) == ("other", False)
    assert by_cls["shop_sign"]["contribution"]["location"] > 0
    assert by_cls["transit_sign"]["clip_agree"] is True

    rej = json.loads((d / "rejected.json").read_text(encoding="utf-8"))
    assert [(r["class"], r["reason"]) for r in rej] == [("receipt", "clip_other_sure"),
                                                        ("ticket", "clip_other_no_info")]
    assert "clip_top3" in rej[1]                             # OCR 뒤 제외도 CLIP 상위 3개 기록

    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("== ") and len(lines) == 2
    assert "street |" in lines[1] and "요소 6 (제외 2)" in lines[1] and "boom" in lines[1]
    assert res[0]["scores"]["location"] > 0

    # elements.json은 pipeline --elements 로 다시 읽을 수 있어야 함
    from pg.schema import load_elements
    assert len(load_elements(d / "elements.json")) == 6
