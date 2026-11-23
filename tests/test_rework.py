"""OCR(못 읽은 줄 보존·문서 조각·다시 읽기·거울 글자), text_scan, 3단계(얼굴 교체·전체 교체·가짜 글자 검사·
새로 발견) 테스트. 합성 이미지 + 가짜 엔진만 사용."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fake_gen import gen_image  # 진짜 생성처럼 옅은 무늬 (완전 단색은 '생성 실패'로 탈락)
from pg.config import load_config
from pg.detect.text_scan import TextScanStage, group_boxes
from pg.models import ocr_lines_from_result
from pg.process.core import Engines, run_with_qa
from pg.process.qa import fake_text_lines
from pg.schema import Element
from pg.score import analyze
from pg.verify.clip_reclass import label_texts
from pg.verify.ocr import OcrStage

CFG = load_config()
POLY = [[10, 5], [50, 5], [50, 25], [10, 25]]


# ---------------- PaddleOCR 결과 → 줄 ----------------

def test_paddle_result_keeps_empty_and_detection_only_lines():
    d = {"rec_texts": ["가나다", ""], "rec_scores": [0.9, 0.2],
         "rec_polys": [[[0, 0], [10, 0], [10, 5], [0, 5]], [[0, 10], [10, 10], [10, 15], [0, 15]]],
         "dt_polys": [[[0, 0], [10, 0], [10, 5], [0, 5]], [[0, 10], [10, 10], [10, 15], [0, 15]],
                      [[0, 20], [10, 20], [10, 25], [0, 25]]]}
    lines = ocr_lines_from_result(d)
    assert [(t, s) for _, t, s in lines] == [("가나다", 0.9), ("", 0.2), ("", 0.0)]   # 빈 글자·인식에서 빠진 줄 보존


def test_ocr_keeps_unread_lines_and_marks_sensitive(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (400, 300), "white").save(p)
    rc = Element(1, "receipt", "grounding_dino", [100, 50, 300, 250], 0.6)

    def engine(crops):
        return [[([[10, 10], [150, 10], [150, 30], [10, 30]], "하늘분식", 0.95),
                 ([[10, 60], [150, 60], [150, 80], [10, 80]], "", 0.0)]] * len(crops)

    OcrStage(engine)(p, [rc], CFG)
    assert rc.ocr_text == "하늘분식" and len(rc.text_polygons) == 1
    assert [(l.text, l.sensitive, l.reason) for l in rc.text_lines] == [("하늘분식", True, "store"), ("", True, "unread")]


# ---------------- 긴 문서는 조각으로 ----------------

def test_long_receipt_is_read_in_tiles(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (400, 3000), "white").save(p)
    rc = Element(1, "receipt", "grounding_dino", [50, 0, 350, 3000], 0.6)
    seen = []

    def engine(crops):
        seen.append([c.shape for c in crops])
        out = []
        for k in range(len(crops)):
            lines = [([[10, 100], [200, 100], [200, 120], [10, 120]], f"줄{k}", 0.95)]
            if k == 0:   # 첫 조각 아래쪽(겹침 구간) 줄 → 두 번째 조각 위쪽에서도 같은 줄
                lines.append(([[10, 1150], [200, 1150], [200, 1170], [10, 1170]], "겹침줄 1234-56**-****-7890", 0.95))
            if k == 1:
                lines.append(([[10, 62], [200, 62], [200, 82], [10, 82]], "겹침줄 1234-56**-****-7890", 0.9))
            out.append(lines)
        return out

    stage = OcrStage(engine)
    stage(p, [rc], CFG)
    assert len(seen) == 1 and len(seen[0]) == 3 and all(s[0] == 1280 for s in seen[0])   # 줄이지 않고 3조각
    assert "문서 조각 +2" in stage.extras["note"]
    texts = [l.text for l in rc.text_lines]
    assert texts.count("겹침줄 1234-56**-****-7890") == 1                                  # 겹침 부분은 하나로
    ys = sorted(round(l.polygon[0][1]) for l in rc.text_lines)
    assert ys == [100, 1150, 1188, 1820]                                                  # 조각 위치만큼 되돌림
    card = [l for l in rc.text_lines if "겹침줄" in l.text][0]
    assert card.sensitive and card.reason == "pattern:card_masked"


# ---------------- 다시 읽기 ----------------

def test_retry_upscale_then_mirror(tmp_path):
    p = tmp_path / "w.jpg"
    img = np.full((300, 400, 3), 255, np.uint8)
    img[100:130, 300:330] = (255, 0, 0)          # 거울 간판: 왼쪽 빨강, 오른쪽 파랑
    img[100:130, 330:360] = (0, 0, 255)
    Image.fromarray(img).save(p, quality=95)
    small = Element(1, "address_sign", "grounding_dino", [20, 20, 80, 40], 0.6, clip_agree=True)
    mirror = Element(2, "shop_sign", "grounding_dino", [300, 100, 360, 130], 0.6, clip_agree=True)
    calls = []

    def engine(crops):
        calls.append([c.shape[:2] for c in crops])
        out = []
        for c in crops:
            h, w = c.shape[:2]
            red_left = c[h // 2, w // 4, 0] > 200 and c[h // 2, w // 4, 2] < 100
            blue_left = c[h // 2, w // 4, 2] > 200 and c[h // 2, w // 4, 0] < 100
            if blue_left:                                      # 뒤집힌 crop에서만 읽힘
                out.append([(POLY, "행복약국", 0.95)])
            elif red_left:
                out.append([(POLY, "A", 0.9)])
            elif min(h, w) >= 128:                             # 확대해야 읽힘
                out.append([(POLY, "테스트로 12", 0.95)])
            else:
                out.append([(POLY, "A", 0.9)])
        return out

    stage = OcrStage(engine)
    stage(p, [small, mirror], CFG)
    assert len(calls) == 3 and len(calls[1]) == 2 and len(calls[2]) == 1   # 첫 읽기 / 확대 2개 / 뒤집기 1개
    assert min(calls[1][0]) == 128
    assert small.ocr_text == "테스트로 12" and not small.ocr_mirrored
    assert mirror.ocr_text == "행복약국" and mirror.ocr_mirrored
    assert "다시 읽기 2개 (확대 성공 1, 뒤집기 성공 1)" in stage.extras["note"]
    # 뒤집힌 좌표를 되돌림: crop 오른쪽 끝 기준 → 작업 사본 좌표는 상자 안
    xs = [x for x, _ in mirror.text_polygons[0]]
    assert all(290 <= x <= 370 for x in xs)
    a = analyze([small, mirror], CFG)
    assert {e.id: e.risk_tier for e in a.elements} == {1: "confirmed", 2: "confirmed"}


def test_retry_failure_leaves_inferred(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (200, 100), "white").save(p)
    e = Element(1, "address_sign", "grounding_dino", [20, 20, 80, 50], 0.6, clip_agree=True)
    stage = OcrStage(lambda crops: [[(POLY, "A", 0.9)] for _ in crops])
    stage(p, [e], CFG)
    assert "확대 성공 0, 뒤집기 성공 0" in stage.extras["note"] and e.ocr_text == "A"
    assert analyze([e], CFG).elements[0].risk_tier == "inferred"


# ---------------- text_scan ----------------

def clip_row(cls_scores: dict[str, float]):
    texts, labels = label_texts(CFG)
    return np.array([cls_scores.get(l, 0.0) for l in labels])


def test_group_boxes():
    g = group_boxes([[0, 0, 20, 10], [25, 0, 45, 10], [200, 200, 220, 210]], 1.0)
    assert sorted(g) == [[0, 0, 45, 10], [200, 200, 220, 210]]


def test_text_scan_adds_candidates(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (400, 300), "white").save(p)
    existing = Element(1, "shop_sign", "grounding_dino", [0, 0, 100, 60], 0.6)
    window = Element(2, "window_view", "scene", [0, 0, 400, 300], 0.7)
    dets = [([[10, 10], [60, 10], [60, 25], [10, 25]], 0.9),          # 기존 간판 안 → 버림
            ([[200, 100], [260, 100], [260, 120], [200, 120]], 0.9),  # 새 후보 1 (CLIP: address_sign, 확실)
            ([[200, 200], [230, 200], [230, 215], [200, 215]], 0.9),  # 새 후보 (가장 작음, CLIP: 기타)
            ([[300, 30], [340, 30], [340, 45], [300, 45]], 0.9),      # 새 후보 (CLIP: shop_sign, 애매)
            ([[100, 250], [150, 250], [150, 270], [100, 270]], 0.3)]  # 점수 미달
    # 면적 큰 순: 주소판 후보 → 간판 후보 → 기타 후보
    rows = [clip_row({"address_sign": 6.0}), clip_row({"shop_sign": 3.0, "address_sign": 2.0}),
            clip_row({"other": 6.0})]
    stage = TextScanStage(lambda imgs: [dets], lambda crops, texts: np.stack(rows[:len(crops)]))
    out = stage(p, [existing, window], CFG)
    new = [e for e in out if e.source == "text_scan"]
    assert [(e.id, e.cls) for e in new] == [(3, "address_sign"), (4, "shop_sign")]
    assert new[0].clip_agree is True and new[1].clip_agree is False      # 확률 기준
    assert [r["reason"] for r in stage.extras["rejected"]] == ["text_scan_other"]
    assert "추가 2" in stage.extras["note"]


def test_text_scan_max_candidates(tmp_path):
    p = tmp_path / "w.jpg"
    Image.new("RGB", (1000, 1000), "white").save(p)
    dets = [([[x, y], [x + 30, y], [x + 30, y + 12], [x, y + 12]], 0.9)
            for x in range(10, 900, 100) for y in range(10, 900, 100)]     # 81개 떨어진 글자
    n = []
    stage = TextScanStage(lambda imgs: [dets],
                          lambda crops, texts: (n.append(len(crops)), np.stack([clip_row({"other": 5.0})] * len(crops)))[1])
    stage(p, [], CFG)
    assert n == [CFG["text_scan"]["max_candidates"]]


# ---------------- 3단계 ----------------

def gradient(w=400, h=300):
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None, None]
    return np.concatenate([np.broadcast_to(x, (h, w, 1)), np.broadcast_to(y, (h, w, 1)),
                           np.full((h, w, 1), 128, np.float32)], axis=2).astype(np.uint8)


def solid_replace(color=(255, 0, 0)):
    def engine(image, mask, prompt, negative, seeds):
        engine.prompts.append(prompt)
        return [(gen_image(image.size, color), False) for _ in seeds]
    engine.prompts = []
    return engine


def gray_erase(rgb, mask):
    out = rgb.copy()
    out[mask] = 90
    return out


def test_face_replace_ladder_and_small_face_replaced():
    img = gradient()
    big = Element(1, "face", "face", [100, 100, 220, 230], 0.9)
    small = Element(2, "face", "face", [300, 20, 340, 70], 0.9)
    # 재분석에서 새 얼굴이 같은 자리에서 다시 잡혀도(의도한 결과) 재시도하지 않음
    re = lambda im, wd: (analyze([Element(9, "face", "face", [105, 105, 215, 225], 0.9)], CFG), 1.0)
    rep = solid_replace()
    res = run_with_qa(img, [big, small], {1: "replace", 2: "replace"}, 1.0, CFG,
                      Engines(erase=gray_erase, replace=rep, reanalyze=re))
    r = {x["id"]: x for x in res.records}
    assert r[1]["applied"] == "replace" and r[1]["attempts"] == 1 and r[1]["steps"][0]["mask"] == "ellipse"
    assert r[2]["action"] == "replace" and r[2]["applied"] == "replace"   # 작은 얼굴도 새로 생성 (예전: 블러)
    assert "face" in rep.prompts[0]


def test_face_ladder_skips_lama():
    img = gradient()
    face = Element(1, "face", "face", [100, 100, 220, 230], 0.9)
    det = lambda imgs: [[([[0, 0], [im.shape[1], 0], [im.shape[1], im.shape[0]], [0, im.shape[0]]], 0.9)]
                        for im in imgs]                         # 모든 후보에 가짜 글자 → 탈락
    res = run_with_qa(img, [face], {1: "replace"}, 1.0, CFG, Engines(erase=gray_erase, replace=solid_replace(),
                                                                     text_det=det))
    st = res.records[0]["steps"]
    assert [s["method"] for s in st] == ["replace", "replace", "replace", "blur"]   # 더 넓게 잘라 한 번 더
    assert st[2]["context"] > st[0]["context"]
    assert res.records[0]["blur_fallback"] is True


def test_document_replace_uses_whole_box():
    img = gradient()
    from pg.schema import TextLine
    doc = Element(1, "receipt", "grounding_dino", [100, 50, 200, 250], 0.6, clip_agree=True, text_lines=[
        TextLine([[110, 60], [190, 60], [190, 70], [110, 70]], "", 0.0, True, "unread")])
    res = run_with_qa(img, [doc], {1: "replace"}, 1.0, CFG, Engines(erase=gray_erase, replace=solid_replace()))
    out = res.image
    assert res.records[0]["steps"][0]["mask"] == "bbox"
    # 줄이 없는 아래쪽까지 새로 그림 (가짜 생성 그림의 ±8 무늬 → 빨강과 8 이내)
    assert np.abs(out[200, 150].astype(int) - (255, 0, 0)).max() <= 8
    res2 = run_with_qa(img, [doc], {1: "erase"}, 1.0, CFG, Engines(erase=gray_erase))
    assert res2.records[0]["steps"][0]["mask"] == "lines"
    assert tuple(res2.image[200, 150]) == tuple(img[200, 150])   # 지우기는 민감한 줄만


def test_fake_text_rule():
    m = np.zeros((100, 100), bool)
    m[:, :] = True
    tiny = [([[0, 0], [5, 0], [5, 5], [0, 5]], 0.9)]           # 0.25% → 통과
    one = [([[0, 0], [7, 0], [7, 7], [0, 7]], 0.9)]            # 0.49% ≥ 0.4% → 탈락
    many = [([[x, 0], [x + 5, 0], [x + 5, 5], [x, 5]], 0.9) for x in range(0, 50, 10)]  # 합 1.25% → 탈락
    low = [([[0, 0], [30, 0], [30, 30], [0, 30]], 0.3)]        # 점수 미달 → 무시
    assert not fake_text_lines(tiny, m, CFG).fail
    assert fake_text_lines(one, m, CFG).fail
    assert fake_text_lines(many, m, CFG).fail
    assert not fake_text_lines(low, m, CFG).fail


def test_fake_text_moves_down_ladder():
    img = gradient()
    sign = Element(1, "shop_sign", "grounding_dino", [100, 100, 220, 160], 0.6, clip_agree=True)
    det = lambda imgs: [[([[0, 0], [im.shape[1], 0], [im.shape[1], im.shape[0]], [0, im.shape[0]]], 0.9)]
                        for im in imgs]
    res = run_with_qa(img, [sign], {1: "replace"}, 1.0, CFG,
                      Engines(erase=gray_erase, replace=solid_replace(), text_det=det))
    st = res.records[0]["steps"]
    assert [s["method"] for s in st] == ["replace", "replace", "erase"] and "가짜 글자 3" in st[0]["reason"]
    assert st[0]["candidates"][0]["fake_text"] is True


def test_new_found_and_after_known():
    img = gradient()
    sign = Element(1, "shop_sign", "grounding_dino", [100, 100, 180, 140], 0.6, clip_agree=True)

    def re(im, wd):   # 처리 자리 밖에서 새 주소판(확정)과 약한 후보가 나옴
        els = [Element(5, "address_sign", "grounding_dino", [300, 200, 380, 240], 0.6, ocr_text="테스트로 12",
                       ocr_conf=0.95, clip_agree=True),
               Element(6, "shop_sign", "grounding_dino", [10, 250, 60, 290], 0.6, ocr_text="OPEN", ocr_conf=0.95,
                       clip_agree=True)]
        return analyze(els, CFG), 1.0

    res = run_with_qa(img, [sign], {1: "replace"}, 1.0, CFG, Engines(replace=solid_replace(), reanalyze=re))
    assert [(n["id"], n["class"], n["tier"]) for n in res.new_found] == [(5, "address_sign", "confirmed")]
    assert res.after.scores["location"].score > 80 and res.after_known == {"location": 0.0, "identity": 0.0}


# ---------------- 2단계 출력: choices, 등급 ----------------

def test_analysis_json_has_choices_and_tiers(tmp_path):
    from pg.analyze import process_one
    src = tmp_path / "in" / "photo.png"
    src.parent.mkdir()
    Image.fromarray(gradient()).save(src)

    class Fake:
        name = "fake"
        extras: dict = {}

        def __call__(self, image_path, elements, cfg):
            return [Element(1, "address_sign", "grounding_dino", [10, 10, 110, 60], 0.6, ocr_text="A", ocr_conf=0.9,
                            clip_agree=True),
                    Element(2, "shop_sign", "grounding_dino", [150, 10, 250, 60], 0.6, ocr_text="OPEN",
                            ocr_conf=0.95, clip_agree=True, ocr_mirrored=True),
                    Element(3, "face", "face", [200, 100, 330, 260], 0.9)]   # 사진의 17%: 얼굴은 면적 상한 예외

    s = process_one(src, tmp_path / "out" / "photo", [Fake()], CFG)
    a = json.loads((tmp_path / "out" / "photo" / "analysis.json").read_text(encoding="utf-8"))
    ch = a["choices"]
    assert ch["1"] == {"tier": "inferred", "default": "erase", "allowed": CFG["actions"]["allowed"]["address_sign"],
                       "review": True}
    assert ch["2"]["tier"] == "weak" and ch["2"]["default"] == "keep"
    assert ch["3"]["tier"] == "confirmed" and ch["3"]["default"] == "replace"
    assert a["elements"][1]["ocr_mirrored"] is True
    assert s["tiers"] == {"confirmed": 1, "inferred": 1, "weak": 1}
    assert (tmp_path / "out" / "photo" / "overlay.png").exists()
