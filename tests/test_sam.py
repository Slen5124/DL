"""SAM 윤곽 마스크·간판 글자만 지우기·얼굴 오탐 확인 — 합성 이미지와 가짜 SAM만."""
from __future__ import annotations

import copy
import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from fake_gen import gen_image  # 진짜 생성처럼 옅은 무늬 (완전 단색은 '생성 실패'로 탈락)
from pg import ui_logic as L
from pg.config import load_config
from pg.detect.face import FaceStage, landmarks_ok
from pg.mask import MaskStage, element_mask
from pg.process.core import Engines, run_with_qa
from pg.process.masks import original_mask
from pg.schema import Element, TextLine
from pg.score import analyze, default_action
from pg.segment import (check_candidate, clean_outline, fake_segmenter, fill_holes, load_outline, outline_path,
                        resolve_masks)

CFG = load_config()
ROOT = Path(__file__).resolve().parents[1]
W, H = 400, 300


def line(x0, y0, x1, y1, text="가짜상회", sensitive=False):
    return TextLine([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text, 0.95, sensitive, "")


def sign(eid=1, bbox=(100, 60, 300, 140), lines=True, cls="shop_sign"):
    tl = [line(130, 85, 270, 115)] if lines else []
    return Element(eid, cls, "grounding_dino", list(bbox), 0.7, ocr_text="가짜상회 010-0000-0000", ocr_conf=0.95,
                   clip_agree=True, clip_label=cls, text_lines=tl)


def photo(tmp_path, name="work.jpg") -> Path:
    p = tmp_path / name
    img = Image.new("RGB", (W, H), (180, 180, 170))
    ImageDraw.Draw(img).rounded_rectangle([110, 66, 290, 134], radius=12, fill=(30, 70, 160))
    img.save(p, quality=95)
    return p


def rect(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


# ---------------- 정리·품질 검사 ----------------

def test_good_outline_passes_and_merges_text():
    e = sign()
    m = rect(110, 66, 290, 134)
    m[90:110, 150:160] = False                                             # 구멍
    m[85:115, 280:300] = False                                             # 글자 줄 끝이 윤곽 밖으로 조금
    masks, scores = np.stack([m, rect(0, 0, 400, 300), rect(10, 10, 12, 12)]), np.array([0.93, 0.95, 0.4])
    out, note = clean_outline(masks, scores, e, CFG)                       # 점수 1등(사진 전체)은 넘침 → 2등
    assert out is not None and "후보 1" in note
    assert out[100, 155]                                                   # 구멍 메움
    assert out[100, 268]                                                   # 글자 다각형 합침
    assert not out[10, 10]


@pytest.mark.parametrize("mask,score,why", [
    (rect(110, 66, 290, 134), 0.70, "점수"),
    (rect(180, 90, 200, 100), 0.95, "너무 작음"),
    (rect(60, 20, 360, 260), 0.95, "넘침"),
    (rect(110, 66, 180, 134) | rect(220, 66, 290, 134), 0.95, "조각"),
    (np.zeros((H, W), bool), 0.95, "빈"),
])
def test_bad_candidates_fall_back(mask, score, why):
    m, reason = check_candidate(mask, score, [100, 60, 300, 140], CFG)
    assert m is None and why in reason


def test_largest_piece_share():
    big, speck = rect(110, 66, 290, 134), rect(150, 200, 160, 210)
    m, _ = check_candidate(big | speck, 0.95, [100, 60, 300, 140], CFG)    # 작은 점(2% 미만)은 버리고 통과
    assert m is not None and not m[205, 155]


def test_fill_holes():
    m = rect(10, 10, 50, 50)
    m[20:30, 20:30] = False
    assert fill_holes(m)[25, 25] and not fill_holes(m)[5, 5]


# ---------------- 2단계 mask 단계 ----------------

def test_mask_stage_outline_and_fallback(tmp_path):
    p = photo(tmp_path)
    els = [sign(1), sign(2, (10, 200, 60, 260), cls="address_sign"),
           Element(3, "face", "face", [300, 180, 360, 250], 0.9),
           Element(4, "receipt", "grounding_dino", [200, 170, 290, 290], 0.7,
                   text_lines=[line(210, 200, 280, 215, "TEL 010-0000-0000", True)])]

    def seg(rgb, boxes):                                                    # 2번(주소판)만 점수 낮음
        res = fake_segmenter()(rgb, boxes)
        res[1] = (res[1][0], np.array([0.5, 0.5, 0.5]))
        return res
    st = MaskStage(segmenter=seg)
    st(p, els, CFG)
    e = {x.id: x for x in els}
    assert e[1].mask_type == "sam" and e[1].mask == "masks/01_shop_sign.png"
    assert (tmp_path / "masks" / "01_shop_sign_outline.png").exists()
    assert e[2].mask_type == "bbox" and not (tmp_path / "masks" / "02_address_sign_outline.png").exists()
    assert e[3].mask_type == "ellipse"                                     # 얼굴은 타원 (SAM 안 씀)
    assert e[4].mask_type == "lines"                                       # 민감한 줄은 줄 띠, 윤곽은 저장
    assert (tmp_path / "masks" / "04_receipt_outline.png").exists()
    assert st.extras["note"].startswith("윤곽 2 / 상자 대체 1") and "#2 점수 0.50" in st.extras["note"]
    resolve_masks(els, tmp_path)
    m, t = element_mask(e[4], (W, H), CFG, region="whole")                 # 문서 전체 교체일 때만 윤곽
    assert t == "sam" and m.sum() < (90 * 120)


def test_sam_unavailable_uses_boxes(tmp_path):
    p = photo(tmp_path)
    els = [sign(1)]

    def boom(rgb, boxes):
        raise ImportError("transformers 없음")
    st = MaskStage(segmenter=boom)
    st(p, els, CFG)
    assert els[0].mask_type == "bbox" and "SAM 사용 불가" in st.extras["warnings"][0]


def test_relative_mask_path_is_not_used(tmp_path):
    p = photo(tmp_path)
    els = [sign(1)]
    MaskStage(segmenter=fake_segmenter())(p, els, CFG)
    assert load_outline(els[0], (W, H)) is None                            # 상대 경로 그대로면 못 찾음
    assert element_mask(els[0], (W, H), CFG)[1] == "bbox"
    resolve_masks(els, tmp_path)
    assert load_outline(els[0], (W, H)) is not None
    assert element_mask(els[0], (W, H), CFG)[1] == "sam"


def test_original_mask_scales_outline(tmp_path):
    p = photo(tmp_path)
    els = [sign(1)]
    MaskStage(segmenter=fake_segmenter())(p, els, CFG)
    resolve_masks(els, tmp_path)
    m, t = original_mask(els[0], (W * 2, H * 2), 0.5, CFG, region="whole")
    assert t == "sam" and m.shape == (H * 2, W * 2)
    ys, xs = np.nonzero(m)
    assert 200 < xs.min() < 240 and 560 < xs.max() < 600                   # 윤곽(상자 8% 안쪽) × 2 + 넓히기
    assert not m[125, 205] and m[200, 400]                                 # 모서리는 둥글게 비어 있음


def test_process_and_session_resolve_mask_paths(tmp_path):
    from pg.analyze import process_one
    from pg.process.__main__ import load_photo

    class Stage:
        name, extras = "fake", {}

        def __call__(self, image_path, elements, cfg):
            return [sign(1)]
    src = photo(tmp_path, "in.jpg")
    process_one(src, tmp_path / "out" / "p", [Stage(), MaskStage(segmenter=fake_segmenter())], CFG, stem="photo")
    ph = load_photo(tmp_path / "out" / "p")
    assert Path(ph.elements[0].mask).is_absolute()
    assert original_mask(ph.elements[0], (W, H), 1.0, CFG, region="whole")[1] == "sam"


def test_mask_note_reaches_run_log(tmp_path):
    from pg.analyze import log_line, process_one

    class Stage:
        name, extras = "fake", {}

        def __call__(self, image_path, elements, cfg):
            return [sign(1)]
    s = process_one(photo(tmp_path, "in.jpg"), tmp_path / "o", [Stage(), MaskStage(segmenter=fake_segmenter())], CFG)
    assert "윤곽 1 / 상자 대체 0" in log_line(s)


# ---------------- 간판 기본 처리·사다리 ----------------

def lora_cfg(on: bool):
    c = copy.deepcopy(CFG)
    c["switches"]["use_lora"] = on
    return c


def test_sign_default_follows_lora():
    e = sign()
    e.risk_tier = "confirmed"
    assert default_action(e, lora_cfg(False)) == "erase_text"
    assert default_action(e, lora_cfg(True)) == "replace"
    no_text = sign(lines=False)
    no_text.risk_tier = "confirmed"
    assert default_action(no_text, lora_cfg(False)) == "replace"          # 지울 글자 다각형이 없음
    a = analyze([sign()], lora_cfg(False), "t", image_size=(W, H))
    assert a.elements[0].action == "erase_text"
    assert "erase_text" in CFG["actions"]["allowed"]["shop_sign"]


def gradient():
    x = np.linspace(0, 255, W, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 255, H, dtype=np.float32)[:, None, None]
    return np.concatenate([np.broadcast_to(x, (H, W, 1)), np.broadcast_to(y, (H, W, 1)),
                           np.full((H, W, 1), 128, np.float32)], axis=2).astype(np.uint8)


def recapture(cfg):
    def run(img, wd):
        return analyze([Element(9, "shop_sign", "grounding_dino", [110, 70, 290, 130], 0.7, ocr_text="가짜로 12",
                                ocr_conf=0.95, clip_agree=True)], cfg, "r", image_size=(W, H)), 1.0
    return run


def solid(image, mask, prompt, negative, seeds):
    return [(gen_image(image.size, (90, 90, 90)), False) for _ in seeds]


def gray_erase(rgb, mask):
    out = rgb.copy()
    out[mask] = 128
    return out


@pytest.mark.parametrize("lora,action,expected", [
    (False, "erase_text", ["erase_text", "erase_text", "replace", "replace", "erase", "blur"]),
    (True, "replace", ["replace", "replace", "erase_text", "erase_text", "erase", "blur"]),
])
def test_sign_ladders(lora, action, expected):
    cfg = lora_cfg(lora)
    res = run_with_qa(gradient(), [sign()], {1: action}, 1.0, cfg,
                      Engines(erase=gray_erase, replace=solid, reanalyze=recapture(cfg)))
    st = res.records[0]["steps"]
    assert [s["method"] for s in st] == expected
    txt = [s for s in st if s["method"] == "erase_text"]
    assert [s["mask"] for s in txt] == ["text_in", "text_in"]
    assert txt[1]["dilate_extra"] > txt[0]["dilate_extra"]                # 넓혀서 글자 지우기
    assert res.records[0]["blur_fallback"]


def test_erase_text_mask_is_text_only(tmp_path):
    p = photo(tmp_path)
    e = sign()
    MaskStage(segmenter=fake_segmenter())(p, [e], CFG)
    resolve_masks([e], tmp_path)
    t, kind = element_mask(e, (W, H), CFG, region="text")
    whole, kind2 = element_mask(e, (W, H), CFG, region="whole")
    assert kind == "text_in" and kind2 == "sam"
    ys, xs = np.nonzero(t)
    d = CFG["mask"]["dilate"]["text_in"]
    assert (xs.min(), ys.min()) >= (130 - d, 85 - d) and (xs.max(), ys.max()) <= (270 + d, 115 + d)   # 글자 줄 + 넓히기만
    assert t.sum() < whole.sum() and not (t & ~whole).any()               # 윤곽 안
    res = run_with_qa(gradient(), [e], {1: "erase_text"}, 1.0, CFG, Engines(erase=gray_erase))
    out = res.image
    assert (out[100, 200] == 128).all() and not (out[70, 120] == 128).all()   # 글자 줄만 바뀜, 간판 가장자리는 그대로


# ---------------- 얼굴 오탐 ----------------

GOOD_LM = [[120, 130], [180, 130], [150, 160], [128, 185], [172, 185]]


def test_landmark_check():
    box = [100, 100, 200, 220]
    assert landmarks_ok(box, GOOD_LM, CFG)[0]
    assert landmarks_ok(box, None, CFG)[0]                                 # 점이 없으면 확인 불가 → 통과
    far = [[100, 130], [200, 130], [150, 160], [128, 185], [172, 185]]
    assert "눈 거리" in landmarks_ok(box, far, CFG)[1]
    up = [[120, 130], [180, 130], [150, 110], [128, 185], [172, 185]]      # 코가 눈 위
    assert not landmarks_ok(box, up, CFG)[0]
    side = [[120, 130], [180, 130], [215, 160], [128, 185], [172, 185]]    # 코가 눈 사이 밖
    assert "코" in landmarks_ok(box, side, CFG)[1]
    mouth = [[120, 130], [180, 130], [150, 170], [128, 150], [172, 150]]   # 입이 코 위
    assert "입" in landmarks_ok(box, mouth, CFG)[1]
    assert "비율" in landmarks_ok([0, 0, 300, 100], GOOD_LM, CFG)[1]
    tilted = [[120, 120], [178, 140], [143, 162], [118, 185], [160, 198]]  # 고개 기울임도 통과
    assert landmarks_ok(box, tilted, CFG)[0]


def test_face_stage_marks_false_faces_weak(tmp_path):
    p = photo(tmp_path)
    shift = lambda lm, dx: [[x + dx, y] for x, y in lm]
    dets = [([100, 100, 200, 220], 0.9, GOOD_LM),                          # 진짜 얼굴
            ([210, 100, 310, 220], 0.9, shift([[120, 130], [180, 130], [150, 110], [128, 185], [172, 185]], 110)),
            ([0, 0, 90, 100], 0.8, [[20, 35], [70, 35], [45, 60], [28, 80], [62, 80]])]   # 모양은 맞지만 CLIP이 '표지판'

    def scorer(crops, texts):
        c = CFG["faces"]["check"]
        n_pos = len(c["clip_face"])
        rows = []
        for k, _ in enumerate(crops):
            face_like = k == 0
            rows.append([5.0 if (i < n_pos) == face_like else 0.0 for i in range(len(texts))])
        return np.array(rows)
    st = FaceStage(lambda rgb, th, f: dets, scorer)
    els = st(p, [], CFG)
    e = {x.bbox[0]: x for x in els}
    assert e[100].clip_agree is True
    assert e[210].clip_agree is False and e[210].clip_label.startswith("face_check:landmarks")
    assert e[0].clip_agree is False and e[0].clip_label.startswith("face_check:clip")
    assert "약한 후보 2" in st.extras["note"]
    a = analyze(els, CFG, "t", image_size=(W, H))
    tier = {x.bbox[0]: (x.risk_tier, x.action) for x in a.elements}
    assert tier == {100: ("confirmed", "replace"), 210: ("weak", "keep"), 0: ("weak", "keep")}
    assert [i.sources for i in a.info_items if i.type == "face"] == [[e[100].id]]   # 지우지 않고 남김, 점수만 없음
    assert len(els) == 3


def test_face_clip_unavailable_keeps_face(tmp_path):
    def broken(crops, texts):
        raise ImportError("CLIP 없음")
    st = FaceStage(lambda rgb, th, f: [([100, 100, 200, 220], 0.9, GOOD_LM)], broken)
    els = st(photo(tmp_path), [], CFG)
    assert els[0].clip_agree is None and "CLIP 확인 건너뜀" in st.extras["warnings"][0]
    assert analyze(els, CFG, "t").elements[0].risk_tier == "confirmed"


# ---------------- 4단계 화면 ----------------

def demo():
    spec = importlib.util.spec_from_file_location("ui_fake_demo", ROOT / "scripts" / "ui_fake_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def sess(tmp_path):
    d = demo()
    up = tmp_path / "up" / "x.jpg"
    up.parent.mkdir()
    d.make_sample(up)
    return L.start_session(up, [d.FakeStage(), MaskStage(segmenter=fake_segmenter())], CFG, root=tmp_path / "ui",
                           now=datetime(2026, 12, 2, 10, 0, 0), segmenter=fake_segmenter())


def test_session_outlines_and_sign_default(sess):
    e = {x.id: x for x in sess.elements}
    assert e[6].mask_type == "sam" and Path(e[6].mask).is_absolute()
    assert sess.actions[6] == "erase_text"                                 # 간판 기본: 글자만 지우기
    rows = {r["id"]: r for r in L.card_rows(sess, CFG)}
    assert "윤곽 마스크" in rows[6]["detail"] and rows[5]["detail"].find("윤곽") < 0
    img = np.asarray(L.overlay(sess))
    m = L.outline_for(e[6], sess.work_size)
    ys, xs = np.nonzero(m)
    y = int((ys.min() + ys.max()) / 2)
    x = int(xs.min())
    assert tuple(img[y, x]) == L.TIER_COLORS["confirmed"]                  # 상자 대신 윤곽선


def test_manual_outline_and_box_choice(sess):
    mid = L.add_manual_frac(sess, 0.35, 0.50, 0.50, 0.62, CFG)
    m = next(x for x in sess.manual if x.id == mid)
    assert sess.manual_shape[mid] == "outline" and L.has_outline(m)
    assert element_mask(m, sess.work_size, CFG, region="whole")[1] == "sam"
    assert L.set_manual_shape(sess, mid, "box")
    assert element_mask(m, sess.work_size, CFG, region="whole")[1] == "bbox"
    row = L.manual_rows(sess, CFG)[0]
    assert row["shape"] == "box" and row["can_outline"]
    L.set_manual_shape(sess, mid, "outline")
    assert '"shape": "outline"' in (sess.dir / "manual.json").read_text(encoding="utf-8")
    sess.segmenter = lambda rgb, boxes: [(np.zeros((1,) + rgb.shape[:2], bool), np.array([0.99]))]
    bad = L.add_manual_frac(sess, 0.05, 0.05, 0.2, 0.2, CFG)               # 윤곽 실패 → 그린 네모 전체
    assert sess.manual_shape[bad] == "box" and "윤곽 실패" in sess.manual_outline_note[bad]
    assert not L.set_manual_shape(sess, bad, "outline")
    sess.segmenter = None
    none = L.add_manual_frac(sess, 0.6, 0.6, 0.7, 0.7, CFG)
    assert sess.manual_shape[none] == "box" and "SAM 없음" in sess.manual_outline_note[none]


def test_preview_tints_what_will_change(sess):
    for k in sess.actions:
        sess.actions[k] = "keep"
    sess.actions[6] = "erase_text"
    mid = L.add_manual_frac(sess, 0.35, 0.50, 0.50, 0.62, CFG)
    pv = np.asarray(L.preview_image(sess, CFG)).astype(int)
    base = np.asarray(Image.open(sess.work_path).convert("RGB").resize(L.preview_image(sess, CFG).size)).astype(int)
    f = pv.shape[1] / sess.work_size[0]
    m = next(x for x in sess.manual if x.id == mid)
    cx, cy = int((m.bbox[0] + m.bbox[2]) / 2 * f), int((m.bbox[1] + m.bbox[3]) / 2 * f)
    assert pv[cy, cx, 2] > base[cy, cx, 2] + 20                            # 직접 영역(새로 생성) = 파랑
    sg = next(x for x in sess.elements if x.id == 6)
    tl = sg.text_lines[0].polygon
    tx, ty = int((tl[0][0] + tl[1][0]) / 2 * f), int((tl[0][1] + tl[2][1]) / 2 * f)
    assert np.abs(pv[ty, tx] - base[ty, tx]).sum() > 30                    # 간판 글자 줄 = 주황
    ex, ey = int((sg.bbox[0] + 4) * f), int((sg.bbox[1] + sg.bbox[3]) / 2 * f)
    assert np.abs(pv[ey, ex] - base[ey, ex]).sum() < 15                    # 간판 가장자리(글자 밖)는 그대로


def test_download_and_config():
    spec = importlib.util.spec_from_file_location("dl", ROOT / "scripts" / "download_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.sam_model_id() == CFG["sam"]["model"] == "facebook/sam-vit-huge"
    assert hasattr(mod, "fetch_sam")
    s = CFG["sam"]
    assert (s["min_score"], s["min_box_fill"], s["max_outside"], s["max_fragments"], s["min_largest"],
            s["dilate_ratio"], s["dilate_min_px"]) == (0.80, 0.20, 0.15, 1, 0.85, 0.01, 3)
    assert CFG["faces"]["mask"] == "ellipse" and CFG["classes"]["face"]["det_threshold"] == 0.60
    assert outline_path(Element(1, "shop_sign", "g", [0, 0, 1, 1], 1.0, mask="/a/masks/01_shop_sign.png")) == \
        Path("/a/masks/01_shop_sign_outline.png")
