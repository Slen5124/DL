"""4단계 개선 테스트: 직접 고른 영역(그리기·두 번 클릭·프리셋·한글 경고), 예상 점수, 비교 그림,
추정 위험 조건(가장자리·확신도·면적), 거울 글자 조건. 합성 이미지 + 가짜 예시만."""
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fake_gen import gen_image  # 진짜 생성처럼 옅은 무늬 (완전 단색은 '생성 실패'로 탈락)
from pg import ui_logic as L
from pg.config import load_config
from pg.info import risk_tier
from pg.process.compare import changed_regions, compare_sheet, zoom_pairs
from pg.process.core import Engines
from pg.schema import Element
from pg.score import analyze
from pg.verify.ocr import OcrStage

CFG = load_config()
ROOT = Path(__file__).resolve().parents[1]


def load_demo():
    spec = importlib.util.spec_from_file_location("ui_fake_demo", ROOT / "scripts" / "ui_fake_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def upload(tmp_path) -> Path:
    x = np.linspace(0, 255, 400, dtype=np.uint8)[None, :, None]
    p = tmp_path / "up" / "x.jpg"
    p.parent.mkdir()
    Image.fromarray(np.broadcast_to(x, (300, 400, 3)).copy()).save(p, quality=95)
    return p


@pytest.fixture
def sess(tmp_path):
    demo = load_demo()
    return L.start_session(upload(tmp_path), [demo.FakeStage()], CFG, root=tmp_path / "ui",
                           now=datetime(2026, 12, 2, 10, 0, 0))


# ---------------- 추정 위험 조건 (D) ----------------

def sticker(bbox, det=0.6):
    return Element(1, "delivery_sticker", "grounding_dino", bbox, det, clip_agree=True, clip_label="delivery_sticker")


def test_edge_cut_sticker_is_weak_and_inner_is_inferred_name_only():
    size = (1000, 800)
    edge = analyze([sticker([0, 300, 80, 420])], CFG, image_size=size)          # 왼쪽 가장자리에 잘림
    assert edge.elements[0].risk_tier == "weak" and edge.info_items == []
    assert edge.scores["location"].score == 0.0 and edge.elements[0].action == "keep"
    inner = analyze([sticker([400, 300, 520, 420])], CFG, image_size=size)
    assert inner.elements[0].risk_tier == "inferred"
    assert [(i.type, i.value) for i in inner.info_items] == [("name", "inferred:1")]   # 주소 가정 없음
    assert inner.scores["location"].score == 0.0 and inner.scores["identity"].score > 0


def test_inferred_det_conf_and_area_conditions():
    size = (1000, 800)
    assert risk_tier(sticker([400, 300, 520, 420], det=0.35), CFG, size) == "weak"      # 확신도 0.40 미만
    assert risk_tier(sticker([400, 300, 425, 325]), CFG, size) == "weak"                # 625px² < 0.1% (800px²)
    assert risk_tier(sticker([400, 300, 430, 330]), CFG, size) == "inferred"            # 900px²
    assert risk_tier(sticker([0, 300, 80, 420]), CFG, None) == "inferred"               # 사진 크기 모르면 가장자리 조건 생략


def test_rescore_uses_stored_tier():
    a = analyze([sticker([0, 300, 80, 420])], CFG, image_size=(1000, 800))
    from pg.score import rescore
    assert rescore(a.elements, CFG) == {"location": 0.0, "identity": 0.0}               # 저장된 weak 그대로


# ---------------- 거울 글자 (E) ----------------

def mirror_photo(tmp_path):
    img = np.full((300, 400, 3), 255, np.uint8)
    img[100:130, 300:330] = (255, 0, 0)
    img[100:130, 330:360] = (0, 0, 255)
    p = tmp_path / "w.jpg"
    Image.fromarray(img).save(p, quality=95)
    return p


@pytest.mark.parametrize("flipped_text, accepted", [("ㅁl0 ㅣ1", False), ("가짜로 12", True), ("AB 가", False)])
def test_mirror_needs_hangul_or_pattern(tmp_path, flipped_text, accepted):
    p = mirror_photo(tmp_path)
    e = Element(1, "shop_sign", "grounding_dino", [300, 100, 360, 130], 0.6, clip_agree=True)
    poly = [[10, 5], [50, 5], [50, 25], [10, 25]]

    def engine(crops):
        out = []
        for c in crops:
            h, w = c.shape[:2]
            blue_left = c[h // 2, w // 4, 2] > 200 and c[h // 2, w // 4, 0] < 100
            out.append([(poly, flipped_text, 0.95)] if blue_left else [(poly, "A", 0.9)])
        return out

    OcrStage(engine)(p, [e], CFG)
    assert e.ocr_mirrored is accepted
    assert e.ocr_text == (flipped_text if accepted else "A")


# ---------------- 직접 고른 영역 (A) ----------------

def test_demo_stage_tiers(sess):
    tiers = {i: c["tier"] for i, c in sess.choices.items()}
    # 4: 가장자리 스티커, 6: 글자 줄이 있는 간판 (가짜 데모에 추가)
    assert tiers == {1: "inferred", 2: "confirmed", 3: "weak", 4: "weak", 5: "confirmed", 6: "confirmed"}


def test_add_manual_from_fractions_and_remove(sess):
    W, H = sess.work_size
    mid = L.add_manual_frac(sess, 0.45, 0.3, 0.25, 0.1, CFG)                   # 거꾸로 끌어도 정렬 (사진의 4%)
    m = next(x for x in sess.manual if x.id == mid)
    assert m.bbox == [0.25 * W, 0.1 * H, 0.45 * W, 0.3 * H] and m.source == "manual" and m.cls == "manual_region"
    assert sess.actions[mid] == "replace" and sess.choices[mid]["allowed"] == ["replace", "erase", "blur"]
    assert mid > max(e.id for e in sess.elements) and sess.manual_names[mid] == "직접 1"
    assert L.add_manual_frac(sess, 0.5, 0.5, 0.501, 0.501, CFG) is None       # 너무 작음
    assert not L.set_action(sess, mid, "keep")                                  # 유지 대신 삭제
    saved = json.loads((sess.dir / "actions.json").read_text(encoding="utf-8"))
    assert str(mid) not in saved                                                # actions.json은 2단계 요소만 (CLI 형식)
    man = json.loads((sess.dir / "manual.json").read_text(encoding="utf-8"))
    assert man["regions"][0]["name"] == "직접 1"
    assert L.remove_manual(sess, mid) and not sess.manual and mid not in sess.actions


def test_manual_cover_counts_as_processed(sess):
    for k in sess.actions:
        sess.actions[k] = "keep"
    base = L.expected_scores(sess, CFG)
    rc = next(e for e in sess.elements if e.id == 2).bbox                       # 영수증 상자 전체를 덮는 영역
    mid = L.add_manual(sess, [rc[0] - 5, rc[1] - 5, rc[2] + 5, rc[3] + 5], CFG)
    assert L.manual_cover(sess, CFG) == {2: [mid]}
    assert L.expected_scores(sess, CFG)["location"] < base["location"]
    L.set_action(sess, mid, "blur")
    assert L.manual_cover(sess, CFG) == {2: [mid]}
    half = L.add_manual(sess, [rc[0], rc[1], (rc[0] + rc[2]) / 2 - 20, rc[3]], CFG)   # 절반 미만
    L.remove_manual(sess, mid)
    assert 2 not in L.manual_cover(sess, CFG) and half in sess.manual_names
    assert "이 안의 요소" not in L.manual_rows(sess, CFG)[0]["detail"]


def test_two_click_and_cancel(sess):
    assert L.click_frac(sess, 0.1, 0.1, CFG, two_click=True).startswith("시작점")
    assert sess.pending is not None
    L.cancel_pending(sess)                                                        # 두 번째 클릭 전 취소
    assert sess.pending is None and not sess.manual
    L.click_frac(sess, 0.6, 0.6, CFG, two_click=True)
    msg = L.click_frac(sess, 0.2, 0.3, CFG, two_click=True)
    W, H = sess.work_size
    assert msg == "직접 1 추가" and sess.manual[0].bbox == pytest.approx([0.2 * W, 0.3 * H, 0.6 * W, 0.6 * H], abs=0.2)


def test_click_toggles_element(sess):
    e = next(e for e in sess.elements if e.id == 2)
    W, H = sess.work_size
    fx, fy = (e.bbox[0] + 5) / W, (e.bbox[1] + 5) / H
    assert L.click_frac(sess, fx, fy, CFG) == "#2 → 유지"
    assert L.click_frac(sess, fx, fy, CFG) == "#2 → 지우기"


def test_session_hash_follows_edits(sess):
    """gradio는 State 해시로 변경 감지 → 영역 추가·처리 선택 변경이 카드 다시 그리기로 이어져야 한다."""
    from gradio.utils import deep_hash
    h0 = deep_hash(sess)
    mid = L.add_manual_frac(sess, 0.1, 0.1, 0.3, 0.3, CFG)
    h1 = deep_hash(sess)
    L.set_action(sess, 2, "blur")
    h2 = deep_hash(sess)
    L.set_prompt(sess, mid, "plain wall")
    assert len({h0, h1, h2, deep_hash(sess)}) == 4


def collecting_replace():
    def engine(image, mask, prompt, negative, seeds):
        engine.prompts.append(prompt)
        return [(gen_image(image.size, (180, 180, 180)), False) for _ in seeds]
    engine.prompts = []
    return engine


def test_preset_prompt_reaches_process(sess):
    for k in sess.actions:
        sess.actions[k] = "keep"
    mid = L.add_manual_frac(sess, 0.1, 0.5, 0.3, 0.7, CFG)
    assert L.set_preset(sess, mid, "빈 벽", CFG) == "plain painted wall, no text"
    rep = collecting_replace()
    L.run_process(sess, CFG, Engines(replace=rep), fast=True)
    assert rep.prompts and set(rep.prompts) == {"plain painted wall, no text"}
    rec = sess.last["records"][0]
    assert rec["prompt"] == "plain painted wall, no text" and rec["box"] is not None
    assert len(sess.last["zooms"]) == 1 and sess.last["zooms"][0][1] == "직접 1 새로 생성"


def test_korean_prompt_warns_and_uses_default(sess):
    for k in sess.actions:
        sess.actions[k] = "keep"
    mid = L.add_manual_frac(sess, 0.1, 0.5, 0.3, 0.7, CFG)
    L.set_prompt(sess, mid, "하얀 벽")
    prompt, warn = L.prompt_for(sess, mid, CFG)
    assert prompt == "natural background, no text" and "영어" in warn
    assert L.manual_rows(sess, CFG)[0]["warning"] == warn
    rep = collecting_replace()
    L.run_process(sess, CFG, Engines(replace=rep), fast=True)
    assert set(rep.prompts) == {"natural background, no text"}
    L.set_prompt(sess, mid, "")
    assert L.prompt_for(sess, mid, CFG) == ("natural background, no text", "")


def test_canvas_html_has_no_raw_text(sess):
    html = L.canvas_html(sess, CFG)
    assert html.startswith('<div class="pg-wrap"><img class="pg-photo" src="data:image/jpeg;base64,')
    for s in ["가짜분식", "010-0000-0000", "OPEN"]:
        assert s not in html
    assert "pg-empty" in L.canvas_html(None, CFG)
    img = L.display_image(sess, CFG)
    assert max(img.size) <= CFG["ui"]["display_max_side"]


# ---------------- 비교 그림 (C) ----------------

def test_change_regions_zoom_and_compare_sheet(tmp_path):
    before = np.full((300, 400, 3), 120, np.uint8)
    after = before.copy()
    after[50:100, 60:160] = 200
    after[200:260, 300:380] = 30
    recs = [{"id": 2, "applied": "erase", "box": [60, 50, 160, 100]},
            {"id": 9, "applied": "replace", "box": [300, 200, 380, 260]},
            {"id": 3, "applied": "none", "box": None}]
    regs = changed_regions(recs, {9: "직접 1"})
    assert [(r["tag"], r["name"]) for r in regs] == [("#2", "#2"), ("M1", "직접 1")]
    pairs = zoom_pairs(before, after, regs)
    assert len(pairs) == 2 and all(img.height == 240 for img, _ in pairs)
    sheet = compare_sheet(before, after, regs, ("BEFORE", "AFTER"), width=800)
    assert sheet.width == 800 and sheet.height > 300 * 400 // 400 + 100          # 아래에 확대 줄이 붙음
    from pg.process.__main__ import draw_compare
    out = tmp_path / "c.png"
    draw_compare(before, after, {"location": 50.0, "identity": 10.0}, None, CFG, out, records=recs,
                 names={9: "직접 1"})
    with Image.open(out) as im:
        assert im.width == CFG["process"]["output"]["compare_width"]


# ---------------- 화면 구성 ----------------

def test_app_blocks_and_canvas_js():
    gr = pytest.importorskip("gradio")
    import pg.app as app
    assert "trigger('submit'" in app.canvas_js(6) and "trigger('click'" in app.canvas_js(6)
    assert ".pg-act label.selected" in app.CSS
    demo = load_demo()
    blocks = app.build_ui(CFG, L.Runner(CFG, stages=[demo.FakeStage()], engines=Engines()))
    assert isinstance(blocks, gr.Blocks)
