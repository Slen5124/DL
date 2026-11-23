"""1부 버그 수정: 처리 선택 Radio, text_scan 묶기·면적 제한, 교체 면적 안전장치 — 합성 사진·가짜 예시만."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from pg import ui_logic as L
from pg.config import load_config
from pg.detect.text_scan import TextScanStage, candidate_regions, group_boxes
from pg.schema import Element
from pg.score import analyze, default_action

CFG = load_config()
ROOT = Path(__file__).resolve().parents[1]
W, H = 2000, 1500


def rect(x0, y0, x1, y1, s=0.9):
    return ([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], s)


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


# ---------------- 1. Radio ----------------

def test_card_radio_is_interactive():
    """gr.render 안 Radio가 disabled로 그려져 눌러도 안 바뀌던 문제 (브라우저에서 확인한 원인)."""
    import pg.app as A
    rd = A._radio(["keep", "erase", "replace", "blur"], "erase", "k")
    assert rd.interactive is True
    src = (ROOT / "src" / "pg" / "app.py").read_text(encoding="utf-8")
    assert "lines=1, interactive=True" in src                              # 직접 영역 프롬프트 입력칸
    assert 'value=r["axis"], interactive=True' in src                      # 정답 표시 모드 종류 선택


# ---------------- 2a. text_scan 묶기 ----------------

def test_distant_lines_become_separate_candidates():
    # 계단처럼 떨어진 간판 글자 (예전 방식: 줄 높이만큼 넓혀 겹치면 이어져 한 묶음)
    chain = [[100 + k * 230, 100 + k * 120, 300 + k * 230, 140 + k * 120] for k in range(7)]
    assert len(group_boxes(chain, 1.0)) == 7
    # 큰 간판 옆 작은 글자 (높이 6배) → 따로
    assert len(group_boxes([[100, 100, 700, 220], [730, 180, 800, 200]], 1.0)) == 2
    # 같은 줄 가까운 글자·바로 아래 줄 → 한 묶음
    assert group_boxes([[0, 0, 100, 30], [120, 2, 220, 32], [0, 40, 150, 70]], 1.0) == [[0, 0, 220, 70]]


def test_group_area_is_limited():
    lines = [rect(200, 100 + k * 40, 1700, 130 + k * 40) for k in range(20)]   # 빽빽한 20줄 (사진의 39%)
    giant = [rect(100, 950, 1900, 1450)]                                      # 글자 상자 하나가 30%
    regions = candidate_regions(lines + giant, [], CFG, (W, H))
    lim = CFG["text_scan"]["max_group_area"] * W * H
    assert regions and all(area(r) <= lim for r in regions)
    assert len(regions) >= 8                                                  # 여러 개로 나뉨
    assert not any(r[1] >= 950 for r in regions)                              # 큰 글자 상자는 버림
    # 사진 크기를 모를 때(예전 호출)는 제한 없이 묶음
    assert len(candidate_regions(lines, [], CFG)) == 1


def test_text_scan_stage_never_adds_half_photo_candidate(tmp_path):
    p = tmp_path / "street.jpg"
    Image.new("RGB", (W, H), (20, 20, 30)).save(p)
    signs = [rect(x, y, x + 260, y + 50) for x in range(50, 1900, 320) for y in range(80, 1400, 180)]
    n = []

    def scorer(crops, texts):
        from pg.verify.clip_reclass import label_texts
        _, labels = label_texts(CFG)
        n.append(len(crops))
        return np.stack([np.array([6.0 if l == "shop_sign" else 0.0 for l in labels])] * len(crops))
    out = TextScanStage(lambda imgs: [signs], scorer)(p, [], CFG)
    new = [e for e in out if e.source == "text_scan"]
    assert len(new) > 1
    assert max(area(e.bbox) for e in new) / (W * H) < 0.10                  # 넓혀도(expand) 10% 아래


# ---------------- 2b. 교체 면적 안전장치 ----------------

def sign(eid, bbox, cls="shop_sign"):
    return Element(eid, cls, "grounding_dino", bbox, 0.7, ocr_text="가짜상회", ocr_conf=0.95, clip_agree=True,
                   clip_label=cls)


def test_large_element_defaults_to_erase():
    small = sign(1, [100, 100, 500, 300])                                     # 2.7%
    big = sign(2, [0, 300, 1600, 1200])                                       # 48%
    face = Element(3, "face", "face", [100, 100, 1100, 1300], 0.9)            # 40%, 지우기 없음 → 블러
    a = analyze([small, big, face], CFG, "t", image_size=(W, H))
    act = {e.id: e.action for e in a.elements}
    assert act == {1: "replace", 2: "erase", 3: "replace"}                 # 얼굴은 면적 상한 예외 (큰 얼굴도 새 얼굴)
    assert default_action(big, CFG) == "replace"                              # 사진 크기를 모르면 예전대로


def demo():
    spec = importlib.util.spec_from_file_location("ui_fake_demo", ROOT / "scripts" / "ui_fake_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_replace_on_large_area_warns(tmp_path):
    up = tmp_path / "up" / "x.jpg"
    up.parent.mkdir()
    Image.new("RGB", (400, 300), (90, 90, 90)).save(up)
    sess = L.start_session(up, [demo().FakeStage()], CFG, root=tmp_path / "ui", now=datetime(2026, 12, 2, 10, 0, 0))
    rows = {r["id"]: r for r in L.card_rows(sess, CFG)}
    assert rows[2]["large"] == ""                                             # 영수증 #2는 13.5%지만 기본 지우기
    assert L.set_action(sess, 2, "replace")
    rows = {r["id"]: r for r in L.card_rows(sess, CFG)}
    assert rows[2]["large"].startswith(L.LARGE_WARNING) and "14%" in rows[2]["large"]
    assert {r["id"]: r for r in L.card_rows(sess, CFG)}[1]["large"] == ""    # 작은 요소는 경고 없음
    big = L.add_manual_frac(sess, 0.1, 0.1, 0.6, 0.6, CFG)                   # 직접 영역 25% → 기본 지우기
    assert sess.actions[big] == "erase"
    assert L.manual_rows(sess, CFG)[0]["large"] == ""
    L.set_action(sess, big, "replace")                                        # 직접 교체 고르면 경고 (막지는 않음)
    assert L.manual_rows(sess, CFG)[0]["large"].startswith(L.LARGE_WARNING)
    small = L.add_manual_frac(sess, 0.7, 0.7, 0.8, 0.8, CFG)                 # 1% → 기본 새로 생성
    assert sess.actions[small] == "replace"
