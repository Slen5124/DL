"""바뀐 곳 확대·슬라이더·compare.png 좌표 일치 — 합성 사진만.

원본 1600×1200, 작업 사본 800×600 (scale 0.5). 처리 기록 box는 원본 좌표.
- 확대 그림: 처리 전·후를 같은 원본 좌표 상자로 자르고, 바뀐 곳 밖 픽셀은 전·후가 완전히 같아야 한다
- 슬라이더·compare.png: box를 표시 크기 배율로 바꾼 위치에 테두리
자동 요소(#), 직접 고른 영역(M), 새로 발견 이어서 처리(round 2, after_scale 0.5)까지.
"""
from __future__ import annotations

import copy
import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pg import ui_logic as L
from pg.config import load_config
from pg.process.compare import (changed_regions, compare_sheet, crop_box, display_pair, fit_factor, zoom_crops,
                                zoom_pairs)
from pg.process.core import Engines
from pg.schema import Element
from pg.score import analyze

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
MARGIN = 3          # 합성 가장자리 여유 (마스크 상자 밖으로 번지는 픽셀이 있으면 실패하도록 작게)


def _demo():
    spec = importlib.util.spec_from_file_location("ui_fake_demo", ROOT / "scripts" / "ui_fake_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _photo(tmp_path: Path) -> Path:
    """위치마다 색이 다른 합성 사진 (x 기울기·y 기울기·격자) → 다른 곳을 자르면 바로 드러남."""
    yy, xx = np.mgrid[0:1200, 0:1600]
    arr = np.stack([xx * 255 // 1600, yy * 255 // 1200, ((xx // 100 + yy // 100) % 2) * 160 + 40], -1)
    p = tmp_path / "up" / "x.png"
    p.parent.mkdir(parents=True)
    Image.fromarray(arr.astype(np.uint8)).save(p)
    return p


def _reanalyzer(cfg):
    """재분석 작업 사본 scale 0.5. 처음 한 번만 오른쪽 아래에 '새로 발견' 주소판 (작업 좌표)."""
    calls = []

    def run(img, workdir):
        calls.append(1)
        H, W = img.shape[:2]
        s = 0.5
        els = []
        if len(calls) == 1:
            els.append(Element(90, "address_sign", "grounding_dino", [W * s * 0.80, H * s * 0.86, W * s * 0.95,
                                                                     H * s * 0.95], 0.6,
                               ocr_text="가짜로 12", ocr_conf=0.95, clip_agree=True))
        return analyze(els, cfg, "reeval", scale=s, image_size=(round(W * s), round(H * s))), s
    return run


@pytest.fixture
def run(tmp_path, monkeypatch):
    """세션 + 처리 실행기. change_views에 들어간 (처리 전, 처리 후, 기록)을 잡아 둔다."""
    demo = _demo()
    cfg = copy.deepcopy(CFG)
    cfg["preprocess"]["work_max_side"] = 800
    sess = L.start_session(_photo(tmp_path), [demo.FakeStage()], cfg, root=tmp_path / "ui",
                           now=datetime(2026, 12, 2, 10, 0, 0))
    eng = Engines(erase=demo.fake_erase, replace=demo.fake_replace, reanalyze=_reanalyzer(cfg), erase_status="fake")
    seen = []
    real = L.change_views

    def spy(before, after, records, names, out, max_side=1400):
        seen.append({"before": before.copy(), "after": after.copy(), "records": records, "names": dict(names),
                     "slider": real(before, after, records, names, out, max_side)})
        return seen[-1]["slider"]
    monkeypatch.setattr(L, "change_views", spy)

    def go():
        base_path, scale = sess.base_path, sess.scale
        with Image.open(base_path) as im:
            base = np.asarray(im.convert("RGB")).copy()
        L.run_process(sess, cfg, eng)
        return seen[-1], base, scale
    return sess, cfg, go


def _check_zooms(call: dict, base: np.ndarray) -> list[dict]:
    before, after = call["before"], call["after"]
    assert before.shape == after.shape == base.shape                       # 같은 원본 해상도
    assert np.array_equal(before, base)                                    # 처리 전 = 이번 단위의 기준 사진
    regions = changed_regions(call["records"], call["names"])
    assert regions
    H, W = before.shape[:2]
    outside = np.ones((H, W), bool)
    for r in regions:
        x1, y1, x2, y2 = [int(round(v)) for v in r["box"]]
        outside[max(0, y1 - MARGIN):y2 + MARGIN, max(0, x1 - MARGIN):x2 + MARGIN] = False
    assert np.array_equal(before[outside], after[outside])                 # 바뀐 곳 밖은 전체가 그대로
    for cb, bc, ac, r in zoom_crops(before, after, regions):
        assert np.array_equal(bc, base[cb[1]:cb[3], cb[0]:cb[2]])          # 처리 전 조각 = 원본 같은 위치
        o = outside[cb[1]:cb[3], cb[0]:cb[2]]
        assert o.any() and np.array_equal(bc[o], ac[o])                    # 조각 안 바뀐 곳 밖도 완전히 같음
        x1, y1, x2, y2 = r["box"]
        assert cb[0] <= x1 and cb[1] <= y1 and cb[2] >= x2 and cb[3] >= y2   # 바뀐 곳이 조각 안에
    for pair, r in zoom_pairs(before, after, regions):                      # 화면에 나가는 그림: 왼쪽·오른쪽 반이 같은 곳
        cb = r["crop"]
        w = (pair.width - 6) // 2
        f = pair.height / (cb[3] - cb[1])
        a = np.asarray(pair).astype(int)
        left, right = a[:, :w], a[:, w + 6:w + 6 + w]
        keep = np.ones(left.shape[:2], bool)
        for rr in regions:                                                  # 바뀐 곳(조각 좌표) + 글자·테두리 자리 제외
            x1, y1, x2, y2 = [(v - o) * f for v, o in zip(rr["box"], (cb[0], cb[1], cb[0], cb[1]))]
            keep[max(0, int(y1) - 8):int(y2) + 8, max(0, int(x1) - 8):int(x2) + 8] = False
        keep[:40, :] = False
        keep[:, :6] = keep[:, -6:] = False
        keep[:6, :] = keep[-6:, :] = False
        assert keep.sum() > 500 and np.abs(left[keep] - right[keep]).mean() < 2.0
    return regions


def _check_slider(call: dict, cfg) -> None:
    before, after = call["before"], call["after"]
    regions = changed_regions(call["records"], call["names"])
    max_side = int(cfg["ui"]["display_max_side"])
    f = fit_factor(before, max_side)
    b, a, shown = display_pair(before, after, regions, f)
    H, W = before.shape[:2]
    assert a.size == b.size == (round(W * f), round(H * f))
    with Image.open(call["slider"][0][1]) as im:                               # 저장된 슬라이더 파일도 같은 크기
        assert im.size == a.size
    lw = max(3, a.width // 300)
    arr = np.asarray(a)
    for r, s in zip(regions, shown):
        assert s["box"] == pytest.approx([v * a.width / W for v in r["box"]])   # 원본 box × 표시 배율
        x = int(round(r["box"][0] * f)) - lw // 2 - 1                         # 왼쪽 테두리 선 위
        y = int(round((r["box"][1] + r["box"][3]) / 2 * f))
        assert tuple(arr[y, x]) == r["color"]
    sheet = compare_sheet(before, after, regions, ("b", "a"), width=1600)    # compare.png도 같은 변환
    half, head = 800, max(40, 1600 // 30)
    g = half / W
    sh = np.asarray(sheet).astype(int)
    for r in regions:
        x = half + int(round(r["box"][0] * g)) - max(3, half // 300) // 2 - 1
        y = head + int(round((r["box"][1] + r["box"][3]) / 2 * g))
        assert np.abs(sh[y, x] - np.array(r["color"])).max() <= 40


def test_round1_auto_and_manual_regions(run):
    sess, cfg, go = run
    assert sess.scale == 0.5 and tuple(sess.work_size) == (800, 600)
    mid = L.add_manual_frac(sess, 0.15, 0.55, 0.35, 0.75, cfg)            # 직접 고른 영역 (작업 좌표 120..280, 330..450)
    call, base, scale = go()
    regions = _check_zooms(call, base)
    tags = {r["tag"] for r in regions}
    assert "M1" in tags and {"#1", "#2"} <= tags
    rec = {r["id"]: r for r in call["records"]}
    mb = [v / scale for v in (0.15 * 800, 0.55 * 600, 0.35 * 800, 0.75 * 600)]   # 원본 좌표
    x1, y1, x2, y2 = rec[mid]["box"]
    assert x1 <= mb[0] + 2 and y1 <= mb[1] + 2 and x2 >= mb[2] - 2 and y2 >= mb[3] - 2     # 그린 곳 전체를 덮음
    assert x2 - x1 < (mb[2] - mb[0]) * 1.3                                  # 작업 좌표로 잘못 쓰면 절반 크기
    _check_slider(call, cfg)


def test_round2_new_found_and_manual(run):
    sess, cfg, go = run
    go()                                                                    # round 1 → 새로 발견 → round 2
    assert sess.round == 2 and sess.new_found_round and sess.scale == 0.5
    assert [e.id for e in sess.elements] == [90]
    sess.actions[90] = "erase"
    mid = L.add_manual_frac(sess, 0.05, 0.05, 0.25, 0.25, cfg)
    call, base, scale = go()
    with Image.open(sess.dir / "round1" / "safe.jpg") as im:
        assert im.size == (1600, 1200)
    regions = _check_zooms(call, base)                                     # 기준 사진 = round 1 결과
    rec = {r["id"]: r for r in call["records"]}
    x1, y1, x2, y2 = rec[90]["mask_box"]                                       # 마스크 상자 (box는 + 부드러운 가장자리)
    assert rec[90]["box"][0] <= x1 and rec[90]["box"][2] >= x2
    assert 1600 * 0.80 - 30 <= x1 <= 1600 * 0.80 + 5 and y2 >= 1200 * 0.95 - 5   # after_scale 0.5 → 원본 좌표
    assert rec[mid]["box"][2] >= 0.25 * 1600 - 2
    assert {r["tag"] for r in regions} >= {"#90", "M1"}
    _check_slider(call, cfg)


def test_crop_box_is_not_too_long_and_stays_inside():
    cb = crop_box([100, 500, 1500, 540], 1600, 1200)                       # 아주 가로로 긴 줄
    w, h = cb[2] - cb[0], cb[3] - cb[1]
    assert h >= w * 0.75 - 2 or w == 1600
    assert 0 <= cb[0] and cb[2] <= 1600 and 0 <= cb[1] and cb[3] <= 1200
    cb = crop_box([0, 0, 20, 200], 1600, 1200)                             # 모서리, 세로로 긴 상자
    assert cb[0] == 0 and cb[1] == 0 and (cb[2] - cb[0]) >= (cb[3] - cb[1]) * 0.75 - 2


def test_size_mismatch_is_refused():
    a = np.zeros((1200, 1600, 3), np.uint8)
    b = np.zeros((600, 800, 3), np.uint8)
    reg = [{"box": [10, 10, 50, 50], "tag": "#1", "color": (230, 50, 50)}]
    with pytest.raises(ValueError):
        zoom_crops(a, b, reg)
    with pytest.raises(ValueError):
        display_pair(a, b, reg, 0.5)


def test_gallery_shows_whole_pair():
    import pg.app as A
    demo = A.build_ui(CFG, L.Runner(CFG, stages=[], engines=Engines()))
    gal = [b for b in demo.blocks.values() if type(b).__name__ == "Gallery"]
    assert gal and gal[0].object_fit == "contain"                         # cover면 가운데만 잘려 전·후가 다른 곳처럼 보임
