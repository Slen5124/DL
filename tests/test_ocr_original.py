"""원본 해상도로 다시 읽기 (합성 이미지 + 가짜 OCR): 작업 사본에선 안 읽히고 원본에선 읽히는 작은 글자."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pg.config import load_config
from pg.schema import Element
from pg.verify import ocr as O

CFG = load_config()
S = 4                                       # 원본 / 작업 사본
WORK = (400, 300)
STRIPES = (650, 450, 950, 650)              # 원본 좌표: 2px 줄무늬 (= 작은 글자). 작업 사본에선 회색으로 뭉개짐
BOX = [150, 100, 250, 180]                  # 작업 사본 좌표 송장 상자


def original_array() -> np.ndarray:
    a = np.full((WORK[1] * S, WORK[0] * S, 3), 200, np.uint8)
    x0, y0, x1, y1 = STRIPES
    for x in range(x0, x1):
        if (x // 2) % 2 == 0:
            a[y0:y1, x] = 20
    return a


def write_pair(tmp_path, rotate_exif: bool = False):
    """<이름>_original.jpg / <이름>_work.jpg. rotate_exif면 원본을 눕혀 저장하고 EXIF 회전(6)으로 바로 세움."""
    orig = Image.fromarray(original_array())
    work = orig.resize(WORK, Image.BOX)
    op = tmp_path / "photo_original.jpg"
    if rotate_exif:
        stored = orig.transpose(Image.ROTATE_90)                # 화면에서는 시계 방향 90°로 돌려야 바로 섬
        ex = Image.Exif()
        ex[0x0112] = 6
        stored.save(op, quality=100, exif=ex.tobytes())
    else:
        orig.save(op, quality=100)
    wp = tmp_path / "photo_work.jpg"
    work.save(wp, quality=100)
    return wp


def fake_engine(calls):
    """crop에 촘촘한 줄무늬가 있으면 그 영역에서 '운송장 6123-4567-8901'을 읽고, 없으면 엉터리 글자."""
    def run(crops):
        calls.append([c.shape for c in crops])
        out = []
        for c in crops:
            g = c.astype(np.float32).mean(axis=2)
            d = np.abs(np.diff(g, axis=1)) > 80
            if d.sum() > 200:
                ys, xs = np.nonzero(d)
                poly = [[float(xs.min()), float(ys.min())], [float(xs.max() + 1), float(ys.min())],
                        [float(xs.max() + 1), float(ys.max() + 1)], [float(xs.min()), float(ys.max() + 1)]]
                out.append([(poly, "운송장 6123-4567-8901", 0.95)])
            else:
                out.append([([[2, 2], [30, 2], [30, 12], [2, 12]], "S L", 0.62)])
        return out
    return run


def parcel():
    return Element(id=1, cls="parcel_mail", source="grounding_dino", bbox=list(BOX), det_conf=0.7,
                   clip_label="parcel_mail", clip_agree=True)


@pytest.mark.parametrize("rotate", [False, True])
def test_original_reread_finds_waybill_and_maps_back(tmp_path, rotate):
    wp = write_pair(tmp_path, rotate_exif=rotate)
    calls = []
    stage = O.OcrStage(engine=fake_engine(calls))
    e = parcel()
    stage(wp, [e], CFG)
    assert [p.type for p in e.patterns] == ["waybill"] and e.patterns[0].value == "612345678901"
    note = stage.extras["note"]
    assert "원본 다시 읽기 1개 (성공 1)" in note
    # 좌표는 작업 사본 기준 (원본 줄무늬 / 4, JPEG 가장자리 오차 2px)
    poly = e.text_lines[0].polygon
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    want = [v / S for v in STRIPES]
    assert min(xs) == pytest.approx(want[0], abs=2) and max(xs) == pytest.approx(want[2], abs=2)
    assert min(ys) == pytest.approx(want[1], abs=2) and max(ys) == pytest.approx(want[3], abs=2)
    assert e.text_lines[0].sensitive and e.text_lines[0].reason == "pattern:waybill"     # 민감한 줄


def test_no_new_pattern_keeps_old_result_and_runs_once(tmp_path):
    a = np.full((WORK[1] * S, WORK[0] * S, 3), 200, np.uint8)       # 줄무늬 없음 → 원본에서도 엉터리
    Image.fromarray(a).save(tmp_path / "photo_original.jpg", quality=100)
    Image.fromarray(a).resize(WORK).save(tmp_path / "photo_work.jpg", quality=100)
    calls = []
    stage = O.OcrStage(engine=fake_engine(calls))
    e = parcel()
    stage(tmp_path / "photo_work.jpg", [e], CFG)
    assert e.ocr_text == "S L" and not e.patterns
    assert "원본 다시 읽기 1개 (성공 0)" in stage.extras["note"]
    # 첫 읽기, 확대 다시 읽기, 원본 바로 + 원본 180° (뒤집기는 조건 밖). 원본은 요소당 방향마다 한 번
    assert len(calls) == 4


def test_targets_and_skips(tmp_path):
    from pg.schema import PatternHit
    sign = Element(id=2, cls="shop_sign", source="grounding_dino", bbox=list(BOX))
    card = Element(id=3, cls="payment_card", source="grounding_dino", bbox=list(BOX))
    rec = Element(id=4, cls="receipt", source="grounding_dino", bbox=list(BOX))
    done = Element(id=5, cls="parcel_mail", source="grounding_dino", bbox=list(BOX),
                   patterns=[PatternHit("waybill", "612345678901")])
    assert [e.id for e in O.original_targets([sign, card, rec, done, parcel()], CFG)] == [3, 4, 1]
    assert O.original_path_for(tmp_path / "x.jpg") is None                       # 작업 사본 이름이 아니면 안 함
    # 원본이 작업 사본보다 크지 않으면 하지 않음
    a = np.full((300, 400, 3), 200, np.uint8)
    Image.fromarray(a).save(tmp_path / "p_original.jpg")
    Image.fromarray(a).save(tmp_path / "p_work.jpg")
    calls = []
    stage = O.OcrStage(engine=fake_engine(calls))
    stage(tmp_path / "p_work.jpg", [parcel()], CFG)
    assert "원본 다시 읽기" not in stage.extras["note"]


def test_big_original_crop_is_capped_and_tiled(tmp_path):
    cfg = load_config()
    cfg["ocr"]["original_max_long_side"] = 1000
    orig = Image.fromarray(original_array())
    e = parcel()
    e.bbox = [10, 10, 390, 120]                                        # 넓은 송장 → 원본 crop 약 1700px
    jobs = O.original_jobs(e, WORK, orig, cfg)
    assert jobs and all(max(a.shape[:2]) <= cfg["ocr"]["max_long_side"] for _, a in jobs)
    j, a = jobs[0]
    # Job.f = 원본 배율 × 줄인 비율: crop 픽셀 → 작업 사본 좌표가 맞게
    assert j.to_work([[0, 0]])[0][0] == pytest.approx(j.x0) and j.f < S


def upside_down_original() -> np.ndarray:
    """거꾸로 붙은 송장: 바로 선 글자 = '검은 띠 위, 줄무늬 아래'. 원본에는 180° 돌아간 모양(줄무늬 위, 띠 아래)."""
    a = np.full((WORK[1] * S, WORK[0] * S, 3), 200, np.uint8)
    x0, y0, x1, y1 = STRIPES
    for x in range(x0, x1):
        if (x // 2) % 2 == 0:
            a[y0:y1, x] = 20
    a[y1 + 10:y1 + 40, x0:x1] = 0                       # 띠가 줄무늬 아래 = 거꾸로
    return a


def oriented_engine(calls):
    """줄무늬 위쪽에 검은 띠가 있을 때(바로 선 글자)만 운송장 번호를 읽음."""
    def run(crops):
        calls.append(len(crops))
        out = []
        for c in crops:
            g = c.astype(np.float32).mean(axis=2)
            d = np.abs(np.diff(g, axis=1)) > 80
            bar = (g < 10).mean(axis=1) > 0.3              # 띠가 있는 줄
            d &= ~bar[:, None]                             # 띠 양 끝 가장자리는 줄무늬로 치지 않음
            if d.sum() > 200 and bar.any():
                ys, xs = np.nonzero(d)
                if np.nonzero(bar)[0].mean() < ys.min():     # 띠가 줄무늬보다 위
                    poly = [[float(xs.min()), float(ys.min())], [float(xs.max() + 1), float(ys.min())],
                            [float(xs.max() + 1), float(ys.max() + 1)], [float(xs.min()), float(ys.max() + 1)]]
                    out.append([(poly, "운송장 6123-4567-8901", 0.95)])
                    continue
            out.append([([[2, 2], [30, 2], [30, 12], [2, 12]], "lo7 9", 0.6)])
        return out
    return run


def test_upside_down_label_read_at_180_and_mapped_back(tmp_path):
    orig = Image.fromarray(upside_down_original())
    orig.save(tmp_path / "photo_original.jpg", quality=100)
    orig.resize(WORK, Image.BOX).save(tmp_path / "photo_work.jpg", quality=100)
    calls = []
    stage = O.OcrStage(engine=oriented_engine(calls))
    e = parcel()
    e.bbox = [150, 100, 250, 180]
    stage(tmp_path / "photo_work.jpg", [e], CFG)
    assert [p.type for p in e.patterns] == ["waybill"]
    assert "원본 다시 읽기 1개 (성공 1, 180° 1)" in stage.extras["note"]
    poly = e.text_lines[0].polygon
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    want = [v / S for v in STRIPES]                       # 돌려 읽어도 좌표는 작업 사본의 원래 자리
    assert min(xs) == pytest.approx(want[0], abs=2) and max(xs) == pytest.approx(want[2], abs=2)
    assert min(ys) == pytest.approx(want[1], abs=2) and max(ys) == pytest.approx(want[3], abs=2)


def test_safe_number_is_phone_not_waybill():
    from pg.verify.patterns import find_patterns, find_waybill
    assert find_waybill("0508-7128-8222") == []
    hits = find_patterns("받는분 0508-7128-8222")
    assert [(h.type, h.value) for h in hits if h.type.startswith("phone")] == [("phone_full", "050871288222")]
    assert [h.value for h in find_waybill("4636-9212-4556")] == ["463692124556"]
