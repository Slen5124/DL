"""발표용 가림·내보내기 테스트. 합성 이미지 + 가짜 예시만 (실제 사진·개인정보 없음)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pg.config import load_config
from pg.redact import apply_redaction, redact_boxes
from pg.schema import Element, TextLine
from pg.score import analyze

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
GRAY = np.array([128, 128, 128])
# 가짜 영수증 줄 (작업 사본 좌표, 줄 사이 20px)
LINES = {
    "store": ("카페가짜 본점", [60, 40, 260, 60], (200, 60, 60)),
    "addr": ("서울시 가짜구 가짜로 12", [60, 80, 300, 100], (60, 200, 60)),
    "shop_tel": ("TEL 02-123-4567", [60, 120, 260, 140], (60, 60, 200)),
    "name": ("고객명: 김가짜", [60, 160, 220, 180], (200, 200, 60)),
    "mobile": ("HP 010-1234-5678", [60, 200, 280, 220], (60, 200, 200)),
}
SECRETS = ["김가짜", "010-1234-5678", "01012345678", "02-123-4567", "카페가짜", "가짜로 12"]
PRIVATE_DIR_NAME = "김가짜_영수증"          # 원래 사진 이름 (파일 이름에 나오면 안 됨)


def _poly(b):
    x1, y1, x2, y2 = b
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def receipt(eid=1, cls="receipt"):
    lines = [TextLine(_poly(b), t, 0.95) for t, b, _ in LINES.values()]
    from pg.verify.lines import mark_sensitive
    e = Element(eid, cls, "grounding_dino", [40, 20, 340, 240], 0.7, ocr_text="\n".join(l.text for l in lines),
                ocr_conf=0.95, text_lines=lines, clip_label=cls, clip_agree=True)
    mark_sensitive(e, CFG)
    return e


def work_image() -> Image.Image:
    img = Image.new("RGB", (400, 300), (240, 240, 230))
    d = ImageDraw.Draw(img)
    for _, b, c in LINES.values():
        d.rectangle(b, fill=c)
    return img


def center(b, f=1.0):
    return int((b[1] + b[3]) / 2 * f), int((b[0] + b[2]) / 2 * f)


def is_gray(px):
    return np.abs(np.asarray(px, dtype=float) - GRAY).max() < 12


def gray_area(arr, b, f=1.0, top=0, left=0):
    """줄 상자 안 회색 비율 (가운데 "실제 정보 가림" 흰 글씨가 있으므로 한 점이 아니라 면적으로 본다)."""
    x1, y1, x2, y2 = [int(round(v * f)) for v in b]
    reg = np.asarray(arr)[top + y1 + 1:top + y2 - 1, left + x1 + 1:left + x2 - 1].astype(float)
    return float((np.abs(reg - GRAY).max(axis=2) < 14).mean())


def covered(boxes, b):
    cy, cx = center(b)
    return any(x[0] <= cx <= x[2] and x[1] <= cy <= x[3] for x in (r["box"] for r in boxes))


# ---------------- 가림 규칙 ----------------

def test_receipt_hides_name_and_mobile_only():
    boxes = redact_boxes([receipt()], CFG)
    assert covered(boxes, LINES["name"][1]) and covered(boxes, LINES["mobile"][1])
    for k in ("store", "addr", "shop_tel"):                         # 가게 이름·가게 주소·가게 전화는 남김
        assert not covered(boxes, LINES[k][1]), k
    blob = json.dumps(boxes, ensure_ascii=False)
    assert not any(s in blob for s in SECRETS)                      # 가림 기록에 원문 없음


def test_redaction_pixels_and_input_untouched():
    img = work_image()
    before = np.asarray(img).copy()
    out = np.asarray(apply_redaction(img, redact_boxes([receipt()], CFG), 1.0, CFG))
    assert np.array_equal(np.asarray(img), before)                 # 넘긴 그림은 그대로 (복사본에만)
    assert gray_area(out, LINES["name"][1]) > 0.6 and gray_area(out, LINES["mobile"][1]) > 0.6
    for k in ("store", "addr", "shop_tel"):
        assert tuple(out[center(LINES[k][1])]) == LINES[k][2], k
    # 원본 해상도(2배)에 맞춰 factor 2
    big = img.resize((800, 600), Image.NEAREST)
    out2 = np.asarray(apply_redaction(big, redact_boxes([receipt()], CFG), 2.0, CFG))
    assert gray_area(out2, LINES["name"][1], 2.0) > 0.6
    assert tuple(out2[center(LINES["shop_tel"][1], 2.0)]) == LINES["shop_tel"][2]


def test_public_classes_not_hidden_and_doc_address_hidden():
    sign = Element(2, "shop_sign", "grounding_dino", [10, 10, 200, 60], 0.7, ocr_text="가짜식당 010-1111-2222",
                   ocr_conf=0.9, text_lines=[TextLine(_poly([10, 10, 200, 60]), "가짜식당 010-1111-2222", 0.9)])
    plate = Element(3, "address_sign", "grounding_dino", [10, 70, 200, 120], 0.7, ocr_text="가짜로 12",
                    ocr_conf=0.9, text_lines=[TextLine(_poly([10, 70, 200, 120]), "가짜로 12", 0.9)])
    assert redact_boxes([sign, plate], CFG) == []                   # 간판·도로명주소판은 원래 공개
    parcel = Element(4, "parcel_mail", "grounding_dino", [10, 130, 300, 260], 0.7,
                     ocr_text="받는 분: 김가짜\n서울시 가짜구 가짜로 12\n부재시 문앞", ocr_conf=0.9,
                     text_lines=[TextLine(_poly([20, 140, 200, 160]), "받는 분: 김가짜", 0.9),
                                 TextLine(_poly([20, 180, 280, 200]), "서울시 가짜구 가짜로 12", 0.9),
                                 TextLine(_poly([20, 220, 200, 240]), "부재시 문앞", 0.9)])
    boxes = redact_boxes([parcel], CFG)
    assert covered(boxes, [20, 140, 200, 160]) and covered(boxes, [20, 180, 280, 200])
    assert not covered(boxes, [20, 220, 200, 240])
    assert {w for b in boxes for w in b["why"].split(",")} >= {"name", "address"}


def test_element_box_when_no_line_positions():
    e = Element(5, "parcel_mail", "grounding_dino", [50, 50, 150, 120], 0.7, ocr_text="받는 분: 김가짜", ocr_conf=0.9,
                clip_agree=True)                                    # 줄 기록 없음(예전 파일) → 요소 상자
    idc = Element(6, "id_document", "grounding_dino", [200, 50, 300, 120], 0.7, clip_agree=True)
    boxes = redact_boxes([e, idc], CFG)
    assert covered(boxes, [50, 50, 150, 120]) and covered(boxes, [200, 50, 300, 120])


def test_faces_only_with_option():
    f = Element(7, "face", "face", [10, 10, 60, 70], 0.95)
    assert redact_boxes([f], CFG) == []
    assert covered(redact_boxes([f], CFG, faces=True), [10, 10, 60, 70])


# ---------------- 내보내기 (2·3단계 결과 폴더) ----------------

def make_stage2(root: Path) -> Path:
    d = root / "stage2" / PRIVATE_DIR_NAME
    d.mkdir(parents=True)
    work = work_image()
    work.save(d / "photo_work.png")
    work.resize((800, 600), Image.NEAREST).save(d / f"{PRIVATE_DIR_NAME}_original.png")
    a = analyze([receipt()], CFG, PRIVATE_DIR_NAME, image_size=(400, 300)).to_dict()
    a["image"] = {"work_file": "photo_work.png", "original_file": f"{PRIVATE_DIR_NAME}_original.png", "scale": 0.5,
                  "work_size": [400, 300], "original_size": [800, 600]}
    (d / "analysis.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    return d


def safe_image() -> Image.Image:
    img = work_image().resize((800, 600), Image.NEAREST)
    ImageDraw.Draw(img).rectangle([120, 320, 560, 440], fill=(250, 250, 250))     # 이름·휴대폰 줄 지운 결과
    return img


def make_stage3(root: Path, ui: bool = False) -> Path:
    d = root / "stage3" / PRIVATE_DIR_NAME
    d.mkdir(parents=True)
    safe_image().save(d / "safe.jpg", quality=95)
    rec = [{"id": 1, "action": "erase", "applied": "erase", "box": [120, 320, 560, 440], "attempts": 1}]
    rep = {"actions": {"1": "erase"}, "kept": [], "elements": rec,
           "scores": {"before": {"location": 40.0, "identity": 70.0}, "after": {"location": 20.0, "identity": 0.0}},
           "new_found": []}
    (d / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    return d


def digest(folder: Path):
    return {str(p.relative_to(folder)): hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _check_bundle(files, out: Path, safe_path: Path, drawn):
    names = [p.name for p in files]
    assert all(n.startswith("photo_01") for n in names), names
    assert not any("김가짜" in str(p.relative_to(out)) or "영수증" in str(p.relative_to(out)) for p in files)
    for want in ("photo_01_side.png", "photo_01_before.jpg", "photo_01_after.jpg", "photo_01_zooms.png",
                 "photo_01_story.png"):
        assert (out / want).exists(), want
    assert (out / "photo_01_after.jpg").read_bytes() == safe_path.read_bytes()      # 처리 후는 그대로
    with Image.open(out / "photo_01_before.jpg") as im:
        b = np.asarray(im.convert("RGB"))
    assert gray_area(b, LINES["name"][1], 2.0) > 0.6 and gray_area(b, LINES["mobile"][1], 2.0) > 0.6
    assert np.abs(b[center(LINES["shop_tel"][1], 2.0)].astype(int) - LINES["shop_tel"][2]).max() < 20
    text = "\n".join(drawn)
    assert not any(s in text for s in SECRETS), text                                # 그림 문자열에 원문 없음


def test_export_pair_bundle(tmp_path):
    from pg.slides import export_photo, pair_source
    s2, s3 = make_stage2(tmp_path), make_stage3(tmp_path)
    before = digest(tmp_path / "stage2"), digest(tmp_path / "stage3")
    out = tmp_path / "slides"
    res = export_photo(pair_source(s2, s3), out, "photo_01", CFG)
    assert (digest(tmp_path / "stage2"), digest(tmp_path / "stage3")) == before    # 입력·시스템 결과 파일 그대로
    assert res["redacted"] >= 1
    _check_bundle(res["files"], out, s3 / "safe.jpg", res["drawn"] + res["titles"])
    # story 처리 전 패널(1번 원본)도 가림: 이름 줄 자리가 회색
    p1 = next(p for p in res["files"] if p.name.startswith("photo_01_story_1_"))
    with Image.open(p1) as im:
        assert (np.abs(np.asarray(im.convert("RGB"), dtype=int) - GRAY).max(axis=2) < 12).sum() > 50


def test_export_no_redact(tmp_path):
    from pg.slides import export_photo, pair_source
    s2, s3 = make_stage2(tmp_path), make_stage3(tmp_path)
    res = export_photo(pair_source(s2, s3), tmp_path / "o", "photo_01", CFG, redact=False, story=False)
    assert res["redacted"] == 0
    with Image.open(tmp_path / "o" / "photo_01_before.jpg") as im:
        b = np.asarray(im.convert("RGB")).astype(int)
    assert np.abs(b[center(LINES["name"][1], 2.0)] - LINES["name"][2]).max() < 20


def test_export_script_numbers_photos(tmp_path):
    spec = importlib.util.spec_from_file_location("export_slides", ROOT / "scripts" / "export_slides.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s2, s3 = make_stage2(tmp_path), make_stage3(tmp_path)
    out = tmp_path / "slides"
    res = mod.run(CFG, out, s2.parent, s3.parent, story=False)               # 여러 사진 폴더 모드 (이름으로 짝)
    assert [r["stem"] for r in res] == ["photo_01"]
    assert all("김가짜" not in p.name for p in out.rglob("*"))


# ---------------- compare.png / make_story 옵션 ----------------

def test_compare_png_before_redacted_after_untouched(tmp_path):
    from pg.process.__main__ import compare_redaction, draw_compare
    before = np.asarray(work_image().resize((800, 600), Image.NEAREST))
    after = np.asarray(safe_image())
    orig_after = after.copy()
    boxes = compare_redaction([receipt()], 0.5, CFG)
    draw_compare(before, after, {"location": 40, "identity": 70}, {"location": 20, "identity": 0}, CFG,
                 tmp_path / "compare.png", records=[], redact=boxes)
    assert np.array_equal(after, orig_after)
    with Image.open(tmp_path / "compare.png") as im:
        c = np.asarray(im.convert("RGB"))
    width = 1600
    f, head = (width // 2) / 800, max(40, width // 30)
    assert gray_area(c, LINES["name"][1], 2.0 * f, top=head) > 0.5              # 위쪽 처리 전 칸
    assert gray_area(c, LINES["shop_tel"][1], 2.0 * f, top=head) < 0.1
    cfg_off = {**CFG, "slides": {**CFG["slides"], "redact_before": False}}
    assert compare_redaction([receipt()], 0.5, cfg_off) is None


def test_make_story_redacts_by_default(tmp_path):
    from pg.slides import load_story_module
    ms = load_story_module()
    s2, s3 = make_stage2(tmp_path), make_stage3(tmp_path)
    on = ms.make_story(s2, s3, tmp_path / "a" / "s.png", cfg=CFG)
    off = ms.make_story(s2, s3, tmp_path / "b" / "s.png", cfg=CFG, redact=False)
    assert on["redacted"] >= 1 and off["redacted"] == 0
    assert not any(s in "\n".join(on["drawn"]) for s in SECRETS)
    a6 = np.asarray(Image.open(on["panels"][5]))
    b6 = np.asarray(Image.open(off["panels"][5]))
    assert np.array_equal(a6, b6)                                              # 6번(처리 후)은 가림 없음


# ---------------- 4단계 세션 ----------------

def make_session(root: Path) -> Path:
    d = root / "ui_sessions" / "1123_130000"
    photo = d / "photo"
    photo.mkdir(parents=True)
    work_image().save(photo / "photo_work.jpg", quality=95)
    work_image().resize((800, 600), Image.NEAREST).save(photo / "photo_original.png")
    a = analyze([receipt()], CFG, "photo", image_size=(400, 300)).to_dict()
    a["image"] = {"work_file": "photo_work.jpg", "original_file": "photo_original.png", "scale": 0.5,
                  "work_size": [400, 300], "original_size": [800, 600]}
    (photo / "analysis.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    r1 = d / "round1"
    r1.mkdir()
    safe_image().save(r1 / "safe.jpg", quality=95)
    rec = [{"id": 1, "action": "erase", "applied": "erase", "box": [120, 320, 560, 440], "attempts": 1}]
    (r1 / "report.json").write_text(json.dumps({"round": 1, "before": {"location": 40.0, "identity": 70.0},
                                                "after": {"location": 20.0, "identity": 0.0}, "after_known": None,
                                                "new_found": [], "records": rec, "names": {}, "prompts": {},
                                                "actions": {"1": "erase"}}), encoding="utf-8")
    return d


def test_session_export_button_logic(tmp_path):
    from pg import ui_logic as L
    d = make_session(tmp_path)
    before = digest(d)
    sess = L.Session(dir=d, started=0.0, work_path=d / "photo" / "photo_work.jpg",
                     base_path=d / "photo" / "photo_original.png", scale=0.5, elements=[], choices={}, actions={},
                     info={}, scores={})
    msg = L.export_slides(sess, CFG, out_root=tmp_path / "slides")
    out = tmp_path / "slides" / d.name
    assert digest(d) == before                                                 # 세션 결과 파일 그대로
    files = sorted(p for p in out.rglob("*") if p.is_file())
    _check_bundle(files, out, d / "round1" / "safe.jpg", [msg])
    assert "가린 곳" in msg and str(out) in msg


def test_session_without_processing_is_clear_error(tmp_path):
    import pytest
    from pg.slides import session_source
    d = make_session(tmp_path)
    (d / "round1" / "safe.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        session_source(d)


# ---------------- 번호판 ----------------

def plate(eid, text, tier, bbox=(100, 200, 220, 240), mask=""):
    return Element(eid, "license_plate", "grounding_dino", list(bbox), 0.6, ocr_text=text, ocr_conf=0.9,
                   clip_label="license_plate", clip_agree=True, risk_tier=tier, mask=mask)


def test_confirmed_and_inferred_plates_hidden_weak_not():
    conf = plate(1, "12가3456", "confirmed")
    inf = plate(2, "4=4068-", "inferred", bbox=(250, 200, 370, 240))
    weak = plate(3, "", "weak", bbox=(10, 10, 60, 30))
    boxes = redact_boxes([conf, inf, weak], CFG)
    assert covered(boxes, conf.bbox) and covered(boxes, inf.bbox) and not covered(boxes, weak.bbox)
    assert {b["why"] for b in boxes} == {"vehicle_plate"}
    assert not any("3456" in json.dumps(b, ensure_ascii=False) for b in boxes)    # 원문 없음
    # 등급이 비어 있는 예전 파일: 읽혀서 정보가 나오면 확정 → 가림
    assert covered(redact_boxes([plate(4, "12가3456", "")], CFG), [100, 200, 220, 240])


def test_plate_uses_sam_outline_box(tmp_path):
    (tmp_path / "masks").mkdir()
    Image.new("L", (400, 300), 0).save(tmp_path / "masks" / "01_license_plate.png")
    m = Image.new("L", (400, 300), 0)
    ImageDraw.Draw(m).rectangle([120, 210, 199, 229], fill=255)                 # 판은 상자보다 작음
    m.save(tmp_path / "masks" / "01_license_plate_outline.png")
    e = plate(1, "12가3456", "confirmed", mask="masks/01_license_plate.png")
    pad = CFG["slides"]["pad_px"]
    (b,) = redact_boxes([e], CFG, base_dir=tmp_path)
    assert b["box"] == [120 - pad, 210 - pad, 200 + pad, 230 + pad]
    (b2,) = redact_boxes([e], CFG)                                               # 폴더를 모르면 요소 상자
    assert b2["box"] == [100 - pad, 200 - pad, 220 + pad, 240 + pad]


def test_signs_and_unit_plates_stay_public():
    els = [Element(5, cls, "grounding_dino", [10, 10, 200, 60], 0.7, ocr_text=t, ocr_conf=0.9, clip_agree=True,
                   risk_tier="confirmed", text_lines=[TextLine(_poly([10, 10, 200, 60]), t, 0.9)])
           for cls, t in (("shop_sign", "가짜식당 010-1111-2222"), ("address_sign", "가짜로 12"),
                          ("apt_unit", "101동 1203호"))]
    assert redact_boxes(els, CFG) == []
