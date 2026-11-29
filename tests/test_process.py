"""3단계(처리) 테스트. 합성 이미지 + 가짜 엔진만 사용 (모델·실제 사진 없음)."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fake_gen import gen_image  # 진짜 생성처럼 옅은 무늬 (완전 단색은 '생성 실패'로 탈락)
from pg.config import load_config
from pg.process.core import Engines, resolve_actions, run_with_qa
from pg.process.masks import Patch, composite, context_box, mask_box, original_mask
from pg.process.ops import (blur_patch, fake_qr_patch, find_qr_corners, make_qr_image, replace_candidates)
from pg.process.qa import RegionCheck, check_lines, choose_candidate
from pg.schema import Element, TextLine
from pg.score import analyze

cv2 = pytest.importorskip("cv2")
CFG = load_config()


def gradient(w=400, h=300):
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None, None]
    return np.concatenate([np.broadcast_to(x, (h, w, 1)), np.broadcast_to(y, (h, w, 1)),
                           np.full((h, w, 1), 128, np.float32)], axis=2).astype(np.uint8)


def el(i, cls, bbox, **kw):
    return Element(id=i, cls=cls, source="grounding_dino", bbox=bbox, det_conf=0.9, **kw)


def solid_replace(color=(255, 0, 0), flagged=False):
    def engine(image, mask, prompt, negative, seeds):
        return [(gen_image(image.size, color), flagged) for _ in seeds]
    return engine


def gray_erase(rgb, mask):
    out = rgb.copy()
    out[mask] = 90
    return out


def reanalyzer_from(elements_fn):
    """가짜 재분석: elements_fn(round)가 돌려준 요소(원본 좌표, scale 1)로 점수 계산."""
    calls = []

    def run(img, workdir):
        calls.append(img.copy())
        return analyze(elements_fn(len(calls)), CFG), 1.0
    run.calls = calls
    return run


# ---------------- 마스크 크기 변환 ----------------

def test_original_mask_scales_coords_and_dilation():
    # 작업 사본 bbox [10,10,30,20], scale 0.5 → 원본 [20,20,60,40], dilate(bbox) 4 → 원본 8픽셀
    m, mtype = original_mask(el(1, "receipt", [10, 10, 30, 20]), (200, 100), 0.5, CFG)
    assert mtype == "bbox" and mask_box(m) == (12, 12, 69, 49)
    # 문서류인데 줄 기록(text_lines)이 없는 예전 파일 → 글자 다각형 (간판은 이제 판 통째로라 ticket으로 확인)
    poly = el(2, "ticket", [0, 0, 50, 30], text_polygons=[[[10, 10], [40, 10], [40, 20], [10, 20]]])
    m, mtype = original_mask(poly, (200, 100), 0.5, CFG)
    assert mtype == "text" and m[30, 50] and not m[5, 5]          # 글자 다각형 (원본 20~80, 20~40)
    m, mtype = original_mask(Element(3, "face", "face", [50, 10, 90, 50], 0.9), (200, 120), 0.5, CFG)
    assert mtype == "ellipse" and m[60, 140] and not m[21, 101]


def test_context_box_square_and_inside():
    b = context_box((10, 10, 50, 30), 400, 300, 0.5, 128, square=True)
    assert b[2] - b[0] == b[3] - b[1] == 128 and b[0] == 0 and b[1] == 0     # 가장자리면 안쪽으로 밀기
    b = context_box((100, 100, 300, 140), 400, 300, 0.5, 128, square=True)
    assert b[2] - b[0] == b[3] - b[1] and 0 <= b[0] and b[2] <= 400 and b[3] <= 300


# ---------------- 블러 ----------------

@pytest.mark.parametrize("mode", ["gaussian", "mosaic"])
def test_blur_changes_only_near_mask(mode):
    img = gradient()
    img[100:140, 100:200] = np.random.default_rng(0).integers(0, 255, (40, 100, 3), dtype=np.uint8)
    cfg = copy.deepcopy(CFG)
    cfg["process"]["blur"]["mode"] = mode
    m = np.zeros(img.shape[:2], bool)
    m[100:140, 100:200] = True
    out = composite(img, blur_patch(img, m, cfg))
    assert np.abs(out[100:140, 100:200].astype(int) - img[100:140, 100:200]).mean() > 10
    assert (out[0:20, 0:20] == img[0:20, 0:20]).all()


# ---------------- 교체: 잘라 붙이기 좌표 ----------------

def test_replace_crop_paste_roundtrip():
    img = gradient()
    m, _ = original_mask(el(1, "shop_sign", [50, 50, 90, 70]), (400, 300), 0.5, CFG)   # 원본 [100,100,180,140]
    seen = {}

    def engine(image, mask, prompt, negative, seeds):
        seen.update(size=image.size, mask=mask.size, prompt=prompt, negative=negative, seeds=list(seeds))
        return [(Image.new("RGB", image.size, (255, 0, 0)), False) for _ in seeds]   # 검사 없이 붙이기만 확인

    cands, crop_size = replace_candidates(img, m, "shop_sign", engine, CFG, [1, 2, 3])
    assert seen["size"] == seen["mask"] == (512, 512) and "signboard" in seen["prompt"]
    assert "text" in seen["negative"] and len(cands) == 3
    p = cands[0].patch
    assert crop_size == [p.box[2] - p.box[0], p.box[3] - p.box[1]] and crop_size[0] == crop_size[1]
    out = composite(img, p)
    assert tuple(out[120, 140]) == (255, 0, 0)                    # 마스크 안 → 새 내용
    assert (out[0:50, 0:50] == img[0:50, 0:50]).all()             # 잘라낸 영역 밖 → 그대로
    x0, y0 = p.box[:2]
    assert (out[y0:y0 + 3, x0:x0 + 3] == img[y0:y0 + 3, x0:x0 + 3]).all()   # 잘라낸 영역 안이지만 마스크 밖


# ---------------- 가짜 QR 원근 변환 ----------------

def qr_scene():
    img = np.full((400, 400, 3), 200, np.uint8)
    qr = make_qr_image("SECRET-TEST-0000")
    qh, qw = qr.shape[:2]
    quad = np.array([[120, 100], [262, 118], [252, 262], [108, 244]], np.float32)
    M = cv2.getPerspectiveTransform(np.array([[0, 0], [qw, 0], [qw, qh], [0, qh]], np.float32), quad)
    warped = cv2.warpPerspective(qr, M, (400, 400), borderValue=(200, 200, 200))
    a = cv2.warpPerspective(np.ones((qh, qw), np.float32), M, (400, 400)) > 0.5
    img[a] = warped[a]
    # 흰 여백 (실제 QR처럼)
    return img, quad


def test_fake_qr_perspective_replaces_code():
    img, quad = qr_scene()
    box = (int(quad[:, 0].min()), int(quad[:, 1].min()), int(quad[:, 0].max()) + 1, int(quad[:, 1].max()) + 1)
    pad = np.full((440, 440, 3), 255, np.uint8)                  # 흰 여백이 있어야 검출됨
    pad[20:420, 20:420] = img
    img, box = pad, (box[0] + 20, box[1] + 20, box[2] + 20, box[3] + 20)
    corners = find_qr_corners(img, box)
    assert corners is not None and np.abs(corners - (quad + 20)).max() < 8
    patch, why = fake_qr_patch(img, box, CFG, find_qr_corners, make_qr_image)
    assert why == "ok"
    out = composite(img, patch)
    data, _, _ = cv2.QRCodeDetector().detectAndDecode(np.ascontiguousarray(out[:, :, ::-1]))
    assert data == CFG["process"]["fake_qr"]["text"]
    assert (out[0:60, 0:60] == img[0:60, 0:60]).all()


def test_fake_qr_without_corners_falls_back_to_erase():
    img = gradient()
    e = Element(1, "qr_code", "qr", [100, 100, 160, 160], 1.0, qr_data="x")
    # 블러 앞에 LaMa 지우기 단계가 생김 (예전: 바로 블러)
    res = run_with_qa(img, [e], {1: "fake_qr"}, 1.0, CFG, Engines(erase=gray_erase, corners=lambda img, box: None))
    r = res.records[0]
    assert r["applied"] == "erase" and r["steps"][0]["reason"] == "QR 꼭짓점을 찾지 못함"
    assert not r["blur_fallback"]
    # 지우기 엔진도 없으면 그때 블러 (사유 기록)
    r = run_with_qa(img, [e], {1: "fake_qr"}, 1.0, CFG, Engines(corners=lambda img, box: None)).records[0]
    assert r["applied"] == "blur" and r["steps"][1]["reason"] == "지우기 엔진 없음" and r["blur_fallback"]


# ---------------- 품질 검사 ----------------

def test_region_ocr_check():
    m = np.zeros((100, 200), bool)
    m[20:60, 20:120] = True
    inside = ([[30, 25], [100, 25], [100, 50], [30, 50]], "AB12", 0.9)
    outside = ([[130, 70], [190, 70], [190, 95], [130, 95]], "원래글자", 0.95)
    weak = ([[30, 25], [100, 25], [100, 50], [30, 50]], "AB12", 0.3)
    one = ([[30, 25], [100, 25], [100, 50], [30, 50]], "A", 0.95)
    assert check_lines([inside], m, CFG).fail
    assert not check_lines([outside], m, CFG).fail                 # 마스크 밖은 무시
    chk = check_lines([weak], m, CFG)
    assert not chk.fail and chk.residual == pytest.approx(0.3)     # 확신도 미달 → 통과, 잔여 기록
    assert not check_lines([one], m, CFG).fail                     # 1글자


def test_choose_candidate_rule():
    ok = RegionCheck(False, 0.2)
    ok_low = RegionCheck(False, 0.05)
    bad = RegionCheck(True, 0.9)
    scored = [("a", bad, 0.1, False), ("b", ok, 5.0, False), ("c", ok_low, 5.0, False), ("d", ok, 1.0, True)]
    assert choose_candidate(scored) == 2                           # 탈락·검은 것 제외 → 이음새 같으면 잔여 낮은 것
    assert choose_candidate([("a", bad, 0.1, False), ("b", ok, 0.1, True)]) is None


# ---------------- 재시도 사다리 ----------------

def test_replace_ladder_with_recapture():
    img = gradient()
    e = el(1, "shop_sign", [100, 100, 180, 140])
    # 처리한 자리에서 주소가 계속 다시 잡힘
    re = reanalyzer_from(lambda k: [el(9, "address_sign", [105, 105, 175, 135], ocr_text="망원로 12",
                                       ocr_conf=0.95, clip_agree=True)])
    eng = Engines(erase=gray_erase, replace=solid_replace(), reanalyze=re)
    res = run_with_qa(img, [e], {1: "replace"}, 1.0, CFG, eng)
    r = res.records[0]
    methods = [s["method"] for s in r["steps"]]
    # 블러 앞에 '더 넓게 LaMa' 단계 추가, 재분석 최대 4회 (예전: replace, replace, erase, blur / 4회)
    assert methods == ["replace", "replace", "erase", "erase", "blur"]
    assert r["steps"][0]["seeds"] != r["steps"][1]["seeds"]          # 다른 시드 묶음
    step = CFG["process"]["qa"]["dilate_step"]
    assert [s["dilate_extra"] for s in r["steps"][2:4]] == [step, 2 * step]   # 넓혀서 → 더 넓혀서 LaMa
    assert all("다시 잡힘" in s["reanalysis"] for s in r["steps"][:4])
    # 재분석 최대 5회(간판 사다리용)라 횟수 초과로 건너뛰지 않고 사다리를 끝까지 내려가 블러 (예전: 4회 초과 → 블러 대체 메모)
    assert r["applied"] == "blur" and r["blur_fallback"] and r["residual"]
    assert len(r["path"]) == 5 and "다시 잡힘" in r["path"][0]
    assert res.rounds == 5


def test_erase_ladder_widens_then_blurs():
    img = gradient()
    re = reanalyzer_from(lambda k: [el(9, "apt_unit", [105, 105, 175, 135], ocr_text="101동", ocr_conf=0.95)])
    eng = Engines(erase=gray_erase, replace=solid_replace(), reanalyze=re)
    res = run_with_qa(img, [el(1, "apt_unit", [100, 100, 180, 140])], {1: "erase"}, 1.0, CFG, eng)
    st = res.records[0]["steps"]
    step = CFG["process"]["qa"]["dilate_step"]
    # 블러 앞에 SD 교체 단계 추가 (예전: erase ×3 → blur)
    assert [s["method"] for s in st] == ["erase", "erase", "erase", "replace", "blur"]
    assert [s.get("dilate_extra") for s in st[:3]] == [0, step, 2 * step]


def test_passes_after_second_seed_batch():
    img = gradient()
    re = reanalyzer_from(lambda k: [el(9, "address_sign", [105, 105, 175, 135], ocr_text="망원로 12",
                                       ocr_conf=0.95)] if k == 1 else [])
    eng = Engines(erase=gray_erase, replace=solid_replace(), reanalyze=re)
    res = run_with_qa(img, [el(1, "shop_sign", [100, 100, 180, 140])], {1: "replace"}, 1.0, CFG, eng)
    r = res.records[0]
    assert r["applied"] == "replace" and r["attempts"] == 2 and res.rounds == 2
    assert r["steps"][1]["reanalysis"] == "통과"


def test_ocr_fail_and_black_move_down_within_round():
    img = gradient()
    # 모든 영역에서 글자가 다시 읽힘 → 교체 2묶음, 지우기 모두 탈락 → 블러 (재분석 없이 같은 회차 안에서)
    def always_text(crops):                    # 잘라낸 영역 가운데(=마스크 자리)에 글자 한 줄
        out = []
        for c in crops:
            h, w = c.shape[:2]
            x0, x1, y0, y1 = w * 0.35, w * 0.65, h * 0.4, h * 0.6
            out.append([([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "ABCD", 0.95)])
        return out
    eng = Engines(erase=gray_erase, replace=solid_replace(), ocr=always_text)
    res = run_with_qa(img, [el(1, "shop_sign", [100, 100, 180, 140])], {1: "replace"}, 1.0, CFG, eng)
    st = res.records[0]["steps"]
    # 교체 2묶음 → LaMa → 더 넓게 LaMa 모두 탈락 → 블러 (예전: 3번 탈락 후 블러)
    assert [s["result"] for s in st] == ["fail", "fail", "fail", "fail", "ok"] and st[-1]["method"] == "blur"
    assert "영역 OCR" in st[0]["reason"] and "영역 OCR" in st[3]["reason"]
    # 검은 후보(안전 필터) → 탈락
    eng = Engines(erase=gray_erase, replace=solid_replace((0, 0, 0), flagged=True))
    st = run_with_qa(img, [el(1, "shop_sign", [100, 100, 180, 140])], {1: "replace"}, 1.0, CFG, eng).records[0]["steps"]
    assert "검은 이미지 3" in st[0]["reason"] and st[2]["method"] == "erase" and st[2]["result"] == "ok"


# ---------------- 처리 선택 ----------------

def test_resolve_actions():
    els = [el(1, "shop_sign", [0, 0, 10, 10], action="replace"), Element(2, "face", "face", [0, 0, 5, 5], 0.9, action="blur"),
           el(3, "receipt", [0, 0, 5, 5], action="review"), el(4, "receipt", [0, 0, 5, 5], action="blur")]
    # 얼굴은 이제 replace가 허용 → 허용되지 않는 erase로 확인. 허용 안 되면 클래스 기본 처리(얼굴 replace, 영수증 erase)
    actions, notes = resolve_actions(els, {"1": "keep", "2": "erase", "4": "teleport"}, CFG)
    assert actions == {1: "keep", 2: "replace", 3: "keep", 4: "erase"}
    assert "허용되지 않음" in notes[2] and "review" in notes[3] and "허용되지 않음" in notes[4]


# ---------------- CLI 전체 (가짜 2단계 결과 폴더) ----------------

def make_photo_dir(root: Path, name: str):
    d = root / name
    d.mkdir(parents=True)
    orig = Image.fromarray(gradient(400, 300))
    orig.save(d / f"{name}_original.jpg", quality=95)
    orig.resize((200, 150)).save(d / f"{name}_work.jpg", quality=95)
    els = [el(1, "shop_sign", [50, 50, 90, 70], ocr_text="행복약국", ocr_conf=0.95),       # 작업 좌표 (scale 0.5)
           el(2, "receipt", [120, 80, 160, 120], ocr_text="카페소소 TEL 010-0000-0000", ocr_conf=0.95,
              text_lines=[TextLine([[122, 90], [158, 90], [158, 98], [122, 98]], "카페소소 TEL 010-0000-0000", 0.95,
                                   True, "pattern:phone_full")])]
    a = analyze(els, CFG, name).to_dict()
    a["image"] = {"original_file": f"{name}_original.jpg", "work_file": f"{name}_work.jpg", "scale": 0.5,
                  "work_size": [200, 150], "original_size": [400, 300], "mask_space": "work"}
    (d / "analysis.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    return d


def digest(folder: Path):
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_cli_run_outputs(tmp_path):
    from pg.process.__main__ import run
    stage2 = tmp_path / "stage2"
    d = make_photo_dir(stage2, "p1")
    make_photo_dir(stage2, "p2")
    (d / "actions.json").write_text(json.dumps({"1": "erase", "2": "keep"}), encoding="utf-8")
    before = digest(stage2)
    eng = Engines(erase=gray_erase, replace=solid_replace(), reanalyze=reanalyzer_from(lambda k: []),
                  erase_status="fake")
    out, log = tmp_path / "out", tmp_path / "run_log.txt"
    res = run(stage2, out, CFG, engines=eng, log_path=log)

    assert digest(stage2) == before                                     # 입력은 읽기만
    o = out / "p1"
    for f in ["safe.jpg", "compare.png", "report.json"]:
        assert (o / f).exists(), f
    with Image.open(o / "safe.jpg") as im:
        assert im.size == (400, 300) and len(im.getexif()) == 0          # 원본 해상도, 메타데이터 없음
    rep = json.loads((o / "report.json").read_text(encoding="utf-8"))
    assert rep["actions"] == {"1": "erase", "2": "keep"} and rep["kept"] == [2]   # actions.json 덮어쓰기
    r = rep["elements"][0]
    assert r["requested"] == "erase" and r["applied"] == "erase" and len(r["crop_size"]) == 2
    assert rep["scores"]["after"] == {"location": 0.0, "identity": 0.0}
    rep2 = json.loads((out / "p2" / "report.json").read_text(encoding="utf-8"))
    # 추천 처리 그대로: 간판 = SD 빈 간판(replace), 영수증 = 민감한 줄만 지우기(erase). 블러는 기본값에서 빠짐
    assert {(e["class"], e["applied"]) for e in rep2["elements"]} == {("shop_sign", "replace"), ("receipt", "erase")}
    assert (out / "p2" / "candidates").exists()
    lines = log.read_text(encoding="utf-8").splitlines()
    # 맨 끝에 '블러 대체 합계' 줄이 생기고, 사진 줄 맨 앞에 블러 대체 수 (예전: 3줄, "p1 | 처리")
    assert lines[0].startswith("== ") and "지우기 fake" in lines[0] and len(lines) == 4
    assert "p1 | ★블러 대체 0/1 | 처리" in lines[1] and "위치" in lines[1] and "→0.0" in lines[1] and "오류: -" in lines[1]
    assert lines[-1].startswith("== ★블러 대체 합계 0 / 처리 요소")
    assert res[0]["counts"] == {"erase": 1} and res[0]["blur_fallback"] == 0
    rep = json.loads((out / "p1" / "report.json").read_text(encoding="utf-8"))
    assert rep["blur_fallback"]["count"] == 0 and rep["blur_fallback"]["processed"] == 1
    # 사람이 읽는 설명: 처리 전·예상·처리 후(재분석)·새로 발견 제외, run_log에 바뀐 단계
    ex = rep["explain"]
    assert set(ex) == {"before", "expected", "after", "after_known"}
    assert ex["after"]["location"]["confirmed"]["level"] == "unknown"
    assert ex["expected"]["identity"]["confirmed"]["level"] <= ex["before"]["identity"]["confirmed"]["level"]
    assert "신원 " in lines[1] and "단계" in lines[1]


def test_cli_guards(tmp_path):
    from pg.process.__main__ import run
    stage2 = tmp_path / "stage2"
    make_photo_dir(stage2, "p1")
    make_photo_dir(stage2, "p2")
    eng = Engines(erase=gray_erase, replace=solid_replace())
    with pytest.raises(SystemExit):                                       # --actions 는 사진 하나일 때만
        run(stage2, tmp_path / "out", CFG, actions_file=tmp_path / "a.json", engines=eng, log_path=tmp_path / "l")
    with pytest.raises(SystemExit):                                       # 출력이 입력 폴더 안
        run(stage2, stage2 / "out", CFG, engines=eng, log_path=tmp_path / "l")
    # 사진 하나 + --actions
    (tmp_path / "a.json").write_text(json.dumps({"1": "blur"}), encoding="utf-8")
    run(stage2 / "p1", tmp_path / "out1", CFG, actions_file=tmp_path / "a.json", engines=eng, log_path=tmp_path / "l")
    rep = json.loads((tmp_path / "out1" / "p1" / "report.json").read_text(encoding="utf-8"))
    assert rep["actions"]["1"] == "blur" and rep["scores"]["after"] is None     # 재분석 없음


# ---------------- LaMa 해시 확인 → Telea 대체 ----------------

def test_lama_hash_mismatch_falls_back_to_telea(tmp_path):
    from pg.process.ops import make_erase_engine, telea_engine
    fake = tmp_path / "big-lama.pt"
    fake.write_bytes(b"not a real model")
    cfg = copy.deepcopy(CFG)
    cfg["process"]["erase"].update(model=str(fake), sha256=None, md5="0" * 32)
    eng, status = make_erase_engine(cfg)
    assert eng is telea_engine and "md5 불일치" in status
    cfg["process"]["erase"].update(model=str(tmp_path / "없음.pt"))
    assert "없음" in make_erase_engine(cfg)[1]
    good_md5 = hashlib.md5(b"not a real model").hexdigest()
    cfg["process"]["erase"].update(model=str(fake), md5=good_md5)
    assert make_erase_engine(cfg)[1].startswith("lama (md5 일치")
    good_sha = hashlib.sha256(b"not a real model").hexdigest()
    cfg["process"]["erase"].update(sha256="f" * 64)                    # sha256이 있으면 sha256 우선
    assert "sha256 불일치" in make_erase_engine(cfg)[1]
    cfg["process"]["erase"].update(sha256=good_sha)
    assert make_erase_engine(cfg)[1].startswith("lama (sha256 일치")


def test_telea_erase_fills_mask():
    from pg.process.ops import erase_patch, telea_engine
    img = gradient()
    img[110:130, 110:170] = 0                                            # 검은 글자 덩어리
    m = np.zeros(img.shape[:2], bool)
    m[105:135, 105:175] = True
    patch, crop_size = erase_patch(img, m, telea_engine, CFG)
    out = composite(img, patch)
    assert out[115:125, 120:160].mean() > 60 and len(crop_size) == 2
