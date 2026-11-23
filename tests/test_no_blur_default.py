"""블러는 기본 처리가 아님: 얼굴 면적 예외, 작은 얼굴 새로 생성, 알아볼 수 없는 얼굴, 사다리, 블러 대체 수.
합성 이미지·가짜 엔진만."""
from __future__ import annotations

import numpy as np
from PIL import Image

from fake_gen import gen_image  # 진짜 생성처럼 옅은 무늬 (완전 단색은 '생성 실패'로 탈락)
from pg import ui_logic as L
from pg.config import load_config
from pg.process.core import LADDERS, Engines, blur_fallback_summary, run_with_qa
from pg.schema import Element
from pg.score import analyze, default_action

CFG = load_config()


def gradient(w=400, h=300):
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None, None]
    return np.concatenate([np.broadcast_to(x, (h, w, 1)), np.broadcast_to(y, (h, w, 1)),
                           np.full((h, w, 1), 128, np.float32)], axis=2).astype(np.uint8)


class RecordingReplace:
    """넘어온 생성 입력(이미지 크기)을 기록하는 가짜 SD. fail=True면 전부 검은 후보(탈락)."""
    def __init__(self, fail=False):
        self.sizes, self.fail = [], fail

    def __call__(self, image, mask, prompt, negative, seeds):
        self.sizes.append(image.size)
        color = (0, 0, 0) if self.fail else (180, 150, 130)
        return [(gen_image(image.size, color), self.fail) for _ in seeds]


def gray_erase(rgb, mask):
    out = rgb.copy()
    out[mask] = 128
    return out


def face(eid, bbox, det=0.9):
    return Element(eid, "face", "face", bbox, det)


# ---------------- 1. 얼굴은 면적 상한 예외 ----------------

def test_large_face_still_replaced_without_warning(tmp_path):
    big = face(1, [0, 0, 300, 280])                                        # 사진의 70%
    a = analyze([big], CFG, "t", image_size=(400, 300))
    assert a.elements[0].action == "replace"
    assert "face" in CFG["actions"]["replace_area_exempt"]
    sess = L.Session(dir=tmp_path, started=0, work_path=tmp_path / "w.jpg", base_path=tmp_path / "w.jpg", scale=1.0,
                     elements=a.elements, choices=L._choices(a.elements, CFG), actions={1: "replace"}, info={},
                     scores={}, work_size=(400, 300))
    assert L.large_warning(sess, a.elements[0], CFG) == ""


# ---------------- 2. 작은 얼굴: 넉넉히 잘라 새로 생성 / 알아볼 수 없는 얼굴 ----------------

def test_30px_face_is_replaced_with_wide_crop():
    f = face(1, [200, 100, 230, 130])                                      # 원본 30px (scale 1)
    a = analyze([f], CFG, "t", scale=1.0, image_size=(400, 300))
    assert a.elements[0].risk_tier == "confirmed" and a.elements[0].action == "replace"
    rep = RecordingReplace()
    res = run_with_qa(gradient(), a.elements, {1: "replace"}, 1.0, CFG, Engines(erase=gray_erase, replace=rep))
    r = res.records[0]
    assert r["applied"] == "replace" and r["steps"][0]["context"] == 1.5     # 48px 미만 → 여유 1.5
    cw, ch = r["crop_size"]
    assert cw >= 4 * 30 and cw == ch                                       # 얼굴의 4배 이상 정사각형으로 잘라
    assert rep.sizes == [(512, 512)]                                       # 생성 크기로 키워서 (얼굴이 512 안에서 약 120px)


def test_face_context_shrinks_for_bigger_faces():
    from pg.process.core import face_context, replace_context
    assert face_context(30, CFG) > face_context(70, CFG) > face_context(200, CFG)
    assert replace_context("face", (0, 0, 30, 30), CFG, -1.0) == 1.5 * CFG["faces"]["wide_context_mult"]


def test_16px_face_is_unidentifiable():
    tiny = face(1, [10, 10, 26, 26])                                       # 원본 16px
    ok = face(2, [100, 100, 140, 140])                                     # 원본 40px
    a = analyze([tiny, ok], CFG, "t", scale=1.0, image_size=(400, 300))
    e = {x.id: x for x in a.elements}
    assert e[1].risk_tier == "weak" and e[1].action == "keep" and e[1].contribution["identity"] == 0.0
    assert e[2].risk_tier == "confirmed" and e[2].action == "replace"
    assert [i.sources for i in a.info_items if i.type == "face"] == [[2]]   # 정보는 40px 얼굴만
    # 작업 사본이 줄어든 사진: 작업 20px, scale 0.5 → 원본 40px → 알아볼 수 있음
    a2 = analyze([face(3, [0, 0, 20, 20])], CFG, "t", scale=0.5)
    assert a2.elements[0].risk_tier == "confirmed"
    only_tiny = analyze([face(4, [0, 0, 16, 16])], CFG, "t")
    assert only_tiny.scores["identity"].score == 0.0


def test_repeated_face_failure_blurs_last():
    rep = RecordingReplace(fail=True)
    res = run_with_qa(gradient(), [face(1, [200, 100, 230, 130])], {1: "replace"}, 1.0, CFG,
                      Engines(erase=gray_erase, replace=rep))
    r = res.records[0]
    assert [s["method"] for s in r["steps"]] == ["replace", "replace", "replace", "blur"]
    assert r["steps"][2]["crop_size"][0] > r["steps"][0]["crop_size"][0]   # 세 번째는 더 넓게
    assert r["applied"] == "blur" and r["blur_fallback"] is True
    assert "검은 이미지" in r["path"][0]


# ---------------- 3. 블러가 기본인 곳 없음, 사다리 순서 ----------------

def test_no_default_is_blur():
    acts = CFG["actions"]
    assert "blur" not in acts["default"].values() and "blur" not in acts["default_inferred"].values()
    assert all("blur" in v for v in acts["allowed"].values())              # 사용자 선택지에는 남김
    from pg.score import large_fallback
    assert large_fallback("face", CFG) == "replace" and large_fallback("shop_sign", CFG) == "erase"
    # 모든 클래스 × 등급 × 크기에서 기본 처리에 블러 없음
    for cls in list(acts["default"]):
        for kw in ({"ocr_text": "가짜로 12", "ocr_conf": 0.95, "clip_agree": True}, {"clip_agree": True}, {}):
            for box in ([10, 10, 60, 40], [0, 0, 390, 290], [100, 100, 105, 104]):
                e = Element(1, cls, "grounding_dino" if cls != "face" else "face", box, 0.9, **kw)
                analyze([e], CFG, "t", image_size=(400, 300))
                assert e.action != "blur", (cls, kw, box)
                assert default_action(e, CFG) != "blur"


def test_ladder_order():
    m = {k: [s[0] for s in v] for k, v in LADDERS.items()}
    assert m["replace"] == ["replace", "replace", "erase", "erase", "blur"]
    assert m["erase"] == ["erase", "erase", "erase", "replace", "blur"]
    assert m["replace_face"] == ["replace", "replace", "replace", "blur"]
    assert m["fake_qr"] == ["fake_qr", "erase", "blur"]
    for k, v in m.items():                                                 # 블러는 맨 끝에만 (사용자가 고른 블러 제외)
        if k != "blur":
            assert v.index("blur") == len(v) - 1
    assert CFG["process"]["qa"]["max_attempts"] >= max(len(v) - 1 for k, v in m.items() if k != "blur")


def test_blur_fallback_summary_and_screen_line(tmp_path):
    recs = [{"id": 1, "class": "shop_sign", "applied": "blur", "action": "replace", "requested": "replace",
             "blur_fallback": True, "path": ["1 replace: 후보 전부 탈락"]},
            {"id": 2, "class": "face", "applied": "blur", "action": "blur", "requested": "blur", "blur_fallback": False},
            {"id": 3, "class": "receipt", "applied": "erase", "action": "erase", "requested": "erase",
             "blur_fallback": False}]
    s = blur_fallback_summary(recs)
    assert s["count"] == 1 and s["processed"] == 3 and s["elements"][0]["id"] == 1   # 사용자가 고른 블러는 안 셈
    sess = L.Session(dir=tmp_path, started=0, work_path=tmp_path / "w.jpg", base_path=tmp_path / "w.jpg", scale=1.0,
                     elements=[], choices={}, actions={}, info={}, scores={})
    sess.last = {"before": {"location": 10.0, "identity": 0.0}, "after": None, "records": [], "blur_fallback": s}
    assert any(l.startswith("⚠ 블러로 대체된 곳 1개") for l in L.result_lines(sess))
