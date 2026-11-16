"""scripts/make_story.py 테스트. 합성 이미지 + 가짜 2·3단계 결과 폴더만 사용."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pg.config import load_config
from pg.mask import MaskStage
from pg.schema import Element
from pg.score import analyze

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
SECRETS = ["SECRET-SIGN", "망원로", "카페비밀", "010-9999", "REJECTED-TEXT", "01099990000", "9999"]


def load_story():
    spec = importlib.util.spec_from_file_location("make_story", ROOT / "scripts" / "make_story.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_stage2(root: Path) -> Path:
    d = root / "stage2" / "street"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    Image.fromarray(img).save(d / "street_work.jpg", quality=95)
    els = [
        Element(1, "shop_sign", "grounding_dino", [20, 20, 200, 80], 0.6, ocr_text="SECRET-SIGN 망원로 12",
                ocr_conf=0.95, text_polygons=[[[30, 30], [190, 30], [190, 60], [30, 60]]], clip_label="shop_sign",
                clip_agree=True),
        Element(2, "receipt", "grounding_dino", [220, 120, 330, 260], 0.55, ocr_text="카페비밀 010-9999-0000",
                ocr_conf=0.95, text_polygons=[[[230, 130], [320, 130], [320, 150], [230, 150]]]),
        Element(3, "face", "face", [340, 20, 390, 80], 0.95),
        Element(4, "qr_code", "qr", [40, 200, 100, 260], 1.0, qr_data="https://secret.example"),
        Element(5, "window_view", "scene", [0, 0, 400, 300], 0.7),
    ]
    MaskStage()(d / "street_work.jpg", els, CFG)          # masks/ 를 사진 폴더에 만듦 (2단계와 같은 방식)
    a = analyze(els, CFG, "street").to_dict()
    a["image"] = {"work_file": "street_work.jpg", "original_file": "street_original.jpg", "scale": 0.5,
                  "work_size": [400, 300], "original_size": [800, 600], "mask_space": "work"}
    a["run"] = {"reclassified": {"1": ["address_sign", "shop_sign"]}}
    (d / "analysis.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    (d / "elements.json").write_text(json.dumps({"elements": a["elements"]}, ensure_ascii=False), encoding="utf-8")
    (d / "rejected.json").write_text(json.dumps([{"id": 9, "class": "ticket", "bbox": [250, 30, 320, 90],
                                                  "det_conf": 0.45, "reason": "clip_other_no_info",
                                                  "ocr_text": "REJECTED-TEXT"}], ensure_ascii=False), encoding="utf-8")
    return d


def make_stage3(root: Path) -> Path:
    d = root / "stage3" / "street"
    d.mkdir(parents=True)
    Image.new("RGB", (800, 600), (120, 160, 200)).save(d / "safe.jpg")
    rep = {"actions": {"1": "erase", "2": "erase", "3": "replace", "4": "fake_qr", "5": "keep"},
           "kept": [5], "scores": {"before": {"location": 72.5, "identity": 66.0},
                                   "after": {"location": 3.2, "identity": 0.0}},
           "new_found": [{"class": "shop_sign", "bbox": [500, 400, 700, 480]}]}
    (d / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    return d


def digest(folder: Path):
    return {str(p.relative_to(folder)): hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def test_story_six_panels_and_no_private_text(tmp_path):
    ms = load_story()
    s2, s3 = make_stage2(tmp_path), make_stage3(tmp_path)
    before = digest(tmp_path / "stage2"), digest(tmp_path / "stage3")
    res = ms.make_story(s2, s3, tmp_path / "story" / "street.png", cfg=CFG)
    assert (digest(tmp_path / "stage2"), digest(tmp_path / "stage3")) == before     # 입력은 읽기만
    assert len(res["panels"]) == 6 and all(p.exists() for p in res["panels"])
    with Image.open(res["out"]) as im:
        assert im.width == 2400
    drawn = "\n".join(res["drawn"])
    for s in SECRETS:
        assert s not in drawn, s                                    # 원문·정보 값은 그리지 않음
    assert "address_sign->shop_sign" in drawn or "address_sign→shop_sign" in drawn   # CLIP 재분류 표시
    assert "#1" in drawn and "72.5" in drawn and "3.2" in drawn


def test_story_show_text_includes_raw(tmp_path):
    ms = load_story()
    res = ms.make_story(make_stage2(tmp_path), make_stage3(tmp_path), tmp_path / "o" / "s.png", show_text=True, cfg=CFG)
    drawn = "\n".join(res["drawn"])
    assert "SECRET-SIGN" in drawn and "카페비밀" in drawn


def test_story_without_stage3(tmp_path):
    ms = load_story()
    res = ms.make_story(make_stage2(tmp_path), None, tmp_path / "o" / "s.png", cfg=CFG)
    names = sorted(p.name for p in res["panels"])
    assert len(names) == 5 and names[0].startswith("s_1_") and names[-1].startswith("s_5_")
    assert res["out"].exists()
    assert any("stage-3" in s or "3단계" in s for s in res["drawn"])


def test_story_blur_faces(tmp_path):
    ms = load_story()
    s2 = make_stage2(tmp_path)
    a = ms.make_story(s2, None, tmp_path / "a" / "s.png", cfg=CFG)
    b = ms.make_story(s2, None, tmp_path / "b" / "s.png", blur_faces_all=True, cfg=CFG)
    pa = np.asarray(Image.open(a["panels"][0]), dtype=float)
    pb = np.asarray(Image.open(b["panels"][0]), dtype=float)
    assert np.abs(pa - pb).sum() > 0                                 # 원본 패널의 얼굴 자리가 달라짐


def test_story_refuses_output_inside_inputs(tmp_path):
    ms = load_story()
    s2 = make_stage2(tmp_path)
    with pytest.raises(SystemExit):
        ms.make_story(s2, None, s2 / "story.png", cfg=CFG)


def test_story_tiers_mirror_sensitive_lines(tmp_path):
    from pg.schema import TextLine
    ms = load_story()
    d = make_stage2(tmp_path)
    a = json.loads((d / "analysis.json").read_text(encoding="utf-8"))
    els = a["elements"]
    els[0]["risk_tier"], els[0]["ocr_mirrored"] = "inferred", True
    els[1]["text_lines"] = [{"polygon": [[230, 130], [320, 130], [320, 150], [230, 150]], "text": "010-9999-0000",
                             "conf": 0.95, "sensitive": True, "reason": "pattern:phone_full"}]
    els.append({**els[2], "id": 7, "class": "shop_sign", "source": "text_scan", "risk_tier": "weak",
                "bbox": [300, 200, 380, 260]})
    (d / "analysis.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    s3 = make_stage3(tmp_path)
    rep = json.loads((s3 / "report.json").read_text(encoding="utf-8"))
    rep["scores"]["after_known"] = {"location": 1.5, "identity": 0.0}
    (s3 / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    res = ms.make_story(d, s3, tmp_path / "o" / "s.png", cfg=CFG)
    drawn = "\n".join(res["drawn"])
    for s in SECRETS:
        assert s not in drawn, s
    assert ("inferred?" in drawn or "추정?" in drawn) and ("MIRROR" in drawn or "거울" in drawn)
    assert "sensitive lines 1" in drawn or "민감한 줄 1" in drawn
    assert "weak" in drawn or "약한 후보" in drawn
    assert "1.5" in drawn                                                   # 새로 발견 제외 점수
