"""5단계 학습·비교·설정 연결 (torch 없이: 순수 함수, 가짜 SD 엔진, 합성 이미지)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pg.config import load_config
from pg.lora import compare as C
from pg.lora import train as T
from pg.process import ops
from pg.schema import Element, TextLine
from pg.score import analyze


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# ---------------- 학습 순수 함수 ----------------

def test_save_steps_and_lr():
    assert T.save_steps(4000, 1000) == [1000, 2000, 3000, 4000]
    assert T.save_steps(50, 1000) == [50]
    assert T.save_steps(2500, 1000) == [1000, 2000, 2500]
    assert T.lr_factor(0, 100) == pytest.approx(0.01) and T.lr_factor(99, 100) == 1.0 and T.lr_factor(5000, 100) == 1.0


def test_lora_config_from_yaml(cfg):
    k = T.lora_config_kwargs(T.tcfg(cfg))
    assert k["r"] == 16 and k["lora_alpha"] == 16 and "to_out.0" in k["target_modules"]
    t = T.tcfg(cfg)
    assert t["batch"] == 8 and t["steps"] == 4000 and t["save_every"] == 1000 and t["lr"] == pytest.approx(1e-4)
    assert t["model"] == cfg["process"]["replace"]["model"]


def test_prompt_table():
    rows = [{"prompt": "a"}, {"prompt": "b"}, {"prompt": "a"}]
    assert T.prompt_table(rows) == (["a", "b"], [0, 1, 0])


def _write_pair(root: Path, kind="B"):
    for sub in ("images", "masks", "targets"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :32] = 255                                   # 왼쪽 흰색
    tgt = np.full((64, 64, 3), 128, np.uint8)
    m = np.zeros((64, 64), np.uint8)
    m[:, :16] = 255                                     # 왼쪽 띠 = 구멍
    Image.fromarray(img).save(root / "images/x.png")
    Image.fromarray(tgt).save(root / "targets/x.png")
    Image.fromarray(m, "L").save(root / "masks/x.png")
    return {"image": "images/x.png", "mask": "masks/x.png", "target": "targets/x.png" if kind == "B" else "images/x.png"}


def test_load_pair_masked_input_and_flip(tmp_path):
    row = _write_pair(tmp_path)
    tgt, masked, m = T.load_pair(row, tmp_path, 64, flip=False)
    assert tgt.shape == masked.shape == (3, 64, 64) and m.shape == (1, 64, 64)
    assert np.allclose(masked[:, :, :16], 0.0)                     # 구멍은 0 (회색)
    assert np.allclose(masked[:, :, 16:32], 1.0)                   # 구멍 밖 흰색 그대로
    assert np.allclose(tgt, 128 / 127.5 - 1, atol=1e-4)
    _, masked_f, m_f = T.load_pair(row, tmp_path, 64, flip=True)
    assert m_f[0, 0, -1] == 1 and m_f[0, 0, 0] == 0                # 마스크도 같이 뒤집힘
    assert np.allclose(masked_f[:, :, -16:], 0.0)
    assert T.load_pair(row, tmp_path, 32, flip=False)[0].shape == (3, 32, 32)


def test_grid_and_promote_final(tmp_path):
    ims = [[Image.new("RGB", (10, 10), c) for c in ("red", "green", "blue")] for _ in range(2)]
    g = T.grid(ims, ["a", "b", "c"], cell=64)
    assert g.size == (192, 28 + 128)
    sdir = tmp_path / "step_4000"
    sdir.mkdir()
    (sdir / "pytorch_lora_weights.safetensors").write_bytes(b"w")
    fin = T.promote_final(sdir, tmp_path / "final")
    assert (fin / "pytorch_lora_weights.safetensors").read_bytes() == b"w"
    assert (fin / "FROM.txt").read_text(encoding="utf-8").strip() == "step_4000"


# ---------------- 설정 연결: use_lora + lora_classes ----------------

def lora_cfg(cfg, tmp_path, use=True, path=True):
    c = copy.deepcopy(cfg)
    c["switches"]["use_lora"] = use
    d = tmp_path / "lora_final"
    if path:
        d.mkdir(exist_ok=True)
        (d / "pytorch_lora_weights.safetensors").write_bytes(b"w")
    c["process"]["replace"]["lora_path"] = str(d)
    return c, str(d)


def recording_sd(calls):
    def sd(model, image, mask, prompt, negative, seeds, steps, guidance, lora, scale, safety_checker=False):
        calls.append({"lora": lora, "scale": scale, "prompt": prompt})
        rng = np.random.default_rng(0)
        return [(Image.fromarray(rng.integers(0, 255, (image.size[1], image.size[0], 3), dtype=np.uint8)), False)
                for _ in seeds]
    return sd


def test_config_defaults_point_to_final(cfg):
    r = cfg["process"]["replace"]
    assert r["lora_path"] == "models/lora/korean_v1/final"
    assert "face" not in r["lora_classes"] and "shop_sign" in r["lora_classes"]
    assert cfg["switches"]["use_lora"] is False


def test_sign_uses_lora_face_uses_base(cfg, tmp_path):
    c, path = lora_cfg(cfg, tmp_path)
    assert ops.lora_for_class("shop_sign", c) == path
    assert ops.lora_for_class("receipt", c) == path
    assert ops.lora_for_class("manual_region", c) == path
    assert ops.lora_for_class("face", c) is None
    calls = []
    eng = ops.SdReplaceEngine(c, sd=recording_sd(calls))
    img = np.full((300, 300, 3), 120, np.uint8)
    m = np.zeros((300, 300), bool)
    m[100:160, 80:220] = True
    ops.replace_candidates(img, m, "shop_sign", eng, c, [1, 2])
    ops.replace_candidates(img, m, "face", eng, c, [1])
    assert calls[0]["lora"] == path and calls[0]["scale"] == pytest.approx(0.8)
    assert calls[1]["lora"] is None                                        # 얼굴 → 기본 SD
    assert "signboard" in calls[0]["prompt"]


def test_lora_off_or_missing_means_base(cfg, tmp_path):
    c, _ = lora_cfg(cfg, tmp_path, use=False)
    assert ops.lora_for_class("shop_sign", c) is None
    c2, _ = lora_cfg(cfg, tmp_path / "x", use=True, path=False)
    assert ops.active_lora(c2) is None and ops.lora_for_class("shop_sign", c2) is None
    calls = []
    ops.SdReplaceEngine(c2, sd=recording_sd(calls))(Image.new("RGB", (64, 64)), Image.new("L", (64, 64)), "p", "n", [1])
    assert calls[0]["lora"] is None


def test_make_replace_engine_has_for_class(cfg):
    e = ops.make_replace_engine(cfg)
    assert callable(e) and callable(e.for_class)
    fake = lambda *a: []                                                   # noqa: E731  가짜 엔진은 그대로
    assert ops.engine_for_class(fake, "face") is fake


# ---------------- 비교: 단계 목록·탈락률 ----------------

def test_step_models_order(tmp_path):
    for n in (3000, 1000, 2000):
        d = tmp_path / f"step_{n:04d}"
        d.mkdir()
        (d / "pytorch_lora_weights.safetensors").write_bytes(b"w")
    (tmp_path / "step_0500").mkdir()                                       # 가중치 없는 폴더는 빼기
    ms = C.step_models(tmp_path)
    assert [m[0] for m in ms] == ["base SD", "LoRA 1000", "LoRA 2000", "LoRA 3000"]
    assert ms[0][1] is None and ms[1][1].endswith("step_1000")


def textured_gen(color, seed=0):
    """색 조각 무늬 (단색 탈락 안 되게)."""
    def eng(image, mask, prompt, negative, seeds):
        rng = np.random.default_rng(seeds[0] + seed)
        a = np.zeros((image.size[1], image.size[0], 3), np.float32) + np.array(color, np.float32)
        a += rng.normal(0, 20, a.shape)
        return [(Image.fromarray(a.clip(0, 255).astype(np.uint8)), False)]
    return eng


def test_fail_rates_table(cfg):
    regions = []
    for i in range(5):
        img = np.full((128, 128, 3), 200, np.uint8)
        m = np.zeros((128, 128), bool)
        m[40:90, 20:110] = True
        regions.append(({"i": i, "scene_id": f"gist_{i}"}, img, m))
    models = [("base SD", None), ("LoRA 1000", "/x/step_1000")]
    seen = []

    def make(lora):
        seen.append(lora)
        return textured_gen((220, 30, 30)) if lora is None else textured_gen((30, 200, 30))

    def det(imgs):          # 빨간 생성 = 글자가 생겼다고 가정 (마스크 안 큰 상자)
        out = []
        for im in imgs:
            red = im[60, 60, 0] > 150 and im[60, 60, 1] < 100
            out.append([([[25, 45], [105, 45], [105, 85], [25, 85]], 0.9)] if red else [])
        return out
    keep = {}
    res = C.fail_rates(regions, models, make, det, cfg, log=lambda m: None, keep_images=keep)
    assert seen == [None, "/x/step_1000"]
    assert res[0].fail_rate == 1.0 and res[1].fail_rate == 0.0 and res[0].n == 5
    assert res[0].flat == 0 and len(keep["LoRA 1000"]) == 5
    assert (keep["base SD"][0][0, 0] == 200).all()                       # 마스크 밖은 원래 그대로
    t = C.rate_table(res)
    assert "| base SD | 5 | 5 | 100.0% | 0 |" in t and "| LoRA 1000 | 5 | 0 | 0.0% | 0 |" in t


def test_fail_rates_face_class_uses_base(cfg):
    seen = []
    regions = [({"i": 0}, np.full((64, 64, 3), 100, np.uint8), np.pad(np.ones((20, 20), bool), 22))]
    C.fail_rates(regions, [("base SD", None), ("LoRA 1000", "/x")], lambda l: seen.append(l) or textured_gen((9, 9, 9)),
                 lambda imgs: [[] for _ in imgs], cfg, cls="face", log=lambda m: None)
    assert seen == [None, None]


# ---------------- 비교: 사진 (요소 id / 상자, 가림) ----------------

def _poly(b):
    x1, y1, x2, y2 = b
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def make_photo(root: Path, cfg) -> Path:
    """작업 사본 400×300, 원본 800×600 (scale 0.5). 간판(id 2) + 휴대폰 줄 있는 영수증(id 1)."""
    from pg.verify.lines import mark_sensitive
    d = root / "photo_x"
    d.mkdir(parents=True)
    work = Image.new("RGB", (400, 300), (230, 230, 220))
    dr = ImageDraw.Draw(work)
    dr.rectangle([250, 40, 380, 100], fill=(30, 60, 160))               # 간판
    dr.rectangle([40, 200, 200, 220], fill=(10, 10, 10))                 # 휴대폰 줄
    work.resize((800, 600), Image.NEAREST).save(d / "photo_x_original.jpg", quality=95)
    rec = Element(1, "receipt", "grounding_dino", [30, 150, 220, 260], 0.7,
                  text_lines=[TextLine(_poly([40, 200, 200, 220]), "HP 010-1234-5678", 0.95)],
                  ocr_text="HP 010-1234-5678", ocr_conf=0.95, clip_label="receipt", clip_agree=True)
    mark_sensitive(rec, cfg)
    sign = Element(2, "shop_sign", "grounding_dino", [250, 40, 380, 100], 0.8, clip_label="shop_sign", clip_agree=True)
    face = Element(3, "face", "face", [100, 30, 140, 80], 0.95, clip_agree=True)
    a = analyze([rec, sign, face], cfg, "photo_x", image_size=(400, 300)).to_dict()
    a["image"] = {"original_file": "photo_x_original.jpg", "scale": 0.5, "work_size": [400, 300],
                  "original_size": [800, 600]}
    (d / "analysis.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    return d


def test_parse_region_spec(tmp_path):
    assert C.parse_region_spec("outputs/a/p1:3") == (Path("outputs/a/p1"), 3, None)
    assert C.parse_region_spec("C:/x/p1:box=1,2,30,40") == (Path("C:/x/p1"), None, [1, 2, 30, 40])
    with pytest.raises(ValueError):
        C.parse_region_spec("nocolon")


def test_compare_photo_sign_and_face(cfg, tmp_path):
    d = make_photo(tmp_path, cfg)
    models = [("base SD", None), ("LoRA 1000", "/x/1000"), ("LoRA 2000", "/x/2000")]
    seen = []

    def make(lora):
        seen.append(lora)
        return textured_gen((250, 250, 0) if lora else (0, 250, 250))

    pr = C.load_photo_region(d, 2, None, cfg)
    assert pr.img.shape == (600, 800, 3) and pr.cls == "shop_sign"
    ys, xs = np.nonzero(pr.mask)
    assert 460 <= xs.min() <= 500 and 760 <= xs.max() <= 800 and 50 <= ys.min() <= 80 and 200 <= ys.max() <= 230  # 원본 좌표 (×2) + mask.dilate 여유
    r = C.compare_photo(pr, models, make, cfg, seed=7)
    assert seen == [None, "/x/1000", "/x/2000"] and r["lora_used"]
    assert r["side"].size[1] == r["steps"].size[1] and r["steps"].size[0] >= r["side"].size[0]
    out = r["outputs"]["LoRA 2000"]
    assert out[140, 630, 2] < 120                                           # 간판 자리가 생성으로 바뀜 (노랑)
    assert (out[0, 0] == pr.img[0, 0]).all()                                # 마스크 밖 그대로

    seen.clear()
    pf = C.load_photo_region(d, 3, None, cfg)
    rf = C.compare_photo(pf, models, make, cfg, seed=7)
    assert seen == [None, None, None] and not rf["lora_used"]               # 얼굴은 LoRA 안 씀

    pb = C.load_photo_region(d, None, [100, 100, 300, 200], cfg)
    assert pb.cls == "manual_region" and pb.mask[150, 200] and not pb.mask[50, 50]


def test_redaction_in_compare(cfg, tmp_path):
    d = make_photo(tmp_path, cfg)
    pr = C.load_photo_region(d, 2, None, cfg)
    boxes = C.redaction_boxes(pr, cfg)
    assert boxes, "휴대폰 줄은 가려야 함"
    rest = C.boxes_outside_mask(boxes, pr.mask, 2.0)
    assert len(rest) == len(boxes)                                          # 간판 마스크 밖 → 생성 결과에도 가림
    pm = C.load_photo_region(d, None, [60, 380, 420, 460], cfg)           # 휴대폰 줄을 덮는 상자 (원본 좌표)
    assert C.boxes_outside_mask(boxes, pm.mask, 2.0) == []                  # 바꾼 곳 안 → 생성 결과엔 안 가림
    from pg.redact import apply_redaction
    red = np.asarray(apply_redaction(pr.img, boxes, 2.0, cfg))
    assert np.abs(red[420, 150].astype(int) - 128).max() < 12               # 처리 전 그림의 휴대폰 줄은 회색
