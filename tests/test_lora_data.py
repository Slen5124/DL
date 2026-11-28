"""5단계 학습 데이터 만들기: 마스크, 흐림 버리기, B 정답 거르기, 나누기, manifest (합성 이미지·가짜 엔진)."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from PIL import Image, ImageFilter

from pg.config import load_config
from pg.lora import data as D
from pg.lora import prep


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def textured(size=512, seed=0) -> np.ndarray:
    """큰 색 조각 + 잔무늬 (선명한 사진 대용)."""
    rng = np.random.default_rng(seed)
    a = np.zeros((size, size, 3), np.float32)
    for _ in range(120):
        x, y = rng.integers(0, size, 2)
        w, h = rng.integers(10, 70, 2)
        a[y:y + h, x:x + w] = rng.integers(0, 255, 3)
    a += rng.normal(0, 12, a.shape)
    return a.clip(0, 255).astype(np.uint8)


# ---------------- 표 ----------------

@pytest.mark.parametrize("v", [
    "[[1, 2], [3, 4], [5, 6], [7, 8]]",
    "[1, 2, 3, 4, 5, 6, 7, 8]",
    "1,2 3,4 5,6 7,8",
    '[{"x": 1, "y": 2}, {"x": 3, "y": 4}, {"x": 5, "y": 6}, {"x": 7, "y": 8}]',
    "((1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0))",
])
def test_parse_points_formats(v):
    assert D.parse_points(v) == [[1, 2], [3, 4], [5, 6], [7, 8]]


def test_parse_points_bad():
    assert D.parse_points("") == [] and D.parse_points(None) == [] and D.parse_points("[1,2,3,4]") == []


def test_split_no_leak_and_buffer():
    ids = [f"gist_{i}" for i in range(1, 1001)]
    train, val, buf = D.split_scenes(ids[::-1], 300, 30)
    assert val[0] == "gist_701" and val[-1] == "gist_1000"            # 숫자 순서 (gist_1000 > gist_999)
    assert buf == [f"gist_{i}" for i in range(671, 701)]
    assert len(train) == 670 and not (set(train) & (set(val) | set(buf)))
    picked = D.evenly_pick(train, 100)
    assert len(picked) == 100 and picked[0] == "gist_1" and picked == sorted(picked, key=D.natural_key)
    assert D.evenly_pick(train, 5000) == train


# ---------------- 흐림 ----------------

def test_blurred_region_dropped_sharp_kept(cfg):
    sharp = textured()
    blurred = np.asarray(Image.fromarray(sharp).filter(ImageFilter.GaussianBlur(6)))
    m = np.zeros((512, 512), bool)
    m[100:300, 100:400] = True
    b, lv, sd = D.is_blurred(blurred, m, cfg)
    assert b, (lv, sd)
    b2, lv2, _ = D.is_blurred(sharp, m, cfg)
    assert not b2 and lv2 > lv


def test_flat_wall_is_not_blur(cfg):
    flat = np.full((512, 512, 3), 180, np.uint8)
    flat = (flat + np.random.default_rng(0).normal(0, 2, flat.shape)).clip(0, 255).astype(np.uint8)
    m = np.zeros((512, 512), bool)
    m[50:250, 50:450] = True
    assert not D.is_blurred(flat, m, cfg)[0]


# ---------------- 마스크 ----------------

@pytest.mark.parametrize("kind", ["round_rect", "box", "band"])
def test_shape_mask_area(kind):
    rng = np.random.default_rng(1)
    for area in (0.05, 0.2, 0.35):
        m = D.shape_mask(kind, 512, area, rng)
        assert m.shape == (512, 512)
        assert area * 0.55 <= m.mean() <= area * 1.3, (kind, area, m.mean())


def test_a_mask_avoids_text_and_faces(cfg):
    rng = np.random.default_rng(2)
    crop_box = (0, 0, 1024, 1024)                       # 장면 1024 → 512 (반으로)
    texts = [D.TextBox([[100, 100], [600, 100], [600, 300], [100, 300]], "가게")]
    faces = [[700, 700, 900, 900]]
    dets = [([[300, 400], [500, 400], [500, 450], [300, 450]], 0.9), ([[0, 0], [10, 0], [10, 10]], 0.1)]
    forb = D.a_forbidden(crop_box, texts, dets, faces, cfg)
    assert forb[100, 150] and forb[425, 400] and forb[400, 400]          # 글자, 글자 위치 찾기, 얼굴
    assert forb[100 // 2 - 10, 100 // 2]                                  # 글자 주변 여유 (a_text_pad)
    assert not forb[2, 2]                                                 # 낮은 점수 상자는 무시
    for _ in range(10):
        m = D.place_a_mask(forb, cfg, rng)
        assert m is not None and not (m & forb).any()
    assert D.place_a_mask(np.ones((512, 512), bool), cfg, rng) is None


def test_b_mask_covers_text(cfg):
    rng = np.random.default_rng(3)
    g = [D.TextBox([[200, 200], [400, 200], [400, 260], [200, 260]], "간판", "s1")]
    cb = D.b_crop_box(g, 2000, 1500, cfg)
    assert cb[2] - cb[0] == cb[3] - cb[1] >= 200                          # 정사각형, 여유 포함
    for _ in range(4):
        m = D.b_mask(g, cb, cfg, rng)
        p = D.to_crop([g[0].poly], cb, 512)[0]
        cx, cy = int(np.mean([q[0] for q in p])), int(np.mean([q[1] for q in p]))
        assert m[cy, cx] and 0.02 <= m.mean() <= 0.5


# ---------------- B 정답 거르기 ----------------

def test_b_text_left_filter(cfg):
    m = np.zeros((512, 512), bool)
    m[200:300, 100:400] = True
    tgt = np.zeros((512, 512, 3), np.uint8)
    inside = [([[150, 220], [350, 220], [350, 280], [150, 280]], 0.9)]
    outside = [([[10, 10], [90, 10], [90, 40], [10, 40]], 0.9)]
    assert D.b_has_text(tgt, m, inside, [], cfg) == (True, "fake_text")
    assert D.b_has_text(tgt, m, outside, [], cfg) == (False, "")
    lines = [([[150, 220], [350, 220], [350, 280], [150, 280]], "카페라떼", 0.95)]
    assert D.b_has_text(tgt, m, [], lines, cfg) == (True, "ocr")
    assert D.b_has_text(tgt, m, [], [(lines[0][0], "가", 0.95)], cfg)[0] is False   # 글자 1개는 통과


def test_b_target_only_inside_mask():
    img = np.full((64, 64, 3), 10, np.uint8)
    m = np.zeros((64, 64), bool)
    m[10:20, 10:20] = True
    out = D.b_target(img, m, lambda rgb, mask: np.full_like(rgb, 200))
    assert (out[m] == 200).all() and (out[~m] == 10).all()


# ---------------- 장면 처리·manifest (가짜 GIST 폴더) ----------------

def fake_engines(text_in_target=False, calls=None):
    calls = calls if calls is not None else {}

    def text_det(imgs):
        calls["det"] = calls.get("det", 0) + len(imgs)
        if text_in_target:
            return [[([[0, 0], [512, 0], [512, 512], [0, 512]], 0.99)] for _ in imgs]
        return [[] for _ in imgs]

    def erase(rgb, mask):
        calls["erase"] = calls.get("erase", 0) + 1
        return np.full_like(rgb, 128)
    return D.PrepEngines(text_det=text_det, ocr=lambda imgs: [[] for _ in imgs], erase=erase,
                         faces=lambda rgb: [])


def make_fake_gist(root, n=12, blur_scene=None):
    g = root / "gist" / "GIST_Signboard"
    (g / "scene_images").mkdir(parents=True)
    rows = ["text_id,scene_id,signboard_id,points,label"]
    srows = ["scene_id,image_path"]
    for i in range(1, n + 1):
        sid = f"gist_{i}"
        size = (1200, 900) if i != 2 else (600, 500)                      # gist_2는 작아서 제외
        img = Image.fromarray(textured(1200, seed=i)[:size[1], :size[0]])
        if i == blur_scene:
            img = img.filter(ImageFilter.GaussianBlur(8))
        img.save(g / "scene_images" / f"{sid}.jpg", quality=95)
        srows.append(f"{sid},scene_images/{sid}.jpg")
        rows.append(f't{i}a,{sid},s{i},"[[300, 300], [700, 300], [700, 380], [300, 380]]",가게')
        rows.append(f't{i}b,{sid},s{i},"[[300, 400], [650, 400], [650, 460], [300, 460]]",02-123-4567')
    (g / "text.v1.0.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (g / "scene.csv").write_text("\n".join(srows) + "\n", encoding="utf-8")
    return g


def small_cfg(cfg, tmp_path, g, **over):
    c = copy.deepcopy(cfg)
    d = c["lora"]["data"]
    d.update({"gist_dir": str(g), "out_dir": str(tmp_path / "out"), "check_dir": str(tmp_path / "check"),
              "val_scenes": 3, "val_buffer": 1, "max_scenes": 100, "val_regions": 2, "a_crop": [0.4, 0.6]})
    d.update(over)
    return c


def test_run_prep_manifest_and_split(cfg, tmp_path):
    g = make_fake_gist(tmp_path, 12)
    c = small_cfg(cfg, tmp_path, g)
    calls = {}
    s = prep.run_prep(c, fake_engines(calls=calls), check=2, log=lambda m: None)
    out = tmp_path / "out"
    rows = D.read_manifest(out / "manifest.jsonl")
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    # 12장 - 작은 것 1 = 11장 → 검증 3 (gist_10~12), 버퍼 1 (gist_9), 학습 7
    assert s["scenes_small_or_bad"] == 1 and s["scenes_ok"] == 11
    assert split["val"] == ["gist_10", "gist_11", "gist_12"] and split["buffer"] == ["gist_9"]
    assert "gist_2" not in split["train_used"]
    assert {r["scene_id"] for r in rows} <= set(split["train_used"])      # 검증·버퍼는 학습 샘플에 없음
    assert len(rows) == s["total"] == s["samples"]["A"] + s["samples"]["B"] > 0
    for r in rows:
        assert (out / r["image"]).exists() and (out / r["mask"]).exists() and (out / r["target"]).exists()
        if r["kind"] == "B":
            assert r["target"].startswith("targets/") and "signboard" in r["prompt"]
        else:
            assert r["target"] == r["image"] and r["prompt"] == c["lora"]["data"]["prompt_a"]
    assert calls.get("erase", 0) == s["samples"]["B"]
    assert (out / "stats.json").exists() and (tmp_path / "check" / "samples.jpg").exists()
    assert len(list((tmp_path / "check").glob("polys_*.jpg"))) == 2
    vrows = D.read_manifest(out / "val.jsonl")
    assert len(vrows) == 2 and {r["scene_id"] for r in vrows} <= set(split["val"])
    assert (out / vrows[0]["mask"]).exists()
    assert "A" in prep.summary_line(s)


def test_run_prep_drops_text_left_and_blur(cfg, tmp_path):
    g = make_fake_gist(tmp_path, 12, blur_scene=1)
    c = small_cfg(cfg, tmp_path, g, a_ratio=0.0)                         # 전부 B
    s = prep.run_prep(c, fake_engines(text_in_target=True), check=0, log=lambda m: None)
    assert s["samples"]["B"] == 0
    assert s["dropped"].get("b_text_left_fake_text", 0) > 0
    assert s["dropped"].get("b_blur", 0) >= 1                            # 블러된 장면 gist_1
    assert (tmp_path / "check" / "blur_dropped.jpg").exists()


def test_max_scenes_even_pick(cfg, tmp_path):
    g = make_fake_gist(tmp_path, 12)
    c = small_cfg(cfg, tmp_path, g, max_scenes=3)
    split = prep.make_split(prep.scan_scenes(c, log=lambda m: None)[0].keys(), c)
    assert len(split["train_used"]) == 3 and split["train_used"][0] == "gist_1"


def test_scene_paths_gist_columns(tmp_path):
    """GIST scene.csv 세 경로 열 중 실제로 있는 파일을 찾는다."""
    g = tmp_path / "GIST_Signboard"
    (g / "scene_images" / "0").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(g / "scene_images" / "0" / "gist_1.jpg")      # origin_image_path만 있음
    Image.new("RGB", (8, 8)).save(g / "scene_images" / "2.jpg")                 # ppocr_image_path만 있음
    (g / "scene.csv").write_text(
        "﻿scene_id,scene_index,ppocr_image_path,image_path,origin_image_path\n"
        "gist_1,1,scene_images/1.jpg,scene_images/0/1.jpg,scene_images/0/gist_1.jpg\n"
        "gist_2,2,scene_images/2.jpg,scene_images/0/2.jpg,scene_images/0/gist_2.jpg\n"
        "gist_3,3,scene_images/3.jpg,scene_images/0/3.jpg,scene_images/0/gist_3.jpg\n", encoding="utf-8")
    p = D.scene_paths(g, g / "scene.csv")
    assert p["gist_1"].name == "gist_1.jpg" and p["gist_2"] == g / "scene_images" / "2.jpg" and "gist_3" not in p


def test_band_mask_vertical_text_not_wide():
    """세로 글자(가로 40, 세로 300)의 띠는 가로로 짧은 변의 20%씩만 넓어진다."""
    m = D.band_mask([[[200, 100], [240, 100], [240, 400], [200, 400]]], (512, 512))
    ys, xs = np.nonzero(m)
    assert xs.min() >= 190 and xs.max() <= 250 and ys.min() >= 90 and ys.max() <= 410


def test_b_blurry_lama_target_dropped(cfg, tmp_path):
    """LaMa가 구멍을 뭉개 채운(흐린) B 정답은 버린다."""
    g = make_fake_gist(tmp_path, 12)
    c = small_cfg(cfg, tmp_path, g, a_ratio=0.0)
    eng = fake_engines()

    def smear(rgb, mask):
        return np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(10)))
    eng.erase = smear
    s = prep.run_prep(c, eng, check=0, log=lambda m: None)
    assert s["samples"]["B"] == 0 and s["dropped"].get("b_target_blur", 0) > 0
