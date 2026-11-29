"""5단계 비교: 모델 바꿀 때 GPU 내리기, GPU 사용량 경고, 진행 로그, 단계 고르기, 발표용 그림 (torch 없이)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pg import models as M
from pg.config import load_config
from pg.lora import compare as C


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def gen(color, seed=0):
    def eng(image, mask, prompt, negative, seeds):
        rng = np.random.default_rng(seeds[0] + seed)
        a = np.zeros((image.size[1], image.size[0], 3), np.float32) + np.array(color, np.float32)
        a += rng.normal(0, 20, a.shape)
        return [(Image.fromarray(a.clip(0, 255).astype(np.uint8)), False)]
    return eng


def regions(n=6):
    out = []
    for i in range(n):
        m = np.zeros((96, 96), bool)
        m[30:70, 10:86] = True
        out.append(({"i": i, "scene_id": f"gist_{i}"}, np.full((96, 96, 3), 200, np.uint8), m))
    return out


def red_det(imgs):
    return [[([[15, 35], [80, 35], [80, 65], [15, 65]], 0.9)] if (im[50, 50, 0] > 150 and im[50, 50, 1] < 100) else []
            for im in imgs]


class FakePipe:
    def __init__(self):
        self.unloaded = False
        self.device = "cuda"

    def unload_lora_weights(self):
        self.unloaded = True

    def to(self, dev):
        self.device = dev
        return self


def test_release_sd_inpaint_drops_all_pipelines_and_unloads_lora(monkeypatch):
    base, lora = FakePipe(), FakePipe()
    other = object()
    monkeypatch.setattr(M, "_CACHE", {("sd_inpaint", "m", None, False): base,
                                      ("sd_inpaint", "m", "models/lora/x/step_500", False): lora,
                                      ("clip", "b16"): other})
    assert M.release_sd_inpaint() == 2
    assert list(M._CACHE) == [("clip", "b16")]                       # 다른 모델은 그대로
    assert lora.unloaded and not base.unloaded                         # LoRA 붙은 것만 어댑터 제거
    assert base.device == "cpu" and lora.device == "cpu"
    assert M.release_sd_inpaint() == 0


def test_gpu_line_warns_over_limit():
    assert C.gpu_line(None, 7.0) == ""
    assert C.gpu_line(lambda: None, 7.0) == ""
    ok = C.gpu_line(lambda: {"used": 3.1, "reserved": 2.4}, 7.0)
    assert "3.10GB" in ok and "경고" not in ok
    assert "경고" in C.gpu_line(lambda: {"used": 7.9, "reserved": 7.5}, 7.0)


def test_fail_rates_releases_each_model_and_logs_progress(cfg):
    calls, logs = [], []
    t = iter(range(10_000))
    res = C.fail_rates(regions(6), [("base SD", None), ("LoRA 500", "/a"), ("LoRA 1000", "/b")],
                       lambda l: gen((220, 30, 30)) if l is None else gen((30, 200, 30)), red_det, cfg,
                       log=logs.append, release=lambda: calls.append("r"),
                       gpu_mem=lambda: {"used": 7.5, "reserved": 7.0}, warn_gb=7.0, progress_every=5,
                       clock=lambda: float(next(t)))
    assert calls == ["r", "r", "r"]                                    # 모델마다 시작 전에 내림
    starts = [x for x in logs if "시작" in x]
    assert len(starts) == 3 and all("경고" in x for x in starts)
    prog = [x for x in logs if "영역 " in x and "남은" in x]
    assert len(prog) == 6                                              # 모델마다 5번째 + 마지막(6)
    assert "영역 5/6" in prog[0] and "영역 6/6" in prog[1] and "전체 남은" in prog[0]
    assert [r.fail_rate for r in res] == [1.0, 0.0, 0.0]


def test_seeds_same_when_model_run_alone(cfg):
    """시드는 영역 번호로 정해짐 → 단계 하나만 따로 돌려도 같은 결과."""
    keep_all, keep_one = {}, {}
    eng = lambda l: gen((30, 200, 30), seed=1)  # noqa: E731
    C.fail_rates(regions(3), [("base SD", None), ("LoRA 2000", "/c")], eng, red_det, cfg, log=lambda m: None,
                 keep_images=keep_all)
    C.fail_rates(regions(3), [("LoRA 2000", "/c")], eng, red_det, cfg, log=lambda m: None, keep_images=keep_one)
    assert all((a == b).all() for a, b in zip(keep_all["LoRA 2000"], keep_one["LoRA 2000"]))


def test_parse_and_select_models():
    models = [("base SD", None), ("LoRA 500", "s5"), ("LoRA 1000", "s10"), ("LoRA 2000", "s20")]
    assert C.parse_steps(None) is None and C.parse_steps("2000") == {2000} and C.parse_steps("500, 2000") == {500, 2000}
    assert C.select_models(models, None) == models
    assert C.select_models(models, {2000}, include_base=False) == [("LoRA 2000", "s20")]
    assert C.select_models(models, {500, 2000}) == [("base SD", None), ("LoRA 500", "s5"), ("LoRA 2000", "s20")]
    assert C.select_models(models, {3000}, include_base=False) == []


def _res(label, rows):
    r = C.RateResult(label)
    r.per_region = [{"fake_fail": f, "fake_area": a, "flat": fl} for f, a, fl in rows]
    return r


def test_pick_showcase_prefers_base_fail_lora_pass():
    base = _res("base SD", [(True, 0.05, False), (True, 0.20, False), (False, 0.0, False), (True, 0.10, False),
                            (False, 0.003, False)])
    lora = _res("LoRA 1500", [(False, 0.0, False), (False, 0.0, False), (False, 0.0, False), (True, 0.1, False),
                              (False, 0.0, False)])
    assert C.pick_showcase(base, lora, 2) == [1, 0]                    # 기본 가짜 글자 면적 큰 순
    assert C.pick_showcase(base, lora, 3) == [1, 0, 4]                 # 모자라면 차이 큰 통과 영역
    flat = _res("LoRA", [(False, 0.0, True)] * 5)
    assert C.pick_showcase(base, flat, 3) == []                        # 단색 후보는 안 고름


def test_showcase_sheet_layout(cfg):
    rg = regions(5)
    imgs = [np.full((96, 96, 3), 120, np.uint8)] * 5
    sh = C.showcase_sheet(rg, [0, 1, 2], imgs, imgs, "LoRA 1500", cfg, cell=100, cols=2, base_rate=0.58, lora_rate=0.13)
    assert sh.width == 100 * 3 * 2 + 16
    assert sh.height > 2 * 100
    px = np.asarray(sh)
    assert (px[sh.height - 50, 150] == 120).all()                      # 2번째 줄 첫 묶음 기본 SD 칸


def test_photo_region_from_plain_image_file(cfg, tmp_path):
    """2단계 분석 없는 사진 파일 + 상자 → 회전 반영 좌표 마스크, 요소·가림 없음."""
    p = tmp_path / "a.jpg"
    Image.fromarray(np.full((60, 100, 3), 90, np.uint8)).save(p)
    d, eid, box = C.parse_region_spec(f"{p}:box=10,20,50,40")
    assert d == p and eid is None and box == [10, 20, 50, 40]
    pr = C.load_photo_region(d, None, box, cfg, "shop_sign")
    assert pr.img.shape == (60, 100, 3) and pr.mask.sum() == 40 * 20 and pr.cls == "shop_sign"
    assert pr.elements == [] and pr.base_dir is None
    with pytest.raises(ValueError):
        C.load_photo_region(p, 3, None, cfg)
    models = [("base SD", None), ("LoRA 2000", "/x")]
    r = C.compare_photo(pr, models, lambda l: gen((30, 200, 30)), cfg, seed=1, release=lambda: None)
    assert r["lora_used"] and r["side"].width > 0
    assert (r["outputs"]["base SD"][0, 0] == 90).all()                 # 마스크 밖 그대로
