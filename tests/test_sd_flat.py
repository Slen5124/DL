"""SD 안전 필터 끄기 + 단색 후보(생성 실패) 탈락. 합성 이미지·가짜 엔진·가짜 로더만."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from fake_gen import gen_image
from pg.config import load_config
from pg.process.core import Engines, flat_rejected_count, run_with_qa
from pg.process.ops import flat_candidate
from pg.schema import Element

CFG = load_config()


def gradient(h=300, w=400):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([x * 255 // w, y * 255 // h, (x + y) * 255 // (w + h)], axis=-1).astype(np.uint8)


def gray_erase(rgb, mask):
    out = rgb.copy()
    out[mask] = 90
    return out


def sign(eid=1, box=(100, 100, 180, 140)):
    return Element(eid, "shop_sign", "grounding_dino", list(box), 0.7, clip_agree=True)


class SeedEngine:
    """시드 묶음 0(1234~1236)은 검은 그림, 묶음 1부터 정상 그림. 안전 필터 표시는 없음(필터 끔)."""

    def __init__(self, black_seeds=None):
        self.calls = []
        self.black = set(black_seeds if black_seeds is not None else range(1234, 1237))

    def __call__(self, image, mask, prompt, negative, seeds):
        self.calls.append(list(seeds))
        return [((Image.new("RGB", image.size, (0, 0, 0)) if s in self.black
                  else gen_image(image.size, (180, 150, 130))), False) for s in seeds]


def test_config_defaults():
    r = CFG["process"]["replace"]
    assert r["safety_checker"] is False
    assert r["flat"] == {"dark_mean": 12, "dark_std": 6, "any_std": 1.0}


def test_flat_rule():
    m = np.zeros((40, 40), bool)
    m[10:30, 10:30] = True
    black = np.zeros((40, 40, 3), np.uint8)
    assert flat_candidate(black, m, CFG)                                          # 검은 그림
    dark_noise = np.clip(np.random.default_rng(0).normal(5, 2, (40, 40, 3)), 0, 255).astype(np.uint8)
    assert flat_candidate(dark_noise, m, CFG)                                     # 평균 < 12, 표준편차 < 6
    one_color = np.full((40, 40, 3), (120, 160, 200), np.uint8)
    assert flat_candidate(one_color, m, CFG)                                      # 전체 한 가지 색
    normal = np.asarray(gen_image((40, 40), (180, 150, 130)))
    assert not flat_candidate(normal, m, CFG)
    dark_scene = np.clip(np.random.default_rng(1).normal(8, 20, (40, 40, 3)), 0, 255).astype(np.uint8)
    assert not flat_candidate(dark_scene, m, CFG)                                 # 어둡지만 무늬 있음 → 통과


def test_black_candidates_rejected_then_next_seed_batch():
    eng = SeedEngine()
    calls_before_check = []

    def text_det(crops):                       # 가짜 글자 검사: 받은 후보 수만 기록 (단색 후보는 오면 안 됨)
        calls_before_check.append(len(crops))
        return [[] for _ in crops]

    res = run_with_qa(gradient(), [sign()], {1: "replace"}, 1.0, CFG,
                      Engines(erase=gray_erase, replace=eng, text_det=text_det))
    r = res.records[0]
    st = r["steps"]
    assert eng.calls[:2] == [[1234, 1235, 1236], [1237, 1238, 1239]]            # 다음 시드 묶음으로
    assert st[0]["result"] == "fail" and "단색 후보(생성 실패) 3" in st[0]["reason"]
    assert st[0]["flat_rejected"] == 3 and all(c["flat"] for c in st[0]["candidates"])
    assert st[1]["result"] == "ok" and st[1]["chosen_seed"] in (1237, 1238, 1239) and "flat_rejected" not in st[1]
    assert r["applied"] == "replace" and not r.get("blur_fallback")
    assert calls_before_check in ([3], [])                                       # 첫 묶음은 검사 전에 탈락
    assert flat_rejected_count(res.records) == 3


def test_normal_candidates_pass():
    eng = SeedEngine(black_seeds=[])
    res = run_with_qa(gradient(), [sign()], {1: "replace"}, 1.0, CFG, Engines(erase=gray_erase, replace=eng))
    st = res.records[0]["steps"]
    assert len(eng.calls) == 1 and st[0]["result"] == "ok" and "flat_rejected" not in st[0]
    assert flat_rejected_count(res.records) == 0


def test_mixed_batch_keeps_good_candidate():
    eng = SeedEngine(black_seeds=[1234, 1235])
    res = run_with_qa(gradient(), [sign()], {1: "replace"}, 1.0, CFG, Engines(erase=gray_erase, replace=eng))
    st = res.records[0]["steps"][0]
    assert st["result"] == "ok" and st["chosen_seed"] == 1236 and st["flat_rejected"] == 2


def test_safety_checker_passed_to_loader(monkeypatch):
    from pg import models
    seen = []

    class FakePipe:
        def to(self, dev):
            return self

        def set_progress_bar_config(self, **kw):
            pass

    def loader(model_id, **kw):
        seen.append((model_id, kw))
        return FakePipe()

    monkeypatch.setattr(models, "_CACHE", {})
    models.get_sd_inpaint("fake/sd-inpaint", loader=loader)
    assert seen[-1][0] == "fake/sd-inpaint"
    assert seen[-1][1]["safety_checker"] is None and seen[-1][1]["requires_safety_checker"] is False
    models.get_sd_inpaint("fake/sd-inpaint", safety_checker=True, loader=loader)   # 켜면 기본 필터 (인자 없음)
    assert "safety_checker" not in seen[-1][1] and "requires_safety_checker" not in seen[-1][1]
    assert models.sd_load_kwargs(False) == {"safety_checker": None, "requires_safety_checker": False}


def test_engine_factory_passes_config(monkeypatch):
    from pg import models
    from pg.process.ops import make_replace_engine
    got = {}
    monkeypatch.setattr(models, "sd_inpaint", lambda *a, **kw: got.update(kw) or [])
    make_replace_engine(CFG)(None, None, "p", "n", [1])
    assert got["safety_checker"] is False
    cfg = json.loads(json.dumps(CFG))
    cfg["process"]["replace"]["safety_checker"] = True
    make_replace_engine(cfg)(None, None, "p", "n", [1])
    assert got["safety_checker"] is True


def test_report_and_run_log_count(tmp_path):
    from pg.process.__main__ import log_line
    s = {"name": "photo", "errors": [], "counts": {"replace": 1}, "blur_fallback": 0, "processed": 1,
         "flat_rejected": 3}
    assert "단색 후보 탈락 3" in log_line(s)
    assert "단색 후보" not in log_line({**s, "flat_rejected": 0})


def test_cli_report_and_log_have_flat_count(tmp_path):
    from test_process import digest, make_photo_dir, reanalyzer_from
    from pg.process.__main__ import run
    stage2 = tmp_path / "stage2"
    make_photo_dir(stage2, "p2")                       # 간판 = replace (처음 묶음 검은 그림)
    eng = Engines(erase=gray_erase, replace=SeedEngine(), reanalyze=reanalyzer_from(lambda k: []), erase_status="fake")
    out, log = tmp_path / "out", tmp_path / "run_log.txt"
    before = digest(stage2)
    run(stage2, out, CFG, engines=eng, log_path=log)
    assert digest(stage2) == before
    rep = json.loads((out / "p2" / "report.json").read_text(encoding="utf-8"))
    assert rep["flat_rejected"] == 3
    lines = log.read_text(encoding="utf-8").splitlines()
    assert "단색 후보 탈락 3" in lines[1] and "단색 후보 탈락 3" in lines[-1]
