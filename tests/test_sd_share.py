"""SD 파이프라인 하나를 기본 SD·LoRA가 같이 쓰기 (8GB 노트북), 메모리 옵션, laptop_app 설정 (가짜 파이프라인)."""
from __future__ import annotations

import pytest

from pg import models as M
from pg.config import load_config
from pg.process import ops


class FakeVae:
    def __init__(self):
        self.sliced = False

    def enable_slicing(self):
        self.sliced = True


class FakePipe:
    loads = 0

    def __init__(self):
        FakePipe.loads += 1
        self.adapters, self.active, self.enabled = [], None, None
        self.attn_sliced = False
        self.vae = FakeVae()

    def to(self, dev):
        return self

    def set_progress_bar_config(self, **kw):
        pass

    def load_lora_weights(self, path, adapter_name=None):
        self.adapters.append((path, adapter_name))

    def set_adapters(self, names):
        self.active = list(names)

    def enable_lora(self):
        self.enabled = True

    def disable_lora(self):
        self.enabled = False

    def enable_attention_slicing(self):
        self.attn_sliced = True

    def unload_lora_weights(self):
        self.adapters = []


def loader(model_id, **kw):
    return FakePipe()


@pytest.fixture(autouse=True)
def clean_cache(monkeypatch):
    monkeypatch.setattr(M, "_CACHE", {})
    FakePipe.loads = 0


def test_shared_pipeline_switches_adapter(tmp_path):
    lora = tmp_path / "final"
    opts = {"attention_slicing": True, "vae_slicing": True}
    p_lora = M.get_sd_inpaint("sd", lora, loader=loader, share=True, opts=opts)
    assert p_lora.enabled is True and p_lora.active == ["pg_lora_0"] and len(p_lora.adapters) == 1
    assert p_lora.attn_sliced and p_lora.vae.sliced
    p_base = M.get_sd_inpaint("sd", None, loader=loader, share=True, opts=opts)
    assert p_base is p_lora and p_base.enabled is False                  # 같은 파이프라인, LoRA 끔
    M.get_sd_inpaint("sd", lora, loader=loader, share=True)
    assert p_lora.enabled is True and len(p_lora.adapters) == 1 and FakePipe.loads == 1   # 다시 올리지 않음
    M.get_sd_inpaint("sd", tmp_path / "other", loader=loader, share=True)
    assert p_lora.active == ["pg_lora_1"] and len(p_lora.adapters) == 2
    assert len(M._CACHE) == 1 and FakePipe.loads == 1


def test_base_only_shared_pipeline_never_touches_lora():
    p = M.get_sd_inpaint("sd", None, loader=loader, share=True)
    assert p.enabled is None and p.adapters == []                        # 어댑터가 없으면 disable도 안 부름


def test_unshared_keeps_old_behaviour(tmp_path):
    a = M.get_sd_inpaint("sd", None, loader=loader)
    b = M.get_sd_inpaint("sd", tmp_path / "final", loader=loader)
    assert a is not b and FakePipe.loads == 2 and len(M._CACHE) == 2     # 예전처럼 따로 (서버 기본)
    assert not a.attn_sliced
    assert M.release_sd_inpaint() == 2 and M._CACHE == {}


def test_engine_passes_share_and_opts_only_to_real_sd(monkeypatch):
    cfg = load_config("configs/laptop_app.yaml")
    seen = {}

    def fake_sd(model, image, mask, prompt, negative, seeds, steps, guidance, lora, scale, safety_checker=False, **kw):
        seen.update(lora=lora, **kw)
        return []
    monkeypatch.setattr(M, "sd_inpaint", fake_sd)
    eng = ops.SdReplaceEngine(cfg)
    eng.for_class("shop_sign")(None, None, "p", "n", [1])
    assert seen["share"] is True and seen["opts"] == {"attention_slicing": False, "vae_slicing": True}
    assert seen["lora"] in (None, "models/lora/laptop_v1/final")        # 폴더가 있을 때만 LoRA
    eng.for_class("face")(None, None, "p", "n", [1])
    assert seen["lora"] is None                                           # 얼굴은 기본 SD
    calls = []
    ops.SdReplaceEngine(cfg, sd=lambda *a, **k: calls.append(k) or [])(None, None, "p", "n", [1])
    assert calls == [{"safety_checker": False}]                          # 가짜 엔진에는 새 인자 안 넘김


def test_laptop_app_config():
    cfg = load_config("configs/laptop_app.yaml")
    d = load_config()
    assert cfg["switches"]["use_lora"] is True and d["switches"]["use_lora"] is False
    r = cfg["process"]["replace"]
    assert r["lora_path"] == "models/lora/laptop_v1/final" and r["lora_scale"] == d["process"]["replace"]["lora_scale"]
    assert r["share_pipeline"] and not d["process"]["replace"]["share_pipeline"]
    assert cfg["sam"]["model"] == "facebook/sam-vit-base" and d["sam"]["model"] == "facebook/sam-vit-huge"
    assert cfg["sam"]["enabled"] is True and cfg["process"]["replace"]["lora_classes"] == d["process"]["replace"]["lora_classes"]
