"""노트북 학습 설정: config 덮어쓰기(extends), 노트북 값, 속도 보고, Windows용 데이터셋·로그."""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from pg.config import deep_merge, load_config
from pg.lora import train as T
from pg.lora.logutil import make_logger

ROOT = Path(__file__).resolve().parents[1]


def test_deep_merge_nested_and_lists():
    base = {"a": {"b": 1, "c": [1, 2]}, "x": 1}
    out = deep_merge(base, {"a": {"c": [3]}, "y": 2})
    assert out == {"a": {"b": 1, "c": [3]}, "x": 1, "y": 2}
    assert base["a"]["c"] == [1, 2]                                    # 원래 것은 그대로


def test_laptop_config_overrides_only_its_keys():
    d = load_config()
    lp = load_config("configs/laptop_lora.yaml")
    t, td = lp["lora"]["train"], d["lora"]["train"]
    assert (t["batch"], t["grad_accum"], t["steps"], t["save_every"]) == (2, 4, 2000, 500)
    assert t["batch"] * t["grad_accum"] == td["batch"] * td["grad_accum"] == 8     # 실효 배치 같음
    assert t["gradient_checkpointing"] is True and t["mixed_precision"] == "fp16" and t["weight_dtype"] == "fp16"
    assert t["attention"] in ("sdpa", "slicing")
    assert lp["lora"]["data"]["max_scenes"] == 1000 and lp["lora"]["data"]["samples_per_scene"] == [3, 3]
    # 나머지는 default 그대로 (랭크·lr·모델·검증 장면·문장)
    for k in ("rank", "alpha", "lr", "model", "target_modules"):
        assert t[k] == td[k]
    assert lp["lora"]["data"]["val_scenes"] == d["lora"]["data"]["val_scenes"]
    assert lp["lora"]["data"]["prompt_b"] == d["lora"]["data"]["prompt_b"]
    assert lp["process"]["replace"]["lora_classes"] == d["process"]["replace"]["lora_classes"]
    assert lp["classes"] == d["classes"]
    # 결과 폴더는 파드와 분리, 전부 git 제외 폴더 아래
    for p in (lp["lora"]["data"]["out_dir"], t["out_dir"], t["log_dir"], lp["process"]["replace"]["lora_path"]):
        assert "laptop" in p and p.split("/")[0] in ("data_ext", "models", "outputs")
    # 서버 설정은 그대로
    assert (td["batch"], td["grad_accum"], td["steps"], td["weight_dtype"]) == (8, 1, 4000, "fp32")
    assert d["process"]["replace"]["lora_path"] == "models/lora/korean_v1/final"


def test_extends_self_rejected(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text("extends: a.yaml\nx: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


def test_config_path_relative_to_project(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)                                          # 다른 폴더에서 실행해도
    assert load_config("configs/laptop_lora.yaml")["lora"]["train"]["batch"] == 2


def test_speed_report():
    s = T.speed_report(20, 40.0, 6.1, 6.8, 2000, 8.6)
    assert "0.500단계/초" in s and "6.10GB" in s and "67분" in s and "들어감" in s
    assert "넘침 위험" in T.speed_report(20, 40.0, 8.0, 8.5, 2000, 8.6)


def test_dataset_is_picklable_for_windows_workers(tmp_path):
    ds = T.ManifestDataset([{"image": "a", "mask": "b", "target": "a"}], [0], tmp_path, 512, 0.5)
    ds2 = pickle.loads(pickle.dumps(ds))                                # spawn worker로 넘길 수 있어야 함
    assert len(ds2) == 1 and ds2.size == 512


def test_logger_writes_utf8_file(tmp_path):
    log = make_logger(tmp_path / "sub" / "x.log")
    log("단계 10/2000 손실 0.1")
    text = (tmp_path / "sub" / "x.log").read_text(encoding="utf-8")
    assert "단계 10/2000" in text


def test_scripts_accept_config_and_log():
    for name in ("lora_prep", "lora_train", "compare_lora"):
        s = (ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        assert '"--config"' in s and '"--log"' in s, name
    assert '"--log"' in (ROOT / "scripts" / "gist_download.py").read_text(encoding="utf-8")
    assert '"--only-lora"' in (ROOT / "scripts" / "download_models.py").read_text(encoding="utf-8")
