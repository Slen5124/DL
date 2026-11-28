"""설정 파일 로더."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """over의 값으로 base를 덮어쓴 새 dict (dict끼리는 안쪽까지, 목록·값은 통째로 교체)."""
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """설정 읽기. 파일에 `extends: default.yaml`(같은 폴더 기준)이 있으면 그 설정 위에 덮어쓴다
    (예: configs/laptop_lora.yaml은 노트북 학습에 필요한 값만 바꿈). 상대 경로는 현재 폴더, 없으면 프로젝트 기준."""
    p = Path(path) if path else DEFAULT_PATH
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / p
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    base = data.pop("extends", None)
    if base:
        bp = Path(base)
        bp = bp if bp.is_absolute() else p.parent / bp
        if bp.resolve() == p.resolve():
            raise ValueError(f"{p}: extends가 자기 자신")
        data = deep_merge(load_config(bp), data)
    return data


def project_path(p: str | Path) -> Path:
    """config의 상대경로(models/yunet.onnx 등)를 프로젝트 폴더 기준 절대경로로."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
