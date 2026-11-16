"""설정 파일 로더."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else DEFAULT_PATH
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(p: str | Path) -> Path:
    """config의 상대경로(models/yunet.onnx 등)를 프로젝트 폴더 기준 절대경로로."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
