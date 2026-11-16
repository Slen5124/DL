"""4단계: 마스크 규칙 (SAM 안 씀). PIL + numpy만 사용.

- 얼굴: 상자 안 타원                       (mask_type = ellipse)
- 글자 위험물(text_risk) + text_polygons: 글자 다각형  (mask_type = text)
- 그 외(물건, 글자를 못 읽은 경우, QR, 창밖): 상자     (mask_type = bbox)
config mask.dilate[종류] 픽셀만큼 넓혀 <작업 사본 폴더>/masks/{id}_{cls}.png 로 저장 (작업 사본 크기, 0/255).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from pg.schema import Element


def dilate(mask: np.ndarray, d: int) -> np.ndarray:
    """정사각형 커널로 d픽셀 넓힘. 칠해진 영역 주변만 계산한다."""
    if d <= 0 or not mask.any():
        return mask
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - d), min(H, ys.max() + d + 1)
    x0, x1 = max(0, xs.min() - d), min(W, xs.max() + d + 1)
    sub = mask[y0:y1, x0:x1]
    out = sub.copy()
    for s in range(1, d + 1):                      # 가로
        out[:, s:] |= sub[:, :-s]
        out[:, :-s] |= sub[:, s:]
    tmp = out.copy()
    for s in range(1, d + 1):                      # 세로
        out[s:, :] |= tmp[:-s, :]
        out[:-s, :] |= tmp[s:, :]
    full = mask.copy()
    full[y0:y1, x0:x1] = out
    return full


def mask_type_for(e: Element, cfg: dict[str, Any]) -> str:
    if e.cls == "face":
        return "ellipse"
    if cfg["classes"].get(e.cls, {}).get("text_risk", False) and e.text_polygons:
        return "text"
    return "bbox"


def element_mask(e: Element, size: tuple[int, int], cfg: dict[str, Any]) -> tuple[np.ndarray, str]:
    W, H = size
    mtype = mask_type_for(e, cfg)
    canvas = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(canvas)
    if mtype == "text":
        for poly in e.text_polygons:
            pts = [(float(x), float(y)) for x, y in poly]
            if len(pts) >= 3:
                draw.polygon(pts, fill=255)
    elif e.bbox:
        x1, y1, x2, y2 = e.bbox
        if mtype == "ellipse":
            draw.ellipse([x1, y1, x2, y2], fill=255)
        else:
            draw.rectangle([x1, y1, x2, y2], fill=255)
    m = np.asarray(canvas) > 0
    d = int((cfg.get("mask", {}) or {}).get("dilate", {}).get(mtype, 0))
    return dilate(m, d), mtype


class MaskStage:
    """마스크는 image_path(작업 사본)와 같은 폴더의 masks/ 에 저장한다. 원본 사진 경로를 넘기지 말 것."""
    name = "mask"

    def __init__(self):
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        image_path = Path(image_path)
        with Image.open(image_path) as im:
            size = im.size
        out_dir = image_path.parent / "masks"
        out_dir.mkdir(parents=True, exist_ok=True)
        for e in elements:
            if not e.bbox and not e.text_polygons:
                continue
            m, mtype = element_mask(e, size, cfg)
            name = f"{e.id:02d}_{e.cls}.png"
            Image.fromarray((m * 255).astype(np.uint8), "L").save(out_dir / name)
            e.mask = f"masks/{name}"
            e.mask_type = mtype
        return elements
