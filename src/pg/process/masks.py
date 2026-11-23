"""원본 해상도 마스크와 잘라 붙이기 공용 함수 (numpy·PIL만 사용).

2단계 좌표(bbox·text_polygons)는 작업 사본 기준이다. 원본 좌표 = 작업 좌표 ÷ scale.
마스크 PNG를 확대하지 않고, 요소 좌표를 원본 크기로 바꿔 다시 그린다 (경계가 선명함).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageFilter

from pg.mask import dilate, element_mask
from pg.schema import Element

Box = tuple[int, int, int, int]       # (x0, y0, x1, y1), x1·y1은 포함 안 함


@dataclass
class Patch:
    """원본 이미지의 box 영역에 alpha만큼 rgb를 덮는 조각."""
    box: Box
    rgb: np.ndarray                    # (h, w, 3) uint8
    alpha: np.ndarray                  # (h, w) float 0~1


def scaled_element(e: Element, scale: float) -> Element:
    """작업 사본 좌표 → 원본 좌표로 바꾼 사본 (원래 요소는 그대로)."""
    s = 1.0 / scale if scale else 1.0
    c = copy.deepcopy(e)
    if c.bbox:
        c.bbox = [v * s for v in c.bbox]
    c.text_polygons = [[[x * s, y * s] for x, y in poly] for poly in c.text_polygons]
    for l in c.text_lines:
        l.polygon = [[x * s, y * s] for x, y in l.polygon]
    return c


def original_mask(e: Element, size: tuple[int, int], scale: float, cfg: dict[str, Any],
                  extra: int = 0, region: Optional[str] = None) -> tuple[np.ndarray, str]:
    """원본 크기 마스크 (bool, H×W). config mask.dilate(작업 사본 픽셀)도 ÷scale 해서 적용, extra는 원본 픽셀.
    region="whole"이면 상자 전체 (전체 교체)."""
    dil = ((cfg.get("mask", {}) or {}).get("dilate", {}) or {})
    cfg0 = dict(cfg)
    cfg0["mask"] = dict(cfg.get("mask", {}) or {}, dilate={k: 0 for k in dil})
    m, mtype = element_mask(scaled_element(e, scale), size, cfg0, region=region)
    d = int(round(dil.get(mtype, 0) / (scale or 1.0))) + int(extra)
    return dilate(m, d), mtype


def mask_box(m: np.ndarray) -> Optional[Box]:
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def context_box(box: Box, W: int, H: int, context: float, min_size: int, square: bool) -> Box:
    """마스크 상자 주변으로 여유(context × 상자 크기)를 둔 잘라낼 영역. 사진 밖으로 나가면 안쪽으로 민다."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cw = max(w * (1 + 2 * context), min_size)
    ch = max(h * (1 + 2 * context), min_size)
    if square:
        cw = ch = max(cw, ch)
    cw, ch = int(round(min(cw, W))), int(round(min(ch, H)))
    if square:
        cw = ch = min(cw, ch)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nx0 = int(round(min(max(cx - cw / 2, 0), W - cw)))
    ny0 = int(round(min(max(cy - ch / 2, 0), H - ch)))
    return nx0, ny0, nx0 + cw, ny0 + ch


def expand(box: Box, pad: int, W: int, H: int) -> Box:
    x0, y0, x1, y1 = box
    return max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)


def crop(a: np.ndarray, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return a[y0:y1, x0:x1]


def feather_alpha(m: np.ndarray, px: int) -> np.ndarray:
    """마스크 경계를 px 폭으로 부드럽게. 마스크 안은 항상 1 (원래 글자가 비치지 않게)."""
    if px <= 0:
        return m.astype(np.float32)
    grown = dilate(m, max(1, px // 2))
    blurred = Image.fromarray((grown * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(px / 2))
    a = np.asarray(blurred, dtype=np.float32) / 255.0
    return np.maximum(a, m.astype(np.float32))


def patch_extent(patch: Patch) -> Optional[Box]:
    """조각이 실제로 바꾸는 범위 (alpha > 0, 원본 좌표). 가장자리를 부드럽게(feather) 하므로 마스크 상자보다 조금 넓다."""
    b = mask_box(patch.alpha > 0)
    if b is None:
        return None
    x0, y0 = patch.box[0], patch.box[1]
    return b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0


def composite(img: np.ndarray, patch: Patch) -> np.ndarray:
    """img(원본 크기) 위에 patch를 덮은 새 배열."""
    out = img.copy()
    x0, y0, x1, y1 = patch.box
    a = patch.alpha[..., None]
    region = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(region * (1 - a) + patch.rgb.astype(np.float32) * a + 0.5, 0, 255).astype(np.uint8)
    return out


def composite_region(img: np.ndarray, patch: Patch) -> np.ndarray:
    """patch.box 영역만 합성한 결과 (품질 검사용, 전체 복사 없이)."""
    x0, y0, x1, y1 = patch.box
    a = patch.alpha[..., None]
    region = img[y0:y1, x0:x1].astype(np.float32)
    return np.clip(region * (1 - a) + patch.rgb.astype(np.float32) * a + 0.5, 0, 255).astype(np.uint8)
