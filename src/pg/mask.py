"""4단계: 마스크 규칙. PIL + numpy (+ SAM 윤곽은 pg.segment).

- SAM 대상(config sam.classes: 간판·판·문서·카드·화면·직접 그린 영역)은 상자 대신 물체 윤곽  (mask_type = sam)
  윤곽 검사에 실패하면 아래 규칙의 상자 마스크 (사유는 mask 단계 메모 '윤곽 n / 상자 대체 m')
  문서 민감한 줄은 줄 띠 그대로, '전체 교체'(region="whole")일 때만 윤곽
- region="text": 글자만 지우기 — 요소의 글자 다각형 (윤곽 안)                      (mask_type = text_in)
- 얼굴: 상자 안 타원 (faces.mask: sam이면 윤곽)                 (mask_type = ellipse)
- 판·간판(mask.bbox_expand 클래스): 글자만이 아니라 판 통째로 상자 + 비율 넓히기  (mask_type = bbox)
- 문서류·결제 카드(line_classes): 민감한 줄이 있으면 그 줄 높이의 띠(문서 폭 전체) (mask_type = lines),
  민감한 줄이 없으면 상자. 줄 기록(text_lines)이 없는 예전 파일은 글자 다각형      (mask_type = text)
- 그 외(물건, QR, 창밖): 상자                                  (mask_type = bbox)
- region="whole": 처리 방법이 '전체 교체'일 때 상자 전체 (element_mask 인자)
config mask.dilate[종류] 픽셀만큼 넓혀 <작업 사본 폴더>/masks/{id}_{cls}.png 로 저장 (작업 사본 크기, 0/255).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from pg.schema import Element
from pg.segment import load_outline, outline_path, sam_dilate_px, save_outline, segment_elements, text_mask, uses_sam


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


def _mcfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("mask", {}) or {}


def mask_type_for(e: Element, cfg: dict[str, Any]) -> str:
    if e.cls == "face":
        return "ellipse"
    if e.cls in (_mcfg(cfg).get("bbox_expand", {}) or {}):
        return "bbox"                                  # 판 통째로
    if e.cls in (cfg.get("line_classes", []) or []):
        if e.text_lines:
            return "lines" if any(l.sensitive for l in e.text_lines) else "bbox"
        return "text" if e.text_polygons else "bbox"
    if cfg["classes"].get(e.cls, {}).get("text_risk", False) and e.text_polygons:
        return "text"
    return "bbox"


def expanded_bbox(e: Element, cfg: dict[str, Any], W: int, H: int) -> list[float]:
    x1, y1, x2, y2 = e.bbox
    r = float((_mcfg(cfg).get("bbox_expand", {}) or {}).get(e.cls, 0.0))
    dx, dy = (x2 - x1) * r, (y2 - y1) * r
    return [max(0.0, x1 - dx), max(0.0, y1 - dy), min(float(W), x2 + dx), min(float(H), y2 + dy)]


def line_bands(e: Element, cfg: dict[str, Any]) -> list[list[float]]:
    """민감한 줄마다 [x1, y1, x2, y2] 띠: 줄 높이 위아래 line_pad 여유, 폭은 문서 상자 전체(line_full_width)."""
    m = _mcfg(cfg)
    pad_r = float(m.get("line_pad", 0.3))
    full = bool(m.get("line_full_width", True))
    out = []
    for l in e.text_lines:
        if not l.sensitive or len(l.polygon) < 2:
            continue
        xs = [p[0] for p in l.polygon]
        ys = [p[1] for p in l.polygon]
        pad = (max(ys) - min(ys)) * pad_r
        if full and e.bbox:
            x1, x2 = min(e.bbox[0], min(xs)), max(e.bbox[2], max(xs))
        else:
            x1, x2 = min(xs) - pad, max(xs) + pad
        out.append([x1, min(ys) - pad, x2, max(ys) + pad])
    return out


def element_mask(e: Element, size: tuple[int, int], cfg: dict[str, Any],
                 region: str | None = None) -> tuple[np.ndarray, str]:
    """region="whole"이면 전체 (SAM 윤곽이 있으면 윤곽, 없으면 상자. 얼굴은 타원 그대로).
    region="text"면 글자 다각형만 (없으면 전체). 윤곽은 e.mask 옆 *_outline.png (절대 경로일 때만),
    e.mask_type이 "bbox"면 윤곽을 쓰지 않는다 (윤곽 실패, 또는 직접 그린 영역에서 '그린 네모 전체')."""
    W, H = size
    outline = load_outline(e, size) if (uses_sam(e, cfg) and e.mask_type != "bbox") else None
    if region == "text":
        t = text_mask(e, size)
        if t.any():
            if outline is not None:
                t &= dilate(outline, 2 * sam_dilate_px(e.bbox, cfg))
            d = int(((cfg.get("mask", {}) or {}).get("dilate", {}) or {}).get("text_in", 0))
            return dilate(t, d), "text_in"
        region = "whole"                                # 글자 다각형이 없으면 전체
    mtype = mask_type_for(e, cfg)
    if region == "whole" and mtype != "ellipse" and e.bbox:
        mtype = "bbox"
    if outline is not None and (mtype == "bbox" or (mtype == "ellipse" and e.cls == "face")):
        return dilate(outline, sam_dilate_px(e.bbox, cfg)), "sam"
    canvas = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(canvas)
    if mtype == "text":
        for poly in e.text_polygons:
            pts = [(float(x), float(y)) for x, y in poly]
            if len(pts) >= 3:
                draw.polygon(pts, fill=255)
    elif mtype == "lines":
        for b in line_bands(e, cfg):
            draw.rectangle(b, fill=255)
    elif e.bbox:
        if mtype == "ellipse":
            draw.ellipse(list(e.bbox), fill=255)
        else:
            draw.rectangle(expanded_bbox(e, cfg, W, H), fill=255)
    m = np.asarray(canvas) > 0
    d = int((cfg.get("mask", {}) or {}).get("dilate", {}).get(mtype, 0))
    return dilate(m, d), mtype


class MaskStage:
    """마스크는 image_path(작업 사본)와 같은 폴더의 masks/ 에 저장한다. 원본 사진 경로를 넘기지 말 것.
    SAM 대상은 윤곽을 masks/{id}_{cls}_outline.png 로 (검사 실패면 저장하지 않고 상자 마스크).
    segmenter: 가짜 SAM (테스트·PC 데모). None이면 config sam.model (처음 쓸 때 로드)."""
    name = "mask"

    def __init__(self, segmenter=None):
        self.segmenter = segmenter
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        image_path = Path(image_path)
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        size = (rgb.shape[1], rgb.shape[0])
        out_dir = (image_path.parent / "masks").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        outlines = segment_elements(rgb, elements, cfg, self.segmenter)
        ok, fails = 0, []
        for e in elements:
            if not e.bbox and not e.text_polygons:
                continue
            name = f"{e.id:02d}_{e.cls}.png"
            e.mask = str(out_dir / name)                # 계산하는 동안만 절대 경로 (윤곽 파일 위치)
            e.mask_type = ""
            op = outline_path(e)
            if e.id in outlines:
                outline, note = outlines[e.id]
                if outline is not None:
                    save_outline(outline, op)
                    ok += 1
                else:
                    if op.exists():
                        op.unlink()                     # 지난 실행의 윤곽이 남지 않게
                    fails.append((e.id, note))
            m, mtype = element_mask(e, size, cfg)
            Image.fromarray((m * 255).astype(np.uint8), "L").save(out_dir / name)
            e.mask = f"masks/{name}"
            e.mask_type = mtype
        if outlines:
            reasons: dict[str, list[int]] = {}
            for eid, why in fails:
                reasons.setdefault(why, []).append(eid)
            tail = "; ".join(f"{', '.join(f'#{i}' for i in ids)} {why}" for why, ids in reasons.items())
            self.extras["note"] = f"윤곽 {ok} / 상자 대체 {len(fails)}" + (f" ({tail})" if tail else "")
            self.extras["outline"] = {"ok": ok, "box": len(fails),
                                      "fallback": {str(i): why for i, why in fails}}
            if any(why.startswith("SAM 사용 불가") for _, why in fails):
                self.extras["warnings"] = [next(w for _, w in fails if w.startswith("SAM 사용 불가"))]
        return elements
