"""전후 비교 그림: 바뀐 곳마다 테두리·번호, 바뀐 곳 확대 그림(처리 전|후)을 나란히.

3단계 compare.png와 4단계 화면(슬라이더·갤러리)이 같이 쓴다.
바뀐 곳 = 처리 기록(record)의 box (마스크 상자, 원본 좌표). 처리가 적용된(applied != none) 것만.
좌표계는 하나: 처리 전·후 사진은 같은 원본 해상도(check_same_size), box는 원본 좌표.
  - 확대 그림: 원본 좌표 그대로 전·후를 같은 상자로 자름 (zoom_crops)
  - 슬라이더·compare.png 위쪽: 사진을 f배로 줄이고 box도 f배 (display_pair → scale_regions)
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ACTION_KO = {"erase": "지우기", "erase_text": "글자만 지우기", "replace": "새로 생성", "blur": "블러", "fake_qr": "가짜 QR"}
ACTION_EN = {"erase": "erase", "erase_text": "text erase", "replace": "new", "blur": "blur", "fake_qr": "fake QR"}
COLORS = [(230, 50, 50), (40, 120, 230), (20, 160, 80), (150, 60, 200), (245, 140, 0), (0, 170, 190)]


def changed_regions(records: Sequence[dict], names: Optional[dict[int, str]] = None) -> list[dict]:
    """[{id, tag(그림 안 짧은 표시, ASCII), name(설명용 이름), applied, box}]. names: id → 이름 (직접 고른 영역 '직접 1')."""
    names = names or {}
    out = []
    for r in records:
        if not r.get("box") or r.get("applied") in (None, "none"):
            continue
        k = len(out)
        name = names.get(r["id"], f"#{r['id']}")
        tag = f"M{name.split()[-1]}" if r["id"] in names else f"#{r['id']}"
        out.append({"id": r["id"], "tag": tag, "name": name, "applied": r["applied"], "box": list(r["box"]),
                    "color": COLORS[k % len(COLORS)]})
    return out


def caption(reg: dict, korean: bool = True) -> str:
    act = (ACTION_KO if korean else ACTION_EN).get(reg["applied"], reg["applied"])
    return f"{reg['name'] if korean else reg['tag']} {act}"


def _font(size: int, path: Optional[str] = None):
    if path:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def check_same_size(before: np.ndarray, after: np.ndarray) -> None:
    """처리 전·후는 같은 좌표계(원본 해상도)여야 한다. 크기가 다르면 확대 그림이 서로 다른 곳을 보여 주므로 멈춘다."""
    if before.shape[:2] != after.shape[:2]:
        raise ValueError(f"처리 전 {before.shape[1]}x{before.shape[0]} 와 처리 후 {after.shape[1]}x{after.shape[0]} 크기가 달라요")


def scale_regions(regions: Sequence[dict], f: float) -> list[dict]:
    """원본 좌표 box → 표시 크기 좌표 (f = 표시 폭 / 원본 폭)."""
    return [{**r, "box": [v * f for v in r["box"]]} for r in regions]


def display_pair(before: np.ndarray, after: np.ndarray, regions: Sequence[dict],
                 f: float) -> tuple[Image.Image, Image.Image, list[dict]]:
    """슬라이더·compare.png 공용: 원본 해상도 전·후를 f배로 줄이고, 줄인 처리 후 사진에 바뀐 곳 테두리.
    반환 (처리 전, 테두리 그린 처리 후, 표시 좌표 regions)."""
    check_same_size(before, after)
    H, W = before.shape[:2]
    size = (max(1, round(W * f)), max(1, round(H * f)))
    b = Image.fromarray(before).resize(size, Image.LANCZOS) if f != 1 else Image.fromarray(before).copy()
    a = Image.fromarray(after).resize(size, Image.LANCZOS) if f != 1 else Image.fromarray(after).copy()
    shown = scale_regions(regions, size[0] / W)
    return b, mark_changes(a, shown), shown


def fit_factor(before: np.ndarray, max_side: int) -> float:
    H, W = before.shape[:2]
    return min(1.0, max_side / max(W, H))


def mark_changes(after: np.ndarray | Image.Image, regions: Sequence[dict]) -> Image.Image:
    """처리 후 사진에 바뀐 곳마다 색 테두리 + 짧은 번호(ASCII). regions의 box는 이 사진 크기 좌표여야 한다."""
    img = (after if isinstance(after, Image.Image) else Image.fromarray(after)).convert("RGB").copy()
    d = ImageDraw.Draw(img)
    lw = max(3, img.width // 300)
    font = _font(max(16, img.width // 50))
    for r in regions:
        x1, y1, x2, y2 = r["box"]
        d.rectangle([x1 - lw, y1 - lw, x2 + lw, y2 + lw], outline=r["color"], width=lw)
        l, t, rr, b = d.textbbox((0, 0), r["tag"], font=font)
        ty = y1 - lw - (b - t) - 8 if y1 - lw - (b - t) - 8 >= 0 else y2 + lw + 2
        d.rectangle([x1 - lw, ty, x1 - lw + rr - l + 8, ty + b - t + 6], fill=r["color"])
        d.text((x1 - lw + 4, ty + 3 - t), r["tag"], fill=(255, 255, 255), font=font)
    return img


def crop_box(box: Sequence[float], W: int, H: int, context: float = 0.5,
             min_aspect: float = 0.75) -> tuple[int, int, int, int]:
    """바뀐 곳 + 주변 여유. 너무 길쭉하면 짧은 쪽을 넓혀 가로/세로 비 min_aspect~1/min_aspect로 (확대 그림이
    한쪽으로 길면 화면 썸네일이 가운데만 잘라 보여 주므로). 사진 밖으로 나가면 안쪽으로 민다."""
    x1, y1, x2, y2 = box
    pad = max(x2 - x1, y2 - y1) * context + 8
    x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    w, h = x2 - x1, y2 - y1
    if w < h * min_aspect:
        g = (h * min_aspect - w) / 2
        x1, x2 = x1 - g, x2 + g
    elif h < w * min_aspect:
        g = (w * min_aspect - h) / 2
        y1, y2 = y1 - g, y2 + g

    def fit(a: float, b: float, n: int) -> tuple[int, int]:
        if b - a >= n:
            return 0, n
        if a < 0:
            a, b = 0, b - a
        if b > n:
            a, b = a - (b - n), n
        return max(0, int(a)), min(n, int(round(b)))
    cx1, cx2 = fit(x1, x2, W)
    cy1, cy2 = fit(y1, y2, H)
    return cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)


def zoom_crops(before: np.ndarray, after: np.ndarray, regions: Sequence[dict],
               context: float = 0.5) -> list[tuple[tuple[int, int, int, int], np.ndarray, np.ndarray, dict]]:
    """바뀐 곳마다 (잘라낸 상자, 처리 전 조각, 처리 후 조각, region). 전·후 모두 같은 원본 좌표 상자로 자른다."""
    check_same_size(before, after)
    H, W = before.shape[:2]
    out = []
    for r in regions:
        cb = crop_box(r["box"], W, H, context)
        out.append((cb, before[cb[1]:cb[3], cb[0]:cb[2]], after[cb[1]:cb[3], cb[0]:cb[2]], r))
    return out


def zoom_pairs(before: np.ndarray, after: np.ndarray, regions: Sequence[dict], height: int = 240,
               context: float = 0.5) -> list[tuple[Image.Image, dict]]:
    """바뀐 곳마다 (처리 전 | 처리 후) 확대 그림. 각 칸 왼쪽 위에 before / after 표시, 처리 후 칸은 색 테두리."""
    out = []
    font = _font(max(12, height // 14))
    for cb, bc, ac, r in zoom_crops(before, after, regions, context):
        a, b = Image.fromarray(bc), Image.fromarray(ac)
        f = height / max(1, a.height)
        size = (max(1, round(a.width * f)), height)
        a, b = a.resize(size, Image.LANCZOS), b.resize(size, Image.LANCZOS)
        pair = Image.new("RGB", (size[0] * 2 + 6, height), (255, 255, 255))
        pair.paste(a, (0, 0))
        pair.paste(b, (size[0] + 6, 0))
        d = ImageDraw.Draw(pair)
        d.rectangle([size[0] + 6, 0, pair.width - 1, height - 1], outline=r["color"], width=3)
        for x, word in ((0, "before"), (size[0] + 6, "after")):
            l, t, rr, bb = d.textbbox((0, 0), word, font=font)
            d.rectangle([x + 3, 3, x + 3 + rr - l + 8, 3 + bb - t + 6], fill=(0, 0, 0))
            d.text((x + 7, 6 - t), word, fill=(255, 255, 255), font=font)
        out.append((pair, {**r, "crop": cb}))
    return out


def compare_sheet(before: np.ndarray, after: np.ndarray, regions: Sequence[dict], titles: tuple[str, str],
                  width: int = 1600, font_path: Optional[str] = None, korean: bool = False,
                  per_row: int = 4) -> Image.Image:
    """위: 처리 전 | 처리 후(바뀐 곳 테두리) / 아래: 바뀐 곳 확대(전|후) 줄, 한 줄 최대 per_row개."""
    half = width // 2
    b, a, _ = display_pair(before, after, regions, half / before.shape[1])     # 슬라이더와 같은 변환
    if a.width != half:                                                       # 반올림 차이 보정 (1px)
        b, a = b.resize((half, b.height)), a.resize((half, a.height))
    h = b.height
    font = _font(max(16, width // 60), font_path)
    small = _font(max(14, width // 80), font_path)
    head = max(40, width // 30)
    pairs = zoom_pairs(before, after, regions)
    cell_w = (width - 10 * (per_row + 1)) // per_row
    rows = (len(pairs) + per_row - 1) // per_row
    cell_h = 0
    fitted = []
    for img, r in pairs:
        f = min(cell_w / img.width, 1.0)
        img = img.resize((max(1, round(img.width * f)), max(1, round(img.height * f))), Image.LANCZOS)
        fitted.append((img, r))
        cell_h = max(cell_h, img.height)
    cap_h = 30
    zoom_h = (rows * (cell_h + cap_h + 10) + 10 + head) if pairs else 0
    canvas = Image.new("RGB", (half * 2, head + h + zoom_h), (255, 255, 255))
    canvas.paste(b, (0, head))
    canvas.paste(a, (half, head))
    d = ImageDraw.Draw(canvas)
    d.text((10, head // 4), titles[0], fill=(0, 0, 0), font=font)
    d.text((half + 10, head // 4), titles[1], fill=(0, 0, 0), font=font)
    if pairs:
        y0 = head + h + 10
        d.text((10, y0), "바뀐 곳 확대 (처리 전 | 처리 후)" if korean else "Changed areas (before | after)",
               fill=(0, 0, 0), font=font)
        y0 += head - 10
        for k, (img, r) in enumerate(fitted):
            row, col = divmod(k, per_row)
            x = 10 + col * (cell_w + 10)
            y = y0 + row * (cell_h + cap_h + 10)
            canvas.paste(img, (x, y))
            d.text((x, y + img.height + 4), caption(r, korean), fill=r["color"], font=small)
    return canvas

