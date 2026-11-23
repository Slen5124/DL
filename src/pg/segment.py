"""SAM 윤곽 마스크: 상자 → 물체 윤곽. 정리·품질 검사(실패하면 상자 마스크로 대체, 사유 기록)·파일 입출력.

모델 호출은 pg.models.sam_segment (transformers SamModel, SAM 1 ViT-B/L/H). 여기는 numpy·cv2만 → 테스트 대상.

흐름 (요소 하나):
  SAM 후보 3장 (점수 높은 순) → 후보마다 검사: 점수, 조각 수, 가장 큰 조각 비율 → 가장 큰 조각만, 구멍 메우기
  → 상자 대비 면적(너무 작음), 상자 밖 비율(넘침) → 통과한 첫 후보 ∪ 그 요소의 글자 다각형(글자가 남지 않게)
  모두 탈락 → None (상자 마스크 사용) + 사유
저장: 2단계 masks/{id:02d}_{cls}_outline.png (작업 사본 크기, 넓히기 전). 쓸 때 sam.dilate_ratio만큼 넓힌다.
analysis.json의 mask 경로는 사진 폴더 기준 상대 경로 → 읽는 쪽(3단계·4단계·재분석)이 resolve_masks로 절대 경로로.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from pg.schema import Element

# (RGB 작업 사본, 상자 목록) → 상자마다 (후보 마스크 (k, H, W) bool, 점수 (k,))
Segmenter = Callable[[np.ndarray, list[list[float]]], list[tuple[np.ndarray, np.ndarray]]]


def _scfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("sam", {}) or {}


def default_segmenter(cfg: dict[str, Any]) -> Segmenter:
    s = _scfg(cfg)
    model_id = s.get("model", "facebook/sam-vit-huge")
    batch = int(s.get("batch", 16))

    def run(rgb: np.ndarray, boxes: list[list[float]]):
        from pg.models import sam_segment
        return sam_segment(model_id, rgb, boxes, batch)
    return run


def sam_classes(cfg: dict[str, Any]) -> set[str]:
    out = set(_scfg(cfg).get("classes", []) or [])
    if ((cfg.get("faces", {}) or {}).get("mask", "ellipse")) == "sam":
        out.add("face")
    return out


def uses_sam(e: Element, cfg: dict[str, Any]) -> bool:
    return bool(_scfg(cfg).get("enabled", True)) and bool(e.bbox) and e.cls in sam_classes(cfg)


# ---------------- 마스크 정리 ----------------

def components(m: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """연결 조각 (8방향). (라벨 지도, [(라벨, 면적)] 면적 큰 순)."""
    import cv2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    comps = sorted(((k, int(stats[k, cv2.CC_STAT_AREA])) for k in range(1, n)), key=lambda t: -t[1])
    return labels, comps


def fill_holes(m: np.ndarray) -> np.ndarray:
    """마스크 안 구멍 메우기 (가장자리에 닿지 않은 배경 조각 = 구멍)."""
    labels, comps = components(~m)
    if not comps:
        return m.copy()
    edge = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
    out = m.copy()
    for k, _ in comps:
        if k not in edge:
            out |= labels == k
    return out


def text_mask(e: Element, size: tuple[int, int]) -> np.ndarray:
    """요소의 글자 다각형 (text_lines 전부, 없으면 text_polygons). 좌표는 size와 같은 공간."""
    W, H = size
    polys = [l.polygon for l in e.text_lines if len(l.polygon) >= 3] or [p for p in e.text_polygons if len(p) >= 3]
    canvas = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(canvas)
    for poly in polys:
        d.polygon([(float(x), float(y)) for x, y in poly], fill=255)
    return np.asarray(canvas) > 0


def _box_mask(box: Sequence[float], size: tuple[int, int], margin: float = 0.0) -> np.ndarray:
    W, H = size
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    m = np.zeros((H, W), bool)
    m[max(0, int(np.floor(y1 - dy))):min(H, int(np.ceil(y2 + dy))),
      max(0, int(np.floor(x1 - dx))):min(W, int(np.ceil(x2 + dx)))] = True
    return m


def check_candidate(m: np.ndarray, score: float, box: Sequence[float], cfg: dict[str, Any]
                    ) -> tuple[Optional[np.ndarray], str]:
    """후보 하나 검사. 통과하면 (가장 큰 조각·구멍 메운 마스크, ""), 아니면 (None, 사유)."""
    s = _scfg(cfg)
    if score < float(s.get("min_score", 0.80)):
        return None, f"점수 {score:.2f} < {float(s.get('min_score', 0.80)):.2f}"
    area = int(m.sum())
    if area == 0:
        return None, "빈 마스크"
    labels, comps = components(m)
    big = [c for c in comps if c[1] >= float(s.get("fragment_min", 0.02)) * area]
    if len(big) > int(s.get("max_fragments", 1)):
        return None, f"조각 {len(big)}개로 흩어짐"
    if comps[0][1] / area < float(s.get("min_largest", 0.85)):
        return None, f"가장 큰 조각 {comps[0][1] / area * 100:.0f}%"
    out = fill_holes(labels == comps[0][0])
    H, W = m.shape
    box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    fill = out.sum() / box_area
    if fill < float(s.get("min_box_fill", 0.20)):
        return None, f"너무 작음 (상자의 {fill * 100:.0f}%)"
    inside = _box_mask(box, (W, H), float(s.get("box_margin", 0.10)))
    outside = (out & ~inside).sum() / max(1, out.sum())
    if outside > float(s.get("max_outside", 0.15)):
        return None, f"상자 밖으로 넘침 ({outside * 100:.0f}%)"
    return out, ""


def clean_outline(masks: np.ndarray, scores: np.ndarray, e: Element, cfg: dict[str, Any]
                  ) -> tuple[Optional[np.ndarray], str]:
    """SAM 후보들 → (윤곽 마스크 또는 None, 메모). 통과한 윤곽에는 요소의 글자 다각형을 합친다 (상자 10% 안만)."""
    order = np.argsort(-np.asarray(scores, dtype=float))
    first_reason = ""
    for k in order:
        m, why = check_candidate(np.asarray(masks[k], bool), float(scores[k]), e.bbox, cfg)
        if m is None:
            first_reason = first_reason or why
            continue
        H, W = m.shape
        t = text_mask(e, (W, H)) & _box_mask(e.bbox, (W, H), float(_scfg(cfg).get("box_margin", 0.10)))
        return m | t, f"윤곽 (후보 {int(k) + 1}, 점수 {float(scores[k]):.2f})"
    return None, first_reason or "후보 없음"


def segment_elements(rgb: np.ndarray, elements: Sequence[Element], cfg: dict[str, Any],
                     segmenter: Optional[Segmenter]) -> dict[int, tuple[Optional[np.ndarray], str]]:
    """SAM 대상 요소마다 (윤곽 또는 None, 메모). SAM을 못 쓰면 전부 None + 사유."""
    targets = [e for e in elements if uses_sam(e, cfg)]
    if not targets:
        return {}
    try:
        res = (segmenter or default_segmenter(cfg))(rgb, [list(e.bbox) for e in targets])
    except Exception as ex:                       # 모델·패키지 문제 → 전부 상자로 (처리는 계속)
        why = " ".join(f"SAM 사용 불가: {type(ex).__name__}: {ex}".split())[:160]
        return {e.id: (None, why) for e in targets}
    return {e.id: clean_outline(masks, scores, e, cfg) for e, (masks, scores) in zip(targets, res)}


# ---------------- 파일 ----------------

def outline_path(e: Element) -> Optional[Path]:
    """요소 마스크 파일 옆의 윤곽 파일 (masks/03_shop_sign.png → masks/03_shop_sign_outline.png)."""
    if not e.mask:
        return None
    p = Path(e.mask)
    return p.with_name(p.stem + "_outline.png")


def save_outline(m: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((m * 255).astype(np.uint8), "L").save(path)


def load_outline(e: Element, size: tuple[int, int]) -> Optional[np.ndarray]:
    """윤곽 마스크를 size(W, H)로 (작업 사본 → 원본은 부드럽게 키운 뒤 0.5 기준). 없거나 상대 경로면 None."""
    p = outline_path(e)
    if p is None or not p.is_absolute() or not p.exists():
        return None
    with Image.open(p) as im:
        g = im.convert("L")
        if g.size != tuple(size):
            g = g.resize(tuple(size), Image.BILINEAR)
        return np.asarray(g) >= 128


def resolve_masks(elements: Sequence[Element], base_dir: Path) -> None:
    """analysis.json의 상대 마스크 경로(masks/…)를 base_dir(사진 폴더) 기준 절대 경로로 (제자리 수정)."""
    for e in elements:
        if e.mask and not Path(e.mask).is_absolute():
            e.mask = str((Path(base_dir) / e.mask).resolve())


def sam_dilate_px(bbox: Optional[Sequence[float]], cfg: dict[str, Any]) -> int:
    s = _scfg(cfg)
    short = min(bbox[2] - bbox[0], bbox[3] - bbox[1]) if bbox else 0.0
    return max(int(s.get("dilate_min_px", 3)), int(round(float(s.get("dilate_ratio", 0.01)) * short)))


# ---------------- 가짜 SAM (테스트·PC 데모) ----------------

def fake_segmenter(inset: float = 0.08, score: float = 0.95) -> Segmenter:
    """상자 안쪽으로 inset만큼 들어간 모서리 둥근 사각형(점수 score), 상자 전체(0.85), 작은 점(0.5) 세 후보."""
    def run(rgb: np.ndarray, boxes: list[list[float]]):
        H, W = rgb.shape[:2]
        out = []
        for b in boxes:
            x1, y1, x2, y2 = b
            dx, dy = (x2 - x1) * inset, (y2 - y1) * inset
            a = Image.new("L", (W, H), 0)
            ImageDraw.Draw(a).rounded_rectangle([x1 + dx, y1 + dy, x2 - dx, y2 - dy],
                                                radius=max(1.0, min(x2 - x1, y2 - y1) * 0.2), fill=255)
            c = Image.new("L", (W, H), 0)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            ImageDraw.Draw(c).ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=255)
            out.append((np.stack([np.asarray(a) > 0, _box_mask(b, (W, H)), np.asarray(c) > 0]),
                        np.array([score, 0.85, 0.5])))
        return out
    return run
