"""품질 검사·재평가.

- 후보 검사: 지우기·교체한 영역을 다시 OCR. 마스크와 절반 이상 겹치는 줄 중에
  확신도 ≥ qa.ocr_min_conf 이고 글자(한글·영문·숫자) ≥ qa.min_chars 인 줄이 있으면 탈락.
- 후보 선택: 통과한 것 중 경계 이음새 점수가 가장 낮은 것 → 같으면 잔여 확신도가 낮은 것.
- 재평가: 처리한 사진 전체를 2단계로 다시 분석해, 처리한 요소 자리에서 정보가 다시 잡히는지 확인.
  (글자에서 읽힌 정보만 '다시 잡힘'. 추정 위험 항목은 세지 않음 → 빈 판이 다시 탐지돼도 재시도하지 않음)
- 가짜 글자 검사: SD 후보(빈 간판·빈 종이·빈 카드·새 얼굴)에 글자 위치 찾기만 돌려, 점수 det_score 이상 상자의
  마스크 안 면적 합이 area_sum 이상이거나 상자 하나가 area_one 이상이면 탈락. LaMa에는 쓰지 않음.
- 새로 발견: 재분석 요소 중 처리한 곳·원래 요소 어디와도 겹치지 않는 확정·추정 요소 (기록만).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from pg.detect.boxes import containment, iou
from pg.info import element_info
from pg.mask import dilate
from pg.process.masks import Box, Patch, composite_region, crop
from pg.schema import Element

# 자른 RGB 배열 목록 → 사진마다 [(다각형, 글자, 확신도)] (2단계 OcrStage와 같은 형식)
OcrEngine = Callable[[Sequence[np.ndarray]], list[list[tuple[list, str, float]]]]
# 이미지 목록 → 이미지마다 [(다각형, 점수)] (글자 위치 찾기만)
TextDetEngine = Callable[[Sequence[np.ndarray]], list[list[tuple[list, float]]]]


def _qa(cfg: dict[str, Any]) -> dict[str, Any]:
    return ((cfg.get("process", {}) or {}).get("qa", {}) or {})


def count_chars(text: str) -> int:
    return len(re.findall(r"[가-힣A-Za-z0-9]", text))


@dataclass
class RegionCheck:
    fail: bool
    residual: float = 0.0                    # 마스크 안에서 읽힌 줄의 최고 확신도 (글자 수 무관)
    texts: list[str] = field(default_factory=list)


def check_lines(lines, m_crop: np.ndarray, cfg: dict[str, Any]) -> RegionCheck:
    q = _qa(cfg)
    min_conf, min_chars = float(q.get("ocr_min_conf", 0.6)), int(q.get("min_chars", 2))
    overlap = float(q.get("mask_overlap", 0.5))
    h, w = m_crop.shape
    res = RegionCheck(False)
    for poly, text, conf in lines:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x0, x1 = max(0, int(min(xs))), min(w, int(np.ceil(max(xs))))
        y0, y1 = max(0, int(min(ys))), min(h, int(np.ceil(max(ys))))
        if x1 <= x0 or y1 <= y0:
            continue
        if float(m_crop[y0:y1, x0:x1].mean()) < overlap:
            continue                                  # 마스크 밖 원래 글자는 무시
        res.residual = max(res.residual, float(conf))
        if conf >= min_conf and count_chars(text) >= min_chars:
            res.fail = True
            res.texts.append(text)
    return res


def check_patches(img: np.ndarray, m: np.ndarray, patches: Sequence[Patch], ocr: OcrEngine,
                  cfg: dict[str, Any]) -> list[RegionCheck]:
    """여러 후보를 OCR 한 번에 묶어 검사."""
    if not patches:
        return []
    regions = [composite_region(img, p) for p in patches]
    results = ocr(regions)
    return [check_lines(lines, crop(m, p.box), cfg) for lines, p in zip(results, patches)]


@dataclass
class FakeTextCheck:
    fail: bool
    area_sum: float = 0.0                    # 마스크 면적 대비 글자 상자 면적 합
    area_max: float = 0.0                    # 가장 큰 상자 하나


def fake_text_lines(dets, m_crop: np.ndarray, cfg: dict[str, Any]) -> FakeTextCheck:
    f = _qa(cfg).get("fake_text", {}) or {}
    th = float(f.get("det_score", 0.5))
    h, w = m_crop.shape
    marea = float(m_crop.sum())
    if marea <= 0:
        return FakeTextCheck(False)
    total, biggest = 0.0, 0.0
    for poly, score in dets:
        if score < th or len(poly) < 3:
            continue
        canvas = Image.new("L", (w, h), 0)
        ImageDraw.Draw(canvas).polygon([(float(x), float(y)) for x, y in poly], fill=1)
        inter = float((np.asarray(canvas, dtype=bool) & m_crop).sum()) / marea
        total += inter
        biggest = max(biggest, inter)
    fail = total >= float(f.get("area_sum", 0.01)) or biggest >= float(f.get("area_one", 0.004))
    return FakeTextCheck(fail, total, biggest)


def check_fake_text(img: np.ndarray, m: np.ndarray, patches: Sequence[Patch], det: TextDetEngine,
                    cfg: dict[str, Any]) -> list[FakeTextCheck]:
    """여러 후보를 글자 위치 찾기 한 번에 묶어 검사."""
    if not patches:
        return []
    results = det([composite_region(img, p) for p in patches])
    return [fake_text_lines(d, crop(m, p.box), cfg) for d, p in zip(results, patches)]


def seam_score(img: np.ndarray, m: np.ndarray, patch: Patch, width: int = 3) -> float:
    """경계 이음새: 마스크 테두리 안쪽 띠와 바깥쪽 띠의 평균 색 차이 (작을수록 자연스러움)."""
    region = composite_region(img, patch).astype(np.float32)
    mc = crop(m, patch.box)
    outer = dilate(mc, width) & ~mc            # 마스크 바로 바깥 띠 (원래 사진)
    inner = mc & dilate(~mc, width)            # 마스크 바로 안쪽 띠 (새로 채운 부분)
    if not outer.any() or not inner.any():
        return 0.0
    return float(np.linalg.norm(region[inner].mean(axis=0) - region[outer].mean(axis=0)))


def choose_candidate(scored: Sequence[tuple[Any, RegionCheck, float, bool]]) -> Optional[int]:
    """[(후보, 검사 결과, 이음새 점수, 검은 이미지)] → 고른 인덱스. 통과한 것이 없으면 None."""
    ok = [(i, chk, seam) for i, (_, chk, seam, black) in enumerate(scored) if not black and not chk.fail]
    if not ok:
        return None
    return min(ok, key=lambda t: (round(t[2], 3), t[1].residual))[0]


def recaptured(processed: dict[int, Box], new_elements: Sequence[Element], new_scale: float,
               cfg: dict[str, Any], skip: Optional[dict[int, set[str]]] = None) -> dict[int, list[str]]:
    """처리한 요소(id → 원본 좌표 상자) 자리에서 재분석 요소가 정보를 다시 만들면 {id: [정보 type…]}.
    skip: 처리한 요소 id → 무시할 재분석 클래스 (새 얼굴로 바꾼 자리의 얼굴 등)."""
    skip = skip or {}
    q = _qa(cfg)
    iou_th, cont_th = float(q.get("recapture_iou", 0.3)), float(q.get("recapture_contain", 0.5))
    s = 1.0 / new_scale if new_scale else 1.0
    out: dict[int, list[str]] = {}
    for ne in new_elements:
        if not ne.bbox:
            continue
        info = element_info(ne, cfg)
        if not info:
            continue
        nb = [v * s for v in ne.bbox]
        for pid, pb in processed.items():
            if ne.cls in skip.get(pid, set()):
                continue
            if iou(nb, pb) >= iou_th or containment(nb, pb) >= cont_th:
                out.setdefault(pid, [])
                out[pid] += [t for t, _, _ in info if t not in out[pid]]
    return out


def find_new(new_elements: Sequence[Element], new_scale: float, processed: dict[int, Box],
             original: Sequence[Element], scale: float, cfg: dict[str, Any]) -> list[dict]:
    """재분석에서 새로 발견한 요소: 확정·추정 등급이고, 처리한 곳·원래 요소 어디와도 겹치지 않음.
    [{id, class, source, bbox(원본 좌표), tier, info}] — 처리하지 않고 기록만."""
    q = _qa(cfg)
    iou_th, cont_th = float(q.get("recapture_iou", 0.3)), float(q.get("recapture_contain", 0.5))
    s_new = 1.0 / new_scale if new_scale else 1.0
    s_old = 1.0 / scale if scale else 1.0
    known = [list(b) for b in processed.values()]
    known += [[v * s_old for v in e.bbox] for e in original if e.bbox and e.cls != "window_view"]
    out = []
    for ne in new_elements:
        if not ne.bbox or ne.cls == "window_view" or ne.risk_tier not in ("confirmed", "inferred"):
            continue
        nb = [round(v * s_new, 1) for v in ne.bbox]
        if any(iou(nb, kb) >= iou_th or containment(nb, kb) >= cont_th for kb in known):
            continue
        info = sorted({t for t, _, _ in element_info(ne, cfg)})
        out.append({"id": ne.id, "class": ne.cls, "source": ne.source, "bbox": nb, "tier": ne.risk_tier,
                    "info": info})
    return out
