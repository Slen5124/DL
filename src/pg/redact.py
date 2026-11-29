"""발표용 가림: '처리 전' 사진에 찍힌 실제 개인정보를 회색 상자 + 작은 글씨 "실제 정보 가림"으로 덮는다.

처리 전 사진을 보여 주는 그림(make_story 패널, compare.png, 발표용 내보내기)에만 쓴다. 처리 후 사진(safe.jpg),
analysis.json·report.json 같은 시스템 결과 파일은 건드리지 않는다 (가린 그림은 항상 새 이미지).

가리는 것 (config slides):
  - 줄 단위 (text_lines): 이름, 휴대폰(가려진 번호 포함), 카드번호·가려진 카드번호, 주민번호, 예약번호,
    결제 카드의 숫자 줄·이름 줄(card_digits·card_name), 날짜·금액이 아닌 숫자 8자리 이상(digits),
    문서류(slides.address_classes)의 주소 줄(도로명·동호수·동 이름)
  - 줄 위치를 모르면 요소 상자: 위 정보(신원 정보 종류)가 나왔는데 가릴 줄을 하나도 못 찾은 요소
  - 번호판(slides.plate_classes): 확정·추정 등급이면 판 영역 전체 (SAM 윤곽이 있으면 윤곽의 상자, 없으면 요소 상자).
    모르는 사람 차의 번호는 우리 점수에서 신원 정보(vehicle_plate). 약한 후보는 가리지 않음
  - 얼굴: slides.redact_faces(또는 --redact-faces)일 때만
가리지 않는 것: 원래 공개된 정보 — slides.public_classes(간판·도로명주소판·정류장·동호수판) 전체와
  가게 전화(지역번호·대표번호·라벨 뒤 번호), 영수증 가게 이름·가게 주소 (무엇이 위험했는지 보여야 하므로)

좌표: 요소 상자·줄 다각형은 작업 사본 기준. 다른 해상도 그림에는 factor(그림 폭 / 작업 폭)를 곱한다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pg.config import project_path
from pg.schema import Element

ID_PATTERNS = {"name", "card_number", "card_masked", "rrn", "booking_ref", "waybill"}
ADDRESS_PATTERNS = {"road_address", "apt_unit", "dong"}
PHONE_PATTERNS = {"phone_full", "phone_partial"}
ID_REASONS = {"card_digits", "card_name", "digits"}          # lines.line_reason 중 신원 쪽
ID_INFO = {"name", "phone_full", "phone_partial", "card_masked", "critical_id", "booking_ref", "waybill"}
ADDRESS_INFO = {"exact_address", "unit_number"}
DEFAULTS = {
    "redact_before": True, "redact_faces": False,
    "public_classes": ["shop_sign", "address_sign", "transit_sign", "apt_unit"],
    "plate_classes": ["license_plate"],
    "address_classes": ["parcel_mail", "delivery_sticker", "screen", "ticket", "medicine", "id_badge",
                        "id_document", "payment_card"],
    "pad_px": 3, "color": [128, 128, 128], "label": "실제 정보 가림", "label_en": "redacted",
}


def scfg(cfg: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {**DEFAULTS, **(((cfg or {}).get("slides", {})) or {})}


def _is_mobile(hit) -> bool:
    from pg.verify.patterns import phone_kind
    return phone_kind(hit) == "mobile"


def line_redact_reason(text: str, reason: str, cls: str, cfg: dict[str, Any]) -> str:
    """줄 하나를 가릴 이유 (정보 종류 이름, 원문 아님). 가리지 않으면 ""."""
    from pg.info import pattern_opts
    from pg.verify.patterns import find_patterns
    s = scfg(cfg)
    for h in (find_patterns(text, **pattern_opts(cfg)) if text and text.strip() else []):
        if h.type in ID_PATTERNS:
            return h.type
        if h.type in PHONE_PATTERNS and _is_mobile(h):
            return "mobile"                                 # 지역번호·대표번호(가게 전화)는 가리지 않음
        if h.type in ADDRESS_PATTERNS and cls in s["address_classes"]:
            return "address"
    return reason if reason in ID_REASONS else ""


def _poly_box(poly: Sequence[Sequence[float]]) -> Optional[list[float]]:
    if not poly or len(poly) < 2:
        return None
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


# 정보 종류 → 그 정보를 덮었다고 볼 줄 이유. 빈 집합(핵심 신분 정보)은 줄로 덮을 수 없음 → 요소 상자
COVERED_BY = {"name": {"name"}, "phone_full": {"mobile"}, "phone_partial": {"mobile"},
              "card_masked": {"card_masked", "card_number", "card_digits", "digits"}, "booking_ref": {"booking_ref"},
              "waybill": {"waybill", "digits"},
              "critical_id": set(), "exact_address": {"address"}, "unit_number": {"address"}}


def _element_needs_box(e: Element, cfg: dict[str, Any], line_whys: set[str]) -> str:
    """요소 상자를 가릴지: 신원 정보(또는 문서류 주소)가 나왔는데 그 정보를 덮는 줄을 못 찾았으면 그 종류.
    (예: 이름이 있다고 가정된 택배 송장에서 이름 줄을 못 찾음, 신분증, 줄 기록이 없는 예전 파일)"""
    from pg.info import element_info
    s = scfg(cfg)
    try:
        items = element_info(e, cfg)
    except Exception:                                       # 예전 파일 등 계산이 안 되면 글자 패턴만 본다
        items = []
    for t, _v, _c in items:
        if t in ID_INFO or (t in ADDRESS_INFO and e.cls in s["address_classes"]):
            if not (COVERED_BY.get(t, set()) & line_whys):
                return t
    # element_info는 휴대폰을 클래스에 따라 위치 단서로 보기도 한다 → 글자에서 신원 정보가 나오면 가림
    why = line_redact_reason(e.ocr_text, "", e.cls, cfg)
    if why and not line_whys:
        return why
    return ""


def outline_box(e: Element, base_dir: Optional[Path] = None) -> Optional[list[float]]:
    """SAM 윤곽(masks/…_outline.png, 작업 사본 좌표)이 있으면 그 윤곽의 상자. 상대 경로는 base_dir(사진 폴더) 기준."""
    from pg.segment import outline_path
    if not e.mask:
        return None
    m = Path(e.mask)
    if not m.is_absolute() and base_dir is not None:
        m = Path(base_dir) / m
    p = outline_path(Element(e.id, e.cls, e.source, e.bbox, mask=str(m)))
    if p is None or not p.is_file():
        return None
    with Image.open(p) as im:
        a = np.asarray(im.convert("L")) >= 128
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _tier(e: Element, cfg: dict[str, Any]) -> str:
    if e.risk_tier:
        return e.risk_tier
    from pg.info import risk_tier
    try:
        return risk_tier(e, cfg)
    except Exception:
        return "weak"


def redact_boxes(elements: Iterable[Element | dict], cfg: dict[str, Any],
                 faces: Optional[bool] = None, base_dir: Optional[Path] = None) -> list[dict]:
    """가릴 상자 [{box: 작업 좌표 [x1,y1,x2,y2], why: 정보 종류, id}]. 원문은 담지 않는다.
    base_dir: analysis.json의 상대 마스크 경로(번호판 SAM 윤곽)를 찾을 사진 폴더."""
    s = scfg(cfg)
    faces = bool(s["redact_faces"]) if faces is None else faces
    out: list[dict] = []
    for e in elements:
        if isinstance(e, dict):
            e = Element.from_dict(e)
        if e.cls == "face":
            if faces and e.bbox:
                out.append({"box": list(e.bbox), "why": "face", "id": e.id})
            continue
        if e.cls in s["plate_classes"]:
            if e.bbox and _tier(e, cfg) in ("confirmed", "inferred"):     # 약한 후보는 가리지 않음
                out.append({"box": outline_box(e, base_dir) or list(e.bbox), "why": "vehicle_plate", "id": e.id})
            continue
        if e.cls in s["public_classes"] or e.source == "manual" or not e.bbox:
            continue
        whys: set[str] = set()
        for l in e.text_lines:
            why = line_redact_reason(l.text, l.reason if l.sensitive else "", e.cls, cfg)
            b = _poly_box(l.polygon)
            if why and b:
                out.append({"box": b, "why": why, "id": e.id})
                whys.add(why)
        why = _element_needs_box(e, cfg, whys)
        if why:
            out.append({"box": list(e.bbox), "why": why, "id": e.id})
    return merge_boxes(out, float(s["pad_px"]))


def merge_boxes(boxes: list[dict], pad: float) -> list[dict]:
    """여유(pad)를 더하고 서로 겹치는 상자는 하나로 (영수증의 붙은 줄 여러 개 → 상자 하나, 글씨도 하나)."""
    items = [{**b, "box": [b["box"][0] - pad, b["box"][1] - pad, b["box"][2] + pad, b["box"][3] + pad]}
             for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i]["box"], items[j]["box"]
                if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                    items[i] = {**items[i], "box": [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]),
                                                    max(a[3], b[3])],
                                "why": ",".join(sorted(set(items[i]["why"].split(",")) | {items[j]["why"]}))}
                    del items[j]
                    changed = True
                    break
            if changed:
                break
    return items


def _font(cfg: dict[str, Any], size: int) -> tuple[Any, bool]:
    path = project_path(((cfg.get("process", {}) or {}).get("output", {}) or {}).get(
        "font", "models/fonts/NanumGothic.ttf"))
    if Path(path).exists():
        try:
            return ImageFont.truetype(str(path), size), True
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size), False
    except TypeError:
        return ImageFont.load_default(), False


def apply_redaction(img: Image.Image | np.ndarray, boxes: Sequence[dict], factor: float,
                    cfg: dict[str, Any]) -> Image.Image:
    """그림 복사본에 회색 상자 + 작은 글씨. factor: 그림 좌표 / 작업 좌표 (원본 해상도면 1/scale).
    넘겨받은 그림은 바꾸지 않는다."""
    s = scfg(cfg)
    out = (img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))).convert("RGB").copy()
    if not boxes:
        return out
    d = ImageDraw.Draw(out)
    color = tuple(int(v) for v in s["color"])
    for b in boxes:
        x1, y1, x2, y2 = [v * factor for v in b["box"]]
        x1, y1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        x2, y2 = min(out.width, int(np.ceil(x2))), min(out.height, int(np.ceil(y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        d.rectangle([x1, y1, x2 - 1, y2 - 1], fill=color)
        bw, bh = x2 - x1, y2 - y1
        size = int(max(9, min(18, bh * 0.55)))
        while size >= 8:                                    # 상자 안에 들어가는 크기로 (안 들어가면 생략)
            font, korean = _font(cfg, size)
            label = s["label"] if korean else s["label_en"]
            l, t, r, bb = d.textbbox((0, 0), label, font=font)
            if r - l + 4 <= bw and bb - t + 2 <= bh:
                d.text((x1 + (bw - (r - l)) / 2 - l, y1 + (bh - (bb - t)) / 2 - t), label,
                       fill=(255, 255, 255), font=font)
                break
            size -= 1
    return out


def redact_image(img: Image.Image | np.ndarray, elements: Iterable[Element | dict], cfg: dict[str, Any],
                 factor: float = 1.0, faces: Optional[bool] = None) -> Image.Image:
    return apply_redaction(img, redact_boxes(elements, cfg, faces), factor, cfg)
