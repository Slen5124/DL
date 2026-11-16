"""1단계: QR·바코드 찾기 + 해독 (OpenCV QRCodeDetector + pyzbar). class = qr_code.

같은 위치(IoU ≥ qr.merge_iou)에서 둘 다 찾으면 하나로 합치고, 해독된 쪽을 우선한다.
pyzbar(시스템 libzbar0)를 못 쓰면 경고만 남기고 OpenCV 결과로 진행한다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from pg.detect.boxes import clip_box, iou, next_id, round_box
from pg.schema import Element

# 코드 하나 = {"box": [x1,y1,x2,y2], "data": 해독 문자열(못 읽으면 ""), "kind": "QRCODE"/"EAN13"/...}
Finder = Callable[[np.ndarray, dict], tuple[list[dict], list[str]]]


def merge_codes(codes: list[dict], iou_th: float) -> list[dict]:
    """해독된 것 먼저, 그다음 겹치는 것은 버린다."""
    ordered = sorted(codes, key=lambda c: 0 if c.get("data") else 1)
    kept: list[dict] = []
    for c in ordered:
        if any(iou(c["box"], k["box"]) >= iou_th for k in kept):
            continue
        kept.append(c)
    return kept


def find_codes(rgb: np.ndarray, qcfg: dict) -> tuple[list[dict], list[str]]:
    """실제 탐지 (cv2 + pyzbar). (코드 목록, 경고 목록)"""
    import cv2
    codes: list[dict] = []
    warnings: list[str] = []
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    try:
        ok, infos, pts, _ = cv2.QRCodeDetector().detectAndDecodeMulti(bgr)
        if ok and pts is not None:
            for info, p in zip(infos, pts):
                p = np.asarray(p).reshape(-1, 2)
                codes.append({"box": [float(p[:, 0].min()), float(p[:, 1].min()),
                                      float(p[:, 0].max()), float(p[:, 1].max())],
                              "data": info or "", "kind": "QRCODE"})
    except cv2.error as ex:
        warnings.append(f"qr(opencv): {ex}".splitlines()[0])

    if qcfg.get("use_pyzbar", True):
        try:
            from pyzbar.pyzbar import decode
            gray = np.ascontiguousarray(rgb.mean(axis=2).astype(np.uint8))
            for o in decode(gray):
                r = o.rect
                codes.append({"box": [float(r.left), float(r.top), float(r.left + r.width), float(r.top + r.height)],
                              "data": o.data.decode("utf-8", "replace"), "kind": str(o.type)})
        except Exception as ex:   # libzbar 없음(ImportError) 등
            warnings.append(f"qr(pyzbar 사용 불가): {type(ex).__name__}: {ex}".splitlines()[0])
    return codes, warnings


class QrStage:
    name = "qr"

    def __init__(self, finder: Optional[Finder] = None):
        self.finder = finder or find_codes
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        qcfg = cfg.get("qr", {}) or {}
        img = Image.open(image_path).convert("RGB")
        W, H = img.size
        codes, warnings = self.finder(np.asarray(img), qcfg)
        if warnings:
            self.extras["warnings"] = warnings
        out = list(elements)
        nid = next_id(out)
        for c in merge_codes(codes, qcfg.get("merge_iou", 0.5)):
            box = clip_box(c["box"], W, H)
            if box[2] - box[0] < 1 or box[3] - box[1] < 1:
                continue
            out.append(Element(id=nid, cls="qr_code", source="qr", bbox=round_box(box), det_conf=1.0,
                               qr_data=c.get("data", "")))
            nid += 1
        return out
