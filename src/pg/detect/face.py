"""1단계: YuNet(cv2.FaceDetectorYN)으로 얼굴 탐지. class = face, 기준값은 classes.face.det_threshold."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from pg.detect.boxes import clip_box, next_id, round_box
from pg.schema import Element

# (RGB 배열, 기준값, face 설정) → [(상자, 확신도)]
Detector = Callable[[np.ndarray, float, dict], list[tuple[list[float], float]]]


def _yunet(rgb: np.ndarray, score_th: float, fcfg: dict) -> list[tuple[list[float], float]]:
    from pg.models import yunet_detect
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    return yunet_detect(fcfg.get("model", "models/yunet.onnx"), bgr, score_th,
                        fcfg.get("nms", 0.3), fcfg.get("top_k", 50))


class FaceStage:
    name = "face"

    def __init__(self, detector: Optional[Detector] = None):
        self.detector = detector or _yunet
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        th = cfg["classes"]["face"]["det_threshold"]
        img = Image.open(image_path).convert("RGB")
        W, H = img.size
        out = list(elements)
        nid = next_id(out)
        for box, score in self.detector(np.asarray(img), th, cfg.get("face", {}) or {}):
            if score < th:
                continue
            b = clip_box(box, W, H)
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                continue
            out.append(Element(id=nid, cls="face", source="face", bbox=round_box(b), det_conf=round(float(score), 4)))
            nid += 1
        return out
