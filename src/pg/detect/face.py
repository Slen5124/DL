"""1단계: YuNet(cv2.FaceDetectorYN)으로 얼굴 탐지. class = face, 기준값은 classes.face.det_threshold.

오탐(둥근 표지판·로고 등) 2차 확인 (config faces.check). 실패한 얼굴은 지우지 않고 약한 후보(유지)로 남긴다:
  clip_agree=False, clip_label="face_check:<사유>" → info.element_info가 얼굴 정보를 만들지 않음 → weak.
  1) 눈·코·입 5점 위치: 눈 거리/상자 폭, 코가 두 눈 사이·눈 선 아래, 입이 코 아래, 상자 비율
  2) CLIP: '사람 얼굴' 문장들 vs '둥근 표지판·로고·시계…' 문장들 중 확률 합이 큰 쪽
  CLIP을 못 쓰면(모델 없음 등) 2)는 건너뛰고 경고만 남긴다. 통과하면 clip_agree=True.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image

from pg.detect.boxes import clip_box, expand_box, next_id, round_box
from pg.schema import Element

# (RGB 배열, 기준값, face 설정) → [(상자, 확신도[, 5점])]
Detector = Callable[[np.ndarray, float, dict], list[tuple]]
Scorer = Callable[[Sequence[Image.Image], Sequence[str]], np.ndarray]


def _yunet(rgb: np.ndarray, score_th: float, fcfg: dict) -> list[tuple]:
    from pg.models import yunet_detect
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    return yunet_detect(fcfg.get("model", "models/yunet.onnx"), bgr, score_th,
                        fcfg.get("nms", 0.3), fcfg.get("top_k", 50))


def _check_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return ((cfg.get("faces", {}) or {}).get("check", {}) or {})


def landmarks_ok(box: Sequence[float], lm: Optional[Sequence[Sequence[float]]], cfg: dict[str, Any]) -> tuple[bool, str]:
    """YuNet 5점 [눈, 눈, 코끝, 입, 입]으로 얼굴 모양 확인. 점이 없으면 통과 (확인할 수 없음).
    고개 기울기는 두 눈을 잇는 선 기준으로 돌려서 본다."""
    c = _check_cfg(cfg)
    w, h = box[2] - box[0], box[3] - box[1]
    lo, hi = c.get("aspect", [0.6, 1.6])
    if h <= 0 or not (lo <= w / h <= hi):
        return False, f"상자 비율 {w / max(h, 1e-6):.2f}"
    if not lm or len(lm) < 5:
        return True, ""
    (ax, ay), (bx, by) = sorted([tuple(lm[0]), tuple(lm[1])])      # 화면 왼쪽 눈, 오른쪽 눈
    nose, m1, m2 = lm[2], lm[3], lm[4]
    d = math.hypot(bx - ax, by - ay)
    lo, hi = c.get("eye_dist", [0.25, 0.65])
    if not (lo <= d / max(w, 1e-6) <= hi):
        return False, f"눈 거리 {d / max(w, 1e-6):.2f}"
    ux, uy = (bx - ax) / d, (by - ay) / d                           # 눈 선 방향
    nx, ny = -uy, ux                                                # 아래쪽(이미지 y 증가) 방향
    if ny < 0:
        nx, ny = -nx, -ny

    def frame(p):                                                   # (눈 선 위 위치 0~1, 눈 선 아래 거리/눈 거리)
        vx, vy = p[0] - ax, p[1] - ay
        return (vx * ux + vy * uy) / d, (vx * nx + vy * ny) / d
    t_nose, down_nose = frame(nose)
    mid = ((m1[0] + m2[0]) / 2, (m1[1] + m2[1]) / 2)
    _, down_mouth = frame(mid)
    m = float(c.get("nose_between", 0.15))
    if not (-m <= t_nose <= 1 + m):
        return False, "코가 두 눈 사이에 없음"
    if down_nose <= 0.05:
        return False, "코가 눈 선 아래에 없음"
    if down_mouth <= down_nose:
        return False, "입이 코 아래에 없음"
    return True, ""


def clip_face_check(crops: Sequence[Image.Image], cfg: dict[str, Any], scorer: Scorer) -> list[tuple[bool, float]]:
    """CLIP: 얼굴 문장 확률 합 vs 얼굴 아님 문장 확률 합. [(얼굴인가, 얼굴 확률)]."""
    from pg.detect.scene import softmax
    c = _check_cfg(cfg)
    pos = list(c.get("clip_face", ["a photo of a human face"]))
    neg = list(c.get("clip_not_face", ["a round traffic sign", "a circular logo"]))
    if not crops:
        return []
    probs = softmax(np.asarray(scorer(list(crops), pos + neg), dtype=float))
    out = []
    for row in probs:
        p = float(row[:len(pos)].sum())
        out.append((p >= float(row[len(pos):].sum()), p))
    return out


class FaceStage:
    name = "face"

    def __init__(self, detector: Optional[Detector] = None, scorer: Optional[Scorer] = None):
        self.detector = detector or _yunet
        self.scorer = scorer
        self.extras: dict[str, Any] = {}

    def __call__(self, image_path: Path, elements: list[Element], cfg: dict[str, Any]) -> list[Element]:
        self.extras = {}
        th = cfg["classes"]["face"]["det_threshold"]
        c = _check_cfg(cfg)
        img = Image.open(image_path).convert("RGB")
        W, H = img.size
        out = list(elements)
        nid = next_id(out)
        new: list[Element] = []
        for det in self.detector(np.asarray(img), th, cfg.get("face", {}) or {}):
            box, score = det[0], det[1]
            lm = det[2] if len(det) > 2 else None
            if score < th:
                continue
            b = clip_box(box, W, H)
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                continue
            e = Element(id=nid, cls="face", source="face", bbox=round_box(b), det_conf=round(float(score), 4))
            if c.get("landmarks", True):
                ok, why = landmarks_ok(b, lm, cfg)
                if not ok:
                    e.clip_agree, e.clip_label = False, f"face_check:landmarks:{why}"
            new.append(e)
            nid += 1
        todo = [e for e in new if e.clip_agree is None]
        if c.get("clip", True) and todo:
            try:
                scorer = self.scorer
                if scorer is None:
                    from pg.detect.scene import default_scorer
                    scorer = default_scorer(cfg)
                crops = [img.crop(tuple(expand_box(e.bbox, float(c.get("clip_expand", 0.2)), W, H))) for e in todo]
                for e, (ok, p) in zip(todo, clip_face_check(crops, cfg, scorer)):
                    e.clip_agree = ok
                    e.clip_label = "face" if ok else f"face_check:clip:{p:.2f}"
            except Exception as ex:                   # CLIP을 못 쓰면 확인 없이 (얼굴로 둠)
                self.extras["warnings"] = [" ".join(f"얼굴 CLIP 확인 건너뜀: {type(ex).__name__}: {ex}".split())[:160]]
        failed = [e for e in new if e.clip_agree is False]
        if new:
            self.extras["note"] = f"얼굴 {len(new)} (확인 실패 → 약한 후보 {len(failed)})"
        return out + new
