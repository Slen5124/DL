"""모델 공용 로더. 처음 쓸 때만 로드하고(lazy) 같은 모델은 한 번만 올린다. GPU가 있으면 GPU.

torch·transformers·cv2·paddle은 함수 안에서 import한다.
그래서 이 패키지들이 없는 PC에서도 나머지 코드와 테스트가 돌아간다.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pg.config import project_path

_CACHE: dict[Any, Any] = {}


def device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_name() -> str:
    try:
        import torch
    except ImportError:
        return "cpu (torch 없음)"
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)}"
    return "cpu"


# ---------------- Grounding DINO ----------------

def get_gdino(model_id: str):
    key = ("gdino", model_id)
    if key not in _CACHE:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device()).eval()
        _CACHE[key] = (proc, model)
    return _CACHE[key]


def gdino_predict(model_id: str, image, text: str, box_threshold: float,
                  text_threshold: float) -> list[tuple[str, list[float], float]]:
    """이미지 한 장 + 프롬프트 문장 → [(찾은 문구, [x1,y1,x2,y2], 확신도)]."""
    import inspect

    import torch
    proc, model = get_gdino(model_id)
    inputs = proc(images=image, text=text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model(**inputs)
    fn = proc.post_process_grounded_object_detection
    params = inspect.signature(fn).parameters
    kw: dict[str, Any] = {"text_threshold": text_threshold, "target_sizes": [image.size[::-1]]}
    # transformers 버전에 따라 이름이 다름 (예전 box_threshold → 새 threshold)
    kw["threshold" if "threshold" in params else "box_threshold"] = box_threshold
    res = fn(outputs, input_ids=inputs.input_ids, **kw)[0]
    labels = res.get("text_labels")
    if labels is None:
        labels = res.get("labels")       # 예전 버전은 여기에 문구(str)가 들어 있음
    labels = [] if labels is None else list(labels)
    boxes = res["boxes"].float().cpu().tolist()
    scores = res["scores"].float().cpu().tolist()
    return [(lab, box, sc) for lab, box, sc in zip(labels, boxes, scores) if isinstance(lab, str)]


# ---------------- CLIP ----------------

def get_clip(model_id: str):
    key = ("clip", model_id)
    if key not in _CACHE:
        from transformers import CLIPModel, CLIPProcessor
        proc = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id).to(device()).eval()
        _CACHE[key] = (proc, model)
    return _CACHE[key]


def clip_logits(model_id: str, images: Sequence, texts: Sequence[str], batch: int = 32) -> np.ndarray:
    """이미지 N장 × 문장 T개 유사도 logit (N, T). softmax는 부르는 쪽에서."""
    import torch
    if len(images) == 0:
        return np.zeros((0, len(texts)), dtype=np.float32)
    proc, model = get_clip(model_id)
    out = []
    for i in range(0, len(images), batch):
        inputs = proc(text=list(texts), images=list(images[i:i + batch]), return_tensors="pt",
                      padding=True, truncation=True).to(model.device)
        with torch.inference_mode():
            logits = model(**inputs).logits_per_image
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out, axis=0)


# ---------------- YuNet ----------------

def yunet_detect(model_path: str | Path, bgr: np.ndarray, score_th: float, nms: float,
                 top_k: int) -> list[tuple[list[float], float]]:
    import cv2
    path = project_path(model_path)
    key = ("yunet", str(path))
    if key not in _CACHE:
        if not path.exists():
            raise FileNotFoundError(f"{path} 없음 → python scripts/download_models.py 로 받으세요")
        _CACHE[key] = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_th, nms, top_k)
    det = _CACHE[key]
    h, w = bgr.shape[:2]
    det.setInputSize((w, h))
    det.setScoreThreshold(score_th)
    _, faces = det.detect(bgr)
    if faces is None:
        return []
    return [([float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3])], float(f[14])) for f in faces]


# ---------------- PaddleOCR 3.x ----------------

def paddle_options(o: dict | None = None) -> dict[str, Any]:
    """config ocr → PaddleOCR 인자 (파드에서 검증된 설정 + 속도 설정)."""
    o = o or {}
    kw: dict[str, Any] = dict(
        lang=o.get("lang", "korean"),
        enable_mkldnn=False,                  # CPU oneDNN 버그 회피 (파드에서 확인)
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        cpu_threads=int(o.get("cpu_threads") or os.cpu_count() or 1),
    )
    if o.get("det_model"):
        kw["text_detection_model_name"] = o["det_model"]
    if o.get("rec_model"):
        kw["text_recognition_model_name"] = o["rec_model"]
    return kw


def get_paddle_ocr(o: dict | None = None):
    o = o or {}
    kw = paddle_options(o)
    key = ("paddleocr", tuple(sorted(kw.items())))
    if key not in _CACHE:
        # import 전에 설정해야 먹힌다. 모델 캐시를 파드 홈(~/.paddlex)이 아니라 프로젝트 폴더 안에 둔다.
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(project_path(o.get("cache_dir", "paddle_cache"))))
        from paddleocr import PaddleOCR
        _CACHE[key] = PaddleOCR(**kw)
    return _CACHE[key]


def _as_list(v) -> list:
    return [] if v is None else list(v)


def _res_dict(r) -> Any:
    try:
        r["rec_texts"]
        return r
    except (KeyError, TypeError, IndexError):
        pass
    j = getattr(r, "json", None)
    if callable(j):
        j = j()
    if isinstance(j, dict):
        return j.get("res", j)
    return {}


def paddle_ocr_batch(crops_rgb: Sequence[np.ndarray], o: dict | None = None) -> list[list[tuple[list, str, float]]]:
    """자른 이미지 여러 장을 predict 한 번에 → 사진마다 [(다각형, 글자, 확신도)]."""
    if len(crops_rgb) == 0:
        return []
    ocr = get_paddle_ocr(o)
    bgrs = [np.ascontiguousarray(c[:, :, ::-1]) for c in crops_rgb]
    results = ocr.predict(bgrs)
    out = []
    for r in results:
        d = _res_dict(r)
        texts = _as_list(d.get("rec_texts"))
        scores = _as_list(d.get("rec_scores"))
        polys = d.get("rec_polys")
        polys = _as_list(polys if polys is not None else d.get("dt_polys"))
        out.append([(np.asarray(p, dtype=float).tolist(), str(t), float(s))
                    for p, t, s in zip(polys, texts, scores) if str(t).strip()])
    return out
