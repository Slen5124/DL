"""처리 하나하나: 블러, 지우기(LaMa/Telea), 교체(SD 1.5 인페인팅), 가짜 QR. 모두 원본 해상도에서 Patch를 만든다.

엔진은 바꿔 끼울 수 있다 (테스트는 가짜 엔진).
- EraseEngine:   (crop_rgb, crop_mask) → crop_rgb
- ReplaceEngine: (image_512 PIL, mask_512 PIL, prompt, negative, seeds) → [(PIL 이미지, 안전필터 걸림)]
- CornerFinder:  (img, box) → 4×2 꼭짓점(원본 좌표) 또는 None
- QrMaker:       (text) → QR 이미지 (H,W,3) uint8 (여백 없이 코드 영역만)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageFilter

from pg.config import project_path
from pg.mask import dilate
from pg.process.masks import Box, Patch, context_box, crop, expand, feather_alpha, mask_box

EraseEngine = Callable[[np.ndarray, np.ndarray], np.ndarray]
ReplaceEngine = Callable[[Image.Image, Image.Image, str, str, Sequence[int]], list[tuple[Image.Image, bool]]]
CornerFinder = Callable[[np.ndarray, Box], Optional[np.ndarray]]
QrMaker = Callable[[str], np.ndarray]


def _pc(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    return ((cfg.get("process", {}) or {}).get(key, {}) or {})


# ---------------- 블러 ----------------

def blur_patch(img: np.ndarray, m: np.ndarray, cfg: dict[str, Any], strength: float = 1.0) -> Optional[Patch]:
    """마스크 영역 블러. 강도 = max(min_sigma, 마스크 짧은 변 × sigma_ratio) × strength. 모자이크 옵션."""
    box = mask_box(m)
    if box is None:
        return None
    b = _pc(cfg, "blur")
    H, W = m.shape
    short = min(box[2] - box[0], box[3] - box[1])
    sigma = max(float(b.get("min_sigma", 6)), short * float(b.get("sigma_ratio", 0.15))) * strength
    feather = int(b.get("feather", 6))
    cb = expand(box, int(3 * sigma) + feather, W, H)
    region = Image.fromarray(crop(img, cb))
    if b.get("mode", "gaussian") == "mosaic":
        block = max(2, int(short / max(1, int(b.get("mosaic_blocks", 8))) * strength))
        small = region.resize((max(1, region.width // block), max(1, region.height // block)), Image.BOX)
        out = small.resize(region.size, Image.NEAREST)
    else:
        out = region.filter(ImageFilter.GaussianBlur(sigma))
    return Patch(cb, np.asarray(out), feather_alpha(crop(m, cb), feather))


# ---------------- 지우기 ----------------

def telea_engine(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import cv2
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    out = cv2.inpaint(bgr, mask.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    return np.ascontiguousarray(out[:, :, ::-1])


def make_erase_engine(cfg: dict[str, Any]) -> tuple[EraseEngine, str]:
    """(엔진, 상태 설명). LaMa 가중치가 없거나 해시가 다르면 사용하지 않고 OpenCV Telea로 대체."""
    e = _pc(cfg, "erase")
    if e.get("engine", "lama") != "lama":
        return telea_engine, "telea (config)"
    from pg.models import lama_inpaint, verify_weights
    ok, msg = verify_weights(e.get("model", "models/big-lama.pt"), e.get("sha256"), e.get("md5"))
    if not ok:
        return telea_engine, f"telea (LaMa 사용 안 함: {msg})"
    path = e.get("model", "models/big-lama.pt")
    return (lambda rgb, mask: lama_inpaint(path, rgb, mask)), f"lama ({msg})"


def erase_patch(img: np.ndarray, m: np.ndarray, engine: EraseEngine, cfg: dict[str, Any]) -> tuple[Optional[Patch], list[int]]:
    """(Patch, 원본 crop 크기 [w, h]). 큰 영역은 max_side로 줄여 지우고 다시 키운다."""
    box = mask_box(m)
    if box is None:
        return None, [0, 0]
    e = _pc(cfg, "erase")
    H, W = m.shape
    cb = context_box(box, W, H, float(e.get("context", 0.5)), int(e.get("min_crop", 128)), square=False)
    rgb, mc = crop(img, cb), crop(m, cb)
    ch, cw = mc.shape
    max_side = int(e.get("max_side", 1024) or 0)
    if max_side and max(cw, ch) > max_side:
        f = max_side / max(cw, ch)
        sw, sh = max(8, round(cw * f)), max(8, round(ch * f))
        small = np.asarray(Image.fromarray(rgb).resize((sw, sh), Image.BICUBIC))
        sm = np.asarray(Image.fromarray(mc.astype(np.uint8) * 255).resize((sw, sh), Image.NEAREST)) > 0
        out = np.asarray(Image.fromarray(engine(small, sm)).resize((cw, ch), Image.BICUBIC))
    else:
        out = engine(rgb, mc)
    return Patch(cb, np.asarray(out, dtype=np.uint8), feather_alpha(mc, int(e.get("feather", 6)))), [cw, ch]


# ---------------- 교체 (SD 1.5 인페인팅) ----------------

@dataclass
class Candidate:
    seed: int
    patch: Patch
    black: bool                         # 안전 필터에 걸렸거나 단색(검은) 이미지 → 탈락
    preview: Optional[np.ndarray] = None  # 후보 crop (저장용)
    flat: bool = False                  # 단색 후보(생성 실패): 가짜 글자 검사 전에 탈락


def flat_candidate(back: np.ndarray, mc: np.ndarray, cfg: dict[str, Any], generated: Optional[np.ndarray] = None) -> bool:
    """생성 실패로 보이는 단색 후보. process.replace.flat:
    마스크 안 평균 밝기 < dark_mean 이고 표준편차 < dark_std (검은 그림, back = 원래 crop 크기로 되돌린 후보),
    또는 생성 그림 전체(generated, 생성 크기 그대로) 표준편차 < any_std (한 가지 색으로 칠해진 그림)."""
    f = (_pc(cfg, "replace").get("flat", {}) or {})
    a = back.astype(np.float32)
    g = (generated if generated is not None else back).astype(np.float32)
    inside = a[mc] if mc.shape == a.shape[:2] and mc.any() else a.reshape(-1, a.shape[-1])
    gray_in = inside.mean(axis=-1)
    if float(gray_in.mean()) < float(f.get("dark_mean", 12)) and float(gray_in.std()) < float(f.get("dark_std", 6)):
        return True
    return float(g.mean(axis=-1).std()) < float(f.get("any_std", 0.0))


def active_lora(cfg: dict[str, Any]) -> Optional[str]:
    """쓸 LoRA 경로: switches.use_lora가 켜져 있고 process.replace.lora_path 폴더가 있을 때만. 없으면 None (기본 SD)."""
    r = _pc(cfg, "replace")
    if not bool((cfg.get("switches", {}) or {}).get("use_lora")):
        return None
    lora = r.get("lora_path")
    if not lora or not project_path(lora).exists():
        return None                     # 학습 전·경로 오류: 기본 SD로 진행
    return str(lora)


def lora_for_class(cls: str, cfg: dict[str, Any]) -> Optional[str]:
    """이 클래스 생성에 쓸 LoRA. process.replace.lora_classes에 없는 클래스(face 등)는 None = 기본 SD."""
    lora = active_lora(cfg)
    classes = _pc(cfg, "replace").get("lora_classes")
    if lora is None or (classes is not None and cls not in set(classes)):
        return None
    return lora


def sd_memory_opts(cfg: dict[str, Any]) -> dict[str, bool]:
    """process.replace의 메모리 절약 옵션 (models._sd_memory_opts)."""
    r = _pc(cfg, "replace")
    return {"attention_slicing": bool(r.get("attention_slicing", False)), "vae_slicing": bool(r.get("vae_slicing", False))}


class SdReplaceEngine:
    """SD 교체 엔진. 그냥 부르면 기본(LoRA 없음), for_class(cls)는 클래스에 맞는 엔진 (lora_for_class)."""

    def __init__(self, cfg: dict[str, Any], sd: Optional[Callable] = None):
        self.cfg = cfg
        self._sd = sd

    def _run(self, lora: Optional[str], image, mask, prompt, negative, seeds):
        sd = self._sd
        if sd is None:
            from pg.models import sd_inpaint as sd
        r = _pc(self.cfg, "replace")
        kw = {}
        if self._sd is None:                     # 진짜 SD만: 파이프라인 같이 쓰기·메모리 옵션 (테스트 가짜 엔진은 예전 인자 그대로)
            kw = {"share": bool(r.get("share_pipeline", False)), "opts": sd_memory_opts(self.cfg)}
        return sd(r.get("model"), image, mask, prompt, negative, seeds, int(r.get("steps", 30)),
                  float(r.get("guidance", 7.5)), lora, float(r.get("lora_scale", 1.0)),
                  safety_checker=bool(r.get("safety_checker", False)), **kw)

    def __call__(self, image, mask, prompt, negative, seeds):
        return self._run(None, image, mask, prompt, negative, seeds)

    def for_class(self, cls: str) -> ReplaceEngine:
        lora = lora_for_class(cls, self.cfg)
        return lambda image, mask, prompt, negative, seeds: self._run(lora, image, mask, prompt, negative, seeds)


def make_replace_engine(cfg: dict[str, Any]) -> ReplaceEngine:
    return SdReplaceEngine(cfg)


def engine_for_class(engine: ReplaceEngine, cls: str) -> ReplaceEngine:
    """클래스별 엔진이 있으면 그것 (LoRA 클래스 규칙), 없으면(테스트 가짜 엔진) 그대로."""
    f = getattr(engine, "for_class", None)
    return f(cls) if callable(f) else engine


def batch_seeds(cfg: dict[str, Any], batch: int) -> list[int]:
    r = _pc(cfg, "replace")
    n = int(r.get("candidates", 3))
    base = int(r.get("seed", 1234)) + batch * n
    return list(range(base, base + n))


def prompts_for(cls: str, cfg: dict[str, Any]) -> tuple[str, str]:
    r = _pc(cfg, "replace")
    p = r.get("prompts", {}) or {}
    neg = r.get("negative", "")
    extra = (r.get("negative_extra", {}) or {}).get(cls)
    if extra:
        neg = f"{neg}, {extra}" if neg else extra
    return p.get(cls, p.get("default", "")), neg


def replace_candidates(img: np.ndarray, m: np.ndarray, cls: str, engine: ReplaceEngine, cfg: dict[str, Any],
                       seeds: Sequence[int], prompt: Optional[str] = None,
                       context: Optional[float] = None) -> tuple[list[Candidate], list[int]]:
    """마스크 주변을 정사각형으로 잘라 size×size로 생성 → 원래 크기로 되돌려 섞어 붙일 후보들, 원본 crop 크기.
    context: 마스크 주변 여유 (없으면 process.replace.context). 작은 얼굴은 넉넉히 → 키워서 생성 → 다시 줄여 붙임."""
    box = mask_box(m)
    if box is None:
        return [], [0, 0]
    r = _pc(cfg, "replace")
    H, W = m.shape
    size = int(r.get("size", 512))
    ctx = float(r.get("context", 0.5)) if context is None else float(context)
    cb = context_box(box, W, H, ctx, int(r.get("min_crop", 128)), square=True)
    rgb, mc = crop(img, cb), crop(m, cb)
    ch, cw = mc.shape
    pil = Image.fromarray(rgb).resize((size, size), Image.BICUBIC)
    mpil = Image.fromarray(dilate(mc, 1).astype(np.uint8) * 255, "L").resize((size, size), Image.NEAREST)
    default_prompt, negative = prompts_for(cls, cfg)
    prompt = prompt or default_prompt                  # 4단계 직접 고른 영역은 사용자가 고른 영어 프롬프트
    alpha = feather_alpha(mc, int(r.get("feather", 8)))
    cands = []
    gen = engine_for_class(engine, cls)
    for s, (im, flagged) in zip(seeds, gen(pil, mpil, prompt, negative, list(seeds))):
        back = np.asarray(im.convert("RGB").resize((cw, ch), Image.LANCZOS), dtype=np.uint8)
        flat = flat_candidate(back, mc, cfg, np.asarray(im.convert("RGB")))
        black = bool(flagged) or flat
        cands.append(Candidate(int(s), Patch(cb, back, alpha), black, preview=back, flat=flat))
    return cands, [cw, ch]


# ---------------- 가짜 QR ----------------

def find_qr_corners(img: np.ndarray, box: Box) -> Optional[np.ndarray]:
    """원본 해상도에서 QR 상자 주변을 다시 검출해 꼭짓점 4개(원본 좌표, 시계방향). 못 찾으면 None."""
    import cv2
    H, W = img.shape[:2]
    pad = int(0.2 * max(box[2] - box[0], box[3] - box[1])) + 4
    cb = expand(box, pad, W, H)
    bgr = np.ascontiguousarray(crop(img, cb)[:, :, ::-1])
    try:
        ok, pts = cv2.QRCodeDetector().detect(bgr)
    except cv2.error:
        return None
    if not ok or pts is None:
        return None
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)[:4]
    if len(pts) != 4:
        return None
    return pts + np.array([cb[0], cb[1]], dtype=np.float32)


def make_qr_image(text: str) -> np.ndarray:
    """무해한 QR (OpenCV 내장 인코더). 여백(흰 테두리)을 잘라 코드 영역만 남긴다 — 꼭짓점이 코드 모서리와 맞게."""
    import cv2
    q = cv2.QRCodeEncoder.create().encode(text)
    q = np.asarray(q)
    if q.ndim == 3:
        q = q[:, :, 0]
    ys, xs = np.nonzero(q < 128)
    q = q[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    big = np.kron(q, np.ones((8, 8), dtype=q.dtype))             # 모듈을 키워 원근 변환 때 선명하게
    return np.repeat(big[:, :, None], 3, axis=2).astype(np.uint8)


def fake_qr_patch(img: np.ndarray, box: Box, cfg: dict[str, Any], corners_fn: CornerFinder,
                  qr_fn: QrMaker) -> tuple[Optional[Patch], str]:
    """원래 QR 위치·기울기에 맞춰 무해한 QR을 원근 변환으로 붙인다. (Patch 또는 None, 사유)"""
    import cv2
    corners = corners_fn(img, box)
    if corners is None:
        return None, "QR 꼭짓점을 찾지 못함"
    H, W = img.shape[:2]
    qr = qr_fn(str(_pc(cfg, "fake_qr").get("text", "https://example.com")))
    qh, qw = qr.shape[:2]
    rb = expand((int(np.floor(corners[:, 0].min())), int(np.floor(corners[:, 1].min())),
                 int(np.ceil(corners[:, 0].max())) + 1, int(np.ceil(corners[:, 1].max())) + 1), 2, W, H)
    dst = (corners - np.array([rb[0], rb[1]], dtype=np.float32)).astype(np.float32)
    src = np.array([[0, 0], [qw, 0], [qw, qh], [0, qh]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    size = (rb[2] - rb[0], rb[3] - rb[1])
    warped = cv2.warpPerspective(qr, M, size, flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    a = cv2.warpPerspective(np.ones((qh, qw), np.float32), M, size, flags=cv2.INTER_LINEAR)
    alpha = dilate(a > 0.5, 1).astype(np.float32)               # 원래 QR 가장자리가 비치지 않게 1픽셀 넓힘
    return Patch(rb, warped.astype(np.uint8), alpha), "ok"
