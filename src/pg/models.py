"""모델 공용 로더. 처음 쓸 때만 로드하고(lazy) 같은 모델은 한 번만 올린다. GPU가 있으면 GPU.

torch·transformers·cv2·paddle은 함수 안에서 import한다.
그래서 이 패키지들이 없는 PC에서도 나머지 코드와 테스트가 돌아간다.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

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


# ---------------- CPU 수·스레드 ----------------

def _affinity_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                       # Windows·macOS
        return os.cpu_count() or 1


def _cgroup_quota(root: Path) -> int | None:
    """cgroup CPU 쿼터 (올림). 없거나 무제한이면 None. v2: cpu.max, v1: cpu.cfs_quota_us / cpu.cfs_period_us."""
    import math
    try:
        f = root / "cpu.max"
        if f.exists():
            quota, period = f.read_text().split()[:2]
            if quota != "max" and int(period) > 0:
                return max(1, math.ceil(int(quota) / int(period)))
            return None
        for d in (root / "cpu", root / "cpu,cpuacct", root):
            q, pr = d / "cpu.cfs_quota_us", d / "cpu.cfs_period_us"
            if q.exists() and pr.exists():
                quota, period = int(q.read_text().strip()), int(pr.read_text().strip())
                if quota > 0 and period > 0:
                    return max(1, math.ceil(quota / period))
                return None
    except (OSError, ValueError):
        return None
    return None


def available_cpus(cgroup_root: str | Path = "/sys/fs/cgroup") -> int:
    """실제로 쓸 수 있는 CPU 수. 컨테이너는 nproc·os.cpu_count()가 호스트 전체(예: 128)를 보여주므로
    cgroup 쿼터(예: 800000/100000 = 8)가 있으면 그 값, 없으면 sched_getaffinity 개수. 최소 1."""
    aff = max(1, _affinity_count())
    q = _cgroup_quota(Path(cgroup_root))
    return max(1, min(q, aff)) if q else aff


def ocr_threads(o: dict | None = None) -> int:
    """PaddleOCR 스레드 수: cpu_threads가 있으면 그 값, 없으면 available_cpus()를 max_threads로 제한."""
    o = o or {}
    if o.get("cpu_threads"):
        return max(1, int(o["cpu_threads"]))
    return max(1, min(available_cpus(), int(o.get("max_threads") or 8)))


THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def limit_threads() -> int:
    """다른 라이브러리가 호스트 CPU 수(128)만큼 스레드를 띄우지 않게 제한. 이미 정해진 환경변수는 존중.
    돌려주는 값: 적용한 스레드 수."""
    n = available_cpus()
    for k in THREAD_ENV:
        os.environ.setdefault(k, str(n))
    n = int(os.environ["OMP_NUM_THREADS"])
    try:
        import torch
        torch.set_num_threads(n)
    except ImportError:
        pass
    return n


def thread_summary(o: dict | None = None) -> str:
    """run_log 시작 줄용: 감지한 CPU 수와 실제 스레드 수."""
    torch_n = "-"
    try:
        import torch
        torch_n = str(torch.get_num_threads())
    except ImportError:
        pass
    return (f"CPU {available_cpus()} (omp {os.environ.get('OMP_NUM_THREADS', '-')}, torch {torch_n}, "
            f"ocr {ocr_threads(o)})")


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


# ---------------- SAM (윤곽 마스크) ----------------

def get_sam(model_id: str):
    """transformers SamModel (SAM 1: facebook/sam-vit-base|large|huge). 설치된 버전 그대로 사용."""
    key = ("sam", model_id)
    if key not in _CACHE:
        from transformers import SamModel, SamProcessor
        proc = SamProcessor.from_pretrained(model_id)
        model = SamModel.from_pretrained(model_id).to(device()).eval()
        _CACHE[key] = (proc, model)
    return _CACHE[key]


def sam_segment(model_id: str, rgb: np.ndarray, boxes: Sequence[Sequence[float]],
                batch: int = 16) -> list[tuple[np.ndarray, np.ndarray]]:
    """사진 한 장 + 상자 여러 개 → 상자마다 (후보 마스크 3장 bool (3, H, W), 예측 품질 점수 (3,)).
    이미지 임베딩은 한 번만 계산하고 상자는 batch개씩 넣는다."""
    import torch
    from PIL import Image
    if len(boxes) == 0:
        return []
    proc, model = get_sam(model_id)
    pil = Image.fromarray(rgb)
    base = proc(images=pil, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        emb = model.get_image_embeddings(base["pixel_values"])
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(0, len(boxes), batch):
        chunk = [[float(v) for v in b] for b in boxes[i:i + batch]]
        inp = proc(images=pil, input_boxes=[chunk], return_tensors="pt").to(model.device)
        inp.pop("pixel_values", None)
        with torch.inference_mode():
            res = model(image_embeddings=emb, multimask_output=True, **inp)
        masks = proc.image_processor.post_process_masks(
            res.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0]
        scores = res.iou_scores.float().cpu().numpy()[0]
        for k in range(len(chunk)):
            out.append((masks[k].numpy().astype(bool), scores[k]))
    return out


# ---------------- YuNet ----------------

def yunet_detect(model_path: str | Path, bgr: np.ndarray, score_th: float, nms: float,
                 top_k: int) -> list[tuple[list[float], float, list[list[float]]]]:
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
    # (상자, 확신도, 5점 [오른눈, 왼눈, 코끝, 입 오른쪽, 입 왼쪽] — 사람 기준 좌우)
    return [([float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3])], float(f[14]),
             [[float(f[4 + 2 * k]), float(f[5 + 2 * k])] for k in range(5)]) for f in faces]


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
        cpu_threads=ocr_threads(o),
        # 검출 모델을 지정하면 lang이 무시되고 중국어 인식 모델이 쓰이므로 인식 모델도 항상 명시
        text_detection_model_name=o.get("det_model") or "PP-OCRv5_mobile_det",
        text_recognition_model_name=o.get("rec_model") or "korean_PP-OCRv5_mobile_rec",
    )
    return kw


def ocr_model_summary(o: dict | None = None) -> str:
    kw = paddle_options(o)
    return f"OCR det={kw['text_detection_model_name']} rec={kw['text_recognition_model_name']}"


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


def _poly_key(p) -> tuple:
    a = np.asarray(p, dtype=float).reshape(-1, 2)
    return (round(float(a[:, 0].min())), round(float(a[:, 1].min())),
            round(float(a[:, 0].max())), round(float(a[:, 1].max())))


def ocr_lines_from_result(d: Any) -> list[tuple[list, str, float]]:
    """PaddleOCR 3.x 결과 하나 → [(다각형, 글자, 확신도)].
    인식 결과(rec_polys·rec_texts)는 빈 글자도 남기고, 글자 위치(dt_polys)만 있고 인식 결과에 없는 줄은
    ("", 0.0)으로 넣는다. (예전에는 빈 글자·인식에서 빠진 줄을 버려 카드번호 줄이 사라졌음)"""
    texts = _as_list(d.get("rec_texts"))
    scores = _as_list(d.get("rec_scores"))
    rec_polys = d.get("rec_polys")
    dt_polys = _as_list(d.get("dt_polys"))
    rec_polys = _as_list(rec_polys) if rec_polys is not None else dt_polys[:len(texts)]
    out = [(np.asarray(p, dtype=float).tolist(), str(t), float(s)) for p, t, s in zip(rec_polys, texts, scores)]
    seen = {_poly_key(p) for p, _, _ in out}
    for p in dt_polys:
        if _poly_key(p) not in seen:
            out.append((np.asarray(p, dtype=float).tolist(), "", 0.0))
            seen.add(_poly_key(p))
    return out


def paddle_ocr_batch(crops_rgb: Sequence[np.ndarray], o: dict | None = None) -> list[list[tuple[list, str, float]]]:
    """자른 이미지 여러 장을 predict 한 번에 → 사진마다 [(다각형, 글자, 확신도)] (못 읽은 줄은 글자 "")."""
    if len(crops_rgb) == 0:
        return []
    ocr = get_paddle_ocr(o)
    bgrs = [np.ascontiguousarray(c[:, :, ::-1]) for c in crops_rgb]
    results = ocr.predict(bgrs)
    return [ocr_lines_from_result(_res_dict(r)) for r in results]


def get_text_det(o: dict | None = None):
    """글자 위치 찾기만 (인식 없음). OCR과 같은 검출 모델 가중치 (text_scan, 가짜 글자 검사)."""
    o = o or {}
    name = o.get("det_model") or "PP-OCRv5_mobile_det"
    key = ("textdet", name)
    if key not in _CACHE:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(project_path(o.get("cache_dir", "paddle_cache"))))
        from paddleocr import TextDetection
        try:
            _CACHE[key] = TextDetection(model_name=name, enable_mkldnn=False, cpu_threads=ocr_threads(o))
        except TypeError:                     # 버전에 따라 속도 인자를 안 받으면 기본값으로
            _CACHE[key] = TextDetection(model_name=name)
    return _CACHE[key]


def text_det_batch(images_rgb: Sequence[np.ndarray], o: dict | None = None) -> list[list[tuple[list, float]]]:
    """이미지 여러 장 → 사진마다 [(다각형, 점수)]."""
    if len(images_rgb) == 0:
        return []
    det = get_text_det(o)
    bgrs = [np.ascontiguousarray(c[:, :, ::-1]) for c in images_rgb]
    out = []
    for r in det.predict(bgrs):
        d = r
        try:
            d["dt_polys"]
        except (KeyError, TypeError, IndexError):
            j = getattr(r, "json", None)
            j = j() if callable(j) else j
            d = (j.get("res", j) if isinstance(j, dict) else {})
        polys = _as_list(d.get("dt_polys"))
        scores = _as_list(d.get("dt_scores")) or [1.0] * len(polys)
        out.append([(np.asarray(p, dtype=float).tolist(), float(s)) for p, s in zip(polys, scores)])
    return out


# ---------------- 3단계: 가중치 해시 ----------------

def file_hashes(path: str | Path) -> tuple[str, str]:
    """(sha256, md5) 16진수 문자열."""
    import hashlib
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def verify_weights(path: str | Path, sha256: str | None = None, md5: str | None = None) -> tuple[bool, str]:
    """가중치 파일 확인: sha256이 있으면 sha256, 없으면 md5로 비교. (통과 여부, 설명)"""
    p = project_path(path)
    if not p.exists():
        return False, f"{p.name} 없음"
    key = ("verify", str(p), p.stat().st_size, p.stat().st_mtime, sha256, md5)
    if key not in _CACHE:
        got_sha, got_md5 = file_hashes(p)
        if sha256:
            ok = got_sha.lower() == str(sha256).lower()
            msg = "sha256 일치" if ok else f"sha256 불일치 (받은 파일 {got_sha[:12]}…)"
        elif md5:
            ok = got_md5.lower() == str(md5).lower()
            msg = "md5 일치" if ok else f"md5 불일치 (받은 파일 {got_md5})"
        else:
            ok, msg = False, "config에 해시 값이 없음"
        _CACHE[key] = (ok, msg)
    return _CACHE[key]


# ---------------- 3단계: LaMa (TorchScript) ----------------

def get_lama(path: str | Path):
    p = project_path(path)
    key = ("lama", str(p))
    if key not in _CACHE:
        import torch
        _CACHE[key] = torch.jit.load(str(p), map_location=device()).eval()
    return _CACHE[key]


def lama_inpaint(path: str | Path, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """LaMa 지우기. rgb (H,W,3) uint8, mask (H,W) bool(True=지울 곳) → (H,W,3) uint8.
    입력은 0~1, 가로·세로를 8의 배수로 채워 넣고(lama-cleaner와 같은 방식) 결과를 원래 크기로 자른다."""
    import torch
    model = get_lama(path)
    h, w = rgb.shape[:2]
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="symmetric").astype(np.float32) / 255.0
    m = np.pad(mask.astype(np.float32), ((0, ph), (0, pw)), mode="symmetric")
    dev = device()
    ti = torch.from_numpy(img).permute(2, 0, 1)[None].to(dev)
    tm = torch.from_numpy((m > 0.5).astype(np.float32))[None, None].to(dev)
    with torch.inference_mode():
        out = model(ti, tm)
    res = out[0].permute(1, 2, 0).float().cpu().numpy()
    return np.clip(res * 255, 0, 255).astype(np.uint8)[:h, :w]


# ---------------- 3단계: SD 1.5 인페인팅 ----------------

def sd_load_kwargs(safety_checker: bool = False) -> dict[str, Any]:
    """from_pretrained에 넘길 안전 필터 인자. 끄면 safety_checker=None, requires_safety_checker=False
    (config process.replace.safety_checker — 필터가 얼굴·사람 장면을 오탐해 검은 그림을 돌려줌)."""
    return {} if safety_checker else {"safety_checker": None, "requires_safety_checker": False}


def _sd_memory_opts(pipe, opts: Optional[dict]) -> None:
    """메모리 절약 옵션 (process.replace.attention_slicing·vae_slicing). 없는 메서드는 건너뜀."""
    o = opts or {}
    if o.get("attention_slicing") and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if o.get("vae_slicing"):
        vae = getattr(pipe, "vae", None)
        fn = getattr(vae, "enable_slicing", None) or getattr(pipe, "enable_vae_slicing", None)
        if fn is not None:
            fn()


def _load_sd(model_id: str, safety_checker: bool, loader: Optional[Callable]):
    dev = device()
    if loader is None:
        from diffusers import StableDiffusionInpaintPipeline
        loader = StableDiffusionInpaintPipeline.from_pretrained
    try:
        import torch
        dtype = torch.float16 if dev == "cuda" else torch.float32
    except ImportError:                       # PC 테스트(가짜 로더, torch 없음)
        dtype = None
    pipe = loader(model_id, variant="fp16", torch_dtype=dtype, **sd_load_kwargs(safety_checker))
    pipe = pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def get_sd_inpaint(model_id: str, lora_path: str | Path | None = None, safety_checker: bool = False,
                   loader: Optional[Callable] = None, share: bool = False, opts: Optional[dict] = None):
    """SD 1.5 인페인팅 파이프라인 (한 번 로드해서 재사용). 안전 필터는 기본 끔 (sd_load_kwargs).
    lora_path가 있으면 LoRA를 붙인다. loader: 테스트용 가짜 from_pretrained.
    share=True (process.replace.share_pipeline): 기본 SD와 LoRA가 파이프라인 하나를 같이 씀 — LoRA는 어댑터로 한 번만
    올리고, LoRA가 필요 없을 때(얼굴 등 lora_classes 밖)는 disable_lora. share=False면 LoRA 경로마다 파이프라인이 따로
    (8GB GPU에서는 기본+LoRA 2벌이 부담). opts: 메모리 절약 옵션 (_sd_memory_opts)."""
    if share:
        key = ("sd_inpaint", model_id, "shared", bool(safety_checker))
        if key not in _CACHE:
            pipe = _load_sd(model_id, safety_checker, loader)
            _sd_memory_opts(pipe, opts)
            pipe._pg_loras = {}                   # LoRA 경로 → 어댑터 이름
            _CACHE[key] = pipe
        pipe = _CACHE[key]
        loras = pipe._pg_loras
        if lora_path:
            want = str(project_path(lora_path))
            if want not in loras:
                name = f"pg_lora_{len(loras)}"
                pipe.load_lora_weights(want, adapter_name=name)
                loras[want] = name
            pipe.set_adapters([loras[want]])
            pipe.enable_lora()
        elif loras:
            pipe.disable_lora()                   # 기본 SD (어댑터는 올려 둔 채 끔)
        return pipe
    key = ("sd_inpaint", model_id, str(lora_path) if lora_path else None, bool(safety_checker))
    if key not in _CACHE:
        pipe = _load_sd(model_id, safety_checker, loader)
        _sd_memory_opts(pipe, opts)
        if lora_path:
            pipe.load_lora_weights(str(project_path(lora_path)))
        _CACHE[key] = pipe
    return _CACHE[key]


def release_sd_inpaint() -> int:
    """캐시된 SD 인페인팅 파이프라인을 전부 내린다 (LoRA 내림 → 캐시에서 삭제 → gc → cuda.empty_cache).
    LoRA 경로마다 파이프라인이 따로 캐시되므로, 여러 LoRA를 차례로 쓰는 비교(compare_lora)는 모델을 바꿀 때마다
    불러야 한다 (안 하면 8GB GPU에서 4번째 모델부터 넘쳐 공유 메모리로 → 수십 배 느려짐). 내린 개수."""
    keys = [k for k in _CACHE if isinstance(k, tuple) and k and k[0] == "sd_inpaint"]
    for k in keys:
        pipe = _CACHE.pop(k)
        unload = getattr(pipe, "unload_lora_weights", None)
        if k[2] and unload is not None:          # LoRA를 붙인 파이프라인: 어댑터 완전히 제거
            try:
                unload()
            except Exception:
                pass
        try:
            pipe.to("cpu")                       # GPU 텐서 참조를 확실히 끊기
        except Exception:
            pass
        del pipe
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return len(keys)


def free_cuda_cache() -> None:
    """torch가 잡아 둔 빈 GPU 메모리를 돌려줌 (모델은 그대로). 분석·처리를 번갈아 할 때 예약 메모리가 쌓여 보이지 않게."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def gpu_memory_gb() -> Optional[dict[str, float]]:
    """GPU 사용량(GB): allocated·reserved(이 프로세스 torch), used(장치 전체 = 전체 − 남은). GPU 없으면 None."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    g = 1024 ** 3
    return {"allocated": torch.cuda.memory_allocated() / g, "reserved": torch.cuda.memory_reserved() / g,
            "used": (total - free) / g, "total": total / g}


def sd_inpaint(model_id: str, image, mask_image, prompt: str, negative: str, seeds: Sequence[int],
               steps: int = 30, guidance: float = 7.5, lora_path=None, lora_scale: float = 1.0,
               safety_checker: bool = False, share: bool = False,
               opts: Optional[dict] = None) -> list[tuple[Any, bool]]:
    """후보 len(seeds)장 생성 → [(PIL 이미지, 안전 필터에 걸렸는지)]. 필터를 끄면 항상 False.
    share·opts: get_sd_inpaint (파이프라인 하나 같이 쓰기, 메모리 절약 옵션)."""
    import torch
    pipe = get_sd_inpaint(model_id, lora_path, safety_checker, share=share, opts=opts)
    dev = device()
    gens = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]
    n = len(seeds)
    kw: dict[str, Any] = {}
    if lora_path:
        kw["cross_attention_kwargs"] = {"scale": lora_scale}
    out = pipe(prompt=[prompt] * n, negative_prompt=[negative] * n, image=image, mask_image=mask_image,
               height=image.size[1], width=image.size[0], num_inference_steps=steps, guidance_scale=guidance,
               generator=gens, **kw)
    flags = getattr(out, "nsfw_content_detected", None) or [False] * n
    return list(zip(out.images, [bool(f) for f in flags]))
