"""5단계 비교: 기본 SD vs LoRA (같은 시드·같은 마스크).

1. 사진 비교: 2단계 분석 결과의 요소 id(또는 원본 좌표 상자)를 3단계와 같은 방식(replace_candidates)으로
   기본 SD와 LoRA로 생성 → [처리 전(발표용 가림) | 기본 SD | LoRA] 나란히, + 단계별 [기본 | 1000 | … | 4000].
   LoRA 클래스 규칙(process.replace.lora_classes)도 같게: 목록에 없는 클래스(face 등)는 LoRA 열도 기본 SD.
2. 숫자 하나: 검증 장면의 간판 글자 영역 N개를 '새로 생성'했을 때 가짜 글자 검사(3단계 fake_text_lines)로
   탈락한 비율 (모델별 표). 단색 후보(flat_candidate)도 따로 셈.
엔진은 (label, lora_path) → ReplaceEngine 함수로 받는다 → 테스트는 가짜 엔진.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from pg.mask import dilate
from pg.process.masks import Box, composite, feather_alpha, mask_box, original_mask
from pg.process.ops import ReplaceEngine, flat_candidate, prompts_for, replace_candidates
from pg.process.qa import fake_text_lines
from pg.schema import Element

# (표시 이름, LoRA 경로 또는 None=기본 SD)
Model = tuple[str, Optional[str]]
EngineFactory = Callable[[Optional[str]], ReplaceEngine]


def ccfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return ((cfg.get("lora", {}) or {}).get("compare", {}) or {})


def step_models(lora_dir: Path, include_final: bool = False) -> list[Model]:
    """[기본 SD, step_1000, step_2000, …] (폴더에 가중치가 있는 단계만, 단계 순서)."""
    out: list[Model] = [("base SD", None)]
    steps = []
    for p in Path(lora_dir).glob("step_*"):
        m = re.fullmatch(r"step_(\d+)", p.name)
        if m and any(p.glob("*.safetensors")):
            steps.append((int(m.group(1)), p))
    for n, p in sorted(steps):
        out.append((f"LoRA {n}", str(p)))
    fin = Path(lora_dir) / "final"
    if include_final and any(fin.glob("*.safetensors")):
        out.append(("LoRA final", str(fin)))
    return out


def parse_steps(spec: Optional[str]) -> Optional[set[int]]:
    """'2000' / '500,1500' → {500, 1500}. 없으면 None (전부)."""
    if not spec:
        return None
    return {int(x) for x in str(spec).replace(" ", "").split(",") if x}


def select_models(models: Sequence[Model], steps: Optional[set[int]], include_base: bool = True) -> list[Model]:
    """step_models 결과에서 기본 SD(넣을지)와 고른 단계만."""
    out: list[Model] = []
    for label, lora in models:
        if lora is None:
            if include_base:
                out.append((label, lora))
            continue
        m = re.search(r"(\d+)$", label)
        if steps is None or (m and int(m.group(1)) in steps):
            out.append((label, lora))
    return out


def lora_allowed(cls: str, cfg: dict[str, Any]) -> bool:
    classes = (((cfg.get("process", {}) or {}).get("replace", {}) or {}).get("lora_classes"))
    return classes is None or cls in set(classes)


def effective_lora(cls: str, lora: Optional[str], cfg: dict[str, Any]) -> Optional[str]:
    """처리와 같은 규칙: LoRA 클래스가 아니면 None (기본 SD)."""
    return lora if (lora and lora_allowed(cls, cfg)) else None


# ---------------- 숫자: 가짜 글자 탈락률 ----------------

@dataclass
class RateResult:
    label: str
    n: int = 0
    fake_fail: int = 0
    flat: int = 0
    per_region: list[dict[str, Any]] = field(default_factory=list)

    @property
    def fail_rate(self) -> float:
        return self.fake_fail / self.n if self.n else 0.0


def load_val_regions(data_dir: Path, n: int) -> list[tuple[dict[str, Any], np.ndarray, np.ndarray]]:
    from pg.lora.data import read_manifest
    rows = read_manifest(Path(data_dir) / "val.jsonl")[:n]
    out = []
    for r in rows:
        with Image.open(Path(data_dir) / r["image"]) as im:
            img = np.asarray(im.convert("RGB"))
        with Image.open(Path(data_dir) / r["mask"]) as im:
            m = np.asarray(im.convert("L")) > 127
        out.append((r, img, m))
    return out


def generate_region(img: np.ndarray, m: np.ndarray, engine: ReplaceEngine, prompt: str, negative: str, seed: int,
                    feather: int) -> tuple[np.ndarray, np.ndarray]:
    """512 crop 그대로 생성 → (마스크 경계를 부드럽게 섞은 결과, 생성 그림 그대로)."""
    h, w = m.shape
    pil = Image.fromarray(img)
    mpil = Image.fromarray(dilate(m, 1).astype(np.uint8) * 255, "L")
    gen, _ = engine(pil, mpil, prompt, negative, [int(seed)])[0]
    g = np.asarray(gen.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.uint8)
    a = feather_alpha(m, feather)[..., None]
    out = np.clip(img.astype(np.float32) * (1 - a) + g.astype(np.float32) * a + 0.5, 0, 255).astype(np.uint8)
    return out, g


def gpu_line(gpu_mem: Optional[Callable[[], Optional[dict]]], warn_gb: float) -> str:
    """'GPU 사용 3.1GB (torch 예약 2.4GB)' + 기준 넘으면 경고. 정보가 없으면 ''."""
    g = gpu_mem() if gpu_mem else None
    if not g:
        return ""
    s = f"GPU 사용 {g['used']:.2f}GB (torch 예약 {g['reserved']:.2f}GB)"
    if g["used"] > warn_gb:
        s += f" ★경고: {warn_gb:g}GB 넘음 — 이전 모델이 안 내려갔거나 다른 프로그램이 GPU를 씀 (느려질 수 있음)"
    return s


def fail_rates(regions: Sequence[tuple[dict, np.ndarray, np.ndarray]], models: Sequence[Model],
               make_engine: EngineFactory, text_det: Callable[[Sequence[np.ndarray]], list], cfg: dict[str, Any],
               cls: str = "shop_sign", log: Callable[[str], None] = print,
               keep_images: Optional[dict[str, list[np.ndarray]]] = None,
               release: Optional[Callable[[], Any]] = None,
               gpu_mem: Optional[Callable[[], Optional[dict]]] = None,
               warn_gb: float = 7.0, progress_every: int = 5,
               clock: Callable[[], float] = time.monotonic) -> list[RateResult]:
    """모델마다 영역 i를 시드 compare.seed + i로 생성 → 글자 위치 찾기 → 가짜 글자 검사 (3단계와 같은 기준).
    시드는 영역 번호로 정해지므로 모델 일부만 다시 돌려도 같은 조건. 모델을 시작할 때마다 release()로 이전 모델을
    GPU에서 내리고 GPU 사용량을 로그(warn_gb 넘으면 경고), progress_every 영역마다 진행·남은 시간."""
    prompt, negative = prompts_for(cls, cfg)
    seed0 = int(ccfg(cfg).get("seed", 2024))
    feather = int(((cfg.get("process", {}) or {}).get("replace", {}) or {}).get("feather", 8))
    out = []
    t_all = clock()
    total = len(models) * len(regions)
    for mi, (label, lora) in enumerate(models):
        if release is not None:
            release()
        g0 = gpu_line(gpu_mem, warn_gb)
        log(f"  [{mi + 1}/{len(models)}] {label} 시작" + (f" — {g0}" if g0 else ""))
        eng = make_engine(effective_lora(cls, lora, cfg))
        res = RateResult(label)
        outs, flats = [], []
        t0 = clock()
        for i, (r, img, m) in enumerate(regions):
            o, g = generate_region(img, m, eng, prompt, negative, seed0 + i, feather)
            outs.append(o)
            flats.append(flat_candidate(o, m, cfg, g))
            k = i + 1
            if progress_every and (k % progress_every == 0 or k == len(regions)):
                per = (clock() - t0) / k
                done = mi * len(regions) + k
                left_model = per * (len(regions) - k)
                left_all = (clock() - t_all) / done * (total - done)
                gl = gpu_line(gpu_mem, warn_gb)
                log(f"    {label} 영역 {k}/{len(regions)}  {per:.1f}초/영역  이 모델 남은 {left_model / 60:.1f}분, "
                    f"전체 남은 {left_all / 60:.1f}분" + (f"  {gl}" if gl else ""))
        dets = text_det(outs) if outs else []
        for (r, img, m), o, fl, dt in zip(regions, outs, flats, dets):
            fk = fake_text_lines(dt, m, cfg)
            res.n += 1
            res.flat += int(fl)
            res.fake_fail += int(fk.fail)
            res.per_region.append({"i": r.get("i"), "scene_id": r.get("scene_id"), "fake_fail": fk.fail,
                                   "fake_area": round(fk.area_sum, 4), "flat": bool(fl)})
        if keep_images is not None:
            keep_images[label] = outs
        log(f"  {label}: 탈락 {res.fake_fail}/{res.n} ({res.fail_rate:.0%}), 단색 {res.flat}")
        out.append(res)
    return out


def rate_table(results: Sequence[RateResult]) -> str:
    lines = ["| 모델 | 영역 | 가짜 글자 탈락 | 탈락률 | 단색 |", "|---|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r.label} | {r.n} | {r.fake_fail} | {r.fail_rate:.1%} | {r.flat} |")
    return "\n".join(lines)


# ---------------- 사진 비교 ----------------

@dataclass
class PhotoRegion:
    name: str
    img: np.ndarray                     # 원본 해상도 RGB
    mask: np.ndarray                    # 원본 해상도 bool
    cls: str
    elements: list[Element]
    scale: float
    base_dir: Optional[Path] = None


def parse_region_spec(spec: str) -> tuple[Path, Optional[int], Optional[list[float]]]:
    """'사진폴더:3' (요소 id) 또는 '사진폴더:box=x0,y0,x1,y1' (원본 좌표) 또는 '사진파일.jpg:box=…'
    (2단계 분석 없이, 회전 반영 좌표). 'D:/…' 같은 드라이브 콜론은 마지막 콜론만 나누므로 괜찮다."""
    head, _, tail = spec.rpartition(":")
    if not head or not tail:
        raise ValueError(f"영역 지정 형식: 사진폴더:요소id 또는 사진폴더:box=x0,y0,x1,y1 (받은 값 {spec!r})")
    if tail.startswith("box="):
        vals = [float(v) for v in tail[4:].split(",")]
        if len(vals) != 4:
            raise ValueError(f"box는 숫자 4개: {spec!r}")
        return Path(head), None, vals
    return Path(head), int(tail), None


def load_photo_region(analysis_dir: Path, element_id: Optional[int], box: Optional[Sequence[float]],
                      cfg: dict[str, Any], cls: Optional[str] = None) -> PhotoRegion:
    """2단계 사진 폴더(analysis.json + *_original.jpg) → 원본 해상도 이미지와 처리와 같은 마스크.
    요소: 3단계 교체와 같은 영역(얼굴은 타원, 그 외 SAM 윤곽 또는 상자). 상자: 직접 고른 영역처럼 네모."""
    from pg.segment import resolve_masks
    from pg.slides import _original_of
    analysis_dir = Path(analysis_dir)
    if analysis_dir.is_file():                   # 2단계 분석 없는 사진 파일 + 원본 좌표 상자 (읽기만)
        if box is None:
            raise ValueError(f"사진 파일은 box=x0,y0,x1,y1 로만 지정: {analysis_dir}")
        from PIL import ImageOps
        with Image.open(analysis_dir) as im:
            img = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        H, W = img.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        m = np.zeros((H, W), bool)
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
        return PhotoRegion(f"{analysis_dir.stem}_box", img, m, cls or "manual_region", [], 1.0, None)
    a = json.loads((analysis_dir / "analysis.json").read_text(encoding="utf-8"))
    els = [Element.from_dict(e) for e in a.get("elements", [])]
    resolve_masks(els, analysis_dir)
    scale = float((a.get("image", {}) or {}).get("scale", 1.0) or 1.0)
    with Image.open(_original_of(analysis_dir)) as im:
        img = np.asarray(im.convert("RGB"))
    H, W = img.shape[:2]
    if element_id is not None:
        e = next((x for x in els if x.id == element_id), None)
        if e is None:
            raise KeyError(f"{analysis_dir}: 요소 id {element_id} 없음 (있는 id: {[x.id for x in els]})")
        m, _ = original_mask(e, (W, H), scale, cfg, region=None if e.cls == "face" else "whole")
        return PhotoRegion(f"{analysis_dir.name}_e{element_id}", img, m, cls or e.cls, els, scale, analysis_dir)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m = np.zeros((H, W), bool)
    m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    return PhotoRegion(f"{analysis_dir.name}_box", img, m, cls or "manual_region", els, scale, analysis_dir)


def generate_photo(pr: PhotoRegion, engine: ReplaceEngine, cfg: dict[str, Any], seed: int) -> np.ndarray:
    """3단계 교체와 같은 방식(replace_candidates: 마스크 주변 정사각형 → 512 생성 → 되돌려 섞기), 시드 하나."""
    from pg.process.core import replace_context
    ctx = replace_context(pr.cls, mask_box(pr.mask), cfg)
    cands, _ = replace_candidates(pr.img, pr.mask, pr.cls, engine, cfg, [int(seed)], context=ctx)
    if not cands:
        return pr.img.copy()
    return composite(pr.img, cands[0].patch)


def redaction_boxes(pr: PhotoRegion, cfg: dict[str, Any]) -> list[dict]:
    from pg.redact import redact_boxes
    return redact_boxes(pr.elements, cfg, base_dir=pr.base_dir)


def boxes_outside_mask(boxes: Sequence[dict], mask: np.ndarray, factor: float, inside: float = 0.5) -> list[dict]:
    """생성 결과에는 이번에 바꾼 곳(마스크) 밖에 남은 정보만 가린다 (상자 면적의 inside 이상이 마스크 안이면 뺌)."""
    H, W = mask.shape
    keep = []
    for b in boxes:
        x0, y0, x1, y1 = [v * factor for v in b["box"]]
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
        if x1 <= x0 or y1 <= y0:
            continue
        if float(mask[y0:y1, x0:x1].mean()) >= inside:
            continue
        keep.append(b)
    return keep


def zoom_box(mask: np.ndarray, context: float = 0.6) -> Box:
    from pg.process.compare import crop_box
    H, W = mask.shape
    return crop_box(mask_box(mask), W, H, context=context)


def panel_row(images: Sequence[np.ndarray], titles: Sequence[str], zb: Box, cfg: dict[str, Any],
              height: int = 360) -> Image.Image:
    """같은 확대 영역(zb)을 잘라 제목과 함께 가로로."""
    x0, y0, x1, y1 = zb
    tiles = []
    for im in images:
        t = Image.fromarray(np.asarray(im)[y0:y1, x0:x1])
        w = max(1, int(t.width * height / max(1, t.height)))
        tiles.append(t.resize((w, height), Image.LANCZOS))
    head, gap = 34, 8
    W = sum(t.width for t in tiles) + gap * (len(tiles) - 1)
    sheet = Image.new("RGB", (W, head + height), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    font, _ = _sheet_font(cfg, 20)             # 한글 제목 (config 글꼴 → 맑은 고딕)
    x = 0
    for t, title in zip(tiles, titles):
        sheet.paste(t, (x, head))
        d.text((x + 6, 6), title, fill=(0, 0, 0), font=font)
        x += t.width + gap
    return sheet


def compare_photo(pr: PhotoRegion, models: Sequence[Model], make_engine: EngineFactory, cfg: dict[str, Any],
                  seed: int, redact: bool = True, korean: bool = True,
                  release: Optional[Callable[[], Any]] = None) -> dict[str, Any]:
    """→ {"side": [처리 전 | 기본 | 마지막 LoRA] 그림, "steps": [기본 | 단계들…] 그림, "outputs": {label: 배열},
    "lora_used": bool}. 처리 전은 발표용 가림, 생성 결과는 마스크 밖 정보만 가림."""
    use = lora_allowed(pr.cls, cfg)
    outs: dict[str, np.ndarray] = {}
    for label, lora in models:
        if release is not None:              # 이전 모델(파이프라인·LoRA)을 GPU에서 내림
            release()
        outs[label] = generate_photo(pr, make_engine(effective_lora(pr.cls, lora, cfg)), cfg, seed)
    factor = 1.0 / pr.scale if pr.scale else 1.0
    before = pr.img
    shown = dict(outs)
    if redact:
        from pg.redact import apply_redaction
        boxes = redaction_boxes(pr, cfg)
        before = np.asarray(apply_redaction(pr.img, boxes, factor, cfg))
        rest = boxes_outside_mask(boxes, pr.mask, factor)
        shown = {k: np.asarray(apply_redaction(v, rest, factor, cfg)) for k, v in outs.items()}
    zb = zoom_box(pr.mask)
    labels = [m[0] for m in models]
    last = labels[-1]
    note = "" if use else f" (LoRA 안 씀: {pr.cls})"
    t_before = "처리 전" if korean else "before"
    side = panel_row([before, shown[labels[0]], shown[last]], [t_before, labels[0], last + note], zb, cfg)
    steps = panel_row([shown[k] for k in labels], [k + (note if k != labels[0] else "") for k in labels], zb, cfg)
    return {"side": side, "steps": steps, "outputs": outs, "lora_used": use}


# ---------------- 발표용: 기본 SD 가짜 글자 vs LoRA 빈 간판 ----------------

def pick_showcase(base: RateResult, lora: RateResult, n: int = 8) -> list[int]:
    """기본 SD는 가짜 글자로 탈락, LoRA는 통과한 영역 번호(regions 순서) — 기본의 가짜 글자 면적이 큰 순.
    모자라면 '둘 다 통과지만 LoRA 쪽 가짜 글자 면적이 더 작은' 영역으로 채운다."""
    pairs = list(zip(base.per_region, lora.per_region))
    clear = [i for i, (b, l) in enumerate(pairs) if b["fake_fail"] and not l["fake_fail"] and not l["flat"]]
    clear.sort(key=lambda i: -pairs[i][0]["fake_area"])
    if len(clear) < n:
        rest = [i for i, (b, l) in enumerate(pairs)
                if i not in clear and not l["fake_fail"] and not l["flat"] and b["fake_area"] > l["fake_area"]]
        rest.sort(key=lambda i: -(pairs[i][0]["fake_area"] - pairs[i][1]["fake_area"]))
        clear += rest[:n - len(clear)]
    return clear[:n]


def _sheet_font(cfg: dict[str, Any], size: int):
    """한글 글꼴 (config 글꼴 → Windows 맑은 고딕) → (글꼴, 한글 가능)."""
    from PIL import ImageFont
    from pg.redact import _font
    f, ok = _font(cfg, size)
    if ok:
        return f, True
    for p in ("C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size), True
            except OSError:
                pass
    return f, False


def showcase_sheet(regions: Sequence[tuple[dict, np.ndarray, np.ndarray]], picks: Sequence[int],
                   base_imgs: Sequence[np.ndarray], lora_imgs: Sequence[np.ndarray], lora_label: str,
                   cfg: dict[str, Any], cell: int = 300, cols: int = 2, base_rate: Optional[float] = None,
                   lora_rate: Optional[float] = None) -> Image.Image:
    """발표용 한 장: 묶음마다 [입력(구멍 표시) | 기본 SD | LoRA], 묶음을 cols열로. 위에 제목·탈락률."""
    from pg.lora.data import overlay
    f_head, ko = _sheet_font(cfg, 26)
    f_col, _ = _sheet_font(cfg, 20)
    if ko:
        heads = ["입력 (분홍 = 새로 채울 곳)", "기본 SD", f"{lora_label} (한국 간판 LoRA)"]
        title = "간판 글자 자리 새로 생성: 기본 SD는 가짜 글자, LoRA는 빈 간판"
        rate = (f"가짜 글자 탈락률 (검증 100곳): 기본 SD {base_rate:.0%} → {lora_label} {lora_rate:.0%}"
                if base_rate is not None and lora_rate is not None else "")
    else:
        heads = ["input (pink = to fill)", "base SD", lora_label]
        title = "Sign text region regenerated: base SD fake text vs LoRA blank sign"
        rate = (f"fake-text fail rate (100 val regions): base {base_rate:.0%} -> {lora_label} {lora_rate:.0%}"
                if base_rate is not None and lora_rate is not None else "")
    gap, top, colhead = 16, 84 if rate else 50, 32
    nrow = (len(picks) + cols - 1) // cols
    block_w = cell * 3
    W = block_w * cols + gap * (cols - 1)
    H = top + colhead + nrow * (cell + 6)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), title, fill=(0, 0, 0), font=f_head)
    if rate:
        d.text((8, 46), rate, fill=(170, 20, 40), font=f_col)
    for c in range(min(cols, max(1, len(picks)))):
        x0 = c * (block_w + gap)
        for j, h in enumerate(heads):
            d.text((x0 + j * cell + 6, top + 4), h, fill=(0, 0, 0), font=f_col)
    for k, i in enumerate(picks):
        r, img, m = regions[i]
        x0 = (k % cols) * (block_w + gap)
        y0 = top + colhead + (k // cols) * (cell + 6)
        tiles = [overlay(img, m), base_imgs[i], lora_imgs[i]]
        for j, t in enumerate(tiles):
            sheet.paste(Image.fromarray(np.asarray(t)).convert("RGB").resize((cell, cell), Image.LANCZOS),
                        (x0 + j * cell, y0))
    return sheet
