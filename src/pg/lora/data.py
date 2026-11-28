"""5단계 LoRA 학습 데이터 만들기 (모델 없이 테스트 가능한 부분 + 엔진을 바꿔 끼우는 장면 처리).

샘플 두 종류 (모두 512×512):
- A (구멍 채우기): 장면을 짧은 변 30~70% 정사각형으로 잘라 512로 줄이고, 글자(GIST 다각형 + 글자 위치 찾기)와
  얼굴(YuNet) 주변을 피해 둥근 사각형·상자·띠 구멍을 낸다. 정답 = 원래 crop. 문장 lora.data.prompt_a
- B (빈 간판): 간판 글자 상자 주변을 정사각형으로 잘라(process.replace.context와 같은 여유) 512로 줄이고,
  글자 영역(다각형 넓힘 또는 줄 띠)을 구멍으로. 정답 = 같은 crop을 LaMa로 그 구멍만 지운 것.
  LaMa 정답에 글자가 남으면(가짜 글자 검사 + OCR, 3단계 qa와 같은 함수) 버린다. 문장 lora.data.prompt_b
- 마스크 안이 흐리면(GIST의 얼굴·번호판 블러) A·B 모두 버린다 (is_blurred).
엔진(글자 위치 찾기·OCR·지우기·얼굴)은 PrepEngines로 넘긴다 → 테스트는 가짜 엔진.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from pg.mask import dilate
from pg.process.masks import context_box
from pg.process.qa import check_lines, fake_text_lines

Box = tuple[int, int, int, int]
Poly = list[list[float]]


def dcfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return ((cfg.get("lora", {}) or {}).get("data", {}) or {})


# ---------------- 표 읽기 ----------------

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def parse_points(v: Any) -> Poly:
    """GIST points 칸 → [[x, y], ...]. JSON 리스트([[x,y],...] 또는 [x,y,x,y,...]), dict 목록({x:,y:}),
    'x1,y1 x2,y2' 같은 문자열 모두 숫자만 뽑아 두 개씩 묶는다. 점 3개 미만이면 빈 목록."""
    if v is None:
        return []
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        try:
            v = json.loads(s)
        except (ValueError, TypeError):
            v = s
    if isinstance(v, dict):
        v = v.get("points", list(v.values()))
    if isinstance(v, list) and v and all(isinstance(p, dict) for p in v):
        pts = [[float(p.get("x", 0)), float(p.get("y", 0))] for p in v]
        return pts if len(pts) >= 3 else []
    nums = [float(n) for n in _NUM.findall(json.dumps(v) if not isinstance(v, str) else v)]
    pts = [[nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)]
    return pts if len(pts) >= 3 else []


@dataclass
class TextBox:
    poly: Poly
    label: str = ""
    sign: str = ""                       # signboard_id (없으면 "")


def _open_csv(path: Path):
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    return open(path, encoding="utf-8-sig", newline="")


def load_texts(csv_path: Path) -> dict[str, list[TextBox]]:
    """text.v*.csv → {scene_id: [TextBox]}. 다각형을 못 읽은 줄은 건너뜀."""
    out: dict[str, list[TextBox]] = {}
    with _open_csv(csv_path) as f:
        for row in csv.DictReader(f):
            sid = str(row.get("scene_id", "")).strip()
            poly = parse_points(row.get("points"))
            if not sid or not poly:
                continue
            out.setdefault(sid, []).append(TextBox(poly, str(row.get("label", "") or ""),
                                                   str(row.get("signboard_id", "") or "")))
    return out


IMG_EXT = (".jpg", ".jpeg", ".png")


def scene_paths(gist_dir: Path, scene_csv: Optional[Path] = None) -> dict[str, Path]:
    """{scene_id: 장면 이미지 경로}. scene.csv에 image_path가 있으면 그것(gist_dir 기준), 없거나 파일이 없으면
    파일 이름(확장자 뺀 것) = scene_id로 찾는다."""
    by_stem: dict[str, Path] = {}
    for p in gist_dir.rglob("*"):
        if p.suffix.lower() in IMG_EXT and "text_images" not in p.parts and "signboard_images" not in p.parts:
            by_stem.setdefault(p.stem, p)
    out: dict[str, Path] = {}
    if scene_csv is not None and scene_csv.exists():
        with _open_csv(scene_csv) as f:
            for row in csv.DictReader(f):
                sid = str(row.get("scene_id", "")).strip()
                if not sid:
                    continue
                # GIST scene.csv: image_path(scene_images/0/2.jpg), origin_image_path(scene_images/0/gist_2.jpg),
                # ppocr_image_path(scene_images/2.jpg) — 압축 안에 실제로 있는 것을 쓴다
                ips = [str(row.get(k, "") or "").strip() for k in ("image_path", "origin_image_path", "ppocr_image_path")]
                ips = [ip for ip in ips if ip]
                cand = [base / ip for ip in ips for base in (gist_dir, gist_dir.parent)]
                hit = next((c for c in cand if c.is_file()), None)
                if hit is None:
                    hit = by_stem.get(sid) or next((by_stem[Path(ip).stem] for ip in ips if Path(ip).stem in by_stem),
                                                   None)
                if hit is not None:
                    out[sid] = hit
    else:
        out = dict(by_stem)
    return out


def natural_key(s: str) -> tuple:
    """'gist_10' > 'gist_9' 처럼 숫자를 숫자로 비교."""
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s)))


def split_scenes(ids: Sequence[str], n_val: int, buffer: int) -> tuple[list[str], list[str], list[str]]:
    """장면 ID 순서로 마지막 n_val장 = 검증, 그 바로 앞 buffer장 = 버퍼(학습 제외), 나머지 = 학습."""
    s = sorted(set(ids), key=natural_key)
    n_val = min(n_val, len(s))
    val = s[len(s) - n_val:] if n_val else []
    rest = s[:len(s) - n_val]
    buf = rest[max(0, len(rest) - buffer):] if buffer else []
    train = rest[:len(rest) - len(buf)]
    return train, val, buf


def evenly_pick(ids: Sequence[str], k: int) -> list[str]:
    """순서를 지키며 고르게 k개 (k ≥ 개수면 전부)."""
    ids = list(ids)
    if k <= 0:
        return []
    if k >= len(ids):
        return ids
    idx = sorted({int(math.floor(i * len(ids) / k)) for i in range(k)})
    return [ids[i] for i in idx]


# ---------------- 흐림 ----------------

def _gray(rgb: np.ndarray) -> np.ndarray:
    a = rgb.astype(np.float32)
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def laplacian(gray: np.ndarray) -> np.ndarray:
    g = np.pad(gray, 1, mode="edge")
    return 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]


def erode(m: np.ndarray, d: int) -> np.ndarray:
    return ~dilate(~m, d) if d > 0 else m


def blur_stats(rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """(마스크 안 라플라시안 분산, 밝기 표준편차). 마스크 가장자리 2px은 빼고 (안쪽이 너무 작으면 전체 마스크)."""
    g = _gray(rgb)
    lap = laplacian(g)
    inner = erode(mask, 2)
    m = inner if inner.sum() >= 64 else mask
    if not m.any():
        return 0.0, 0.0
    return float(lap[m].var()), float(g[m].std())


def is_blurred(rgb: np.ndarray, mask: np.ndarray, cfg: dict[str, Any]) -> tuple[bool, float, float]:
    """마스크 안이 흐린가: 라플라시안 분산 < lap_var_min 이고 밝기 표준편차 ≥ flat_std
    (무늬가 있는데 경계가 뭉개짐 = 블러). 민무늬(표준편차 작음)는 흐림 아님."""
    b = dcfg(cfg).get("blur", {}) or {}
    lv, sd = blur_stats(rgb, mask)
    return (lv < float(b.get("lap_var_min", 25)) and sd >= float(b.get("flat_std", 12))), lv, sd


# ---------------- 마스크 ----------------

def _area(m: np.ndarray) -> float:
    return float(m.mean()) if m.size else 0.0


def shape_mask(kind: str, size: int, area: float, rng: np.random.Generator) -> np.ndarray:
    """size×size 안에 면적 비율 area쯤인 구멍 (위치·비율 무작위). kind: round_rect | box | band."""
    target = max(1.0, area * size * size)
    if kind == "band":
        horizontal = rng.random() < 0.7                 # 간판 줄처럼 가로 띠가 대부분
        long_ = int(rng.uniform(0.6, 1.0) * size)
        short = int(np.clip(target / max(1, long_), 4, size))
        w, h = (long_, short) if horizontal else (short, long_)
    else:
        ar = math.exp(rng.uniform(math.log(0.4), math.log(2.5)))
        w = int(np.clip(math.sqrt(target * ar), 8, size))
        h = int(np.clip(target / max(1, w), 8, size))
    x0 = int(rng.integers(0, max(1, size - w + 1)))
    y0 = int(rng.integers(0, max(1, size - h + 1)))
    canvas = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(canvas)
    box = [x0, y0, x0 + w - 1, y0 + h - 1]
    if kind == "round_rect":
        d.rounded_rectangle(box, radius=int(min(w, h) * rng.uniform(0.15, 0.45)), fill=1)
    else:
        d.rectangle(box, fill=1)
    return np.asarray(canvas, dtype=bool)


def polys_mask(polys: Sequence[Poly], size: tuple[int, int], pad: int = 0) -> np.ndarray:
    """다각형들을 칠하고 pad픽셀 넓힘. size = (W, H)."""
    canvas = Image.new("L", size, 0)
    d = ImageDraw.Draw(canvas)
    for p in polys:
        if len(p) >= 3:
            d.polygon([(float(x), float(y)) for x, y in p], fill=1)
    return dilate(np.asarray(canvas, dtype=bool), int(pad))


def band_mask(polys: Sequence[Poly], size: tuple[int, int], pad: float = 0.2) -> np.ndarray:
    """다각형마다 축 정렬 상자를 사방으로 (짧은 변 × pad)만큼 넓힌 띠. 짧은 변 기준이라 세로 글자도
    가로로 지나치게 넓어지지 않는다 (간판 전체가 구멍이 되어 LaMa가 간판을 지워 버리던 문제)."""
    W, H = size
    canvas = Image.new("L", size, 0)
    d = ImageDraw.Draw(canvas)
    for p in polys:
        if len(p) < 3:
            continue
        xs, ys = [q[0] for q in p], [q[1] for q in p]
        e = min(max(xs) - min(xs), max(ys) - min(ys)) * pad
        x0, x1 = min(xs) - e, max(xs) + e
        y0, y1 = min(ys) - e, max(ys) + e
        d.rectangle([max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1)], fill=1)
    return np.asarray(canvas, dtype=bool)


def boxes_mask(boxes: Sequence[Sequence[float]], size: tuple[int, int]) -> np.ndarray:
    W, H = size
    m = np.zeros((H, W), bool)
    for b in boxes:
        x0, y0 = max(0, int(math.floor(b[0]))), max(0, int(math.floor(b[1])))
        x1, y1 = min(W, int(math.ceil(b[2]))), min(H, int(math.ceil(b[3])))
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
    return m


# ---------------- 좌표 ----------------

def to_crop(polys: Sequence[Poly], box: Box, size: int) -> list[Poly]:
    """장면 좌표 다각형 → crop(box)을 size×size로 줄인 좌표."""
    x0, y0, x1, y1 = box
    fx, fy = size / max(1, x1 - x0), size / max(1, y1 - y0)
    return [[[(x - x0) * fx, (y - y0) * fy] for x, y in p] for p in polys]


def box_to_crop(b: Sequence[float], box: Box, size: int) -> list[float]:
    x0, y0, x1, y1 = box
    fx, fy = size / max(1, x1 - x0), size / max(1, y1 - y0)
    return [(b[0] - x0) * fx, (b[1] - y0) * fy, (b[2] - x0) * fx, (b[3] - y0) * fy]


def expand_box(b: Sequence[float], pad: float) -> list[float]:
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] - w * pad, b[1] - h * pad, b[2] + w * pad, b[3] + h * pad]


def poly_bbox(polys: Sequence[Poly]) -> Optional[Box]:
    pts = [q for p in polys for q in p]
    if not pts:
        return None
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    return int(math.floor(min(xs))), int(math.floor(min(ys))), int(math.ceil(max(xs))), int(math.ceil(max(ys)))


def crop_resize(img: Image.Image, box: Box, size: int) -> np.ndarray:
    return np.asarray(img.crop(box).convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)


def random_square(W: int, H: int, frac: tuple[float, float], rng: np.random.Generator) -> Box:
    side = int(min(W, H) * rng.uniform(frac[0], frac[1]))
    side = max(8, min(side, W, H))
    x0 = int(rng.integers(0, W - side + 1))
    y0 = int(rng.integers(0, H - side + 1))
    return x0, y0, x0 + side, y0 + side


def sign_groups(texts: Sequence[TextBox]) -> list[list[TextBox]]:
    """같은 간판(signboard_id) 글자끼리 묶음. id가 없으면 글자 하나씩."""
    groups: dict[str, list[TextBox]] = {}
    solo: list[list[TextBox]] = []
    for t in texts:
        if t.sign:
            groups.setdefault(t.sign, []).append(t)
        else:
            solo.append([t])
    return list(groups.values()) + solo


# ---------------- 엔진·결과 ----------------

TextDet = Callable[[Sequence[np.ndarray]], list[list[tuple[list, float]]]]
Ocr = Callable[[Sequence[np.ndarray]], list[list[tuple[list, str, float]]]]
Erase = Callable[[np.ndarray, np.ndarray], np.ndarray]
Faces = Callable[[np.ndarray], list[list[float]]]        # 장면 RGB → 얼굴 상자 [x0,y0,x1,y1]


@dataclass
class PrepEngines:
    text_det: TextDet
    ocr: Ocr
    erase: Erase
    faces: Faces


@dataclass
class Sample:
    kind: str                       # "A" | "B"
    image: np.ndarray               # 입력 crop (512, 글자 있을 수 있음)
    mask: np.ndarray                # bool, True = 채울 곳
    target: np.ndarray              # 정답 (A = image, B = LaMa로 구멍만 지운 것)
    prompt: str
    lap_var: float = 0.0
    std: float = 0.0
    crop_box: list[int] = field(default_factory=list)


@dataclass
class PrepStats:
    scenes: int = 0
    samples: dict[str, int] = field(default_factory=lambda: {"A": 0, "B": 0})
    dropped: dict[str, int] = field(default_factory=dict)
    lap_vars: list[float] = field(default_factory=list)
    blur_examples: list[np.ndarray] = field(default_factory=list)   # 버린 흐린 영역 (확인 그림용, 최대 12)

    def blurred(self, kind: str, rgb: np.ndarray, mask: np.ndarray) -> None:
        self.drop(f"{kind}_blur")
        if len(self.blur_examples) < 12:
            self.blur_examples.append(overlay(rgb, mask))

    def drop(self, why: str, n: int = 1) -> None:
        self.dropped[why] = self.dropped.get(why, 0) + n

    def summary(self) -> dict[str, Any]:
        lv = np.asarray(self.lap_vars, dtype=float)
        q = {f"p{p}": round(float(np.percentile(lv, p)), 1) for p in (5, 25, 50, 75)} if lv.size else {}
        return {"scenes": self.scenes, "samples": dict(self.samples), "total": sum(self.samples.values()),
                "dropped": dict(sorted(self.dropped.items())), "lap_var": q}


def load_scene(path: Path, exif: bool) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im) if exif else im
        return im.convert("RGB")


# ---------------- A ----------------

def a_forbidden(crop_box: Box, texts: Sequence[TextBox], dets: Sequence[tuple[list, float]],
                faces: Sequence[Sequence[float]], cfg: dict[str, Any]) -> np.ndarray:
    """A 구멍을 두면 안 되는 곳 (512 crop 기준): GIST 글자 + 글자 위치 찾기(점수 a_det_score 이상), a_text_pad 넓힘,
    + 얼굴 상자(a_face_pad 넓힘)."""
    d = dcfg(cfg)
    size = int(d.get("size", 512))
    polys = to_crop([t.poly for t in texts], crop_box, size)
    th = float(d.get("a_det_score", 0.3))
    polys += [p for p, s in dets if s >= th and len(p) >= 3]
    m = polys_mask(polys, (size, size), int(round(float(d.get("a_text_pad", 0.03)) * size)))
    fp = float(d.get("a_face_pad", 0.3))
    fboxes = [box_to_crop(expand_box(f, fp), crop_box, size) for f in faces]
    return m | boxes_mask(fboxes, (size, size))


def place_a_mask(forbidden: np.ndarray, cfg: dict[str, Any], rng: np.random.Generator) -> Optional[np.ndarray]:
    """금지 영역과 겹치지 않는 구멍 (a_tries번 시도). 못 찾으면 None."""
    d = dcfg(cfg)
    size = forbidden.shape[0]
    lo, hi = d.get("a_mask_area", [0.05, 0.35])
    shapes = list(d.get("a_mask_shapes", ["round_rect", "box", "band"]))
    for _ in range(int(d.get("a_tries", 40))):
        m = shape_mask(shapes[int(rng.integers(0, len(shapes)))], size, float(rng.uniform(lo, hi)), rng)
        if m.any() and not (m & forbidden).any():
            return m
    return None


# ---------------- B ----------------

def b_crop_box(group: Sequence[TextBox], W: int, H: int, cfg: dict[str, Any]) -> Optional[Box]:
    b = poly_bbox([t.poly for t in group])
    if b is None:
        return None
    x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    ctx = float(dcfg(cfg).get("b_context", 0.5))
    return context_box((x0, y0, x1, y1), W, H, ctx, 128, square=True)


def b_mask(group: Sequence[TextBox], crop_box: Box, cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    d = dcfg(cfg)
    size = int(d.get("size", 512))
    polys = to_crop([t.poly for t in group], crop_box, size)
    if rng.random() < float(d.get("b_band_prob", 0.5)):
        return band_mask(polys, (size, size))
    return polys_mask(polys, (size, size), int(round(float(d.get("b_dilate", 0.015)) * size)))


def b_target(image: np.ndarray, mask: np.ndarray, erase: Erase) -> np.ndarray:
    """LaMa 결과를 구멍 안에만 (구멍 밖은 원래 crop 그대로)."""
    out = np.asarray(erase(image, mask), dtype=np.uint8)
    m = mask[..., None]
    return np.where(m, out, image).astype(np.uint8)


def b_has_text(target: np.ndarray, mask: np.ndarray, dets, lines, cfg: dict[str, Any]) -> tuple[bool, str]:
    """B 정답에 글자가 남았나: 3단계 가짜 글자 검사(fake_text_lines) 또는 영역 OCR(check_lines)."""
    fk = fake_text_lines(dets, mask, cfg)
    if fk.fail:
        return True, "fake_text"
    chk = check_lines(lines, mask, cfg)
    if chk.fail:
        return True, "ocr"
    return False, ""


# ---------------- 장면 하나 ----------------

def plan_kinds(n: int, has_text: bool, cfg: dict[str, Any], rng: np.random.Generator) -> list[str]:
    ar = float(dcfg(cfg).get("a_ratio", 0.7))
    return ["A" if (not has_text or rng.random() < ar) else "B" for _ in range(n)]


def prepare_scene(img: Image.Image, texts: Sequence[TextBox], n: int, eng: PrepEngines, cfg: dict[str, Any],
                  rng: np.random.Generator, stats: PrepStats) -> list[Sample]:
    """장면 하나 → 샘플 n개 이하 (버린 것은 stats.dropped에 사유별로)."""
    d = dcfg(cfg)
    size = int(d.get("size", 512))
    W, H = img.size
    rgb = np.asarray(img)
    kinds = plan_kinds(n, bool(texts), cfg, rng)
    out: list[Sample] = []

    # A
    n_a = kinds.count("A")
    if n_a:
        faces = eng.faces(rgb)
        frac = tuple(d.get("a_crop", [0.3, 0.7]))
        boxes = [random_square(W, H, frac, rng) for _ in range(n_a)]
        crops = [crop_resize(img, b, size) for b in boxes]
        dets = eng.text_det(crops)
        for b, c, dt in zip(boxes, crops, dets):
            forb = a_forbidden(b, texts, dt, faces, cfg)
            m = place_a_mask(forb, cfg, rng)
            if m is None:
                stats.drop("a_no_place")
                continue
            blurred, lv, sd = is_blurred(c, m, cfg)
            stats.lap_vars.append(lv)
            if blurred:
                stats.blurred("a", c, m)
                continue
            out.append(Sample("A", c, m, c, str(d.get("prompt_a", "natural background, no text")), lv, sd, list(b)))

    # B
    n_b = kinds.count("B")
    if n_b:
        groups = sign_groups(texts)
        order = rng.permutation(len(groups))[:n_b]
        cands: list[Sample] = []
        for gi in order:
            g = groups[int(gi)]
            cb = b_crop_box(g, W, H, cfg)
            if cb is None:
                stats.drop("b_bad_box")
                continue
            c = crop_resize(img, cb, size)
            m = b_mask(g, cb, cfg, rng)
            lo, hi = d.get("b_mask_area", [0.02, 0.5])
            a = _area(m)
            if not (float(lo) <= a <= float(hi)):
                stats.drop("b_area")
                continue
            blurred, lv, sd = is_blurred(c, m, cfg)
            stats.lap_vars.append(lv)
            if blurred:
                stats.blurred("b", c, m)
                continue
            cands.append(Sample("B", c, m, c, str(d.get("prompt_b", "")), lv, sd, list(cb)))
        stats.drop("b_fewer_signs", max(0, n_b - len(order)))
        if cands:
            for s in cands:
                s.target = b_target(s.image, s.mask, eng.erase)
            tdets = eng.text_det([s.target for s in cands])
            tlines = eng.ocr([s.target for s in cands])
            for s, dt, ln in zip(cands, tdets, tlines):
                left, why = b_has_text(s.target, s.mask, dt, ln, cfg)
                if left:
                    stats.drop(f"b_text_left_{why}")
                    continue
                if is_blurred(s.target, s.mask, cfg)[0]:        # LaMa가 큰 구멍을 뭉개 채운 정답 → 버림
                    stats.blurred("b_target", s.target, s.mask)
                    continue
                out.append(s)

    stats.scenes += 1
    for s in out:
        stats.samples[s.kind] += 1
    return out


def val_region(img: Image.Image, texts: Sequence[TextBox], cfg: dict[str, Any],
               rng: np.random.Generator) -> Optional[tuple[np.ndarray, np.ndarray, list[int]]]:
    """검증 장면의 간판 글자 영역 하나 (가장 큰 간판부터, 흐리지 않고 면적이 맞는 것): (crop, 마스크, crop 상자)."""
    d = dcfg(cfg)
    size = int(d.get("size", 512))
    W, H = img.size
    lo, hi = d.get("b_mask_area", [0.02, 0.5])

    def area_of(g):
        b = poly_bbox([t.poly for t in g])
        return 0 if b is None else (b[2] - b[0]) * (b[3] - b[1])
    for g in sorted(sign_groups(texts), key=area_of, reverse=True):
        cb = b_crop_box(g, W, H, cfg)
        if cb is None:
            continue
        c = crop_resize(img, cb, size)
        m = polys_mask(to_crop([t.poly for t in g], cb, size), (size, size),
                       int(round(float(d.get("b_dilate", 0.015)) * size)))
        if not (float(lo) <= _area(m) <= float(hi)) or is_blurred(c, m, cfg)[0]:
            continue
        return c, m, list(cb)
    return None


# ---------------- 저장 ----------------

def save_sample(s: Sample, out_dir: Path, sid: str, quality: int = 95) -> dict[str, Any]:
    """images/{sid}.jpg, masks/{sid}.png, (B만) targets/{sid}.jpg → manifest 한 줄 (out_dir 기준 상대 경로)."""
    for sub in ("images", "masks", "targets"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    img_rel, mask_rel = f"images/{sid}.jpg", f"masks/{sid}.png"
    Image.fromarray(s.image).save(out_dir / img_rel, quality=quality)
    Image.fromarray(s.mask.astype(np.uint8) * 255, "L").save(out_dir / mask_rel)
    tgt_rel = img_rel
    if s.kind == "B":
        tgt_rel = f"targets/{sid}.jpg"
        Image.fromarray(s.target).save(out_dir / tgt_rel, quality=quality)
    return {"id": sid, "kind": s.kind, "image": img_rel, "mask": mask_rel, "target": tgt_rel, "prompt": s.prompt,
            "mask_frac": round(_area(s.mask), 4), "lap_var": round(s.lap_var, 1), "crop_box": s.crop_box}


def read_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def overlay(rgb: np.ndarray, mask: np.ndarray, color=(255, 0, 80), alpha: float = 0.45) -> np.ndarray:
    a = rgb.astype(np.float32).copy()
    a[mask] = a[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
    return a.clip(0, 255).astype(np.uint8)


def sample_sheet(samples: Sequence[Sample], cell: int = 192) -> Image.Image:
    """확인용: 줄마다 [입력+구멍 | 정답]."""
    rows = max(1, len(samples))
    sheet = Image.new("RGB", (cell * 2, cell * rows), (255, 255, 255))
    for i, s in enumerate(samples):
        sheet.paste(Image.fromarray(overlay(s.image, s.mask)).resize((cell, cell)), (0, i * cell))
        sheet.paste(Image.fromarray(s.target).resize((cell, cell)), (cell, i * cell))
    return sheet
