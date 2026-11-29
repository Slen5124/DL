"""발표용 내보내기: 사진 하나 → 슬라이드에 바로 쓰는 그림 묶음 (4단계 화면 버튼, scripts/export_slides.py).

    <out>/<stem>_side.png     처리 전(가림) | 처리 후 나란히, 제목에 점수
    <out>/<stem>_before.jpg   처리 전 (가림 적용)
    <out>/<stem>_after.jpg    처리 후 (safe.jpg 그대로 복사 — 다시 저장하지 않음)
    <out>/<stem>_zooms.png    바뀐 곳 확대(처리 전 | 처리 후) 모음 한 장 (바뀐 곳이 없으면 없음)
    <out>/<stem>_story.png    make_story 6패널 (가림 적용) + <out>/panels/<stem>_story_*.png 낱장

stem은 photo_01 같은 번호 — 원래 사진 이름을 파일 이름에 쓰지 않는다. 그림에는 OCR 원문·정보 값을 쓰지 않는다.
입력(2단계·3단계 결과, 4단계 세션 폴더)은 읽기만 한다.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from pg.config import PROJECT_ROOT
from pg.redact import apply_redaction, redact_boxes, scfg

SLIDES_ROOT = PROJECT_ROOT / "outputs" / "slides"


def _read(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _rgb(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def load_story_module():
    spec = importlib.util.spec_from_file_location("make_story", PROJECT_ROOT / "scripts" / "make_story.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------- 입력 찾기 ----------------

def _original_of(analysis_dir: Path) -> Path:
    a = _read(analysis_dir / "analysis.json")
    name = (a.get("image", {}) or {}).get("original_file")
    p = analysis_dir / name if name else None
    if p is None or not p.is_file():
        p = next(iter(sorted(analysis_dir.glob("*_original.jpg"))), None)
    if p is None:
        raise FileNotFoundError(f"{analysis_dir}: 원본 해상도 사본(*_original.jpg) 없음")
    return p


def pair_source(analysis_dir: Path, process_dir: Path) -> dict[str, Any]:
    """2단계 사진 폴더 + 3단계 사진 폴더 → 내보내기 입력."""
    analysis_dir, process_dir = Path(analysis_dir), Path(process_dir)
    a = _read(analysis_dir / "analysis.json")
    rep = _read(process_dir / "report.json")
    if rep.get("error") or not (process_dir / "safe.jpg").is_file():
        raise FileNotFoundError(f"{process_dir}: 3단계 결과(safe.jpg·report.json) 없음")
    sc = rep.get("scores", {}) or {}
    return {"analysis_dir": analysis_dir, "process_dir": process_dir, "analysis": a,
            "before_path": _original_of(analysis_dir), "after_path": process_dir / "safe.jpg",
            "records": rep.get("elements", []) or [], "names": {},
            "before_scores": sc.get("before"), "after_scores": sc.get("after"),
            "explain_before": (rep.get("explain") or {}).get("before") or a.get("explain") or None,
            "explain_after": (rep.get("explain") or {}).get("after")}


def session_source(session_dir: Path) -> dict[str, Any]:
    """4단계 세션 폴더 → 내보내기 입력. 처리 전 = photo/ 원본 사본, 처리 후 = 마지막으로 처리한 round의 safe.jpg,
    바뀐 곳 = 모든 round 기록 (모두 원본 해상도 좌표)."""
    session_dir = Path(session_dir)
    photo = session_dir / "photo"
    a = _read(photo / "analysis.json")
    rounds = sorted((p for p in session_dir.glob("round*") if (p / "safe.jpg").is_file() and (p / "report.json").is_file()),
                    key=lambda p: int("".join(ch for ch in p.name if ch.isdigit()) or 0))
    if not rounds:
        raise FileNotFoundError(f"{session_dir}: 처리 결과(round*/safe.jpg)가 없어요. 먼저 처리하세요")
    records, names = [], {}
    for r in rounds:
        rep = _read(r / "report.json")
        records += rep.get("records", []) or []
        names.update({int(k): v for k, v in (rep.get("names", {}) or {}).items()})
    first, last = _read(rounds[0] / "report.json"), _read(rounds[-1] / "report.json")
    before = {ax: float(v.get("score", 0.0)) if isinstance(v, dict) else float(v)
              for ax, v in (a.get("scores", {}) or {}).items()} or first.get("before")
    return {"analysis_dir": photo, "process_dir": rounds[0], "analysis": a,
            "before_path": _original_of(photo), "after_path": rounds[-1] / "safe.jpg",
            "records": records, "names": names, "before_scores": before,
            "after_scores": last.get("after"),
            "explain_before": (first.get("explain") or {}).get("before") or a.get("explain") or None,
            "explain_after": (last.get("explain") or {}).get("after")}


# ---------------- 그림 ----------------

def _title(korean: bool, ko: str, en: str, s: Optional[dict]) -> str:
    if not s:
        return ko if korean else en
    loc, ide = float(s.get("location", 0.0)), float(s.get("identity", 0.0))
    return f"{ko}  위치 {loc:.1f} / 신원 {ide:.1f}" if korean else f"{en}  location {loc:.1f} / identity {ide:.1f}"


def side_by_side(before: Image.Image, after: Image.Image, titles: tuple[str, str], cfg: dict[str, Any],
                 width: int = 2000) -> Image.Image:
    from pg.redact import _font
    half = width // 2
    f = half / before.width
    size = (half, max(1, round(before.height * f)))
    b, a = before.resize(size, Image.LANCZOS), after.resize(size, Image.LANCZOS)
    font, _ = _font(cfg, max(18, width // 60))
    head = max(48, width // 28)
    canvas = Image.new("RGB", (half * 2 + 12, head + size[1]), (255, 255, 255))
    canvas.paste(b, (0, head))
    canvas.paste(a, (half + 12, head))
    d = ImageDraw.Draw(canvas)
    d.text((10, head // 4), titles[0], fill=(0, 0, 0), font=font)
    d.text((half + 22, head // 4), titles[1], fill=(0, 0, 0), font=font)
    return canvas


def zoom_sheet(before: np.ndarray, after: np.ndarray, regions: Sequence[dict], cfg: dict[str, Any],
               korean: bool, per_row: int = 3, width: int = 1800) -> Optional[Image.Image]:
    from pg.process.compare import caption, zoom_pairs
    from pg.redact import _font
    pairs = zoom_pairs(before, after, regions, height=320)
    if not pairs:
        return None
    cell_w = (width - 16 * (per_row + 1)) // per_row
    fitted = []
    for img, r in pairs:
        f = min(cell_w / img.width, 1.0)
        fitted.append((img.resize((max(1, round(img.width * f)), max(1, round(img.height * f))), Image.LANCZOS), r))
    cell_h = max(i.height for i, _ in fitted)
    cap = 34
    rows = (len(fitted) + per_row - 1) // per_row
    font, _ = _font(cfg, 20)
    head = 50
    canvas = Image.new("RGB", (width, head + rows * (cell_h + cap + 16) + 10), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((16, 12), "바뀐 곳 확대 (처리 전 | 처리 후)" if korean else "Changed areas (before | after)",
           fill=(0, 0, 0), font=font)
    for k, (img, r) in enumerate(fitted):
        row, col = divmod(k, per_row)
        x, y = 16 + col * (cell_w + 16), head + row * (cell_h + cap + 16)
        canvas.paste(img, (x, y))
        d.text((x, y + img.height + 6), caption(r, korean), fill=r["color"], font=font)
    return canvas


# ---------------- 내보내기 ----------------

def export_photo(src: dict[str, Any], out_dir: Path, stem: str, cfg: dict[str, Any], redact: Optional[bool] = None,
                 redact_faces: Optional[bool] = None, story: bool = True) -> dict[str, Any]:
    """사진 하나의 발표용 묶음. 반환 {files, redacted(가린 상자 수)}. out_dir는 입력 폴더 밖이어야 한다."""
    from pg.process.compare import changed_regions, check_same_size
    from pg.redact import _font
    out_dir = Path(out_dir)
    for p in (src["analysis_dir"], src["process_dir"]):
        p = Path(p).resolve()
        o = out_dir.resolve()
        if o == p or p in o.parents:
            raise ValueError("내보내기 폴더가 입력 결과 폴더 안입니다 (입력은 읽기만 함)")
    out_dir.mkdir(parents=True, exist_ok=True)
    redact = scfg(cfg)["redact_before"] if redact is None else redact
    a = src["analysis"]
    scale = float((a.get("image", {}) or {}).get("scale", 1.0)) or 1.0
    before = _rgb(src["before_path"])
    after = _rgb(src["after_path"])
    check_same_size(before, after)
    boxes = redact_boxes(a.get("elements", []), cfg, redact_faces, base_dir=src["analysis_dir"]) if redact else []
    before_r = apply_redaction(before, boxes, 1.0 / scale, cfg)
    korean = _font(cfg, 12)[1]
    files = []

    p = out_dir / f"{stem}_before.jpg"
    before_r.save(p, quality=95)
    files.append(p)
    p = out_dir / f"{stem}_after.jpg"
    shutil.copyfile(src["after_path"], p)                     # 처리 후 사진은 그대로 (다시 저장하지 않음)
    files.append(p)
    titles = (_title(korean, "처리 전", "BEFORE", src.get("before_scores")),
              _title(korean, "처리 후", "AFTER", src.get("after_scores")))
    p = out_dir / f"{stem}_side.png"
    side = side_by_side(before_r, Image.fromarray(after), titles, cfg)
    from pg.process.__main__ import add_explain_strip     # 맨 위 '위치: 반경 … · 신원: …단계' (한글 글꼴 있을 때)
    side = add_explain_strip(side, src.get("explain_before"), src.get("explain_after"),
                             _font(cfg, max(18, 2000 // 60))[0], korean)
    side.save(p)
    files.append(p)
    regions = changed_regions(src.get("records", []), src.get("names") or {})
    z = zoom_sheet(np.asarray(before_r), after, regions, cfg, korean)
    if z is not None:
        p = out_dir / f"{stem}_zooms.png"
        z.save(p)
        files.append(p)
    drawn: list[str] = []
    if story:
        ms = load_story_module()
        res = ms.make_story(Path(src["analysis_dir"]), Path(src["process_dir"]), out_dir / f"{stem}_story.png",
                            cfg=cfg, redact=redact, redact_faces=redact_faces)
        files += [res["out"], *res["panels"]]
        drawn = res["drawn"]
    return {"files": files, "redacted": len(boxes), "drawn": drawn,
            "titles": [*titles, *_captions(regions, korean)]}


def _captions(regions: Sequence[dict], korean: bool) -> list[str]:
    from pg.process.compare import caption
    return [caption(r, korean) for r in regions]


def export_session(session_dir: Path, cfg: dict[str, Any], out_root: Path = SLIDES_ROOT,
                   redact: Optional[bool] = None, redact_faces: Optional[bool] = None) -> dict[str, Any]:
    """4단계 세션 → outputs/slides/<세션 이름>/photo_01_*. 다시 누르면 같은 폴더에 덮어쓴다 (만든 그림만)."""
    session_dir = Path(session_dir)
    out = Path(out_root) / session_dir.name
    res = export_photo(session_source(session_dir), out, "photo_01", cfg, redact, redact_faces)
    res["dir"] = out
    return res
