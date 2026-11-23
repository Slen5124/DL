"""사진 → 1~6단계 분석 CLI. 결과는 사진마다 폴더 하나, 요약은 outputs/run_log.txt에 한 줄씩.

    python -m pg.analyze --image a.jpg b.png
    python -m pg.analyze --dir 사진폴더 --out outputs/analyze_1116_1400
    python -m pg.analyze --image outputs/ocr_test.png --dir 사진폴더     # 같이 써도 됨

사진마다 <out>/<이름>/ 에 저장:
    <이름>_work.jpg      작업 사본 (회전 반영, 메타데이터 없음, 긴 변 2048) — 좌표·마스크 기준
    <이름>_original.jpg  원본 해상도 사본 (메타데이터 없음) — 3단계 합성용
    elements.json        요소 목록 (python -m pg.pipeline --elements 로 다시 점수 계산 가능)
    analysis.json        점수 결과 + image(크기·축소 비율·좌표 기준) + run(단계 시간·오류)
                         + choices(요소별 등급·기본 처리·허용 처리·확인 필요 — 4단계 화면이 그대로 씀)
    rejected.json        CLIP이 '기타'로 뺀 후보 (reason: clip_other_sure | clip_other_no_info)
    overlay.png          요소 색·번호·클래스 표시. 확정 = 실선(기여도 색), 추정 = 주황 점선 [INF?],
                         약한 후보 = 회색 가는 실선 [weak], 제외 후보 = 회색 점선. 거울 글자는 MIRROR, text_scan은 (scan)
    masks/               요소별 마스크 PNG (작업 사본 크기)
    errors.txt           오류가 있을 때만, 자세한 내용
원본 사진은 읽기만 한다.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

from PIL import Image, ImageDraw, ImageFont

from pg.config import load_config
from pg.pipeline import Stage, build_stages, enabled_modules, run_stages
from pg.preprocess import prepare_input
from pg.schema import Element
from pg.score import analyze

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
LEVEL_COLORS = {"red": (230, 40, 40), "orange": (245, 140, 0), "yellow": (235, 200, 0), "none": (150, 150, 150)}
REJECT_COLOR = (128, 128, 128)
INFERRED_COLOR = (245, 140, 0)
WEAK_COLOR = (160, 160, 160)
DEFAULT_LOG = Path("outputs") / "run_log.txt"


# ---------------- 입력 ----------------

def collect_images(images: Sequence[str] = (), dirs: Sequence[str] = ()) -> list[Path]:
    out: list[Path] = []
    for p in images:
        out.append(Path(p))
    for d in dirs:
        out += sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
    seen, uniq = set(), []
    for p in out:
        k = p.resolve()
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


def unique_name(stem: str, used: set[str]) -> str:
    name, i = stem, 2
    while name in used:
        name = f"{stem}_{i}"
        i += 1
    used.add(name)
    return name


# ---------------- 그림 ----------------

def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # Pillow 10.0
        return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, color, font) -> None:
    x, y = xy
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    x = max(0, min(x, draw.im.size[0] - tw - 6))      # 오른쪽 끝에서 잘리지 않게
    y = max(0, y - th - 4)
    draw.rectangle([x, y, x + tw + 6, y + th + 4], fill=color)
    draw.text((x + 3, y + 2 - t), text, fill=(255, 255, 255), font=font)


def _dashed_rect(draw: ImageDraw.ImageDraw, box, color, width: int, dash: int = 10, gap: int = 6) -> None:
    x1, y1, x2, y2 = box
    for (ax, ay, bx, by) in [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        length = max(abs(bx - ax), abs(by - ay))
        if length <= 0:
            continue
        pos = 0.0
        while pos < length:
            e = min(pos + dash, length)
            draw.line([(ax + (bx - ax) * pos / length, ay + (by - ay) * pos / length),
                       (ax + (bx - ax) * e / length, ay + (by - ay) * e / length)], fill=color, width=width)
            pos += dash + gap


def draw_overlay(work_path: Path, elements: list[Element], rejected: list[dict], out_path: Path) -> None:
    img = Image.open(work_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    lw = max(2, W // 400)
    font = _font(max(12, W // 90))

    for r in rejected:                                  # 제외된 후보: 회색 점선
        if r.get("bbox"):
            _dashed_rect(draw, r["bbox"], REJECT_COLOR, lw)
            _label(draw, (r["bbox"][0], r["bbox"][1]), f"x {r.get('class', '')} ({r.get('clip_label', '')})",
                   REJECT_COLOR, font)

    banner_y = H - 4
    for e in elements:
        tier = e.risk_tier or "confirmed"
        color = LEVEL_COLORS.get(e.level, LEVEL_COLORS["none"])
        if tier == "inferred":
            color = INFERRED_COLOR
        elif tier == "weak":
            color = WEAK_COLOR
        tag = {"inferred": " [INF?]", "weak": " [weak]"}.get(tier, "")
        text = (f"#{e.id} {e.cls} {e.det_conf:.2f}{tag}" + (" MIRROR" if e.ocr_mirrored else "")
                + (" (scan)" if e.source == "text_scan" else ""))
        if e.cls == "window_view":                       # 사진 전체라 상자 대신 왼쪽 아래 글자
            _label(draw, (4, banner_y), text, color, font)
            banner_y -= font.size + 10 if hasattr(font, "size") else 24
            continue
        for poly in e.text_polygons:
            pts = [(float(x), float(y)) for x, y in poly]
            if len(pts) >= 2:
                draw.line(pts + [pts[0]], fill=color, width=1)
        if e.bbox:
            if tier == "inferred":
                _dashed_rect(draw, e.bbox, color, lw)
            else:
                draw.rectangle(e.bbox, outline=color, width=1 if tier == "weak" else lw)
            _label(draw, (e.bbox[0], e.bbox[1]), text, color, font)
    img.save(out_path)


# ---------------- 한 장 처리 ----------------

def _fmt_timings(t: dict[str, float]) -> str:
    return " ".join(f"{k} {v:.2f}" for k, v in t.items()) + " (s)"


def process_one(src: Path, photo_dir: Path, stages: list[Stage], cfg: dict[str, Any],
                stem: Optional[str] = None) -> dict[str, Any]:
    """사진 한 장. 실패해도 예외를 밖으로 던지지 않고 요약 dict에 오류를 담는다.
    stem: 결과 파일 이름 앞부분 (기본은 원래 파일 이름. 4단계 화면은 'photo' — 파일 이름에 개인정보가 있을 수 있음)"""
    summary: dict[str, Any] = {"name": photo_dir.name, "src": str(src), "timings": {}, "errors": [],
                               "n_elements": 0, "n_rejected": 0, "scores": None}
    photo_dir.mkdir(parents=True, exist_ok=True)
    pre = cfg.get("preprocess", {}) or {}
    t0 = time.perf_counter()
    try:
        prep = prepare_input(src, photo_dir, stem=stem or src.stem, max_side=pre.get("work_max_side", 2048),
                             quality=pre.get("jpeg_quality", 95))
    except Exception as ex:
        summary["timings"]["prep"] = round(time.perf_counter() - t0, 3)
        summary["errors"].append(" ".join(f"prep: {type(ex).__name__}: {ex}".split())[:300])
        (photo_dir / "errors.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return summary
    summary["timings"]["prep"] = round(time.perf_counter() - t0, 3)

    run = run_stages(prep.work_path, stages, cfg)
    summary["timings"].update(run.timings)
    summary["errors"] += run.errors

    with Image.open(prep.work_path) as im:
        work_size = list(im.size)
    t1 = time.perf_counter()
    a = analyze(run.elements, cfg, image_id=photo_dir.name, scale=prep.scale, image_size=tuple(work_size))
    summary["timings"]["score"] = round(time.perf_counter() - t1, 3)
    d = a.to_dict()
    d["image"] = {
        "source": str(src),
        "work_file": prep.work_path.name,
        "original_file": prep.original_path.name,
        "work_size": work_size,                     # [가로, 세로]
        "original_size": list(prep.size),
        "scale": prep.scale,                        # 원본 좌표 = 작업 좌표 / scale
        "coords": "work",
        "mask_space": "work",
        "note": "bbox·text_polygons·마스크는 작업 사본 기준. 3단계에서 원본 크기로 키워 쓴다 (÷ scale).",
        "gps_found": prep.gps is not None,          # 좌표 값은 결과 파일에 남기지 않음
    }
    allowed = (cfg.get("actions", {}) or {}).get("allowed", {}) or {}
    d["choices"] = {str(e.id): {"tier": e.risk_tier, "default": e.action,
                                "allowed": list(allowed.get(e.cls, ["keep", "blur"])), "review": e.needs_review}
                    for e in a.elements}
    d["run"] = {"timings": summary["timings"], "errors": run.errors, "warnings": run.warnings, "notes": run.notes,
                "n_rejected": len(run.rejected),
                "reclassified": {str(k): v for k, v in run.reclassified.items()}}   # CLIP 재분류 원래→바뀐

    (photo_dir / "elements.json").write_text(
        json.dumps({"image_id": photo_dir.name, "elements": [e.to_dict() for e in a.elements]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (photo_dir / "analysis.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    (photo_dir / "rejected.json").write_text(json.dumps(run.rejected, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        draw_overlay(prep.work_path, a.elements, run.rejected, photo_dir / "overlay.png")
    except Exception as ex:
        summary["errors"].append(" ".join(f"overlay: {type(ex).__name__}: {ex}".split())[:300])
        run.tracebacks.append(f"[overlay]\n{traceback.format_exc()}")
    if run.tracebacks:
        (photo_dir / "errors.txt").write_text("\n".join(run.tracebacks), encoding="utf-8")

    tiers = {"confirmed": 0, "inferred": 0, "weak": 0}
    for e in a.elements:
        tiers[e.risk_tier] = tiers.get(e.risk_tier, 0) + 1
    summary.update(n_elements=len(a.elements), n_rejected=len(run.rejected), warnings=run.warnings, tiers=tiers,
                   notes=run.notes,
                   scores={ax: s.score for ax, s in a.scores.items()})
    return summary


def log_line(s: dict[str, Any]) -> str:
    sc = s.get("scores")
    score = f"위치 {sc['location']:.1f} 신원 {sc['identity']:.1f}" if sc else "점수 -"
    notes = (" | " + ", ".join(s["notes"])) if s.get("notes") else ""
    warn = (" | 경고: " + "; ".join(s["warnings"])) if s.get("warnings") else ""
    err = "; ".join(s["errors"]) if s["errors"] else "-"
    t = s.get("tiers") or {}
    tiers = f" 확정 {t.get('confirmed', 0)} 추정 {t.get('inferred', 0)} 약함 {t.get('weak', 0)}" if t else ""
    return (f"{s['name']} | {_fmt_timings(s['timings'])} | 요소 {s['n_elements']} (제외 {s['n_rejected']}){tiers} | "
            f"{score}{notes}{warn} | 오류: {err}")


def _append_log(log_path: Path, lines: list[str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line.replace("\n", " ") + "\n")


def run(images: list[Path], out_dir: Path, cfg: dict[str, Any], stages: Optional[list[Stage]] = None,
        log_path: Path = DEFAULT_LOG) -> list[dict[str, Any]]:
    from pg.models import device_name, ocr_model_summary, thread_summary
    stages = build_stages(cfg) if stages is None else stages
    out_dir.mkdir(parents=True, exist_ok=True)
    mods = enabled_modules(cfg)
    ocr_info = f" | {ocr_model_summary(cfg.get('ocr'))}" if "ocr" in mods else ""
    _append_log(log_path, [f"== {datetime.now():%Y-%m-%d %H:%M} | {device_name()} | {thread_summary(cfg.get('ocr'))}"
                           f"{ocr_info} | 모듈: {' '.join(mods)} | 사진 {len(images)} | out: {out_dir} =="])
    used: set[str] = set()
    results = []
    for src in images:
        s = process_one(src, out_dir / unique_name(src.stem, used), stages, cfg)
        line = log_line(s)
        print(line, flush=True)
        _append_log(log_path, [line])
        results.append(s)
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    from pg.models import limit_threads
    limit_threads()                     # 컨테이너에서 128 스레드로 뜨는 것 방지 (실제 배정 CPU 수로)
    ap = argparse.ArgumentParser(description="사진 → 위험 요소 탐지·검증·마스크·두 축 점수")
    ap.add_argument("--image", nargs="+", action="extend", default=[], help="사진 경로 (여러 개 가능)")
    ap.add_argument("--dir", action="append", default=[], help="사진 폴더 (하위 폴더는 안 봄)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본 outputs/analyze_MMDD_HHMM)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=str(DEFAULT_LOG), help="요약 로그 (기본 outputs/run_log.txt)")
    args = ap.parse_args(argv)

    images = collect_images(args.image, args.dir)
    if not images:
        ap.error("사진이 없습니다. --image 또는 --dir 를 확인하세요.")
    missing = [p for p in images if not p.exists()]
    if missing:
        ap.error("없는 파일: " + ", ".join(map(str, missing)))
    out = Path(args.out) if args.out else Path("outputs") / f"analyze_{datetime.now():%m%d_%H%M}"
    run(images, out, load_config(args.config), log_path=Path(args.log))
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
