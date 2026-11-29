"""3단계 CLI: 2단계 결과 폴더 → 처리된 사진.

    python -m pg.process --analysis outputs/analyze_1116_1400/street          # 사진 하나
    python -m pg.process --analysis outputs/analyze_1116_1400/street --actions my_actions.json
    python -m pg.process --analysis outputs/analyze_1116_1400                 # 폴더 전체

처리 선택: 기본은 analysis.json의 요소별 추천(action).
  - 사진 폴더 안에 actions.json({요소id: keep|blur|erase|replace|fake_qr})이 있으면 자동으로 덮어씀
  - --actions 는 사진 하나를 처리할 때만 (사진 폴더의 actions.json보다 우선)
사진마다 <out>/<이름>/ 에 저장: safe.jpg(원본 해상도, 메타데이터 없음), compare.png, report.json,
  candidates/(교체 후보), reeval/(재분석 작업 파일). 2단계 결과 폴더와 원본 사진은 읽기만 한다.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pg.config import load_config, project_path
from pg.process.core import Engines, default_engines, resolve_actions, run_with_qa
from pg.schema import Element

DEFAULT_LOG = Path("outputs") / "run_log.txt"


@dataclass
class PhotoInput:
    name: str
    dir: Path
    original: np.ndarray
    elements: list[Element]
    scale: float
    scores_before: dict[str, float]


def find_photo_dirs(path: Path) -> list[Path]:
    if (path / "analysis.json").exists():
        return [path]
    return sorted(p for p in path.iterdir() if p.is_dir() and (p / "analysis.json").exists())


def load_photo(photo_dir: Path) -> PhotoInput:
    a = json.loads((photo_dir / "analysis.json").read_text(encoding="utf-8"))
    img_info = a.get("image", {}) or {}
    orig_name = img_info.get("original_file")
    orig = photo_dir / orig_name if orig_name else next(iter(sorted(photo_dir.glob("*_original.jpg"))), None)
    if orig is None or not orig.exists():
        raise FileNotFoundError(f"{photo_dir}: 원본 해상도 사본(*_original.jpg)이 없음")
    with Image.open(orig) as im:
        original = np.asarray(im.convert("RGB"))
    elements = [Element.from_dict(d) for d in a["elements"]]
    from pg.segment import resolve_masks
    resolve_masks(elements, photo_dir)                       # masks/…_outline.png (SAM 윤곽)을 찾을 수 있게
    scores = {ax: float(s["score"]) for ax, s in (a.get("scores", {}) or {}).items()}
    return PhotoInput(photo_dir.name, photo_dir, original, elements, float(img_info.get("scale", 1.0)), scores)


def load_actions(path: Optional[Path]) -> dict[int, str]:
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in data.items()}


# ---------------- 비교 그림 ----------------

def _font(cfg: dict[str, Any], size: int):
    path = project_path(((cfg.get("process", {}) or {}).get("output", {}) or {}).get("font", "models/fonts/NanumGothic.ttf"))
    if path.exists():
        try:
            return ImageFont.truetype(str(path), size), True
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size), False
    except TypeError:
        return ImageFont.load_default(), False


def _dashed(d: ImageDraw.ImageDraw, box, color, width: int, dash: int = 10, gap: int = 6) -> None:
    x1, y1, x2, y2 = box
    for ax, ay, bx, by in [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        length = max(abs(bx - ax), abs(by - ay))
        pos = 0.0
        while length > 0 and pos < length:
            e = min(pos + dash, length)
            d.line([(ax + (bx - ax) * pos / length, ay + (by - ay) * pos / length),
                    (ax + (bx - ax) * e / length, ay + (by - ay) * e / length)], fill=color, width=width)
            pos += dash + gap


NEW_COLOR = (0, 180, 230)          # 새로 발견: 하늘색 점선


def draw_compare(before: np.ndarray, after: np.ndarray, scores_before: dict, scores_after: Optional[dict],
                 cfg: dict[str, Any], out_path: Path, scores_known: Optional[dict] = None,
                 new_found: Optional[list[dict]] = None, tiers: Optional[dict[str, int]] = None,
                 records: Optional[list[dict]] = None, names: Optional[dict[int, str]] = None,
                 redact: Optional[list[dict]] = None, explain_before: Optional[dict] = None,
                 explain_after: Optional[dict] = None) -> None:
    """위: 처리 전 | 처리 후(바뀐 곳 테두리·번호, 새로 발견은 하늘색 점선) / 아래: 바뀐 곳 확대(전|후) 줄.
    제목에 점수, 등급별 개수, 새로 발견 제외 점수. names: 직접 고른 영역 이름 (id → '직접 1').
    redact: 발표용 가림 상자 (처리 전 사진 좌표, pg.redact.redact_boxes를 원본 배율로). 처리 전 그림에만 —
    위쪽 처리 전 사진과 확대 그림의 처리 전 칸. 처리 후 사진은 그대로.
    explain_before/after(pg.explain): 맨 위 띠에 '위치: 반경 약 30m (건물 수준) · 신원: 3단계 특정 가능' 두 줄."""
    from pg.process.compare import changed_regions, compare_sheet
    if redact:
        from pg.redact import apply_redaction
        before = np.asarray(apply_redaction(before, redact, 1.0, cfg))
    width = int(((cfg.get("process", {}) or {}).get("output", {}) or {}).get("compare_width", 1600))
    font, korean = _font(cfg, max(16, width // 60))
    fpath = getattr(font, "path", None) if korean else None

    def label(title_ko, title_en, s):
        if not s:
            return (title_ko if korean else title_en) + (" (재분석 없음)" if korean else " (not re-analyzed)")
        loc, ide = s.get("location", 0.0), s.get("identity", 0.0)
        return (f"{title_ko}  위치 {loc:.1f} / 신원 {ide:.1f}" if korean
                else f"{title_en}  location {loc:.1f} / identity {ide:.1f}")

    title_b = label("처리 전", "BEFORE", scores_before)
    if tiers:
        title_b += (f"  (확정 {tiers.get('confirmed', 0)} 추정 {tiers.get('inferred', 0)} 약함 {tiers.get('weak', 0)})"
                    if korean else f"  (conf {tiers.get('confirmed', 0)} inf {tiers.get('inferred', 0)} weak {tiers.get('weak', 0)})")
    new_found = new_found or []
    title_a = label("처리 후", "AFTER", scores_after)
    if scores_after and new_found and scores_known:
        title_a += (f"  새로 발견 {len(new_found)} 제외 {scores_known.get('location', 0):.1f} / {scores_known.get('identity', 0):.1f}"
                    if korean else f"  new {len(new_found)}, w/o new {scores_known.get('location', 0):.1f} / "
                                   f"{scores_known.get('identity', 0):.1f}")
    regions = changed_regions(records or [], names)
    sheet = compare_sheet(before, after, regions, (title_b, title_a), width, fpath, korean)
    d = ImageDraw.Draw(sheet)
    half = width // 2
    f = half / max(1, before.shape[1])
    head = max(40, width // 30)
    for n in new_found:
        x1, y1, x2, y2 = n["bbox"]
        _dashed(d, [half + x1 * f, head + y1 * f, half + x2 * f, head + y2 * f], NEW_COLOR, max(2, width // 400))
    sheet = add_explain_strip(sheet, explain_before, explain_after, font, korean)
    sheet.save(out_path)


def change_line(before, after, label="처리 후"):
    from pg.explain import change_line as _cl
    return _cl(before, after, label)


def explain_strip_lines(explain_before: Optional[dict], explain_after: Optional[dict]) -> list[str]:
    from pg.explain import summary_line
    out = []
    if explain_before:
        out.append("처리 전  " + summary_line(explain_before))
    if explain_after:
        out.append("처리 후  " + summary_line(explain_after))
    return out


def add_explain_strip(sheet: Image.Image, explain_before: Optional[dict], explain_after: Optional[dict], font,
                      korean: bool) -> Image.Image:
    """그림 맨 위에 설명 띠 (한글 글꼴이 없으면 붙이지 않음 — 네모 글자 방지)."""
    lines = explain_strip_lines(explain_before, explain_after) if korean else []
    if not lines:
        return sheet
    size = getattr(font, "size", 20)
    lh = int(size * 1.5)
    out = Image.new("RGB", (sheet.width, lh * len(lines) + 12), (245, 245, 245))
    d = ImageDraw.Draw(out)
    for i, t in enumerate(lines):
        d.text((10, 6 + i * lh), t, fill=(30, 30, 30), font=font)
    full = Image.new("RGB", (sheet.width, out.height + sheet.height), (255, 255, 255))
    full.paste(out, (0, 0))
    full.paste(sheet, (0, out.height))
    return full


def compare_redaction(elements: list[Element], scale: float, cfg: dict[str, Any]) -> Optional[list[dict]]:
    """compare.png 처리 전 칸의 발표용 가림 상자 (원본 해상도 좌표). config slides.redact_before가 꺼져 있으면 None."""
    from pg.redact import redact_boxes, scfg
    if not scfg(cfg)["redact_before"]:
        return None
    f = 1.0 / max(scale, 1e-9)
    return [{**b, "box": [v * f for v in b["box"]]} for b in redact_boxes(elements, cfg)]


# ---------------- 사진 하나 ----------------

def process_photo(photo_dir: Path, out_dir: Path, cfg: dict[str, Any], engines: Engines,
                  overrides: Optional[dict[int, str]] = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    summary: dict[str, Any] = {"name": photo_dir.name, "errors": [], "counts": {}, "before": None, "after": None,
                               "rounds": 0, "fallbacks": 0, "retries": 0, "blur_fallback": 0, "processed": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        ph = load_photo(photo_dir)
        if overrides is None:
            overrides = load_actions(photo_dir / "actions.json")
        actions, notes = resolve_actions(ph.elements, overrides, cfg)
        requested = {e.id: str(overrides.get(e.id, e.action)) for e in ph.elements}
        save_c = bool(((cfg.get("process", {}) or {}).get("output", {}) or {}).get("save_candidates", True))
        res = run_with_qa(ph.original, ph.elements, actions, ph.scale, cfg, engines, notes,
                          cand_dir=out_dir / "candidates" if save_c else None, workdir=out_dir / "reeval",
                          requested=requested)
        q = int(((cfg.get("process", {}) or {}).get("output", {}) or {}).get("jpeg_quality", 95))
        Image.fromarray(res.image).save(out_dir / "safe.jpg", quality=q)       # 새로 저장 → 메타데이터 없음
        after = ({ax: s.score for ax, s in res.after.scores.items()} if res.after is not None else None)
        tiers = tier_counts(ph.elements, cfg)
        draw_compare(ph.original, res.image, ph.scores_before, after, cfg, out_dir / "compare.png",
                     scores_known=res.after_known, new_found=res.new_found, tiers=tiers, records=res.records,
                     redact=compare_redaction(ph.elements, ph.scale, cfg), explain_before=res.explain_before,
                     explain_after=res.explain_after)

        counts: dict[str, int] = {}
        for r in res.records:
            counts[r["applied"]] = counts.get(r["applied"], 0) + 1
        from pg.process.core import blur_fallback_summary, flat_rejected_count
        bf = blur_fallback_summary(res.records)
        n_flat = flat_rejected_count(res.records)
        summary.update(before=ph.scores_before, after=after, counts=counts, rounds=res.rounds,
                       retries=sum(max(0, r["attempts"] - 1) for r in res.records),
                       fallbacks=sum(1 for r in res.records if r["applied"] != r["action"]),
                       residual=sum(1 for r in res.records if r["residual"]),
                       tiers=tiers, new_found=len(res.new_found), after_known=res.after_known,
                       blur_fallback=bf["count"], processed=bf["processed"], flat_rejected=n_flat,
                       explain_change=change_line(res.explain_before, res.explain_after or res.explain_expected,
                                                  "처리 후" if res.explain_after else "예상"))
        report = {
            "image_id": ph.name, "source_dir": str(photo_dir), "scale": ph.scale,
            "blur_fallback": bf,                    # 품질 지표: 재시도가 다 실패해 블러로 대체된 요소 (단계별 사유 path)
            "flat_rejected": n_flat,                # SD 단색 후보(생성 실패·검은 그림)로 탈락한 후보 수
            "original_size": [int(ph.original.shape[1]), int(ph.original.shape[0])],
            "erase_engine": engines.erase_status,
            "actions": {str(k): v for k, v in actions.items()},
            "elements": res.records,
            "kept": [e.id for e in ph.elements if actions.get(e.id) == "keep"],
            "tiers": {str(e.id): tier_of(e, cfg) for e in ph.elements},
            "tier_counts": tiers,
            "review": [e.id for e in ph.elements if e.needs_review],
            "scores": {"before": ph.scores_before, "after": after, "after_known": res.after_known},
            "new_found": res.new_found,
            "reanalysis_rounds": res.rounds,
            "after_reasons": ({ax: s.top_reasons for ax, s in res.after.scores.items()} if res.after else None),
            # 사람이 읽는 설명 (pg.explain): 처리 전 / 예상(처리한 요소를 뺌) / 처리 후(재분석) / 새로 발견 제외
            "explain": {"before": res.explain_before, "expected": res.explain_expected, "after": res.explain_after,
                        "after_known": res.explain_after_known},
        }
    except Exception as ex:
        summary["errors"].append(" ".join(f"{type(ex).__name__}: {ex}".split())[:300])
        (out_dir / "errors.txt").write_text(traceback.format_exc(), encoding="utf-8")
        report = {"image_id": photo_dir.name, "error": summary["errors"][-1]}
    summary["seconds"] = round(time.perf_counter() - t0, 2)
    report["seconds"] = summary["seconds"]
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def tier_of(e: Element, cfg: dict[str, Any]) -> str:
    if e.risk_tier:
        return e.risk_tier
    from pg.info import risk_tier                 # 예전 analysis.json: 그 자리에서 계산
    return risk_tier(e, cfg)


def tier_counts(elements: list[Element], cfg: dict[str, Any]) -> dict[str, int]:
    c = {"confirmed": 0, "inferred": 0, "weak": 0}
    for e in elements:
        t = tier_of(e, cfg)
        c[t] = c.get(t, 0) + 1
    return c


def log_line(s: dict[str, Any]) -> str:
    c = s.get("counts", {})
    counts = " ".join(f"{k} {c.get(k, 0)}" for k in ["blur", "erase", "erase_text", "replace", "fake_qr"])
    if s.get("before") and s.get("after"):
        b, a = s["before"], s["after"]
        sc = f"위치 {b['location']:.1f}→{a['location']:.1f} 신원 {b['identity']:.1f}→{a['identity']:.1f}"
    elif s.get("before"):
        sc = f"위치 {s['before']['location']:.1f}→? 신원 {s['before']['identity']:.1f}→? (재분석 없음)"
    else:
        sc = "점수 -"
    if s.get("new_found") and s.get("after_known"):
        k = s["after_known"]
        sc += f" | 새로 발견 {s['new_found']} (제외 점수 위치 {k['location']:.1f} 신원 {k['identity']:.1f})"
    t = s.get("tiers") or {}
    tiers = f"확정 {t.get('confirmed', 0)} 추정 {t.get('inferred', 0)} 약함 {t.get('weak', 0)} | " if t else ""
    err = "; ".join(s["errors"]) if s["errors"] else "-"
    if s.get("explain_change"):
        sc += f" | {s['explain_change']}"
    bf = f"★블러 대체 {s.get('blur_fallback', 0)}/{s.get('processed', 0)}"
    if s.get("flat_rejected"):
        bf += f" | 단색 후보 탈락 {s['flat_rejected']}"
    return (f"{s['name']} | {bf} | 처리 {s.get('seconds', 0):.1f}s ({counts}) | 재분석 {s.get('rounds', 0)} "
            f"재시도 {s.get('retries', 0)} 대체 {s.get('fallbacks', 0)} 잔여 {s.get('residual', 0)} | {tiers}{sc} | 오류: {err}")


def _append_log(log_path: Path, lines: list[str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line.replace("\n", " ") + "\n")


def run(analysis: Path, out: Path, cfg: dict[str, Any], actions_file: Optional[Path] = None,
        engines: Optional[Engines] = None, log_path: Path = DEFAULT_LOG) -> list[dict[str, Any]]:
    photos = find_photo_dirs(analysis)
    if not photos:
        raise SystemExit(f"{analysis}: analysis.json이 있는 사진 폴더가 없음")
    a_res, o_res = analysis.resolve(), out.resolve()
    if o_res == a_res or a_res in o_res.parents or any(o_res == p.resolve() for p in photos):
        raise SystemExit("--out 이 2단계 결과 폴더와 같거나 그 안입니다. 다른 폴더를 지정하세요 (입력은 읽기만 함).")
    if actions_file is not None and len(photos) != 1:
        raise SystemExit("--actions 는 사진 하나를 처리할 때만 씁니다. 폴더 모드는 사진 폴더마다 actions.json을 두세요.")
    engines = engines or default_engines(cfg)
    from pg.models import device_name
    _append_log(log_path, [f"== {datetime.now():%Y-%m-%d %H:%M} | 3단계 처리 | {device_name()} | "
                           f"지우기 {engines.erase_status} | 사진 {len(photos)} | out: {out} =="])
    overrides = load_actions(actions_file) if actions_file is not None else None
    results = []
    for p in photos:
        s = process_photo(p, out / p.name, cfg, engines, overrides)
        line = log_line(s)
        print(line, flush=True)
        _append_log(log_path, [line])
        results.append(s)
    total = sum(s.get("blur_fallback", 0) for s in results)
    done = sum(s.get("processed", 0) for s in results)
    n_flat = sum(s.get("flat_rejected", 0) for s in results)
    line = (f"== ★블러 대체 합계 {total} / 처리 요소 {done}"
            f" ({(total / done * 100 if done else 0):.1f}%) | 단색 후보 탈락 {n_flat} | 사진 {len(results)} ==")
    print(line, flush=True)
    _append_log(log_path, [line])
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    from pg.models import limit_threads
    limit_threads()
    ap = argparse.ArgumentParser(description="2단계 결과 → 블러·지우기·교체·가짜 QR + 품질 검사")
    ap.add_argument("--analysis", required=True, help="2단계 결과 폴더 (사진 하나 또는 여러 사진이 든 폴더)")
    ap.add_argument("--actions", default=None, help="처리 선택 JSON (사진 하나일 때만)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본 outputs/process_MMDD_HHMM)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--no-reanalyze", action="store_true", help="사진 전체 재분석 생략 (빠른 확인용)")
    ap.add_argument("--redact-before", dest="redact", action="store_const", const=True, default=None,
                    help="compare.png 처리 전 칸의 실제 개인정보를 회색 상자로 가림 (기본 켜짐, config slides)")
    ap.add_argument("--no-redact", dest="redact", action="store_const", const=False, help="가림 끄기")
    ap.add_argument("--redact-faces", action="store_true", help="처리 전 칸의 얼굴도 가림")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.redact is not None:
        cfg.setdefault("slides", {})["redact_before"] = args.redact
    if args.redact_faces:
        cfg.setdefault("slides", {})["redact_faces"] = True
    if args.no_reanalyze:
        cfg.setdefault("process", {}).setdefault("qa", {})["reanalyze"] = False
    out = Path(args.out) if args.out else Path("outputs") / f"process_{datetime.now():%m%d_%H%M}"
    run(Path(args.analysis), out, cfg, Path(args.actions) if args.actions else None, log_path=Path(args.log))
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
