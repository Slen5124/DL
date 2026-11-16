"""4단계 화면의 로직 (gradio 없이 동작 → 테스트 대상). 화면 구성은 pg.app.

세션 하나 = 사진 한 장. outputs/ui_sessions/<MMDD_HHMMSS>/ 아래에만 저장한다.
  photo/            2단계 결과 (메타데이터를 지운 photo_original.jpg, photo_work.jpg, analysis.json, overlay.png …)
  actions.json      화면에서 고른 처리 ({"1": "erase", …}, 3단계 CLI와 같은 형식). 선택을 바꿀 때마다 저장
  round1/ round2/   처리 결과 (safe.jpg 원본 해상도·메타데이터 없음, compare.png, reeval/)
올린 원본 파일(메타데이터 포함)은 세션 폴더에 복사하지 않는다. gradio가 받은 업로드 파일은
GRADIO_TEMP_DIR(outputs/ui_sessions/_gradio_tmp)에 있고, '세션 파일 지우기' 때 같이 지운다.

처리 단위(round): 처음에는 2단계 요소 전체. 처리 후 새로 발견 요소가 있으면 '처리된 사진'을 기준으로
그 요소들만 다음 round로 이어서 고르고 처리한다 (이미 처리한 곳은 다시 생성하지 않음).

화면에 나가는 문자열은 card_rows / reason_lines / result_lines 에서만 만든다. 기본값(show_text=False)에서는
OCR 원문과 정보 값(주소·전화·이름·text: 단서 값)을 넣지 않고 정보 종류만 쓴다.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from pg.config import PROJECT_ROOT
from pg.schema import Element

SESSION_ROOT = PROJECT_ROOT / "outputs" / "ui_sessions"
TMP_NAME = "_gradio_tmp"

INFO_LABELS = {
    "exact_address": "정확한 주소", "unit_number": "동·호수", "neighborhood_clue": "동네 단서",
    "weak_clue": "약한 동네 단서", "vehicle_plate": "차량 번호", "name": "이름", "phone_full": "전화번호",
    "phone_partial": "전화번호 일부", "booking_ref": "예약번호", "critical_id": "핵심 신분 정보",
    "card_masked": "가려진 카드번호", "affiliation": "소속", "face": "얼굴", "name_combo": "이름+연락처 조합",
}
TIER_LABELS = {"confirmed": "확정 위험", "inferred": "추정 위험 · 확인 필요", "weak": "약한 후보"}
ACTION_LABELS = {"keep": "유지", "erase": "지우기", "replace": "교체(새로 생성)", "blur": "블러", "fake_qr": "가짜 QR"}
TIER_COLORS = {"confirmed": (230, 60, 40), "inferred": (245, 140, 0), "weak": (160, 160, 160)}


# ---------------- 환경 (gradio import 전에) ----------------

def setup_env(root: Path = SESSION_ROOT) -> dict[str, str]:
    """gradio 임시 파일을 세션 폴더 아래로, 사용 통계 끄기, 공개 링크 환경변수 무시. 항상 덮어쓴다.
    gradio 일부 모듈이 import할 때 GRADIO_TEMP_DIR을 읽으므로 gradio를 import하기 전에 불러야 한다."""
    os.environ["GRADIO_TEMP_DIR"] = str(Path(root) / TMP_NAME)
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    for k in ("GRADIO_SHARE", "GRADIO_SERVER_NAME"):
        os.environ.pop(k, None)
    return {"GRADIO_TEMP_DIR": os.environ["GRADIO_TEMP_DIR"], "GRADIO_ANALYTICS_ENABLED": "False"}


def stale_tmp_files(root: Path = SESSION_ROOT) -> list[Path]:
    """_gradio_tmp에 남아 있는 파일 (앱 시작 때 알려주기만, 지우지 않음)."""
    tmp = Path(root) / TMP_NAME
    if not tmp.exists():
        return []
    return sorted(p for p in tmp.rglob("*") if p.is_file())


# ---------------- 세션 ----------------

@dataclass
class Session:
    dir: Path
    started: float                                # time.time() — 세션 지우기 때 그 뒤에 생긴 gradio 임시 파일도 지움
    work_path: Path                               # 지금 round의 작업 사본 (좌표 기준)
    base_path: Path                               # 지금 round의 처리 기준 원본 해상도 이미지
    scale: float                                  # 작업 / 원본
    elements: list[Element]
    choices: dict[int, dict]                      # id → {tier, default, allowed, review}
    actions: dict[int, str]
    info: dict[int, list[tuple[str, str]]]        # id → [(정보 종류, 값)]
    scores: dict[str, dict]                       # 지금 round 처리 전 점수 {axis: {score, band, top_reasons}}
    round: int = 1
    new_found_round: bool = False                 # 지금 목록이 '새로 발견' 요소인지
    upload_path: Optional[Path] = None
    last: Optional[dict] = None                   # 마지막 처리 결과 요약 (화면용)
    notes: list[str] = field(default_factory=list)


def new_session_dir(root: Path = SESSION_ROOT, now: Optional[datetime] = None) -> Path:
    now = now or datetime.now()
    base = Path(root) / f"{now:%m%d_%H%M%S}"
    d, k = base, 2
    while d.exists():
        d = base.with_name(f"{base.name}_{k}")
        k += 1
    d.mkdir(parents=True)
    return d


def _allowed(cls: str, cfg: dict[str, Any]) -> list[str]:
    return list(((cfg.get("actions", {}) or {}).get("allowed", {}) or {}).get(cls, ["keep", "blur"]))


def _info_map(info_items: Sequence[dict]) -> dict[int, list[tuple[str, str]]]:
    out: dict[int, list[tuple[str, str]]] = {}
    for it in info_items:
        for sid in it.get("sources", []):
            out.setdefault(int(sid), []).append((it["type"], str(it.get("value", ""))))
    return out


def _choices(elements: Sequence[Element], cfg: dict[str, Any]) -> dict[int, dict]:
    return {e.id: {"tier": e.risk_tier or "weak", "default": e.action if e.action != "review" else "keep",
                   "allowed": _allowed(e.cls, cfg), "review": bool(e.needs_review)} for e in elements}


def start_session(upload: Path, stages: list, cfg: dict[str, Any], root: Path = SESSION_ROOT,
                  now: Optional[datetime] = None) -> Session:
    """사진 → 2단계 분석 (analyze.process_one). 파일 이름은 'photo'로 고정 (원래 파일 이름에 개인정보가 있을 수 있음)."""
    from pg.analyze import process_one
    started = time.time()
    d = new_session_dir(root, now)
    s = process_one(Path(upload), d / "photo", stages, cfg, stem="photo")
    a_path = d / "photo" / "analysis.json"
    if not a_path.exists():
        raise RuntimeError("분석 실패: " + "; ".join(s.get("errors", [])))
    a = json.loads(a_path.read_text(encoding="utf-8"))
    els = [Element.from_dict(x) for x in a["elements"]]
    img = a.get("image", {}) or {}
    sess = Session(dir=d, started=started, work_path=d / "photo" / img.get("work_file", "photo_work.jpg"),
                   base_path=d / "photo" / img.get("original_file", "photo_original.jpg"),
                   scale=float(img.get("scale", 1.0)), elements=els, choices=_choices(els, cfg),
                   actions={e.id: (e.action if e.action != "review" else "keep") for e in els},
                   info=_info_map(a.get("info_items", [])), scores=a.get("scores", {}), upload_path=Path(upload))
    sess.notes = [f"분석 {sum(s.get('timings', {}).values()):.1f}s", *s.get("errors", [])]
    save_actions(sess)
    return sess


# ---------------- 선택 ----------------

def element_at(x: float, y: float, elements: Sequence[Element]) -> Optional[int]:
    """클릭 좌표(작업 사본)를 포함하는 상자 중 가장 작은 것. 창밖 풍경(사진 전체)은 제외."""
    hits = []
    for e in elements:
        if not e.bbox or e.cls == "window_view":
            continue
        x1, y1, x2, y2 = e.bbox
        if x1 <= x <= x2 and y1 <= y <= y2:
            hits.append(((x2 - x1) * (y2 - y1), e.id))
    return min(hits)[1] if hits else None


def process_default(sess: Session, eid: int, cfg: dict[str, Any]) -> str:
    """keep에서 바꿀 처리: 2단계 기본 처리, 그것이 keep(약한 후보)이면 config 클래스 기본 처리."""
    ch = sess.choices[eid]
    if ch["default"] != "keep":
        return ch["default"]
    cls = next(e.cls for e in sess.elements if e.id == eid)
    d = ((cfg.get("actions", {}) or {}).get("default", {}) or {}).get(cls, "keep")
    if d in ch["allowed"] and d != "keep":
        return d
    return next((a for a in ch["allowed"] if a != "keep"), "keep")


def toggle(sess: Session, eid: int, cfg: dict[str, Any]) -> str:
    """keep ↔ 처리. 바뀐 처리를 돌려준다."""
    if eid not in sess.actions:
        return ""
    sess.actions[eid] = "keep" if sess.actions[eid] != "keep" else process_default(sess, eid, cfg)
    save_actions(sess)
    return sess.actions[eid]


def set_action(sess: Session, eid: int, action: str) -> bool:
    """허용 목록 밖이면 거부 (변경 없음)."""
    if eid not in sess.choices or action not in sess.choices[eid]["allowed"]:
        return False
    sess.actions[eid] = action
    save_actions(sess)
    return True


def expected_scores(sess: Session, cfg: dict[str, Any]) -> dict[str, float]:
    """지금 선택대로 처리했을 때 예상 점수 (keep이 아닌 요소는 지워진 것으로 봄)."""
    from pg.score import rescore
    els = copy.deepcopy(sess.elements)
    for e in els:
        e.action = sess.actions.get(e.id, "keep")
    return rescore(els, cfg)


def save_actions(sess: Session) -> Path:
    p = sess.dir / "actions.json"
    p.write_text(json.dumps({str(k): v for k, v in sorted(sess.actions.items())}, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p


# ---------------- 화면 문자열 (원문 숨김은 여기서만) ----------------

def card_rows(sess: Session, cfg: dict[str, Any], show_text: bool = False) -> list[dict]:
    """제안 목록 카드. 등급 순서(확정 → 추정 → 약한), 같은 등급은 번호 순."""
    order = {"confirmed": 0, "inferred": 1, "weak": 2}
    rows = []
    for e in sorted(sess.elements, key=lambda e: (order.get(sess.choices[e.id]["tier"], 3), e.id)):
        ch = sess.choices[e.id]
        kinds = sess.info.get(e.id, [])
        names = sorted({INFO_LABELS.get(t, t) for t, _ in kinds})
        parts = [", ".join(names) if names else "드러난 정보 없음"]
        if ch["tier"] == "inferred":
            parts.append("글자를 못 읽었지만 이 종류로 추정")
        n_sens = sum(1 for l in e.text_lines if l.sensitive)
        if n_sens:
            parts.append(f"민감한 줄 {n_sens}")
        if e.ocr_mirrored:
            parts.append("거울 글자 뒤집어 읽음")
        if e.source == "text_scan":
            parts.append("글자 찾기로 발견")
        if sess.new_found_round:
            parts.append("처리 후 새로 발견")
        raw = []
        if show_text:
            if e.ocr_text:
                raw.append(f"원문: {e.ocr_text}")
            raw += [f"{INFO_LABELS.get(t, t)}: {v}" for t, v in kinds]
        rows.append({"id": e.id, "tier": ch["tier"], "cls": e.cls, "title": f"#{e.id} {e.cls}",
                     "review": ch["tier"] == "inferred" or ch["review"], "detail": " · ".join(parts), "raw": raw,
                     "allowed": ch["allowed"], "action": sess.actions.get(e.id, "keep"), "bbox": e.bbox})
    return rows


def reason_lines(scores: dict[str, dict], show_text: bool = False) -> list[str]:
    out = []
    for ax, ko in (("location", "위치"), ("identity", "신원")):
        for r in (scores.get(ax, {}) or {}).get("top_reasons", [])[:3]:
            v = f" = {r.get('value')}" if show_text else ""
            src = ", ".join(f"#{i}" for i in r.get("sources", []))
            out.append(f"{ko}: {INFO_LABELS.get(r['type'], r['type'])}{v} (p={float(r.get('p', 0)):.2f}, {src})")
    return out


def _band_color(v: float, bands: dict) -> str:
    if v < float(bands.get("green_below", 30)):
        return "#3cb371"
    if v < float(bands.get("yellow_below", 60)):
        return "#e6b800"
    return "#e04b3c"


def gauge_html(label: str, now: float, expected: Optional[float], bands: dict) -> str:
    """0~30 초록, 30~60 노랑, 60+ 빨강 바 + 지금(▼)·예상(◆) 표시."""
    g, y = float(bands.get("green_below", 30)), float(bands.get("yellow_below", 60))
    exp = "" if expected is None else (
        f'<div style="position:absolute;left:calc({max(0, min(100, expected))}% - 7px);top:22px;font-size:14px">◆</div>')
    tail = "" if expected is None else f" → 예상 <b style='color:{_band_color(expected, bands)}'>{expected:.1f}</b>"
    return (f'<div style="margin:6px 0 18px 0"><div style="font-size:15px">{label} '
            f'<b style="color:{_band_color(now, bands)}">{now:.1f}</b>{tail}</div>'
            f'<div style="position:relative;height:36px">'
            f'<div style="display:flex;height:16px;border-radius:4px;overflow:hidden">'
            f'<div style="width:{g}%;background:#7fd19b"></div><div style="width:{y - g}%;background:#f5d76e"></div>'
            f'<div style="width:{100 - y}%;background:#ef8a80"></div></div>'
            f'<div style="position:absolute;left:calc({max(0, min(100, now))}% - 6px);top:-4px;font-size:13px">▼</div>'
            f'{exp}</div></div>')


def result_lines(sess: Session, show_text: bool = False) -> list[str]:
    r = sess.last
    if not r:
        return []
    out = []
    b, a, k = r["before"], r.get("after"), r.get("after_known")
    if a:
        out.append(f"처리 전 위치 {b['location']:.1f} / 신원 {b['identity']:.1f} → 처리 후 위치 {a['location']:.1f} / "
                   f"신원 {a['identity']:.1f}")
        if r.get("new_found") and k:
            out.append(f"새로 발견 {len(r['new_found'])}개를 빼면 위치 {k['location']:.1f} / 신원 {k['identity']:.1f}")
    else:
        out.append(f"처리 전 위치 {b['location']:.1f} / 신원 {b['identity']:.1f} → 재분석 생략(빠른 처리)")
    for rec in r.get("records", []):
        tail = f" (요청 {ACTION_LABELS.get(rec['requested'], rec['requested'])})" if rec["applied"] != rec["action"] else ""
        out.append(f"#{rec['id']} {rec['class']}: {ACTION_LABELS.get(rec['applied'], rec['applied'])}{tail}"
                   f"{' · 잔여' if rec.get('residual') else ''}")
    for n in r.get("new_found", []):
        kinds = ", ".join(INFO_LABELS.get(t, t) for t in n.get("info", [])) or "정보 종류 없음"
        out.append(f"새로 발견 #{n['id']} {n['class']} ({TIER_LABELS.get(n['tier'], n['tier'])}): {kinds}")
    return out


# ---------------- 그림 ----------------

def _dashed(d: ImageDraw.ImageDraw, box, color, width: int, dash: int = 10, gap: int = 6) -> None:
    x1, y1, x2, y2 = box
    for ax, ay, bx, by in [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        n = max(abs(bx - ax), abs(by - ay))
        pos = 0.0
        while n > 0 and pos < n:
            e = min(pos + dash, n)
            d.line([(ax + (bx - ax) * pos / n, ay + (by - ay) * pos / n),
                    (ax + (bx - ax) * e / n, ay + (by - ay) * e / n)], fill=color, width=width)
            pos += dash + gap


def overlay(sess: Session) -> Image.Image:
    """작업 사본 위에 요소 번호·등급 선 스타일. 처리를 고른 요소는 상자 안을 옅게 칠함. 글자 원문은 쓰지 않음."""
    with Image.open(sess.work_path) as im:
        img = im.convert("RGB")
    W = img.width
    lw = max(2, W // 400)
    tint = Image.new("RGBA", img.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(tint)
    for e in sess.elements:
        if e.bbox and e.cls != "window_view" and sess.actions.get(e.id, "keep") != "keep":
            td.rectangle(e.bbox, fill=(40, 120, 255, 60))
    img = Image.alpha_composite(img.convert("RGBA"), tint).convert("RGB")
    d = ImageDraw.Draw(img)
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=max(14, W // 70))
    except TypeError:
        from PIL import ImageFont
        font = ImageFont.load_default()
    for e in sess.elements:
        if not e.bbox or e.cls == "window_view":
            continue
        tier = sess.choices[e.id]["tier"]
        color = TIER_COLORS.get(tier, (160, 160, 160))
        if tier == "inferred":
            _dashed(d, e.bbox, color, lw)
        else:
            d.rectangle(e.bbox, outline=color, width=1 if tier == "weak" else lw)
        act = sess.actions.get(e.id, "keep")
        label = f"#{e.id} {act}"
        l, t, r, b = d.textbbox((0, 0), label, font=font)
        x, y = e.bbox[0], max(0, e.bbox[1] - (b - t) - 6)
        d.rectangle([x, y, x + r - l + 6, y + b - t + 4], fill=color)
        d.text((x + 3, y + 2 - t), label, fill=(255, 255, 255), font=font)
    return img


def thumb(sess: Session, bbox: Optional[Sequence[float]], size: int = 160) -> Optional[Image.Image]:
    if not bbox:
        return None
    with Image.open(sess.work_path) as im:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        pad = max(4, int(0.08 * max(x2 - x1, y2 - y1)))
        c = im.convert("RGB").crop((max(0, x1 - pad), max(0, y1 - pad), min(im.width, x2 + pad), min(im.height, y2 + pad)))
    c.thumbnail((size, size))
    return c


# ---------------- 처리 ----------------

def run_process(sess: Session, cfg: dict[str, Any], engines, fast: bool = False,
                progress: Optional[Callable[[float, str], None]] = None) -> Session:
    """지금 round의 요소를 고른 처리대로 처리 (process.core.run_with_qa, 파일을 다루지 않는 함수).
    결과는 round{n}/safe.jpg (원본 해상도, 새로 저장해 메타데이터 없음), compare.png.
    새로 발견 요소가 있으면 처리된 사진을 기준으로 다음 round로 넘어간다."""
    from pg.process.__main__ import draw_compare, tier_counts
    from pg.process.core import resolve_actions, run_with_qa
    prog = progress or (lambda f, m: None)
    if fast:
        engines = replace(engines, reanalyze=None)
    out = sess.dir / f"round{sess.round}"
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(sess.base_path) as im:
        original = np.asarray(im.convert("RGB"))
    prog(0.1, "처리 중 (생성·지우기·품질 검사·재분석)")
    actions, notes = resolve_actions(sess.elements, sess.actions, cfg)
    res = run_with_qa(original, sess.elements, actions, sess.scale, cfg, engines, notes,
                      cand_dir=None, workdir=out / "reeval", requested=dict(sess.actions))
    prog(0.85, "결과 저장")
    q = int(((cfg.get("process", {}) or {}).get("output", {}) or {}).get("jpeg_quality", 95))
    safe = out / "safe.jpg"
    Image.fromarray(res.image).save(safe, quality=q)
    before = {ax: float(v.get("score", 0.0)) for ax, v in sess.scores.items()}
    after = {ax: s.score for ax, s in res.after.scores.items()} if res.after is not None else None
    draw_compare(original, res.image, before, after, cfg, out / "compare.png", scores_known=res.after_known,
                 new_found=res.new_found, tiers=tier_counts(sess.elements, cfg))
    sess.last = {"round": sess.round, "safe": safe, "compare": out / "compare.png", "before": before, "after": after,
                 "after_known": res.after_known, "new_found": res.new_found, "records": res.records}
    (out / "report.json").write_text(json.dumps({**{k: v for k, v in sess.last.items() if k not in ("safe", "compare")},
                                                 "actions": {str(k): v for k, v in actions.items()}},
                                                ensure_ascii=False, indent=2), encoding="utf-8")
    if res.new_found and res.after is not None and res.after_scale:
        _next_round(sess, res, safe, cfg)
    prog(1.0, "완료")
    return sess


def _next_round(sess: Session, res, safe: Path, cfg: dict[str, Any]) -> None:
    """새로 발견 요소만 남겨 처리된 사진 기준 다음 round로. 좌표는 재분석 작업 사본 기준 그대로(scale = after_scale)."""
    ids = {n["id"] for n in res.new_found}
    els = [copy.deepcopy(e) for e in res.after.elements if e.id in ids]
    nxt = sess.round + 1
    d = sess.dir / f"round{nxt}"
    d.mkdir(parents=True, exist_ok=True)
    with Image.open(safe) as im:
        w = max(1, round(im.width * res.after_scale))
        h = max(1, round(im.height * res.after_scale))
        work = d / "base_work.jpg"
        im.convert("RGB").resize((w, h), Image.LANCZOS).save(work, quality=95)
    from dataclasses import asdict
    sess.round = nxt
    sess.new_found_round = True
    sess.work_path, sess.base_path, sess.scale = work, safe, float(res.after_scale)
    sess.elements = els
    sess.choices = _choices(els, cfg)
    sess.actions = {e.id: sess.choices[e.id]["default"] for e in els}
    sess.info = _info_map([asdict(i) for i in res.after.info_items])
    sess.scores = {ax: {"score": s.score, "band": s.band, "top_reasons": s.top_reasons}
                   for ax, s in res.after.scores.items()}
    save_actions(sess)


# ---------------- 세션 지우기 ----------------

def delete_session(sess: Session, root: Path = SESSION_ROOT) -> list[Path]:
    """세션 폴더와, 그 세션이 올린 업로드 임시 파일·세션 시작 뒤에 생긴 gradio 임시 파일을 지운다.
    root(outputs/ui_sessions) 안의 세션 폴더가 아니면 거부."""
    root = Path(root).resolve()
    d = Path(sess.dir).resolve()
    tmp = root / TMP_NAME
    if d == root or root not in d.parents or d == tmp or tmp in d.parents:
        raise ValueError(f"세션 폴더가 아님: {d}")
    removed = []
    if d.exists():
        shutil.rmtree(d)
        removed.append(d)
    if tmp.exists():
        targets = set()
        if sess.upload_path is not None:
            up = Path(sess.upload_path).resolve()
            if tmp in up.parents:
                targets.add(tmp / up.relative_to(tmp).parts[0])
        for p in tmp.iterdir():
            if p.stat().st_mtime >= sess.started - 1:
                targets.add(p)
        for p in sorted(targets):
            if p.exists() and tmp in p.resolve().parents:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
                removed.append(p)
    return removed


# ---------------- 모델 준비 ----------------

class Runner:
    """앱 전체에서 한 번만 만드는 단계·엔진 묶음 (모델 캐시는 pg.models)."""

    def __init__(self, cfg: dict[str, Any], stages: Optional[list] = None, engines=None):
        self.cfg = cfg
        self._stages = stages
        self._engines = engines

    @property
    def stages(self) -> list:
        if self._stages is None:
            from pg.pipeline import build_stages
            self._stages = build_stages(self.cfg)
        return self._stages

    @property
    def engines(self):
        if self._engines is None:
            from pg.process.core import default_engines
            self._engines = default_engines(self.cfg)
        return self._engines


def preload_models(cfg: dict[str, Any], log: Callable[[str], None] = print) -> None:
    """첫 분석·처리가 느리지 않게 모델을 미리 올린다. 하나가 실패해도 나머지는 계속 (그 모델은 처음 쓸 때 다시 시도)."""
    from pg import models as M
    o = cfg.get("ocr", {}) or {}
    pc = cfg.get("process", {}) or {}
    steps = [
        ("G-DINO", lambda: M.get_gdino(cfg["gdino"]["model"])),
        ("CLIP", lambda: M.get_clip(cfg["clip"]["model"])),
        ("YuNet", lambda: M.yunet_detect(cfg["face"]["model"], np.zeros((64, 64, 3), np.uint8), 0.6, 0.3, 5)),
        ("PaddleOCR", lambda: M.paddle_ocr_batch([np.full((48, 160, 3), 255, np.uint8)], o)),
        ("글자 위치 찾기", lambda: M.text_det_batch([np.full((64, 64, 3), 255, np.uint8)], o)),
    ]
    e = pc.get("erase", {}) or {}
    ok, _ = M.verify_weights(e.get("model", "models/big-lama.pt"), e.get("sha256"), e.get("md5")) \
        if e.get("engine", "lama") == "lama" else (False, "")
    if ok:
        steps.append(("LaMa", lambda: M.get_lama(e.get("model", "models/big-lama.pt"))))
    steps.append(("SD 1.5 인페인팅", lambda: M.get_sd_inpaint((pc.get("replace", {}) or {}).get("model"))))
    for name, fn in steps:
        t0 = time.perf_counter()
        try:
            fn()
            log(f"  준비됨 {name} ({time.perf_counter() - t0:.1f}s){_gpu_mem()}")
        except Exception as ex:
            log(f"  !! {name} 미리 불러오기 실패: {type(ex).__name__}: {ex}"[:300])


def _gpu_mem() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f", GPU {torch.cuda.memory_allocated() / 2**30:.1f}GB"
    except Exception:
        pass
    return ""
