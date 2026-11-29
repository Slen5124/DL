"""사진 한 장의 전체 처리 과정을 그림 한 장(2행 3열)으로 — 발표 초안용.

    python scripts/make_story.py --analysis outputs/smoke_1116_1500/street \
        --process outputs/process_1116_1600/street --out outputs/story/street.png
    옵션: --blur-faces-all (모든 패널의 얼굴 블러), --show-text (OCR 원문·정보 값 표시, 기본은 종류만)
          --redact-before (기본 켜짐) / --no-redact: 처리 전 사진이 나오는 패널(1·2·3·5)의 실제 개인정보를
          회색 상자 "실제 정보 가림"으로 (pg.redact, config slides). --redact-faces: 얼굴도 가림
          --process 에 4단계 세션의 round 폴더(report.json·safe.jpg)도 줄 수 있다

패널: 1 원본 / 2 탐지 / 3 글자 읽기·정보 / 4 점수 / 5 처리 계획 / 6 결과
등급 표시: 확정 = 실선, 추정(확인 필요) = 점선 + "추정?", 약한 후보 = 회색 가는 선. 거울 글자를 뒤집어 읽은 요소는 "거울".
출력: --out 의 png 하나 + 같은 폴더 panels/<이름>_1_원본.png … (슬라이드용 낱장)
2단계·3단계 결과 폴더는 읽기만 한다. 기본값에서는 OCR 원문이나 주소·전화·이름 같은 값을 그림에 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = ROOT / "models" / "fonts" / "NanumGothic.ttf"
TOTAL_W = 2400
COLS = 3
PANEL_W = TOTAL_W // COLS
HEAD_H = 86

SOURCE_COLORS = {"grounding_dino": (245, 130, 0), "qr": (150, 60, 200), "face": (30, 120, 230),
                 "scene": (20, 160, 80), "text_scan": (0, 170, 190)}
ACTION_COLORS = {"erase": (230, 50, 50), "erase_text": (245, 140, 0), "replace": (150, 60, 200),
                 "blur": (30, 120, 230), "fake_qr": (20, 160, 80)}
GRAY = (128, 128, 128)
WEAK = (165, 165, 165)
SENSITIVE = (225, 50, 50)
NEW_FOUND = (0, 190, 230)

INFO_LABELS = {  # 정보 종류 (값은 쓰지 않음)
    "exact_address": ("정확한 주소", "exact address"), "unit_number": ("동·호수", "unit number"),
    "neighborhood_clue": ("동네 단서", "neighborhood clue"), "vehicle_plate": ("차량 번호", "vehicle plate"),
    "name": ("이름", "name"), "phone_full": ("전화번호", "phone"), "phone_partial": ("전화번호 일부", "partial phone"),
    "booking_ref": ("예약번호", "booking ref"), "waybill": ("운송장 번호", "waybill no."), "critical_id": ("핵심 신분 정보", "critical ID"),
    "affiliation": ("소속", "affiliation"), "face": ("얼굴", "face"), "name_combo": ("이름+연락처 조합", "name combo"),
    "card_masked": ("가려진 카드번호", "masked card no."), "weak_clue": ("약한 동네 단서", "weak place clue"),
}
TIER_LABELS = {"confirmed": ("확정", "confirmed"), "inferred": ("추정?", "inferred?"), "weak": ("약한 후보", "weak")}
ACTION_LABELS = {"erase": ("지우기", "erase"), "erase_text": ("글자만 지우기", "text erase"),
                 "replace": ("교체", "replace"), "blur": ("블러", "blur"),
                 "fake_qr": ("가짜 QR", "fake QR"), "keep": ("유지", "keep")}
SOURCE_LABELS = {"grounding_dino": ("위험물(G-DINO)", "objects (G-DINO)"), "qr": ("QR·바코드", "QR/barcode"),
                 "face": ("얼굴", "face"), "scene": ("창밖", "window view"), "text_scan": ("글자 찾기", "text scan")}
REJECT_LABELS = {"clip_other_sure": ("CLIP 기타", "CLIP: other"),
                 "clip_other_no_info": ("기타·정보 없음", "other, no info"),
                 "text_scan_other": ("글자 찾기·기타", "text scan: other")}
PANELS = [  # (파일 이름용, 한글 제목, 한글 설명, 영문 제목, 영문 설명)
    ("1_원본", "1. 원본", "회전 반영, GPS 등 메타데이터를 지운 작업 사본", "1. Original", "auto-rotated, metadata removed"),
    ("2_탐지", "2. 탐지", "위험물·QR·얼굴·창밖 후보, CLIP 재분류와 제외", "2. Detection", "candidates by source, CLIP re-check"),
    ("3_글자정보", "3. 글자 읽기·정보", "OCR 글자 위치와 요소별로 드러난 정보 종류", "3. Text & info", "OCR lines and exposed info types"),
    ("4_점수", "4. 점수", "위치·신원 노출 점수, 근거 상위 3개, 요소별 기여도", "4. Scores", "location/identity risk, reasons, contributions"),
    ("5_처리계획", "5. 처리 계획", "요소별 처리 방법 (유지는 칠하지 않음)", "5. Plan", "action per element (keep not painted)"),
    ("6_결과", "6. 결과", "처리 후 사진과 점수 변화", "6. Result", "processed photo and score change"),
]


class Story:
    """그림 그리기 + 그린 글자 기록 (테스트에서 개인정보가 들어갔는지 검사)."""

    def __init__(self, show_text: bool = False, font_path: Path = FONT_PATH):
        self.show_text = show_text
        self.korean = font_path.exists()
        self.font_path = font_path
        self.drawn: list[str] = []

    def t(self, pair: tuple[str, str]) -> str:
        return pair[0] if self.korean else pair[1]

    @property
    def arrow(self) -> str:
        return "→" if self.korean else "->"      # 기본 영문 폰트에는 → 글자가 없음

    def font(self, size: int):
        if self.korean:
            try:
                return ImageFont.truetype(str(self.font_path), size)
            except OSError:
                self.korean = False
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    def text(self, d: ImageDraw.ImageDraw, xy, s: str, size: int = 16, fill=(0, 0, 0), bg=None) -> tuple[int, int]:
        self.drawn.append(s)
        f = self.font(size)
        l, t, r, b = d.textbbox((0, 0), s, font=f)
        x, y = xy
        if bg is not None:
            d.rectangle([x, y, x + (r - l) + 8, y + (b - t) + 6], fill=bg)
            d.text((x + 4, y + 3 - t), s, fill=fill, font=f)
        else:
            d.text((x, y - t), s, fill=fill, font=f)
        return r - l + 8, b - t + 6


# ---------------- 읽기 ----------------

def _read_json(p: Path, default=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def load_inputs(analysis_dir: Path, process_dir: Optional[Path]) -> dict[str, Any]:
    a = _read_json(analysis_dir / "analysis.json")
    if a is None:
        raise SystemExit(f"{analysis_dir}: analysis.json 없음 (2단계 사진 폴더를 지정하세요)")
    info = a.get("image", {}) or {}
    work = analysis_dir / info.get("work_file", "")
    if not work.is_file():
        work = next(iter(sorted(analysis_dir.glob("*_work.jpg"))), None)
    if work is None:
        raise SystemExit(f"{analysis_dir}: 작업 사본(*_work.jpg) 없음")
    with Image.open(work) as im:
        work_img = im.convert("RGB")
    report, safe = None, None
    if process_dir is not None and (process_dir / "report.json").exists():
        report = normalize_report(_read_json(process_dir / "report.json"))
        if (process_dir / "safe.jpg").exists():
            with Image.open(process_dir / "safe.jpg") as im:
                safe = im.convert("RGB")
    return {"analysis": a, "elements": a.get("elements", []), "rejected": _read_json(analysis_dir / "rejected.json", []),
            "reclassified": (a.get("run", {}) or {}).get("reclassified", {}) or {},
            "scale": float(info.get("scale", 1.0)), "work": work_img, "masks_dir": analysis_dir / "masks",
            "report": report, "safe": safe}


def normalize_report(rep: dict) -> dict:
    """4단계 세션 round 폴더의 report.json(before·after·after_known·actions 최상위)을 3단계 형식으로."""
    rep = dict(rep or {})
    if "scores" not in rep and ("before" in rep or "after" in rep):
        rep["scores"] = {"before": rep.get("before"), "after": rep.get("after"), "after_known": rep.get("after_known")}
    if "kept" not in rep and rep.get("actions"):
        rep["kept"] = [int(k) for k, v in rep["actions"].items() if v == "keep"]
    if "elements" not in rep and rep.get("records") is not None:
        rep["elements"] = rep["records"]
    return rep


# ---------------- 공용 그리기 ----------------

def blur_faces(img: Image.Image, elements: list[dict], scale: float = 1.0) -> Image.Image:
    """얼굴 상자(작업 좌표, scale로 다른 해상도에 맞춤)를 강하게 블러."""
    out = img.copy()
    for e in elements:
        if e.get("class") != "face" or not e.get("bbox"):
            continue
        x0, y0, x1, y1 = [int(round(v / scale)) for v in e["bbox"]]
        pad = max(4, (x1 - x0) // 6)
        box = (max(0, x0 - pad), max(0, y0 - pad), min(out.width, x1 + pad), min(out.height, y1 + pad))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        region = out.crop(box).filter(ImageFilter.GaussianBlur(max(6, (box[2] - box[0]) / 6)))
        out.paste(region, box[:2])
    return out


def fit(img: Image.Image, w: int, max_h: int) -> tuple[Image.Image, float]:
    f = min(w / img.width, max_h / img.height)
    return img.resize((max(1, round(img.width * f)), max(1, round(img.height * f))), Image.LANCZOS), f


def dashed(d: ImageDraw.ImageDraw, box, color, width=2, dash=10, gap=6) -> None:
    x1, y1, x2, y2 = box
    for ax, ay, bx, by in [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        n = max(abs(bx - ax), abs(by - ay))
        pos = 0.0
        while pos < n:
            e = min(pos + dash, n)
            d.line([(ax + (bx - ax) * pos / n, ay + (by - ay) * pos / n),
                    (ax + (bx - ax) * e / n, ay + (by - ay) * e / n)], fill=color, width=width)
            pos += dash + gap


def panel_frame(st: Story, idx: int, body: Image.Image, body_h: int) -> Image.Image:
    _, ko_t, ko_d, en_t, en_d = PANELS[idx]
    p = Image.new("RGB", (PANEL_W, HEAD_H + body_h), (255, 255, 255))
    d = ImageDraw.Draw(p)
    st.text(d, (16, 12), ko_t if st.korean else en_t, size=30)
    st.text(d, (16, 52), ko_d if st.korean else en_d, size=19, fill=(90, 90, 90))
    p.paste(body, ((PANEL_W - body.width) // 2, HEAD_H + (body_h - body.height) // 2))
    return p


def _sb(b, f):
    return [v * f for v in b]


def _tier(e: dict, inp: dict) -> str:
    t = e.get("risk_tier") or ((inp.get("report") or {}).get("tiers") or {}).get(str(e["id"]), "")
    return t or "confirmed"                              # 예전 결과는 등급이 없음 → 실선


def _elem_label(st: Story, e: dict, reclassified: dict, tier: str = "confirmed") -> str:
    cls = e["class"]
    rc = reclassified.get(str(e["id"]))
    name = f"{rc[0]}{st.arrow}{cls}" if rc else cls
    tag = "" if tier == "confirmed" else f" {st.t(TIER_LABELS[tier])}"
    mirror = f" {st.t(('거울', 'MIRROR'))}" if e.get("ocr_mirrored") else ""
    return f"#{e['id']} {name} {e.get('det_conf', 0):.2f}{tag}{mirror}"


# ---------------- 패널 ----------------

def p1_original(st: Story, base: Image.Image, body_h: int) -> Image.Image:
    img, _ = fit(base, PANEL_W - 20, body_h - 10)
    return img


def p2_detect(st: Story, base: Image.Image, inp: dict, body_h: int) -> Image.Image:
    img, f = fit(base, PANEL_W - 20, body_h - 10)
    d = ImageDraw.Draw(img)
    lw = 3
    for r in inp["rejected"]:
        if r.get("bbox"):
            b = _sb(r["bbox"], f)
            dashed(d, b, GRAY, lw)
            st.text(d, (b[0], max(0, b[1] - 22)), f"x {r.get('class', '')} ({st.t(REJECT_LABELS.get(r.get('reason', ''), ('제외', 'rejected')))})",
                    size=14, fill=(255, 255, 255), bg=GRAY)
    banner = img.height - 82                              # 맨 아래 두 줄은 범례
    for e in inp["elements"]:
        tier = _tier(e, inp)
        color = SOURCE_COLORS.get(e.get("source", ""), GRAY) if tier != "weak" else WEAK
        label = _elem_label(st, e, inp["reclassified"], tier)
        if e["class"] == "window_view":
            st.text(d, (6, banner), label, size=15, fill=(255, 255, 255), bg=color)
            banner -= 26
            continue
        if e.get("bbox"):
            b = _sb(e["bbox"], f)
            if tier == "inferred":
                dashed(d, b, color, lw, dash=8, gap=5)
            else:
                d.rectangle(b, outline=color, width=1 if tier == "weak" else lw)
            st.text(d, (b[0], max(0, b[1] - 22)), label, size=14, fill=(255, 255, 255), bg=color)
    # 범례 (맨 아래 두 줄): 출처 색 / 등급 선 모양
    x, ly = 6, img.height - 54
    for src in ["grounding_dino", "text_scan", "qr", "face", "scene"]:
        w, _ = st.text(d, (x, ly), st.t(SOURCE_LABELS[src]), size=14, fill=(255, 255, 255), bg=SOURCE_COLORS[src])
        x += w + 6
    x, ly = 6, img.height - 26
    for pair in [("확정: 실선", "confirmed: solid"), ("추정: 점선", "inferred: dashed")]:
        w, _ = st.text(d, (x, ly), st.t(pair), size=14, fill=(0, 0, 0), bg=(235, 235, 235))
        x += w + 6
    w, _ = st.text(d, (x, ly), st.t(("약한 후보: 회색", "weak: gray")), size=14, fill=(255, 255, 255), bg=WEAK)
    x += w + 6
    st.text(d, (x, ly), st.t(("제외: 회색 점선", "rejected: gray dashed")), size=14, fill=(255, 255, 255), bg=GRAY)
    return img


def _info_by_element(a: dict) -> dict[int, list[tuple[str, str]]]:
    out: dict[int, list[tuple[str, str]]] = {}
    for it in a.get("info_items", []):
        for sid in it.get("sources", []):
            out.setdefault(int(sid), []).append((it["type"], str(it.get("value", ""))))
    return out


def p3_text(st: Story, base: Image.Image, inp: dict, body_h: int) -> Image.Image:
    img, f = fit(base, PANEL_W - 20, body_h - 10)
    img = Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), 0.35)
    d = ImageDraw.Draw(img)
    infos = _info_by_element(inp["analysis"])
    for e in inp["elements"]:
        lines = e.get("text_lines") or [{"polygon": p} for p in e.get("text_polygons", [])]
        for l in lines:                                   # 민감한 줄은 빨강으로 칠해 강조, 나머지는 파란 선
            pts = [(x * f, y * f) for x, y in l.get("polygon", [])]
            if len(pts) < 2:
                continue
            if l.get("sensitive") and len(pts) >= 3:
                d.polygon(pts, fill=(255, 200, 200), outline=SENSITIVE)
            else:
                d.line(pts + [pts[0]], fill=(0, 150, 200), width=2)
        if not e.get("bbox") or e["class"] == "window_view":
            continue
        b = _sb(e["bbox"], f)
        kinds = infos.get(int(e["id"]), [])
        if not kinds and not lines:
            continue
        d.rectangle(b, outline=(0, 150, 200), width=1)
        names = sorted({st.t(INFO_LABELS.get(t, (t, t))) for t, _ in kinds})
        label = f"#{e['id']} " + (", ".join(names) if names else st.t(("정보 없음", "no info")))
        if _tier(e, inp) == "inferred":
            label += f" ({st.t(('추정: 못 읽음', 'inferred: unreadable'))})"
        n_sens = sum(1 for l in lines if l.get("sensitive"))
        if n_sens:
            label += f" · {st.t(('민감한 줄', 'sensitive lines'))} {n_sens}"
        if e.get("ocr_mirrored"):
            label += f" · {st.t(('거울 글자', 'mirrored'))}"
        y = b[3] + 2
        _, h = st.text(d, (b[0], y), label, size=14, fill=(255, 255, 255),
                       bg=(200, 60, 60) if names else (120, 120, 120))
        if st.show_text:                                  # 원문은 --show-text 일 때만
            if e.get("ocr_text"):
                st.text(d, (b[0], y + h), e["ocr_text"][:40], size=13, bg=(255, 255, 220))
            for t, v in kinds:
                h2 = h + 22
                st.text(d, (b[0], y + h2), f"{t}: {v}"[:40], size=13, bg=(255, 235, 235))
                h = h2
    return img


def _gauge(st: Story, d, x, y, w, label: str, score: float, bands: dict) -> None:
    g, yel = float(bands.get("green_below", 30)), float(bands.get("yellow_below", 60))
    h = 28
    for a, b, col in [(0, g, (90, 190, 110)), (g, yel, (240, 200, 60)), (yel, 100, (225, 80, 70))]:
        d.rectangle([x + w * a / 100, y, x + w * b / 100, y + h], fill=col)
    mx = x + w * max(0.0, min(100.0, score)) / 100
    d.polygon([(mx, y - 4), (mx - 9, y - 16), (mx + 9, y - 16)], fill=(0, 0, 0))
    d.line([(mx, y - 2), (mx, y + h + 2)], fill=(0, 0, 0), width=3)
    st.text(d, (x, y + h + 6), f"{label} {score:.1f}", size=22)


def p4_scores(st: Story, inp: dict, body_h: int, cfg: dict) -> Image.Image:
    img = Image.new("RGB", (PANEL_W - 20, body_h - 10), (250, 250, 250))
    d = ImageDraw.Draw(img)
    a = inp["analysis"]
    sc = a.get("scores", {})
    bands = cfg.get("bands", {}) or {}
    y = 30
    for ax, pair in [("location", ("위치", "Location")), ("identity", ("신원", "Identity"))]:
        s = sc.get(ax, {})
        _gauge(st, d, 20, y, img.width - 40, st.t(pair), float(s.get("score", 0.0)), bands)
        y += 70
        for r in (s.get("top_reasons") or [])[:3]:
            kind = st.t(INFO_LABELS.get(r["type"], (r["type"], r["type"])))
            src = ", ".join(f"#{i}" for i in r.get("sources", []))
            extra = f" = {r.get('value')}" if st.show_text else ""
            st.text(d, (36, y), f"· {kind}{extra}  p={r.get('p', 0):.2f}  ({src})", size=16, fill=(60, 60, 60))
            y += 24
        y += 18
    ex = a.get("explain") or {}
    if ex and st.korean:                       # 사람이 읽는 설명 (pg.explain): 반경·특정 단계 + 이유(정보 종류만)
        from pg.explain import reason_lines, summary_line
        st.text(d, (20, y), summary_line(ex), size=18, fill=(20, 20, 120))
        y += 28
        for line in reason_lines(ex)[:4]:
            st.text(d, (36, y), "· " + line, size=14, fill=(60, 60, 60))
            y += 20
        y += 12
    st.text(d, (20, y), st.t(("요소별 기여도 (위치 / 신원)", "Contribution per element (location / identity)")), size=18)
    y += 30
    els = sorted(a.get("elements", []), key=lambda e: -max((e.get("contribution") or {}).values() or [0]))
    els = [e for e in els if max((e.get("contribution") or {}).values() or [0]) > 0][:8]
    top = max([max(e["contribution"].values()) for e in els] or [1.0])
    bar_x, bar_w = 230, img.width - 300
    for e in els:
        if y > img.height - 30:
            break
        st.text(d, (20, y), f"#{e['id']} {e['class']}"[:24], size=15)
        c = e.get("contribution", {})
        for k, (key, col) in enumerate([("location", (40, 110, 220)), ("identity", (220, 70, 70))]):
            v = float(c.get(key, 0.0))
            if v <= 0:
                continue
            d.rectangle([bar_x, y + k * 11, bar_x + bar_w * v / top, y + k * 11 + 9], fill=col)
            st.text(d, (bar_x + bar_w * v / top + 6, y + k * 11 - 3), f"{v:.1f}", size=11, fill=(80, 80, 80))
        y += 30
    if not els:
        st.text(d, (20, y), st.t(("기여한 요소 없음", "no contributing element")), size=15, fill=GRAY)
    return img


def _actions(inp: dict) -> dict[int, str]:
    rep = inp.get("report") or {}
    if rep.get("actions"):
        return {int(k): v for k, v in rep["actions"].items()}
    return {int(e["id"]): e.get("action", "keep") for e in inp["elements"]}


def p5_plan(st: Story, base: Image.Image, inp: dict, body_h: int) -> Image.Image:
    img, f = fit(base, PANEL_W - 20, body_h - 10)
    img = Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)), 0.35)
    acts = _actions(inp)
    for e in inp["elements"]:
        act = acts.get(int(e["id"]), "keep")
        color = ACTION_COLORS.get(act)
        if color is None:
            continue
        mpath = inp["masks_dir"] / Path(e.get("mask", "")).name if e.get("mask") else None
        whole = act == "replace" and e["class"] != "face"        # 전체 교체는 상자 전체
        if mpath is not None and mpath.is_file() and not whole:
            with Image.open(mpath) as m:
                mask = m.convert("L").resize(img.size, Image.NEAREST)
        elif e.get("bbox"):
            mask = Image.new("L", img.size, 0)
            ImageDraw.Draw(mask).rectangle(_sb(e["bbox"], f), fill=255)
        else:
            continue
        mask = mask.point(lambda v: 150 if v > 0 else 0)
        img.paste(Image.new("RGB", img.size, color), (0, 0), mask)
    d = ImageDraw.Draw(img)
    for e in inp["elements"]:
        act = acts.get(int(e["id"]), "keep")
        if act in ACTION_COLORS and e.get("bbox") and e["class"] != "window_view":
            b = _sb(e["bbox"], f)
            tier = _tier(e, inp)
            tag = f" · {st.t(TIER_LABELS[tier])}" if tier != "confirmed" else ""
            st.text(d, (b[0], max(0, b[1] - 22)), f"#{e['id']} {st.t(ACTION_LABELS[act])}{tag}", size=14,
                    fill=(255, 255, 255), bg=ACTION_COLORS[act])
    x = 6
    for act in ["erase", "erase_text", "replace", "blur", "fake_qr"]:
        w, _ = st.text(d, (x, img.height - 30), st.t(ACTION_LABELS[act]), size=15, fill=(255, 255, 255),
                       bg=ACTION_COLORS[act])
        x += w + 6
    st.text(d, (x, img.height - 30), st.t(("유지: 칠하지 않음", "keep: not painted")), size=15,
            fill=(0, 0, 0), bg=(230, 230, 230))
    return img


def p6_result(st: Story, inp: dict, body_h: int, blur_all: bool) -> Image.Image:
    rep, safe = inp["report"], inp["safe"]
    if rep is None or safe is None:
        img = Image.new("RGB", (PANEL_W - 20, body_h - 10), (240, 240, 240))
        st.text(ImageDraw.Draw(img), (20, img.height // 2), st.t(("3단계 결과 없음", "no stage-3 result")), size=24,
                fill=GRAY)
        return img
    if blur_all:   # 3단계에서 얼굴을 유지(keep)했으면 발표용으로 여기서 블러
        kept = set((rep.get("kept") or []))
        faces = [e for e in inp["elements"] if e.get("class") == "face" and int(e["id"]) in kept]
        safe = blur_faces(safe, faces, inp["scale"])
    img, f = fit(safe, PANEL_W - 20, body_h - 70)
    canvas = Image.new("RGB", (PANEL_W - 20, body_h - 10), (255, 255, 255))
    canvas.paste(img, ((canvas.width - img.width) // 2, 0))
    d = ImageDraw.Draw(canvas)
    ox = (canvas.width - img.width) // 2
    for nf in rep.get("new_found", []) or []:          # 처리 후 새로 발견 (원본 좌표)
        if nf.get("bbox"):
            dashed(d, [ox + v * f if i % 2 == 0 else v * f for i, v in enumerate(nf["bbox"])], NEW_FOUND, 3)
    b = (rep.get("scores", {}) or {}).get("before") or {}
    a = (rep.get("scores", {}) or {}).get("after") or {}
    y = img.height + 8
    if b:
        after_loc = f"{a['location']:.1f}" if a else "?"
        after_id = f"{a['identity']:.1f}" if a else "?"
        st.text(d, (16, y), f"{st.t(('위치', 'Location'))} {b.get('location', 0):.1f} {st.arrow} {after_loc}    "
                            f"{st.t(('신원', 'Identity'))} {b.get('identity', 0):.1f} {st.arrow} {after_id}", size=22)
    ex = rep.get("explain") or {}
    if ex.get("before") and (ex.get("after") or ex.get("expected")) and st.korean:
        from pg.explain import change_line
        line = (change_line(ex["before"], ex["after"]) if ex.get("after")
                else change_line(ex["before"], ex["expected"], "예상"))
        st.text(d, (16, y + 58), line, size=16, fill=(20, 20, 120))
    n_new = len(rep.get("new_found", []) or [])
    k = (rep.get("scores", {}) or {}).get("after_known") or {}
    if n_new:
        msg = st.t((f"처리 후 새로 발견 {n_new}개 (하늘색 점선)", f"newly found after processing: {n_new} (dashed)"))
        if k:
            msg += st.t((f" · 제외하면 위치 {k.get('location', 0):.1f} / 신원 {k.get('identity', 0):.1f}",
                         f" · without them {k.get('location', 0):.1f} / {k.get('identity', 0):.1f}"))
        st.text(d, (16, y + 32), msg, size=16, fill=(255, 255, 255), bg=NEW_FOUND)
    return canvas


# ---------------- 전체 ----------------

def make_story(analysis_dir: Path, process_dir: Optional[Path], out_path: Path, blur_faces_all: bool = False,
               show_text: bool = False, cfg: Optional[dict] = None, font_path: Path = FONT_PATH,
               redact: Optional[bool] = None, redact_faces: Optional[bool] = None) -> dict[str, Any]:
    """redact: 처리 전 사진 패널(1·2·3·5) 발표용 가림 (None이면 config slides.redact_before, 기본 켜짐).
    6번(처리 후)은 가리지 않는다."""
    analysis_dir = Path(analysis_dir)
    process_dir = Path(process_dir) if process_dir else None
    out_path = Path(out_path)
    for src in [analysis_dir, process_dir]:
        if src is not None and src.resolve() in out_path.resolve().parents:
            raise SystemExit("--out 이 2단계·3단계 결과 폴더 안입니다. 다른 곳을 지정하세요 (입력은 읽기만 함).")
    if cfg is None:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from pg.config import load_config
        cfg = load_config()
    inp = load_inputs(analysis_dir, process_dir)
    if font_path == FONT_PATH:                    # 기본값이면 config process.output.font (노트북: 맑은 고딕)
        from pg.config import project_path
        f = ((cfg.get("process", {}) or {}).get("output", {}) or {}).get("font")
        if f and project_path(f).exists():
            font_path = project_path(f)
    st = Story(show_text, font_path)
    base = blur_faces(inp["work"], inp["elements"]) if blur_faces_all else inp["work"]
    from pg.redact import redact_boxes, apply_redaction, scfg
    redact = scfg(cfg)["redact_before"] if redact is None else redact
    redacted = redact_boxes(inp["elements"], cfg, redact_faces, base_dir=analysis_dir) if redact else []
    base = apply_redaction(base, redacted, 1.0, cfg) if redacted else base     # 작업 사본 좌표 그대로
    body_h = min(int(round((PANEL_W - 20) * base.height / base.width)) + 10, int(PANEL_W * 1.5))
    body_h = max(body_h, 520)                           # 점수 패널이 들어갈 최소 높이

    bodies = [p1_original(st, base, body_h), p2_detect(st, base, inp, body_h), p3_text(st, base, inp, body_h),
              p4_scores(st, inp, body_h, cfg), p5_plan(st, base, inp, body_h)]
    has6 = inp["report"] is not None and inp["safe"] is not None
    bodies.append(p6_result(st, inp, body_h, blur_faces_all))
    panels = [panel_frame(st, i, b, body_h) for i, b in enumerate(bodies)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdir = out_path.parent / "panels"
    pdir.mkdir(exist_ok=True)
    saved = []
    for i, p in enumerate(panels):
        if i == 5 and not has6:
            continue                                    # 3단계 결과가 없으면 6번 낱장은 저장하지 않음
        path = pdir / f"{out_path.stem}_{PANELS[i][0]}.png"
        p.save(path)
        saved.append(path)
    ph = panels[0].height
    sheet = Image.new("RGB", (PANEL_W * COLS, ph * 2), (255, 255, 255))
    for i, p in enumerate(panels):
        sheet.paste(p, ((i % COLS) * PANEL_W, (i // COLS) * ph))
    d = ImageDraw.Draw(sheet)
    for c in range(1, COLS):
        d.line([(c * PANEL_W, 0), (c * PANEL_W, sheet.height)], fill=(220, 220, 220), width=2)
    d.line([(0, ph), (sheet.width, ph)], fill=(220, 220, 220), width=2)
    sheet.save(out_path)
    return {"out": out_path, "panels": saved, "drawn": st.drawn, "korean": st.korean, "redacted": len(redacted)}


def main() -> None:
    ap = argparse.ArgumentParser(description="사진 한 장의 처리 과정을 그림 한 장으로 (발표용)")
    ap.add_argument("--analysis", required=True, help="2단계 사진 폴더 (analysis.json이 있는 곳)")
    ap.add_argument("--process", default=None, help="3단계 사진 폴더 (report.json·safe.jpg, 없으면 1~5번만)")
    ap.add_argument("--out", required=True, help="출력 png 경로 (같은 폴더 panels/ 에 낱장도 저장)")
    ap.add_argument("--blur-faces-all", action="store_true", help="모든 패널의 얼굴 블러 (발표용)")
    ap.add_argument("--show-text", action="store_true", help="OCR 원문·정보 값도 표시 (기본은 종류만)")
    ap.add_argument("--redact-before", dest="redact", action="store_const", const=True, default=None,
                    help="처리 전 패널의 실제 개인정보를 회색 상자로 가림 (기본 켜짐)")
    ap.add_argument("--no-redact", dest="redact", action="store_const", const=False, help="가림 끄기")
    ap.add_argument("--redact-faces", action="store_true", default=None, help="처리 전 패널의 얼굴도 가림")
    args = ap.parse_args()
    res = make_story(Path(args.analysis), Path(args.process) if args.process else None, Path(args.out),
                     args.blur_faces_all, args.show_text, redact=args.redact, redact_faces=args.redact_faces)
    print(f"저장: {res['out']}  (낱장 {len(res['panels'])}장: {res['out'].parent / 'panels'})"
          f"{'' if res['korean'] else '  * 한글 폰트 없음 → 영문 (models/fonts/NanumGothic.ttf)'}")


if __name__ == "__main__":
    main()
