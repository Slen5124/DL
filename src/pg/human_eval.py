"""사람 평가로 점수 검증·보정 (pg.rate 결과 ↔ 2단계 analysis.json).

1. 표: 사진마다 우리 점수(위치·신원), 반경 단계, 특정 단계, '글자를 거의 못 읽은 사진' 표시, 사람 평가(평균)
2. 상관: Spearman 순위 상관 (전체 / 못 읽은 사진 제외 두 가지), 평가자 2명 이상이면 평가자끼리 일치도
   (Spearman, 가중 카파), 크게 어긋난 사진 (우리가 과대·과소평가)
3. 보정: 정보 종류별 가중치 몇 개(+ 상호 반경)만 배수 {0.5 … 1.5}로 좌표 탐색. 사진이 적어 과적합을 막게
   개선이 min_gain 이상일 때만 바꿈. k겹 교차 검증으로 보정 전·후 상관(밖에 둔 사진만으로)을 비교.
   결과는 config 후보로만 출력 (자동으로 덮어쓰지 않음)
점수는 저장된 등급(risk_tier)으로 정보 항목을 다시 만들고 가중치만 바꿔 계산한다 (모델 없음, CPU).
scipy 없이 numpy만.
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from pg.schema import Element, InfoItem

RANGE_ORDER = ["home", "building", "block", "neighborhood", "district", "city", "unknown"]


def hcfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("human_eval", {}) or {}


# ---------------- 통계 ----------------

def rankdata(x: Sequence[float]) -> np.ndarray:
    """같은 값은 평균 순위 (1부터)."""
    a = np.asarray(x, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman 순위 상관. 3개 미만이거나 한쪽이 전부 같은 값이면 nan."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def weighted_kappa(a: Sequence[int], b: Sequence[int], k: int = 5) -> float:
    """이차 가중 카파 (1~k 등급 두 평가자). 2개 미만이면 nan."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) < 2:
        return float("nan")
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i - 1, j - 1] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return float("nan") if den == 0 else float(1 - (W * O).sum() / den)


# ---------------- 데이터 ----------------

@dataclass
class Photo:
    name: str
    elements: list[Element]
    items: list[InfoItem]
    low_read: bool
    read_stats: dict[str, Any]
    human: dict[str, dict[str, Any]] = field(default_factory=dict)    # 평가자 → {location, identity, range}

    def human_mean(self, key: str) -> float:
        v = [float(r[key]) for r in self.human.values() if r.get(key) is not None]
        return float(np.mean(v)) if v else float("nan")

    def human_range(self) -> float:
        """'좁혀지는 범위' 평균 순위 (집 0 … 도시 5, 모름 6)."""
        v = [RANGE_ORDER.index(r["range"]) for r in self.human.values() if r.get("range") in RANGE_ORDER]
        return float(np.mean(v)) if v else float("nan")


def read_stats(elements: Sequence[Element], cfg: dict[str, Any]) -> dict[str, Any]:
    """글자 줄 수·못 읽은 줄 수·읽힌 글자 수 (OCR 확신도 ocr_min 이상, 한글·영문·숫자)."""
    ocr_min = float((cfg.get("confidence", {}) or {}).get("ocr_min", 0.5))
    lines = unread = chars = 0
    for e in elements:
        for ln in e.text_lines:
            lines += 1
            c = len(re.findall(r"[가-힣A-Za-z0-9]", ln.text or ""))
            if ln.conf < ocr_min or c < 2 or ln.reason == "unread":
                unread += 1
            else:
                chars += c
        if not e.text_lines and e.ocr_text and e.ocr_conf >= ocr_min:
            chars += len(re.findall(r"[가-힣A-Za-z0-9]", e.ocr_text))
    return {"lines": lines, "unread": unread, "chars": chars}


def is_low_read(st: dict[str, Any], cfg: dict[str, Any]) -> bool:
    """글자를 거의 못 읽은 사진: 글자 줄이 있는데 못 읽은 비율 ≥ unread_ratio 이거나,
    못 읽은 줄이 있으면서 읽힌 글자 < min_chars (짧은 간판 하나를 잘 읽은 사진은 아님)."""
    lr = hcfg(cfg).get("low_read", {}) or {}
    if st["lines"] == 0:
        return False
    if st["unread"] / st["lines"] >= float(lr.get("unread_ratio", 0.6)):
        return True
    return st["unread"] > 0 and st["chars"] < int(lr.get("min_chars", 6))


def load_photos(analysis_root: Path, cfg: dict[str, Any]) -> list[Photo]:
    """세트 분석 폴더(사진마다 <이름>/analysis.json) → Photo 목록. 정보 항목은 저장된 등급으로 다시 만든다."""
    from pg.info import build_info_items
    out = []
    for p in sorted(Path(analysis_root).glob("*/analysis.json")):
        a = json.loads(p.read_text(encoding="utf-8"))
        els = [Element.from_dict(d) for d in a.get("elements", [])]
        items, _ = build_info_items(els, cfg)
        st = read_stats(els, cfg)
        out.append(Photo(p.parent.name, els, items, is_low_read(st, cfg), st))
    return out


def attach_ratings(photos: list[Photo], ratings_root: Path) -> list[str]:
    """평가 파일(<평가자>.json)을 사진 이름으로 붙임 → 평가자 목록."""
    by = {ph.name.lower(): ph for ph in photos}
    raters = []
    for p in sorted(Path(ratings_root).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rater = d.get("rater") or p.stem
        raters.append(rater)
        for name, r in (d.get("ratings", {}) or {}).items():
            ph = by.get(str(name).lower())
            if ph is not None and r:
                ph.human[rater] = r
    return raters


# ---------------- 우리 값 ----------------

def our_values(ph: Photo, cfg: dict[str, Any]) -> dict[str, float]:
    """점수·반경(로그)·특정 단계. 반경 단계는 '좁을수록 위험' → 비교용으로 −log10(반경), 단서 없으면 −log10(10만)."""
    from pg.explain import explain
    from pg.score import axis_score
    ex = explain(ph.items, ph.elements, cfg)
    vals = {"location_score": axis_score(ph.items, "location", cfg)[0],
            "identity_score": axis_score(ph.items, "identity", cfg)[0]}
    for v in ("confirmed", "with_inferred"):
        r = ex["location"][v]["radius_m"]
        vals[f"radius_{v}"] = -math.log10(r if r else 1e5)
        vals[f"radius_level_{v}"] = ex["location"][v]["level"]
        vals[f"identity_level_{v}"] = float(ex["identity"][v]["level"])
    return vals


# 비교 쌍: (우리 값 키, 사람 값, 표 이름)
PAIRS = [
    ("location_score", "location", "위치 점수 ↔ 사람 위치 위험"),
    ("radius_confirmed", "location", "반경(확정) ↔ 사람 위치 위험"),
    ("radius_with_inferred", "location", "반경(추정 포함) ↔ 사람 위치 위험"),
    ("radius_confirmed", "range", "반경(확정) ↔ 사람 '좁혀지는 범위'"),
    ("identity_score", "identity", "신원 점수 ↔ 사람 신원 위험"),
    ("identity_level_confirmed", "identity", "특정 단계(확정) ↔ 사람 신원 위험"),
    ("identity_level_with_inferred", "identity", "특정 단계(추정 포함) ↔ 사람 신원 위험"),
]


def human_value(ph: Photo, key: str) -> float:
    if key == "range":
        return -ph.human_range()                  # 집(0)이 가장 위험 → 부호를 바꿔 '클수록 위험'
    return ph.human_mean(key)


def correlations(photos: Sequence[Photo], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """비교 쌍마다 Spearman: 전체 / 못 읽은 사진 제외."""
    rated = [ph for ph in photos if ph.human]
    vals = {ph.name: our_values(ph, cfg) for ph in rated}
    rows = []
    for ours, hk, title in PAIRS:
        row = {"pair": title, "ours": ours, "human": hk}
        for tag, sub in (("all", rated), ("readable", [p for p in rated if not p.low_read])):
            x = [vals[p.name][ours] for p in sub]
            y = [human_value(p, hk) for p in sub]
            row[f"rho_{tag}"] = spearman(x, y)
            row[f"n_{tag}"] = int(sum(1 for v in y if not math.isnan(v)))
        rows.append(row)
    return rows


def rater_agreement(photos: Sequence[Photo], raters: Sequence[str]) -> list[dict[str, Any]]:
    out = []
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            a, b = raters[i], raters[j]
            for key in ("location", "identity"):
                both = [(p.human[a][key], p.human[b][key]) for p in photos
                        if a in p.human and b in p.human and p.human[a].get(key) and p.human[b].get(key)]
                if not both:
                    continue
                x, y = zip(*both)
                out.append({"raters": f"{a} vs {b}", "axis": key, "n": len(both), "spearman": spearman(x, y),
                            "kappa": weighted_kappa(x, y)})
    return out


def mismatches(photos: Sequence[Photo], cfg: dict[str, Any], axis: str, gap: float = 0.4) -> list[dict[str, Any]]:
    """순위 백분위 차이(우리 − 사람)가 gap 이상인 사진: +면 우리가 과대평가, −면 과소평가. 이유는 정보 종류만."""
    rated = [p for p in photos if not math.isnan(p.human_mean(axis))]
    if len(rated) < 3:
        return []
    ours = [our_values(p, cfg)[f"{axis}_score"] for p in rated]
    hum = [p.human_mean(axis) for p in rated]
    ro, rh = (rankdata(ours) - 1) / (len(rated) - 1), (rankdata(hum) - 1) / (len(rated) - 1)
    out = []
    for p, o, h, a, b in zip(rated, ours, hum, ro, rh):
        d = float(a - b)
        if abs(d) >= gap:
            kinds = sorted({it.type for it in p.items})
            out.append({"photo": p.name, "direction": "과대평가" if d > 0 else "과소평가", "rank_gap": round(d, 2),
                        "our_score": round(o, 1), "human": round(h, 2), "low_read": p.low_read, "info_types": kinds})
    return sorted(out, key=lambda r: -abs(r["rank_gap"]))


# ---------------- 보정 ----------------

@dataclass
class Param:
    """조정할 값 하나: kind = weight(정보 가중치, axis 필요) | radius(explain 반경)."""
    kind: str
    key: str
    axis: str = "location"

    @property
    def label(self) -> str:
        return f"{self.key}.{self.axis}" if self.kind == "weight" else f"radius.{self.key}"


def params_from_cfg(cfg: dict[str, Any]) -> dict[str, list[Param]]:
    """config human_eval.calibrate → 축별 조정 값 목록."""
    c = hcfg(cfg).get("calibrate", {}) or {}
    out: dict[str, list[Param]] = {"location": [], "identity": []}
    for axis in ("location", "identity"):
        for k in (c.get(f"{axis}_weights") or []):
            out[axis].append(Param("weight", str(k), axis))
    for k in (c.get("location_radius") or []):
        out["location"].append(Param("radius", str(k)))
    return out


def apply_multipliers(cfg: dict[str, Any], mult: dict[str, float], params: Sequence[Param]) -> dict[str, Any]:
    c = copy.deepcopy(cfg)
    for p in params:
        m = float(mult.get(p.label, 1.0))
        if m == 1.0:
            continue
        if p.kind == "weight":
            w = c["info_weights"].setdefault(p.key, {})
            w[p.axis] = round(min(1.0, float(w.get(p.axis, 0.0)) * m), 4)
        else:
            r = c["explain"]["location"]["radius_m"]
            r[p.key] = round(float(r[p.key]) * m, 1)
    return c


def axis_objective(photos: Sequence[Photo], cfg: dict[str, Any], axis: str) -> float:
    """보정 목표: 위치는 (점수 상관 + 반경 상관)/2, 신원은 점수 상관. 사람 값이 있는 사진만."""
    sub = [p for p in photos if not math.isnan(p.human_mean(axis))]
    if len(sub) < 3:
        return float("nan")
    vals = [our_values(p, cfg) for p in sub]
    hum = [p.human_mean(axis) for p in sub]
    r1 = spearman([v[f"{axis}_score"] for v in vals], hum)
    if axis != "location":
        return r1
    r2 = spearman([v["radius_with_inferred"] for v in vals], hum)
    rs = [r for r in (r1, r2) if not math.isnan(r)]
    return float(np.mean(rs)) if rs else float("nan")


def calibrate(photos: Sequence[Photo], cfg: dict[str, Any], axis: str, params: Sequence[Param],
              grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5), min_gain: float = 0.02,
              passes: int = 2) -> tuple[dict[str, float], float, float]:
    """좌표 탐색 → (배수, 보정 전 목표, 보정 후 목표). 바꾸는 값은 개선이 min_gain 이상일 때만."""
    mult = {p.label: 1.0 for p in params}
    base = axis_objective(photos, cfg, axis)
    best = base
    if math.isnan(base):
        return mult, base, base
    for _ in range(passes):
        changed = False
        for p in params:
            cur = mult[p.label]
            for m in grid:
                if m == cur:
                    continue
                trial = dict(mult)
                trial[p.label] = m
                v = axis_objective(photos, apply_multipliers(cfg, trial, params), axis)
                if not math.isnan(v) and v >= best + min_gain:
                    best, mult, changed = v, trial, True
        if not changed:
            break
    return mult, base, best


def folds(n: int, k: int, seed: int = 0) -> list[list[int]]:
    idx = np.random.default_rng(seed).permutation(n)
    k = max(2, min(k, n))
    return [sorted(idx[i::k].tolist()) for i in range(k)]


def cross_validate(photos: Sequence[Photo], cfg: dict[str, Any], axis: str, params: Sequence[Param],
                   k: int = 5, seed: int = 0, **kw) -> dict[str, Any]:
    """k겹: 학습 사진으로 보정 → 밖에 둔 사진의 점수를 모아(out-of-fold) 사람 평가와 Spearman.
    보정 전(config 그대로)도 같은 사진으로. 점수 상관만 비교 (반경은 표에서)."""
    rated = [p for p in photos if not math.isnan(p.human_mean(axis))]
    if len(rated) < max(6, k):
        return {"axis": axis, "n": len(rated), "rho_before": float("nan"), "rho_after_cv": float("nan"),
                "note": "사진이 너무 적음"}
    oof = [0.0] * len(rated)
    chosen = []
    for test in folds(len(rated), k, seed):
        train = [p for i, p in enumerate(rated) if i not in set(test)]
        mult, _, _ = calibrate(train, cfg, axis, params, **kw)
        chosen.append(mult)
        c2 = apply_multipliers(cfg, mult, params)
        for i in test:
            oof[i] = our_values(rated[i], c2)[f"{axis}_score"]
    hum = [p.human_mean(axis) for p in rated]
    before = [our_values(p, cfg)[f"{axis}_score"] for p in rated]
    return {"axis": axis, "n": len(rated), "rho_before": spearman(before, hum), "rho_after_cv": spearman(oof, hum),
            "fold_multipliers": chosen}


def candidate_yaml(cfg: dict[str, Any], mult: dict[str, float], params: Sequence[Param]) -> str:
    """바뀐 값만 config 모양으로 (복사해서 쓰는 후보, 자동 적용 안 함)."""
    c2 = apply_multipliers(cfg, mult, params)
    lines = ["# 사람 평가 보정 후보 (자동 적용 안 함). 쓰려면 configs/default.yaml의 같은 키를 직접 고치세요.",
             "info_weights:"]
    any_w = False
    for p in params:
        if p.kind == "weight" and mult.get(p.label, 1.0) != 1.0:
            any_w = True
            old = cfg["info_weights"].get(p.key, {}).get(p.axis, 0.0)
            lines.append(f"  {p.key}: {{{p.axis}: {c2['info_weights'][p.key][p.axis]}}}   # 원래 {old} × {mult[p.label]}")
    if not any_w:
        lines.append("  {}   # 바꿀 가중치 없음")
    rad = [p for p in params if p.kind == "radius" and mult.get(p.label, 1.0) != 1.0]
    if rad:
        lines += ["explain:", "  location:", "    radius_m:"]
        for p in rad:
            lines.append(f"      {p.key}: {c2['explain']['location']['radius_m'][p.key]}   "
                         f"# 원래 {cfg['explain']['location']['radius_m'][p.key]} × {mult[p.label]}")
    return "\n".join(lines) + "\n"


# ---------------- 표·그림 ----------------

def fmt(v: float) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"


def photo_table(photos: Sequence[Photo], cfg: dict[str, Any]) -> str:
    from pg.explain import explain, radius_text
    lines = ["| 사진 | 위치 점수 | 반경(확정) | 반경(추정 포함) | 신원 점수 | 특정 단계(확정/추정) | 못 읽음 | 사람 위치 | 사람 범위 | 사람 신원 |",
             "|---|---:|---|---|---:|---|:-:|---:|---|---:|"]
    from pg.score import axis_score
    for p in photos:
        ex = explain(p.items, p.elements, cfg)
        lc, li = ex["location"]["confirmed"], ex["location"]["with_inferred"]
        ic, ii = ex["identity"]["confirmed"], ex["identity"]["with_inferred"]

        def rad(x):
            return f"{radius_text(x['radius_m'])} {x['level_name']}" if x["radius_m"] is not None else x["level_name"]
        rng = ", ".join(sorted({r.get("range", "") for r in p.human.values() if r.get("range")})) or "-"
        lines.append(f"| {p.name} | {axis_score(p.items, 'location', cfg)[0]:.1f} | {rad(lc)} | {rad(li)} | "
                     f"{axis_score(p.items, 'identity', cfg)[0]:.1f} | {ic['level']}/{ii['level']} | "
                     f"{'✓' if p.low_read else ''} | {fmt(p.human_mean('location'))} | {rng} | "
                     f"{fmt(p.human_mean('identity'))} |")
    return "\n".join(lines)


def corr_table(rows: Sequence[dict[str, Any]]) -> str:
    out = ["| 비교 | ρ 전체 | n | ρ 못 읽은 사진 제외 | n |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['pair']} | {fmt(r['rho_all'])} | {r['n_all']} | {fmt(r['rho_readable'])} | {r['n_readable']} |")
    return "\n".join(out)


def scatter_plot(photos: Sequence[Photo], cfg_before: dict[str, Any], cfg_after: dict[str, Any], out_path: Path,
                 title: str = "") -> Optional[Path]:
    """2×2: (위치, 신원) × (보정 전, 보정 후). x = 사람 평균, y = 우리 점수. 못 읽은 사진은 빈 동그라미.
    matplotlib이 없으면 None."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        return None
    for name in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    rng = np.random.default_rng(0)
    for row, (axis, ko) in enumerate((("location", "위치"), ("identity", "신원"))):
        sub = [p for p in photos if not math.isnan(p.human_mean(axis))]
        hum = np.array([p.human_mean(axis) for p in sub])
        jit = hum + rng.uniform(-0.12, 0.12, len(hum))
        low = np.array([p.low_read for p in sub], bool)
        for col, (c, tag) in enumerate(((cfg_before, "보정 전"), (cfg_after, "보정 후"))):
            ax = axes[row][col]
            ys = np.array([our_values(p, c)[f"{axis}_score"] for p in sub])
            if len(sub):
                ax.scatter(jit[~low], ys[~low], s=36, c="#2563eb", label="글자 읽음")
                ax.scatter(jit[low], ys[low], s=36, facecolors="none", edgecolors="#9ca3af", label="글자 거의 못 읽음")
            rho = spearman(ys, hum) if len(sub) else float("nan")
            ax.set_title(f"{ko} · {tag}  ρ = {fmt(rho)} (n={len(sub)})")
            ax.set_xlabel(f"사람 {ko} 위험 (1~5, 평균)")
            ax.set_ylabel(f"우리 {ko} 점수 (0~100)")
            ax.set_xlim(0.5, 5.5)
            ax.set_ylim(-5, 105)
            ax.grid(alpha=0.3)
            if row == 0 and col == 0 and len(sub):
                ax.legend(loc="upper left", fontsize=9)
    if title:
        fig.suptitle(title)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def run_eval(analysis_root: Path, ratings_root: Path, out_dir: Path, cfg: dict[str, Any],
             log: Callable[[str], None] = print, k: Optional[int] = None) -> dict[str, Any]:
    """전체: 표·상관·평가자 일치·어긋난 사진·보정(교차 검증)·후보 config·산점도 → out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    photos = load_photos(analysis_root, cfg)
    raters = attach_ratings(photos, ratings_root)
    rated = [p for p in photos if p.human]
    log(f"사진 {len(photos)}장 (평가된 사진 {len(rated)}장, 글자 거의 못 읽음 {sum(p.low_read for p in photos)}장), "
        f"평가자 {len(raters)}명: {', '.join(raters) or '-'}")
    hc = hcfg(cfg)
    corr = correlations(photos, cfg)
    agree = rater_agreement(photos, raters)
    mis = {ax: mismatches(photos, cfg, ax, float(hc.get("mismatch_gap", 0.4))) for ax in ("location", "identity")}
    params = params_from_cfg(cfg)
    cal_kw = {"grid": tuple(hc.get("grid", (0.5, 0.75, 1.0, 1.25, 1.5))), "min_gain": float(hc.get("min_gain", 0.02))}
    kk = int(k or hc.get("cv_folds", 5))
    cv, mult_all, objs = {}, {}, {}
    for ax in ("location", "identity"):
        cv[ax] = cross_validate(photos, cfg, ax, params[ax], k=kk, **cal_kw)
        m, b, a = calibrate(rated, cfg, ax, params[ax], **cal_kw)
        mult_all.update(m)
        objs[ax] = (b, a)
    all_params = params["location"] + params["identity"]
    cfg_after = apply_multipliers(cfg, mult_all, all_params)
    (out_dir / "calibrated_candidate.yaml").write_text(candidate_yaml(cfg, mult_all, all_params), encoding="utf-8")
    plot = scatter_plot(rated, cfg, cfg_after, out_dir / "scatter.png", "우리 점수 vs 사람 평가")

    md = [f"# 사람 평가 검증 ({analysis_root.parent.name})", "",
          f"사진 {len(photos)}장 · 평가된 사진 {len(rated)}장 · 글자 거의 못 읽은 사진 {sum(p.low_read for p in photos)}장 · "
          f"평가자 {len(raters)}명", "", "## 순위 상관 (Spearman)", "", corr_table(corr), "",
          "## 보정 (교차 검증, 밖에 둔 사진만으로 계산)", "",
          "| 축 | n | ρ 보정 전 | ρ 보정 후(교차 검증) | 전체로 보정한 목표값 전→후 |", "|---|---:|---:|---:|---|"]
    for ax, ko in (("location", "위치"), ("identity", "신원")):
        c = cv[ax]
        md.append(f"| {ko} | {c['n']} | {fmt(c['rho_before'])} | {fmt(c['rho_after_cv'])} | "
                  f"{fmt(objs[ax][0])} → {fmt(objs[ax][1])} |")
    changed = {k2: v for k2, v in mult_all.items() if v != 1.0}
    md += ["", "바뀐 값 (전체 사진으로 보정, 후보만): " + (", ".join(f"{k2} ×{v}" for k2, v in changed.items()) or "없음"),
           "→ calibrated_candidate.yaml", ""]
    if agree:
        md += ["## 평가자끼리 일치도", "", "| 평가자 | 축 | n | Spearman | 가중 카파 |", "|---|---|---:|---:|---:|"]
        md += [f"| {a['raters']} | {a['axis']} | {a['n']} | {fmt(a['spearman'])} | {fmt(a['kappa'])} |" for a in agree]
        md.append("")
    for ax, ko in (("location", "위치"), ("identity", "신원")):
        md += [f"## 크게 어긋난 사진 ({ko})", ""]
        if not mis[ax]:
            md.append("없음")
        for r in mis[ax]:
            md.append(f"- {r['photo']}: {r['direction']} (순위 차 {r['rank_gap']:+.2f}, 우리 {r['our_score']}, "
                      f"사람 {r['human']}{', 글자 거의 못 읽음' if r['low_read'] else ''}) · 정보 종류 "
                      f"{', '.join(r['info_types']) or '없음'}")
        md.append("")
    md += ["## 사진별", "", photo_table(photos, cfg), ""]
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    res = {"photos": len(photos), "rated": len(rated), "raters": raters, "correlations": corr, "agreement": agree,
           "mismatches": mis, "cv": {ax: {k2: v for k2, v in c.items() if k2 != "fold_multipliers"} for ax, c in cv.items()},
           "fold_multipliers": {ax: cv[ax].get("fold_multipliers") for ax in cv},
           "multipliers": mult_all, "scatter": str(plot) if plot else None,
           "low_read": [p.name for p in photos if p.low_read]}
    (out_dir / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return res
