"""사람이 바로 이해하는 위험 설명 (점수 위에 얹음, 점수 계산은 그대로).

A. 위치: 단서 종류마다 '이 단서 하나로 좁혀지는 반경'(config explain.location.radius_m) →
   가장 좁은 단서 × (서로 다른 종류 단서 하나 더 있을 때마다 combine_factor, 최대 max_extra개, 하한 floor_m).
   동·호수 + 정확한 주소 = 집(home_m). 결과: 반경(m), 단계(집·건물·블록·동네·구·도시·알 수 없음), 이유 상위 3개.
B. 신원: 0 없음 / 1 외모만 / 2 검색 가능 / 3 특정 가능(조합) / 4 도용 위험 (config explain.identity).

둘 다 '확정만'(confirmed)과 '추정 포함'(with_inferred)을 따로 낸다. 추정 = 값이 inferred:/assumed:이거나
근거 요소가 전부 추정 위험(risk_tier inferred). 이유에는 정보 종류만 담는다 (글자 원문 없음).
입력은 info.build_info_items의 정보 항목 → 처리 후(요소를 뺀 것)·재분석 결과도 같은 함수로.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from pg.schema import Element, InfoItem

VERSIONS = ("confirmed", "with_inferred")
EST_PREFIXES = ("inferred:", "assumed:")


def ecfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("explain", {}) or {}


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).lower()


def is_chain(text: str, cfg: dict[str, Any]) -> bool:
    """상호 글자에 체인점 이름(explain.chains)이 들어 있는가 (공백·대소문자 무시)."""
    t = _compact(text)
    return any(_compact(c) and _compact(c) in t for c in (ecfg(cfg).get("chains") or []))


def is_estimated(item: InfoItem, by_id: dict[int, Element]) -> bool:
    if str(item.value).startswith(EST_PREFIXES):
        return True
    tiers = [by_id[i].risk_tier for i in item.sources if i in by_id]
    return bool(tiers) and all(t == "inferred" for t in tiers)


def _classes(item: InfoItem, by_id: dict[int, Element]) -> set[str]:
    return {by_id[i].cls for i in item.sources if i in by_id}


def clue_kind(item: InfoItem, by_id: dict[int, Element], cfg: dict[str, Any]) -> Optional[str]:
    """정보 항목 → 위치 단서 종류 (explain.location.radius_m의 키). 위치 반경이 없는 항목은 None."""
    t, v = item.type, str(item.value)
    cls = _classes(item, by_id)
    if t == "exact_address":
        return "address"
    if t == "unit_number":
        return "unit"
    if t == "weak_clue":
        return "en_name"
    if t == "affiliation":
        return "affiliation"
    if t != "neighborhood_clue":
        return None
    if v.startswith("bizno:"):
        return "bizno"
    if v.startswith("phone:"):
        return "shop_phone"
    if v == "window_view":
        return "window"
    if v.startswith("text:") or v.startswith("inferred:"):
        if "transit_sign" in cls:
            return "station"
        if "address_sign" in cls:
            return "road"
        if v.startswith("text:") and is_chain(v[5:], cfg):
            return "chain"
        return "shop_name"
    return "dong"                                  # 동 이름 패턴 (값 = 동 이름)


def level_of(radius: Optional[float], cfg: dict[str, Any]) -> str:
    """반경 → 단계 키 (home·building·block·neighborhood·district·city, 없으면 unknown)."""
    if radius is None:
        return "unknown"
    for key, upto in (ecfg(cfg).get("location", {}) or {}).get("levels", []):
        if upto is None or radius <= float(upto):
            return str(key)
    return "city"


def level_name(key: str, cfg: dict[str, Any]) -> str:
    return str(((ecfg(cfg).get("location", {}) or {}).get("level_names", {}) or {}).get(key, key))


def kind_label(kind: str, cfg: dict[str, Any]) -> str:
    return str(((ecfg(cfg).get("location", {}) or {}).get("kind_labels", {}) or {}).get(kind, kind))


def location_explain(items: Iterable[InfoItem], by_id: dict[int, Element], cfg: dict[str, Any],
                     include_estimated: bool) -> dict[str, Any]:
    """→ {radius_m, level, level_name, reasons: [{kind, label, radius_m, sources, estimated}], estimated}."""
    lc = ecfg(cfg).get("location", {}) or {}
    radius_of = lc.get("radius_m", {}) or {}
    clues = []                                     # (반경, 종류, 항목, 추정)
    kinds_present: dict[str, list[tuple[InfoItem, bool]]] = {}
    for it in items:
        est = is_estimated(it, by_id)
        if est and not include_estimated:
            continue
        k = clue_kind(it, by_id, cfg)
        if k is None:
            continue
        kinds_present.setdefault(k, []).append((it, est))
        r = radius_of.get(k)
        if r is not None:
            clues.append((float(r), k, it, est))
    if "unit" in kinds_present and "address" in kinds_present:     # 동·호수 + 정확한 주소 = 집
        src = sorted({s for it, _ in kinds_present["unit"] + kinds_present["address"] for s in it.sources})
        est = any(e for _, e in kinds_present["unit"] + kinds_present["address"])
        clues.append((float(lc.get("home_m", 10)), "home", InfoItem("home", "unit+address", 1.0, src), est))
    if not clues:
        return {"radius_m": None, "level": "unknown", "level_name": level_name("unknown", cfg), "reasons": [],
                "estimated": False}
    clues.sort(key=lambda c: (c[0], c[3]))         # 좁은 순, 같으면 확정 먼저
    best = clues[0]
    used_kinds = {best[1]}
    if best[1] == "home":
        used_kinds |= {"unit", "address"}
    extra = []
    for c in clues[1:]:
        if c[1] in used_kinds or c[0] > float(lc.get("combine_max_m", 3000)):
            continue
        if len(extra) >= int(lc.get("max_extra", 3)):
            break
        extra.append(c)
        used_kinds.add(c[1])
    r = best[0] * float(lc.get("combine_factor", 0.6)) ** len(extra)
    floor = float(lc.get("floor_m", 20))
    r = max(r, min(floor, best[0]))                # 하한 (단, 집처럼 원래 더 좁은 단서는 그대로)
    lv = level_of(r, cfg)
    reasons = [{"kind": k, "label": kind_label(k, cfg), "radius_m": rr, "sources": list(it.sources), "estimated": est}
               for rr, k, it, est in [best] + extra][:3]
    return {"radius_m": round(r, 1), "level": lv, "level_name": level_name(lv, cfg), "reasons": reasons,
            "estimated": any(x["estimated"] for x in reasons)}


def identity_explain(items: Iterable[InfoItem], by_id: dict[int, Element], cfg: dict[str, Any],
                     include_estimated: bool) -> dict[str, Any]:
    """→ {level 0~4, level_name, reasons: [{type, label, level, sources, estimated}], estimated}."""
    ic = ecfg(cfg).get("identity", {}) or {}
    names = {int(k): str(v) for k, v in (ic.get("level_names", {}) or {}).items()}
    labels = ic.get("type_labels", {}) or {}
    single = {str(t): int(lv) for lv, ts in (ic.get("single", {}) or {}).items() for t in (ts or [])}
    got: dict[str, list[tuple[InfoItem, bool]]] = {}
    for it in items:
        est = is_estimated(it, by_id)
        if est and not include_estimated:
            continue
        got.setdefault(it.type, []).append((it, est))
    found = []                                     # (단계, 종류 이름, 근거, 추정)
    for t, lst in got.items():
        if t in single:
            found.append((single[t], t, sorted({s for it, _ in lst for s in it.sources}), all(e for _, e in lst)))
    for combo in ic.get("combos", []) or []:       # 조합: 모든 종류 묶음이 하나 이상씩 있을 때
        need = [list(g) if isinstance(g, (list, tuple)) else [g] for g in combo.get("all", [])]
        hits = [[x for t in group for x in got.get(t, [])] for group in need]
        if need and all(hits):
            src = sorted({s for h in hits for it, _ in h for s in it.sources})
            est = any(all(e for _, e in h) for h in hits)
            found.append((int(combo.get("level", 3)), str(combo.get("name", "+".join(g[0] for g in need))), src, est))
    if not found:
        return {"level": 0, "level_name": names.get(0, "0"), "reasons": [], "estimated": False}
    found.sort(key=lambda f: (-f[0], f[3]))
    top = found[0][0]
    reasons = [{"type": t, "label": str(labels.get(t, t)), "level": lv, "sources": src, "estimated": est}
               for lv, t, src, est in found[:3]]
    return {"level": top, "level_name": names.get(top, str(top)), "reasons": reasons,
            "estimated": bool(found[0][3])}


def explain(items: list[InfoItem], elements: Iterable[Element], cfg: dict[str, Any]) -> dict[str, Any]:
    """{location: {confirmed, with_inferred}, identity: {confirmed, with_inferred}}."""
    by_id = {e.id: e for e in elements}
    return {"location": {v: location_explain(items, by_id, cfg, v == "with_inferred") for v in VERSIONS},
            "identity": {v: identity_explain(items, by_id, cfg, v == "with_inferred") for v in VERSIONS}}


def explain_excluding(elements: list[Element], cfg: dict[str, Any], exclude_ids: set[int]) -> dict[str, Any]:
    """일부 요소를 뺀 설명 (처리 후 예상: keep이 아닌 요소를 뺌 / 재분석 결과의 새로 발견 제외)."""
    from pg.info import build_info_items
    items, _ = build_info_items(elements, cfg, exclude_ids=exclude_ids)
    return explain(items, [e for e in elements if e.id not in exclude_ids], cfg)


def explain_after_actions(elements: list[Element], cfg: dict[str, Any]) -> dict[str, Any]:
    """score.rescore와 같은 규칙: keep·review가 아닌 요소는 지워진 것으로 본다."""
    removed = {e.id for e in elements if e.action not in ("keep", "review")}
    return explain_excluding(elements, cfg, removed)


# ---------------- 표시 문장 ----------------

def radius_text(r: Optional[float]) -> str:
    if r is None:
        return "?"
    if r >= 1000:
        km = r / 1000
        return f"{km:.0f}km" if km >= 10 else f"{km:.1f}km".replace(".0km", "km")
    return f"{int(round(r / 10.0) * 10) if r >= 30 else int(round(r))}m"


def location_text(loc: dict[str, Any]) -> str:
    if not loc or loc.get("radius_m") is None:
        return f"위치: {(loc or {}).get('level_name') or '알 수 없음'}"
    return f"위치: 반경 약 {radius_text(loc['radius_m'])} ({loc['level_name']} 수준)"


def identity_text(ide: dict[str, Any]) -> str:
    if not ide:
        return "신원: ?"
    return f"신원: {ide['level']}단계 {ide['level_name']}"


def summary_line(ex: Optional[dict[str, Any]]) -> str:
    """'위치: 반경 약 30m (건물 수준) · 신원: 3단계 특정 가능' (확정 기준). 추정을 넣으면 달라질 때 괄호로 덧붙임."""
    if not ex:
        return ""
    lc, li = ex["location"]["confirmed"], ex["location"]["with_inferred"]
    ic, ii = ex["identity"]["confirmed"], ex["identity"]["with_inferred"]
    loc = location_text(lc)
    if li.get("radius_m") != lc.get("radius_m"):
        loc += f" [추정 포함 {radius_text(li.get('radius_m')) if li.get('radius_m') is not None else '없음'}]"
    ide = identity_text(ic)
    if ii.get("level") != ic.get("level"):
        ide += f" [추정 포함 {ii['level']}단계]"
    return f"{loc} · {ide}"


def change_line(before: Optional[dict[str, Any]], after: Optional[dict[str, Any]], label: str = "처리 후") -> str:
    """'위치 반경 약 30m(건물) → 도시 수준 · 신원 3단계 → 0단계' (확정 기준)."""
    if not before or not after:
        return ""

    def loc(x):
        lx = x["location"]["confirmed"]
        return (f"반경 약 {radius_text(lx['radius_m'])}({lx['level_name']})" if lx.get("radius_m") is not None
                else lx["level_name"])
    ib, ia = before["identity"]["confirmed"], after["identity"]["confirmed"]
    return (f"위치 {loc(before)} → {label} {loc(after)} · 신원 {ib['level']}단계 {ib['level_name']} → "
            f"{ia['level']}단계 {ia['level_name']}")


def reason_lines(ex: Optional[dict[str, Any]], version: str = "confirmed") -> list[str]:
    """이유 목록 (정보 종류만): '위치 · 정확한 주소 20m (#3)'."""
    if not ex:
        return []
    out = []
    for r in ex["location"][version]["reasons"]:
        src = ", ".join(f"#{s}" for s in r.get("sources", []))
        out.append(f"위치 · {r['label']} {radius_text(r['radius_m'])}{' (추정)' if r['estimated'] else ''} ({src})")
    for r in ex["identity"][version]["reasons"]:
        src = ", ".join(f"#{s}" for s in r.get("sources", []))
        out.append(f"신원 · {r['label']} → {r['level']}단계{' (추정)' if r['estimated'] else ''} ({src})")
    return out
