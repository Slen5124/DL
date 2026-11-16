"""analyze 결과 폴더 요약: 사진마다 점수, 요소별 표(등급 포함), 근거, 제외 사유. <결과폴더>/summary.txt 로도 저장.

등급: [확정] 글자에서 정보가 읽힘 / [추정·확인] CLIP 동의 + 못 읽음(처리 제안, 확인 필요) / [약한] 처리 안 함
표시: (거울) 좌우로 뒤집어 읽음, (scan) 글자 위치 찾기로 찾은 후보, 민감 n = 문서에서 지울 민감한 줄 수

    python scripts/summarize.py outputs/smoke_1116_1500
    python scripts/summarize.py outputs/smoke_1116_1500 --full     # ocr_text 전부

결과 폴더만 읽는다 (모델·패키지 필요 없음).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _short(text: str, n: int | None = 30) -> str:
    """n=None이면 자르지 않음 (--full)."""
    t = " ".join((text or "").split())
    return t if n is None or len(t) <= n else t[:n] + "…"


def _agree(v) -> str:
    return "-" if v is None else ("O" if v else "X")


TIER_KO = {"confirmed": "[확정]", "inferred": "[추정·확인]", "weak": "[약한]", "": "[-]"}


def _reasons(rs: list[dict]) -> str:
    return ", ".join(f"{r['type']}({_short(str(r['value']), 20)}) p={r['p']}" for r in rs) or "-"


def summarize_photo(photo_dir: Path, full: bool = False) -> list[str]:
    n = None if full else 30
    a = json.loads((photo_dir / "analysis.json").read_text(encoding="utf-8"))
    sc = a["scores"]
    out = [f"== {photo_dir.name} ==  위치 {sc['location']['score']:.1f} [{sc['location']['band']}]"
           f"  신원 {sc['identity']['score']:.1f} [{sc['identity']['band']}]"]
    reclassified = (a.get("run", {}) or {}).get("reclassified", {}) or {}
    tiers = {}
    for e in a["elements"]:
        tiers[e.get("risk_tier", "")] = tiers.get(e.get("risk_tier", ""), 0) + 1
    out.append(f"  등급: 확정 {tiers.get('confirmed', 0)} / 추정·확인 {tiers.get('inferred', 0)} / 약한 {tiers.get('weak', 0)}")
    out.append(f"  {'#':>3} {'등급':<9} {'class':<16} {'det':>5} {'clip_label':<14} {'agree':<5} "
               f"{'위치':>5} {'신원':>5} {'처리':<7} ocr_text")
    for e in a["elements"]:
        c = e.get("contribution", {})
        rc = reclassified.get(str(e["id"]))
        cls = f"{rc[0]}→{e['class']}" if rc else e["class"]          # CLIP이 바꿨으면 원래→바뀐
        marks = []
        if e.get("ocr_mirrored"):
            marks.append("(거울)")
        if e.get("source") == "text_scan":
            marks.append("(scan)")
        n_sens = sum(1 for l in e.get("text_lines", []) or [] if l.get("sensitive"))
        if n_sens:
            marks.append(f"민감 {n_sens}")
        mark = (" ".join(marks) + " ") if marks else ""
        out.append(f"  {e['id']:>3} {TIER_KO.get(e.get('risk_tier', ''), '[-]'):<9} {cls:<16} {e.get('det_conf', 0):>5.2f} "
                   f"{e.get('clip_label') or '-':<14} "
                   f"{_agree(e.get('clip_agree')):<5} {c.get('location', 0):>5.1f} {c.get('identity', 0):>5.1f} "
                   f"{e.get('action', ''):<7} {mark}{_short(e.get('ocr_text', ''), n)}")
    out.append(f"  신원 근거: {_reasons(sc['identity'].get('top_reasons', []))}")
    out.append(f"  위치 근거: {_reasons(sc['location'].get('top_reasons', []))}")
    rej_path = photo_dir / "rejected.json"
    rej = json.loads(rej_path.read_text(encoding="utf-8")) if rej_path.exists() else []
    for r in rej:
        top3 = ", ".join(f"{k} {v}" for k, v in (r.get("clip_top3") or {}).items())
        out.append(f"  제외: #{r.get('id')} {r.get('class')} det {r.get('det_conf', 0):.2f} — {r.get('reason', '?')}"
                   f"{' (' + top3 + ')' if top3 else ''}{' 글자: ' + _short(r.get('ocr_text', ''), n) if r.get('ocr_text') else ''}")
    run = a.get("run", {})
    if run.get("notes"):
        out.append(f"  메모: {', '.join(run['notes'])}")
    if run.get("errors"):
        out.append(f"  오류: {'; '.join(run['errors'])}")
    return out


def summarize(result_dir: Path, full: bool = False) -> str:
    photos = sorted(p for p in Path(result_dir).iterdir() if p.is_dir() and (p / "analysis.json").exists())
    lines = [f"# {result_dir} (사진 {len(photos)}장)", ""]
    for p in photos:
        lines += summarize_photo(p, full) + [""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="analyze 결과 폴더 요약")
    ap.add_argument("result_dir")
    ap.add_argument("--full", action="store_true", help="ocr_text를 자르지 않고 전부 출력 (기본 30자)")
    args = ap.parse_args()
    d = Path(args.result_dir)
    text = summarize(d, args.full)
    print(text)
    (d / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(f"저장: {d / 'summary.txt'}")


if __name__ == "__main__":
    main()
