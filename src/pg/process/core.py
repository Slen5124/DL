"""3단계 핵심: 이미지 + 요소 + 처리 선택 → 처리된 이미지 + 요소별 기록 (4단계 Gradio에서도 이 함수를 쓴다).

run_with_qa(original, elements, actions, scale, cfg, engines)
  - original: 원본 해상도 RGB (H,W,3) uint8, elements: 2단계 요소(작업 사본 좌표), scale: 작업/원본 비율
  - 요소마다 '재시도 사다리'의 현재 단계로 처리 → 합성 → 사진 전체 재분석 → 다시 잡힌 요소만 다음 단계로
  - 재시도 사다리 (각 단계에서 후보가 영역 OCR 검사에 모두 탈락하면 바로 다음 단계로)
      replace: 시드 묶음 1 → 시드 묶음 2 → (마스크 넓혀서) LaMa 지우기 → 블러
      erase:   지우기 → 넓혀서 지우기 → 더 넓혀서 지우기 → 블러
      blur:    블러 → 강도 2배
      fake_qr: 가짜 QR → 블러 (꼭짓점을 못 찾으면 바로 블러)
  - 재분석은 최대 qa.max_attempts 번. 그래도 다시 잡히는 요소는 블러로 바꾸고 마지막으로 한 번 더 재분석해 최종 점수.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from pg.process.masks import Box, Patch, composite, mask_box, original_mask, scaled_element
from pg.process.ops import (CornerFinder, EraseEngine, QrMaker, ReplaceEngine, batch_seeds, blur_patch,
                            erase_patch, fake_qr_patch, find_qr_corners, make_erase_engine, make_qr_image,
                            make_replace_engine, replace_candidates)
from pg.process.qa import OcrEngine, check_patches, choose_candidate, recaptured, seam_score
from pg.schema import Analysis, Element

VALID_ACTIONS = {"keep", "blur", "erase", "replace", "fake_qr"}
LADDERS: dict[str, list[tuple[str, float]]] = {
    "replace": [("replace", 0), ("replace", 1), ("erase", 1), ("blur", 1.0)],
    "erase": [("erase", 0), ("erase", 1), ("erase", 2), ("blur", 1.0)],
    "blur": [("blur", 1.0), ("blur", 2.0)],
    "fake_qr": [("fake_qr", 0), ("blur", 1.0)],
}
METHOD_ORDER = {"blur": 0, "fake_qr": 0, "erase": 1, "replace": 2}   # 겹치면 나중 처리가 위에

# (처리된 원본 RGB, 작업 폴더) → (재분석 Analysis, 재분석 작업 사본 scale)
Reanalyzer = Callable[[np.ndarray, Path], tuple[Analysis, float]]


def _qa(cfg: dict[str, Any]) -> dict[str, Any]:
    return ((cfg.get("process", {}) or {}).get("qa", {}) or {})


# ---------------- 엔진 묶음 ----------------

@dataclass
class Engines:
    erase: Optional[EraseEngine] = None
    replace: Optional[ReplaceEngine] = None
    ocr: Optional[OcrEngine] = None              # None이면 후보 영역 OCR 검사 생략
    reanalyze: Optional[Reanalyzer] = None       # None이면 사진 전체 재분석 생략
    corners: CornerFinder = find_qr_corners
    qr_image: QrMaker = make_qr_image
    erase_status: str = ""


def default_reanalyzer(cfg: dict[str, Any]) -> Reanalyzer:
    """처리된 사진을 2단계 전체(탐지·OCR·CLIP…)로 다시 분석. 모델은 2단계와 같은 캐시를 쓴다."""
    from pg.pipeline import build_stages, run_stages
    from pg.preprocess import prepare_input
    from pg.score import analyze
    stages: list = []

    def run(img: np.ndarray, workdir: Path) -> tuple[Analysis, float]:
        workdir.mkdir(parents=True, exist_ok=True)
        src = workdir / "processed.jpg"
        Image.fromarray(img).save(src, quality=95)
        pre = cfg.get("preprocess", {}) or {}
        prep = prepare_input(src, workdir, stem="reeval", max_side=pre.get("work_max_side", 2048),
                             quality=pre.get("jpeg_quality", 95))
        if not stages:
            stages.extend(build_stages(cfg))
        sr = run_stages(prep.work_path, stages, cfg)
        return analyze(sr.elements, cfg, "reeval"), prep.scale
    return run


def default_engines(cfg: dict[str, Any]) -> Engines:
    """실제 엔진. 모델은 처음 쓸 때 로드된다."""
    from pg.models import paddle_ocr_batch
    erase, status = make_erase_engine(cfg)
    ocr_cfg = cfg.get("ocr", {}) or {}
    reanalyze = default_reanalyzer(cfg) if _qa(cfg).get("reanalyze", True) else None
    return Engines(erase=erase, replace=make_replace_engine(cfg), ocr=lambda crops: paddle_ocr_batch(crops, ocr_cfg),
                   reanalyze=reanalyze, erase_status=status)


# ---------------- 처리 선택 ----------------

def resolve_actions(elements: list[Element], overrides: dict, cfg: dict[str, Any]) -> tuple[dict[int, str], dict[int, str]]:
    """요소별 처리: 기본은 2단계 추천(action), overrides(actions.json)가 덮어씀.
    허용되지 않는 처리는 그 클래스 기본 처리로, review는 keep으로. (처리, 메모)"""
    allowed = (cfg.get("actions", {}) or {}).get("allowed", {}) or {}
    default = (cfg.get("actions", {}) or {}).get("default", {}) or {}
    ov = {int(k): str(v) for k, v in (overrides or {}).items()}
    actions, notes = {}, {}
    for e in elements:
        req = ov.get(e.id, e.action or "keep")
        act = req
        if req == "review":
            act, notes[e.id] = "keep", "확인 필요(review) → 유지"
        elif req not in VALID_ACTIONS or (allowed.get(e.cls) and req not in allowed[e.cls]):
            act = default.get(e.cls, "blur")
            notes[e.id] = f"'{req}'는 {e.cls}에 허용되지 않음 → 기본 처리 '{act}'"
        actions[e.id] = act
    return actions, notes


# ---------------- 요소 상태 ----------------

@dataclass
class ElementState:
    e: Element
    requested: str
    action: str
    note: str = ""
    step: int = 0
    patch: Optional[Patch] = None
    box: Optional[Box] = None                 # 현재 처리한 마스크 상자 (원본 좌표)
    crop_size: list[int] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    residual: bool = False                    # 끝까지 다시 잡힘

    @property
    def ladder(self) -> list[tuple[str, float]]:
        return LADDERS[self.action]

    @property
    def method(self) -> str:
        return self.ladder[min(self.step, len(self.ladder) - 1)][0]

    def record(self) -> dict[str, Any]:
        return {"id": self.e.id, "class": self.e.cls, "requested": self.requested, "action": self.action,
                "applied": self.method if self.patch is not None else "none", "attempts": len(self.steps),
                "steps": self.steps, "crop_size": self.crop_size, "residual": self.residual, "note": self.note}


def _save_candidates(cand_dir: Optional[Path], st: ElementState, cands, chosen: Optional[int]) -> None:
    if cand_dir is None:
        return
    cand_dir.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(cands):
        tag = "chosen" if i == chosen else ("black" if c.black else "cand")
        Image.fromarray(c.preview).save(cand_dir / f"{st.e.id:02d}_{st.e.cls}_s{c.seed}_{tag}.jpg", quality=90)


def compute_step(st: ElementState, img: np.ndarray, scale: float, cfg: dict[str, Any], eng: Engines,
                 cand_dir: Optional[Path]) -> Optional[Patch]:
    """현재 단계 하나를 실행. 실패(후보 전부 탈락 등)면 None과 사유를 기록."""
    method, param = st.ladder[st.step]
    H, W = img.shape[:2]
    step_dilate = int(_qa(cfg).get("dilate_step", 8))
    extra = int(param) * step_dilate if method == "erase" else 0
    m, _ = original_mask(st.e, (W, H), scale, cfg, extra=extra)
    log: dict[str, Any] = {"step": st.step + 1, "method": method}
    if method == "erase":
        log["dilate_extra"] = extra
    if method == "blur":
        log["strength"] = param
    st.box = mask_box(m)
    patch: Optional[Patch] = None
    reason = ""

    if st.box is None:
        reason = "마스크가 비어 있음"
    elif method == "blur":
        patch = blur_patch(img, m, cfg, float(param))
    elif method == "erase":
        patch, st.crop_size = erase_patch(img, m, eng.erase, cfg)
        if patch is not None and eng.ocr is not None:
            chk = check_patches(img, m, [patch], eng.ocr, cfg)[0]
            if chk.fail:
                reason = f"영역 OCR에 글자 남음: {', '.join(chk.texts)[:60]}"
                patch = None
    elif method == "replace":
        seeds = batch_seeds(cfg, int(param))
        log["seeds"] = seeds
        cands, st.crop_size = replace_candidates(img, m, st.e.cls, eng.replace, cfg, seeds)
        checks = (check_patches(img, m, [c.patch for c in cands], eng.ocr, cfg) if eng.ocr is not None
                  else [None] * len(cands))
        from pg.process.qa import RegionCheck
        scored = [(c, chk or RegionCheck(False), seam_score(img, m, c.patch), c.black)
                  for c, chk in zip(cands, checks)]
        chosen = choose_candidate(scored)
        log["candidates"] = [{"seed": c.seed, "black": c.black, "ocr_fail": chk.fail,
                              "residual": round(chk.residual, 3), "seam": round(seam, 2)}
                             for c, chk, seam, _ in scored]
        _save_candidates(cand_dir, st, cands, chosen)
        if chosen is None:
            n_black = sum(1 for *_, b in scored if b)
            reason = "후보 전부 탈락" + (f" (검은 이미지 {n_black})" if n_black else " (영역 OCR에 글자 남음)")
        else:
            patch = cands[chosen].patch
            log["chosen_seed"] = cands[chosen].seed
    elif method == "fake_qr":
        box = tuple(int(round(v)) for v in scaled_element(st.e, scale).bbox)
        patch, why = fake_qr_patch(img, box, cfg, eng.corners, eng.qr_image)
        if patch is None:
            reason = why

    if st.crop_size:
        log["crop_size"] = list(st.crop_size)
    log["result"] = "ok" if patch is not None else "fail"
    if reason:
        log["reason"] = reason
    st.steps.append(log)
    return patch


def ensure_patch(st: ElementState, img: np.ndarray, scale: float, cfg: dict[str, Any], eng: Engines,
                 cand_dir: Optional[Path]) -> None:
    """현재 단계부터 처리해서 Patch가 나올 때까지 사다리를 내려간다."""
    while st.patch is None and st.step < len(st.ladder):
        st.patch = compute_step(st, img, scale, cfg, eng, cand_dir)
        if st.patch is None:
            st.step += 1
    if st.patch is None:
        st.step = len(st.ladder) - 1
        st.residual = True


def compose(original: np.ndarray, states: list[ElementState]) -> np.ndarray:
    out = original
    for st in sorted(states, key=lambda s: METHOD_ORDER.get(s.method, 0)):
        if st.patch is not None:
            out = composite(out, st.patch)
    return out


# ---------------- 전체 ----------------

@dataclass
class ProcessResult:
    image: np.ndarray
    records: list[dict]
    rounds: int = 0
    after: Optional[Analysis] = None
    warnings: list[str] = field(default_factory=list)


def run_with_qa(original: np.ndarray, elements: list[Element], actions: dict[int, str], scale: float,
                cfg: dict[str, Any], engines: Engines, notes: Optional[dict[int, str]] = None,
                cand_dir: Optional[Path] = None, workdir: Optional[Path] = None,
                requested: Optional[dict[int, str]] = None) -> ProcessResult:
    """actions: resolve_actions로 정리된 요소별 처리, requested: 사용자가 요청한 원래 값(기록용)."""
    notes, requested = notes or {}, requested or {}
    states = [ElementState(e, requested.get(e.id, actions.get(e.id, "keep")), actions.get(e.id, "keep"),
                           notes.get(e.id, ""))
              for e in elements if actions.get(e.id, "keep") != "keep" and (e.bbox or e.text_polygons)]
    max_rounds = int(_qa(cfg).get("max_attempts", 3))
    workdir = workdir or Path(".")
    rounds, after = 0, None

    while True:
        for st in states:
            ensure_patch(st, original, scale, cfg, engines, cand_dir)
        img = compose(original, states)
        if engines.reanalyze is None or not states:
            if engines.reanalyze is not None:
                rounds += 1
                after, _ = engines.reanalyze(img, workdir / f"round{rounds}")
            break
        rounds += 1
        after, new_scale = engines.reanalyze(img, workdir / f"round{rounds}")
        boxes = {st.e.id: st.box for st in states if st.box is not None and st.patch is not None}
        hit = recaptured(boxes, after.elements, new_scale, cfg)
        for st in states:
            if st.steps:
                st.steps[-1]["reanalysis"] = ("다시 잡힘: " + ", ".join(hit[st.e.id])) if st.e.id in hit else "통과"
        if not hit:
            break
        if rounds >= max_rounds:
            changed = False
            for st in states:
                if st.e.id not in hit:
                    continue
                last = len(st.ladder) - 1
                if st.step < last:                    # 시도 횟수 초과 → 마지막 단계(블러)로
                    st.step, st.patch = last, None
                    st.note = (st.note + "; " if st.note else "") + f"재분석 {rounds}회 후에도 다시 잡힘 → 블러로 대체"
                    changed = True
                else:
                    st.residual = True
            if changed:
                for st in states:
                    ensure_patch(st, original, scale, cfg, engines, cand_dir)
                img = compose(original, states)
                rounds += 1
                after, _ = engines.reanalyze(img, workdir / f"round{rounds}")
            break
        for st in states:                             # 다시 잡힌 요소만 다음 단계로
            if st.e.id in hit:
                if st.step < len(st.ladder) - 1:
                    st.step, st.patch = st.step + 1, None
                else:
                    st.residual = True

    return ProcessResult(img, [st.record() for st in states], rounds, after)
