"""3단계 핵심: 이미지 + 요소 + 처리 선택 → 처리된 이미지 + 요소별 기록 (4단계 Gradio에서도 이 함수를 쓴다).

run_with_qa(original, elements, actions, scale, cfg, engines)
  - original: 원본 해상도 RGB (H,W,3) uint8, elements: 2단계 요소(작업 사본 좌표), scale: 작업/원본 비율
  - 요소마다 '재시도 사다리'의 현재 단계로 처리 → 합성 → 사진 전체 재분석 → 다시 잡힌 요소만 다음 단계로
  - 재시도 사다리 (각 단계에서 후보가 가짜 글자 검사·영역 OCR 검사에 모두 탈락하면 바로 다음 단계로)
      블러는 기본 처리가 아니다: 사다리 맨 끝의 마지막 안전장치와 사용자가 직접 고른 경우에만.
      replace: 시드 묶음 1 → 시드 묶음 2 → (마스크 넓혀서) LaMa → 더 넓혀서 LaMa → 블러   (마스크 = 상자 전체)
      replace(얼굴): 시드 묶음 1 → 시드 묶음 2 → 더 넓게 잘라 시드 묶음 1 → 블러   (얼굴은 LaMa를 쓰지 않음)
               작은 얼굴은 faces.context_by_size만큼 넉넉히 잘라 생성 크기로 키운 뒤 다시 줄여 붙임
      erase:   지우기 → 넓혀서 지우기 → 더 넓혀서 지우기 → SD 교체 → 블러   (판은 통째로, 문서는 민감한 줄)
      blur:    블러 → 강도 2배 (사용자가 고른 경우)
      fake_qr: 가짜 QR → LaMa 지우기 → 블러 (꼭짓점을 못 찾으면 바로 다음 단계)
    단계별 사유는 기록(steps, path)에, 블러로 대체된 요소는 blur_fallback=True (report·run_log의 '블러 대체' 수)
  - 재분석은 최대 qa.max_attempts 번. 그래도 다시 잡히는 요소는 블러로 바꾸고 마지막으로 한 번 더 재분석해 최종 점수.
  - 재분석에서 처리한 곳·원래 요소와 겹치지 않는 새 요소(확정·추정)는 '새로 발견'으로 기록만 (처리 안 함).
    점수는 두 가지: after(전부), after_known(새로 발견 제외)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from pg.process.masks import Box, Patch, composite, mask_box, original_mask, patch_extent, scaled_element
from pg.process.ops import (CornerFinder, EraseEngine, QrMaker, ReplaceEngine, batch_seeds, blur_patch,
                            erase_patch, fake_qr_patch, find_qr_corners, make_erase_engine, make_qr_image,
                            make_replace_engine, replace_candidates)
from pg.process.qa import (OcrEngine, TextDetEngine, check_fake_text, check_patches, choose_candidate,
                           find_new, recaptured, seam_score)
from pg.schema import Analysis, Element

VALID_ACTIONS = {"keep", "blur", "erase", "erase_text", "replace", "fake_qr"}
# (처리, 값, 넓게 자르기 배율). 값: replace = 시드 묶음 번호, erase = 마스크 넓히기 횟수(qa.dilate_step), blur = 강도.
# 넓게 자르기 배율 -1 = config faces.wide_context_mult
LADDERS: dict[str, list[tuple[str, float, float]]] = {
    "replace": [("replace", 0, 1.0), ("replace", 1, 1.0), ("erase", 1, 1.0), ("erase", 2, 1.0), ("blur", 1.0, 1.0)],
    "erase": [("erase", 0, 1.0), ("erase", 1, 1.0), ("erase", 2, 1.0), ("replace", 0, 1.0), ("blur", 1.0, 1.0)],
    "blur": [("blur", 1.0, 1.0), ("blur", 2.0, 1.0)],
    "fake_qr": [("fake_qr", 0, 1.0), ("erase", 1, 1.0), ("blur", 1.0, 1.0)],
    "replace_face": [("replace", 0, 1.0), ("replace", 1, 1.0), ("replace", 0, -1.0), ("blur", 1.0, 1.0)],
    # 간판 (LoRA 없음, 기본 erase_text): 글자만 지우기 → 넓혀서 → 윤곽 안 SD 시드1 → 시드2 → 윤곽 안 LaMa → 블러
    "erase_text": [("erase_text", 0, 1.0), ("erase_text", 1, 1.0), ("replace", 0, 1.0), ("replace", 1, 1.0),
                   ("erase", 0, 1.0), ("blur", 1.0, 1.0)],
    # 간판 (LoRA 켜짐, 기본 replace): 윤곽 안 SD 시드1 → 시드2 → 글자만 지우기 → 넓혀서 → 윤곽 안 LaMa → 블러
    "replace_sign_lora": [("replace", 0, 1.0), ("replace", 1, 1.0), ("erase_text", 0, 1.0), ("erase_text", 1, 1.0),
                          ("erase", 0, 1.0), ("blur", 1.0, 1.0)],
}
METHOD_ORDER = {"blur": 0, "fake_qr": 0, "erase": 1, "erase_text": 1, "replace": 2}   # 겹치면 나중 처리가 위에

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
    text_det: Optional[TextDetEngine] = None      # None이면 가짜 글자 검사 생략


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
        from pg.segment import resolve_masks
        resolve_masks(sr.elements, prep.work_path.parent)        # 윤곽 파일을 찾을 수 있게 절대 경로로
        with Image.open(prep.work_path) as im:
            size = im.size
        return analyze(sr.elements, cfg, "reeval", scale=prep.scale, image_size=size), prep.scale
    return run


def default_engines(cfg: dict[str, Any]) -> Engines:
    """실제 엔진. 모델은 처음 쓸 때 로드된다."""
    from pg.models import paddle_ocr_batch, text_det_batch
    erase, status = make_erase_engine(cfg)
    ocr_cfg = cfg.get("ocr", {}) or {}
    reanalyze = default_reanalyzer(cfg) if _qa(cfg).get("reanalyze", True) else None
    fake = (_qa(cfg).get("fake_text", {}) or {}).get("enabled", True)
    return Engines(erase=erase, replace=make_replace_engine(cfg), ocr=lambda crops: paddle_ocr_batch(crops, ocr_cfg),
                   reanalyze=reanalyze, erase_status=status,
                   text_det=(lambda imgs: text_det_batch(imgs, ocr_cfg)) if fake else None)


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
            act = default.get(e.cls, "keep")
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
    prompt: Optional[str] = None              # 교체 프롬프트 덮어쓰기 (4단계 직접 고른 영역)
    sign_lora: bool = False                   # 간판 + LoRA 켜짐 → 교체 사다리가 replace_sign_lora

    @property
    def ladder(self) -> list[tuple[str, float, float]]:
        if self.action == "replace" and self.e.cls == "face":
            return LADDERS["replace_face"]
        if self.action == "replace" and self.sign_lora:
            return LADDERS["replace_sign_lora"]
        return LADDERS[self.action]

    @property
    def region(self) -> Optional[str]:
        """이번 단계의 마스크 영역. 글자만 지우기 단계 = 글자 다각형("text"), 전체 교체·간판 사다리의 나머지 단계 =
        전체("whole": SAM 윤곽, 없으면 상자). 얼굴은 타원 그대로. 그 외(판 지우기, 문서 민감한 줄)는 요소 규칙."""
        if self.method == "erase_text":
            return "text"
        if self.action in ("replace", "erase_text") and self.e.cls != "face":
            return "whole"
        return None

    @property
    def method(self) -> str:
        return self.ladder[min(self.step, len(self.ladder) - 1)][0]

    def record(self) -> dict[str, Any]:
        return {"id": self.e.id, "class": self.e.cls, "tier": self.e.risk_tier, "source": self.e.source,
                "requested": self.requested, "action": self.action,
                "applied": self.method if self.patch is not None else "none", "attempts": len(self.steps),
                "steps": self.steps, "crop_size": self.crop_size, "residual": self.residual, "note": self.note,
                # 바뀐 곳 (원본 좌표) = 조각이 실제로 바꾼 범위 (마스크 상자 + 부드러운 가장자리). 비교 그림 테두리·확대용
                "box": list(patch_extent(self.patch) or self.box) if self.box is not None and self.patch is not None
                else None,
                "mask_box": list(self.box) if self.box is not None and self.patch is not None else None,
                "prompt": self.prompt,
                # 블러로 대체됨 (사용자가 블러를 고른 경우는 아님) — 품질 지표
                "blur_fallback": self.patch is not None and self.method == "blur" and self.action != "blur",
                "path": [f"{s['step']} {s['method']}: {s.get('reason') or s.get('reanalysis') or s['result']}"
                         for s in self.steps]}


def _save_candidates(cand_dir: Optional[Path], st: ElementState, cands, chosen: Optional[int]) -> None:
    if cand_dir is None:
        return
    cand_dir.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(cands):
        tag = "chosen" if i == chosen else ("black" if c.black else "cand")
        Image.fromarray(c.preview).save(cand_dir / f"{st.e.id:02d}_{st.e.cls}_s{c.seed}_{tag}.jpg", quality=90)


def flat_rejected_count(records: list[dict[str, Any]]) -> int:
    """단색 후보(생성 실패)로 탈락한 SD 후보 수 (모든 요소·모든 단계 합)."""
    return sum(int(s.get("flat_rejected", 0)) for r in records for s in (r.get("steps") or []))


def blur_fallback_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """블러로 대체된 요소 (품질 지표). 사용자가 블러를 고른 요소는 세지 않는다.
    {"count", "processed"(처리한 요소 수), "elements": [{id, class, requested, path}]}"""
    done = [r for r in records if r.get("applied") not in (None, "none")]
    fb = [r for r in records if r.get("blur_fallback")]
    return {"count": len(fb), "processed": len(done),
            "elements": [{"id": r["id"], "class": r["class"], "requested": r.get("requested"),
                          "path": r.get("path", [])} for r in fb]}


def face_context(short_px: float, cfg: dict[str, Any]) -> float:
    """얼굴 교체 때 잘라낼 여유 (얼굴 크기 대비, 한쪽). 원본 짧은 변이 작을수록 넉넉히 (머리·어깨·배경까지 넣어
    생성 크기로 키웠을 때 얼굴이 충분히 크고 주변과 어울리게). faces.context_by_size: [[짧은 변 상한 px, 여유], ...]"""
    table = sorted((cfg.get("faces", {}) or {}).get("context_by_size") or [[48, 1.5], [96, 1.0], [100000, 0.6]],
                   key=lambda t: t[0])
    for upper, ctx in table:
        if short_px < float(upper):
            return float(ctx)
    return float(table[-1][1])


def replace_context(cls: str, box: Optional[Box], cfg: dict[str, Any], wide: float = 1.0) -> float:
    """SD 교체 때 마스크 주변 여유. 얼굴은 크기별(face_context), 나머지는 process.replace.context.
    wide: 재시도 '더 넓게 잘라 다시' 배율 (-1 = faces.wide_context_mult)."""
    if wide < 0:
        wide = float((cfg.get("faces", {}) or {}).get("wide_context_mult", 1.6))
    if cls == "face" and box is not None:
        base = face_context(min(box[2] - box[0], box[3] - box[1]), cfg)
    else:
        base = float(((cfg.get("process", {}) or {}).get("replace", {}) or {}).get("context", 0.5))
    return base * wide


def compute_step(st: ElementState, img: np.ndarray, scale: float, cfg: dict[str, Any], eng: Engines,
                 cand_dir: Optional[Path]) -> Optional[Patch]:
    """현재 단계 하나를 실행. 실패(후보 전부 탈락 등)면 None과 사유를 기록."""
    method, param, wide = st.ladder[st.step]
    H, W = img.shape[:2]
    step_dilate = int(_qa(cfg).get("dilate_step", 8))
    extra = int(param) * step_dilate if method in ("erase", "erase_text") else 0
    m, mtype = original_mask(st.e, (W, H), scale, cfg, extra=extra, region=st.region)
    log: dict[str, Any] = {"step": st.step + 1, "method": method, "mask": mtype}
    if method in ("erase", "erase_text"):
        log["dilate_extra"] = extra
    if method == "blur":
        log["strength"] = param
    st.box = mask_box(m)
    patch: Optional[Patch] = None
    reason = ""

    if st.box is None:
        reason = "마스크가 비어 있음"
    elif method in ("erase", "erase_text") and eng.erase is None:
        reason = "지우기 엔진 없음"
    elif method == "replace" and eng.replace is None:
        reason = "교체 엔진 없음"
    elif method == "blur":
        patch = blur_patch(img, m, cfg, float(param))
    elif method in ("erase", "erase_text"):
        patch, st.crop_size = erase_patch(img, m, eng.erase, cfg)
        if patch is not None and eng.ocr is not None:
            chk = check_patches(img, m, [patch], eng.ocr, cfg)[0]
            if chk.fail:
                reason = f"영역 OCR에 글자 남음: {', '.join(chk.texts)[:60]}"
                patch = None
    elif method == "replace":
        seeds = batch_seeds(cfg, int(param))
        log["seeds"] = seeds
        ctx = replace_context(st.e.cls, st.box, cfg, wide)
        log["context"] = round(ctx, 3)
        cands, st.crop_size = replace_candidates(img, m, st.e.cls, eng.replace, cfg, seeds, prompt=st.prompt,
                                                 context=ctx)
        from pg.process.qa import FakeTextCheck, RegionCheck
        # 단색 후보(생성 실패·안전 필터 검은 그림)는 가짜 글자·영역 OCR 검사 전에 탈락 (검사 대상에서 뺌)
        n_flat = sum(1 for c in cands if c.flat)
        if n_flat:
            log["flat_rejected"] = n_flat
        live = [i for i, c in enumerate(cands) if not c.black]
        patches = [cands[i].patch for i in live]
        fakes = [FakeTextCheck(False)] * len(cands)
        checks: list = [None] * len(cands)
        if eng.text_det is not None and live:
            try:
                for i, fk in zip(live, check_fake_text(img, m, patches, eng.text_det, cfg)):
                    fakes[i] = fk
            except Exception as ex:           # 글자 위치 찾기 실패 → 검사 없이 진행 (영역 OCR 검사는 그대로)
                log["fake_text_error"] = " ".join(f"{type(ex).__name__}: {ex}".split())[:200]
        if eng.ocr is not None and live:
            for i, chk in zip(live, check_patches(img, m, patches, eng.ocr, cfg)):
                checks[i] = chk
        scored = []
        for c, chk, fk in zip(cands, checks, fakes):
            chk = chk or RegionCheck(False)
            merged = RegionCheck(chk.fail or fk.fail, chk.residual, chk.texts)
            scored.append((c, merged, seam_score(img, m, c.patch), c.black))
        chosen = choose_candidate(scored)
        log["candidates"] = [{"seed": c.seed, "black": c.black, "flat": c.flat, "ocr_fail": chk.fail, "fake_text": fk.fail,
                              "fake_area": round(fk.area_sum, 4), "residual": round(chk.residual, 3),
                              "seam": round(seam, 2)}
                             for (c, _, seam, _), chk, fk in zip(scored, [x or RegionCheck(False) for x in checks], fakes)]
        _save_candidates(cand_dir, st, cands, chosen)
        if chosen is None:
            n_black = sum(1 for c in cands if c.black)          # 안전 필터·단색 합계 (예전과 같은 뜻)
            n_fake = sum(1 for fk in fakes if fk.fail)
            why = []
            if n_flat:
                why.append(f"단색 후보(생성 실패) {n_flat}")
            if n_black:
                why.append(f"검은 이미지 {n_black}")
            if n_fake:
                why.append(f"가짜 글자 {n_fake}")
            reason = "후보 전부 탈락 (" + (", ".join(why) or "영역 OCR에 글자 남음") + ")"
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
    new_found: list[dict] = field(default_factory=list)       # 재분석에서 새로 발견 (기록만)
    after_known: Optional[dict[str, float]] = None             # 새로 발견을 뺀 처리 후 점수
    after_scale: Optional[float] = None                         # 재분석 작업 사본 비율 (after 좌표 기준, 4단계 이어서 처리용)
    # 사람이 읽는 설명 (pg.explain): 처리 전 / 예상(처리한 요소를 뺌) / 실제 처리 후(재분석) / 처리 후 새로 발견 제외
    explain_before: Optional[dict] = None
    explain_expected: Optional[dict] = None
    explain_after: Optional[dict] = None
    explain_after_known: Optional[dict] = None


def run_with_qa(original: np.ndarray, elements: list[Element], actions: dict[int, str], scale: float,
                cfg: dict[str, Any], engines: Engines, notes: Optional[dict[int, str]] = None,
                cand_dir: Optional[Path] = None, workdir: Optional[Path] = None,
                requested: Optional[dict[int, str]] = None,
                prompts: Optional[dict[int, str]] = None) -> ProcessResult:
    """actions: resolve_actions로 정리된 요소별 처리, requested: 사용자가 요청한 원래 값(기록용),
    prompts: 요소 id → 교체 프롬프트 (없으면 config 클래스별 프롬프트)."""
    prompts = prompts or {}
    notes, requested = notes or {}, requested or {}
    states = []
    lora = bool((cfg.get("switches", {}) or {}).get("use_lora", False))
    sign_cls = set((((cfg.get("actions", {}) or {}).get("sign_default", {}) or {}).get("classes")) or [])
    for e in elements:
        act = actions.get(e.id, "keep")
        if act == "keep" or not (e.bbox or e.text_polygons):
            continue
        note = notes.get(e.id, "")
        states.append(ElementState(e, requested.get(e.id, act), act, note, prompt=prompts.get(e.id) or None,
                                   sign_lora=lora and e.cls in sign_cls))
    max_rounds = int(_qa(cfg).get("max_attempts", 3))
    last_scale = [scale]

    def reeval(im: np.ndarray, r: int) -> tuple[Analysis, float]:
        a, sc = engines.reanalyze(im, (workdir or Path(".")) / f"round{r}")
        last_scale[0] = sc
        return a, sc
    workdir = workdir or Path(".")
    rounds, after = 0, None

    while True:
        for st in states:
            ensure_patch(st, original, scale, cfg, engines, cand_dir)
        img = compose(original, states)
        if engines.reanalyze is None or not states:
            if engines.reanalyze is not None:
                rounds += 1
                after, _ = reeval(img, rounds)
            break
        rounds += 1
        after, new_scale = reeval(img, rounds)
        boxes = {st.e.id: st.box for st in states if st.box is not None and st.patch is not None}
        # 새 얼굴로 바꾼 자리에서 얼굴이 다시 잡히는 것은 의도한 결과
        skip = {st.e.id: {"face"} for st in states if st.e.cls == "face" and st.method == "replace"}
        hit = recaptured(boxes, after.elements, new_scale, cfg, skip=skip)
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
                after, _ = reeval(img, rounds)
            break
        for st in states:                             # 다시 잡힌 요소만 다음 단계로
            if st.e.id in hit:
                if st.step < len(st.ladder) - 1:
                    st.step, st.patch = st.step + 1, None
                else:
                    st.residual = True

    res = ProcessResult(img, [st.record() for st in states], rounds, after)
    from pg.explain import explain_excluding
    res.explain_before = explain_excluding(elements, cfg, set())
    res.explain_expected = explain_excluding(elements, cfg, {st.e.id for st in states})
    if after is not None:
        from pg.score import scores_excluding
        boxes = {st.e.id: st.box for st in states if st.box is not None}
        res.after_scale = last_scale[0]
        res.new_found = find_new(after.elements, last_scale[0], boxes, elements, scale, cfg)
        res.after_known = scores_excluding(after.elements, cfg, {n["id"] for n in res.new_found})
        res.explain_after = after.explain or explain_excluding(after.elements, cfg, set())
        res.explain_after_known = explain_excluding(after.elements, cfg, {n["id"] for n in res.new_found})
    return res
