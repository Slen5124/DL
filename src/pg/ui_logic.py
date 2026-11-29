"""4단계 화면의 로직 (gradio 없이 동작 → 테스트 대상). 화면 구성은 pg.app.

세션 하나 = 사진 한 장. outputs/ui_sessions/<MMDD_HHMMSS>/ 아래에만 저장한다.
  photo/            2단계 결과 (메타데이터를 지운 photo_original.jpg, photo_work.jpg, analysis.json, overlay.png …)
  actions.json      화면에서 고른 처리 ({"1": "erase", …}, 3단계 CLI와 같은 형식). 선택을 바꿀 때마다 저장
  round1/ round2/   처리 결과 (safe.jpg 원본 해상도·메타데이터 없음, compare.png, reeval/)
올린 원본 파일(메타데이터 포함)은 세션 폴더에 복사하지 않는다. gradio가 받은 업로드 파일은
GRADIO_TEMP_DIR(outputs/ui_sessions/_gradio_tmp)에 있고, '세션 파일 지우기' 때 같이 지운다.

직접 고른 영역: 사용자가 사진 위에 그린 사각형 (source="manual", class="manual_region"). 처리는 새로 생성(기본)·
지우기·블러. 새로 생성 프롬프트는 영어 프리셋(config ui.manual_presets) 또는 영어 자유 입력, 한글이면 경고 후 기본값.
상자의 절반(ui.manual_cover) 이상이 직접 고른 영역 안에 든 기존 요소는 예상 점수에서 처리된 것으로 본다.

처리 단위(round): 처음에는 2단계 요소 전체. 처리 후 새로 발견 요소가 있으면 '처리된 사진'을 기준으로
그 요소들만 다음 round로 이어서 고르고 처리한다 (이미 처리한 곳은 다시 생성하지 않음).

화면에 나가는 문자열은 card_rows / reason_lines / result_lines 에서만 만든다. 기본값(show_text=False)에서는
OCR 원문과 정보 값(주소·전화·이름·text: 단서 값)을 넣지 않고 정보 종류만 쓴다.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import re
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
    "phone_partial": "전화번호 일부", "booking_ref": "예약번호", "waybill": "운송장 번호", "critical_id": "핵심 신분 정보",
    "card_masked": "가려진 카드번호", "affiliation": "소속", "face": "얼굴", "name_combo": "이름+연락처 조합",
}
TIER_LABELS = {"confirmed": "확정 위험", "inferred": "추정 위험 · 확인 필요", "weak": "약한 후보"}
ACTION_LABELS = {"keep": "유지", "erase": "지우기", "erase_text": "글자만 지우기", "replace": "교체(새로 생성)",
                 "blur": "블러", "fake_qr": "가짜 QR"}
SHAPE_LABELS = {"outline": "윤곽만", "box": "그린 네모 전체"}
PREVIEW_COLORS = {"replace": (40, 110, 255), "erase": (245, 140, 0), "erase_text": (245, 140, 0),
                  "blur": (150, 150, 150), "fake_qr": (20, 160, 80)}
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
    manual: list[Element] = field(default_factory=list)       # 직접 고른 영역 (작업 사본 좌표)
    manual_names: dict[int, str] = field(default_factory=dict)  # id → '직접 1'
    prompts: dict[int, str] = field(default_factory=dict)     # 직접 고른 영역의 프롬프트 입력 (영어)
    pending: Optional[tuple[float, float]] = None             # 두 번 클릭 그리기의 시작점 (작업 좌표)
    work_size: tuple[int, int] = (0, 0)
    manual_shape: dict[int, str] = field(default_factory=dict)        # 직접 영역: outline(윤곽만) | box(그린 네모 전체)
    manual_outline_note: dict[int, str] = field(default_factory=dict)  # 윤곽 결과 메모 (실패 사유)
    segmenter: Optional[Callable] = None                               # SAM (없으면 직접 영역은 네모 전체)

    def __hash__(self) -> int:
        """gradio는 State가 바뀌었는지를 해시로 본다 (dataclass 기본은 해시 불가 → id로 비교돼 제자리 수정이
        안 보임 → 카드가 다시 그려지지 않음). 화면 카드에 영향을 주는 내용으로 해시."""
        return hash((id(self), self.round, self.new_found_round, tuple(sorted(self.actions.items())),
                     tuple(m.id for m in self.manual), tuple(sorted(self.prompts.items())),
                     tuple(sorted(self.manual_shape.items()))))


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
                  now: Optional[datetime] = None, segmenter: Optional[Callable] = None) -> Session:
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
    from pg.segment import resolve_masks
    resolve_masks(els, d / "photo")                           # SAM 윤곽 파일(masks/*_outline.png)을 찾을 수 있게
    img = a.get("image", {}) or {}
    sess = Session(dir=d, started=started, work_path=d / "photo" / img.get("work_file", "photo_work.jpg"),
                   base_path=d / "photo" / img.get("original_file", "photo_original.jpg"),
                   scale=float(img.get("scale", 1.0)), elements=els, choices=_choices(els, cfg),
                   actions={e.id: (e.action if e.action != "review" else "keep") for e in els},
                   info=_info_map(a.get("info_items", [])), scores=a.get("scores", {}), upload_path=Path(upload),
                   segmenter=segmenter)
    sess.notes = [f"분석 {sum(s.get('timings', {}).values()):.1f}s", *s.get("errors", [])]
    sess.work_size = tuple(img.get("work_size") or _size(sess.work_path))
    save_actions(sess)
    return sess


def _size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


# ---------------- 직접 고른 영역 ----------------

def _ui(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("ui", {}) or {}


def _next_id(sess: Session) -> int:
    return max([e.id for e in sess.elements] + [e.id for e in sess.manual] + [0]) + 1


def add_manual(sess: Session, box: Sequence[float], cfg: dict[str, Any], min_px: float = 4) -> Optional[int]:
    """작업 사본 좌표 사각형을 직접 고른 영역으로 추가. 사진 밖은 잘라내고, 너무 작으면 None."""
    W, H = sess.work_size if sess.work_size[0] else _size(sess.work_path)
    x1, x2 = sorted((float(box[0]), float(box[2])))
    y1, y2 = sorted((float(box[1]), float(box[3])))
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2)
    if x2 - x1 < min_px or y2 - y1 < min_px:
        return None
    mid = _next_id(sess)
    e = Element(mid, "manual_region", "manual", [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)], 1.0,
                risk_tier="manual")
    e.action = ((cfg.get("actions", {}) or {}).get("default", {}) or {}).get("manual_region", "replace")
    from pg.score import large_fallback, replace_too_large
    if e.action == "replace" and replace_too_large(e.bbox, (W, H), cfg, e.cls):   # 넓게 그린 영역은 기본 지우기
        e.action = large_fallback("manual_region", cfg)
    segment_manual(sess, e, cfg)
    sess.manual.append(e)
    k = 1 + max([int(n.split()[-1]) for n in sess.manual_names.values()] + [0])
    sess.manual_names[mid] = f"직접 {k}"
    sess.choices[mid] = {"tier": "manual", "default": e.action, "allowed": _allowed("manual_region", cfg),
                         "review": False}
    sess.actions[mid] = e.action
    save_actions(sess)
    return mid


def segment_manual(sess: Session, e: Element, cfg: dict[str, Any]) -> str:
    """직접 그린 영역의 SAM 윤곽 (그린 네모를 상자로). 성공하면 기본 '윤곽만', 실패·SAM 없음이면 '그린 네모 전체'.
    윤곽 파일: 세션 round{n}/manual_masks/{id}_manual_region_outline.png (e.mask 옆, 절대 경로)."""
    from pg.segment import outline_path, save_outline, segment_elements, uses_sam
    e.mask = str((sess.dir / f"round{sess.round}" / "manual_masks" / f"{e.id:02d}_manual_region.png").resolve())
    note = "SAM 없음"
    outline = None
    if sess.segmenter is not None and uses_sam(e, cfg):
        with Image.open(sess.work_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        outline, note = segment_elements(rgb, [e], cfg, sess.segmenter).get(e.id, (None, "SAM 대상 아님"))
    if outline is not None:
        save_outline(outline, outline_path(e))
        e.mask_type, sess.manual_shape[e.id] = "", "outline"
    else:
        e.mask_type, sess.manual_shape[e.id] = "bbox", "box"
        note = f"윤곽 실패: {note}"
    sess.manual_outline_note[e.id] = note
    return note


def has_outline(e: Element) -> bool:
    from pg.segment import outline_path
    p = outline_path(e)
    return p is not None and p.is_absolute() and p.exists()


def set_manual_shape(sess: Session, mid: int, shape: str) -> bool:
    """직접 영역 모양: outline(윤곽만, 윤곽이 있을 때만) | box(그린 네모 전체)."""
    e = next((m for m in sess.manual if m.id == mid), None)
    if e is None or shape not in SHAPE_LABELS or (shape == "outline" and not has_outline(e)):
        return False
    e.mask_type = "" if shape == "outline" else "bbox"
    sess.manual_shape[mid] = shape
    save_actions(sess)
    return True


def add_manual_frac(sess: Session, x0: float, y0: float, x1: float, y1: float, cfg: dict[str, Any]) -> Optional[int]:
    """화면 그리기 판의 비율 좌표(0~1) → 작업 사본 좌표."""
    W, H = sess.work_size if sess.work_size[0] else _size(sess.work_path)
    return add_manual(sess, [x0 * W, y0 * H, x1 * W, y1 * H], cfg)


def remove_manual(sess: Session, mid: int) -> bool:
    if mid not in sess.manual_names:
        return False
    sess.manual = [e for e in sess.manual if e.id != mid]
    for d in (sess.manual_names, sess.prompts, sess.choices, sess.actions, sess.manual_shape, sess.manual_outline_note):
        d.pop(mid, None)
    save_actions(sess)
    return True


def manual_cover(sess: Session, cfg: dict[str, Any]) -> dict[int, list[int]]:
    """요소 id → 그 요소 상자의 manual_cover(0.5) 이상을 덮는 직접 고른 영역 id 목록."""
    th = float(_ui(cfg).get("manual_cover", 0.5))
    out: dict[int, list[int]] = {}
    for e in sess.elements:
        if not e.bbox or e.cls == "window_view":
            continue
        area = max(1e-6, (e.bbox[2] - e.bbox[0]) * (e.bbox[3] - e.bbox[1]))
        for m in sess.manual:
            if sess.actions.get(m.id, "keep") == "keep":
                continue
            ix = max(0.0, min(e.bbox[2], m.bbox[2]) - max(e.bbox[0], m.bbox[0]))
            iy = max(0.0, min(e.bbox[3], m.bbox[3]) - max(e.bbox[1], m.bbox[1]))
            if ix * iy / area >= th:
                out.setdefault(e.id, []).append(m.id)
    return out


def presets(cfg: dict[str, Any]) -> dict[str, str]:
    return {str(k): str(v) for k, v in (_ui(cfg).get("manual_presets", {}) or {}).items()}


def set_preset(sess: Session, mid: int, name: str, cfg: dict[str, Any]) -> str:
    """프리셋 버튼 → 그 영어 프롬프트를 입력칸 값으로. 돌려준 문자열을 화면 입력칸에 넣는다."""
    text = presets(cfg).get(name, "")
    if mid in sess.manual_names and text:
        sess.prompts[mid] = text
    return sess.prompts.get(mid, "")


def set_prompt(sess: Session, mid: int, text: str) -> None:
    if mid in sess.manual_names:
        sess.prompts[mid] = (text or "").strip()


_HANGUL = re.compile(r"[ㄱ-ㅎㅏ-ㅣ가-힣]")


def default_manual_prompt(cfg: dict[str, Any]) -> str:
    p = ((cfg.get("process", {}) or {}).get("replace", {}) or {}).get("prompts", {}) or {}
    return str(p.get("manual_region", p.get("default", "")))


def prompt_for(sess: Session, mid: int, cfg: dict[str, Any]) -> tuple[str, str]:
    """(실제로 쓸 영어 프롬프트, 경고 문구). 비었으면 기본값, 한글이 있으면 경고 + 기본값."""
    text = sess.prompts.get(mid, "").strip()
    if not text:
        return default_manual_prompt(cfg), ""
    if _HANGUL.search(text):
        return default_manual_prompt(cfg), "한글은 SD 1.5가 잘 알아듣지 못해 기본 프롬프트를 씁니다. 영어로 입력하거나 프리셋을 고르세요."
    return text, ""


# ---------------- 그리기: 클릭·두 번 클릭 ----------------

def click_frac(sess: Session, fx: float, fy: float, cfg: dict[str, Any], two_click: bool = False) -> str:
    """그리기 판 클릭 (비율 좌표). 두 번 클릭 모드면 시작점/끝점, 아니면 그 자리 요소 유지 ↔ 처리."""
    W, H = sess.work_size if sess.work_size[0] else _size(sess.work_path)
    x, y = fx * W, fy * H
    if two_click:
        return two_click_point(sess, x, y, cfg)
    eid = element_at(x, y, sess.elements)
    if eid is None:
        return ""
    act = toggle(sess, eid, cfg)
    return f"#{eid} → {ACTION_LABELS.get(act, act)}"


def two_click_point(sess: Session, x: float, y: float, cfg: dict[str, Any]) -> str:
    """첫 클릭 = 시작점, 두 번째 클릭 = 끝점 → 직접 고른 영역 (작업 좌표)."""
    if sess.pending is None:
        sess.pending = (x, y)
        return "시작점을 찍었어요. 끝점을 누르세요."
    (x0, y0), sess.pending = sess.pending, None
    mid = add_manual(sess, [x0, y0, x, y], cfg)
    return f"{sess.manual_names[mid]} 추가" if mid else "너무 작아서 추가하지 않았어요."


def cancel_pending(sess: Session) -> None:
    sess.pending = None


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


def _expected_elements(sess: Session, cfg: dict[str, Any]) -> list[Element]:
    covered = manual_cover(sess, cfg)
    els = copy.deepcopy(sess.elements)
    for e in els:
        e.action = sess.actions.get(e.id, "keep")
        if e.id in covered and e.action == "keep":
            e.action = "manual"
    return els


def expected_scores(sess: Session, cfg: dict[str, Any]) -> dict[str, float]:
    """지금 선택대로 처리했을 때 예상 점수 (keep이 아닌 요소, 직접 고른 영역에 절반 이상 덮인 요소는 지워진 것으로 봄)."""
    from pg.score import rescore
    return rescore(_expected_elements(sess, cfg), cfg)


def explain_now(sess: Session, cfg: dict[str, Any]) -> dict[str, Any]:
    """지금 round 처리 전 설명 (pg.explain: 위치 반경·단계, 신원 특정 단계)."""
    from pg.explain import explain_excluding
    return explain_excluding(sess.elements, cfg, set())


def expected_explain(sess: Session, cfg: dict[str, Any]) -> dict[str, Any]:
    """지금 선택대로 처리했을 때 예상 설명 (expected_scores와 같은 규칙)."""
    from pg.explain import explain_after_actions
    return explain_after_actions(_expected_elements(sess, cfg), cfg)


def explain_html(now: dict[str, Any], expected: Optional[dict[str, Any]]) -> str:
    """게이지 아래 한 줄씩: '지금 위치: 반경 약 30m (건물 수준) · 신원: 3단계 특정 가능' / '예상 …'."""
    from html import escape
    from pg.explain import summary_line
    rows = [("지금", summary_line(now))]
    if expected is not None and summary_line(expected) != rows[0][1]:
        rows.append(("예상", summary_line(expected)))
    return "".join(f'<div style="font-size:14px;margin:2px 0"><b>{k}</b> {escape(v)}</div>' for k, v in rows if v)


def save_actions(sess: Session) -> Path:
    """actions.json (3단계 CLI 형식, 2단계 요소만) + manual.json (직접 고른 영역: 상자·처리·프롬프트 입력)."""
    p = sess.dir / "actions.json"
    ids = {e.id for e in sess.elements}
    p.write_text(json.dumps({str(k): v for k, v in sorted(sess.actions.items()) if k in ids}, ensure_ascii=False,
                            indent=2), encoding="utf-8")
    man = [{"id": m.id, "name": sess.manual_names.get(m.id, ""), "bbox": m.bbox, "action": sess.actions.get(m.id),
            "prompt": sess.prompts.get(m.id, ""), "shape": sess.manual_shape.get(m.id, "box"),
            "outline": sess.manual_outline_note.get(m.id, "")} for m in sess.manual]
    (sess.dir / "manual.json").write_text(json.dumps({"round": sess.round, "regions": man}, ensure_ascii=False,
                                                     indent=2), encoding="utf-8")
    return p


# ---------------- 화면 문자열 (원문 숨김은 여기서만) ----------------

LARGE_WARNING = "넓은 영역이라 사진이 크게 바뀔 수 있음"


def large_warning(sess: Session, e: Element, cfg: dict[str, Any]) -> str:
    """교체를 고른 넓은 상자 (actions.replace_max_area 초과) 경고. 막지는 않는다."""
    from pg.score import area_ratio, replace_too_large
    if sess.actions.get(e.id) != "replace":
        return ""
    size = sess.work_size if sess.work_size[0] else _size(sess.work_path)
    if not replace_too_large(e.bbox, size, cfg, e.cls):
        return ""
    return f"{LARGE_WARNING} (사진의 {area_ratio(e.bbox, size) * 100:.0f}%)"


def mask_kind(e: Element, cfg: dict[str, Any]) -> str:
    """카드에 쓰는 마스크 모양: SAM 대상이면 '윤곽 마스크' / '상자 마스크 (윤곽 실패)'."""
    from pg.segment import uses_sam
    if not uses_sam(e, cfg):
        return ""
    if has_outline(e) and e.mask_type != "bbox":
        return "윤곽 마스크"
    return "상자 마스크 (윤곽 실패)" if e.mask_type else ""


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
        if e.cls == "face" and e.clip_agree is False:
            parts.append("얼굴 확인 실패 (둥근 표지판 등일 수 있음)")
        mk = mask_kind(e, cfg)
        if mk:
            parts.append(mk)
        if sess.new_found_round:
            parts.append("처리 후 새로 발견")
        raw = []
        if show_text:
            if e.ocr_text:
                raw.append(f"원문: {e.ocr_text}")
            raw += [f"{INFO_LABELS.get(t, t)}: {v}" for t, v in kinds]
        rows.append({"id": e.id, "tier": ch["tier"], "cls": e.cls, "title": f"#{e.id} {e.cls}",
                     "review": ch["tier"] == "inferred" or ch["review"], "detail": " · ".join(parts), "raw": raw,
                     "allowed": ch["allowed"], "action": sess.actions.get(e.id, "keep"), "bbox": e.bbox,
                     "large": large_warning(sess, e, cfg)})
    return rows


def manual_rows(sess: Session, cfg: dict[str, Any]) -> list[dict]:
    """직접 고른 영역 카드 (이름, 처리, 프롬프트 입력·경고, 덮는 요소 번호)."""
    covered = manual_cover(sess, cfg)
    rows = []
    for m in sess.manual:
        _, warn = prompt_for(sess, m.id, cfg)
        inside = sorted(eid for eid, ms in covered.items() if m.id in ms)
        detail = ("이 안의 요소 " + ", ".join(f"#{i}" for i in inside) + "은 처리된 것으로 계산") if inside else ""
        shape = sess.manual_shape.get(m.id, "box")
        rows.append({"id": m.id, "name": sess.manual_names[m.id], "action": sess.actions.get(m.id, "replace"),
                     "shape": shape, "can_outline": has_outline(m),
                     "outline_note": sess.manual_outline_note.get(m.id, ""),
                     "allowed": sess.choices[m.id]["allowed"], "prompt": sess.prompts.get(m.id, ""), "warning": warn,
                     "detail": detail, "bbox": m.bbox, "large": large_warning(sess, m, cfg)})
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
    ex = r.get("explain") or {}
    if ex.get("before"):
        from pg.explain import change_line
        line = (change_line(ex["before"], ex["after"]) if ex.get("after")
                else change_line(ex["before"], ex.get("expected"), "예상"))
        if line:
            out.append(line)
    names = r.get("names", {})
    bf = r.get("blur_fallback") or {}
    if bf.get("count"):
        out.append(f"⚠ 블러로 대체된 곳 {bf['count']}개 (새로 생성·지우기가 모두 실패)")
    for rec in r.get("records", []):
        tail = f" (요청 {ACTION_LABELS.get(rec['requested'], rec['requested'])})" if rec["applied"] != rec["action"] else ""
        who = names.get(rec["id"]) or f"#{rec['id']} {rec['class']}"
        out.append(f"{who}: {ACTION_LABELS.get(rec['applied'], rec['applied'])}{tail}"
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


def outline_for(e: Element, size: tuple[int, int]) -> Optional[np.ndarray]:
    """화면에 그릴 윤곽 (있고, 상자로 바꾸지 않았을 때)."""
    if e.mask_type == "bbox":
        return None
    from pg.segment import load_outline
    return load_outline(e, size)


def _draw_contour(d: ImageDraw.ImageDraw, m: Optional[np.ndarray], color, width: int) -> None:
    if m is None or not m.any():
        return
    import cv2
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        pts = [(int(p[0][0]), int(p[0][1])) for p in c]
        if len(pts) >= 2:
            d.line(pts + [pts[0]], fill=color, width=width)


def preview_image(sess: Session, cfg: dict[str, Any]) -> Image.Image:
    """처리 전 미리보기: 지금 고른 처리대로 '이 모양으로 바뀜' (처리와 같은 마스크 규칙, 작업 사본 크기).
    파랑 = 새로 생성, 주황 = 지우기·글자만 지우기, 회색 = 블러. 윤곽을 못 쓴 SAM 대상은 '상자' 표시."""
    from pg.mask import element_mask
    from pg.segment import uses_sam
    with Image.open(sess.work_path) as im:
        img = im.convert("RGB")
    W, H = img.size
    tint = np.zeros((H, W, 4), np.uint8)
    lw = max(2, W // 400)
    boxes = []
    for e in sess.elements + sess.manual:
        act = sess.actions.get(e.id, "keep")
        if act == "keep" or e.cls == "window_view" or not (e.bbox or e.text_polygons):
            continue
        region = "text" if act == "erase_text" else ("whole" if act == "replace" and e.cls != "face" else None)
        m, mtype = element_mask(e, (W, H), cfg, region=region)
        tint[m] = (*PREVIEW_COLORS.get(act, (40, 110, 255)), 110)
        if uses_sam(e, cfg) and mtype == "bbox" and e.bbox:
            boxes.append(e.bbox)
    img = Image.alpha_composite(img.convert("RGBA"), Image.fromarray(tint, "RGBA")).convert("RGB")
    d0 = ImageDraw.Draw(img)
    for b in boxes:
        _dashed(d0, b, (255, 255, 255), lw)
    mx = int(_ui(cfg).get("display_max_side", 1400))
    if max(img.size) > mx:
        img.thumbnail((mx, mx), Image.LANCZOS)
    return img


def overlay(sess: Session) -> Image.Image:
    """작업 사본 위에 요소 번호·등급 선 스타일. 처리를 고른 요소는 상자 안을 옅게 칠함. 글자 원문은 쓰지 않음."""
    with Image.open(sess.work_path) as im:
        img = im.convert("RGB")
    W = img.width
    lw = max(2, W // 400)
    tint = Image.new("RGBA", img.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(tint)
    for e in sess.elements + sess.manual:
        if e.bbox and e.cls != "window_view" and sess.actions.get(e.id, "keep") != "keep":
            td.rectangle(e.bbox, fill=(40, 120, 255, 60))
    img = Image.alpha_composite(img.convert("RGBA"), tint).convert("RGB")
    d = ImageDraw.Draw(img)
    from PIL import ImageFont
    try:
        font = ImageFont.load_default(size=max(14, W // 70))
    except TypeError:
        font = ImageFont.load_default()
    for m in sess.manual:                                       # 직접 고른 영역: 파란 점선 (그린 네모)
        _dashed(d, m.bbox, (30, 90, 230), max(1, lw // 2) if sess.manual_shape.get(m.id) == "outline" else lw,
                dash=12, gap=6)
        label = f"{sess.manual_names[m.id].replace('직접', 'M')} {sess.actions.get(m.id, '')}"
        l, t, r, b = d.textbbox((0, 0), label, font=font)
        d.rectangle([m.bbox[0], m.bbox[1], m.bbox[0] + r - l + 6, m.bbox[1] + b - t + 4], fill=(30, 90, 230))
        d.text((m.bbox[0] + 3, m.bbox[1] + 2 - t), label, fill=(255, 255, 255), font=font)
    if sess.pending is not None:                                # 두 번 클릭 그리기 시작점
        px, py = sess.pending
        rr = max(6, W // 150)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], outline=(30, 90, 230), width=lw)
        d.line([px - 2 * rr, py, px + 2 * rr, py], fill=(30, 90, 230), width=lw)
        d.line([px, py - 2 * rr, px, py + 2 * rr], fill=(30, 90, 230), width=lw)
    for m in sess.manual:                                       # 직접 영역 윤곽 (윤곽만일 때)
        if sess.manual_shape.get(m.id) == "outline":
            _draw_contour(d, outline_for(m, img.size), (30, 90, 230), lw)
    for e in sess.elements:
        if not e.bbox or e.cls == "window_view":
            continue
        tier = sess.choices[e.id]["tier"]
        color = TIER_COLORS.get(tier, (160, 160, 160))
        ol = outline_for(e, img.size) if sess.actions.get(e.id, "keep") != "keep" else None
        if ol is not None:                                       # 처리를 고른 요소: 상자 대신 윤곽선
            _draw_contour(d, ol, color, lw)
        elif tier == "inferred":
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


def display_image(sess: Session, cfg: dict[str, Any]) -> Image.Image:
    """화면용 overlay (긴 변 ui.display_max_side로 줄임). 좌표는 비율로 주고받으므로 크기는 상관없음."""
    img = overlay(sess)
    m = int(_ui(cfg).get("display_max_side", 1400))
    if max(img.size) > m:
        img.thumbnail((m, m), Image.LANCZOS)
    return img


def canvas_html(sess: Optional[Session], cfg: dict[str, Any]) -> str:
    """그리기 판 HTML: overlay 사진을 data URI로 (gradio 임시 폴더에 파일을 만들지 않음). 글자 원문은 넣지 않음."""
    if sess is None:
        return '<div class="pg-empty">사진을 올리고 분석을 누르세요.</div>'
    return photo_html(display_image(sess, cfg))


def photo_html(img: Image.Image) -> str:
    """그리기 판 HTML (일반 모드·정답 표시 모드 공용). 사진은 data URI로만 (파일을 만들지 않음)."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return (f'<div class="pg-wrap"><img class="pg-photo" src="{uri}" draggable="false" alt="photo"/>'
            f'<div class="pg-drag"></div></div>')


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
    targets = sess.elements + sess.manual
    actions, notes = resolve_actions(targets, sess.actions, cfg)
    prompts = {m.id: prompt_for(sess, m.id, cfg)[0] for m in sess.manual if actions.get(m.id) == "replace"}
    res = run_with_qa(original, targets, actions, sess.scale, cfg, engines, notes,
                      cand_dir=None, workdir=out / "reeval", requested=dict(sess.actions), prompts=prompts)
    prog(0.85, "결과 저장")
    q = int(((cfg.get("process", {}) or {}).get("output", {}) or {}).get("jpeg_quality", 95))
    safe = out / "safe.jpg"
    Image.fromarray(res.image).save(safe, quality=q)
    before = {ax: float(v.get("score", 0.0)) for ax, v in sess.scores.items()}
    after = {ax: s.score for ax, s in res.after.scores.items()} if res.after is not None else None
    names = dict(sess.manual_names)
    from pg.process.__main__ import compare_redaction
    draw_compare(original, res.image, before, after, cfg, out / "compare.png", scores_known=res.after_known,
                 new_found=res.new_found, tiers=tier_counts(sess.elements, cfg), records=res.records, names=names,
                 redact=compare_redaction(sess.elements, sess.scale, cfg), explain_before=res.explain_before,
                 explain_after=res.explain_after)   # compare.png 처리 전 칸만 (화면 슬라이더는 그대로)
    slider, zooms = change_views(original, res.image, res.records, names, out,
                                 int(_ui(cfg).get("display_max_side", 1400)))
    from pg.process.core import blur_fallback_summary, flat_rejected_count
    sess.last = {"round": sess.round, "safe": safe, "compare": out / "compare.png", "before": before, "after": after,
                 "blur_fallback": blur_fallback_summary(res.records), "flat_rejected": flat_rejected_count(res.records),
                 "after_known": res.after_known, "new_found": res.new_found, "records": res.records, "names": names,
                 "slider": slider, "zooms": zooms,
                 "explain": {"before": res.explain_before, "expected": res.explain_expected, "after": res.explain_after,
                             "after_known": res.explain_after_known}}
    keep = ("safe", "compare", "slider", "zooms")
    (out / "report.json").write_text(json.dumps({**{k: v for k, v in sess.last.items() if k not in keep},
                                                 "names": {str(k): v for k, v in names.items()},
                                                 "prompts": {str(k): v for k, v in prompts.items()},
                                                 "actions": {str(k): v for k, v in actions.items()}},
                                                ensure_ascii=False, indent=2), encoding="utf-8")
    if res.new_found and res.after is not None and res.after_scale:
        _next_round(sess, res, safe, cfg)
    from pg.models import free_cuda_cache
    free_cuda_cache()                                 # 처리 중 잡은 빈 GPU 메모리 돌려줌 (모델은 캐시 그대로)
    prog(1.0, "완료")
    return sess


def change_views(before: np.ndarray, after: np.ndarray, records: Sequence[dict], names: dict[int, str],
                 out: Path, max_side: int = 1400) -> tuple[tuple[Path, Path], list[tuple[Path, str]]]:
    """슬라이더용 (처리 전, 바뀐 곳 표시한 처리 후) 파일과, 바뀐 곳 확대(전|후) 그림 파일·설명 목록.
    before·after는 같은 원본 해상도, records의 box는 원본 좌표. 슬라이더는 긴 변 max_side로 줄이고 box도 같은 배율
    (process.compare.display_pair), 확대 그림은 원본 좌표 그대로 같은 상자로 자른다 (zoom_crops)."""
    from pg.process.compare import caption, changed_regions, display_pair, fit_factor, zoom_pairs
    regions = changed_regions(records, names)
    b_path, a_path = out / "slider_before.jpg", out / "slider_after.jpg"
    b_img, a_img, _ = display_pair(before, after, regions, fit_factor(before, max_side))
    b_img.save(b_path, quality=90)
    a_img.save(a_path, quality=90)
    zooms = []
    for k, (img, r) in enumerate(zoom_pairs(before, after, regions)):
        zp = out / f"zoom_{k + 1:02d}.jpg"
        img.save(zp, quality=90)
        zooms.append((zp, caption(r, korean=True)))
    return (b_path, a_path), zooms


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
    sess.work_size = (w, h)
    sess.manual, sess.manual_names, sess.prompts, sess.pending = [], {}, {}, None   # 지난 단위의 직접 영역은 처리 끝
    sess.manual_shape, sess.manual_outline_note = {}, {}
    sess.elements = els
    sess.choices = _choices(els, cfg)
    sess.actions = {e.id: sess.choices[e.id]["default"] for e in els}
    sess.info = _info_map([asdict(i) for i in res.after.info_items])
    sess.scores = {ax: {"score": s.score, "band": s.band, "top_reasons": s.top_reasons}
                   for ax, s in res.after.scores.items()}
    save_actions(sess)


# ---------------- 발표용 내보내기 ----------------

def export_slides(sess: Session, cfg: dict[str, Any], faces: bool = False, out_root: Optional[Path] = None) -> str:
    """지금 세션 결과 → outputs/slides/<세션>/photo_01_* (처리 전은 발표용 가림, 처리 후는 그대로).
    화면에 보여 줄 짧은 안내 (파일 이름·개수만, 원문 없음)."""
    from pg.slides import SLIDES_ROOT, export_session
    res = export_session(sess.dir, cfg, out_root or SLIDES_ROOT, redact_faces=faces)
    names = ", ".join(p.name for p in res["files"] if p.parent == res["dir"])
    lines = [f"발표용 그림 {len(res['files'])}개 저장: `{res['dir']}`",
             f"처리 전 사진에서 가린 곳 {res['redacted']}개{' (얼굴 포함)' if faces else ''}", names]
    return "  \n".join(lines)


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

    def __init__(self, cfg: dict[str, Any], stages: Optional[list] = None, engines=None, segmenter=None):
        self.cfg = cfg
        self._stages = stages
        self._engines = engines
        self._segmenter = segmenter

    @property
    def segmenter(self):
        """직접 그린 영역용 SAM (config sam.enabled가 꺼져 있으면 None)."""
        if self._segmenter is None and (self.cfg.get("sam", {}) or {}).get("enabled", True):
            from pg.segment import default_segmenter
            self._segmenter = default_segmenter(self.cfg)
        return self._segmenter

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
    r = pc.get("replace", {}) or {}
    if bool(_ui(cfg).get("preload_sd", True)):
        from pg.process.ops import active_lora, sd_memory_opts
        share = bool(r.get("share_pipeline", False))
        # LoRA를 쓰면 같이 쓰는 파이프라인에 어댑터까지 미리 올림 (share가 아니면 기본 SD만 — LoRA 파이프라인은 처음 쓸 때)
        steps.append(("SD 1.5 인페인팅" + (" + LoRA" if share and active_lora(cfg) else ""),
                      lambda: M.get_sd_inpaint(r.get("model"), active_lora(cfg) if share else None,
                                               bool(r.get("safety_checker", False)), share=share,
                                               opts=sd_memory_opts(cfg))))
    if (cfg.get("sam", {}) or {}).get("enabled", True):
        steps.append(("SAM", lambda: M.get_sam((cfg.get("sam", {}) or {}).get("model", "facebook/sam-vit-huge"))))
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
