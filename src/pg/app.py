"""4단계: 사진 한 장 → 분석 → 처리할 곳 고르기(직접 그리기 포함) → 처리 (Gradio 6.32).

    python -m pg.app                    # 모델을 미리 불러온 뒤 http://127.0.0.1:7860
    python -m pg.app --no-preload       # 빠르게 띄우기 (첫 분석·처리 때 모델 로드)
    python -m pg.app --label raw/eval --labeler 이름   # 정답 표시 모드 (모델 없음, 정답은 raw/labels/, pg.label)
    python -m pg.app --rate 사진폴더 --rater 이름 --set 세트   # 사람 평가 모드 (pg.rate, 결과 outputs/sets/<세트>/ratings/)

- 127.0.0.1에만 연다. 공개 링크(share)는 쓰지 않는다 (코드에 고정, 옵션 없음, GRADIO_SHARE 무시).
- 올린 사진·결과는 outputs/ui_sessions/<시각>/ 에만, gradio 임시 파일은 outputs/ui_sessions/_gradio_tmp 에만.
- 글자 원문·정보 값은 '원문 보기'를 켰을 때만 화면에 나온다.
- 사진(그리기 판): 상자를 누르면 유지 ↔ 처리, 끌어서 사각형을 그리면 '직접 고른 영역'.
  JS가 동작하지 않으면 '두 번 클릭으로 그리기'를 켜서 시작점·끝점을 차례로 누른다.
로직은 pg.ui_logic (테스트 대상), 이 파일은 화면 배치와 이벤트 연결만.
"""
from __future__ import annotations

from pg.ui_logic import SESSION_ROOT, setup_env

setup_env()                                # gradio import 전에: 임시 폴더·사용 통계 끄기·공개 링크 환경변수 무시

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Optional  # noqa: E402

import gradio as gr  # noqa: E402

from pg import ui_logic as L  # noqa: E402
from pg.config import load_config  # noqa: E402

HOST = "127.0.0.1"
SHARE = False

# 처리 선택(Radio)을 버튼처럼: 동그라미 숨기고, 고른 칸은 진한 파랑
CSS = """
.pg-card {border:1px solid #ddd; border-radius:8px; padding:6px; margin-bottom:6px}
.pg-review {border-left:5px solid #f08c00}
.pg-manual {border-left:5px solid #1d4ed8}
.pg-act input[type=radio] {display:none !important}
.pg-act label {cursor:pointer; border-radius:8px !important; padding:6px 12px !important}
.pg-act label.selected {background:#1d4ed8 !important; color:#fff !important; border-color:#1d4ed8 !important}
.pg-act label.selected * {color:#fff !important}
.pg-warn {color:#b45309}
"""

CANVAS_CSS = """
.pg-wrap {position:relative; display:inline-block; max-width:100%; cursor:crosshair; user-select:none; touch-action:none}
.pg-photo {max-width:100%; display:block; -webkit-user-drag:none}
.pg-drag {position:absolute; border:2px dashed #1d4ed8; background:rgba(29,78,216,.15); display:none; pointer-events:none}
.pg-empty {padding:40px; color:#888}
"""


def canvas_js(min_px: int) -> str:
    """누르기 → 끌기 → 놓기. 끄는 동안 점선 사각형. min_px 미만으로 움직이면 클릭(trigger click),
    넘으면 사각형(trigger submit). 좌표는 사진 크기 대비 비율(0~1). 이벤트는 바깥 틀(element)에 걸어
    사진이 다시 그려져도 유지된다."""
    return """
let st = null;
const MIN = %d;
function rel(ev) {
  const img = element.querySelector('.pg-photo');
  if (!img) return null;
  const r = img.getBoundingClientRect();
  return {fx: (ev.clientX - r.left) / r.width, fy: (ev.clientY - r.top) / r.height,
          px: ev.clientX - r.left, py: ev.clientY - r.top, w: r.width, h: r.height};
}
const clamp = v => Math.max(0, Math.min(1, v));
element.addEventListener('pointerdown', ev => {
  const p = rel(ev);
  if (!p || p.fx < 0 || p.fy < 0 || p.fx > 1 || p.fy > 1) return;
  ev.preventDefault();
  st = p;
  try { element.setPointerCapture(ev.pointerId); } catch (e) {}
});
element.addEventListener('pointermove', ev => {
  if (!st) return;
  const p = rel(ev);
  const box = element.querySelector('.pg-drag');
  if (!p || !box) return;
  if (Math.hypot(p.px - st.px, p.py - st.py) < MIN) { box.style.display = 'none'; return; }
  const x0 = Math.max(0, Math.min(st.px, p.px)), y0 = Math.max(0, Math.min(st.py, p.py));
  const x1 = Math.min(p.w, Math.max(st.px, p.px)), y1 = Math.min(p.h, Math.max(st.py, p.py));
  box.style.display = 'block';
  box.style.left = x0 + 'px'; box.style.top = y0 + 'px';
  box.style.width = (x1 - x0) + 'px'; box.style.height = (y1 - y0) + 'px';
});
element.addEventListener('pointerup', ev => {
  if (!st) return;
  const s = st; st = null;
  const p = rel(ev) || s;
  const box = element.querySelector('.pg-drag');
  if (box) box.style.display = 'none';
  try { element.releasePointerCapture(ev.pointerId); } catch (e) {}
  if (Math.hypot(p.px - s.px, p.py - s.py) < MIN) {
    trigger('click', {x: clamp(s.fx), y: clamp(s.fy)});
  } else {
    trigger('submit', {x0: clamp(s.fx), y0: clamp(s.fy), x1: clamp(p.fx), y1: clamp(p.fy)});
  }
});
""" % int(min_px)


def _scores_html(sess: Optional[L.Session], cfg: dict[str, Any]) -> str:
    if sess is None:
        return ""
    bands = cfg.get("bands", {}) or {}
    exp = L.expected_scores(sess, cfg)
    gauges = "".join(L.gauge_html(ko, float((sess.scores.get(ax) or {}).get("score", 0.0)), exp.get(ax), bands)
                     for ax, ko in (("location", "위치 노출"), ("identity", "신원 노출")))
    return gauges + L.explain_html(L.explain_now(sess, cfg), L.expected_explain(sess, cfg))


def _reasons_md(sess: Optional[L.Session], show: bool) -> str:
    if sess is None:
        return ""
    lines = L.reason_lines(sess.scores, show)
    return "**근거 상위**\n\n" + ("\n".join(f"- {l}" for l in lines) if lines else "- 없음")


def _result_md(sess: Optional[L.Session], show: bool) -> str:
    lines = L.result_lines(sess, show) if sess is not None else []
    return "\n".join(f"- {l}" for l in lines)


def _status(sess: Optional[L.Session], msg: str = "") -> str:
    if sess is None:
        return "사진을 올리고 **분석**을 누르세요."
    head = f"세션 `{sess.dir.name}` · 처리 단위 {sess.round}"
    if sess.new_found_round:
        head += " · **처리 후 새로 발견된 요소** (처리된 사진 기준으로 이어서 처리)"
    if sess.pending is not None:
        head += " · 두 번 클릭 그리기: 끝점을 누르세요"
    return head + (f"  \n{msg}" if msg else "")


def _radio(allowed: list[str], value: str, key: str) -> gr.Radio:
    """interactive=True 필수: gr.render 안에서 만든 Radio는 gradio가 비대화형으로 판단해 disabled로 그려져
    눌러도 바뀌지 않았다 (CSS로 동그라미를 숨겨 흐린 표시도 안 보임)."""
    return gr.Radio(choices=[(L.ACTION_LABELS.get(a, a), a) for a in allowed], value=value, show_label=False, interactive=True,
                    container=False, elem_classes=["pg-act"], key=key)


def build_ui(cfg: dict[str, Any], runner: L.Runner) -> gr.Blocks:
    ui = cfg.get("ui", {}) or {}
    with gr.Blocks(title="privacy-guard") as demo:
        sess = gr.State(None)
        with gr.Row():
            upload = gr.File(label="사진 올리기", file_types=["image"], type="filepath", scale=3)
            with gr.Column(scale=2):
                analyze_btn = gr.Button("분석", variant="primary")
                show_text = gr.Checkbox(label="원문 보기 (주소·전화 등 글자 원문 표시)", value=False)
                fast = gr.Checkbox(label="빠른 처리 (재분석 생략)", value=False)
        status = gr.Markdown(_status(None))
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("**사진** · 상자를 누르면 유지 ↔ 처리 · 끌어서 사각형을 그리면 '직접 고른 영역'")
                canvas = gr.HTML(value=L.canvas_html(None, cfg), html_template="${value}", css_template=CANVAS_CSS,
                                 js_on_load=canvas_js(int(ui.get("drag_min_px", 6))), padding=False)
                fallback = gr.Image(label="두 번 클릭으로 그리기: 시작점 → 끝점", type="pil", interactive=False,
                                    visible=False, buttons=[])
                with gr.Row():
                    two_click = gr.Checkbox(label="두 번 클릭으로 그리기 (끌어서 그리기가 안 될 때)", value=False)
                    cancel_btn = gr.Button("그리던 영역 취소", size="sm")
            with gr.Column(scale=2):
                gauges = gr.HTML()
                reasons = gr.Markdown()

                @gr.render(inputs=[sess, show_text], triggers=[sess.change, show_text.change])
                def cards(s: Optional[L.Session], show: bool):
                    if s is None:
                        return
                    mrows = L.manual_rows(s, cfg)
                    if mrows:
                        with gr.Accordion(f"직접 고른 영역 ({len(mrows)})", open=True):
                            for r in mrows:
                                _manual_card(s, r)
                    rows = L.card_rows(s, cfg, show)
                    for tier in ("confirmed", "inferred", "weak"):
                        group = [r for r in rows if r["tier"] == tier]
                        if not group:
                            continue
                        with gr.Accordion(f"{L.TIER_LABELS[tier]} ({len(group)})", open=tier != "weak"):
                            for r in group:
                                _card(s, r)

                def _card(s: L.Session, r: dict) -> None:
                    with gr.Row(elem_classes=["pg-card"] + (["pg-review"] if r["review"] else [])):
                        gr.Image(value=L.thumb(s, r["bbox"]), show_label=False, interactive=False, height=110,
                                 min_width=110, scale=1, container=False, buttons=[])
                        with gr.Column(scale=3):
                            flag = " ⚠ 확인 필요" if r["review"] else ""
                            gr.Markdown(f"**{r['title']}**{flag}  \n{r['detail']}"
                                        + "".join(f"  \n`{x}`" for x in r["raw"]))
                            rd = _radio(r["allowed"], r["action"], f"act-{s.round}-{r['id']}")
                            rd.change(lambda st, v, eid=r["id"]: _set(st, eid, v), inputs=[sess, rd],
                                      outputs=[sess, canvas, fallback, gauges])
                            if r["large"]:
                                gr.Markdown(f"⚠ {r['large']}", elem_classes=["pg-warn"])

                def _manual_card(s: L.Session, r: dict) -> None:
                    with gr.Row(elem_classes=["pg-card", "pg-manual"]):
                        gr.Image(value=L.thumb(s, r["bbox"]), show_label=False, interactive=False, height=110,
                                 min_width=110, scale=1, container=False, buttons=[])
                        with gr.Column(scale=3):
                            gr.Markdown(f"**{r['name']}**  \n{r['detail']}")
                            rd = _radio(r["allowed"], r["action"], f"man-{s.round}-{r['id']}")
                            rd.change(lambda st, v, mid=r["id"]: _set(st, mid, v), inputs=[sess, rd],
                                      outputs=[sess, canvas, fallback, gauges])
                            if r["large"]:
                                gr.Markdown(f"⚠ {r['large']}", elem_classes=["pg-warn"])
                            if r["can_outline"]:                 # 모양: 윤곽만 / 그린 네모 전체
                                sh = gr.Radio(choices=[(v, k) for k, v in L.SHAPE_LABELS.items()], value=r["shape"],
                                              show_label=False, container=False, interactive=True,
                                              elem_classes=["pg-act"], key=f"shp-{s.round}-{r['id']}")
                                sh.change(lambda st, v, mid=r["id"]: _shape(st, mid, v), inputs=[sess, sh],
                                          outputs=[sess, canvas, fallback, gauges])
                            elif r["outline_note"]:
                                gr.Markdown(f"그린 네모 전체 ({r['outline_note']})")
                            if r["action"] == "replace":
                                with gr.Row():
                                    for name in L.presets(cfg):
                                        b = gr.Button(name, size="sm", min_width=60)
                                        b.click(lambda st, n=name, mid=r["id"]: _preset(st, mid, n), inputs=[sess],
                                                outputs=[sess])
                                tb = gr.Textbox(value=r["prompt"], show_label=False, lines=1, interactive=True,
                                                placeholder=f"영어로 입력 (비우면 기본: {L.default_manual_prompt(cfg)})",
                                                key=f"prm-{s.round}-{r['id']}")
                                tb.blur(lambda st, v, mid=r["id"]: _prompt(st, mid, v), inputs=[sess, tb],
                                        outputs=[sess])
                                tb.submit(lambda st, v, mid=r["id"]: _prompt(st, mid, v), inputs=[sess, tb],
                                          outputs=[sess])
                                if r["warning"]:
                                    gr.Markdown(f"⚠ {r['warning']}", elem_classes=["pg-warn"])
                            gr.Button("이 영역 삭제", size="sm", variant="secondary").click(
                                lambda st, mid=r["id"]: _remove(st, mid), inputs=[sess],
                                outputs=[sess, canvas, fallback, gauges])

        with gr.Row():
            preview_btn = gr.Button("미리보기 (바뀔 모양)", variant="secondary")
            process_btn = gr.Button("처리", variant="primary")
        preview = gr.Image(label="미리보기: 파랑 = 새로 생성, 주황 = 지우기·글자만 지우기, 회색 = 블러, 흰 점선 = 윤곽 대신 상자",
                           type="pil", interactive=False, visible=False, buttons=[])
        slider = gr.ImageSlider(label="처리 전 ◀▶ 처리 후 (바뀐 곳은 테두리·번호)", type="filepath", interactive=False)
        # object_fit 기본값(cover)은 썸네일 칸에 맞춰 가운데만 잘라 보여 줘서, 가로로 긴 전|후 그림이
        # '처리 전 오른쪽 끝 | 처리 후 왼쪽 끝'처럼 서로 다른 곳으로 보였다 → contain (그림 전체를 보여 줌)
        zooms = gr.Gallery(label="바뀐 곳 확대 (왼쪽 처리 전 | 오른쪽 처리 후)", columns=2, height="auto",
                           object_fit="contain", interactive=False)
        with gr.Row():
            result = gr.Markdown()
            download = gr.DownloadButton("결과 사진 내려받기 (원본 해상도, 메타데이터 없음)", visible=False)
        with gr.Row():
            slide_faces = gr.Checkbox(label="발표용: 처리 전 사진의 얼굴도 가리기", value=False, interactive=True)
            slides_btn = gr.Button("발표용 내보내기", variant="secondary")
        slides_msg = gr.Markdown()
        with gr.Row():
            confirm = gr.Checkbox(label="정말 지울게요", value=False)
            delete_btn = gr.Button("세션 파일 지우기", variant="stop")

        # ---------- 공용 ----------
        def _view(s, two: Optional[bool] = None):
            """(상태, 그리기 판, 두 번 클릭용 사진, 게이지)."""
            two = bool(two)
            fb = gr.update(value=L.display_image(s, cfg) if (s and two) else None, visible=two)
            return s, gr.update(value=L.canvas_html(s, cfg), visible=not two), fb, _scores_html(s, cfg)

        def _set(s, eid, v):
            if s is not None:
                L.set_action(s, eid, v)
            return _view(s, False)

        def _preset(s, mid, name):
            if s is not None:
                L.set_preset(s, mid, name, cfg)
            return s

        def _prompt(s, mid, v):
            if s is not None:
                L.set_prompt(s, mid, v)
            return s

        def _remove(s, mid):
            if s is not None:
                L.remove_manual(s, mid)
            return _view(s, False)

        def _shape(s, mid, v):
            if s is not None:
                L.set_manual_shape(s, mid, v)
            return _view(s, False)

        # ---------- 분석 ----------
        def on_analyze(path, show, two, progress=gr.Progress()):
            if not path:
                raise gr.Error("사진을 먼저 올리세요.")
            progress(0.1, desc="분석 중 (탐지·글자 읽기·점수)")
            s = L.start_session(path, runner.stages, cfg, segmenter=runner.segmenter)
            return (*_view(s, two), _reasons_md(s, show), _status(s), None, [], "", gr.update(visible=False))

        analyze_btn.click(on_analyze, inputs=[upload, show_text, two_click],
                          outputs=[sess, canvas, fallback, gauges, reasons, status, slider, zooms, result, download])

        # ---------- 그리기 판 ----------
        def on_canvas_click(s, evt: gr.EventData):
            if s is None:
                return (*_view(s), _status(s))
            msg = L.click_frac(s, float(evt.x), float(evt.y), cfg, two_click=False)
            return (*_view(s, False), _status(s, msg))

        def on_canvas_draw(s, evt: gr.EventData):
            if s is None:
                return (*_view(s), _status(s))
            mid = L.add_manual_frac(s, float(evt.x0), float(evt.y0), float(evt.x1), float(evt.y1), cfg)
            msg = f"{s.manual_names[mid]} 추가" if mid else "너무 작아서 추가하지 않았어요."
            return (*_view(s, False), _status(s, msg))

        canvas.click(on_canvas_click, inputs=[sess], outputs=[sess, canvas, fallback, gauges, status])
        canvas.submit(on_canvas_draw, inputs=[sess], outputs=[sess, canvas, fallback, gauges, status])

        def on_fallback_click(s, evt: gr.SelectData):
            if s is None or not evt.index:
                return (*_view(s, True), _status(s))
            w, h = L.display_image(s, cfg).size
            msg = L.click_frac(s, float(evt.index[0]) / w, float(evt.index[1]) / h, cfg, two_click=True)
            return (*_view(s, True), _status(s, msg))

        fallback.select(on_fallback_click, inputs=[sess], outputs=[sess, canvas, fallback, gauges, status])

        def on_two_click(s, two):
            if s is not None:
                L.cancel_pending(s)
            return (*_view(s, two), _status(s))

        two_click.change(on_two_click, inputs=[sess, two_click], outputs=[sess, canvas, fallback, gauges, status])

        def on_cancel(s, two):
            if s is not None:
                L.cancel_pending(s)
            return (*_view(s, two), _status(s, "그리던 영역을 취소했어요."))

        cancel_btn.click(on_cancel, inputs=[sess, two_click], outputs=[sess, canvas, fallback, gauges, status])

        def on_show(s, show):
            return _reasons_md(s, show), _result_md(s, show)

        show_text.change(on_show, inputs=[sess, show_text], outputs=[reasons, result])

        # ---------- 처리 ----------
        def on_process(s, f, show, two, progress=gr.Progress()):
            if s is None:
                raise gr.Error("먼저 분석하세요.")
            L.run_process(s, cfg, runner.engines, fast=f, progress=lambda v, m: progress(v, desc=m))
            last = s.last
            sl = (str(last["slider"][0]), str(last["slider"][1]))
            gal = [(str(p), c) for p, c in last["zooms"]]
            return (*_view(s, two), _reasons_md(s, show), _status(s), sl, gal, _result_md(s, show),
                    gr.update(value=str(last["safe"]), visible=True))

        process_btn.click(on_process, inputs=[sess, fast, show_text, two_click],
                          outputs=[sess, canvas, fallback, gauges, reasons, status, slider, zooms, result, download])

        def on_preview(s):
            if s is None:
                raise gr.Error("먼저 분석하세요.")
            return gr.update(value=L.preview_image(s, cfg), visible=True)

        preview_btn.click(on_preview, inputs=[sess], outputs=[preview])
        sess.change(lambda: gr.update(visible=False), outputs=[preview])   # 선택이 바뀌면 다시 눌러 보게

        # ---------- 발표용 내보내기 ----------
        def on_slides(s, faces):
            if s is None:
                raise gr.Error("먼저 분석하고 처리하세요.")
            try:
                return L.export_slides(s, cfg, faces=bool(faces))
            except FileNotFoundError as ex:
                raise gr.Error(str(ex))

        slides_btn.click(on_slides, inputs=[sess, slide_faces], outputs=[slides_msg])

        # ---------- 세션 지우기 ----------
        def on_delete(s, ok):
            empty = (None, gr.update(value=L.canvas_html(None, cfg), visible=True), gr.update(value=None, visible=False),
                     "", "", _status(None), None, [], "", gr.update(visible=False), False)
            if s is None:
                return empty
            if not ok:
                raise gr.Error("'정말 지울게요'를 먼저 체크하세요.")
            removed = L.delete_session(s)
            gr.Info(f"지웠어요: 세션 폴더와 임시 파일 {len(removed)}개")
            return empty

        delete_btn.click(on_delete, inputs=[sess, confirm],
                         outputs=[sess, canvas, fallback, gauges, reasons, status, slider, zooms, result, download,
                                  confirm])
    return demo


def build_label_ui(cfg: dict[str, Any], folder, labeler: str) -> gr.Blocks:
    """정답 표시 모드: 폴더 사진을 하나씩, 끌어서 사각형 → 종류(위치/신원/둘 다). 모델 없음, 사진 복사 없음."""
    from pg import label as LB
    ui = cfg.get("ui", {}) or {}
    side = int(ui.get("display_max_side", 1400))
    min_px = 4

    def new_state():
        return LB.start(folder, labeler, side)

    first = new_state()
    with gr.Blocks(title="privacy-guard 정답 표시") as demo:
        st = gr.State(new_state)                       # 브라우저 탭마다 새로 (저장 파일은 같음)
        gr.Markdown("### 정답 표시 모드 · 끌어서 위험한 곳에 사각형 → 종류 선택 · 넘길 때·고칠 때마다 자동 저장  \n"
                    f"저장 폴더: `{LB.labels_dir(folder)}` (사진은 복사하지 않음, 글자 메모 없음)")
        head = gr.Markdown(LB.header(first))
        with gr.Row():
            prev_btn = gr.Button("◀ 이전", size="sm")
            next_btn = gr.Button("다음 ▶", size="sm", variant="primary")
            jump = gr.Dropdown(choices=LB.choices(first), value=first.idx, label="사진 목록 (✓ = 표시함)", scale=3)
        with gr.Row():
            with gr.Column(scale=3):
                canvas = gr.HTML(value=L.photo_html(LB.display(first)), html_template="${value}",
                                 css_template=CANVAS_CSS, js_on_load=canvas_js(int(ui.get("drag_min_px", 6))),
                                 padding=False)
                fallback = gr.Image(label="두 번 클릭으로 그리기: 시작점 → 끝점", type="pil", interactive=False,
                                    visible=False, buttons=[])
                with gr.Row():
                    two_click = gr.Checkbox(label="두 번 클릭으로 그리기 (끌어서 그리기가 안 될 때)", value=False)
                    cancel_btn = gr.Button("그리던 영역 취소", size="sm")
            with gr.Column(scale=2):
                default_axis = gr.Radio(choices=[(v, k) for k, v in LB.AXES.items()], value="location", interactive=True,
                                        label="새 사각형 기본 종류", elem_classes=["pg-act"])
                none_btn = gr.Button("이 사진은 위험 없음 (다시 누르면 해제)", variant="secondary")
                status = gr.Markdown("")

                @gr.render(inputs=[st], triggers=[st.change, demo.load])
                def cards(s):
                    if s is None:
                        return
                    for r in LB.box_rows(s):
                        with gr.Row(elem_classes=["pg-card"]):
                            gr.Markdown(f"**{r['name']}**")
                            rd = gr.Radio(choices=[(v, k) for k, v in LB.AXES.items()], value=r["axis"], interactive=True,
                                          show_label=False, container=False, elem_classes=["pg-act"],
                                          key=f"ax-{s.idx}-{r['i']}-{len(s.boxes)}")
                            rd.change(lambda s_, v, i=r["i"]: _axis(s_, i, v), inputs=[st, rd],
                                      outputs=[st, canvas, fallback, head, jump])
                            gr.Button("사각형 삭제", size="sm", variant="stop").click(
                                lambda s_, i=r["i"]: _remove(s_, i), inputs=[st],
                                outputs=[st, canvas, fallback, head, jump])

        def _view(s, two=False):
            two = bool(two)
            img = LB.display(s)
            return (s, gr.update(value=L.photo_html(img), visible=not two),
                    gr.update(value=img if two else None, visible=two),
                    LB.header(s), gr.update(choices=LB.choices(s), value=s.idx))

        outs = [st, canvas, fallback, head, jump]

        def _axis(s, i, v):
            LB.set_axis(s, i, v)
            return _view(s)

        def _remove(s, i):
            LB.remove_box(s, i)
            return _view(s)

        def on_draw(s, ax, evt: gr.EventData):
            i = LB.add_box(s, float(evt.x0), float(evt.y0), float(evt.x1), float(evt.y1), ax, min_px)
            return (*_view(s), f"사각형 {i + 1} 추가" if i is not None else "너무 작아서 추가하지 않았어요.")

        def on_click(s):
            return (*_view(s), "끌어서 사각형을 그리세요.")

        canvas.submit(on_draw, inputs=[st, default_axis], outputs=outs + [status])
        canvas.click(on_click, inputs=[st], outputs=outs + [status])

        def on_fallback(s, ax, evt: gr.SelectData):
            if not evt.index:
                return (*_view(s, True), "")
            w, h = LB.display(s).size
            msg = LB.two_click_point(s, float(evt.index[0]) / w, float(evt.index[1]) / h, ax, min_px)
            return (*_view(s, True), msg)

        fallback.select(on_fallback, inputs=[st, default_axis], outputs=outs + [status])

        def on_two(s, two):
            s.pending = None
            return (*_view(s, two), "")

        two_click.change(on_two, inputs=[st, two_click], outputs=outs + [status])
        cancel_btn.click(on_two, inputs=[st, two_click], outputs=outs + [status])

        def on_none(s, two):
            return (*_view(s, two), LB.toggle_none(s))

        none_btn.click(on_none, inputs=[st, two_click], outputs=outs + [status])

        def _move(s, idx, two):
            saved = LB.go(s, idx, side)
            return (*_view(s, two), f"저장함: `{saved.name}`" if saved else "")

        prev_btn.click(lambda s, two: _move(s, s.idx - 1, two), inputs=[st, two_click], outputs=outs + [status])
        next_btn.click(lambda s, two: _move(s, s.idx + 1, two), inputs=[st, two_click], outputs=outs + [status])
        jump.input(lambda s, v, two: _move(s, int(v), two), inputs=[st, jump, two_click], outputs=outs + [status])
        demo.load(lambda s: _view(s), inputs=[st], outputs=outs)
    return demo


def build_rate_ui(cfg: dict[str, Any], folder, rater: str, set_name: Optional[str] = None) -> gr.Blocks:
    """사람 평가 모드 (pg.rate): 사진 하나씩 → 위치 위험 1~5 · 좁혀지는 범위 · 신원 위험 1~5. 우리 점수는 안 보여줌."""
    from pg import rate as RT
    side = int((cfg.get("ui", {}) or {}).get("display_max_side", 1400))

    def new_state():
        return RT.start(folder, rater, set_name, side)

    first = new_state()
    loc_choices = [(v, k) for k, v in RT.LOCATION_SCALE.items()]
    id_choices = [(v, k) for k, v in RT.IDENTITY_SCALE.items()]
    range_choices = [(ko, k) for k, ko in RT.RANGES]
    with gr.Blocks(title="privacy-guard 사람 평가") as demo:
        st = gr.State(new_state)
        gr.Markdown("### 사람 평가 모드 · 이 사진을 SNS에 올리면 얼마나 위험할지 느낌대로 골라 주세요  \n"
                    "고를 때·넘길 때마다 자동 저장. 저장: "
                    f"`{RT.ratings_path(first.set_name, first.rater)}` (사진은 읽기만, 복사하지 않음)")
        head = gr.Markdown(RT.header(first))
        with gr.Row():
            prev_btn = gr.Button("◀ 이전", size="sm")
            next_btn = gr.Button("다음 ▶", size="sm", variant="primary")
            todo_btn = gr.Button("안 한 사진으로 ▶▶", size="sm")
            jump = gr.Dropdown(choices=RT.choices(first), value=first.idx, label="사진 목록 (✓ = 완료)", scale=3)
        with gr.Row():
            with gr.Column(scale=3):
                photo = gr.Image(value=RT.display(first), type="pil", interactive=False, show_label=False, height=720)
            with gr.Column(scale=2):
                loc = gr.Radio(choices=loc_choices, label="위치 위험: 이 사진으로 내 위치가 드러나는 정도",
                               elem_classes=["pg-act"])
                rng = gr.Radio(choices=range_choices, label="어디까지 좁혀질 것 같나요?", elem_classes=["pg-act"])
                ide = gr.Radio(choices=id_choices, label="신원 위험: 이 사진으로 내가 누구인지 드러나는 정도",
                               elem_classes=["pg-act"])
                status = gr.Markdown("")

        def _view(s):
            c = s.current
            return (s, RT.header(s), gr.update(choices=RT.choices(s), value=s.idx), RT.display(s),
                    c.get("location"), c.get("range"), c.get("identity"))

        outs = [st, head, jump, photo, loc, rng, ide]

        def _move(s, idx):
            saved = RT.go(s, idx, side)
            return (*_view(s), f"저장함: {saved.name}" if saved else "")

        def _set(s, key, v):
            if v is None:
                return s, RT.header(s), gr.update(choices=RT.choices(s), value=s.idx), ""
            RT.set_value(s, key, v)
            saved = RT.save(s)
            return s, RT.header(s), gr.update(choices=RT.choices(s), value=s.idx), (f"저장함" if saved else "")

        prev_btn.click(lambda s: _move(s, s.idx - 1), inputs=[st], outputs=outs + [status])
        next_btn.click(lambda s: _move(s, s.idx + 1), inputs=[st], outputs=outs + [status])
        todo_btn.click(lambda s: _move(s, RT.next_unrated(s)), inputs=[st], outputs=outs + [status])
        jump.input(lambda s, v: _move(s, int(v)), inputs=[st, jump], outputs=outs + [status])
        loc.input(lambda s, v: _set(s, "location", v), inputs=[st, loc], outputs=[st, head, jump, status])
        rng.input(lambda s, v: _set(s, "range", v), inputs=[st, rng], outputs=[st, head, jump, status])
        ide.input(lambda s, v: _set(s, "identity", v), inputs=[st, ide], outputs=[st, head, jump, status])
        demo.load(_view, inputs=[st], outputs=outs)
    return demo


def launch(demo: gr.Blocks, port: int, **kw) -> Any:
    """127.0.0.1 전용, share 고정 False. allowed_paths는 세션 폴더만."""
    demo.queue(default_concurrency_limit=1)               # GPU 작업은 한 번에 하나
    return demo.launch(server_name=HOST, server_port=port, share=SHARE, allowed_paths=[str(SESSION_ROOT)],
                       max_file_size="30mb", ssr_mode=False, mcp_server=False, css=CSS, show_error=True, **kw)


def main(argv=None) -> None:
    from pg.models import limit_threads
    limit_threads()
    ap = argparse.ArgumentParser(description="privacy-guard 4단계 화면 (127.0.0.1 전용)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-preload", action="store_true", help="모델 미리 불러오기 생략")
    ap.add_argument("--label", default=None, metavar="사진폴더",
                    help="정답 표시 모드 (모델 없음). 정답은 <사진폴더>/../labels/<이름>.json")
    ap.add_argument("--labeler", default=None, help="정답 표시자 이름 (--label 때 필수)")
    ap.add_argument("--rate", default=None, metavar="사진폴더",
                    help="사람 평가 모드 (모델 없음, 사진 폴더는 프로젝트 밖이어도 읽기만). "
                         "결과 outputs/sets/<세트>/ratings/<이름>.json")
    ap.add_argument("--rater", default=None, help="평가자 이름 (--rate 때 필수)")
    ap.add_argument("--set", default=None, help="세트 이름 (기본: 사진 폴더 이름)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    (SESSION_ROOT / L.TMP_NAME).mkdir(parents=True, exist_ok=True)
    report_stale()
    if args.rate:
        from pg import photoset as PS
        from pg import rate as RT
        if not (args.rater or "").strip():
            ap.error("--rate 모드에는 --rater <이름>이 필요해요.")
        try:
            files, skipped = PS.list_set_images(Path(args.rate))
            name = PS.safe_set_name(args.set) if args.set else PS.default_set_name(Path(args.rate))
        except ValueError as e:
            ap.error(str(e))
        print(f"사람 평가 모드: 세트 {name}, 사진 {len(files)}장 (같은 이름 중복 {len(skipped)}개 건너뜀), "
              f"저장 {RT.ratings_path(name, args.rater)}")
        launch(build_rate_ui(cfg, Path(args.rate), args.rater, name), args.port)
        return
    if args.label:
        from pg import label as LB
        from pg.config import PROJECT_ROOT
        if not (args.labeler or "").strip():
            ap.error("--label 모드에는 --labeler <이름>이 필요해요.")
        try:
            ld = LB.check_inside(args.label, PROJECT_ROOT)
            n = len(LB.list_images(args.label))
        except ValueError as e:
            ap.error(str(e))
        print(f"정답 표시 모드: 사진 {n}장, 정답 폴더 {ld}")
        launch(build_label_ui(cfg, args.label, args.labeler), args.port)
        return
    runner = L.Runner(cfg)
    if not args.no_preload:
        print("모델 미리 불러오기…")
        L.preload_models(cfg)
        _ = runner.stages, runner.engines
    launch(build_ui(cfg, runner), args.port)


def report_stale() -> None:
    stale = L.stale_tmp_files()
    if stale:
        print(f"알림: {SESSION_ROOT / L.TMP_NAME} 에 지난 임시 파일 {len(stale)}개가 남아 있어요 (자동으로 지우지 않음):")
        for p in stale[:20]:
            print(f"  {p}")
        if len(stale) > 20:
            print(f"  … 외 {len(stale) - 20}개")


if __name__ == "__main__":
    main()
