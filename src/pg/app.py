"""4단계: 사진 한 장 → 분석 → 처리할 곳 고르기 → 처리 (Gradio 6.32).

    python -m pg.app                    # 모델을 미리 불러온 뒤 http://127.0.0.1:7860
    python -m pg.app --no-preload       # 빠르게 띄우기 (첫 분석·처리 때 모델 로드)

- 127.0.0.1에만 연다. 공개 링크(share)는 쓰지 않는다 (코드에 고정, 옵션 없음, GRADIO_SHARE 무시).
- 올린 사진·결과는 outputs/ui_sessions/<시각>/ 에만, gradio 임시 파일은 outputs/ui_sessions/_gradio_tmp 에만.
- 글자 원문·정보 값은 '원문 보기'를 켰을 때만 화면에 나온다.
로직은 pg.ui_logic (테스트 대상), 이 파일은 화면 배치와 이벤트 연결만.
"""
from __future__ import annotations

from pg.ui_logic import SESSION_ROOT, setup_env

setup_env()                                # gradio import 전에: 임시 폴더·사용 통계 끄기·공개 링크 환경변수 무시

import argparse  # noqa: E402
from typing import Any, Optional  # noqa: E402

import gradio as gr  # noqa: E402

from pg import ui_logic as L  # noqa: E402
from pg.config import load_config  # noqa: E402

HOST = "127.0.0.1"
SHARE = False
CSS = """
.pg-card {border:1px solid #ddd; border-radius:8px; padding:6px; margin-bottom:6px}
.pg-review {border-left:5px solid #f08c00}
"""


def _scores_html(sess: Optional[L.Session], cfg: dict[str, Any]) -> str:
    if sess is None:
        return ""
    bands = cfg.get("bands", {}) or {}
    exp = L.expected_scores(sess, cfg)
    return "".join(L.gauge_html(ko, float((sess.scores.get(ax) or {}).get("score", 0.0)), exp.get(ax), bands)
                   for ax, ko in (("location", "위치 노출"), ("identity", "신원 노출")))


def _reasons_md(sess: Optional[L.Session], show: bool) -> str:
    if sess is None:
        return ""
    lines = L.reason_lines(sess.scores, show)
    return "**근거 상위**\n\n" + ("\n".join(f"- {l}" for l in lines) if lines else "- 없음")


def _result_md(sess: Optional[L.Session], show: bool) -> str:
    lines = L.result_lines(sess, show) if sess is not None else []
    return "\n".join(f"- {l}" for l in lines)


def _status(sess: Optional[L.Session]) -> str:
    if sess is None:
        return "사진을 올리고 **분석**을 누르세요."
    head = f"세션 `{sess.dir.name}` · 처리 단위 {sess.round}"
    if sess.new_found_round:
        head += " · **처리 후 새로 발견된 요소** (처리된 사진 기준으로 이어서 처리)"
    return head


def build_ui(cfg: dict[str, Any], runner: L.Runner) -> gr.Blocks:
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
                over = gr.Image(label="요소 (상자를 누르면 유지 ↔ 처리)", type="pil", interactive=False,
                                buttons=["fullscreen"])
            with gr.Column(scale=2):
                gauges = gr.HTML()
                reasons = gr.Markdown()

                @gr.render(inputs=[sess, show_text], triggers=[sess.change, show_text.change])
                def cards(s: Optional[L.Session], show: bool):
                    if s is None:
                        return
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
                            dd = gr.Dropdown(choices=[(L.ACTION_LABELS.get(a, a), a) for a in r["allowed"]],
                                             value=r["action"], label="처리", key=f"act-{s.round}-{r['id']}")
                            dd.change(lambda st, v, eid=r["id"]: _set(st, eid, v), inputs=[sess, dd],
                                      outputs=[sess, over, gauges])

        process_btn = gr.Button("처리", variant="primary")
        with gr.Row():
            compare = gr.Image(label="전후 비교", type="filepath", interactive=False)
            with gr.Column():
                result = gr.Markdown()
                download = gr.DownloadButton("결과 사진 내려받기 (원본 해상도, 메타데이터 없음)", visible=False)
        with gr.Row():
            confirm = gr.Checkbox(label="정말 지울게요", value=False)
            delete_btn = gr.Button("세션 파일 지우기", variant="stop")

        # ---------- 이벤트 ----------
        def _view(s):
            return s, (L.overlay(s) if s else None), _scores_html(s, cfg)

        def _set(s, eid, v):
            if s is not None:
                L.set_action(s, eid, v)
            return _view(s)

        def on_analyze(path, show, progress=gr.Progress()):
            if not path:
                raise gr.Error("사진을 먼저 올리세요.")
            progress(0.1, desc="분석 중 (탐지·글자 읽기·점수)")
            s = L.start_session(path, runner.stages, cfg)
            s_, ov, g = _view(s)
            return s_, ov, g, _reasons_md(s, show), _status(s), None, "", gr.update(visible=False)

        analyze_btn.click(on_analyze, inputs=[upload, show_text],
                          outputs=[sess, over, gauges, reasons, status, compare, result, download])

        def on_click(s, evt: gr.SelectData):
            if s is None or not evt.index:
                return _view(s)
            eid = L.element_at(float(evt.index[0]), float(evt.index[1]), s.elements)
            if eid is not None:
                L.toggle(s, eid, cfg)
            return _view(s)

        over.select(on_click, inputs=[sess], outputs=[sess, over, gauges])

        def on_show(s, show):
            return _reasons_md(s, show), _result_md(s, show)

        show_text.change(on_show, inputs=[sess, show_text], outputs=[reasons, result])

        def on_process(s, f, show, progress=gr.Progress()):
            if s is None:
                raise gr.Error("먼저 분석하세요.")
            L.run_process(s, cfg, runner.engines, fast=f, progress=lambda v, m: progress(v, desc=m))
            s_, ov, g = _view(s)
            return (s_, ov, g, _reasons_md(s, show), _status(s), str(s.last["compare"]), _result_md(s, show),
                    gr.update(value=str(s.last["safe"]), visible=True))

        process_btn.click(on_process, inputs=[sess, fast, show_text],
                          outputs=[sess, over, gauges, reasons, status, compare, result, download])

        def on_delete(s, ok):
            if s is None:
                return s, None, "", "", _status(None), None, "", gr.update(visible=False), False
            if not ok:
                raise gr.Error("'정말 지울게요'를 먼저 체크하세요.")
            removed = L.delete_session(s)
            gr.Info(f"지웠어요: 세션 폴더와 임시 파일 {len(removed)}개")
            return None, None, "", "", _status(None), None, "", gr.update(visible=False), False

        delete_btn.click(on_delete, inputs=[sess, confirm],
                         outputs=[sess, over, gauges, reasons, status, compare, result, download, confirm])
    return demo


def main(argv=None) -> None:
    from pg.models import limit_threads
    limit_threads()
    ap = argparse.ArgumentParser(description="privacy-guard 4단계 화면 (127.0.0.1 전용)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-preload", action="store_true", help="모델 미리 불러오기 생략")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    (SESSION_ROOT / L.TMP_NAME).mkdir(parents=True, exist_ok=True)
    stale = L.stale_tmp_files()
    if stale:
        print(f"알림: {SESSION_ROOT / L.TMP_NAME} 에 지난 임시 파일 {len(stale)}개가 남아 있어요 (자동으로 지우지 않음):")
        for p in stale[:20]:
            print(f"  {p}")
        if len(stale) > 20:
            print(f"  … 외 {len(stale) - 20}개")
    runner = L.Runner(cfg)
    if not args.no_preload:
        print("모델 미리 불러오기…")
        L.preload_models(cfg)
        _ = runner.stages, runner.engines
    demo = build_ui(cfg, runner)
    demo.queue(default_concurrency_limit=1)               # GPU 작업은 한 번에 하나
    demo.launch(server_name=HOST, server_port=args.port, share=SHARE, allowed_paths=[str(SESSION_ROOT)],
                max_file_size="30mb", ssr_mode=False, mcp_server=False, css=CSS, show_error=True)


if __name__ == "__main__":
    main()
