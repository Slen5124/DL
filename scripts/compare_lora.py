"""5단계 비교: 기본 SD vs LoRA 단계별 (파드, GPU). 같은 시드·같은 마스크.

    # 숫자: 검증 장면 간판 글자 영역 100개 '새로 생성' → 가짜 글자 검사 탈락률 표 (기본 vs 각 단계)
    python scripts/compare_lora.py --metric
    # 사진: 2단계 사진 폴더의 요소 id, 또는 원본 좌표 상자 (여러 개 가능)
    python scripts/compare_lora.py --region outputs/analyze_XXXX/photo_a:3 --region outputs/analyze_XXXX/photo_b:box=100,200,400,300
    # 옵션: --scale 1.0 (LoRA 세기, 기본 config process.replace.lora_scale 0.8)  --no-redact  --regions 100
    # 단계 고르기: --steps 2000 (쉼표로 여러 개) --no-base (기본 SD 빼기). 시드는 영역 번호로 정해져 나눠 돌려도 같은 조건
    # 발표용: --showcase 1500 → 기본 SD와 그 단계만 돌려 '기본 가짜 글자 vs LoRA 빈 간판' 영역 8개 한 장 (showcase.jpg)

결과 outputs/lora/compare/MMDD_HHMM/ (fail_rate.md·json, metric_examples.jpg, region_01_side.jpg, region_01_steps.jpg …),
요약 outputs/run_log.txt 한 줄. 사진 파일 이름은 번호만 (원래 사진 이름은 regions.json에만).
LoRA 클래스 규칙(process.replace.lora_classes)은 처리와 같다: 얼굴 등은 LoRA 열도 기본 SD.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pg.lora.logutil import make_logger  # noqa: E402

from PIL import Image  # noqa: E402

from pg.config import load_config, project_path  # noqa: E402
from pg.lora import compare as C  # noqa: E402
from pg.lora.train import grid  # noqa: E402


log = make_logger()          # main에서 --log가 있으면 파일에도


def real_engine_factory(cfg):
    from pg.models import sd_inpaint
    from pg.process.ops import sd_memory_opts
    r = cfg["process"]["replace"]

    def make(lora):
        return lambda image, mask, prompt, negative, seeds: sd_inpaint(
            r.get("model"), image, mask, prompt, negative, seeds, int(r.get("steps", 30)),
            float(r.get("guidance", 7.5)), lora, float(r.get("lora_scale", 1.0)),
            safety_checker=bool(r.get("safety_checker", False)), share=bool(r.get("share_pipeline", False)),
            opts=sd_memory_opts(cfg))
    return make


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--metric", action="store_true", help="검증 영역 가짜 글자 탈락률 표")
    ap.add_argument("--regions", type=int, default=None, help="탈락률에 쓸 영역 수 (기본 config lora.data.val_regions)")
    ap.add_argument("--region", action="append", default=[], help="사진폴더:요소id 또는 사진폴더:box=x0,y0,x1,y1")
    ap.add_argument("--cls", default=None, help="--region 상자의 클래스 (기본 manual_region, 요소는 요소 클래스)")
    ap.add_argument("--lora-dir", default=None, help="단계 폴더들이 있는 곳 (기본 config lora.train.out_dir)")
    ap.add_argument("--scale", type=float, default=None, help="LoRA 세기 (기본 process.replace.lora_scale)")
    ap.add_argument("--steps", default=None, help="비교할 LoRA 단계만 (예: 2000 또는 500,1500)")
    ap.add_argument("--no-base", action="store_true", help="기본 SD 빼기 (--metric)")
    ap.add_argument("--showcase", type=int, default=None, help="발표용 그림: 기본 SD vs 이 단계 (--metric 포함)")
    ap.add_argument("--showcase-n", type=int, default=8, help="발표용 그림 영역 수")
    ap.add_argument("--warn-gb", type=float, default=7.0, help="모델 시작 때 GPU 사용이 이보다 크면 경고")
    ap.add_argument("--no-redact", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None, help="로그 파일 (UTF-8, 백그라운드 실행용)")
    a = ap.parse_args()
    global log
    log = make_logger(a.log)
    if a.showcase is not None:
        a.metric, a.steps, a.no_base = True, str(a.showcase), False
    if not a.metric and not a.region:
        ap.error("--metric, --showcase, --region 중 하나는 필요")

    cfg = load_config(a.config)
    if a.scale is not None:
        cfg["process"]["replace"]["lora_scale"] = a.scale
    scale = cfg["process"]["replace"].get("lora_scale")
    lora_dir = project_path(a.lora_dir or cfg["lora"]["train"]["out_dir"])
    found = C.step_models(lora_dir)
    if len(found) == 1:
        log(f"{lora_dir}에 step_*/ 가중치 없음 → 기본 SD만 비교")
    models = C.select_models(found, C.parse_steps(a.steps), not a.no_base)
    if not models:
        ap.error(f"{lora_dir}에 고른 단계({a.steps})가 없음")
    log("모델: " + ", ".join(f"{k}" for k, _ in models) + f" (LoRA 세기 {scale})")
    out = Path(a.out) if a.out else project_path(C.ccfg(cfg).get("out_dir", "outputs/lora/compare")) / f"{datetime.now():%m%d_%H%M}"
    out.mkdir(parents=True, exist_ok=True)
    from pg.models import limit_threads
    limit_threads()
    make = real_engine_factory(cfg)
    from pg.models import gpu_memory_gb, release_sd_inpaint
    summary = []

    if a.metric:
        from pg.models import text_det_batch
        data_dir = project_path(cfg["lora"]["data"]["out_dir"])
        n = a.regions or int(cfg["lora"]["data"].get("val_regions", 100))
        regions = C.load_val_regions(data_dir, n)
        log(f"탈락률: 검증 영역 {len(regions)}개 × 모델 {len(models)}개")
        imgs: dict = {}
        res = C.fail_rates(regions, models, make, lambda x: text_det_batch(x, cfg.get("ocr", {})), cfg,
                           log=log, keep_images=imgs, release=release_sd_inpaint, gpu_mem=gpu_memory_gb,
                           warn_gb=a.warn_gb)
        release_sd_inpaint()
        table = C.rate_table(res)
        print(table, flush=True)
        (out / "fail_rate.md").write_text(f"LoRA 세기 {scale}, 시드 {C.ccfg(cfg).get('seed')}+i\n\n{table}\n",
                                          encoding="utf-8")
        (out / "fail_rate.json").write_text(json.dumps(
            [{"label": r.label, "n": r.n, "fake_fail": r.fake_fail, "fail_rate": r.fail_rate, "flat": r.flat,
              "per_region": r.per_region} for r in res], ensure_ascii=False, indent=1), encoding="utf-8")
        from pg.lora.data import overlay
        rows = [[Image.fromarray(overlay(img, m))] + [Image.fromarray(imgs[k][i]) for k, _ in models]
                for i, (_, img, m) in enumerate(regions[:8])]
        grid(rows, ["input + mask"] + [k for k, _ in models]).save(out / "metric_examples.jpg", quality=88)
        summary.append("탈락률 " + ", ".join(f"{r.label} {r.fail_rate:.0%}" for r in res))
        if a.showcase is not None and len(res) == 2:
            base, lo = res
            picks = C.pick_showcase(base, lo, a.showcase_n)
            sheet = C.showcase_sheet(regions, picks, imgs[base.label], imgs[lo.label], lo.label, cfg,
                                     base_rate=base.fail_rate, lora_rate=lo.fail_rate)
            sheet.save(out / "showcase.jpg", quality=92)
            (out / "showcase.json").write_text(json.dumps(
                [{"region": i, "scene_id": regions[i][0].get("scene_id"),
                  "base_fake_area": base.per_region[i]["fake_area"], "lora_fake_area": lo.per_region[i]["fake_area"]}
                 for i in picks], ensure_ascii=False, indent=1), encoding="utf-8")
            log(f"발표용 그림: 영역 {len(picks)}개 (기본 탈락·LoRA 통과 우선) → {out / 'showcase.jpg'}")
            summary.append(f"발표용 {len(picks)}개")

    index = []
    for k, spec in enumerate(a.region, 1):
        try:
            adir, eid, box = C.parse_region_spec(spec)
            pr = C.load_photo_region(adir, eid, box, cfg, a.cls)
            r = C.compare_photo(pr, models, make, cfg, int(C.ccfg(cfg).get("seed", 2024)), redact=not a.no_redact,
                                release=release_sd_inpaint)
        except Exception as ex:
            log(f"영역 {spec} 실패: {type(ex).__name__}: {ex}")
            index.append({"n": k, "spec": spec, "error": str(ex)})
            continue
        r["side"].save(out / f"region_{k:02d}_side.jpg", quality=92)
        r["steps"].save(out / f"region_{k:02d}_steps.jpg", quality=92)
        index.append({"n": k, "spec": spec, "class": pr.cls, "lora_used": r["lora_used"]})
        log(f"영역 {k}: {pr.cls} {'LoRA 사용' if r['lora_used'] else 'LoRA 안 씀(클래스 규칙)'} → region_{k:02d}_*.jpg")
    if a.region:
        (out / "regions.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
        summary.append(f"사진 영역 {sum(1 for i in index if 'error' not in i)}/{len(index)}")

    line = f"compare_lora {' / '.join(summary)} (세기 {scale}) → {out}"
    log(line)
    with open(ROOT / "outputs" / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%m%d_%H%M} {line}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
