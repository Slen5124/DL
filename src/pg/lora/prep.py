"""5단계 학습 데이터 만들기 전체 흐름 (scripts/lora_prep.py가 부름). 엔진을 바꿔 끼우면 PC에서 가짜로 끝까지 돈다.

out_dir(data_ext/lora/korean_v1)/
  images/ masks/ targets/       학습 샘플
  manifest.jsonl                샘플 한 줄씩
  stats.json                    장면 수, A/B 개수, 버린 수(사유별), 라플라시안 분산 분위수, 설정
  split.json                    학습·검증·버퍼 장면 ID (검증·버퍼는 학습에 절대 안 씀)
  val/ val.jsonl                검증 장면의 간판 글자 영역 (학습 중 검증 그림·비교 탈락률)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw

from pg.config import project_path
from pg.lora import data as D


def _log_default(msg: str) -> None:
    print(msg, flush=True)


def scan_scenes(cfg: dict[str, Any], log: Callable[[str], None] = _log_default
                ) -> tuple[dict[str, Path], dict[str, list[D.TextBox]], dict[str, Any]]:
    """장면 경로·글자 표를 읽고 짧은 변 min_short 미만을 뺀다 → (경로, 글자, 정보)."""
    d = D.dcfg(cfg)
    gdir = project_path(d.get("gist_dir", "data_ext/gist/GIST_Signboard"))
    text_csv = next(iter(sorted(gdir.glob("text.v*.csv"))), None)
    if text_csv is None:
        raise FileNotFoundError(f"{gdir}: text.v*.csv 없음 → scripts/gist_download.py 먼저")
    texts = D.load_texts(text_csv)
    paths = D.scene_paths(gdir, gdir / "scene.csv")
    log(f"장면 이미지 {len(paths)}장, 글자 표 {sum(len(v) for v in texts.values())}줄 ({len(texts)}장면) ← {text_csv.name}")
    min_short = int(d.get("min_short", 720))
    exif = bool(d.get("exif_transpose", False))
    keep: dict[str, Path] = {}
    small = 0
    for sid, p in paths.items():
        try:
            with Image.open(p) as im:
                w, h = im.size
                if exif and (im.getexif() or {}).get(0x0112, 1) in (5, 6, 7, 8):
                    w, h = h, w
        except Exception:
            small += 1
            continue
        if min(w, h) < min_short:
            small += 1
            continue
        keep[sid] = p
    info = {"scenes_found": len(paths), "scenes_small_or_bad": small, "scenes_ok": len(keep),
            "text_csv": text_csv.name, "scenes_with_text": sum(1 for s in keep if texts.get(s))}
    log(f"짧은 변 {min_short} 미만·읽기 실패 제외 {small}장 → {len(keep)}장")
    return keep, texts, info


def make_split(ids, cfg: dict[str, Any]) -> dict[str, list[str]]:
    d = D.dcfg(cfg)
    train, val, buf = D.split_scenes(list(ids), int(d.get("val_scenes", 300)), int(d.get("val_buffer", 30)))
    used = D.evenly_pick(train, int(d.get("max_scenes", 3000) or len(train)))
    return {"train_all": train, "train_used": used, "val": val, "buffer": buf}


def draw_polys(img: Image.Image, texts, max_side: int = 1280) -> Image.Image:
    f = min(1.0, max_side / max(img.size))
    out = img.resize((max(1, int(img.width * f)), max(1, int(img.height * f))))
    d = ImageDraw.Draw(out)
    for t in texts:
        d.polygon([(x * f, y * f) for x, y in t.poly], outline=(255, 0, 80), width=3)
    return out


def run_prep(cfg: dict[str, Any], eng: D.PrepEngines, limit: Optional[int] = None, check: int = 6,
             log: Callable[[str], None] = _log_default) -> dict[str, Any]:
    d = D.dcfg(cfg)
    t0 = time.time()
    out_dir = project_path(d.get("out_dir", "data_ext/lora/korean_v1"))
    check_dir = project_path(d.get("check_dir", "outputs/lora/korean_v1/prep_check"))
    out_dir.mkdir(parents=True, exist_ok=True)
    check_dir.mkdir(parents=True, exist_ok=True)
    exif = bool(d.get("exif_transpose", False))
    q = int(d.get("jpeg_quality", 95))

    paths, texts, info = scan_scenes(cfg, log)
    split = make_split(paths.keys(), cfg)
    (out_dir / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"나누기: 학습 후보 {len(split['train_all'])}장 중 {len(split['train_used'])}장 사용, "
        f"검증 {len(split['val'])}장, 버퍼 {len(split['buffer'])}장 (장면 ID 순서, 검증·버퍼는 학습 제외)")
    leak = set(split["train_used"]) & (set(split["val"]) | set(split["buffer"]))
    assert not leak, f"검증 장면이 학습에 섞임: {sorted(leak)[:5]}"

    # 확인용: 글자 다각형이 맞는 자리에 있는지 (EXIF 회전 판단)
    for sid in D.evenly_pick(split["train_used"], check):
        draw_polys(D.load_scene(paths[sid], exif), texts.get(sid, [])).save(check_dir / f"polys_{sid}.jpg", quality=85)

    rng = np.random.default_rng(int(d.get("seed", 0)))
    stats = D.PrepStats()
    lo, hi = d.get("samples_per_scene", [3, 4])
    scenes = split["train_used"][:limit] if limit else split["train_used"]
    rows: list[dict[str, Any]] = []
    shown: list[D.Sample] = []
    blur_shown = 0
    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as mf:
        for i, sid in enumerate(scenes):
            try:
                img = D.load_scene(paths[sid], exif)
                samples = D.prepare_scene(img, texts.get(sid, []), int(rng.integers(int(lo), int(hi) + 1)),
                                          eng, cfg, rng, stats)
            except Exception as ex:                      # 장면 하나 실패는 건너뛰고 계속
                stats.drop("scene_error")
                log(f"  장면 실패 {sid}: {type(ex).__name__}: {ex}")
                continue
            for k, s in enumerate(samples):
                row = D.save_sample(s, out_dir, f"{sid}_{k}", q)
                row["scene_id"] = sid
                rows.append(row)
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                if len(shown) < 16 and (s.kind == "B" or len(shown) % 2 == 0):
                    shown.append(s)
            if (i + 1) % 50 == 0 or i + 1 == len(scenes):
                el = time.time() - t0
                eta = el / (i + 1) * (len(scenes) - i - 1)
                log(f"  장면 {i + 1}/{len(scenes)}  샘플 A {stats.samples['A']} B {stats.samples['B']}  "
                    f"버림 {sum(stats.dropped.values())}  {el / 60:.1f}분 경과, 남은 {eta / 60:.1f}분")
    if shown:
        D.sample_sheet(shown).save(check_dir / "samples.jpg", quality=85)

    if stats.blur_examples:                               # 버린 흐린 영역 (기준값이 맞는지 눈으로)
        cell = 192
        sheet = Image.new("RGB", (cell * 4, cell * ((len(stats.blur_examples) + 3) // 4)), (255, 255, 255))
        for k, ex in enumerate(stats.blur_examples):
            sheet.paste(Image.fromarray(ex).resize((cell, cell)), ((k % 4) * cell, (k // 4) * cell))
        sheet.save(check_dir / "blur_dropped.jpg", quality=85)

    # 검증 영역
    vdir = out_dir / "val"
    vdir.mkdir(exist_ok=True)
    vrows = []
    vrng = np.random.default_rng(int(d.get("seed", 0)) + 1)
    n_val = int(d.get("val_regions", 100))
    for sid in split["val"]:
        if len(vrows) >= n_val:
            break
        try:
            r = D.val_region(D.load_scene(paths[sid], exif), texts.get(sid, []), cfg, vrng)
        except Exception:
            r = None
        if r is None:
            continue
        c, m, cb = r
        i = len(vrows)
        Image.fromarray(c).save(vdir / f"{i:03d}_image.png")
        Image.fromarray(m.astype(np.uint8) * 255, "L").save(vdir / f"{i:03d}_mask.png")
        vrows.append({"i": i, "scene_id": sid, "image": f"val/{i:03d}_image.png", "mask": f"val/{i:03d}_mask.png",
                      "crop_box": cb, "mask_frac": round(float(m.mean()), 4)})
    with open(out_dir / "val.jsonl", "w", encoding="utf-8") as f:
        for r in vrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = stats.summary()
    summary.update(info)
    summary.update({"train_used": len(split["train_used"]), "processed": len(scenes), "val_scenes": len(split["val"]),
                    "buffer": len(split["buffer"]), "val_regions": len(vrows),
                    "minutes": round((time.time() - t0) / 60, 1), "out_dir": str(out_dir),
                    "config": {k: v for k, v in d.items()}})
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (check_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def summary_line(s: dict[str, Any]) -> str:
    dr = ", ".join(f"{k} {v}" for k, v in s.get("dropped", {}).items()) or "없음"
    return (f"lora_prep 장면 {s.get('processed')}/{s.get('scenes_ok')} 샘플 A {s['samples']['A']} B {s['samples']['B']} "
            f"(합 {s['total']}) 버림[{dr}] 검증영역 {s.get('val_regions')} lap_var {s.get('lap_var')} {s.get('minutes')}분")


# ---------------- 실제 엔진 (파드) ----------------

def real_engines(cfg: dict[str, Any], allow_telea: bool = False,
                 log: Callable[[str], None] = _log_default) -> D.PrepEngines:
    from pg.models import paddle_ocr_batch, text_det_batch, yunet_detect
    from pg.process.ops import make_erase_engine
    erase, status = make_erase_engine(cfg)
    log(f"지우기 엔진: {status}")
    if not status.startswith("lama") and not allow_telea:
        raise RuntimeError("LaMa를 쓸 수 없음 (B 정답이 Telea가 됨) → python scripts/download_models.py --only-lama")
    o = cfg.get("ocr", {}) or {}
    fth = float(cfg["classes"]["face"]["det_threshold"])
    fcfg = cfg.get("face", {}) or {}

    def faces(rgb: np.ndarray) -> list[list[float]]:
        h, w = rgb.shape[:2]
        f = min(1.0, 1280 / max(h, w))
        small = np.asarray(Image.fromarray(rgb).resize((max(1, int(w * f)), max(1, int(h * f))))) if f < 1 else rgb
        bgr = np.ascontiguousarray(small[:, :, ::-1])
        res = yunet_detect(fcfg.get("model", "models/yunet.onnx"), bgr, fth, fcfg.get("nms", 0.3), fcfg.get("top_k", 50))
        return [[v / f for v in b] for b, _, _ in res]

    return D.PrepEngines(text_det=lambda imgs: text_det_batch(imgs, o), ocr=lambda imgs: paddle_ocr_batch(imgs, o),
                         erase=erase, faces=faces)
