"""파드에서 SAM 윤곽 마스크 빠른 확인 (합성 이미지만, 개인정보 없음).

    python scripts/smoke_sam.py                 # config sam.model (기본 facebook/sam-vit-huge)
    python scripts/smoke_sam.py --model facebook/sam-vit-base

합성 사진(벽 + 모서리 둥근 간판 + 글자 줄)에서 간판 상자를 SAM에 넣어 윤곽 → 품질 검사 → 결과를
outputs/smoke_sam/ (원본, 윤곽 겹친 그림) 에 저장하고 outputs/run_log.txt에 한 줄 남긴다.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from pg.config import load_config  # noqa: E402
from pg.schema import Element, TextLine  # noqa: E402
from pg.segment import clean_outline  # noqa: E402


def synth() -> tuple[np.ndarray, Element]:
    W, H = 1600, 1200
    img = Image.new("RGB", (W, H), (190, 185, 175))
    d = ImageDraw.Draw(img)
    for y in range(0, H, 60):                                          # 벽돌 무늬
        d.line([0, y, W, y], fill=(170, 160, 150), width=3)
    sign = [520, 380, 1080, 620]
    d.rounded_rectangle(sign, radius=40, fill=(30, 70, 160), outline=(240, 240, 240), width=8)
    d.rectangle([600, 460, 1000, 540], fill=(250, 250, 250))           # 글자 줄 자리 (흰 띠)
    box = [480, 340, 1120, 660]                                       # 탐지 상자 (간판보다 조금 큼)
    line = TextLine([[600, 460], [1000, 460], [1000, 540], [600, 540]], "SAMPLE", 0.9, False, "")
    return np.asarray(img), Element(1, "shop_sign", "grounding_dino", box, 0.7, text_lines=[line])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = load_config()
    model = args.model or cfg["sam"]["model"]
    from pg.models import device_name, sam_segment
    rgb, e = synth()
    t0 = time.perf_counter()
    (masks, scores), = sam_segment(model, rgb, [e.bbox])
    t_first = time.perf_counter() - t0
    t1 = time.perf_counter()
    sam_segment(model, rgb, [e.bbox] * 8)
    t_eight = time.perf_counter() - t1
    m, note = clean_outline(masks, scores, e, cfg)
    out = ROOT / "outputs" / "smoke_sam"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out / "synth.jpg", quality=92)
    vis = rgb.copy()
    if m is not None:
        vis[m] = (0.5 * vis[m] + 0.5 * np.array([255, 80, 0])).astype(np.uint8)
    Image.fromarray(vis).save(out / "outline.jpg", quality=92)
    try:
        import torch
        mem = f"GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if torch.cuda.is_available() else "CPU"
    except ImportError:
        mem = "-"
    box_area = (e.bbox[2] - e.bbox[0]) * (e.bbox[3] - e.bbox[1])
    fill = f"{m.sum() / box_area * 100:.0f}%" if m is not None else "-"
    line = (f"== {datetime.now():%Y-%m-%d %H:%M} | SAM 확인 | {device_name()} | {model} | 점수 "
            f"{', '.join(f'{s:.2f}' for s in scores)} | {note} | 상자 대비 {fill} | 첫 호출 {t_first:.1f}s, "
            f"상자 8개 {t_eight:.2f}s | {mem} | {out} ==")
    print(line)
    with open(ROOT / "outputs" / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
