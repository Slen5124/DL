"""5단계 LoRA 학습 (파드, GPU). nohup으로 실행하고 로그를 본다.

    nohup python scripts/lora_train.py > outputs/lora/korean_v1/train.log 2>&1 &
    python scripts/lora_train.py --steps 50      # 빠른 확인 (저장·검증 그림까지 한 번)

설정 configs/default.yaml lora.train. 가중치 models/lora/korean_v1/step_XXXX/ + final/(마지막 단계 복사),
검증 그림 outputs/lora/korean_v1/val_step_XXXX.jpg, 요약 outputs/run_log.txt 한 줄.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pg.config import load_config  # noqa: E402
from pg.lora import train as T  # noqa: E402


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", type=int, default=None, help="총 단계 덮어쓰기 (빠른 확인용)")
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--out-dir", default=None, help="가중치 폴더 덮어쓰기 (빠른 확인은 다른 곳에)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    t = cfg["lora"]["train"]
    if a.save_every:
        t["save_every"] = a.save_every
    elif a.steps:
        t["save_every"] = a.steps
    if a.out_dir:
        t["out_dir"] = a.out_dir
    from pg.models import limit_threads
    limit_threads()
    try:
        r = T.train(cfg, log=log, steps=a.steps)
        line = (f"lora_train 단계 {r['steps']} 샘플 {r['samples']} 손실(최근100) {r['loss100']} "
                f"{r['minutes']}분 final {r['final']}")
    except Exception as ex:
        line = f"lora_train 실패: {type(ex).__name__}: {' '.join(str(ex).split())[:300]}"
        log(line)
        with open(ROOT / "outputs" / "run_log.txt", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%m%d_%H%M} {line}\n")
        raise
    log(line)
    with open(ROOT / "outputs" / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%m%d_%H%M} {line}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
