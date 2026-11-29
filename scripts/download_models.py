"""Less 버전에 필요한 공개 가중치를 미리 받아둔다 (HF_HOME 캐시 + models/ 폴더).

    python scripts/download_models.py              # 전부
    python scripts/download_models.py --skip-sd    # SD 1.5 인페인팅 빼고
    python scripts/download_models.py --only-lama  # LaMa(지우기) 가중치만
    python scripts/download_models.py --only-sam   # SAM(윤곽 마스크) 가중치만 (config sam.model, 기본 sam-vit-huge 약 2.5GB)
    python scripts/download_models.py --only-sam --config configs/laptop_app.yaml   # 노트북: sam-vit-base (약 0.4GB)
    python scripts/download_models.py --only-lora  # 5단계 LoRA 학습·비교에 필요한 것만: SD 1.5 인페인팅 fp16, LaMa, YuNet,
                                                   # PaddleOCR 글자 위치 찾기·한국어 읽기 (paddle_cache/, 설치돼 있으면)
    python scripts/download_models.py --only-analyze  # 2단계 분석(점수)용만: G-DINO tiny·CLIP B/16(safetensors만, 약 1.3GB),
                                                      # YuNet, PaddleOCR. SAM 빼고 (노트북 configs/laptop_analyze.yaml)

PaddleOCR 한국어 모델은 OCR을 처음 실행할 때 자동으로 받는다 (paddle_cache/).
LaMa는 models/big-lama.pt 로 받고, config process.erase 의 sha256(없으면 md5)과 비교한다.
해시가 다르면 3단계에서 LaMa를 쓰지 않고 OpenCV Telea로 대체한다.
저장소 이름은 바뀔 수 있으니 실패하면 메시지에 나온 이름을 Hugging Face에서 확인할 것.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

HF_MODELS = [
    # (설명, 저장소, 받을 파일 패턴 또는 None=전부)
    ("Grounding DINO tiny (위험물 탐지)", "IDEA-Research/grounding-dino-tiny", None),
    ("CLIP ViT-B/16 (재분류·창밖)", "openai/clip-vit-base-patch16",
     ["*.json", "*.txt", "*.safetensors", "pytorch_model.bin"]),
]
# 2단계 분석용 (safetensors만 — pytorch_model.bin 중복을 받지 않게)
ANALYZE_MODELS = [
    ("Grounding DINO tiny (위험물 탐지)", "IDEA-Research/grounding-dino-tiny", ["*.json", "*.txt", "*.safetensors"]),
    # CLIP 기본 버전에는 safetensors가 없고 pytorch_model.bin만 있음 (약 600MB)
    ("CLIP ViT-B/16 (재분류·창밖)", "openai/clip-vit-base-patch16", ["*.json", "*.txt", "*.safetensors", "pytorch_model.bin"]),
]
SD_MODEL = ("SD 1.5 인페인팅 fp16 (교체)", "stable-diffusion-v1-5/stable-diffusion-inpainting",
            ["*.json", "*.txt", "*fp16.safetensors"])

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


def fetch_hf(desc: str, repo: str, patterns) -> bool:
    from huggingface_hub import snapshot_download
    print(f"- {desc}: {repo}")
    try:
        path = snapshot_download(repo_id=repo, allow_patterns=patterns)
        print(f"  완료 → {path}")
        return True
    except Exception as ex:
        print(f"  실패: {ex}")
        return False


CONFIG = [None]          # --config (extends 포함, pg.config.load_config). 없으면 configs/default.yaml


def sam_model_id() -> str:
    if CONFIG[0]:
        sys.path.insert(0, str(ROOT / "src"))
        from pg.config import load_config
        cfg = load_config(CONFIG[0])
    else:
        cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")) or {}
    return str((cfg.get("sam", {}) or {}).get("model", "facebook/sam-vit-huge"))


def fetch_sam() -> bool:
    """SAM 1 (transformers SamModel). safetensors가 있으면 그것만, 없으면 pytorch_model.bin."""
    from huggingface_hub import snapshot_download
    repo = sam_model_id()
    print(f"- SAM (윤곽 마스크): {repo}")
    try:
        path = Path(snapshot_download(repo_id=repo, allow_patterns=["*.json", "*.txt", "*.safetensors"]))
        if not list(path.glob("*.safetensors")):
            print("  safetensors 없음 → pytorch_model.bin 받기")
            path = Path(snapshot_download(repo_id=repo, allow_patterns=["*.json", "*.txt", "*.bin"]))
        print(f"  완료 → {path}")
        return True
    except Exception as ex:
        print(f"  실패: {ex}")
        return False


def fetch_yunet() -> bool:
    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / "yunet.onnx"
    print("- YuNet (얼굴)")
    if out.exists() and out.stat().st_size > 100_000:
        print(f"  이미 있음 → {out}")
        return True
    try:
        urllib.request.urlretrieve(YUNET_URL, out)
        print(f"  완료 → {out}")
        return True
    except Exception as ex:
        print(f"  실패: {ex}\n  opencv_zoo 저장소에서 face_detection_yunet onnx 파일을 받아 {out} 에 두세요.")
        return False


def _hashes(path: Path) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def fetch_lama() -> bool:
    """LaMa TorchScript 가중치 → models/big-lama.pt, 해시 확인 결과 출력."""
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    e = cfg["process"]["erase"]
    out = ROOT / e.get("model", "models/big-lama.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"- LaMa (지우기): {e['url']}")
    if not (out.exists() and out.stat().st_size > 1_000_000):
        tmp = out.with_suffix(".part")
        try:
            urllib.request.urlretrieve(e["url"], tmp)
            tmp.replace(out)
        except Exception as ex:
            print(f"  실패: {ex}")
            tmp.unlink(missing_ok=True)
            return False
    sha, md5 = _hashes(out)
    print(f"  파일: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"  sha256: {sha}")
    print(f"  md5:    {md5}")
    if e.get("sha256"):
        ok = sha.lower() == str(e["sha256"]).lower()
        print(f"  config sha256과 {'일치' if ok else '불일치 → 3단계에서 LaMa 대신 Telea 사용'}")
    elif e.get("md5"):
        ok = md5.lower() == str(e["md5"]).lower()
        print(f"  config md5와 {'일치 (위 sha256을 config process.erase.sha256에 넣어도 됨)' if ok else '불일치 → 3단계에서 LaMa 대신 Telea 사용'}")
    else:
        ok = False
        print("  config에 해시 값이 없음 → 3단계에서 LaMa 대신 Telea 사용")
    return ok


def fetch_paddle() -> bool:
    """PaddleOCR 글자 위치 찾기·한국어 읽기 모델을 한 번 불러서 paddle_cache/에 받는다 (config ocr)."""
    print("- PaddleOCR (글자 위치 찾기 + 한국어 읽기)")
    try:
        import numpy as np
        sys.path.insert(0, str(ROOT / "src"))
        from pg.models import paddle_ocr_batch, text_det_batch
        o = (yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")) or {}).get("ocr", {})
        text_det_batch([np.full((64, 64, 3), 255, np.uint8)], o)
        paddle_ocr_batch([np.full((48, 160, 3), 255, np.uint8)], o)
        print(f"  완료 → {ROOT / o.get('cache_dir', 'paddle_cache')}")
        return True
    except Exception as ex:
        print(f"  실패: {type(ex).__name__}: {ex}")
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sd", action="store_true", help="SD 1.5 인페인팅 가중치는 받지 않음")
    ap.add_argument("--only-lama", action="store_true", help="LaMa(지우기) 가중치만 받음")
    ap.add_argument("--only-sam", action="store_true", help="SAM(윤곽 마스크) 가중치만 받음")
    ap.add_argument("--only-lora", action="store_true", help="5단계 LoRA용만 (SD 인페인팅, LaMa, YuNet, PaddleOCR)")
    ap.add_argument("--config", default=None, help="SAM 모델 이름을 읽을 설정 (예: configs/laptop_app.yaml → sam-vit-base)")
    ap.add_argument("--only-analyze", action="store_true", help="2단계 분석용만 (G-DINO tiny, CLIP B/16, YuNet, PaddleOCR)")
    args = ap.parse_args()
    CONFIG[0] = args.config
    if args.only_analyze:
        results = [fetch_hf(*m) for m in ANALYZE_MODELS] + [fetch_yunet(), fetch_paddle()]
        failed = results.count(False)
        print(f"\n분석용 가중치 준비: 성공 {len(results) - failed}, 실패 {failed}")
        sys.exit(1 if failed else 0)
    if args.only_lama:
        sys.exit(0 if fetch_lama() else 1)
    if args.only_sam:
        sys.exit(0 if fetch_sam() else 1)
    if args.only_lora:
        results = [fetch_hf(*SD_MODEL), fetch_yunet(), fetch_lama(), fetch_paddle()]
        failed = results.count(False)
        print(f"\nLoRA용 가중치 준비: 성공 {len(results) - failed}, 실패 {failed}")
        sys.exit(1 if failed else 0)

    results = [fetch_hf(*m) for m in HF_MODELS]
    if not args.skip_sd:
        results.append(fetch_hf(*SD_MODEL))
    results.append(fetch_sam())
    results.append(fetch_yunet())
    results.append(fetch_lama())

    failed = results.count(False)
    print(f"\n가중치 준비: 성공 {len(results) - failed}, 실패 {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
