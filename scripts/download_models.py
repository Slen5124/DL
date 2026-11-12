"""Less 버전에 필요한 공개 가중치를 미리 받아둔다 (HF_HOME 캐시 + models/ 폴더).

    python scripts/download_models.py            # 전부
    python scripts/download_models.py --skip-sd  # SD 1.5 인페인팅 빼고

PaddleOCR 한국어 모델과 LaMa는 각 모듈을 처음 실행할 때 자동으로 받는다 (2·3단계 코드에서 처리).
저장소 이름은 바뀔 수 있으니 실패하면 메시지에 나온 이름을 Hugging Face에서 확인할 것.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

HF_MODELS = [
    # (설명, 저장소, 받을 파일 패턴 또는 None=전부)
    ("Grounding DINO tiny (위험물 탐지)", "IDEA-Research/grounding-dino-tiny", None),
    ("CLIP ViT-B/16 (재분류·창밖)", "openai/clip-vit-base-patch16",
     ["*.json", "*.txt", "*.safetensors"]),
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sd", action="store_true", help="SD 1.5 인페인팅 가중치는 받지 않음")
    args = ap.parse_args()

    results = [fetch_hf(*m) for m in HF_MODELS]
    if not args.skip_sd:
        results.append(fetch_hf(*SD_MODEL))
    results.append(fetch_yunet())

    failed = results.count(False)
    print(f"\n가중치 준비: 성공 {len(results) - failed}, 실패 {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
