"""4단계 화면을 모델 없이 PC에서 확인 (가짜 분석·가짜 처리). 화면 동작(끌어서 그리기, 버튼형 선택, 슬라이더 등) 확인용.

    python scripts/ui_fake_demo.py                # http://127.0.0.1:7861 , 합성 예시 사진 outputs/ui_demo_sample.jpg
    python scripts/ui_fake_demo.py --port 7862
    python scripts/ui_fake_demo.py --label        # 정답 표시 모드 (합성 사진 4장 outputs/label_demo/photos, 1장은 EXIF 회전)

- 어떤 사진을 올려도 사진 크기 대비 정해진 위치에 가짜 요소를 놓는다 (확정·추정·약한 후보·얼굴·가장자리 스티커,
  글자 줄이 있는 간판 #6 → 기본 '글자만 지우기').
- 가짜 SAM: 상자보다 조금 안쪽의 모서리 둥근 사각형을 윤곽으로 (직접 그린 영역도 같음). 윤곽선·미리보기 확인용.
- 처리: 지우기 = 주변 평균색으로 채움, 새로 생성 = 프롬프트에 따라 색이 다른 무늬, 블러는 실제 블러.
- 재분석: 처음 처리 때 오른쪽 아래에 '새로 발견' 주소판 하나 (--no-new-found로 끔).
- 세션은 실제 앱과 같이 outputs/ui_sessions/ 에 저장된다 (화면의 '세션 파일 지우기'로 지움). 127.0.0.1 전용.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pg.app as A  # noqa: E402  (gradio 환경변수 설정이 먼저 일어남)
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from pg import ui_logic as L  # noqa: E402
from pg.config import load_config  # noqa: E402
from pg.process.core import Engines  # noqa: E402
from pg.schema import Element, TextLine  # noqa: E402
from pg.mask import MaskStage  # noqa: E402
from pg.score import analyze  # noqa: E402
from pg.segment import fake_segmenter  # noqa: E402

SAMPLE = ROOT / "outputs" / "ui_demo_sample.jpg"


LABEL_DEMO = ROOT / "outputs" / "label_demo" / "photos"


def make_label_photos(folder: Path = LABEL_DEMO) -> Path:
    """정답 표시 모드용 합성 사진 4장 (개인정보 없음). rotated.jpg는 EXIF 회전 6(시계 방향 90도)이 들어 있다."""
    folder.mkdir(parents=True, exist_ok=True)
    make_sample(folder / "sample_1.jpg")
    for k, color in ((2, (90, 140, 200)), (3, (120, 170, 110))):
        img = Image.new("RGB", (800, 600), color)
        ImageDraw.Draw(img).rectangle([300, 200, 500, 320], fill=(250, 250, 245))
        img.save(folder / f"sample_{k}.jpg", quality=90)
    raw = Image.new("RGB", (800, 500), (200, 200, 200))
    ImageDraw.Draw(raw).rectangle([0, 0, 200, 120], fill=(220, 30, 30))       # 저장된 픽셀 왼쪽 위 = 화면 오른쪽 위
    ex = Image.Exif()
    ex[0x0112] = 6
    raw.save(folder / "rotated.jpg", quality=90, exif=ex.tobytes())
    return folder


def make_sample(path: Path = SAMPLE) -> Path:
    """합성 예시 사진 (개인정보 없음): 벽, 표지판, 종이, 컵 무늬."""
    W, H = 1200, 900
    img = Image.new("RGB", (W, H), (205, 200, 190))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 600, W, H], fill=(150, 110, 80))                       # 테이블
    d.rectangle([120, 90, 360, 180], fill=(30, 70, 160))                   # 표지판
    d.text((150, 120), "SAMPLE 12", fill=(255, 255, 255))
    d.rectangle([660, 360, 1020, 760], fill=(250, 250, 245))               # 종이
    for k in range(8):
        d.line([680, 400 + k * 40, 1000, 400 + k * 40], fill=(120, 120, 120), width=3)
    d.ellipse([0, 560, 90, 700], fill=(200, 40, 40))                       # 가장자리 컵 무늬
    d.rectangle([420, 450, 600, 560], fill=(240, 220, 120))                # 상자 (직접 그려 볼 곳)
    d.rounded_rectangle([744, 45, 1104, 126], radius=14, fill=(160, 40, 40))  # 간판 (#6, 글자만 지우기)
    d.text((780, 75), "FAKE SHOP 010-0000-0000", fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=92)
    return path


class FakeStage:
    """사진 크기 대비 고정 위치의 가짜 요소."""
    name = "fake"
    extras: dict = {}

    def __call__(self, image_path, elements, cfg):
        with Image.open(image_path) as im:
            W, H = im.size

        def b(x0, y0, x1, y1):
            return [round(x0 * W, 1), round(y0 * H, 1), round(x1 * W, 1), round(y1 * H, 1)]

        rc = b(0.55, 0.40, 0.85, 0.85)
        ly = rc[1] + (rc[3] - rc[1]) * 0.6
        sg = b(0.62, 0.05, 0.92, 0.14)
        sy0, sy1 = sg[1] + (sg[3] - sg[1]) * 0.3, sg[1] + (sg[3] - sg[1]) * 0.7
        sign_line = TextLine([[sg[0] + 20, sy0], [sg[2] - 30, sy0], [sg[2] - 30, sy1], [sg[0] + 20, sy1]],
                             "가짜상회 010-0000-0000", 0.95, True, "pattern:phone_full")
        return [
            Element(1, "address_sign", "grounding_dino", b(0.10, 0.10, 0.30, 0.20), 0.62, ocr_text="A", ocr_conf=0.9,
                    clip_agree=True, clip_label="address_sign"),
            Element(2, "receipt", "grounding_dino", rc, 0.70, clip_agree=True, clip_label="receipt",
                    ocr_text="가짜분식 TEL 010-0000-0000", ocr_conf=0.95,
                    text_lines=[TextLine([[rc[0] + 10, ly], [rc[2] - 10, ly], [rc[2] - 10, ly + 14], [rc[0] + 10, ly + 14]],
                                         "TEL 010-0000-0000", 0.95, True, "pattern:phone_full")]),
            Element(3, "shop_sign", "grounding_dino", b(0.35, 0.05, 0.50, 0.12), 0.55, ocr_text="OPEN", ocr_conf=0.95,
                    clip_agree=True),
            Element(4, "delivery_sticker", "grounding_dino", b(0.0, 0.62, 0.075, 0.78), 0.52, clip_agree=True),
            Element(5, "face", "face", b(0.40, 0.20, 0.50, 0.36), 0.9),
            Element(6, "shop_sign", "grounding_dino", sg, 0.66, ocr_text="가짜상회 010-0000-0000", ocr_conf=0.95,
                    clip_agree=True, clip_label="shop_sign", text_lines=[sign_line]),
        ]


def fake_erase(rgb, mask):
    out = rgb.copy()
    color = rgb[~mask].mean(axis=0) if (~mask).any() else np.array([128, 128, 128])
    out[mask] = color.astype(np.uint8)
    return out


def fake_replace(image, mask, prompt, negative, seeds):
    """프롬프트마다 색이 다른 부드러운 무늬 (어떤 프롬프트가 쓰였는지 눈으로 구분)."""
    h = int(hashlib.md5(prompt.encode("utf-8")).hexdigest()[:6], 16)
    base = ((h >> 16) & 255, (h >> 8) & 255, h & 255)
    out = []
    for s in seeds:
        rng = np.random.default_rng(int(s))
        arr = np.clip(np.array(base, np.float32) * 0.6 + 80 + rng.normal(0, 12, (image.height, image.width, 3)), 0, 255)
        out.append((Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1)), False))   # 무늬가 너무 옅으면 단색 후보로 탈락
    return out


def fake_reanalyzer(cfg, new_found: bool):
    calls = []

    def run(img, workdir):
        calls.append(1)
        H, W = img.shape[:2]
        els = []
        if new_found and len(calls) == 1:
            els.append(Element(90, "address_sign", "grounding_dino",
                               [W * 0.80, H * 0.86, W * 0.95, H * 0.95], 0.6, ocr_text="가짜로 12", ocr_conf=0.95,
                               clip_agree=True))
        return analyze(els, cfg, "reeval", scale=1.0, image_size=(W, H)), 1.0
    return run


def main() -> None:
    ap = argparse.ArgumentParser(description="4단계 화면 가짜 데모 (모델 없음, 127.0.0.1 전용)")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--no-new-found", action="store_true")
    ap.add_argument("--label", action="store_true", help="정답 표시 모드 (합성 사진 폴더)")
    ap.add_argument("--labeler", default="demo")
    args = ap.parse_args()
    cfg = load_config()
    (L.SESSION_ROOT / L.TMP_NAME).mkdir(parents=True, exist_ok=True)
    A.report_stale()
    if args.label:
        folder = make_label_photos()
        print(f"합성 사진 폴더: {folder}")
        print(f"정답 저장: {folder.parent / 'labels'}")
        A.launch(A.build_label_ui(cfg, folder, args.labeler), args.port)
        return
    sample = make_sample()
    print(f"예시 사진: {sample}  (이 파일이나 아무 사진을 올려 보세요)")
    seg = fake_segmenter()
    runner = L.Runner(cfg, stages=[FakeStage(), MaskStage(segmenter=seg)],
                      engines=Engines(erase=fake_erase, replace=fake_replace,
                                      reanalyze=fake_reanalyzer(cfg, not args.no_new_found), erase_status="fake"),
                      segmenter=seg)
    A.launch(A.build_ui(cfg, runner), args.port)


if __name__ == "__main__":
    main()
