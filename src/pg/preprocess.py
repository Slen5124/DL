"""0단계: 입력 전처리.

순서가 중요하다: 회전 반영 → GPS 추출 → 메타데이터 없이 저장.
원본 파일은 절대 덮어쓰지 않는다 (항상 새 경로에 저장).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import ExifTags, Image, ImageOps

try:  # 아이폰 HEIC 지원 (pip install pillow-heif)
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_OK = True
except ImportError:
    HEIF_OK = False

GPS_IFD = 0x8825


@dataclass
class Prepared:
    work_path: Path          # 탐지용 (긴 변 work_max_side)
    original_path: Path      # 합성용 (원본 해상도, 메타데이터 없음)
    size: tuple[int, int]    # 원본 크기 (회전 반영 후)
    scale: float             # work 좌표 × (1/scale) = 원본 좌표
    gps: Optional[tuple[float, float]]


def open_image(path: str | Path) -> Image.Image:
    p = Path(path)
    if p.suffix.lower() in (".heic", ".heif") and not HEIF_OK:
        raise RuntimeError("HEIC 파일은 pillow-heif가 필요합니다: pip install pillow-heif")
    img = Image.open(p)
    img.load()
    return img


def _to_deg(v) -> float:
    d, m, s = (float(x) for x in v)
    return d + m / 60.0 + s / 3600.0


def extract_gps(img: Image.Image) -> Optional[tuple[float, float]]:
    """EXIF GPS → (위도, 경도). 없으면 None."""
    try:
        gps = img.getexif().get_ifd(GPS_IFD)
    except Exception:
        return None
    if not gps:
        return None
    T = ExifTags.GPS
    try:
        lat = _to_deg(gps[T.GPSLatitude])
        lon = _to_deg(gps[T.GPSLongitude])
    except (KeyError, TypeError, ValueError):
        return None
    if str(gps.get(T.GPSLatitudeRef, "N")).upper().startswith("S"):
        lat = -lat
    if str(gps.get(T.GPSLongitudeRef, "E")).upper().startswith("W"):
        lon = -lon
    return (round(lat, 7), round(lon, 7))


def strip_and_orient(img: Image.Image) -> Image.Image:
    """회전 정보를 픽셀에 반영한 뒤, 메타데이터가 없는 새 RGB 이미지를 만든다."""
    oriented = ImageOps.exif_transpose(img)
    rgb = oriented.convert("RGB")
    clean = Image.new("RGB", rgb.size)
    clean.paste(rgb)
    return clean


def resize_max_side(img: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale == 1.0:
        return img.copy(), 1.0
    return img.resize((round(w * scale), round(h * scale)), Image.LANCZOS), scale


def prepare_input(src: str | Path, out_dir: str | Path, stem: str | None = None,
                  max_side: int = 2048, quality: int = 95) -> Prepared:
    """사진 한 장 → 작업 사본 + 원본(메타데이터 제거). 원본 파일은 건드리지 않는다."""
    src = Path(src)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or src.stem
    original_out = out_dir / f"{stem}_original.jpg"
    work_out = out_dir / f"{stem}_work.jpg"
    if src.resolve() in (original_out.resolve(), work_out.resolve()):
        raise ValueError("출력 경로가 입력 원본과 같습니다. 원본을 덮어쓰지 않도록 다른 폴더를 지정하세요.")

    img = open_image(src)
    gps = extract_gps(img)                 # 회전/삭제 전에 GPS 먼저 확보
    clean = strip_and_orient(img)          # 회전 반영 → 메타데이터 없는 이미지
    clean.save(original_out, "JPEG", quality=quality)
    work, scale = resize_max_side(clean, max_side)
    work.save(work_out, "JPEG", quality=quality)
    return Prepared(work_out, original_out, clean.size, scale, gps)


def dhash(img: Image.Image, size: int = 8) -> int:
    """중복·연사 판정용 간단 해시 (외부 라이브러리 없이)."""
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.tobytes())
    bits = 0
    for r in range(size):
        for c in range(size):
            left, right = px[r * (size + 1) + c], px[r * (size + 1) + c + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
