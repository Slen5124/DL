from pathlib import Path

import pytest
from PIL import ExifTags, Image

from pg.preprocess import dhash, hamming, prepare_input


def make_photo(path: Path, size=(400, 200), orientation=6, gps=(37.5563, 126.9104)):
    img = Image.new("RGB", size, (200, 30, 30))
    img.paste((30, 30, 200), (0, 0, size[0] // 2, size[1]))
    exif = img.getexif()
    exif[ExifTags.Base.Orientation] = orientation
    exif[ExifTags.Base.Make] = "TestPhone"

    def dms(x):
        d = int(x); m = int((x - d) * 60); s = round(((x - d) * 60 - m) * 60, 2)
        return (float(d), float(m), float(s))

    gps_ifd = exif.get_ifd(0x8825)
    gps_ifd[ExifTags.GPS.GPSLatitudeRef] = "N"
    gps_ifd[ExifTags.GPS.GPSLatitude] = dms(gps[0])
    gps_ifd[ExifTags.GPS.GPSLongitudeRef] = "E"
    gps_ifd[ExifTags.GPS.GPSLongitude] = dms(gps[1])
    img.save(path, "JPEG", exif=exif)
    return path


def test_prepare_rotates_strips_and_keeps_gps(tmp_path):
    src = make_photo(tmp_path / "IMG_0001.jpg")
    before = src.read_bytes()
    out = tmp_path / "clean"
    prep = prepare_input(src, out, stem="A_001", max_side=100)

    assert src.read_bytes() == before                      # 원본 그대로
    assert prep.gps == pytest.approx((37.5563, 126.9104), abs=1e-3)

    orig = Image.open(prep.original_path)
    assert orig.size == (200, 400)                         # 회전 반영 (orientation 6)
    assert len(orig.getexif()) == 0                        # 메타데이터 없음

    work = Image.open(prep.work_path)
    assert max(work.size) == 100 and prep.scale == pytest.approx(0.25)
    assert len(work.getexif()) == 0


def test_refuses_to_overwrite_source(tmp_path):
    src = make_photo(tmp_path / "A_001_original.jpg")
    with pytest.raises(ValueError):
        prepare_input(src, tmp_path, stem="A_001")


def test_dhash_detects_near_duplicates():
    a = Image.new("RGB", (64, 64), (0, 0, 0)); a.paste((255, 255, 255), (0, 0, 32, 64))
    b = a.copy(); b.putpixel((50, 50), (10, 10, 10))
    c = a.transpose(Image.FLIP_LEFT_RIGHT)
    assert hamming(dhash(a), dhash(b)) <= 6
    assert hamming(dhash(a), dhash(c)) > 6
