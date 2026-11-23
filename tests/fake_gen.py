"""테스트용 가짜 SD 생성 그림. 진짜 생성 결과처럼 아주 옅은 무늬(±8 체크무늬)를 넣는다.
완전히 한 가지 색인 그림은 '단색 후보(생성 실패)'로 탈락하므로 (process.replace.flat.any_std),
정상 후보를 흉내 낼 때는 이것을 쓴다. 검은색 (0,0,0)은 그대로 단색 (안전 필터 검은 그림 흉내)."""
from __future__ import annotations

import numpy as np
from PIL import Image


def gen_image(size, color) -> Image.Image:
    w, h = size
    if max(color) == 0:
        return Image.new("RGB", (w, h), (0, 0, 0))
    base = np.array(color, dtype=np.int16)
    alt = np.where(base < 128, base + 8, base - 8)
    yy, xx = np.mgrid[0:h, 0:w]
    checker = ((yy + xx) % 2).astype(bool)[..., None]
    return Image.fromarray(np.where(checker, alt, base).astype(np.uint8))
