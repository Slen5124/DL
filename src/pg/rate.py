"""사람 평가 모드 (4단계 정답 표시 모드와 같은 방식, 모델 없음).

사진을 하나씩 보여주고 평가자가 고른다:
  위치 위험 1~5, 어디까지 좁혀질 것 같은지(집·건물·블록·동네·구·도시·모름), 신원 위험 1~5.
우리 점수·탐지 결과는 보여주지 않는다 (선입견 방지). 사진은 읽기만 (회전 반영해 화면용으로 줄임).
저장: outputs/sets/<세트>/ratings/<평가자>.json (pg.photoset), 넘길 때·고를 때마다 자동 저장.
    {"set", "rater", "folder", "ratings": {사진 이름: {"location": 1~5, "range": 키, "identity": 1~5}}}
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PIL import Image

from pg import photoset as PS

LOCATION_SCALE = {
    1: "1 · 어디인지 전혀 모르겠다",
    2: "2 · 도시·지역 정도",
    3: "3 · 동네를 짐작할 수 있다",
    4: "4 · 건물·가게까지 찾을 수 있다",
    5: "5 · 집(동·호수)까지 찾아갈 수 있다",
}
IDENTITY_SCALE = {
    1: "1 · 누구인지 전혀 모르겠다",
    2: "2 · 아는 사람은 알아볼 수 있다 (얼굴 등)",
    3: "3 · 검색하면 찾을 수 있다 (이름·소속 하나)",
    4: "4 · 누구인지 특정된다 (이름 + 연락처·주소)",
    5: "5 · 도용 위험 (주민·카드번호, 신분증)",
}
RANGES = [("home", "집"), ("building", "건물"), ("block", "블록"), ("neighborhood", "동네"),
          ("district", "구"), ("city", "도시"), ("unknown", "모름")]
RANGE_KEYS = [k for k, _ in RANGES]


def safe_rater(name: str) -> str:
    n = re.sub(r"[^\w\-.가-힣]+", "_", str(name).strip()).strip("._")
    if not n:
        raise ValueError("평가자 이름이 비었어요")
    return n


def ratings_path(set_name: str, rater: str, root: Optional[Path] = None) -> Path:
    return PS.ratings_dir(set_name, root) / f"{safe_rater(rater)}.json"


def read_ratings(path: Path) -> dict:
    if not Path(path).exists():
        return {}
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def is_complete(r: Optional[dict]) -> bool:
    return bool(r) and r.get("location") in LOCATION_SCALE and r.get("identity") in IDENTITY_SCALE \
        and r.get("range") in RANGE_KEYS


@dataclass
class RateSession:
    folder: Path
    set_name: str
    rater: str
    files: list[Path]
    ratings: dict[str, dict] = field(default_factory=dict)
    idx: int = 0
    root: Optional[Path] = None
    _img: Optional[Image.Image] = None

    def __hash__(self) -> int:
        """gradio State 변경 감지용 (내용 기준, pg.ui_logic.Session과 같은 이유)."""
        cur = self.ratings.get(self.name, {})
        return hash((id(self), self.idx, cur.get("location"), cur.get("identity"), cur.get("range")))

    @property
    def name(self) -> str:
        return self.files[self.idx].stem

    @property
    def path(self) -> Path:
        return ratings_path(self.set_name, self.rater, self.root)

    @property
    def current(self) -> dict:
        return self.ratings.get(self.name, {})


def start(folder: Path, rater: str, set_name: Optional[str] = None, display_max_side: int = 1400,
          root: Optional[Path] = None) -> RateSession:
    folder = Path(folder)
    files, _ = PS.list_set_images(folder)
    if not files:
        raise ValueError(f"사진이 없어요: {folder}")
    name = PS.safe_set_name(set_name) if set_name else PS.default_set_name(folder)
    s = RateSession(folder=folder, set_name=name, rater=safe_rater(rater), files=files, root=root)
    s.ratings = dict(read_ratings(s.path).get("ratings", {}) or {})
    first = next((i for i, p in enumerate(files) if not is_complete(s.ratings.get(p.stem))), 0)
    load(s, first, display_max_side)
    return s


def load(s: RateSession, idx: int, display_max_side: int = 1400) -> None:
    from pg.label import open_oriented
    s.idx = max(0, min(len(s.files) - 1, int(idx)))
    img = open_oriented(s.files[s.idx])
    if max(img.size) > display_max_side:
        img.thumbnail((display_max_side, display_max_side), Image.LANCZOS)
    s._img = img


def set_value(s: RateSession, key: str, value) -> bool:
    """key: location(1~5) | identity(1~5) | range(키). 잘못된 값은 거부."""
    if key in ("location", "identity"):
        try:
            v = int(value)
        except (TypeError, ValueError):
            return False
        if v not in (LOCATION_SCALE if key == "location" else IDENTITY_SCALE):
            return False
    elif key == "range":
        v = str(value)
        if v not in RANGE_KEYS:
            return False
    else:
        return False
    s.ratings.setdefault(s.name, {})[key] = v
    return True


def to_dict(s: RateSession) -> dict:
    return {"set": s.set_name, "rater": s.rater, "folder": str(s.folder.resolve()),
            "ratings": {k: v for k, v in sorted(s.ratings.items()) if v}}


def save(s: RateSession) -> Optional[Path]:
    """아무 평가도 없으면 파일을 만들지 않는다. 임시 파일에 쓰고 바꿔치기 (중간에 꺼져도 깨지지 않게)."""
    if not any(s.ratings.values()) and not s.path.exists():
        return None
    p = s.path
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(to_dict(s), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    return p


def go(s: RateSession, idx: int, display_max_side: int = 1400) -> Optional[Path]:
    saved = save(s)
    load(s, idx, display_max_side)
    return saved


def next_unrated(s: RateSession) -> int:
    n = len(s.files)
    for k in range(1, n + 1):
        i = (s.idx + k) % n
        if not is_complete(s.ratings.get(s.files[i].stem)):
            return i
    return s.idx


def done_count(s: RateSession) -> int:
    return sum(1 for p in s.files if is_complete(s.ratings.get(p.stem)))


def header(s: RateSession) -> str:
    return (f"**{s.idx + 1} / {len(s.files)}** · 완료 {done_count(s)} · 세트 `{s.set_name}` · 평가자 `{s.rater}`")


def choices(s: RateSession) -> list[tuple[str, int]]:
    return [(f"{'✓ ' if is_complete(s.ratings.get(p.stem)) else '  '}{i + 1}. {p.stem}", i)
            for i, p in enumerate(s.files)]


def display(s: RateSession) -> Image.Image:
    return s._img if s._img is not None else Image.new("RGB", (10, 10))
