"""정답 표시 모드의 로직 (gradio 없이 동작 → 테스트 대상). 화면은 pg.app의 build_label_ui.

    python -m pg.app --label <사진 폴더> --labeler <이름>

목적: 시스템이 놓친 위험을 세기 위해, 사람이 사진마다 위험한 곳을 사각형으로 그린 정답을 만든다.
- 모델은 불러오지 않는다. 사진 파일은 복사하지 않는다 (화면에는 data URI로만 보냄).
- 저장: <사진 폴더>/../labels/<사진 파일 이름(확장자 제외)>.json
    {"image": "a.jpg", "size": [W, H], "boxes": [{"box": [x0, y0, x1, y1], "axis": "location"}],
     "none": false, "labeler": "이름"}
  box는 사진 크기 대비 0~1 비율. 사진을 넘길 때(그리고 고칠 때마다) 자동 저장.
- 좌표 기준: EXIF 회전을 반영한 방향 (2단계 작업 사본과 같은 방향). size도 회전 반영 후 원본 크기.
- 글자 메모 칸은 없다 (주소·전화 원문을 정답 파일에 적지 않게).
- '표시함' = 라벨 파일이 있고 사각형이 1개 이상이거나 '위험 없음'.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from pg.preprocess import HEIF_OK, open_image, strip_and_orient

AXES = {"location": "위치", "identity": "신원", "both": "둘 다"}
AXIS_COLORS = {"location": (230, 120, 0), "identity": (140, 60, 200), "both": (220, 30, 60)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"} | ({".heic", ".heif"} if HEIF_OK else set())


def list_images(folder: Path) -> list[Path]:
    """폴더 바로 아래의 사진 (하위 폴더는 보지 않음), 이름순. 확장자만 다른 같은 이름은 정답 파일이 겹치므로 오류."""
    files = sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                   key=lambda p: p.name.lower())
    stems: dict[str, str] = {}
    dup = []
    for p in files:
        k = p.stem.lower()
        if k in stems:
            dup.append(f"{stems[k]} / {p.name}")
        stems[k] = p.name
    if dup:
        raise ValueError("이름이 같은 사진이 있어 정답 파일이 겹쳐요 (이름을 바꿔 주세요): " + ", ".join(dup))
    return files


def labels_dir(folder: Path) -> Path:
    return Path(folder).resolve().parent / "labels"


def label_path(folder: Path, image: Path) -> Path:
    return labels_dir(folder) / f"{Path(image).stem}.json"


def read_label(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_done(folder: Path, image: Path) -> bool:
    d = read_label(label_path(folder, image))
    return bool(d) and (bool(d.get("boxes")) or bool(d.get("none")))


def open_oriented(path: Path) -> Image.Image:
    """2단계 작업 사본과 같은 방향 (EXIF 회전 반영, 메타데이터 없는 RGB)."""
    return strip_and_orient(open_image(path))


@dataclass
class LabelSession:
    folder: Path
    files: list[Path]
    labeler: str
    idx: int = 0
    size: tuple[int, int] = (0, 0)
    boxes: list[dict] = field(default_factory=list)
    none: bool = False
    pending: Optional[tuple[float, float]] = None       # 두 번 클릭 그리기 시작점 (비율)
    _img: Optional[Image.Image] = None                  # 회전 반영한 현재 사진 (화면용으로 줄인 것)

    def __hash__(self) -> int:
        """gradio State 변경 감지용 (내용 기준 해시, pg.ui_logic.Session과 같은 이유)."""
        return hash((id(self), self.idx, self.none, tuple((tuple(b["box"]), b["axis"]) for b in self.boxes)))

    @property
    def image(self) -> Path:
        return self.files[self.idx]

    @property
    def path(self) -> Path:
        return label_path(self.folder, self.image)


def start(folder: Path, labeler: str, display_max_side: int = 1400) -> LabelSession:
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"사진 폴더가 없어요: {folder}")
    files = list_images(folder)
    if not files:
        raise ValueError(f"사진이 없어요: {folder}")
    s = LabelSession(folder=folder, files=files, labeler=labeler.strip())
    first = next((i for i, p in enumerate(files) if not is_done(folder, p)), 0)   # 아직 안 한 첫 사진부터
    load(s, first, display_max_side)
    return s


def load(s: LabelSession, idx: int, display_max_side: int = 1400) -> None:
    s.idx = max(0, min(len(s.files) - 1, int(idx)))
    img = open_oriented(s.image)
    s.size = img.size
    if max(img.size) > display_max_side:
        img.thumbnail((display_max_side, display_max_side), Image.LANCZOS)
    s._img = img
    d = read_label(s.path) or {}
    s.boxes = [{"box": [float(v) for v in b["box"]], "axis": b.get("axis", "both")}
               for b in d.get("boxes", []) if len(b.get("box", [])) == 4]
    s.none = bool(d.get("none")) and not s.boxes
    s.pending = None


def to_dict(s: LabelSession) -> dict:
    return {"image": s.image.name, "size": [int(s.size[0]), int(s.size[1])],
            "boxes": [{"box": [round(v, 5) for v in b["box"]], "axis": b["axis"]} for b in s.boxes],
            "none": bool(s.none), "labeler": s.labeler}


def save(s: LabelSession) -> Optional[Path]:
    """아무것도 안 한 사진은 파일을 만들지 않는다. 이미 파일이 있으면 (사각형을 다 지웠어도) 덮어쓴다."""
    p = s.path
    if not s.boxes and not s.none and not p.exists():
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(to_dict(s), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    return p


def go(s: LabelSession, idx: int, display_max_side: int = 1400) -> Optional[Path]:
    """지금 사진을 저장하고 idx 사진으로."""
    saved = save(s)
    load(s, idx, display_max_side)
    return saved


def add_box(s: LabelSession, x0: float, y0: float, x1: float, y1: float, axis: str = "location",
            min_px: float = 4) -> Optional[int]:
    """비율 좌표 사각형 추가 (뒤집힌 방향도 정리). 원본 크기로 min_px보다 작으면 무시. 번호(0부터) 반환."""
    c = [max(0.0, min(1.0, float(v))) for v in (x0, y0, x1, y1)]
    bx = [min(c[0], c[2]), min(c[1], c[3]), max(c[0], c[2]), max(c[1], c[3])]
    W, H = s.size
    if (bx[2] - bx[0]) * W < min_px or (bx[3] - bx[1]) * H < min_px:
        return None
    s.boxes.append({"box": bx, "axis": axis if axis in AXES else "location"})
    s.none = False
    s.pending = None
    save(s)
    return len(s.boxes) - 1


def two_click_point(s: LabelSession, fx: float, fy: float, axis: str = "location", min_px: float = 4) -> str:
    if s.pending is None:
        s.pending = (max(0.0, min(1.0, fx)), max(0.0, min(1.0, fy)))
        return "시작점을 찍었어요. 끝점을 누르세요."
    x0, y0 = s.pending
    s.pending = None
    i = add_box(s, x0, y0, fx, fy, axis, min_px)
    return f"사각형 {i + 1} 추가" if i is not None else "너무 작아서 추가하지 않았어요."


def set_axis(s: LabelSession, i: int, axis: str) -> bool:
    if 0 <= i < len(s.boxes) and axis in AXES:
        s.boxes[i]["axis"] = axis
        save(s)
        return True
    return False


def remove_box(s: LabelSession, i: int) -> bool:
    if 0 <= i < len(s.boxes):
        del s.boxes[i]
        save(s)
        return True
    return False


def toggle_none(s: LabelSession) -> str:
    """'이 사진은 위험 없음'. 사각형이 있으면 거절 (먼저 지우기). 다시 누르면 해제."""
    if s.boxes:
        return "사각형이 있어요. '위험 없음'으로 하려면 사각형을 먼저 지우세요."
    s.none = not s.none
    save(s)
    return "이 사진을 '위험 없음'으로 저장했어요." if s.none else "'위험 없음'을 해제했어요."


def choices(s: LabelSession) -> list[tuple[str, int]]:
    """사진 목록 (표시한 사진은 ✓). 지금 사진은 메모리 상태 기준."""
    out = []
    for i, p in enumerate(s.files):
        done = (bool(s.boxes) or s.none) if i == s.idx else is_done(s.folder, p)
        out.append((f"{'✓' if done else '·'} {i + 1}. {p.name}", i))
    return out


def done_count(s: LabelSession) -> int:
    return sum(1 for label, _ in choices(s) if label.startswith("✓"))


def header(s: LabelSession) -> str:
    state = "위험 없음" if s.none else (f"사각형 {len(s.boxes)}개" if s.boxes else "아직 표시 안 함")
    return (f"**{s.image.name}** · {s.idx + 1} / {len(s.files)} · {state} · "
            f"표시 완료 {done_count(s)} / {len(s.files)} · 표시자 {s.labeler or '(없음)'}")


def display(s: LabelSession) -> Image.Image:
    """화면용 사진 + 사각형(번호·종류). 글자 원문은 없음."""
    img = s._img.copy() if s._img is not None else open_oriented(s.image)
    W, H = img.size
    d = ImageDraw.Draw(img)
    lw = max(2, W // 400)
    try:
        font = ImageFont.load_default(size=max(14, W // 60))
    except TypeError:
        font = ImageFont.load_default()
    for k, b in enumerate(s.boxes):
        x0, y0, x1, y1 = b["box"][0] * W, b["box"][1] * H, b["box"][2] * W, b["box"][3] * H
        color = AXIS_COLORS.get(b["axis"], (220, 30, 60))
        d.rectangle([x0, y0, x1, y1], outline=color, width=lw)
        label = f"{k + 1} {b['axis']}"
        l, t, r, bt = d.textbbox((0, 0), label, font=font)
        d.rectangle([x0, y0, x0 + r - l + 6, y0 + bt - t + 4], fill=color)
        d.text((x0 + 3, y0 + 2 - t), label, fill=(255, 255, 255), font=font)
    if s.pending is not None:
        px, py = s.pending[0] * W, s.pending[1] * H
        rr = max(6, W // 150)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], outline=(30, 90, 230), width=lw)
        d.line([px - 2 * rr, py, px + 2 * rr, py], fill=(30, 90, 230), width=lw)
        d.line([px, py - 2 * rr, px, py + 2 * rr], fill=(30, 90, 230), width=lw)
    if s.none:
        d.rectangle([0, 0, W - 1, H - 1], outline=(40, 160, 60), width=lw * 3)
    return img


def box_rows(s: LabelSession) -> list[dict]:
    return [{"i": k, "name": f"사각형 {k + 1}", "axis": b["axis"]} for k, b in enumerate(s.boxes)]


def check_inside(folder: Path, root: Path) -> Path:
    """정답 폴더가 root(프로젝트 폴더) 안이어야 한다 (서버 규칙: 파일은 /workspace/yunhan/DL 안)."""
    ld = labels_dir(folder)
    try:
        ld.relative_to(Path(root).resolve())
    except ValueError:
        raise ValueError(f"정답 폴더 {ld} 가 프로젝트 폴더 {root} 밖이에요. 사진 폴더를 프로젝트 안(raw/ 등)에 두세요.")
    return ld

