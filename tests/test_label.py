"""정답 표시 모드 (pg.label) — 합성 사진만."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from pg import label as LB
from pg.config import PROJECT_ROOT
from pg.preprocess import prepare_input


def _photos(tmp_path: Path, n: int = 3) -> Path:
    folder = tmp_path / "raw" / "photos"
    folder.mkdir(parents=True)
    for k in range(n):
        Image.new("RGB", (400, 300), (40 * k, 100, 150)).save(folder / f"p{k}.jpg")
    return folder


def _rotated(folder: Path) -> Path:
    """저장 픽셀 800x500, 왼쪽 위에 빨간 블록, EXIF 회전 6 (시계 방향 90도로 봐야 함)."""
    raw = Image.new("RGB", (800, 500), (200, 200, 200))
    ImageDraw.Draw(raw).rectangle([0, 0, 200, 120], fill=(220, 30, 30))
    ex = Image.Exif()
    ex[0x0112] = 6
    p = folder / "rot.jpg"
    raw.save(p, quality=95, exif=ex.tobytes())
    return p


def test_paths_and_listing(tmp_path):
    folder = _photos(tmp_path)
    (folder / "notes.txt").write_text("x")
    assert [p.name for p in LB.list_images(folder)] == ["p0.jpg", "p1.jpg", "p2.jpg"]
    assert LB.label_path(folder, folder / "p1.jpg") == (tmp_path / "raw" / "labels" / "p1.json").resolve()
    Image.new("RGB", (10, 10)).save(folder / "p1.png")
    with pytest.raises(ValueError):
        LB.list_images(folder)                           # p1.jpg / p1.png → 정답 파일이 겹침


def test_ratio_save_and_load(tmp_path):
    folder = _photos(tmp_path)
    s = LB.start(folder, "tester")
    assert s.image.name == "p0.jpg" and s.size == (400, 300)
    assert LB.add_box(s, 0.5, 0.6, 0.1, 0.2, "identity") == 0             # 거꾸로 그려도 정리
    assert LB.add_box(s, 0.2, 0.2, 0.201, 0.9) is None                    # 폭 0.4px → 무시
    LB.add_box(s, 0.7, 0.1, 0.9, 0.3, "both")
    d = json.loads(s.path.read_text(encoding="utf-8"))
    assert d == {"image": "p0.jpg", "size": [400, 300],
                 "boxes": [{"box": [0.1, 0.2, 0.5, 0.6], "axis": "identity"},
                           {"box": [0.7, 0.1, 0.9, 0.3], "axis": "both"}],
                 "none": False, "labeler": "tester"}
    assert not any(k in d for k in ("text", "memo", "note"))             # 글자 메모 칸 없음
    LB.set_axis(s, 0, "location")
    LB.remove_box(s, 1)
    s2 = LB.start(folder, "tester")                                       # 다시 열기: 저장된 것 불러옴
    LB.load(s2, 0)
    assert s2.boxes == [{"box": [0.1, 0.2, 0.5, 0.6], "axis": "location"}]
    assert not (folder / "p0.json").exists() and not list(folder.parent.glob("labels/*.jpg"))   # 사진 복사 없음


def test_autosave_on_next(tmp_path):
    folder = _photos(tmp_path)
    s = LB.start(folder, "tester")
    s.boxes.append({"box": [0.1, 0.1, 0.3, 0.3], "axis": "location"})    # 저장 함수를 거치지 않은 변경
    assert not s.path.exists()
    p0 = s.path
    saved = LB.go(s, s.idx + 1)
    assert saved == p0 and json.loads(p0.read_text(encoding="utf-8"))["boxes"][0]["axis"] == "location"
    assert s.image.name == "p1.jpg" and s.boxes == []
    assert LB.go(s, s.idx + 1) is None                                    # 아무것도 안 한 사진은 파일 안 만듦
    assert not LB.label_path(folder, folder / "p1.jpg").exists()
    LB.go(s, 99)
    assert s.idx == 2                                                     # 끝에서 멈춤


def test_none_marking(tmp_path):
    folder = _photos(tmp_path)
    s = LB.start(folder, "tester")
    LB.add_box(s, 0.1, 0.1, 0.4, 0.4)
    assert "먼저" in LB.toggle_none(s) and not s.none                    # 사각형이 있으면 거절
    LB.remove_box(s, 0)
    LB.toggle_none(s)
    d = json.loads(s.path.read_text(encoding="utf-8"))
    assert d["none"] is True and d["boxes"] == []
    assert LB.is_done(folder, s.image)
    LB.add_box(s, 0.1, 0.1, 0.4, 0.4)                                     # 그리면 '위험 없음' 해제
    assert json.loads(s.path.read_text(encoding="utf-8"))["none"] is False


def test_rotated_photo_coords(tmp_path):
    folder = _photos(tmp_path, 1)
    p = _rotated(folder)
    s = LB.start(folder, "tester")
    LB.load(s, [f.name for f in s.files].index("rot.jpg"))
    assert s.size == (500, 800)                                           # 회전 반영 크기
    work = prepare_input(p, tmp_path / "work", stem="w")                  # 2단계 작업 사본과 같은 방향
    assert work.size == s.size
    # 저장 픽셀의 왼쪽 위 블록 → 회전 반영 화면에서는 오른쪽 위 (x 0.76~1, y 0~0.25)
    LB.add_box(s, 0.78, 0.01, 0.99, 0.23, "location")
    d = json.loads(s.path.read_text(encoding="utf-8"))
    assert d["size"] == [500, 800]
    with Image.open(work.work_path) as im:
        W, H = im.size
        x0, y0, x1, y1 = d["boxes"][0]["box"]
        r, g, b = im.convert("RGB").getpixel((int((x0 + x1) / 2 * W), int((y0 + y1) / 2 * H)))
    assert r > 180 and g < 80                                             # 작업 사본에서도 같은 곳이 빨간 블록
    disp = LB.display(s)
    assert disp.size[0] < disp.size[1]                                    # 화면도 세로


def test_done_checkmarks(tmp_path):
    folder = _photos(tmp_path)
    s = LB.start(folder, "tester")
    LB.add_box(s, 0.1, 0.1, 0.4, 0.4)
    LB.go(s, 1)
    LB.toggle_none(s)
    LB.go(s, 2)
    marks = [label.split()[0] for label, _ in LB.choices(s)]
    assert marks == ["✓", "✓", "·"]
    assert "표시 완료 2 / 3" in LB.header(s)
    s2 = LB.start(folder, "tester")
    assert s2.image.name == "p2.jpg"                                     # 다시 열면 아직 안 한 첫 사진부터
    LB.load(s2, 0)
    LB.remove_box(s2, 0)                                                  # 다 지우면 체크 해제 (파일은 빈 상태로 덮어씀)
    assert not LB.is_done(folder, folder / "p0.jpg")


def test_state_hash_changes(tmp_path):
    """gradio는 State 해시로 변경을 감지 → 제자리 수정도 해시가 바뀌어야 카드가 다시 그려진다."""
    from gradio.utils import deep_hash
    folder = _photos(tmp_path)
    s = LB.start(folder, "tester")
    h = deep_hash(s)
    LB.add_box(s, 0.1, 0.1, 0.4, 0.4)
    h2 = deep_hash(s)
    LB.set_axis(s, 0, "both")
    assert len({h, h2, deep_hash(s)}) == 3


def test_check_inside_project(tmp_path):
    folder = _photos(tmp_path)
    with pytest.raises(ValueError):
        LB.check_inside(folder, PROJECT_ROOT)                            # 임시 폴더는 프로젝트 밖
    assert LB.check_inside(folder, tmp_path) == (tmp_path / "raw" / "labels").resolve()


def test_labels_dir_gitignored():
    r = subprocess.run(["git", "check-ignore", "-q", "demo_photos_x/../labels/a.json"], cwd=PROJECT_ROOT)
    assert r.returncode == 0
    r = subprocess.run(["git", "check-ignore", "-q", "raw/labels/a.json"], cwd=PROJECT_ROOT)
    assert r.returncode == 0


def test_label_ui_builds(tmp_path):
    import pg.app as A
    from pg.config import load_config
    folder = _photos(tmp_path)
    demo = A.build_label_ui(load_config(), folder, "tester")
    names = {type(b).__name__ for b in demo.blocks.values()}
    assert {"HTML", "Dropdown", "Radio", "Button"} <= names
    assert not list((tmp_path / "raw").glob("labels/*"))                  # 화면만 만들고는 저장 안 함


def test_main_requires_labeler(tmp_path, monkeypatch):
    import pg.app as A
    with pytest.raises(SystemExit):
        A.main(["--label", str(_photos(tmp_path))])
