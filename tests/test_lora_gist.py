"""5단계 GIST 받기: 패턴, 안전한 압축 풀기, 표 확인, NOTICE (네트워크 없이 가짜로)."""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

from pg.lora import gist


def test_allow_patterns_only_gist():
    pats = gist.allow_patterns()
    assert all(p.startswith("GIST_Signboard/") for p in pats)
    assert "GIST_Signboard/scene_images.tar" in pats
    assert "GIST_Signboard/text.v1.0.csv" in pats
    assert not any("text_images" in p or "signboard_images" in p for p in pats)
    assert "GIST_Signboard/scene_images.tar" not in gist.allow_patterns(csv_only=True)


def test_download_calls_snapshot_with_dataset(tmp_path):
    seen = {}

    def fake(**kw):
        seen.update(kw)
    sub = gist.download(tmp_path / "g", snapshot=fake)
    assert seen["repo_type"] == "dataset" and seen["repo_id"] == gist.REPO_ID
    assert seen["local_dir"] == str(tmp_path / "g")
    assert sub == tmp_path / "g" / "GIST_Signboard"


def _add(tf: tarfile.TarFile, name: str, data: bytes = b"x") -> None:
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def test_extract_skips_unsafe_and_marks(tmp_path):
    tar = tmp_path / "scene_images.tar"
    with tarfile.open(tar, "w") as tf:
        _add(tf, "scene_images/gist_1.jpg")
        _add(tf, "scene_images/gist_2.jpg")
        _add(tf, "../evil.txt")
        _add(tf, "/abs.txt")
        link = tarfile.TarInfo("scene_images/link.jpg")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)
    dest = tmp_path / "out"
    logs = []
    n = gist.extract(tar, dest, log=logs.append)
    assert n == 2
    assert (dest / "scene_images" / "gist_1.jpg").exists()
    assert not (tmp_path / "evil.txt").exists()
    assert not (dest / "scene_images" / "link.jpg").exists()
    assert gist.count_images(dest) == 2
    assert gist.extract(tar, dest, log=logs.append) == -1       # 표시 파일 → 건너뜀


def test_inspect_csv_shows_header_and_rows(tmp_path):
    p = tmp_path / "text.v1.0.csv"
    p.write_text("﻿text_id,scene_id,points,label\n"
                 "t1,gist_1,\"[[1,2],[3,4],[5,6]]\",가게\n"
                 "t2,gist_1,\"[[1,2],[3,4],[5,6]]\",전화\n"
                 "t3,gist_2,\"[[0,0],[1,0],[1,1]]\",x\n", encoding="utf-8")
    out = gist.inspect_csv(p, rows=1)
    assert any("열: ['text_id', 'scene_id', 'points', 'label']" in o for o in out)
    assert any("points = [[1,2],[3,4],[5,6]]" in o for o in out)
    assert out[-1] == "줄 수: 3"


def test_notice_and_space(tmp_path):
    p = gist.write_notice(tmp_path / "g")
    assert "CC BY 4.0" in p.read_text(encoding="utf-8")
    ok, free = gist.check_space(tmp_path / "not" / "yet", need_gb=0.0)
    assert ok and free > 0
    assert not gist.check_space(tmp_path, need_gb=1e9)[0]
