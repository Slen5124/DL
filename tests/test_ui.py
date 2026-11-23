"""4단계 화면 로직 테스트 (gradio 실행 없이). 합성 이미지 + 가짜 단계·엔진만, 가짜 개인정보만 사용."""
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fake_gen import gen_image  # 진짜 생성처럼 옅은 무늬 (완전 단색은 '생성 실패'로 탈락)
from pg import ui_logic as L
from pg.config import load_config
from pg.process.core import Engines
from pg.schema import Element, TextLine
from pg.score import analyze

CFG = load_config()
SECRETS = ["테스트로 12", "010-0000-1234", "홍길동", "하늘분식", "테스트로12"]


class FakeStage:
    name = "fake"
    extras: dict = {}

    def __call__(self, image_path, elements, cfg):
        return [
            Element(1, "address_sign", "grounding_dino", [20, 20, 120, 70], 0.6, ocr_text="테스트로 12",
                    ocr_conf=0.95, clip_agree=True, text_polygons=[[[25, 25], [115, 25], [115, 60], [25, 60]]]),
            Element(2, "receipt", "grounding_dino", [200, 40, 300, 200], 0.6, clip_agree=True,
                    ocr_text="하늘분식 TEL 010-0000-1234 받는분 홍길동", ocr_conf=0.95, ocr_mirrored=True,
                    text_lines=[TextLine([[205, 50], [295, 50], [295, 60], [205, 60]], "TEL 010-0000-1234", 0.95)]),
            Element(3, "shop_sign", "grounding_dino", [210, 60, 240, 90], 0.6, ocr_text="OPEN", ocr_conf=0.95,
                    clip_agree=True),
            Element(4, "window_view", "scene", [0, 0, 400, 300], 0.7),
        ]


def photo(tmp_path) -> Path:
    x = np.linspace(0, 255, 400, dtype=np.uint8)[None, :, None]
    img = np.broadcast_to(x, (300, 400, 3)).copy()
    p = tmp_path / "upload" / "내사진_홍길동.jpg"
    p.parent.mkdir()
    Image.fromarray(img).save(p, quality=95)
    return p


@pytest.fixture
def sess(tmp_path):
    root = tmp_path / "ui_sessions"
    return L.start_session(photo(tmp_path), [FakeStage()], CFG, root=root, now=datetime(2026, 12, 1, 15, 30, 0))


def test_session_layout(sess):
    assert sess.dir.name == "1201_153000"
    assert (sess.dir / "photo" / "photo_work.jpg").exists() and (sess.dir / "photo" / "photo_original.jpg").exists()
    assert not list(sess.dir.rglob("*홍길동*"))                       # 올린 파일 이름·원본은 복사하지 않음
    assert sess.choices[1]["tier"] == "confirmed" and sess.actions[1] == "erase"
    assert sess.choices[3]["tier"] == "weak" and sess.actions[3] == "keep"


def test_element_at_prefers_smallest():
    els = [Element(1, "receipt", "grounding_dino", [200, 40, 300, 200], 0.6),
           Element(2, "shop_sign", "grounding_dino", [210, 60, 240, 90], 0.6),
           Element(3, "window_view", "scene", [0, 0, 400, 300], 0.7)]
    assert L.element_at(220, 70, els) == 2                              # 겹치면 작은 상자
    assert L.element_at(250, 150, els) == 1
    assert L.element_at(10, 10, els) is None                            # 창밖 풍경(전체)은 클릭 대상 아님


def test_toggle_and_set_action(sess):
    assert L.toggle(sess, 1, CFG) == "keep" and L.toggle(sess, 1, CFG) == "erase"
    assert L.toggle(sess, 3, CFG) == "replace"                          # 약한 간판 → config 클래스 기본 처리
    assert not L.set_action(sess, 1, "fake_qr") and sess.actions[1] == "erase"   # 허용 밖은 거부
    assert L.set_action(sess, 1, "blur") and sess.actions[1] == "blur"


def test_expected_scores_follow_choices(sess):
    base = {ax: round(v["score"], 1) for ax, v in sess.scores.items()}
    for k in sess.actions:
        sess.actions[k] = "keep"
    assert L.expected_scores(sess, CFG) == base                          # 전부 유지 = 분석 점수
    sess.actions[1] = "erase"
    sess.actions[2] = "erase"
    exp = L.expected_scores(sess, CFG)
    assert exp["location"] < base["location"] and exp["identity"] < base["identity"]


def test_actions_json_matches_cli_format(sess):
    from pg.process.__main__ import load_actions
    L.set_action(sess, 2, "replace")
    data = json.loads((sess.dir / "actions.json").read_text(encoding="utf-8"))
    assert data["2"] == "replace" and all(isinstance(k, str) for k in data)
    assert load_actions(sess.dir / "actions.json") == sess.actions


def test_text_hidden_by_default(sess):
    rows = L.card_rows(sess, CFG, show_text=False)
    text = json.dumps(rows, ensure_ascii=False) + "\n".join(L.reason_lines(sess.scores, False))
    for s in SECRETS:
        assert s not in text, s
    assert "정확한 주소" in text and "거울 글자 뒤집어 읽음" in text
    shown = json.dumps(L.card_rows(sess, CFG, show_text=True), ensure_ascii=False) + "\n".join(
        L.reason_lines(sess.scores, True))
    assert "테스트로 12" in shown and "010-0000-1234" in shown


def test_card_groups_order(sess):
    rows = L.card_rows(sess, CFG)
    tiers = [r["tier"] for r in rows]
    assert tiers == sorted(tiers, key=["confirmed", "inferred", "weak"].index)
    assert all(r["allowed"] == CFG["actions"]["allowed"][r["cls"]] for r in rows)


def gray_erase(rgb, mask):
    out = rgb.copy()
    out[mask] = 90
    return out


def test_run_process_and_new_found_round(sess):
    def re(img, wd):   # 처리 자리 밖에서 새 주소판 하나
        return analyze([Element(7, "address_sign", "grounding_dino", [300, 230, 380, 280], 0.6, ocr_text="테스트로 12",
                                ocr_conf=0.95, clip_agree=True)], CFG, scale=1.0), 1.0

    solid = lambda image, mask, prompt, negative, seeds: [(gen_image(image.size, (200, 200, 200)), False)
                                                          for _ in seeds]
    L.run_process(sess, CFG, Engines(erase=gray_erase, replace=solid, reanalyze=re))
    safe = sess.last["safe"]
    with Image.open(safe) as im:
        assert im.size == (400, 300) and len(im.getexif()) == 0       # 원본 해상도, 메타데이터 없음
    assert (safe.parent / "compare.png").exists() and sess.last["after"]["location"] > 0
    assert sess.last["after_known"] == {"location": 0.0, "identity": 0.0}
    # 다음 처리 단위: 새로 발견 요소만, 처리된 사진 기준
    assert sess.round == 2 and sess.new_found_round and [e.id for e in sess.elements] == [7]
    assert sess.base_path == safe and sess.actions == {7: "erase"}
    rows = L.card_rows(sess, CFG)
    assert "처리 후 새로 발견" in rows[0]["detail"]
    for s in SECRETS:
        assert s not in "\n".join(L.result_lines(sess)), s
    L.run_process(sess, CFG, Engines(erase=gray_erase), fast=True)    # 이어서 처리 (재분석 생략)
    assert (sess.dir / "round2" / "safe.jpg").exists() and sess.last["after"] is None


def test_delete_session(sess, tmp_path):
    root = tmp_path / "ui_sessions"
    tmp = root / L.TMP_NAME
    (tmp / "abc123").mkdir(parents=True)
    (tmp / "abc123" / "upload.jpg").write_bytes(b"x")
    old = tmp / "old"
    old.mkdir()
    (old / "f.jpg").write_bytes(b"x")
    os.utime(old, (sess.started - 3600, sess.started - 3600))      # 세션 전에 생긴 것은 남김
    sess.upload_path = tmp / "abc123" / "upload.jpg"
    other = L.new_session_dir(root, datetime(2026, 12, 1, 9, 0, 0))
    removed = L.delete_session(sess, root=root)
    assert not sess.dir.exists() and not (tmp / "abc123").exists()
    assert old.exists() and other.exists() and len(removed) >= 2
    bad = L.Session(**{**sess.__dict__, "dir": tmp_path})              # ui_sessions 밖은 거부
    with pytest.raises(ValueError):
        L.delete_session(bad, root=root)
    with pytest.raises(ValueError):
        L.delete_session(L.Session(**{**sess.__dict__, "dir": tmp}), root=root)


def test_stale_tmp_listing(tmp_path):
    root = tmp_path / "ui"
    assert L.stale_tmp_files(root) == []
    (root / L.TMP_NAME / "h").mkdir(parents=True)
    (root / L.TMP_NAME / "h" / "a.jpg").write_bytes(b"x")
    assert [p.name for p in L.stale_tmp_files(root)] == ["a.jpg"]


def test_app_sets_env_and_builds_blocks(monkeypatch):
    gr = pytest.importorskip("gradio")
    monkeypatch.setenv("GRADIO_SHARE", "True")
    import importlib
    import pg.app as app
    importlib.reload(app)
    assert os.environ["GRADIO_TEMP_DIR"] == str(L.SESSION_ROOT / L.TMP_NAME)
    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False" and "GRADIO_SHARE" not in os.environ
    assert app.HOST == "127.0.0.1" and app.SHARE is False
    demo = app.build_ui(CFG, L.Runner(CFG, stages=[FakeStage()], engines=Engines()))
    assert isinstance(demo, gr.Blocks)
