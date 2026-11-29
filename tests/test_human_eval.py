"""사람 평가: 사진 세트, 평가 모드 저장, 상관·일치도·어긋난 사진·보정(교차 검증) (합성 사진·가짜 분석만)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from PIL import Image

from pg import human_eval as H
from pg import photoset as PS
from pg import rate as RT
from pg.config import load_config
from pg.schema import Element, PatternHit, TextLine
from pg.score import analyze


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def jpg(p, color=(120, 120, 120), size=(40, 30)):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(p)
    return p


# ---------------- 사진 세트 ----------------

def test_list_set_images_recursive_dedupe(tmp_path):
    jpg(tmp_path / "b.jpg")
    jpg(tmp_path / "sub" / "sub2" / "b.JPG")          # 같은 이름 → 얕은 쪽만
    jpg(tmp_path / "sub" / "a.png")
    (tmp_path / "x.zip").write_bytes(b"zip")
    files, skipped = PS.list_set_images(tmp_path)
    assert [f.name for f in files] == ["a.png", "b.jpg"] and files[1].parent == tmp_path
    assert len(skipped) == 1 and "sub2" in skipped[0]
    with pytest.raises(ValueError):
        PS.list_set_images(tmp_path / "없음")


def test_set_dirs_and_names(tmp_path):
    assert PS.safe_set_name(" v2 일상/사진 ") == "v2_일상_사진"
    assert PS.default_set_name(tmp_path / "prelim52") == "prelim52"
    assert PS.analysis_dir("v2", tmp_path) == tmp_path / "v2" / "analysis"
    assert PS.ratings_dir("v2", tmp_path) == tmp_path / "v2" / "ratings"
    p = PS.write_photo_list("v2", tmp_path, [tmp_path / "a.jpg"], tmp_path)
    assert json.loads(p.read_text(encoding="utf-8"))["photos"] == {"a": str(tmp_path / "a.jpg")}


# ---------------- 평가 모드 ----------------

def test_rate_session_save_resume_and_reject(tmp_path):
    photos = tmp_path / "photos"
    for n in ("p1", "p2", "p3"):
        jpg(photos / f"{n}.jpg", size=(3000, 2000))
    root = tmp_path / "sets"
    s = RT.start(photos, "평가자 A", "prelim", display_max_side=500, root=root)
    assert s.idx == 0 and max(RT.display(s).size) == 500 and s.rater == "평가자_A"
    assert RT.save(s) is None                                   # 아무 평가도 없으면 파일 안 만듦
    assert RT.set_value(s, "location", 4) and RT.set_value(s, "range", "block") and RT.set_value(s, "identity", 2)
    assert not RT.set_value(s, "location", 9) and not RT.set_value(s, "range", "planet") and not RT.set_value(s, "x", 1)
    assert RT.done_count(s) == 1 and RT.choices(s)[0][0].startswith("✓")
    saved = RT.go(s, 1, 500)
    assert saved == root / "prelim" / "ratings" / "평가자_A.json"
    d = json.loads(saved.read_text(encoding="utf-8"))
    assert d["ratings"] == {"p1": {"location": 4, "range": "block", "identity": 2}} and d["set"] == "prelim"
    RT.set_value(s, "location", 1)                              # p2는 일부만 → 미완료
    RT.save(s)
    s2 = RT.start(photos, "평가자 A", "prelim", 500, root=root)
    assert s2.idx == 1 and s2.current == {"location": 1}        # 안 끝낸 첫 사진부터 이어서
    assert RT.next_unrated(s2) == 2
    assert list(photos.iterdir()) and sorted(p.name for p in photos.iterdir()) == ["p1.jpg", "p2.jpg", "p3.jpg"]
    assert "평가자_A" in RT.header(s2) and "완료 1" in RT.header(s2)


def test_rate_ui_builds_without_scores(cfg, tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    from pg import app
    photos = tmp_path / "photos"
    jpg(photos / "p1.jpg")
    monkeypatch.setattr(PS, "SETS_ROOT", tmp_path / "sets")
    demo = app.build_rate_ui(cfg, photos, "a", "s1")
    txt = json.dumps(demo.config, ensure_ascii=False, default=str)
    assert "위치 위험" in txt and "신원 위험" in txt and "점수" not in txt   # 우리 점수는 화면에 없음


# ---------------- 통계 ----------------

def test_rankdata_spearman_kappa():
    assert H.rankdata([10, 20, 20, 30]).tolist() == [1.0, 2.5, 2.5, 4.0]
    assert H.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert H.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(H.spearman([1, 2], [1, 2])) and math.isnan(H.spearman([1, 1, 1], [1, 2, 3]))
    assert H.spearman([1, 2, 3, float("nan")], [1, 2, 3, 9]) == pytest.approx(1.0)
    assert H.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert H.weighted_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) < 0


def test_low_read_flag(cfg):
    unread = Element(id=1, cls="parcel_mail", source="gdino", text_lines=[
        TextLine([[0, 0], [1, 0], [1, 1]], "ДОСТАВКА", 0.3, reason="unread"),
        TextLine([[0, 0], [1, 0], [1, 1]], "??", 0.2), TextLine([[0, 0], [1, 0], [1, 1]], "서울시 강동구", 0.95)])
    st = H.read_stats([unread], cfg)
    assert st == {"lines": 3, "unread": 2, "chars": 6} and H.is_low_read(st, cfg)
    one_bad = Element(id=3, cls="shop_sign", source="gdino", text_lines=[
        TextLine([[0, 0], [1, 0], [1, 1]], "진원", 0.95), TextLine([[0, 0], [1, 0], [1, 1]], "??", 0.2),
        TextLine([[0, 0], [1, 0], [1, 1]], "서적", 0.95)])
    assert H.is_low_read(H.read_stats([one_bad], cfg), cfg)        # 못 읽은 줄 있음 + 읽힌 글자 4 < 6
    ok = Element(id=2, cls="shop_sign", source="gdino",
                 text_lines=[TextLine([[0, 0], [1, 0], [1, 1]], "진원서적 746-4084", 0.97)])
    assert not H.is_low_read(H.read_stats([ok], cfg), cfg)
    assert not H.is_low_read(H.read_stats([], cfg), cfg)          # 글자 없는 사진은 '못 읽음' 아님


# ---------------- 가짜 세트 전체 ----------------

def _shop(i, text, conf=0.95):
    return Element(id=i, cls="shop_sign", source="gdino", bbox=[10, 10, 300, 80], det_conf=0.8, ocr_text=text,
                   ocr_conf=conf, clip_label="shop_sign", clip_agree=True,
                   text_lines=[TextLine([[10, 10], [300, 10], [300, 80]], text, conf)])


def _addr(i):
    return Element(id=i, cls="address_sign", source="gdino", bbox=[10, 100, 200, 160], det_conf=0.8,
                   ocr_text="천호대로 1000", ocr_conf=0.95, clip_agree=True, clip_label="address_sign",
                   patterns=[PatternHit("road_address", "천호대로 1000")],
                   text_lines=[TextLine([[10, 100], [200, 100], [200, 160]], "천호대로 1000", 0.95)])


def _name(i):
    return Element(id=i, cls="parcel_mail", source="gdino", bbox=[400, 400, 600, 500], det_conf=0.8,
                   ocr_text="받는분 홍길동 010-1234-5678", ocr_conf=0.95, clip_agree=True, clip_label="parcel_mail",
                   patterns=[PatternHit("name", "홍길동"), PatternHit("phone_full", "010-1234-5678")],
                   text_lines=[TextLine([[400, 400], [600, 400], [600, 500]], "받는분 홍길동 010-1234-5678", 0.95)])


def make_set(tmp_path, cfg):
    """사진 8장: 단서가 늘수록 사람 위치 위험도 커지게 (점수와 순위가 맞음)."""
    specs = [([], 1, 1), ([_shop(1, "진원서적")], 2, 1), ([_shop(1, "진원서적"), _shop(2, "우산전기")], 3, 1),
             ([_addr(1)], 4, 1), ([_addr(1), _shop(2, "진원서적")], 5, 1), ([_name(1)], 1, 4),
             ([_name(1), _addr(2)], 5, 5), ([_shop(1, "ДОСТАВКА", 0.3)], 2, 1)]
    adir = tmp_path / "analysis"
    ratings = {}
    for k, (els, hl, hi) in enumerate(specs):
        a = analyze(els, cfg, image_id=f"p{k}", image_size=(1000, 800))
        d = adir / f"p{k}"
        d.mkdir(parents=True)
        a.save(d / "analysis.json")
        ratings[f"p{k}"] = {"location": hl, "identity": hi, "range": "neighborhood" if hl >= 3 else "city"}
    rdir = tmp_path / "ratings"
    rdir.mkdir()
    (rdir / "a.json").write_text(json.dumps({"rater": "a", "ratings": ratings}, ensure_ascii=False), encoding="utf-8")
    noisy = {k: {**v, "location": max(1, min(5, v["location"] + (1 if i % 3 == 0 else 0)))}
             for i, (k, v) in enumerate(ratings.items())}
    (rdir / "b.json").write_text(json.dumps({"rater": "b", "ratings": noisy}, ensure_ascii=False), encoding="utf-8")
    return adir, rdir


def test_correlations_agreement_and_low_read_split(cfg, tmp_path):
    adir, rdir = make_set(tmp_path, cfg)
    photos = H.load_photos(adir, cfg)
    raters = H.attach_ratings(photos, rdir)
    assert raters == ["a", "b"] and len(photos) == 8
    assert [p.name for p in photos if p.low_read] == ["p7"]
    rows = {r["ours"] + "|" + r["human"]: r for r in H.correlations(photos, cfg)}
    loc = rows["location_score|location"]
    assert loc["rho_all"] > 0.7 and loc["n_all"] == 8 and loc["n_readable"] == 7
    assert rows["identity_level_confirmed|identity"]["rho_all"] > 0.7
    ag = H.rater_agreement(photos, raters)
    assert {a["axis"] for a in ag} == {"location", "identity"} and all(a["n"] == 8 for a in ag)
    assert next(a for a in ag if a["axis"] == "identity")["kappa"] == pytest.approx(1.0)


def test_mismatch_lists_info_types_not_text(cfg, tmp_path):
    adir, rdir = make_set(tmp_path, cfg)
    photos = H.load_photos(adir, cfg)
    H.attach_ratings(photos, rdir)
    photos[4].human = {"a": {"location": 1, "identity": 1, "range": "unknown"}}   # 주소+간판인데 사람은 1
    mis = H.mismatches(photos, cfg, "location", gap=0.4)
    m = next(r for r in mis if r["photo"] == "p4")
    assert m["direction"] == "과대평가" and "exact_address" in m["info_types"]
    assert "천호대로" not in json.dumps(mis, ensure_ascii=False)


def test_calibrate_changes_only_when_it_helps(cfg, tmp_path):
    adir, rdir = make_set(tmp_path, cfg)
    photos = H.load_photos(adir, cfg)
    H.attach_ratings(photos, rdir)
    params = H.params_from_cfg(cfg)
    assert [p.label for p in params["location"]] == ["neighborhood_clue.location", "weak_clue.location",
                                                    "affiliation.location", "radius.shop_name"]
    mult, before, after = H.calibrate(photos, cfg, "location", params["location"], min_gain=0.02)
    assert after >= before and set(mult) == {p.label for p in params["location"]}
    assert all(v == 1.0 for v in mult.values()) or after >= before + 0.02
    c2 = H.apply_multipliers(cfg, {"neighborhood_clue.location": 0.5, "radius.shop_name": 2.0}, params["location"])
    assert c2["info_weights"]["neighborhood_clue"]["location"] == pytest.approx(0.175)
    assert c2["explain"]["location"]["radius_m"]["shop_name"] == 600
    assert cfg["info_weights"]["neighborhood_clue"]["location"] == 0.35                 # 원본 config는 그대로
    y = H.candidate_yaml(cfg, {"neighborhood_clue.location": 0.5}, params["location"])
    assert "neighborhood_clue: {location: 0.175}" in y and "자동 적용 안 함" in y


def test_cross_validate_and_run_eval_outputs(cfg, tmp_path):
    adir, rdir = make_set(tmp_path, cfg)
    photos = H.load_photos(adir, cfg)
    H.attach_ratings(photos, rdir)
    cv = H.cross_validate(photos, cfg, "location", H.params_from_cfg(cfg)["location"], k=4)
    assert cv["n"] == 8 and not math.isnan(cv["rho_before"]) and len(cv["fold_multipliers"]) == 4
    assert sorted(i for f in H.folds(8, 4) for i in f) == list(range(8))
    out = tmp_path / "eval"
    res = H.run_eval(adir, rdir, out, cfg, log=lambda m: None, k=4)
    rep = (out / "report.md").read_text(encoding="utf-8")
    assert "순위 상관" in rep and "못 읽은 사진 제외" in rep and "평가자끼리 일치도" in rep
    assert (out / "calibrated_candidate.yaml").exists() and (out / "results.json").exists()
    assert res["low_read"] == ["p7"] and res["raters"] == ["a", "b"]
    if res["scatter"]:
        with Image.open(res["scatter"]) as im:
            assert im.width > 500
    assert "홍길동" not in rep and "010-1234" not in rep                              # 원문 없음
