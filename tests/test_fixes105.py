"""일상 사진 105장 결과로 고친 규칙 (모델 없음). 글자는 전부 가짜 예시."""
import pytest

from pg.config import load_config
from pg.info import element_info, is_place_text, receipt_store_name
from pg.schema import Element
from pg.score import analyze, rescore
from pg.verify.patterns import find_patterns

CFG = load_config()


def el(i, cls, text="", det=0.9, ocr=0.95, **kw):
    kw.setdefault("bbox", [0, 0, 100, 50])
    return Element(id=i, cls=cls, source="grounding_dino", det_conf=det, ocr_text=text, ocr_conf=ocr, **kw)


def face(i, det=0.9):
    # 40px (알아볼 수 있는 크기, faces.min_identifiable_px 24 이상). 10px였으나 이제 10px 얼굴은 정보 없음
    return Element(id=i, cls="face", source="face", bbox=[0, 0, 40, 40], det_conf=det)


def info(e):
    return [(t, v) for t, v, _ in element_info(e, CFG)]


def info_types(e):
    return {t for t, _ in info(e)}


# ---------------- 1. 얼굴 상한 ----------------

@pytest.mark.parametrize("n,score", [(1, 15.0), (3, 25.0), (10, 30.0)])
def test_faces_grouped_and_capped(n, score):
    a = analyze([face(i) for i in range(1, n + 1)], CFG)
    assert a.scores["identity"].score == pytest.approx(score)
    assert len([i for i in a.info_items if i.type == "face"]) == 1


def test_face_contribution_split():
    a = analyze([face(i) for i in range(1, 11)], CFG)
    assert all(e.contribution["identity"] == pytest.approx(3.0) for e in a.elements)
    assert all(e.action == "replace" for e in a.elements)            # 작은 얼굴도 새 얼굴 (블러는 기본값 아님)
    # 사용자가 전부 유지로 바꾼 뒤 얼굴 하나를 블러하면 남은 9개로 다시 계산 (상한이라 그대로 30)
    els = a.elements
    for e in els:
        e.action = "keep"
    assert rescore(els, CFG)["identity"] == pytest.approx(30.0)
    els[0].action = "blur"
    assert rescore(els, CFG)["identity"] == pytest.approx(30.0)
    for e in els[:8]:
        e.action = "blur"
    assert rescore(els, CFG)["identity"] == pytest.approx(20.0)   # 2개 남음 → 0.15 + 0.05


# ---------------- 2. 장소 이름처럼 생긴 글자 ----------------

@pytest.mark.parametrize("text", ["행복약국", "망원역", "세화노래타운", "신촌 사진관", "한빛마트 2층", "푸른공원"])
def test_place_like_text_is_clue(text):
    assert "neighborhood_clue" in info_types(el(1, "shop_sign", text))          # clip_agree None


@pytest.mark.parametrize("text,agree", [
    ("인사 잘하기 운동 인사는 밝고 자신있게", True),     # 표어 (CLIP 동의해도 한글 12자 초과, 접미어 없음)
    ("횡단 보도", True),                              # 안내 단어
    ("주정차금지", True),
    ("이별을 준비하고 계십니까?", True),                # 문장 어미
    ("손님 여러분 환영합니다", True),
    ("솔로랭크 Silver 3", None),                      # 접미어 없음 + CLIP 동의 없음
    ("솔로랭크 Silver 3", False),
    ("WIFI 와이파이 PASSWORD abcd1234", True),
])
def test_non_place_text_not_clue(text, agree):
    assert "neighborhood_clue" not in info_types(el(1, "shop_sign", text, clip_agree=agree))


def test_short_sign_name_needs_clip_agreement():
    # (b) 접미어 없는 짧은 간판 이름: 간판류 + CLIP 동의일 때만
    assert is_place_text("소소한하루", CFG, el(1, "shop_sign", clip_agree=True))
    assert not is_place_text("소소한하루", CFG, el(1, "shop_sign", clip_agree=None))
    assert not is_place_text("소소한하루", CFG, el(1, "medicine", clip_agree=True))


def test_single_char_suffix_rules():
    assert is_place_text("다음역 하늘역", CFG)
    assert not is_place_text("우리 모두 함께 운동", CFG)           # '운동'은 흔한 단어
    assert not is_place_text("앞으로 나아가자", CFG)              # 조사 '으로'
    assert not is_place_text("가나다라마바사로", CFG)             # 단어가 한글 6글자 초과


def test_long_text_without_suffix_is_sentence():
    long = "가나다라마 바사아자차 카타파하가 나다라마바"            # 한글 20자 초과
    assert not is_place_text(long, CFG, el(1, "shop_sign", clip_agree=True))
    assert is_place_text(long + " 하늘약국", CFG)                 # 접미어가 있으면 인정


# ---------------- 2-②. 영수증 가게 이름 ----------------

def test_receipt_store_name_skips_header():
    assert receipt_store_name("[영 수 증]-재발행 카페소소 망원점 2026-11-01", CFG) == "카페소소"
    assert receipt_store_name("카페소소 망원점 2026-11-01", CFG) == "카페소소"
    assert receipt_store_name("영수증 고객용 [ 결제 ]", CFG) is None
    assert receipt_store_name("RECEIPT 매출전표 (가맹점용) 하늘분식 본점", CFG) == "하늘분식"
    assert info(el(1, "receipt", "[영 수 증]-재발행 카페소소 망원점")) == [("neighborhood_clue", "text:카페소소")]
    assert "neighborhood_clue" not in info_types(el(1, "receipt", "영수증 고객용 [ 결제 ]"))


# ---------------- 3. 동·호수 ----------------

def unit(text):
    return "unit_number" in info_types(el(1, "apt_unit", text))


@pytest.mark.parametrize("text", ["BEST 2.32 812 800", "2002년 01월 01일", "제SEI-2022-109호", "02 7523",
                                  "제12호", "12", "12345", "1203 2026.01.01", "AB302", "1203!"])
def test_not_unit(text):
    assert not unit(text)


@pytest.mark.parametrize("text", ["101동", "1203호", "3층", "B동", "1203", "B302", "B 302", " 302 "])
def test_is_unit(text):
    assert unit(text)


# ---------------- 4. 전화번호 분류 ----------------

def test_rep_number_pattern():
    hits = {(h.type, h.value) for h in find_patterns("고객센터 1544-7777")}
    assert ("phone_rep", "15447777") in hits
    assert not any(h.type == "phone_rep" for h in find_patterns("010-1588-1234"))   # 휴대폰 안의 숫자


def test_business_numbers_are_location():
    a = analyze([el(1, "receipt", "하늘분식 TEL 053-123-4567", clip_agree=True)], CFG)
    assert a.scores["identity"].score == 0
    a = analyze([el(1, "screen", "A/S 문의 1544-7777", clip_agree=True)], CFG)
    assert a.scores["identity"].score == 0 and a.scores["location"].score == 0
    assert info(el(1, "screen", "A/S 문의 1544-7777", clip_agree=True)) == []        # 대표번호는 정보 없음
    # 개인 물건이라도 지역번호는 업체 번호
    assert "phone_full" not in info_types(el(1, "parcel_mail", "보내는 곳 02-123-4567"))


def test_mobile_identity_only_on_personal_items():
    assert "phone_full" in info_types(el(1, "parcel_mail", "010-1234-5678"))        # 송장 → 신원
    assert "phone_full" in info_types(el(1, "screen", "010-1234-5678"))
    assert "phone_full" not in info_types(el(1, "receipt", "010-1234-5678"))        # 영수증 → 위치 단서
    assert ("neighborhood_clue", "phone:01012345678") in info(el(1, "receipt", "010-1234-5678"))
    assert "phone_full" not in info_types(el(1, "payment_card", "010-1234-5678"))   # 목록 밖 클래스
    assert "phone_partial" in info_types(el(1, "delivery_sticker", "010-****-1234"))  # 가려진 번호 = 휴대폰


# ---------------- 5. 글자 없는 물건 ----------------

def test_no_assumed_name_without_text():
    assert "name" not in info_types(el(1, "medicine", "", clip_agree=True))
    assert "name" not in info_types(el(1, "medicine", "약", ocr=0.3, clip_agree=True))   # 읽힘 기준 미달
    assert "name" in info_types(el(1, "medicine", "아침 저녁 식후 30분", clip_agree=True))


# ---------------- 6. 기여도 음수 방지 ----------------

def test_contributions_never_negative():
    els = [el(1, "parcel_mail", "받는분 김민수"), el(2, "delivery_sticker", "010-1234-5678"),
           el(3, "id_badge", "하늘상사 김민수 010-1234-5678"), face(4)]
    a = analyze(els, CFG)
    assert any(i.type == "name_combo" for i in a.info_items)
    assert all(v >= 0 for e in a.elements for v in e.contribution.values())


# ---------------- v2 후속: 대표번호·숫자 섞인 단어·서식 칸 제목 ----------------

def test_rep_number_no_info():
    assert info(el(1, "screen", "1588-1234", clip_agree=True)) == []
    assert analyze([el(1, "screen", "1588-1234", clip_agree=True)], CFG).scores["location"].score == 0
    # 지역번호는 그대로 위치 단서
    assert ("neighborhood_clue", "phone:0531234567") in info(el(1, "receipt", "053-123-4567"))


def test_number_words_not_place_suffix():
    assert "neighborhood_clue" not in info_types(el(1, "shop_sign", "2002년 01월 01일(시)06시 50분"))
    assert not is_place_text("06시 50분", CFG)
    assert "neighborhood_clue" in info_types(el(1, "shop_sign", "망원역"))
    assert "neighborhood_clue" in info_types(el(1, "shop_sign", "수성구"))


def test_korean_name_form_labels():
    def names(text):
        return {h.value for h in find_patterns(text) if h.type == "name"}
    assert names("이름 학과 남자") == set()
    assert names("성명: 연락처") == set()
    assert names("이름 전화번호") == set()             # 4글자 + 칸 제목으로 시작
    assert names("이름 홍길동") == {"홍길동"}
    assert names("성명 주소연") == {"주소연"}           # 3글자 이하는 정확히 같을 때만 칸 제목
