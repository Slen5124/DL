from pg.verify.patterns import find_patterns, luhn_ok, qr_patterns


def types(text):
    return {(h.type, h.value) for h in find_patterns(text)}


def test_luhn():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")


def test_card_number_valid_and_invalid():
    assert ("card_number", "4111111111111111") in types("카드 4111 1111 1111 1111")
    assert not any(t == "card_number" for t, _ in types("4111 1111 1111 1112"))


def test_card_digits_not_reported_as_phone():
    assert not any(t.startswith("phone") for t, _ in types("4111-1111-1111-1111"))


def test_phone_full_and_partial():
    assert ("phone_full", "01012345678") in types("연락처 010-1234-5678")
    assert ("phone_partial", "tail:5821") in types("010-****-5821")


def test_rrn():
    assert ("rrn", "9001011234567") in types("900101-1234567")
    assert not any(t == "rrn" for t, _ in types("901301-1234567"))  # 13월은 무효


def test_plate():
    assert ("vehicle_plate", "12가3456") in types("12가 3456")


def test_plate_valid_chars():
    assert ("vehicle_plate", "123허4567") in types("123허 4567")
    assert ("vehicle_plate", "12가3456") in types("12가 3456")


def test_apt_unit_is_not_plate():
    hits = types("101동 1203호")
    assert not any(t == "vehicle_plate" for t, _ in hits)
    assert any(t == "apt_unit" for t, _ in hits)


def test_english_name_needs_colon_and_skips_stopwords():
    assert not any(t == "name" for t, _ in types("Name Room No"))      # 안내문 칸 제목
    assert ("name", "John Kim") in types("Name: John Kim")
    assert not any(t == "name" for t, _ in types("Name: Room 302"))
    assert ("name", "John") in types("Name: John Tel 010")              # 금지어 앞까지만
    assert ("name", "홍길동") in types("받는분 홍길동")                    # 한글은 그대로


def test_road_address():
    assert ("road_address", "망원로 12") in types("서울 마포구 망원로 12")
    assert ("road_address", "월드컵북로4길 21-3") in types("월드컵북로4길 21-3")


def test_apt_unit_full_not_split():
    t = types("101동 1203호")
    assert ("apt_unit", "101동1203호") in t
    assert ("apt_unit", "101동") not in t


def test_dong_name_and_stopwords():
    assert ("dong", "망원동") in types("망원동 ***-**")
    assert not any(t == "dong" for t, _ in types("자동 결제"))
    assert not any(t == "dong" for t, _ in types("101동"))


def test_booking_ref_needs_context():
    assert ("booking_ref", "ABC123") in types("예약번호 ABC123")
    assert not any(t == "booking_ref" for t, _ in types("ABC123"))


def test_name_with_label():
    assert ("name", "김민수") in types("받는분: 김민수")


def test_boarding_pass_qr():
    bcbp = "M1KIM/MINSU           EABC123 ICNNRTKE 0705 123Y012A0012 100"
    assert any(h.type == "boarding_pass" for h in qr_patterns(bcbp))
    assert not any(h.type == "boarding_pass" for h in qr_patterns("https://menu.example.com"))


def test_myeon_eup_only_short_place_names():
    for s in ["걸어주시면", "하시면", "보내주시면", "확인하시면 됩니다", "드시면"]:
        assert not any(t == "dong" for t, _ in types(s)), s
    assert ("dong", "봉평면") in types("평창군 봉평면")
    assert ("dong", "조치원읍") in types("세종시 조치원읍")
    assert ("dong", "망원동") in types("망원동")
    assert ("dong", "신림동") in types("서울 관악구 신림동")
