"""OCR 글자에서 개인정보 패턴을 찾는 규칙 (2단계).

모델 없이 정규식과 검증 공식만 사용한다. 새 패턴은 PATTERN_FUNCS에 추가.
반환값의 value는 '같은 정보인지' 판정할 때 쓰는 정규화 값이다.
"""
from __future__ import annotations

import re
from typing import Callable

from pg.schema import PatternHit

# ---------- 검증 공식 ----------

def luhn_ok(digits: str) -> bool:
    """카드번호 검증 공식 (룬 알고리즘)."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _only_digits(s: str) -> str:
    return re.sub(r"\D", "", s)


# ---------- 개별 패턴 ----------

# 050x: 안심번호(택배 송장의 받는 사람 가상 번호 0508-xxxx-xxxx 등) — 휴대폰처럼 개인 번호로 봄
_PHONE_FULL = re.compile(r"(?<!\d)(01[016789]|050\d|0[2-6]\d?)[-.\s]?(\d{3,4})[-.\s]?(\d{4})(?!\d)")
_PHONE_MASKED = re.compile(r"(?<!\d)(?:01[016789][-.\s]?)?[*xX]{3,4}[-.\s]?(\d{4})(?!\d)")
# 대표번호 15xx·16xx·18xx-xxxx (업체 번호)
_PHONE_REP = re.compile(r"(?<![\d-])(1[568]\d{2})[-.\s]?(\d{4})(?!\d)")
# 지역번호 없는 가게 번호: "T." "TEL" "Tel" "☎" "전화(번호)" 바로 뒤의 3~4자리-4자리만 (라벨 없는 숫자는 날짜·가격과
# 헷갈려 인식 안 함). 뒤에 숫자가 더 이어지면(010-1234-5678 같은 전체 번호) 제외
_PHONE_LOCAL = re.compile(r"(?:\bT\.|\bTEL\b\.?|\bTel\b\.?|\btel\b\.?|☎|전화(?:번호)?)\s*[:.]?\s*"
                          r"(?<!\d)(\d{3,4})[-.\s](\d{4})(?![-.\s]?\d)")
_MOBILE_PREFIX = re.compile(r"^01[016789]")
_LANDLINE_PREFIX = re.compile(r"^(02|0[3-6][1-5])")


def phone_kind(hit: PatternHit) -> str:
    """'business'(지역번호·대표번호) 또는 'mobile'(휴대폰, 가려진 번호 포함)."""
    if hit.type == "phone_rep" or (hit.type == "phone_full" and _LANDLINE_PREFIX.match(hit.value)):
        return "business"
    return "mobile"


def find_phone(text: str) -> list[PatternHit]:
    hits = []
    for m in _PHONE_FULL.finditer(text):
        hits.append(PatternHit("phone_full", _only_digits(m.group(0)), m.group(0)))
    for m in _PHONE_MASKED.finditer(text):
        hits.append(PatternHit("phone_partial", "tail:" + m.group(1), m.group(0)))
    for m in _PHONE_REP.finditer(text):
        hits.append(PatternHit("phone_rep", _only_digits(m.group(0)), m.group(0)))
    full = {h.raw for h in hits}
    for m in _PHONE_LOCAL.finditer(text):
        d = m.group(1) + m.group(2)
        if d.startswith("0") or any(d in _only_digits(r) for r in full):
            continue                                  # 0으로 시작(지역번호·휴대폰 앞부분)이거나 이미 전체 번호로 잡힘
        hits.append(PatternHit("phone_local", d, m.group(0)))
    return hits


_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


def find_card_number(text: str) -> list[PatternHit]:
    hits = []
    for m in _CARD.finditer(text):
        d = _only_digits(m.group(0))
        if len(d) in (15, 16) and luhn_ok(d):
            hits.append(PatternHit("card_number", d, m.group(0)))
    return hits


_RRN = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})[-\s]?([1-4])(\d{6})(?!\d)")


def find_rrn(text: str) -> list[PatternHit]:
    hits = []
    for m in _RRN.finditer(text):
        month, day = int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            hits.append(PatternHit("rrn", _only_digits(m.group(0)), m.group(0)))
    return hits


# 번호판 가운데 글자는 실제로 쓰이는 글자만 (아무 한글이나 허용하면 "101동 1203호"가 번호판으로 잡힘)
PLATE_CHARS = (
    "가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주"
    "아바사자배하허호육해공국합"
)
# 숫자·한글·숫자 사이에 OCR 잡음 문자(공백 © · - •)가 0~3개 끼어도 허용
_PLATE_NOISE = r"[\s©·\-•]{0,3}"
# 신형: 지역명 없음 → 가운데 글자는 번호판 글자 목록만
_PLATE = re.compile(rf"(?<!\d)(\d{{2,3}}){_PLATE_NOISE}([{PLATE_CHARS}]){_PLATE_NOISE}(\d{{4}})(?!\d)")
# 구형: 지역명이 앞에 붙음 → 지역명 자체가 강한 증거라 가운데 글자는 아무 한글 (OCR이 '고'를 '그'로 읽는 경우 등)
PLATE_REGIONS = "서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주"
_PLATE_OLD = re.compile(rf"({PLATE_REGIONS})\s?(\d{{1,2}}){_PLATE_NOISE}([가-힣]){_PLATE_NOISE}(\d{{4}})(?!\d)")


def find_plate(text: str) -> list[PatternHit]:
    hits, spans = [], []
    for m in _PLATE_OLD.finditer(text):
        hits.append(PatternHit("vehicle_plate", "".join(m.groups()), m.group(0)))
        spans.append(m.span())
    for m in _PLATE.finditer(text):
        if any(m.start() < e and s < m.end() for s, e in spans):   # 구형으로 이미 잡힌 부분
            continue
        hits.append(PatternHit("vehicle_plate", "".join(m.groups()), m.group(0)))
    return hits


# 도로명과 번호 사이에 로마자 표기("Usanchogyo-gil", "Jingwan 1-ro")가 끼어도 인식.
# 로마자 부분은 -ro / -gil / -daero 로 끝나는 형태만 건너뛴다 (오탐 방지)
_ROAD_ROMAN = r"(?:[A-Za-z][A-Za-z0-9]*(?:[ -][A-Za-z0-9]+)*-(?i:daero|ro|gil)\s?)"
_ROAD = re.compile(r"([가-힣0-9]{1,10}(?:대로|로|길))\s?" + _ROAD_ROMAN + r"?(\d{1,4}(?:-\d{1,4})?)(?!\d)")


def find_road_address(text: str) -> list[PatternHit]:
    hits = []
    for m in _ROAD.finditer(text):
        hits.append(PatternHit("road_address", f"{m.group(1)} {m.group(2)}", m.group(0)))
    return hits


# 앞에 하이픈이 붙은 번호(문서번호 "제ABC-2022-109호")는 동·호수가 아님
_UNIT_FULL = re.compile(r"(?<![\d-])(\d{1,4})\s?동\s?(\d{1,4})\s?호")
_UNIT_DONG = re.compile(r"(?<![\d-])(\d{2,4})\s?동(?![가-힣])")
_UNIT_HO = re.compile(r"(?<![\d-])(\d{3,4})\s?호(?![가-힣])")
_DOC_NO = re.compile(r"제\s?[0-9A-Za-z][0-9A-Za-z\-]*\s?호")


def find_apt_unit(text: str) -> list[PatternHit]:
    hits = []
    full_spans = []
    doc_spans = [m.span() for m in _DOC_NO.finditer(text)]     # 문서번호 "제…호" 안은 건너뜀
    for m in _UNIT_FULL.finditer(text):
        if any(a < m.end() and m.start() < b for a, b in doc_spans):
            continue
        hits.append(PatternHit("apt_unit", f"{m.group(1)}동{m.group(2)}호", m.group(0)))
        full_spans.append(m.span())

    def inside(span):
        return any(a <= span[0] and span[1] <= b for a, b in full_spans)

    for rx, suffix in ((_UNIT_DONG, "동"), (_UNIT_HO, "호")):
        for m in rx.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in doc_spans):
                continue
            if not inside(m.span()):
                hits.append(PatternHit("apt_unit", f"{m.group(1)}{suffix}", m.group(0)))
    return hits


_DONG_NAME = re.compile(r"(?<![가-힣0-9])([가-힣]{1,6}(?:동|읍|면))(?![가-힣0-9])")
_DONG_STOPWORDS = {"자동", "이동", "운동", "활동", "행동", "작동", "변동", "공동", "가동", "출동", "연동", "진동", "감동", "노동"}


DEFAULT_MYEON_SUFFIX_STOPWORDS = ("시면", "으면", "하면", "되면", "이면", "라면", "다면", "려면", "주면", "보면")


def find_dong_name(text: str, myeon_stopwords=None) -> list[PatternHit]:
    """동은 지금처럼. 읍·면은 전체 2~4글자이고 문장 어미(…하시면, …보내주시면)로 끝나지 않을 때만."""
    suffixes = tuple(DEFAULT_MYEON_SUFFIX_STOPWORDS if myeon_stopwords is None else myeon_stopwords)
    hits = []
    for m in _DONG_NAME.finditer(text):
        name = m.group(1)
        if name in _DONG_STOPWORDS or len(name) < 2:
            continue
        if name[-1] in "읍면" and (len(name) > 4 or name.endswith(suffixes)):
            continue
        hits.append(PatternHit("dong", name, name))
    return hits


_BOOKING_CTX = re.compile(r"(예약\s?번호|확인\s?번호|PNR|Booking|Confirmation|Reservation)", re.I)
_BOOKING = re.compile(r"(?<![A-Z0-9])([A-Z0-9]{6})(?![A-Z0-9])")


DEFAULT_BOOKING_STOPWORDS = ("TICKET", "BOARDING", "PASS", "FLIGHT", "GATE", "SEAT", "CLASS", "NAME",
                             "NUMBER", "ETKT", "BAGGAGE")
BOOKING_WINDOW = 20      # 키워드 끝에서 이 글자 수 안에서 시작하는 토큰만


def find_booking_ref(text: str, stopwords=None) -> list[PatternHit]:
    """키워드 뒤 20자 안의 첫 번째 6자리 대문자·숫자 토큰(영문 1자 이상)만. 키워드마다 최대 1개.
    금지어(TICKET 등)와 바로 뒤에 '/'가 붙은 토큰(LEVINE/JOHN 같은 이름 표기)은 건너뛴다."""
    stop = {str(w).upper() for w in (DEFAULT_BOOKING_STOPWORDS if stopwords is None else stopwords)}
    hits, seen = [], set()
    for ctx in _BOOKING_CTX.finditer(text):
        for m in _BOOKING.finditer(text, ctx.end()):
            if m.start() - ctx.end() > BOOKING_WINDOW:
                break
            code = m.group(1)
            if not re.search(r"[A-Z]", code) or code in stop or text[m.end():m.end() + 1] == "/":
                continue
            if code not in seen:
                seen.add(code)
                hits.append(PatternHit("booking_ref", code, code))
            break
    return hits


_NAME_LABEL = r"(받는\s?분|받는\s?사람|수령인|성명|이름|고객명|Name)"
# 한글 이름: 라벨 뒤 콜론 있어도 없어도
_NAME_KO = re.compile(_NAME_LABEL + r"\s*[:：]?\s*([가-힣]{2,4})")
# 영어 이름: 라벨 뒤에 콜론이 있을 때만 ("Name Room No" 같은 안내문 칸 제목은 이름 아님)
_NAME_EN = re.compile(_NAME_LABEL + r"\s*[:：]\s*([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)")
DEFAULT_EN_NAME_STOPWORDS = ("Room", "No", "Tel", "Date", "Time", "Number")


DEFAULT_KO_NAME_STOPWORDS = ("학과", "학번", "성별", "연락처", "전화", "주소", "나이", "생년", "소속", "직위", "직급",
                             "부서", "이메일", "비고", "서명")


def _is_form_label(name: str, ko_stop: set[str]) -> bool:
    """서식 칸 제목인가: 그대로 같거나, 4글자인데 칸 제목으로 시작 ("전화번호", "생년월일").
    3글자 이하는 정확히 같을 때만 (실제 이름이 칸 제목 글자로 시작할 수 있어서)."""
    return name in ko_stop or (len(name) == 4 and any(name.startswith(w) for w in ko_stop))


def find_name(text: str, stopwords=None, ko_stopwords=None) -> list[PatternHit]:
    stop = {str(w).lower() for w in (DEFAULT_EN_NAME_STOPWORDS if stopwords is None else stopwords)}
    ko_stop = {str(w) for w in (DEFAULT_KO_NAME_STOPWORDS if ko_stopwords is None else ko_stopwords)}
    hits = [PatternHit("name", m.group(2), m.group(0)) for m in _NAME_KO.finditer(text)
            if not _is_form_label(m.group(2), ko_stop)]
    for m in _NAME_EN.finditer(text):
        words = []
        for w in m.group(2).split():
            if w.lower() in stop:            # "John Tel" → "John", "Room No" → 없음
                break
            words.append(w)
        if words:
            hits.append(PatternHit("name", " ".join(words), m.group(0)))
    return hits


# 가려진 카드번호: 숫자와 * 4묶음(구분 기호 없어도 됨), * 가 하나 이상이고 숫자 6개 이상 ("1234-56**-****-7890")
_CARD_MASKED = re.compile(r"(?<![\d*#])[\d*#]{4}[ -]?[\d*#]{4}[ -]?[\d*#]{4}[ -]?[\d*#]{3,4}(?![\d*#])")


def find_card_masked(text: str) -> list[PatternHit]:
    hits = []
    for m in _CARD_MASKED.finditer(text):
        raw = m.group(0)
        if re.search(r"[*#]", raw) and len(_only_digits(raw)) >= 6:
            hits.append(PatternHit("card_masked", re.sub(r"[ -]", "", raw), raw))
    return hits


# 사업자등록번호 000-00-00000 (가게 번호 → 위치 단서)
# 운송장 번호: 숫자 10~13자리 (하이픈·공백 허용). 더 긴 숫자 줄의 일부(카드번호 16자리 등)는 안 잡히게
# 앞뒤에 숫자·'구분자+숫자'가 없을 때만. 전화번호·대표번호·사업자번호 모양, 날짜로 시작하는 숫자(YYYYMMDD…),
# 금액(콤마·뒤에 '원')은 제외. 송장·배달 스티커에서만 정보가 된다 (info.element_info, config waybill_classes).
_WAYBILL = re.compile(r"(?<!\d)(?<!\d[ -])(\d(?:[ -]?\d){9,12})(?![ -]?\d)")
_DATE_START = re.compile(r"^(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])")


def find_waybill(text: str) -> list[PatternHit]:
    hits = []
    for m in _WAYBILL.finditer(text):
        raw = m.group(1)
        digits = _only_digits(raw)
        if not 10 <= len(digits) <= 13 or text[m.end():m.end() + 3].lstrip().startswith("원"):
            continue
        if digits.startswith("0"):
            continue                                  # 0으로 시작 = 전화·안심번호 모양 (운송장 번호는 0으로 시작하지 않음)
        if _PHONE_FULL.search(raw) or _PHONE_REP.fullmatch(raw) or _BIZ_NO.fullmatch(raw):
            continue                                  # 전화번호가 들어 있음 ("…로 12 010-1234-5678" = 번지 + 전화)
        if any(len(g) < 3 for g in re.split(r"[ -]", raw)):
            continue                                  # 구분자가 있으면 묶음마다 3자리 이상 (운송장 6123-4567-8901 등)
        if _DATE_START.match(digits):
            continue
        hits.append(PatternHit("waybill", digits, raw))
    return hits


_BIZ_NO = re.compile(r"(?<![\d-])(\d{3})-(\d{2})-(\d{5})(?![\d-])")


def find_business_no(text: str) -> list[PatternHit]:
    return [PatternHit("business_no", _only_digits(m.group(0)), m.group(0)) for m in _BIZ_NO.finditer(text)]


PATTERN_FUNCS: list[Callable[[str], list[PatternHit]]] = [
    find_card_number, find_card_masked, find_business_no, find_rrn, find_phone, find_plate, find_road_address,
    find_apt_unit, find_dong_name, find_booking_ref, find_name, find_waybill,
]


def find_patterns(text: str, name_stopwords=None, myeon_stopwords=None, booking_stopwords=None,
                  ko_name_stopwords=None) -> list[PatternHit]:
    """글자 전체에서 패턴을 찾고 (type, value) 기준으로 중복을 없앤다.
    name_stopwords: 영어 이름에서 뺄 단어 (None이면 기본값, config patterns.en_name_stopwords)
    myeon_stopwords: 읍·면으로 치지 않을 어미 (None이면 기본값, config patterns.myeon_suffix_stopwords)
    booking_stopwords: 예약번호가 아닌 단어 (None이면 기본값, config patterns.booking_stopwords)
    ko_name_stopwords: 한글 이름이 아닌 서식 칸 제목 (None이면 기본값, config patterns.ko_name_stopwords)"""
    if not text:
        return []
    seen, out = set(), []
    card_digits = set()
    for fn in PATTERN_FUNCS:
        if fn is find_name:
            hits = fn(text, name_stopwords, ko_name_stopwords)
        elif fn is find_dong_name:
            hits = fn(text, myeon_stopwords)
        elif fn is find_booking_ref:
            hits = fn(text, booking_stopwords)
        else:
            hits = fn(text)
        for h in hits:
            if h.type == "card_number":
                card_digits.add(h.value)
            # 카드번호 일부가 전화번호로 다시 잡히는 것 방지
            if h.type.startswith("phone") and any(_only_digits(h.raw) in c for c in card_digits):
                continue
            if h.type == "waybill" and any(h.value in c for c in card_digits):
                continue                              # 카드번호(13자리)를 운송장으로 또 세지 않음
            key = (h.type, h.value)
            if key not in seen:
                seen.add(key)
                out.append(h)
    return out


def qr_patterns(qr_data: str) -> list[PatternHit]:
    """QR 해독 결과 판정. 탑승권(BCBP)은 'M1'로 시작한다."""
    if not qr_data:
        return []
    hits = []
    if qr_data.startswith("M1") and len(qr_data) >= 40:
        hits.append(PatternHit("boarding_pass", qr_data[:23].strip(), qr_data[:23]))
    hits.extend(find_patterns(qr_data))
    return hits
