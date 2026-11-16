"""문서류·결제 카드의 '민감한 줄' 판정 (3단계에서 그 줄만 지운다).

민감한 줄 (TextLine.sensitive=True, reason):
  unread        글자를 못 읽은 줄 (빈 글자 또는 확신도 < confidence.ocr_min) — 카드번호 줄을 놓치지 않게
  pattern:종류  줄 글자에서 개인정보 패턴(주소·전화·카드·가려진 카드·사업자번호·이름…)이 나옴 (대표번호 제외)
  store         영수증 가게 이름이 든 줄
  digits        날짜·시간·금액을 뺀 숫자가 8자리 이상
  card_digits   결제 카드: 숫자 4개 이상인 줄
  card_name     결제 카드: 영문 대문자 단어 2~3개 줄 (카드 주인 이름)
"""
from __future__ import annotations

import re
from typing import Any

from pg.schema import Element, TextLine

_DATE = re.compile(r"\d{2,4}\s?[./-]\s?\d{1,2}\s?[./-]\s?\d{1,2}")
_TIME = re.compile(r"\d{1,2}\s?:\s?\d{2}(?:\s?:\s?\d{2})?")
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+(?:\s?원)?|\d+\s?원")
_CARD_NAME = re.compile(r"[A-Z]{2,}(?:\s[A-Z]{1,}){1,2}")


def digits_without_date_time_amount(text: str) -> int:
    t = _DATE.sub(" ", text)
    t = _TIME.sub(" ", t)
    t = _AMOUNT.sub(" ", t)
    return len(re.findall(r"\d", t))


def line_reason(line: TextLine, e: Element, cfg: dict[str, Any], store: str | None) -> str:
    from pg.info import pattern_opts
    from pg.verify.patterns import find_patterns
    text = line.text.strip()
    if not text or line.conf < cfg["confidence"]["ocr_min"]:
        return "unread"
    hits = [h for h in find_patterns(text, **pattern_opts(cfg)) if h.type != "phone_rep"]
    if hits:
        return "pattern:" + hits[0].type
    if store and store in text:
        return "store"
    if digits_without_date_time_amount(text) >= 8:
        return "digits"
    if e.cls == "payment_card":
        if len(re.findall(r"\d", text)) >= 4:
            return "card_digits"
        if _CARD_NAME.fullmatch(text):
            return "card_name"
    return ""


def mark_sensitive(e: Element, cfg: dict[str, Any]) -> None:
    """line_classes(문서류 + 결제 카드)만. 그 밖의 클래스는 줄을 기록만 하고 민감 표시는 안 함."""
    if e.cls not in (cfg.get("line_classes", []) or []):
        for l in e.text_lines:
            l.sensitive, l.reason = False, ""
        return
    store = None
    if e.cls == "receipt" and e.ocr_text:
        from pg.info import receipt_store_name
        store = receipt_store_name(e.ocr_text, cfg)
    for l in e.text_lines:
        l.reason = line_reason(l, e, cfg, store)
        l.sensitive = bool(l.reason)
