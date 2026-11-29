"""팀 공통 데이터 형식.

모든 단계는 이 파일의 형식만 주고받는다. 필드를 바꾸려면 팀 합의 후 수정.
JSON으로 저장할 때 Element.cls 는 "class" 키로 저장된다.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

# 탐지 클래스 (Grounding DINO 14종 + 별도 모듈 3개)
GDINO_CLASSES = [
    "address_sign", "apt_unit", "shop_sign", "license_plate", "transit_sign",
    "parcel_mail", "delivery_sticker", "receipt", "id_badge", "id_document",
    "payment_card", "ticket", "screen", "medicine",
]
MODULE_CLASSES = ["qr_code", "face", "window_view", "manual_region"]   # manual_region: 4단계에서 직접 그린 영역
ALL_CLASSES = GDINO_CLASSES + MODULE_CLASSES

SOURCES = ["grounding_dino", "qr", "face", "scene", "text_scan", "manual"]   # text_scan: 글자 위치 찾기로 찾은 후보
RISK_TIERS = ["confirmed", "inferred", "weak"]   # 확정 위험 / 추정 위험(확인 필요) / 약한 후보
ACTIONS = ["keep", "erase", "erase_text", "replace", "blur", "fake_qr", "review"]   # erase_text: 간판 글자만 지우기
AXES = ["location", "identity"]


@dataclass
class PatternHit:
    """OCR 글자에서 찾은 패턴 하나. value는 중복 판정에 쓰는 정규화된 값."""
    type: str
    value: str
    raw: str = ""


@dataclass
class TextLine:
    """OCR 줄 하나 (작업 사본 좌표). 글자를 못 읽은 줄도 남긴다(text="", conf=0).
    sensitive: 문서 처리 때 지울 민감한 줄인지
    reason: 그 이유 (pattern:종류 | store | digits | unread | card_digits | card_name)"""
    polygon: list[list[float]]
    text: str = ""
    conf: float = 0.0
    sensitive: bool = False
    reason: str = ""


@dataclass
class Element:
    """사진 속 위험 요소 하나. 단계를 지날 때마다 칸이 채워진다."""
    id: int
    cls: str
    source: str
    bbox: Optional[list[float]] = None          # [x1, y1, x2, y2] (작업 사본 좌표)
    det_conf: float = 1.0
    # 2단계 OCR + 패턴
    ocr_text: str = ""
    ocr_conf: float = 0.0
    patterns: list[PatternHit] = field(default_factory=list)
    text_polygons: list[list[list[float]]] = field(default_factory=list)
    text_lines: list[TextLine] = field(default_factory=list)   # 줄 단위 기록 (못 읽은 줄 포함). 예전 파일은 빈 목록
    ocr_mirrored: bool = False                   # 좌우로 뒤집어 읽은 결과를 씀 (거울 속 글자). 예전 파일은 False
    qr_data: str = ""                            # QR 해독 결과
    # 3단계 CLIP
    clip_label: str = ""
    # CLIP이 G-DINO 클래스(또는 같은 그룹)에 동의했는지. None = CLIP 안 돌림 (예전 파일도 None으로 읽힘)
    # 신원 클래스(evidence_required_for)는 False면 클래스만으로 생기는 정보를 인정하지 않는다.
    clip_agree: Optional[bool] = None
    # 4단계 마스크
    mask_type: str = ""                          # text | bbox | ellipse
    mask: str = ""                               # 마스크 파일 경로
    # 6단계 점수
    contribution: dict[str, float] = field(default_factory=lambda: {"location": 0.0, "identity": 0.0})
    level: str = "none"                          # red | orange | yellow | none
    needs_review: bool = False
    # 후보 등급: confirmed(확정) | inferred(추정, 확인 필요) | weak(약한 후보). 예전 파일은 "" → info.risk_tier로 계산
    risk_tier: str = ""
    # 7단계 선택
    action: str = "keep"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["class"] = d.pop("cls")
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Element":
        d = dict(d)
        d["cls"] = d.pop("class")
        d["patterns"] = [PatternHit(**p) for p in d.get("patterns", [])]
        d["text_lines"] = [l if isinstance(l, TextLine) else TextLine(**l) for l in d.get("text_lines", []) or []]
        return cls(**d)


@dataclass
class InfoItem:
    """노출된 정보 항목 하나. 같은 (type, value)는 하나로 합쳐진다."""
    type: str
    value: str
    conf: float                                  # 확신도 계수 (0~1)
    sources: list[int] = field(default_factory=list)   # 근거 요소 id


@dataclass
class AxisScore:
    score: float                                 # 0~100
    band: str                                    # green | yellow | red
    top_reasons: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Analysis:
    """1차 아웃풋."""
    image_id: str
    elements: list[Element]
    info_items: list[InfoItem]
    scores: dict[str, AxisScore]
    review: list[int] = field(default_factory=list)    # 확인 필요 요소 id
    # 사람이 읽는 설명 (pg.explain): 위치 반경·단계, 신원 특정 단계 (확정만 / 추정 포함). 예전 파일은 빈 dict
    explain: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "elements": [e.to_dict() for e in self.elements],
            "info_items": [asdict(i) for i in self.info_items],
            "scores": {k: asdict(v) for k, v in self.scores.items()},
            "review": self.review,
            "explain": self.explain,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_elements(path: str | Path) -> list[Element]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["elements"] if isinstance(data, dict) else data
    return [Element.from_dict(d) for d in items]
