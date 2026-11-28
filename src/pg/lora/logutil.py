"""5단계 스크립트 공용 로그: 화면 + (선택) 파일에 UTF-8로 한 줄씩.

Windows 노트북: 콘솔이 cp949라 한글이 깨지고, PowerShell 5.1의 `>`는 파일을 UTF-16으로 쓴다.
→ 화면 출력은 UTF-8로 바꾸고(안 되면 무시), 백그라운드 실행은 `--log 파일`로 직접 쓴다.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional


def utf8_stdout() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def make_logger(path: Optional[str | Path] = None) -> Callable[[str], None]:
    utf8_stdout()
    p = Path(path) if path else None
    if p is not None:
        p.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        try:
            print(line, flush=True)
        except Exception:
            pass
        if p is not None:
            with open(p, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    return log
