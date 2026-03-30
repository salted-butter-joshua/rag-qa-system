from __future__ import annotations

import re


_RE_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_RE_MANY_BLANKS = re.compile(r"\n{4,}")
_RE_SPACES = re.compile(r"[ \t]{3,}")


def clean_text(text: str) -> str:
    """Lightweight normalization for noisy extractions (OCR-ish text included)."""
    if not text:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = _RE_CONTROL.sub("", t)
    t = _RE_SPACES.sub("  ", t)
    t = _RE_MANY_BLANKS.sub("\n\n\n", t)
    return t.strip()

