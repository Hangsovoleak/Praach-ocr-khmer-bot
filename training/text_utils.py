"""Shared Khmer Unicode hygiene & split classification helpers for training/."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

try:
    from khmernormalizer import khnormal as _khnormal
    from khmernormalizer import normalize as _kh_normalize_pkg
except ImportError:  # pragma: no cover
    _khnormal = None  # type: ignore[assignment]
    _kh_normalize_pkg = None  # type: ignore[assignment]

_CAT_BASE = 1
_CAT_ZFCOENG = 4
_CAT_COENG = 3

_RE_DUP_INVIS = re.compile("([\u200C\u200D]\u17D2?|\u17D2\u200D)[\u17D2\u200C\u200D]+")
_RE_COENG_RO_ORDER = re.compile(r"(\u17D2\u179A)(\u17D2[\u1780-\u17B3])")
_RE_COENG_DA = re.compile(r"\u17D2\u178A")
_RE_STRAY_INVIS = re.compile(r"[\u200B\u200E\u200F\u2028\u2029\u2060\uFEFF]")
_RE_INLINE_WS = re.compile(r"[^\S\n]+")
_RE_DUP_KH_MARKS = re.compile(r"([\u17B6-\u17D1\u17D3\u17DD])\1+")

if _khnormal is not None:
    _RE_SHIFT_S1 = re.compile(
        f"({_khnormal.khres['STRONG']}{_khnormal.khres['FCOENG']}?[\u17C1-\u17C5]?)\u17BB(?={_khnormal.khres['VAA']}|\u17D0)"
    )
    _RE_SHIFT_S2 = re.compile(
        f"({_khnormal.khres['NSTRONG']}{_khnormal.khres['FCOENG']}?[\u17C1-\u17C5]?)\u17BB(?={_khnormal.khres['VAA']}|\u17D0)"
    )
else:  # pragma: no cover
    _RE_SHIFT_S1 = None
    _RE_SHIFT_S2 = None


def has_khmer(text: str) -> bool:
    return any("\u1780" <= ch <= "\u17FF" for ch in text)


def normalize_khmer_label(text: str, *, use_full_khmernormalizer: bool = False) -> str:
    """Normalize ground-truth OCR labels with khmernormalizer safely.

    Uses ``khmernormalizer.khnormal`` rules with the coeng-chaining bug fix
    (preventing ``charcats[i-1] == COENG`` from corrupting subsequent syllables
    such as កម្ពុជា -> កម្ពជុា) and leaves English, numbers, URLs, emails, and
    dates untouched.
    """
    if not text:
        return ""

    if use_full_khmernormalizer and _kh_normalize_pkg is not None:
        text = _kh_normalize_pkg(text, remove_zwsp=True)
    else:
        text = unicodedata.normalize("NFC", text)
        text = _RE_STRAY_INVIS.sub("", text)
        text = _RE_DUP_KH_MARKS.sub(r"\1", text)

    if has_khmer(text) and _khnormal is not None:
        charcats = [_khnormal.charcat(ch).value for ch in text]
        n = len(charcats)
        i = 1
        while i < n:
            if text[i - 1] == "\u17D2":
                if text[i] == "\u200D" and i + 1 < n and charcats[i + 1] == _CAT_BASE:
                    charcats[i] = _CAT_COENG
                    charcats[i + 1] = _CAT_COENG
                    i += 2
                    continue
                if charcats[i] in (_CAT_BASE, _CAT_ZFCOENG):
                    charcats[i] = _CAT_COENG
            i += 1

        out: list[str] = []
        i = 0
        while i < n:
            if charcats[i] != _CAT_BASE:
                out.append(text[i])
                i += 1
                continue
            j = i + 1
            while j < n and charcats[j] > _CAT_BASE:
                j += 1
            ordered = sorted(range(i, j), key=lambda idx: (charcats[idx], idx))
            cluster = "".join(text[idx] for idx in ordered)
            cluster = _RE_DUP_INVIS.sub(r"\1", cluster)
            cluster = re.sub("\u17C1([\u17BB-\u17BD]?)\u17B8", "\u17BE\\1", cluster)
            cluster = re.sub("\u17C1([\u17BB-\u17BD]?)\u17B6", "\u17C4\\1", cluster)
            cluster = cluster.replace("\u17BE\u17BB", "\u17BB\u17BE")
            if _RE_SHIFT_S1 is not None and _RE_SHIFT_S2 is not None:
                cluster = _RE_SHIFT_S1.sub("\\1\u17CA", cluster)
                cluster = _RE_SHIFT_S2.sub("\\1\u17C9", cluster)
            cluster = _RE_COENG_RO_ORDER.sub(r"\2\1", cluster)
            cluster = _RE_COENG_DA.sub("\u17D2\u178F", cluster)
            out.append(cluster)
            i = j
        text = "".join(out)

    text = _RE_INLINE_WS.sub(" ", text).strip()
    return text


def classify_eval_split(record: dict[str, Any]) -> str:
    """Assign a sample to 'footer', 'khmer', or 'english' evaluation split."""
    zone = str(record.get("zone") or "").lower()
    explicit = str(record.get("split") or "").lower()
    font_size = record.get("font_size")
    height_px = record.get("height") or record.get("height_px")

    if zone == "footer" or explicit == "footer":
        return "footer"
    if isinstance(font_size, (int, float)) and font_size <= 18:
        return "footer"
    if isinstance(height_px, (int, float)) and 0 < height_px <= 24:
        return "footer"

    label = str(record.get("corrected_text") or record.get("text") or record.get("gt") or "")
    if has_khmer(label):
        return "khmer"
    return "english"
