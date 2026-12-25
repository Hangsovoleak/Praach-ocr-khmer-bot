"""Production-ready Khmer + English OCR service built on KhmerOCR and Tesseract.

Features:
- Thread-safe lazy singleton model loading (ONNX weights loaded once per process).
- Structured OCRResult dataclass + backward-compatible dict output via extract().
- EXIF auto-orientation and alpha-safe RGB conversion for all inputs.
- Optional enhance=True preprocessing pipeline tailored for Khmer subscripts (ជើងអក្សរ):
  grayscale, CLAHE adaptive contrast, light edge-preserving denoising, blur-gated
  sharpening, and safe bounded deskewing (no destructive erosion/binarization).
- Khmer Unicode cluster normalization (reordering coengs, compound vowels, shifters)
  plus artifact/whitespace cleanup that preserves paragraph breaks and English/numbers.
- PDF (streaming per-page render via PyMuPDF / pypdfium2 with MAX_PDF_PAGES cap)
  and multi-image support.
"""

from __future__ import annotations

import io
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Literal, Optional, Sequence, Union

import numpy as np
import pytesseract
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover - optional fallback if OpenCV is absent
    cv2 = None  # type: ignore[assignment]

try:
    import pymupdf
except ImportError:  # pragma: no cover - fallback to pypdfium2 or fitz
    try:
        import fitz as pymupdf  # type: ignore[no-redef]
    except ImportError:
        pymupdf = None  # type: ignore[assignment]

try:
    import pypdfium2 as pdfium
except ImportError:  # pragma: no cover - optional alternative PDF backend
    pdfium = None  # type: ignore[assignment]

try:
    from khmernormalizer import khnormal as _khnormal
except ImportError:  # pragma: no cover - fallback implementation below
    _khnormal = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int, minimum: int = 1, maximum: Optional[int] = None) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


MAX_PDF_PAGES: int = _env_int("MAX_PDF_PAGES", default=20, minimum=1, maximum=500)
PDF_DPI: int = _env_int("PDF_DPI", default=200, minimum=72, maximum=300)
DEFAULT_ENHANCE: bool = _env_bool("OCR_ENHANCE_DEFAULT", default=False)
MAX_IMAGE_SIDE: int = _env_int("OCR_MAX_IMAGE_SIDE", default=4096, minimum=512, maximum=12000)

MIN_DET_CONF: float = 0.5
MIN_DET_CONF_ENHANCED: float = 0.35
LOW_DET_MIN_TEXT_CONF: float = 0.85
CROP_PADDING: int = 2
MIN_CROP_SIZE: int = 2
MIN_LINE_CROP_HEIGHT: int = 24
SMALL_CROP_TARGET_HEIGHT: int = 36
HEADER_MAX_Y_RATIO: float = 0.22
FOOTER_MIN_Y_RATIO: float = 0.80
ROW_CENTER_TOLERANCE_RATIO: float = 0.55
EN_MIN_CONF: float = 0.70
KH_SURE_CONF: float = 0.98
EN_OVERRIDE_CONF: float = 0.85

DESKEW_MIN_DEG: float = 0.5
DESKEW_MAX_DEG: float = 15.0
BLUR_LAPLACIAN_THRESHOLD: float = 60.0
PARAGRAPH_GAP_RATIO: float = 1.65

LanguageMode = Literal["auto", "khmer", "english", "mixed"]
OCRInput = Union[Image.Image, Sequence[Image.Image], bytes, bytearray, str, Path, BinaryIO]

# Preserved at module level for backward compatibility with callers using ocr.lock.
lock = threading.Lock()


# ---------------------------------------------------------------------------
# Structured result
# ---------------------------------------------------------------------------

@dataclass
class OCRResult:
    """Structured OCR output returned by OCRService / extract_result()."""

    text: str
    language_mode: str
    page_count: int
    confidence: Optional[float]
    processing_ms: int
    warnings: list[str] = field(default_factory=list)
    detected_languages: list[str] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=lambda: {"header": "", "body": "", "footer": ""})

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict preserving legacy main.py/bot.py keys."""
        return {
            # Legacy keys used by main.py, bot.py, static/index.html, and tests
            "extracted_text": self.text,
            "detected_languages": list(self.detected_languages),
            "confidence": self.confidence,
            "processing_time": round(self.processing_ms / 1000.0, 2),
            # Structured service keys
            "text": self.text,
            "language_mode": self.language_mode,
            "page_count": self.page_count,
            "processing_ms": self.processing_ms,
            "warnings": list(self.warnings),
            "sections": {
                "header": self.sections.get("header", ""),
                "body": self.sections.get("body", ""),
                "footer": self.sections.get("footer", ""),
            },
        }


def format_structured_text(sections: dict[str, str]) -> str:
    """Format header/body/footer sections cleanly for display or chat output."""
    labels = (
        ("header", "📌 Header"),
        ("body", "📄 Body"),
        ("footer", "📎 Footer"),
    )
    blocks: list[str] = []
    for key, title in labels:
        content = (sections.get(key) or "").strip()
        if content:
            blocks.append(f"{title}\n{content}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Thread-safe lazy singleton model loader
# ---------------------------------------------------------------------------

class _ModelCache:
    """Loads and caches KhmerOCR ONNX sessions once per process."""

    def __init__(self) -> None:
        self._init_lock = threading.Lock()
        self._module: Any = None

    def get(self) -> Any:
        if self._module is None:
            with self._init_lock:
                if self._module is None:
                    import khmerocr  # noqa: PLC0415 - lazy import loads ONNX weights once

                    self._module = khmerocr
        return self._module

    @property
    def is_loaded(self) -> bool:
        return self._module is not None


_models = _ModelCache()


def warmup() -> None:
    """Preload KhmerOCR ONNX models eagerly at application startup."""
    _models.get()


def is_loaded() -> bool:
    """Return True if the OCR models have already been loaded into memory."""
    return _models.is_loaded


# ---------------------------------------------------------------------------
# Khmer Unicode normalization & post-processing
# ---------------------------------------------------------------------------

# Category ordering matching SIL International's Khmer encoding spec.
_CAT_OTHER = 0
_CAT_BASE = 1
_CAT_ROBAT = 2
_CAT_COENG = 3
_CAT_ZFCOENG = 4
_CAT_SHIFT = 5
_CAT_Z = 6
_CAT_VPRE = 7
_CAT_VB = 8
_CAT_VA = 9
_CAT_VPOST = 10
_CAT_MS = 11
_CAT_MF = 12

_FALLBACK_CATEGORIES: list[int] = (
    [_CAT_BASE] * 35     # U+1780..U+17A2
    + [_CAT_OTHER] * 2   # U+17A3..U+17A4
    + [_CAT_BASE] * 15   # U+17A5..U+17B3
    + [_CAT_OTHER] * 2   # U+17B4..U+17B5
    + [_CAT_VPOST]       # U+17B6
    + [_CAT_VA] * 4      # U+17B7..U+17BA
    + [_CAT_VB] * 3      # U+17BB..U+17BD
    + [_CAT_VPRE] * 8    # U+17BE..U+17C5
    + [_CAT_MS]          # U+17C6
    + [_CAT_MF] * 2      # U+17C7..U+17C8
    + [_CAT_SHIFT] * 2   # U+17C9..U+17CA
    + [_CAT_MS]          # U+17CB
    + [_CAT_ROBAT]       # U+17CC
    + [_CAT_MS] * 5      # U+17CD..U+17D1
    + [_CAT_COENG]       # U+17D2
    + [_CAT_MS]          # U+17D3
    + [_CAT_OTHER] * 9   # U+17D4..U+17DC
    + [_CAT_MS]          # U+17DD
)

if _khnormal is not None:
    _KHRES = _khnormal.khres

    def _charcat(ch: str) -> int:
        return _khnormal.charcat(ch).value
else:  # pragma: no cover - fallback when khmernormalizer is not installed
    _B = "[\u1780-\u17A2\u17A5-\u17B3\u25CC]"
    _NON_RO = "[\u1780-\u1799\u179B-\u17A2\u17A5-\u17B3]"
    _NON_BA = "[\u1780-\u1793\u1795-\u17A2\u17A5-\u17B3]"
    _S1 = "[\u1780-\u1783\u1785-\u1788\u178A-\u178D\u178F-\u1792\u1795-\u1797\u179E-\u17A0\u17A2]"
    _S2 = "[\u1784\u1780\u178E\u1793\u1794\u1798-\u179D\u17A1\u17A3-\u17B3]"
    _VAA = r"(?:[\u17B7-\u17BA\u17BE\u17BF\u17DD]|\u17B6\u17C6)"
    _FCOENG = f"(?:\u17D2\u200D{_NON_RO})"
    _COENG = f"(?:(?:\u17D2{_NON_RO})?\u17D2{_B})"
    _STRONG = (
        f"{_S1}\u17CC?(?:\u17D2{_NON_BA}(?:\u17D2{_NON_BA})?)?"
        f"|{_NON_BA}\u17CC?(?:\u17D2{_S1}(?:\u17D2{_NON_BA})?|\u17D2{_NON_BA}\u17D2{_S1})"
    )
    _NSTRONG = (
        f"(?:{_S2}\u17CC?(?:\u17D2{_S2}(?:\u17D2{_S2})?)?|\u1794\u17CC?{_COENG}?"
        f"|{_B}\u17CC?(?:\u17D2{_NON_RO}\u17D2\u1794|\u17D2\u1794(?:\u17D2{_B}))?)"
    )
    _KHRES = {
        "STRONG": _STRONG,
        "NSTRONG": _NSTRONG,
        "FCOENG": _FCOENG,
        "VAA": _VAA,
    }

    def _charcat(ch: str) -> int:
        code = ord(ch)
        if 0x1780 <= code <= 0x17DD:
            return _FALLBACK_CATEGORIES[code - 0x1780]
        if code == 0x200C:
            return _CAT_Z
        if code == 0x200D:
            return _CAT_ZFCOENG
        return _CAT_OTHER

_RE_DUP_INVIS = re.compile("([\u200C\u200D]\u17D2?|\u17D2\u200D)[\u17D2\u200C\u200D]+")
_RE_SHIFT_S1 = re.compile(
    f"({_KHRES['STRONG']}{_KHRES['FCOENG']}?[\u17C1-\u17C5]?)\u17BB(?={_KHRES['VAA']}|\u17D0)"
)
_RE_SHIFT_S2 = re.compile(
    f"({_KHRES['NSTRONG']}{_KHRES['FCOENG']}?[\u17C1-\u17C5]?)\u17BB(?={_KHRES['VAA']}|\u17D0)"
)
_RE_COENG_RO_ORDER = re.compile(r"(\u17D2\u179A)(\u17D2[\u1780-\u17B3])")
_RE_COENG_DA = re.compile(r"\u17D2\u178A")

# Safe cleanup regexes that leave English words, numbers, URLs, and symbols intact.
_RE_STRAY_INVIS = re.compile(r"[\u200B\u200E\u200F\u2028\u2029\u2060\uFEFF]")
_RE_CTRL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_RE_INLINE_WS = re.compile(r"[^\S\n]+")
_RE_SPACE_BEFORE_KH_PUNCT = re.compile(r" +([។៕៖ៗ])")
_RE_DUP_KH_PUNCT = re.compile(r"([។៕៖ៗ])\1+")
_RE_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_RE_DUP_KH_MARKS = re.compile(r"([\u17B6-\u17D1\u17D3\u17DD])\1+")
_RE_TRAILING_COENG = re.compile(r"\u17D2+(?=$|[\s។៕៖!?.,;:)])")


def normalize_khmer_unicode(text: str) -> str:
    """Normalize Khmer Unicode syllable codepoint ordering safely.

    Reuses khmernormalizer.khnormal's SIL categories/rules when available while
    fixing the upstream coeng-chaining bug (where ``charcats[i-1] == COENG``
    wrongly absorbs the next syllable's base consonant, e.g. កម្ពុជា -> កម្ពជុា).
    Non-Khmer text (English, numbers, currency, dates) is left untouched.
    """
    if not text:
        return text
    # Fast skip when no Khmer codepoints are present.
    if not any("\u1780" <= ch <= "\u17FF" for ch in text):
        return text

    charcats = [_charcat(ch) for ch in text]
    n = len(charcats)

    # Mark only the consonant (or ZWJ + consonant) immediately after U+17D2 as COENG.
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
        # Stable sort within the Khmer syllable cluster by SIL category.
        ordered = sorted(range(i, j), key=lambda idx: (charcats[idx], idx))
        cluster = "".join(text[idx] for idx in ordered)

        cluster = _RE_DUP_INVIS.sub(r"\1", cluster)
        # Canonicalize split compound vowels (e.g. េ + ី -> ើ, េ + ា -> ោ).
        cluster = re.sub("\u17C1([\u17BB-\u17BD]?)\u17B8", "\u17BE\\1", cluster)
        cluster = re.sub("\u17C1([\u17BB-\u17BD]?)\u17B6", "\u17C4\\1", cluster)
        cluster = cluster.replace("\u17BE\u17BB", "\u17BB\u17BE")
        # Normalize -u before upper vowels to the appropriate consonant shifter.
        cluster = _RE_SHIFT_S1.sub("\\1\u17CA", cluster)
        cluster = _RE_SHIFT_S2.sub("\\1\u17C9", cluster)
        # Canonical subscript ordering: coeng ro follows any other coeng; ្ដ -> ្ត.
        cluster = _RE_COENG_RO_ORDER.sub(r"\2\1", cluster)
        cluster = _RE_COENG_DA.sub("\u17D2\u178F", cluster)

        out.append(cluster)
        i = j

    return "".join(out)


def postprocess_text(text: str) -> str:
    """Normalize Khmer Unicode order and clean OCR artifacts.

    Preserves paragraph breaks (up to one blank line) and keeps mixed English
    words, punctuation, currencies, and dates intact.
    """
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _RE_STRAY_INVIS.sub("", text)
    text = _RE_CTRL_CHARS.sub("", text)
    # Collapse duplicate combining Khmer marks (e.g. doubled vowels from noisy OCR).
    text = _RE_DUP_KH_MARKS.sub(r"\1", text)
    text = _RE_TRAILING_COENG.sub("", text)
    text = normalize_khmer_unicode(text)

    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = _RE_INLINE_WS.sub(" ", raw_line).strip()
        if line:
            line = _RE_SPACE_BEFORE_KH_PUNCT.sub(r"\1", line)
            line = _RE_DUP_KH_PUNCT.sub(r"\1", line)
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = _RE_MULTI_BLANK_LINES.sub("\n\n", result)
    return result.strip()


# ---------------------------------------------------------------------------
# Image preprocessing pipeline
# ---------------------------------------------------------------------------

def orient_image(image: Image.Image) -> Image.Image:
    """Auto-orient via EXIF metadata and convert safely to RGB.

    Transparent images (RGBA/LA/P with alpha) are composited onto a white
    background so black transparency never obscures text.
    """
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in ("RGBA", "LA") or (oriented.mode == "P" and "transparency" in oriented.info):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return oriented.convert("RGB")


def _cap_dimensions(image: Image.Image, max_side: int = MAX_IMAGE_SIDE) -> Image.Image:
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document skew angle in degrees from text-line contours.

    Returns 0.0 when confidence is low or when the detected angle falls outside
    ``[DESKEW_MIN_DEG, DESKEW_MAX_DEG]``, avoiding spurious rotations.
    """
    if cv2 is None or gray.size == 0:
        return 0.0

    h, w = gray.shape[:2]
    if h < 40 or w < 40:
        return 0.0

    # Work on a downscaled copy for speed and scale-invariant kernel sizing.
    scale = min(1.0, 1200.0 / float(max(w, h)))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray

    # Adaptive threshold solely for angle measurement (never fed into OCR).
    binary = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15
    )
    # Connect characters horizontally into text-line strips without eroding glyphs.
    kw = max(15, min(60, small.shape[1] // 25))
    kh = max(3, min(7, small.shape[0] // 200))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles: list[float] = []
    min_area = max(300.0, (small.shape[0] * small.shape[1]) * 0.0005)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        (_, _), (rw, rh), angle = cv2.minAreaRect(cnt)
        if rw <= 0 or rh <= 0:
            continue
        long_side, short_side = max(rw, rh), min(rw, rh)
        if long_side / short_side < 2.2:
            continue
        # Normalize angle to [-45, 45] relative to the horizontal baseline.
        if rw < rh:
            angle += 90.0
        if angle > 45.0:
            angle -= 90.0
        elif angle < -45.0:
            angle += 90.0
        if abs(angle) <= DESKEW_MAX_DEG:
            angles.append(float(angle))

    if not angles:
        return 0.0

    median = float(np.median(angles))
    if abs(median) < DESKEW_MIN_DEG or abs(median) > DESKEW_MAX_DEG:
        return 0.0

    # Reject noisy estimates when line angles disagree sharply.
    if len(angles) >= 3 and float(np.std(angles)) > 4.0:
        return 0.0

    return median


def deskew_image(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate grayscale image by ``angle`` degrees with cubic interpolation and white fill."""
    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(round((h * sin) + (w * cos)))
    new_h = int(round((h * cos) + (w * sin)))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        gray,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _gentle_unsharp_mask(gray: np.ndarray) -> np.ndarray:
    """Apply mild unsharp masking only for genuinely blurry images."""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(gray, 1.35, blurred, -0.35, 0)


def preprocess_image(
    image: Image.Image,
    enhance: bool = False,
    warnings: Optional[list[str]] = None,
) -> Image.Image:
    """Prepare an image for OCR.

    Always applies EXIF auto-orientation and safe RGB conversion.
    When ``enhance=True``, runs a Khmer-safe enhancement pipeline:
    grayscale -> CLAHE adaptive contrast -> light bilateral denoising ->
    optional blur-gated sharpening -> safe bounded deskewing.
    No morphological erosion or harsh global binarization is used, preserving
    thin Khmer subscripts (ជើងអក្សរ).
    """
    rgb = _cap_dimensions(orient_image(image))
    if not enhance:
        return rgb

    if cv2 is None:
        if warnings is not None:
            warnings.append("Enhance mode skipped: opencv-python is not installed.")
        return rgb

    arr = np.array(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # 1. Light denoising FIRST so adaptive contrast never amplifies sensor grain.
    denoised = cv2.fastNlMeansDenoising(gray, h=9, templateWindowSize=7, searchWindowSize=21)

    # 2. Soft adaptive contrast (CLAHE blended with denoised image) evens out
    #    shadows without tile-boundary artifacts or eroding thin Khmer subscripts.
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = cv2.addWeighted(denoised, 0.75, clahe.apply(denoised), 0.25, 0)

    # 3. Gentle sharpening only when Laplacian variance indicates noticeable blur.
    lap_var = float(cv2.Laplacian(denoised, cv2.CV_64F).var())
    if lap_var < BLUR_LAPLACIAN_THRESHOLD:
        enhanced = _gentle_unsharp_mask(enhanced)

    # 4. Safe bounded deskewing using horizontal text-line orientation.
    angle = estimate_skew_angle(enhanced)
    if angle != 0.0:
        enhanced = deskew_image(enhanced, angle)

    # Convert continuous grayscale back to 3-channel RGB for the ONNX detector.
    return Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB))


# ---------------------------------------------------------------------------
# PDF & multi-image loading
# ---------------------------------------------------------------------------

def _is_pdf_bytes(data: bytes) -> bool:
    return data.lstrip()[:5] == b"%PDF-"


def _is_pdf_path(path: Path) -> bool:
    if path.suffix.lower() == ".pdf":
        return True
    try:
        with path.open("rb") as fh:
            return _is_pdf_bytes(fh.read(16))
    except OSError:
        return False


def render_pdf_pages(
    source: Union[bytes, bytearray, str, Path],
    *,
    max_pages: Optional[int] = None,
    dpi: Optional[int] = None,
    warnings: Optional[list[str]] = None,
) -> Iterator[Image.Image]:
    """Stream PDF pages one by one as PIL RGB Images with a hard page limit."""
    limit = MAX_PDF_PAGES if max_pages is None else max(1, int(max_pages))
    target_dpi = PDF_DPI if dpi is None else max(72, min(300, int(dpi)))

    if pymupdf is not None:
        try:
            if isinstance(source, (bytes, bytearray)):
                doc = pymupdf.open(stream=bytes(source), filetype="pdf")
            else:
                doc = pymupdf.open(str(source))
        except Exception as exc:
            raise ValueError("Invalid or corrupted PDF file.") from exc
        try:
            if getattr(doc, "needs_pass", False):
                raise ValueError("PDF is password-protected.")
            total = len(doc)
            if total == 0:
                raise ValueError("PDF contains no pages.")
            to_render = min(total, limit)
            if total > limit and warnings is not None:
                warnings.append(
                    f"PDF has {total} pages; processed first {limit} (MAX_PDF_PAGES={limit})."
                )
            zoom = target_dpi / 72.0
            matrix = pymupdf.Matrix(zoom, zoom)
            for page_idx in range(to_render):
                page = doc.load_page(page_idx)
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                del pix
                yield img
        finally:
            doc.close()
        return

    if pdfium is not None:  # pragma: no cover - fallback PDF backend
        doc = pdfium.PdfDocument(bytes(source) if isinstance(source, (bytes, bytearray)) else str(source))
        try:
            total = len(doc)
            if total == 0:
                raise ValueError("PDF contains no pages.")
            to_render = min(total, limit)
            if total > limit and warnings is not None:
                warnings.append(
                    f"PDF has {total} pages; processed first {limit} (MAX_PDF_PAGES={limit})."
                )
            scale = target_dpi / 72.0
            for page_idx in range(to_render):
                page = doc[page_idx]
                bitmap = page.render(scale=scale)
                yield bitmap.to_pil().convert("RGB")
        finally:
            doc.close()
        return

    raise RuntimeError("No PDF rendering library installed. Install pymupdf or pypdfium2.")


def _iter_source_pages(
    source: OCRInput,
    *,
    max_pages: Optional[int],
    dpi: Optional[int],
    warnings: list[str],
) -> Iterator[Image.Image]:
    """Normalize any supported OCR input into a lazy stream of PIL Images."""
    if isinstance(source, Image.Image):
        yield source
        return

    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        if _is_pdf_bytes(raw):
            yield from render_pdf_pages(raw, max_pages=max_pages, dpi=dpi, warnings=warnings)
        else:
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                yield img.copy()
        return

    if isinstance(source, (str, Path)):
        path = Path(source)
        if _is_pdf_path(path):
            yield from render_pdf_pages(path, max_pages=max_pages, dpi=dpi, warnings=warnings)
        else:
            with Image.open(path) as img:
                img.load()
                yield img.copy()
        return

    if hasattr(source, "read"):
        raw = source.read()
        if isinstance(raw, (bytes, bytearray)):
            yield from _iter_source_pages(bytes(raw), max_pages=max_pages, dpi=dpi, warnings=warnings)
            return

    if isinstance(source, Sequence):
        for item in source:
            if not isinstance(item, Image.Image):
                raise TypeError(f"Expected PIL.Image.Image in sequence, got {type(item).__name__}")
            yield item
        return

    raise TypeError(f"Unsupported OCR input type: {type(source).__name__}")


# ---------------------------------------------------------------------------
# Box recognition & line assembly helpers
# ---------------------------------------------------------------------------

def _safe_crop(image: Image.Image, box: Sequence[float], pad: int = CROP_PADDING) -> Optional[Image.Image]:
    w, h = image.size
    x1 = max(0, int(np.floor(box[0])) - pad)
    y1 = max(0, int(np.floor(box[1])) - pad)
    x2 = min(w, int(np.ceil(box[2])) + pad)
    y2 = min(h, int(np.ceil(box[3])) + pad)
    if (x2 - x1) < MIN_CROP_SIZE or (y2 - y1) < MIN_CROP_SIZE:
        return None
    return image.crop((x1, y1, x2, y2))


def upscale_small_crop(
    crop: Image.Image,
    *,
    min_height: int = MIN_LINE_CROP_HEIGHT,
    target_height: int = SMALL_CROP_TARGET_HEIGHT,
) -> Image.Image:
    """Cleanly upscale small text crops (< min_height) via bicubic resampling.

    Avoids sharpening artifacts that can distort or break thin Khmer subscripts
    (ជើងអក្សរ) on footer notes and Telegram-compressed photos.
    """
    if crop.height <= 0 or crop.height >= min_height:
        return crop
    scale = min(3.0, max(2.0, target_height / float(crop.height)))
    new_w = max(1, int(round(crop.width * scale)))
    new_h = max(1, int(round(crop.height * scale)))
    return crop.resize((new_w, new_h), Image.Resampling.BICUBIC)


def english(crop: Image.Image) -> tuple[str, float]:
    """Run Tesseract OCR on a single cropped text box for English/numeric text."""
    gray = crop.convert("L")
    # Gently upscale small ASCII crops so Tesseract retains thin strokes.
    gray = upscale_small_crop(gray, min_height=30, target_height=48)
    padded = ImageOps.expand(gray, 12, fill=255)
    data = pytesseract.image_to_data(
        padded, lang="eng", config="--psm 7", output_type=pytesseract.Output.DICT
    )
    words = [
        (w, float(c))
        for w, c in zip(data["text"], data["conf"])
        if w.strip() and float(c) >= 0
    ]
    if not words:
        return "", 0.0
    text = " ".join(w for w, _ in words)
    confidence = sum(c for _, c in words) / len(words) / 100.0
    return text, confidence


def classify_zone(
    box: Sequence[float],
    page_height: int,
    *,
    header_max_ratio: float = HEADER_MAX_Y_RATIO,
    footer_min_ratio: float = FOOTER_MIN_Y_RATIO,
) -> str:
    """Classify a detected bounding box into header, body, or footer."""
    if page_height <= 0:
        return "body"
    cy_norm = ((float(box[1]) + float(box[3])) / 2.0) / float(page_height)
    if cy_norm < header_max_ratio:
        return "header"
    if cy_norm > footer_min_ratio:
        return "footer"
    return "body"


def _group_items_into_rows(
    items: Sequence[dict[str, Any]],
    *,
    tolerance_ratio: float = ROW_CENTER_TOLERANCE_RATIO,
) -> list[list[dict[str, Any]]]:
    """Group boxes into visual rows by vertical center so 2-column label/value pairs stay together.

    Uses ``cy`` (vertical center) instead of top edge ``y1`` so slightly shorter
    English/numeric values stay paired on the same row as taller Khmer labels
    (e.g. ``ឈ្មោះផលិតផល :`` + ``Product A``).
    """
    if not items:
        return []
    ordered = sorted(items, key=lambda it: (it["cy"], it["x1"]))
    rows: list[list[dict[str, Any]]] = [[ordered[0]]]
    for item in ordered[1:]:
        row = rows[-1]
        row_cy = sum(x["cy"] for x in row) / len(row)
        row_h = sum(x["h"] for x in row) / len(row)
        ref_h = max(1.0, min(row_h, item["h"]))
        if abs(item["cy"] - row_cy) <= ref_h * tolerance_ratio:
            row.append(item)
        else:
            rows.append([item])
    for row in rows:
        row.sort(key=lambda it: it["x1"])
    return rows


def _assemble_rows_text(rows: Sequence[Sequence[dict[str, Any]]]) -> str:
    """Join rows into text, preserving clear paragraph gaps on multi-line regions."""
    if not rows:
        return ""
    lines = [" ".join(it["text"] for it in row if it.get("text")) for row in rows]
    non_empty_indices = [i for i, line in enumerate(lines) if line]
    if not non_empty_indices:
        return ""
    kept_lines = [lines[i] for i in non_empty_indices]
    kept_rows = [rows[i] for i in non_empty_indices]
    if len(kept_lines) < 3:
        return postprocess_text("\n".join(kept_lines))

    metrics = [
        (
            min(it["y1"] for it in row),
            max(it["y2"] for it in row),
            max(1.0, max(it["y2"] for it in row) - min(it["y1"] for it in row)),
        )
        for row in kept_rows
    ]
    heights = sorted(m[2] for m in metrics)
    median_h = heights[len(heights) // 2]
    gaps = [
        metrics[i][0] - metrics[i - 1][1]
        for i in range(1, len(metrics))
        if metrics[i][0] > metrics[i - 1][1]
    ]
    baseline_gap = float(np.median(gaps)) if gaps else median_h * 0.5
    para_threshold = max(median_h * PARAGRAPH_GAP_RATIO, baseline_gap * 2.2)

    assembled = [kept_lines[0]]
    for i in range(1, len(kept_lines)):
        gap = metrics[i][0] - metrics[i - 1][1]
        if gap > para_threshold:
            assembled.append("")
        assembled.append(kept_lines[i])
    return postprocess_text("\n".join(assembled))


def group_and_sort_regions(
    items: Sequence[dict[str, Any]],
    page_width: int,
    page_height: int,
) -> dict[str, str]:
    """Group recognized box items into header, body, and footer with row-aware pairing.

    Groups boxes into visual rows FIRST (by vertical center) so a single line can
    never be split across zone boundaries due to 1-2px vertical jitter, then assigns
    each complete row to ``header``, ``body``, or ``footer``.
    Each item must contain ``box`` (x1, y1, x2, y2) and ``text``.
    """
    enriched: list[dict[str, Any]] = []
    for raw in items:
        text = (raw.get("text") or "").strip()
        if not text:
            continue
        x1, y1, x2, y2 = (float(v) for v in raw["box"][:4])
        h = max(1.0, y2 - y1)
        cy = (y1 + y2) / 2.0
        enriched.append({
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "h": h,
            "cy": cy,
            "text": text,
        })

    zone_rows: dict[str, list[list[dict[str, Any]]]] = {"header": [], "body": [], "footer": []}
    for row in _group_items_into_rows(enriched):
        row_y1 = min(it["y1"] for it in row)
        row_y2 = max(it["y2"] for it in row)
        zone = classify_zone((0.0, row_y1, float(page_width), row_y2), page_height)
        zone_rows[zone].append(row)

    return {zone: _assemble_rows_text(zone_rows[zone]) for zone in ("header", "body", "footer")}


def _resolve_language_mode(langs: set[str]) -> str:
    if langs == {"khmer", "english"}:
        return "mixed"
    if langs == {"khmer"}:
        return "khmer"
    if langs == {"english"}:
        return "english"
    return "none"


def _compute_line_bounds(line: Sequence[Any], min_det_conf: float = MIN_DET_CONF) -> Optional[tuple[float, float, float]]:
    text_boxes = [b for b in line if int(b[4]) == 1 and float(b[5]) >= min_det_conf]
    if not text_boxes:
        return None
    y1 = min(float(b[1]) for b in text_boxes)
    y2 = max(float(b[3]) for b in text_boxes)
    return y1, y2, max(1.0, y2 - y1)


# ---------------------------------------------------------------------------
# Public OCR Service
# ---------------------------------------------------------------------------

class OCRService:
    """Reusable Khmer + English OCR service with cached ONNX models."""

    def __init__(self, *, default_enhance: bool = DEFAULT_ENHANCE, max_pdf_pages: int = MAX_PDF_PAGES, pdf_dpi: int = PDF_DPI) -> None:
        self.default_enhance = default_enhance
        self.max_pdf_pages = max_pdf_pages
        self.pdf_dpi = pdf_dpi

    def warmup(self) -> None:
        """Load ONNX detection and recognition models into memory once."""
        warmup()

    def _extract_single_page(
        self,
        image: Image.Image,
        *,
        enhance: bool,
        language_mode: LanguageMode,
        warnings: list[str],
    ) -> tuple[str, dict[str, str], list[float], set[str]]:
        prepared = preprocess_image(image, enhance=enhance, warnings=warnings)
        khmerocr = _models.get()

        recognized_items: list[dict[str, Any]] = []
        scores: list[float] = []
        langs: set[str] = set()

        det_floor = MIN_DET_CONF_ENHANCED if enhance else MIN_DET_CONF

        with lock:
            detected_lines = khmerocr.detect(prepared)
            for line in detected_lines:
                for box in line:
                    det_conf = float(box[5])
                    if int(box[4]) != 1 or det_conf < det_floor:
                        continue
                    crop = _safe_crop(prepared, box)
                    if crop is None:
                        continue

                    # Resolution guard for small footer/Telegram-compressed lines (< 24px):
                    # cleanly upscale without sharpening to protect thin Khmer subscripts (ជើងអក្សរ).
                    kh_crop = upscale_small_crop(crop, min_height=MIN_LINE_CROP_HEIGHT)

                    if language_mode == "khmer":
                        kh_res = khmerocr.recognize(kh_crop)
                        text, conf, lang = kh_res["text"], float(kh_res["text_confidence"]), "khmer"
                    elif language_mode == "english":
                        text, conf = english(crop)
                        lang = "english"
                    else:
                        en_text, en_conf = english(crop)
                        kh_res = khmerocr.recognize(kh_crop)
                        kh_text = kh_res["text"]
                        kh_conf = float(kh_res["text_confidence"])
                        sure_khmer = kh_conf >= KH_SURE_CONF and en_conf < EN_OVERRIDE_CONF
                        if (
                            en_conf >= EN_MIN_CONF
                            and not sure_khmer
                            and any(ch.isascii() and ch.isalnum() for ch in en_text)
                        ):
                            text, conf, lang = en_text, en_conf, "english"
                        else:
                            text, conf, lang = kh_text, kh_conf, "khmer"

                    # Extra guard for borderline detections recovered in enhance mode.
                    if det_conf < MIN_DET_CONF and conf < LOW_DET_MIN_TEXT_CONF:
                        continue

                    if text and text.strip():
                        recognized_items.append({
                            "box": tuple(float(v) for v in box[:4]),
                            "text": text.strip(),
                            "conf": conf,
                            "lang": lang,
                        })
                        scores.append(conf)
                        langs.add(lang)

        empty_sections = {"header": "", "body": "", "footer": ""}
        if not recognized_items:
            return "", empty_sections, scores, langs

        sections = group_and_sort_regions(recognized_items, prepared.width, prepared.height)
        combined = postprocess_text(
            "\n".join(sections[z] for z in ("header", "body", "footer") if sections[z])
        )
        return combined, sections, scores, langs

    def extract(
        self,
        source: OCRInput,
        *,
        enhance: Optional[bool] = None,
        max_pdf_pages: Optional[int] = None,
        pdf_dpi: Optional[int] = None,
        language_mode: LanguageMode = "auto",
    ) -> OCRResult:
        """Run OCR on an image, sequence of images, PDF bytes/path, or file object."""
        if language_mode not in ("auto", "khmer", "english", "mixed"):
            raise ValueError(f"Invalid language_mode: {language_mode!r}")

        start = time.perf_counter()
        use_enhance = self.default_enhance if enhance is None else bool(enhance)
        limit = self.max_pdf_pages if max_pdf_pages is None else max_pdf_pages
        dpi = self.pdf_dpi if pdf_dpi is None else pdf_dpi

        warnings: list[str] = []
        page_texts: list[str] = []
        section_lists: dict[str, list[str]] = {"header": [], "body": [], "footer": []}
        all_scores: list[float] = []
        all_langs: set[str] = set()
        page_count = 0

        for page_img in _iter_source_pages(source, max_pages=limit, dpi=dpi, warnings=warnings):
            page_count += 1
            page_text, page_sections, page_scores, page_langs = self._extract_single_page(
                page_img,
                enhance=use_enhance,
                language_mode=language_mode,
                warnings=warnings,
            )
            if page_text:
                page_texts.append(page_text)
                for zone in ("header", "body", "footer"):
                    if page_sections.get(zone):
                        section_lists[zone].append(page_sections[zone])
            else:
                warnings.append(f"No text detected on page {page_count}.")
            all_scores.extend(page_scores)
            all_langs.update(page_langs)

        merged_sections = {
            zone: postprocess_text("\n\n".join(section_lists[zone])) if section_lists[zone] else ""
            for zone in ("header", "body", "footer")
        }
        combined_text = postprocess_text("\n\n".join(page_texts)) if page_texts else ""
        confidence = round(sum(all_scores) / len(all_scores), 3) if all_scores else None
        resolved_mode = _resolve_language_mode(all_langs)
        processing_ms = int(round((time.perf_counter() - start) * 1000))

        return OCRResult(
            text=combined_text,
            language_mode=resolved_mode,
            page_count=page_count,
            confidence=confidence,
            processing_ms=processing_ms,
            warnings=warnings,
            detected_languages=sorted(all_langs),
            sections=merged_sections,
        )

    def extract_pdf(
        self,
        source: Union[bytes, bytearray, str, Path],
        *,
        enhance: Optional[bool] = None,
        max_pages: Optional[int] = None,
        dpi: Optional[int] = None,
        language_mode: LanguageMode = "auto",
    ) -> OCRResult:
        """Explicit helper for PDF inputs."""
        return self.extract(
            source,
            enhance=enhance,
            max_pdf_pages=max_pages,
            pdf_dpi=dpi,
            language_mode=language_mode,
        )

    def extract_images(
        self,
        images: Sequence[Image.Image],
        *,
        enhance: Optional[bool] = None,
        language_mode: LanguageMode = "auto",
    ) -> OCRResult:
        """Explicit helper for multi-image OCR."""
        return self.extract(list(images), enhance=enhance, language_mode=language_mode)


_default_service: Optional[OCRService] = None
_service_lock = threading.Lock()


def get_ocr_service() -> OCRService:
    """Return the process-wide singleton OCRService instance."""
    global _default_service
    if _default_service is None:
        with _service_lock:
            if _default_service is None:
                _default_service = OCRService()
    return _default_service


# ---------------------------------------------------------------------------
# Module-level public API
# ---------------------------------------------------------------------------

def extract_result(
    source: OCRInput,
    *,
    enhance: Optional[bool] = None,
    max_pdf_pages: Optional[int] = None,
    pdf_dpi: Optional[int] = None,
    language_mode: LanguageMode = "auto",
) -> OCRResult:
    """Clean OCR service entrypoint returning a structured OCRResult."""
    return get_ocr_service().extract(
        source,
        enhance=enhance,
        max_pdf_pages=max_pdf_pages,
        pdf_dpi=pdf_dpi,
        language_mode=language_mode,
    )


def extract_pdf(
    source: Union[bytes, bytearray, str, Path],
    *,
    enhance: Optional[bool] = None,
    max_pages: Optional[int] = None,
    dpi: Optional[int] = None,
    language_mode: LanguageMode = "auto",
) -> OCRResult:
    """Extract text from a PDF file path or raw bytes."""
    return get_ocr_service().extract_pdf(
        source,
        enhance=enhance,
        max_pages=max_pages,
        dpi=dpi,
        language_mode=language_mode,
    )


def extract_images(
    images: Sequence[Image.Image],
    *,
    enhance: Optional[bool] = None,
    language_mode: LanguageMode = "auto",
) -> OCRResult:
    """Extract text from multiple PIL images in sequence."""
    return get_ocr_service().extract_images(
        images,
        enhance=enhance,
        language_mode=language_mode,
    )


def extract(
    image: OCRInput,
    *,
    enhance: Optional[bool] = None,
    max_pdf_pages: Optional[int] = None,
    pdf_dpi: Optional[int] = None,
    language_mode: LanguageMode = "auto",
) -> dict[str, Any]:
    """Backward-compatible wrapper returning a JSON-serializable dict.

    Preserves ``extracted_text``, ``detected_languages``, ``confidence``, and
    ``processing_time`` required by ``main.py``, ``bot.py``, and ``static/index.html``,
    while also exposing ``text``, ``language_mode``, ``page_count``,
    ``processing_ms``, and ``warnings``.
    """
    return extract_result(
        image,
        enhance=enhance,
        max_pdf_pages=max_pdf_pages,
        pdf_dpi=pdf_dpi,
        language_mode=language_mode,
    ).to_dict()
