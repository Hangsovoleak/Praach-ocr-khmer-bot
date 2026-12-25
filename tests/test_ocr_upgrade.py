"""Tests for upgraded ocr.py features (service result, caching, enhance, normalization, PDF)."""

import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from jiwer import cer
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ocr  # noqa: E402

IMG_DIR = HERE / "img"
TRUTH = {
    "kh": "ព្រះរាជាណាចក្រកម្ពុជា\nជាតិ សាសនា ព្រះមហាក្សត្រ",
    "en": "Invoice number 2045\nTotal due: $125.50 on 12/03/2026",
    "mix": "ព្រះរាជាណាចក្រកម្ពុជា\nKingdom of Cambodia 2026",
}


def _make_pdf_bytes(image_paths: list[Path]) -> bytes:
    doc = pymupdf.open()
    try:
        for path in image_paths:
            with Image.open(path) as im:
                w, h = im.size
            page = doc.new_page(width=w, height=h)
            page.insert_image(pymupdf.Rect(0, 0, w, h), filename=str(path))
        return doc.tobytes()
    finally:
        doc.close()


def _apply_exif_rotation(img: Image.Image, orientation: int) -> Image.Image:
    exif = img.getexif()
    exif[274] = orientation  # EXIF Orientation tag
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    reloaded = Image.open(buf)
    reloaded.load()
    return reloaded


def test_khmer_unicode_normalization_and_cleanup():
    # Out-of-order vowel before coeng (fixes upstream khmernormalizer chaining bug too)
    assert ocr.normalize_khmer_unicode("\u179f\u17b8\u17d2\u179a") == "ស្រី"
    assert ocr.normalize_khmer_unicode("\u1780\u1798\u17bb\u17d2\u1796\u1787\u17b6") == "កម្ពុជា"
    # Compound vowels
    assert ocr.normalize_khmer_unicode("\u1780\u17c1\u17b8") == "កើ"
    assert ocr.normalize_khmer_unicode("\u1780\u17c1\u17b6") == "កោ"
    # Coeng ro ordered after other coengs; coeng da -> coeng ta
    assert ocr.normalize_khmer_unicode("\u1780\u17d2\u179a\u17d2\u179c") == "\u1780\u17d2\u179c\u17d2\u179a"
    assert ocr.normalize_khmer_unicode("\u1780\u17d2\u178a") == "\u1780\u17d2\u178f"

    # Mixed text cleanup preserves paragraph breaks, English, numbers, currencies, dates
    dirty = "\ufeff  \u200bព្រះរាជាណាចក្រកម្ពុជា   ។។\r\n\r\n\r\nTotal due:   $125.50 on 12/03/2026  \n"
    cleaned = ocr.postprocess_text(dirty)
    assert cleaned == "ព្រះរាជាណាចក្រកម្ពុជា។\n\nTotal due: $125.50 on 12/03/2026"


def test_singleton_model_caching_and_structured_result():
    ocr.warmup()
    assert ocr.is_loaded() is True
    svc1 = ocr.get_ocr_service()
    svc2 = ocr.get_ocr_service()
    assert svc1 is svc2

    kh_img = Image.open(IMG_DIR / "kh.png")
    res = ocr.extract_result(kh_img)
    assert isinstance(res, ocr.OCRResult)
    assert res.language_mode == "khmer"
    assert res.page_count == 1
    assert res.confidence is not None and res.confidence > 0.9
    assert res.processing_ms >= 0
    assert isinstance(res.warnings, list)
    assert cer(TRUTH["kh"], res.text) < 0.05

    legacy = ocr.extract(kh_img)
    for key in (
        "extracted_text",
        "detected_languages",
        "confidence",
        "processing_time",
        "text",
        "language_mode",
        "page_count",
        "processing_ms",
        "warnings",
    ):
        assert key in legacy


def test_exif_orientation_and_rgba_safety():
    # Rotate kh.png 90° CW in pixels, then tag EXIF Orientation=8 (rotate 90° CCW to fix)
    base = Image.open(IMG_DIR / "kh.png").convert("RGB")
    rotated_pixels = base.rotate(-90, expand=True)
    exif_img = _apply_exif_rotation(rotated_pixels, orientation=8)
    res = ocr.extract_result(exif_img)
    assert cer(TRUTH["kh"], res.text) < 0.15

    # Transparent PNG background must composite to white, not black
    rgba = base.convert("RGBA")
    arr = np.array(rgba)
    white_mask = (arr[:, :, 0] > 240) & (arr[:, :, 1] > 240) & (arr[:, :, 2] > 240)
    arr[white_mask, 3] = 0
    transparent_img = Image.fromarray(arr, mode="RGBA")
    res_rgba = ocr.extract_result(transparent_img)
    assert cer(TRUTH["kh"], res_rgba.text) < 0.10


def test_enhance_mode_handles_shadow_noise_blur_and_skew():
    base = Image.open(IMG_DIR / "kh.png").convert("RGB")
    arr = np.array(base)

    # Simulate uneven shadow gradient, mild Gaussian blur, slight noise, and +4° skew
    h, w = arr.shape[:2]
    gradient = np.linspace(0.55, 1.0, w, dtype=np.float32)[None, :, None]
    shadowed = np.clip(arr.astype(np.float32) * gradient, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(shadowed, (3, 3), 0.8)
    rng = np.random.default_rng(42)
    noisy = np.clip(blurred.astype(np.float32) + rng.normal(0, 6, blurred.shape), 0, 255).astype(np.uint8)
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), 4.0, 1.0)
    skewed = cv2.warpAffine(noisy, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    degraded = Image.fromarray(skewed)

    # Skew estimator should detect roughly -4° (or +4° depending on direction convention)
    gray = cv2.cvtColor(skewed, cv2.COLOR_RGB2GRAY)
    est_angle = ocr.estimate_skew_angle(gray)
    assert 1.5 <= abs(est_angle) <= 7.0, f"Unexpected skew angle: {est_angle}"

    res = ocr.extract_result(degraded, enhance=True)
    assert cer(TRUTH["kh"], res.text) < 0.20, f"Enhanced degraded CER too high: {res.text!r}"


def test_multi_image_and_pdf_with_page_limit():
    imgs = [Image.open(IMG_DIR / "kh.png"), Image.open(IMG_DIR / "en.png")]
    multi_res = ocr.extract_images(imgs)
    assert multi_res.page_count == 2
    assert multi_res.language_mode == "mixed"
    assert "ព្រះរាជាណាចក្រកម្ពុជា" in multi_res.text
    assert "Invoice number 2045" in multi_res.text

    pdf_bytes = _make_pdf_bytes([IMG_DIR / "kh.png", IMG_DIR / "en.png", IMG_DIR / "mix.png"])
    limited = ocr.extract_pdf(pdf_bytes, max_pages=2)
    assert limited.page_count == 2
    assert limited.language_mode == "mixed"
    assert any("MAX_PDF_PAGES=2" in w for w in limited.warnings)
    assert "ព្រះរាជាណាចក្រកម្ពុជា" in limited.text
    assert "Invoice number 2045" in limited.text


def test_zone_segmentation_and_two_column_row_pairing():
    page_w, page_h = 1000, 2000
    items = [
        # Header (cy_norm < 0.22)
        {"box": (300, 100, 700, 160), "text": "ក្រសួងអប់រំ យុវជន និងកីឡា"},
        {"box": (280, 190, 720, 230), "text": "Tel: +855 23-888-999"},
        # Body: 2-column label/value row with vertical height offset
        # (taller Khmer label + slightly shorter/lower English value -> MUST stay on same line!)
        {"box": (80, 600, 320, 654), "text": "ឈ្មោះផលិតផល :"},
        {"box": (350, 611, 560, 645), "text": "Product A"},
        {"box": (600, 602, 740, 652), "text": "តម្លៃ :"},
        {"box": (760, 610, 880, 644), "text": "$25.00"},
        # Second body row (out-of-order input list to verify sorting!)
        {"box": (360, 712, 520, 746), "text": "12/03/2026"},
        {"box": (80, 700, 330, 754), "text": "កាលបរិច្ឆេទ :"},
        # Footer (cy_norm > 0.80)
        {"box": (100, 1740, 500, 1770), "text": "Verified Copy"},
        {"box": (720, 1738, 900, 1772), "text": "Page 1 of 1"},
    ]

    sections = ocr.group_and_sort_regions(items, page_w, page_h)
    assert "ក្រសួងអប់រំ យុវជន និងកីឡា" in sections["header"]
    assert "Tel: +855 23-888-999" in sections["header"]

    body_lines = sections["body"].splitlines()
    assert len(body_lines) == 2
    assert body_lines[0] == "ឈ្មោះផលិតផល : Product A តម្លៃ : $25.00"
    assert body_lines[1] == "កាលបរិច្ឆេទ : 12/03/2026"

    assert sections["footer"] == "Verified Copy Page 1 of 1"

    formatted = ocr.format_structured_text(sections)
    assert "📌 Header" in formatted and "📄 Body" in formatted and "📎 Footer" in formatted

    # OCRResult and legacy dict both expose sections
    res = ocr.extract_result(Image.open(IMG_DIR / "kh.png"))
    assert set(res.sections.keys()) == {"header", "body", "footer"}
    assert "ព្រះរាជាណាចក្រកម្ពុជា" in (res.sections["header"] + res.sections["body"])
    legacy = ocr.extract(Image.open(IMG_DIR / "kh.png"))
    assert set(legacy["sections"].keys()) == {"header", "body", "footer"}


def test_small_crop_resolution_guard():
    small_crop = Image.new("RGB", (120, 16), (255, 255, 255))
    upscaled = ocr.upscale_small_crop(small_crop, min_height=24)
    assert upscaled.height >= 32
    assert upscaled.width > small_crop.width

    normal_crop = Image.new("RGB", (120, 36), (255, 255, 255))
    unchanged = ocr.upscale_small_crop(normal_crop, min_height=24)
    assert unchanged.size == normal_crop.size
