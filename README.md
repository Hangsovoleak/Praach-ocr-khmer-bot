<p align="center">
  <img src="assets/praach-logo.png" alt="Praach-OCR Khmer Bot Logo" width="220" />
</p>

<h1 align="center">Praach-OCR Khmer Bot (ប្រាជ្ញ OCR)</h1>

<p align="center">
  <strong>សួស្តី! Welcome to Praach-OCR Khmer Bot</strong><br />
  Your friendly, intelligent <strong>Khmer &amp; English OCR</strong> assistant for Telegram and the web.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-Web%20API-009688?logo=fastapi&logoColor=white" />
  <img alt="Telegram Bot" src="https://img.shields.io/badge/Telegram-Bot-26A5E4?logo=telegram&logoColor=white" />
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg" />
</p>

---

## Meet Praach-OCR

<table>
  <tr>
    <td width="240" align="center">
      <img src="assets/praach-mascot.jpg" alt="Praach-OCR Khmer Bot Mascot" width="210" style="border-radius: 16px;" />
    </td>
    <td>
      <h3>What is Praach-OCR?</h3>
      <p>
        In Khmer, <strong>Praach (ប្រាជ្ញ)</strong> means <em>wise, clever, or knowledgeable</em>, and
        <strong>OCR</strong> stands for <em>Optical Character Recognition</em> — technology that reads text from images and scanned documents.
      </p>
      <p>
        <strong>Praach-OCR Khmer Bot</strong> is an intelligent Khmer and mixed Khmer–English document reader built on
        <a href="https://github.com/seanghay/KhmerOCR">seanghay/KhmerOCR</a> (ONNX) and Tesseract OCR.
        Send a photo, screenshot, or PDF — via the <strong>Telegram bot</strong> or <strong>web interface</strong> — and get clean, copy-paste-ready Unicode text, plus optional AI document Q&amp;A.
      </p>
    </td>
  </tr>
</table>

---

## What This Bot Can Do

- **Bilingual Khmer & English OCR** — Detects text boxes and routes each box intelligently between KhmerOCR and Tesseract (`auto`, `khmer`, `english`, or `mixed`).
- **Real-World Photo Preprocessing (`enhance=True`)** — Auto-orients rotated phone photos via EXIF metadata, composites transparent PNGs safely onto white, and offers an optional enhancement pipeline:
  - Grayscale conversion & light denoising *before* contrast adjustment
  - Soft adaptive contrast (CLAHE blended gently to avoid tile artifacts)
  - Blur-gated mild sharpening
  - Safe bounded deskewing (`0.5°–15°`) without eroding thin Khmer subscripts (`ជើងអក្សរ`)
- **Khmer Unicode Normalization & Cleanup** — Reorders out-of-order Khmer syllable clusters (coengs, compound vowels, shifters), cleans stray invisible characters and extra blank lines, and preserves paragraph breaks, English words, currencies, and dates.
- **PDF & Multi-Image Support** — Streams PDF pages via `pymupdf` (with `pypdfium2` fallback) at configurable DPI and enforces `MAX_PDF_PAGES` so large documents cannot exhaust memory.
- **Fast Singleton Model Caching** — Loads KhmerOCR ONNX weights once per process (lazy cache or explicit `ocr.warmup()`).
- **Document Chat (Optional)** — Connect any OpenAI-compatible LLM (local Ollama or hosted) to ask questions about extracted text in Khmer or English.
- **Telegram Bot & Web App** — Use long polling on Telegram (no domain/HTTPS required) or run the built-in FastAPI web interface with conversation history, copy, and download.

---

## Architecture

```text
Image / Photo / PDF
        │
        ▼
Preprocessing (ocr.py)
  • EXIF auto-orient & alpha-safe RGB
  • Optional enhance=True (denoise → soft CLAHE → blur-gated sharpen → safe deskew)
  • Streaming PDF page renderer (MAX_PDF_PAGES cap)
        │
        ▼
Text Detection (KhmerOCR ONNX, cached singleton)
        │
        ▼
Per-Box Dual Routing
  • KhmerOCR recognizer (Khmer script)
  • Tesseract OCR (--psm 7, English & numbers)
        │
        ▼
Khmer Post-Processing
  • SIL-compliant Unicode cluster reordering (coengs, vowels, shifters)
  • Stray artifact & whitespace cleanup (preserves paragraphs & English/numbers)
        │
        ▼
Structured OCRResult  ──►  FastAPI Web UI (main.py) / Telegram Bot (bot.py) / Optional LLM Chat
```

---

## Quick Start

### 1. System Requirement
Install Tesseract with English data:
```bash
# Ubuntu / Debian
sudo apt install tesseract-ocr tesseract-ocr-eng

# macOS
brew install tesseract
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web App
```bash
uvicorn main:app --port 8000
# Open http://localhost:8000
```

### 4. Run the Telegram Bot
```bash
export TELEGRAM_BOT_TOKEN="your-bot-token-from-botfather"  # never commit this
export ALLOWED_USERS="123456789"   # comma-separated Telegram user IDs (* = everyone)
python bot.py
```

Uses long polling, so no public domain or HTTPS setup is required. Run one copy at a time.
Images pass through Telegram's servers; data is stored locally in `telegram.db`, and `/delete` removes a user's data.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | *(required for bot)* | Bot token from `@BotFather` |
| `ALLOWED_USERS` | `""` | Comma-separated Telegram user IDs (`*` allows everyone) |
| `DB_PATH` | `data.db` (`telegram.db` for bot) | SQLite database path (use separate values for web & bot) |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1,testserver` | Trusted hosts for FastAPI |
| `RETENTION_DAYS` | `0` | Auto-delete conversations older than N days at startup |
| `MAX_PDF_PAGES` | `20` | Maximum PDF pages processed per request |
| `PDF_DPI` | `200` | PDF rendering DPI (clamped `72–300`) |
| `OCR_ENHANCE_DEFAULT` | `false` | Enable `enhance=True` preprocessing by default |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible chat endpoint |
| `LLM_MODEL` | *(unset)* | Model name for document Q&amp;A (OCR works without it) |
| `LLM_API_KEY` | `""` | Bearer token for hosted LLM providers |

> **Privacy note:** With a remote LLM provider, **extracted text** (not images) is sent to that provider.

---

## Using `ocr.py` Directly

```python
import ocr
from PIL import Image

# Optional eager warmup at startup
ocr.warmup()

# Structured result (single image, list of images, PDF path/bytes, or file-like object)
result = ocr.extract_result(Image.open("tests/img/mix.png"), enhance=False)
print(result.text)            # extracted & normalized text
print(result.language_mode)   # "khmer" | "english" | "mixed" | "none"
print(result.page_count)      # number of processed pages
print(result.confidence)      # average confidence (0–1) or None
print(result.processing_ms)   # latency in milliseconds
print(result.warnings)        # truncation, blank page, or fallback warnings

# PDF helper with page limit
pdf_result = ocr.extract_pdf("document.pdf", enhance=True, max_pages=10)

# Backward-compatible dict API (used by main.py and bot.py)
legacy_dict = ocr.extract(Image.open("tests/img/kh.png"))
```

---

## REST API

- `GET /api/health` — Health check & LLM status
- `POST /api/conversations` · `GET /api/conversations` · `DELETE /api/conversations/{id}`
- `POST /api/ocr/extract` — Multipart upload (`file`, `conversation_id`)
- `GET /api/ocr/{id}` · `GET /api/ocr/{id}/image`
- `POST /api/chat/message` · `GET /api/chat/{id}`
- Interactive OpenAPI docs: `/docs`

---

## Testing & Benchmarks

Run the full test suite:
```bash
pytest -s tests
```

Verified results on `tests/img/`:

| Image | Mode | Confidence | Latency | CER |
|---|---|---:|---:|---:|
| `kh.png` | `khmer` | `0.969` | `711ms` | `0.000` |
| `en.png` | `english` | `0.96` | `1008ms` | `0.000` |
| `mix.png` | `mixed` | `0.968` | `788ms` | `0.000` |

With `enhance=True` on synthetic degraded images (uneven shadow + blur + Gaussian noise + 4° skew): `kh.png` achieved `CER 0.000` (vs `1.000` without enhance) and `en.png` achieved `CER 0.000`.

---

## Deployment Security Note

The web API has **no built-in authentication**. Keep it on `localhost`, or place it behind a reverse proxy with authentication, HTTPS, `ALLOWED_HOSTS`, and upload-size limits.

---

## Credits & License

Built on [seanghay/KhmerOCR](https://github.com/seanghay/KhmerOCR) (MIT License, © 2026 Seanghay Yath; see [LICENSE](LICENSE)). The upstream package is unmodified. Khmer Unicode normalization follows SIL International's Khmer encoding specification with categories reused from `khmernormalizer`.
