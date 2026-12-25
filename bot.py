"""Praach-OCR Khmer Bot (ប្រាជ្ញ OCR) — friendly bilingual Telegram UX.

Features:
- Khmer + English onboarding (/start, /help) aligned with the Praach mascot.
- Per-user /settings with inline keyboard toggles (language, scan mode, output format).
- Live processing stage updates (queued -> downloading -> running OCR -> done).
- Supports Photos (highest res), Image Documents (.png/.jpg/.webp), and PDFs.
- Line-boundary message splitting for Telegram's 4096-char limit + auto file export.
- Inline action buttons below every result: Re-scan (Enhance), .txt, .docx, Clean Spaces.
- Bounded async concurrency (asyncio.Semaphore + asyncio.to_thread) with queue position.
- Strict file-size / PDF-page limits and guaranteed temp-file cleanup in finally blocks.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import HTTPException
from PIL import Image


# ---------------------------------------------------------------------------
# Environment (.env) & Configuration
# ---------------------------------------------------------------------------

def _load_dotenv(env_path: str = ".env") -> None:
    """Minimal dependency-free .env loader; never overrides existing env vars."""
    path = Path(env_path)
    if not path.is_file():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            os.environ.setdefault(key, value)
    except OSError:
        pass


_load_dotenv()
os.environ.setdefault("DB_PATH", "telegram.db")  # keep separate from web app's data.db

import main  # noqa: E402
import ocr  # noqa: E402


def _env_int(name: str, default: int, minimum: int = 1, maximum: Optional[int] = None) -> int:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
ALLOWED: set[str] = {x.strip() for x in os.getenv("ALLOWED_USERS", "").split(",") if x.strip()}

TELEGRAM_CHAR_LIMIT: int = 4096
SAFE_CHUNK_LIMIT: int = 3800
MAX_FILE_SIZE_MB: int = _env_int("MAX_FILE_SIZE_MB", default=10, minimum=1, maximum=50)
MAX_FILE_SIZE: int = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_PDF_PAGES: int = _env_int("MAX_PDF_PAGES", default=ocr.MAX_PDF_PAGES, minimum=1, maximum=200)
_DEFAULT_CONCURRENT_OCR: int = 1 if os.getenv("RENDER") else 2
MAX_CONCURRENT_OCR: int = _env_int("MAX_CONCURRENT_OCR", default=_DEFAULT_CONCURRENT_OCR, minimum=1, maximum=8)
LONG_OUTPUT_THRESHOLD: int = _env_int("LONG_OUTPUT_THRESHOLD", default=3500, minimum=500, maximum=4000)

SUPPORTED_IMAGE_EXTS: set[str] = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_IMAGE_MIMES: set[str] = {"image/png", "image/jpeg", "image/webp"}
SUPPORTED_PDF_MIMES: set[str] = {"application/pdf"}

VALID_LANG_MODES = ("auto", "khmer", "english")
VALID_SCAN_MODES = ("fast", "enhance")
VALID_OUTPUT_FORMATS = ("text", "txt", "docx", "md")
VALID_STRUCTURE_VIEWS = ("off", "on")

DEFAULT_PREFS: dict[str, str] = {
    "language_mode": "auto",
    "scan_mode": "fast",
    "output_format": "text",
    "structure_view": "off",
}

# Database tables owned by the Telegram bot
main.q("CREATE TABLE IF NOT EXISTS tg(chat INTEGER PRIMARY KEY, conv TEXT)")
main.q(
    "CREATE TABLE IF NOT EXISTS tg_prefs("
    "user_id TEXT PRIMARY KEY, "
    "language_mode TEXT NOT NULL DEFAULT 'auto', "
    "scan_mode TEXT NOT NULL DEFAULT 'fast', "
    "output_format TEXT NOT NULL DEFAULT 'text', "
    "structure_view TEXT NOT NULL DEFAULT 'off')"
)
# Safe migration for pre-existing telegram.db files created before structure_view existed.
try:
    main.q("ALTER TABLE tg_prefs ADD COLUMN structure_view TEXT NOT NULL DEFAULT 'off'")
except Exception:
    pass


# ---------------------------------------------------------------------------
# Concurrency & Queue Tracking
# ---------------------------------------------------------------------------

class _OCRQueue:
    """Bounds concurrent OCR jobs with an asyncio.Semaphore and tracks queue position."""

    def __init__(self, max_concurrent: int) -> None:
        self.max_concurrent = max(1, max_concurrent)
        self._sem: Optional[asyncio.Semaphore] = None
        self._loop_id: Optional[int] = None
        self._active = 0
        self._waiting = 0

    def _get_semaphore(self) -> asyncio.Semaphore:
        # Re-bind cleanly when tests or callers run across different event loops.
        loop_id = id(asyncio.get_running_loop())
        if self._sem is None or self._loop_id != loop_id:
            self._sem = asyncio.Semaphore(self.max_concurrent)
            self._loop_id = loop_id
            self._active = 0
            self._waiting = 0
        return self._sem

    async def run(self, fn, *args, on_queued=None, **kwargs):
        sem = self._get_semaphore()
        is_busy = self._active >= self.max_concurrent or self._waiting > 0
        if is_busy:
            self._waiting += 1
            position = self._waiting
            if on_queued is not None:
                await on_queued(position)
            try:
                async with sem:
                    self._waiting = max(0, self._waiting - 1)
                    self._active += 1
                    try:
                        return await asyncio.to_thread(fn, *args, **kwargs)
                    finally:
                        self._active = max(0, self._active - 1)
            except BaseException:
                if self._waiting > 0 and not sem.locked():
                    self._waiting -= 1
                raise
        async with sem:
            self._active += 1
            try:
                return await asyncio.to_thread(fn, *args, **kwargs)
            finally:
                self._active = max(0, self._active - 1)


_ocr_queue = _OCRQueue(MAX_CONCURRENT_OCR)


# ---------------------------------------------------------------------------
# User Preferences & Conversation Storage
# ---------------------------------------------------------------------------

def get_prefs(user_id: str) -> dict[str, str]:
    rows = main.q(
        "SELECT language_mode, scan_mode, output_format, structure_view FROM tg_prefs WHERE user_id=?",
        str(user_id),
    )
    if not rows:
        return dict(DEFAULT_PREFS)
    row = rows[0]
    return {
        "language_mode": row["language_mode"] if row["language_mode"] in VALID_LANG_MODES else "auto",
        "scan_mode": row["scan_mode"] if row["scan_mode"] in VALID_SCAN_MODES else "fast",
        "output_format": row["output_format"] if row["output_format"] in VALID_OUTPUT_FORMATS else "text",
        "structure_view": row["structure_view"] if row["structure_view"] in VALID_STRUCTURE_VIEWS else "off",
    }


def update_pref(user_id: str, key: str, value: str) -> dict[str, str]:
    allowed = {
        "language_mode": VALID_LANG_MODES,
        "scan_mode": VALID_SCAN_MODES,
        "output_format": VALID_OUTPUT_FORMATS,
        "structure_view": VALID_STRUCTURE_VIEWS,
    }
    if key not in allowed or value not in allowed[key]:
        raise ValueError(f"Invalid preference: {key}={value!r}")
    prefs = get_prefs(user_id)
    prefs[key] = value
    main.q(
        "INSERT INTO tg_prefs(user_id, language_mode, scan_mode, output_format, structure_view) "
        "VALUES(?,?,?,?,?) "
        "ON CONFLICT(user_id) DO UPDATE SET "
        "language_mode=excluded.language_mode, "
        "scan_mode=excluded.scan_mode, "
        "output_format=excluded.output_format, "
        "structure_view=excluded.structure_view",
        str(user_id),
        prefs["language_mode"],
        prefs["scan_mode"],
        prefs["output_format"],
        prefs["structure_view"],
    )
    return prefs


def forget(chat: int) -> None:
    for row in main.q("SELECT conv FROM tg WHERE chat=?", chat):
        main.q("DELETE FROM conv WHERE id=?", row["conv"])
    main.q("DELETE FROM tg WHERE chat=?", chat)


def conversation(chat: int) -> str:
    rows = main.q("SELECT conv FROM tg JOIN conv ON conv.id=tg.conv WHERE chat=?", chat)
    if rows:
        return rows[0]["conv"]
    cid = main.new_conv()["id"]
    main.q("INSERT OR REPLACE INTO tg VALUES(?,?)", chat, cid)
    return cid


def save_document(cid: str, result_dict: dict[str, Any], raw_bytes: bytes, filename: str) -> str:
    doc_id = uuid.uuid4().hex
    main.q("INSERT INTO doc VALUES(?,?,?,?)", doc_id, cid, json.dumps(result_dict), raw_bytes)
    main.q(
        "UPDATE conv SET title=? WHERE id=? AND title='New conversation'",
        (filename or "telegram")[:60],
        cid,
    )
    return doc_id


def get_document(doc_id: str, cid: str) -> Optional[dict[str, Any]]:
    rows = main.q("SELECT id, conv, result, image FROM doc WHERE id=? AND conv=?", doc_id, cid)
    return rows[0] if rows else None


# ---------------------------------------------------------------------------
# Text Splitting, Cleanup & Export Builders
# ---------------------------------------------------------------------------

def split_message(text: str, limit: int = SAFE_CHUNK_LIMIT) -> list[str]:
    """Split text into chunks <= limit, preferring line boundaries then spaces."""
    if not text:
        return []
    limit = max(1, min(limit, TELEGRAM_CHAR_LIMIT))
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    current = ""

    def _flush() -> None:
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    for line in text.split("\n"):
        if len(line) <= limit:
            candidate = line if not current else f"{current}\n{line}"
            if len(candidate) <= limit:
                current = candidate
            else:
                _flush()
                current = line
            continue

        # Single line exceeds limit: split on spaces first, hard-slice as last resort.
        _flush()
        remaining = line
        while len(remaining) > limit:
            cut = remaining.rfind(" ", 0, limit + 1)
            if cut <= 0:
                cut = limit
                chunks.append(remaining[:cut])
                remaining = remaining[cut:]
            else:
                chunks.append(remaining[:cut])
                remaining = remaining[cut + 1 :]
        if remaining:
            current = remaining

    _flush()
    return chunks


def clean_spaces(text: str) -> str:
    """Unwrap single hard line breaks for easy pasting while keeping paragraph breaks."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = re.split(r"\n{2,}", text.strip())
    cleaned: list[str] = []
    for para in paragraphs:
        joined = re.sub(r"\s+", " ", para).strip()
        if joined:
            joined = re.sub(r" +([។៕៖ៗ])", r"\1", joined)
            cleaned.append(joined)
    return "\n\n".join(cleaned)


def _format_markdown(text: str, meta: dict[str, Any]) -> str:
    header_parts = ["# Praach-OCR Extracted Text"]
    details = []
    if meta.get("language_mode"):
        details.append(f"**Language:** {meta['language_mode']}")
    if meta.get("page_count"):
        details.append(f"**Pages:** {meta['page_count']}")
    if meta.get("confidence") is not None:
        details.append(f"**Confidence:** {round(float(meta['confidence']) * 100)}%")
    if details:
        header_parts.append(" | ".join(details))
    header_parts.append("---")
    header_parts.append(text.strip())
    return "\n\n".join(header_parts) + "\n"


def _write_export_temp_file(text: str, fmt: str, meta: Optional[dict[str, Any]] = None) -> Path:
    """Create a temporary export file (.txt, .md, or .docx). Caller must delete it."""
    fmt = fmt.lower()
    if fmt == "docx":
        from docx import Document  # noqa: PLC0415
        from docx.shared import Pt  # noqa: PLC0415

        doc = Document()
        style = doc.styles["Normal"]
        style.font.name = "Khmer OS Siemreap"
        style.font.size = Pt(11)

        if meta:
            summary = []
            if meta.get("language_mode"):
                summary.append(f"Language: {meta['language_mode']}")
            if meta.get("page_count"):
                summary.append(f"Pages: {meta['page_count']}")
            if meta.get("confidence") is not None:
                summary.append(f"Confidence: {round(float(meta['confidence']) * 100)}%")
            if summary:
                doc.add_paragraph(" | ".join(summary))

        for para in (text or "").split("\n\n"):
            p = doc.add_paragraph(para.strip())
            for run in p.runs:
                run.font.name = "Khmer OS Siemreap"

        tmp = tempfile.NamedTemporaryFile(suffix=".docx", prefix="praach_ocr_", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        try:
            doc.save(str(tmp_path))
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path

    if fmt == "md":
        content = _format_markdown(text, meta or {})
        suffix = ".md"
    else:
        content = text or ""
        suffix = ".txt"

    tmp = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=suffix, prefix="praach_ocr_", delete=False
    )
    tmp_path = Path(tmp.name)
    try:
        tmp.write(content)
        tmp.close()
    except Exception:
        tmp.close()
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


# ---------------------------------------------------------------------------
# Input Detection & Validation
# ---------------------------------------------------------------------------

def classify_attachment(message: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str], Optional[str]]:
    """Inspect a Telegram message for a supported photo, image doc, or PDF doc.

    Returns ``(file_info, kind, error_message)`` where ``kind`` is ``"image"`` or ``"pdf"``.
    """
    if "photo" in message and message["photo"]:
        # Telegram sends thumbnails first; photo[-1] is always highest resolution.
        return message["photo"][-1], "image", None

    doc = message.get("document")
    if not doc:
        return None, None, None

    mime = (doc.get("mime_type") or "").lower().strip()
    filename = (doc.get("file_name") or "").strip()
    ext = Path(filename).suffix.lower()

    if mime in SUPPORTED_PDF_MIMES or ext == ".pdf":
        return doc, "pdf", None
    if mime in SUPPORTED_IMAGE_MIMES or (mime.startswith("image/") and ext in ("", *SUPPORTED_IMAGE_EXTS)) or ext in SUPPORTED_IMAGE_EXTS:
        return doc, "image", None

    return (
        None,
        None,
        f"ប្រភេទឯកសារមិនទាន់គាំទ្រ ({filename or mime or 'unknown'})។\n"
        "Unsupported file type. Please send a Photo, PNG/JPG/WEBP image, or PDF.",
    )


def validate_file_size(size: Optional[int], max_bytes: int = MAX_FILE_SIZE) -> Optional[str]:
    if size is not None and size > max_bytes:
        mb = round(max_bytes / (1024 * 1024), 1)
        mb_str = str(int(mb)) if mb.is_integer() else str(mb)
        return (
            f"ឯកសារធំពេក (លើសពី {mb_str} MB)។ សូមផ្ញើឯកសារតូចជាងនេះ។\n"
            f"File is too large (over {mb_str} MB). Please send a smaller file."
        )
    return None


def validate_payload(raw: bytes, kind: str) -> Optional[str]:
    """Validate downloaded bytes match an allowed image format or valid PDF."""
    if not raw:
        return "ឯកសារទទេ។ Empty file."
    size_err = validate_file_size(len(raw))
    if size_err:
        return size_err
    if kind == "pdf":
        if raw.lstrip()[:5] != b"%PDF-":
            return (
                "ឯកសារ PDF មិនត្រឹមត្រូវ។\n"
                "Invalid PDF file."
            )
        return None
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as img:
            img.load()
    except Exception:
        return (
            "រូបភាពមិនត្រឹមត្រូវ។ សូមផ្ញើជារូបភាព PNG, JPEG ឬ WEBP។\n"
            "Invalid image. Please send a valid PNG, JPEG, or WEBP file."
        )
    return None


# ---------------------------------------------------------------------------
# Bilingual Copy & Inline Keyboards (Praach ប្រាជ្ញ ✨👓)
# ---------------------------------------------------------------------------

def welcome_text() -> str:
    return (
        "សួស្តី! ខ្ញុំឈ្មោះ ប្រាជ្ញ (Praach-OCR) ✨👓\n"
        "Hello! I'm Praach-OCR, your smart Khmer & English document reader.\n\n"
        "📥 អ្វីដែលខ្ញុំអាចអានបាន (Supported inputs):\n"
        "• រូបថត (Photos)\n"
        "• រូបភាពជា File (PNG, JPG, WEBP)\n"
        f"• ឯកសារ PDF (រហូតដល់ {MAX_PDF_PAGES} ទំព័រ / up to {MAX_PDF_PAGES} pages, {MAX_FILE_SIZE_MB} MB)\n\n"
        "💡 គន្លឹះ (Pro tip): ផ្ញើរូបភាពជា **File/Document** ដើម្បីទទួលបានភាពច្បាស់ជាងមុន (especially for ជើងអក្សរ)!\n\n"
        "⚙️ ពាក្យបញ្ជា (Commands):\n"
        "• /settings — ជ្រើសរើសភាសា, Enhance & ទម្រង់ឯកសារ\n"
        "• /new or /delete — ចាប់ផ្តើមថ្មី ឬលុបទិន្នន័យ\n"
        "• /help — មើលការណែនាំ\n\n"
        "ផ្ញើរូបភាព ឬ PDF មក ខ្ញុំនឹងអានជូនភ្លាម! Then ask me anything about it."
    )


def welcome_keyboard() -> dict[str, Any]:
    return {
        "inline_keyboard": [
            [{"text": "⚙️ ការកំណត់ / Settings", "callback_data": "cfg:open"}],
        ]
    }


def _mark(active: bool, label: str) -> str:
    return f"✓ {label}" if active else label


def settings_text(prefs: dict[str, str]) -> str:
    lang_labels = {"auto": "Auto (KH+EN)", "khmer": "Khmer Only", "english": "English Only"}
    scan_labels = {"fast": "Fast", "enhance": "Enhance (Phone Photos)"}
    fmt_labels = {"text": "Chat Message", "txt": ".txt File", "docx": ".docx Word", "md": ".md Markdown"}
    struct_label = "On (Header / Body / Footer)" if prefs.get("structure_view") == "on" else "Off"
    return (
        "⚙️ ការកំណត់របស់អ្នក / Your Settings\n\n"
        f"🌐 Language: {lang_labels.get(prefs['language_mode'], prefs['language_mode'])}\n"
        f"✨ Scan mode: {scan_labels.get(prefs['scan_mode'], prefs['scan_mode'])}\n"
        f"📄 Output: {fmt_labels.get(prefs['output_format'], prefs['output_format'])}\n"
        f"📑 Structure View: {struct_label}\n\n"
        "ចុចប៊ូតុងខាងក្រោមដើម្បីប្តូរ (Tap a button to toggle):"
    )


def settings_keyboard(prefs: dict[str, str]) -> dict[str, Any]:
    lang = prefs["language_mode"]
    scan = prefs["scan_mode"]
    fmt = prefs["output_format"]
    struct = prefs.get("structure_view", "off")
    next_struct = "off" if struct == "on" else "on"
    return {
        "inline_keyboard": [
            [
                {"text": _mark(lang == "auto", "Auto KH+EN"), "callback_data": "cfg:lang:auto"},
                {"text": _mark(lang == "khmer", "ខ្មែរ Only"), "callback_data": "cfg:lang:khmer"},
                {"text": _mark(lang == "english", "EN Only"), "callback_data": "cfg:lang:english"},
            ],
            [
                {"text": _mark(scan == "fast", "⚡ Fast"), "callback_data": "cfg:scan:fast"},
                {"text": _mark(scan == "enhance", "✨ Enhance"), "callback_data": "cfg:scan:enhance"},
            ],
            [
                {"text": _mark(fmt == "text", "💬 Chat"), "callback_data": "cfg:fmt:text"},
                {"text": _mark(fmt == "txt", ".txt"), "callback_data": "cfg:fmt:txt"},
                {"text": _mark(fmt == "docx", ".docx"), "callback_data": "cfg:fmt:docx"},
                {"text": _mark(fmt == "md", ".md"), "callback_data": "cfg:fmt:md"},
            ],
            [
                {"text": _mark(struct == "on", "📑 Structure View"), "callback_data": f"cfg:struct:{next_struct}"},
            ],
        ]
    }


def result_actions_keyboard(doc_id: str) -> dict[str, Any]:
    # callback_data length stays ~40 bytes (well under Telegram's 64-byte limit).
    return {
        "inline_keyboard": [
            [
                {"text": "✨ Re-scan (Enhance)", "callback_data": f"act:enh:{doc_id}"},
                {"text": "🧹 Clean Spaces", "callback_data": f"act:cln:{doc_id}"},
            ],
            [
                {"text": "📄 Export .txt", "callback_data": f"act:txt:{doc_id}"},
                {"text": "📝 Export .docx", "callback_data": f"act:doc:{doc_id}"},
            ],
            [
                {"text": "📑 Structure View", "callback_data": f"act:str:{doc_id}"},
            ],
        ]
    }


def _ocr_stage_label(language_mode: str) -> str:
    if language_mode == "khmer":
        return "🔍 កំពុងអានអក្សរខ្មែរ... (Running Khmer OCR)"
    if language_mode == "english":
        return "🔍 កំពុងអានអក្សរអង់គ្លេស... (Running English OCR)"
    return "🔍 កំពុងអានអក្សរខ្មែរ... (Running Khmer+EN OCR)"


def _done_status_text(res: ocr.OCRResult, enhanced: bool) -> str:
    secs = res.processing_ms / 1000.0
    parts = [f"✅ រួចរាល់ (Done in {secs:.1f}s)"]
    meta = []
    if res.language_mode and res.language_mode != "none":
        meta.append(res.language_mode.upper())
    if res.page_count > 1:
        meta.append(f"{res.page_count}p")
    if res.confidence is not None:
        meta.append(f"{round(res.confidence * 100)}%")
    if enhanced:
        meta.append("Enhance")
    if meta:
        parts.append("• " + " · ".join(meta))
    for w in res.warnings:
        if "MAX_PDF_PAGES" in w:
            parts.append(f"⚠️ {w}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Telegram Bot API Helpers (mock-friendly)
# ---------------------------------------------------------------------------

def api(method: str, **data: Any) -> Any:
    r = httpx.post(f"https://api.telegram.org/bot{TOKEN}/{method}", json=data, timeout=70).json()
    if not r["ok"]:
        raise RuntimeError(r.get("description"))
    return r["result"]


def api_upload(method: str, file_path: Path, filename: str, **data: Any) -> Any:
    with file_path.open("rb") as fh:
        r = httpx.post(
            f"https://api.telegram.org/bot{TOKEN}/{method}",
            data=data,
            files={"document": (filename, fh)},
            timeout=90,
        ).json()
    if not r["ok"]:
        raise RuntimeError(r.get("description"))
    return r["result"]


def download(file_id: str) -> bytes:
    path = api("getFile", file_id=file_id)["file_path"]
    r = httpx.get(f"https://api.telegram.org/file/bot{TOKEN}/{path}", timeout=70)
    r.raise_for_status()
    return r.content


def send(chat: int, text: str, reply_markup: Optional[dict[str, Any]] = None) -> Optional[int]:
    """Send text split cleanly on line boundaries; returns last message_id if available."""
    chunks = split_message(text, limit=SAFE_CHUNK_LIMIT)
    last_id: Optional[int] = None
    for idx, chunk in enumerate(chunks):
        payload: dict[str, Any] = {"chat_id": chat, "text": chunk}
        if reply_markup is not None and idx == len(chunks) - 1:
            payload["reply_markup"] = reply_markup
        res = api("sendMessage", **payload)
        if isinstance(res, dict) and "message_id" in res:
            last_id = res["message_id"]
    return last_id


def edit(chat: int, message_id: Optional[int], text: str, reply_markup: Optional[dict[str, Any]] = None) -> None:
    if message_id is None:
        return
    payload: dict[str, Any] = {"chat_id": chat, "message_id": message_id, "text": text[:TELEGRAM_CHAR_LIMIT]}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        api("editMessageText", **payload)
    except Exception:
        # Ignore benign Telegram "message is not modified" / deleted-message errors.
        pass


def send_document(
    chat: int,
    file_path: Path,
    filename: str,
    caption: Optional[str] = None,
    reply_markup: Optional[dict[str, Any]] = None,
) -> Optional[int]:
    payload: dict[str, Any] = {"chat_id": chat}
    if caption:
        payload["caption"] = caption[:1024]
    if reply_markup is not None:
        payload["reply_markup"] = json.dumps(reply_markup)
    res = api_upload("sendDocument", file_path, filename, **payload)
    if isinstance(res, dict) and "message_id" in res:
        return res["message_id"]
    return None


def answer_callback(callback_id: str, text: str = "") -> None:
    try:
        payload: dict[str, Any] = {"callback_query_id": callback_id}
        if text:
            payload["text"] = text[:200]
        api("answerCallbackQuery", **payload)
    except Exception:
        pass


def _is_authorized(user_id: str) -> bool:
    return user_id in ALLOWED or "*" in ALLOWED


def _run_ocr_sync(raw: bytes, *, enhance: bool, language_mode: str) -> ocr.OCRResult:
    return ocr.extract_result(
        raw,
        enhance=enhance,
        max_pdf_pages=MAX_PDF_PAGES,
        language_mode=language_mode,  # type: ignore[arg-type]
    )


async def _deliver_ocr_result(
    chat: int,
    doc_id: str,
    res: ocr.OCRResult,
    output_format: str,
    filename_stem: str = "praach_ocr",
    *,
    structure_view: bool = False,
) -> None:
    kb = result_actions_keyboard(doc_id)
    if not res.text:
        await asyncio.to_thread(
            send,
            chat,
            "រកមិនឃើញអក្សរទេ។ សូមសាកល្បង ✨ Re-scan (Enhance) ឬផ្ញើរូបភាពច្បាស់ជាងនេះ។\n"
            "No text found. Try ✨ Re-scan (Enhance) or send a clearer image.",
            kb,
        )
        return

    display_text = ocr.format_structured_text(res.sections) if structure_view and res.sections else res.text
    if not display_text:
        display_text = res.text

    meta = res.to_dict()
    effective_fmt = output_format
    auto_note = ""
    if output_format == "text" and len(display_text) > LONG_OUTPUT_THRESHOLD:
        effective_fmt = "txt"
        auto_note = "📎 អត្ថបទវែង — បានផ្ញើជាឯកសារ .txt (Long text attached as .txt)\n"

    if effective_fmt in ("txt", "docx", "md"):
        tmp_path: Optional[Path] = None
        try:
            tmp_path = await asyncio.to_thread(_write_export_temp_file, display_text, effective_fmt, meta)
            caption = (
                f"{auto_note}✨ {filename_stem}.{effective_fmt} "
                f"({res.page_count}p · {res.language_mode})"
            ).strip()
            await asyncio.to_thread(
                send_document, chat, tmp_path, f"{filename_stem}.{effective_fmt}", caption, kb
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return

    await asyncio.to_thread(send, chat, display_text, kb)


async def _execute_ocr_job(
    chat: int,
    user_id: str,
    cid: str,
    raw: bytes,
    filename: str,
    status_id: Optional[int],
    *,
    enhance: bool,
    language_mode: str,
    output_format: str,
    existing_doc_id: Optional[str] = None,
) -> ocr.OCRResult:
    async def on_queued(pos: int) -> None:
        await asyncio.to_thread(
            edit,
            chat,
            status_id,
            f"⏳ ប្រព័ន្ធកំពុងរវល់ — លំដាប់រង់ចាំ #{pos} (Queued #{pos}...)",
        )

    await asyncio.to_thread(edit, chat, status_id, _ocr_stage_label(language_mode))
    res = await _ocr_queue.run(
        _run_ocr_sync,
        raw,
        enhance=enhance,
        language_mode=language_mode,
        on_queued=on_queued,
    )
    result_dict = res.to_dict()
    if existing_doc_id is not None:
        main.q("UPDATE doc SET result=? WHERE id=? AND conv=?", json.dumps(result_dict), existing_doc_id, cid)
        doc_id = existing_doc_id
    else:
        doc_id = save_document(cid, result_dict, raw, filename)

    await asyncio.to_thread(edit, chat, status_id, _done_status_text(res, enhanced=enhance))
    stem = Path(filename).stem or "praach_ocr"
    prefs = get_prefs(user_id)
    await _deliver_ocr_result(
        chat,
        doc_id,
        res,
        output_format,
        filename_stem=stem,
        structure_view=(prefs.get("structure_view") == "on"),
    )
    return res


# ---------------------------------------------------------------------------
# Message & Callback Handlers
# ---------------------------------------------------------------------------

async def handle_message_async(m: dict[str, Any]) -> None:
    if m.get("chat", {}).get("type") != "private":
        return
    chat = m["chat"]["id"]
    user = str(m["from"]["id"])
    text = m.get("text", "") or ""

    if not _is_authorized(user):
        await asyncio.to_thread(
            send,
            chat,
            f"🔒 Private bot. Your Telegram ID is {user}. Ask the owner to add it to ALLOWED_USERS.",
        )
        return

    if text.startswith(("/start", "/help")):
        await asyncio.to_thread(send, chat, welcome_text(), welcome_keyboard())
        return

    if text.startswith("/settings"):
        prefs = get_prefs(user)
        await asyncio.to_thread(send, chat, settings_text(prefs), settings_keyboard(prefs))
        return

    if text.startswith(("/delete", "/new")):
        forget(chat)
        await asyncio.to_thread(send, chat, "🗑️ បានលុបទិន្នន័យរួចរាល់។ Deleted! Send a new image or PDF anytime.")
        return

    file_info, kind, attach_err = classify_attachment(m)
    if attach_err:
        await asyncio.to_thread(send, chat, f"⚠️ {attach_err}")
        return

    if file_info and kind:
        size_err = validate_file_size(file_info.get("file_size"))
        if size_err:
            await asyncio.to_thread(send, chat, f"⚠️ {size_err}")
            return

        prefs = get_prefs(user)
        status_id = await asyncio.to_thread(send, chat, "⏳ កំពុងទាញយកឯកសារ... (Downloading)")
        tmp_dl_path: Optional[Path] = None
        try:
            raw = await asyncio.to_thread(download, file_info["file_id"])
            # Stage download bytes briefly to disk so validation/cleanup works uniformly.
            tmp_dl = tempfile.NamedTemporaryFile(
                suffix=".pdf" if kind == "pdf" else ".bin", prefix="praach_in_", delete=False
            )
            tmp_dl_path = Path(tmp_dl.name)
            try:
                tmp_dl.write(raw)
            finally:
                tmp_dl.close()

            payload_err = validate_payload(raw, kind)
            if payload_err:
                await asyncio.to_thread(edit, chat, status_id, f"⚠️ {payload_err}")
                return

            filename = file_info.get("file_name") or ("document.pdf" if kind == "pdf" else "telegram.png")
            cid = conversation(chat)
            await _execute_ocr_job(
                chat,
                user,
                cid,
                raw,
                filename,
                status_id,
                enhance=(prefs["scan_mode"] == "enhance"),
                language_mode=prefs["language_mode"],
                output_format=prefs["output_format"],
            )
        except ValueError as e:
            await asyncio.to_thread(edit, chat, status_id, f"⚠️ មិនអាចអានឯកសារបានទេ ({e}) / Could not read file.")
        except Exception as e:
            print("ocr error:", type(e).__name__)
            await asyncio.to_thread(
                edit,
                chat,
                status_id,
                "⚠️ មានបញ្ហាក្នុងការអានឯកសារ។ សូមសាកល្បងម្តងទៀត។\n"
                "Something went wrong while reading this file. Please try again.",
            )
        finally:
            if tmp_dl_path is not None:
                tmp_dl_path.unlink(missing_ok=True)

        text = m.get("caption", "") or ""
        if not text:
            return

    if not text:
        await asyncio.to_thread(send, chat, "Send an image, PDF, or a text question. /help for tips.")
        return

    cid = conversation(chat)
    docs = main.q("SELECT id FROM doc WHERE conv=? ORDER BY rowid DESC LIMIT 1", cid)
    if not docs:
        await asyncio.to_thread(send, chat, "សូមផ្ញើរូបភាព ឬ PDF ជាមុន។ Send an image or PDF first.")
        return
    answer = await asyncio.to_thread(
        lambda: main.chat(main.Msg(conversation_id=cid, document_id=docs[0]["id"], message=text[:4000]))["answer"]
    )
    await asyncio.to_thread(send, chat, answer)


async def handle_callback_async(cb: dict[str, Any]) -> None:
    cb_id = cb.get("id", "")
    user = str(cb.get("from", {}).get("id", ""))
    msg = cb.get("message") or {}
    chat = msg.get("chat", {}).get("id")
    msg_id = msg.get("message_id")
    data = cb.get("data", "") or ""

    if chat is None or not _is_authorized(user):
        await asyncio.to_thread(answer_callback, cb_id, "Private bot.")
        return

    # --- Settings callbacks ---
    if data == "cfg:open":
        prefs = get_prefs(user)
        await asyncio.to_thread(answer_callback, cb_id)
        await asyncio.to_thread(send, chat, settings_text(prefs), settings_keyboard(prefs))
        return

    if data.startswith("cfg:"):
        parts = data.split(":")
        if len(parts) == 3:
            key_map = {
                "lang": "language_mode",
                "scan": "scan_mode",
                "fmt": "output_format",
                "struct": "structure_view",
            }
            pref_key = key_map.get(parts[1])
            if pref_key:
                try:
                    prefs = update_pref(user, pref_key, parts[2])
                    await asyncio.to_thread(answer_callback, cb_id, "Updated ✓")
                    await asyncio.to_thread(edit, chat, msg_id, settings_text(prefs), settings_keyboard(prefs))
                    return
                except ValueError:
                    pass
        await asyncio.to_thread(answer_callback, cb_id, "Invalid setting.")
        return

    # --- Document action callbacks ---
    if data.startswith("act:"):
        parts = data.split(":", 2)
        if len(parts) != 3:
            await asyncio.to_thread(answer_callback, cb_id, "Invalid action.")
            return
        action, doc_id = parts[1], parts[2]
        cid = conversation(chat)
        row = get_document(doc_id, cid)
        if not row:
            await asyncio.to_thread(answer_callback, cb_id, "Document not found.")
            return

        stored = json.loads(row["result"])
        stored_text = stored.get("extracted_text") or stored.get("text") or ""

        if action == "str":
            sections = stored.get("sections") or {"header": "", "body": stored_text, "footer": ""}
            structured = ocr.format_structured_text(sections)
            await asyncio.to_thread(answer_callback, cb_id, "Structure View ✓")
            if not structured:
                await asyncio.to_thread(send, chat, "No structured text available.")
                return
            if len(structured) > LONG_OUTPUT_THRESHOLD:
                tmp_path = None
                try:
                    tmp_path = await asyncio.to_thread(_write_export_temp_file, structured, "txt", stored)
                    await asyncio.to_thread(send_document, chat, tmp_path, "praach_structured.txt", "📑 Structure View")
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
            else:
                await asyncio.to_thread(send, chat, structured)
            return

        if action == "cln":
            await asyncio.to_thread(answer_callback, cb_id, "Cleaned ✓")
            cleaned = clean_spaces(stored_text)
            if not cleaned:
                await asyncio.to_thread(send, chat, "No text to clean.")
                return
            if len(cleaned) > LONG_OUTPUT_THRESHOLD:
                tmp_path: Optional[Path] = None
                try:
                    tmp_path = await asyncio.to_thread(_write_export_temp_file, cleaned, "txt", stored)
                    await asyncio.to_thread(send_document, chat, tmp_path, "praach_cleaned.txt", "🧹 Cleaned text")
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
            else:
                await asyncio.to_thread(send, chat, cleaned)
            return

        if action in ("txt", "doc"):
            fmt = "docx" if action == "doc" else "txt"
            await asyncio.to_thread(answer_callback, cb_id, f"Preparing .{fmt}...")
            tmp_path = None
            try:
                tmp_path = await asyncio.to_thread(_write_export_temp_file, stored_text, fmt, stored)
                await asyncio.to_thread(
                    send_document,
                    chat,
                    tmp_path,
                    f"praach_ocr.{fmt}",
                    f"📄 Exported .{fmt}",
                )
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
            return

        if action == "enh":
            raw = row["image"]
            if not raw:
                await asyncio.to_thread(answer_callback, cb_id, "Original file unavailable.")
                return
            prefs = get_prefs(user)
            await asyncio.to_thread(answer_callback, cb_id, "✨ Re-scanning with Enhance...")
            status_id = await asyncio.to_thread(send, chat, "✨ កំពុងស្កេនឡើងវិញ (Enhance)... (Re-scanning)")
            try:
                await _execute_ocr_job(
                    chat,
                    user,
                    cid,
                    bytes(raw),
                    "praach_enhanced.png",
                    status_id,
                    enhance=True,
                    language_mode=prefs["language_mode"],
                    output_format=prefs["output_format"],
                    existing_doc_id=doc_id,
                )
            except Exception as e:
                print("rescan error:", type(e).__name__)
                await asyncio.to_thread(
                    edit,
                    chat,
                    status_id,
                    "⚠️ មិនអាចស្កេនឡើងវិញបានទេ។ Could not re-scan this file.",
                )
            return

    await asyncio.to_thread(answer_callback, cb_id)


async def process_async(update: dict[str, Any]) -> None:
    try:
        if "callback_query" in update:
            await handle_callback_async(update["callback_query"])
        elif "message" in update:
            await handle_message_async(update["message"])
    except HTTPException as e:
        chat = (
            update.get("message", {}).get("chat", {}).get("id")
            or update.get("callback_query", {}).get("message", {}).get("chat", {}).get("id")
        )
        if chat is not None:
            await asyncio.to_thread(send, chat, e.detail)
    except Exception as e:  # print exception type only: error text can contain the token
        print("error:", type(e).__name__)
        chat = (
            update.get("message", {}).get("chat", {}).get("id")
            or update.get("callback_query", {}).get("message", {}).get("chat", {}).get("id")
        )
        if chat is not None:
            await asyncio.to_thread(
                send,
                chat,
                "⚠️ មានបញ្ហាកើតឡើង។ សូមសាកល្បងម្តងទៀត។\nSomething went wrong. Please try again.",
            )


def process(update: dict[str, Any]) -> None:
    """Synchronous entrypoint kept for backward compatibility."""
    asyncio.run(process_async(update))


def handle(m: dict[str, Any]) -> None:
    """Synchronous message handler kept for backward compatibility."""
    asyncio.run(handle_message_async(m))


async def _run_async() -> None:
    if not TOKEN:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN (in environment or .env)")
    # Warm up OCR models once at startup so the first user message is fast.
    await asyncio.to_thread(ocr.warmup)
    offset = 0
    tasks: set[asyncio.Task[Any]] = set()
    print(f"Praach-OCR bot is running (max_concurrent_ocr={MAX_CONCURRENT_OCR}, max_pdf_pages={MAX_PDF_PAGES})")
    while True:
        try:
            updates = await asyncio.to_thread(api, "getUpdates", offset=offset, timeout=50)
            for u in updates:
                offset = u["update_id"] + 1
                task = asyncio.create_task(process_async(u))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        except Exception as e:
            print("connection error:", type(e).__name__)
            await asyncio.sleep(5)


def run() -> None:
    asyncio.run(_run_async())


if __name__ == "__main__":
    run()
