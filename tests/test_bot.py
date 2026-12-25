"""Unit tests for the upgraded bilingual Praach-OCR Telegram bot."""

import asyncio
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import pymupdf
from PIL import Image

os.environ["DB_PATH"] = tempfile.mktemp(suffix=".db")
os.environ.pop("LLM_MODEL", None)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import bot  # noqa: E402
import ocr  # noqa: E402


def _make_pdf_bytes(image_path: Path, pages: int = 1) -> bytes:
    doc = pymupdf.open()
    try:
        with Image.open(image_path) as im:
            w, h = im.size
        for _ in range(pages):
            page = doc.new_page(width=w, height=h)
            page.insert_image(pymupdf.Rect(0, 0, w, h), filename=str(image_path))
        return doc.tobytes()
    finally:
        doc.close()


def _install_mock_tg(monkeypatch):
    """Mock Telegram send/edit/send_document/answer_callback and capture events."""
    state = {
        "sent": [],
        "edited": [],
        "docs": [],
        "callbacks": [],
        "next_id": 100,
    }

    def fake_send(chat, text, reply_markup=None):
        mid = state["next_id"]
        state["next_id"] += 1
        state["sent"].append({"chat": chat, "id": mid, "text": text, "markup": reply_markup})
        return mid

    def fake_edit(chat, message_id, text, reply_markup=None):
        state["edited"].append({"chat": chat, "id": message_id, "text": text, "markup": reply_markup})

    def fake_send_doc(chat, file_path, filename, caption=None, reply_markup=None):
        path = Path(file_path)
        assert path.exists(), "Temp export file should exist during upload"
        size = path.stat().st_size
        content = path.read_bytes()
        mid = state["next_id"]
        state["next_id"] += 1
        state["docs"].append({
            "chat": chat,
            "id": mid,
            "path": path,
            "filename": filename,
            "caption": caption,
            "markup": reply_markup,
            "size": size,
            "content": content,
        })
        return mid

    def fake_answer(cb_id, text=""):
        state["callbacks"].append({"id": cb_id, "text": text})

    monkeypatch.setattr(bot, "send", fake_send)
    monkeypatch.setattr(bot, "edit", fake_edit)
    monkeypatch.setattr(bot, "send_document", fake_send_doc)
    monkeypatch.setattr(bot, "answer_callback", fake_answer)
    monkeypatch.setattr(bot, "ALLOWED", {"1"})
    return state


def _msg(user=1, **kwargs):
    return {
        "message": {
            "chat": {"id": user, "type": "private"},
            "from": {"id": user},
            **kwargs,
        }
    }


def _cb(data, user=1, message_id=99, cb_id="cb1"):
    return {
        "callback_query": {
            "id": cb_id,
            "from": {"id": user},
            "data": data,
            "message": {"chat": {"id": user, "type": "private"}, "message_id": message_id},
        }
    }


def test_split_message_and_clean_spaces():
    assert bot.split_message("") == []
    short = "សួស្តី\nHello world"
    assert bot.split_message(short, limit=100) == [short]

    # Line-boundary split
    text = "\n".join(f"Line {i:02d} ព្រះរាជាណាចក្រកម្ពុជា" for i in range(10))
    chunks = bot.split_message(text, limit=80)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)
    assert "\n".join(chunks) == text

    # Space-boundary fallback for single very long line
    long_line = " ".join(["word"] * 40)
    chunks_sp = bot.split_message(long_line, limit=50)
    assert all(len(c) <= 50 for c in chunks_sp)
    assert " ".join(chunks_sp) == long_line

    # Hard slice fallback when there are no spaces or newlines
    unbroken = "ក" * 120
    chunks_hard = bot.split_message(unbroken, limit=50)
    assert all(len(c) <= 50 for c in chunks_hard)
    assert "".join(chunks_hard) == unbroken

    # clean_spaces unwraps single breaks, keeps paragraph breaks & Khmer punct spacing
    dirty = "Line one\nline two   ។\n\nPara two\nstill here"
    assert bot.clean_spaces(dirty) == "Line one line two។\n\nPara two still here"


def test_file_classification_and_validation():
    # Photos always pick highest resolution photo[-1]
    info, kind, err = bot.classify_attachment({"photo": [{"file_id": "low"}, {"file_id": "high"}]})
    assert err is None and kind == "image" and info["file_id"] == "high"

    # Supported image document & PDF document
    info, kind, err = bot.classify_attachment({"document": {"file_id": "p", "mime_type": "image/png", "file_name": "a.png"}})
    assert err is None and kind == "image" and info["file_id"] == "p"

    info, kind, err = bot.classify_attachment({"document": {"file_id": "d", "mime_type": "application/pdf", "file_name": "scan.pdf"}})
    assert err is None and kind == "pdf" and info["file_id"] == "d"

    # Unsupported file rejected with bilingual message
    info, kind, err = bot.classify_attachment({"document": {"file_id": "z", "mime_type": "application/zip", "file_name": "x.zip"}})
    assert info is None and kind is None and "Unsupported" in err and "មិនទាន់គាំទ្រ" in err

    # File size & payload checks
    assert bot.validate_file_size(100) is None
    assert "too large" in bot.validate_file_size(bot.MAX_FILE_SIZE + 1)
    assert "Invalid image" in bot.validate_payload(b"not an image", "image")
    assert "Invalid PDF" in bot.validate_payload(b"not a pdf", "pdf")
    assert bot.validate_payload((HERE / "img" / "en.png").read_bytes(), "image") is None
    assert bot.validate_payload(_make_pdf_bytes(HERE / "img" / "en.png"), "pdf") is None


def test_dotenv_loader_respects_existing_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nPRAACH_TEST_A='hello'\nPRAACH_TEST_B=world\n", encoding="utf-8")
    monkeypatch.delenv("PRAACH_TEST_A", raising=False)
    monkeypatch.setenv("PRAACH_TEST_B", "existing")
    bot._load_dotenv(str(env_file))
    assert os.environ["PRAACH_TEST_A"] == "hello"
    assert os.environ["PRAACH_TEST_B"] == "existing"


def test_bot_flows_settings_live_status_and_actions(monkeypatch):
    st = _install_mock_tg(monkeypatch)
    en_bytes = (HERE / "img" / "en.png").read_bytes()
    monkeypatch.setattr(bot, "download", lambda fid: en_bytes)

    # Unauthorized user blocked
    bot.process(_msg(user=2, text="hi"))
    assert "Private bot" in st["sent"][-1]["text"]

    # /start onboarding includes bilingual guide, File tip, and Settings button
    bot.process(_msg(text="/start"))
    start_msg = st["sent"][-1]
    assert "ប្រាជ្ញ" in start_msg["text"] and "File/Document" in start_msg["text"] and "PDF" in start_msg["text"]
    assert start_msg["markup"]["inline_keyboard"][0][0]["callback_data"] == "cfg:open"

    # Follow-up question before uploading an image
    bot.process(_msg(text="hi"))
    assert "Send an image" in st["sent"][-1]["text"]

    # /settings opens inline keyboard and toggles preferences in DB
    bot.process(_msg(text="/settings"))
    settings_msg = st["sent"][-1]
    assert "Auto (KH+EN)" in settings_msg["text"]
    bot.process(_cb("cfg:lang:khmer", message_id=settings_msg["id"]))
    bot.process(_cb("cfg:scan:enhance", message_id=settings_msg["id"]))
    bot.process(_cb("cfg:fmt:md", message_id=settings_msg["id"]))
    bot.process(_cb("cfg:struct:on", message_id=settings_msg["id"]))
    prefs = bot.get_prefs("1")
    assert prefs == {
        "language_mode": "khmer",
        "scan_mode": "enhance",
        "output_format": "md",
        "structure_view": "on",
    }

    # Reset to auto/fast/text/off for OCR verification
    bot.update_pref("1", "language_mode", "auto")
    bot.update_pref("1", "scan_mode", "fast")
    bot.update_pref("1", "output_format", "text")
    bot.update_pref("1", "structure_view", "off")

    # Send photo -> live stage edits + OCR text + inline action buttons
    st["sent"].clear()
    st["edited"].clear()
    bot.process(_msg(photo=[{"file_id": "thumb"}, {"file_id": "best"}]))
    assert "Downloading" in st["sent"][0]["text"]
    stages = [e["text"] for e in st["edited"]]
    assert any("កំពុងអានអក្សរខ្មែរ" in s for s in stages)
    assert any("Done in" in s and "រួចរាល់" in s for s in stages)

    result_msg = st["sent"][-1]
    assert "Invoice" in result_msg["text"]
    buttons = [b for row in result_msg["markup"]["inline_keyboard"] for b in row]
    cb_data = {b["callback_data"] for b in buttons}
    assert all(len(d) <= 64 for d in cb_data)
    doc_id = next(d.split(":")[2] for d in cb_data if d.startswith("act:enh:"))

    # Action: Structure View
    assert f"act:str:{doc_id}" in cb_data
    bot.process(_cb(f"act:str:{doc_id}"))
    assert any(h in st["sent"][-1]["text"] for h in ("Header", "Body", "Footer"))

    # Action: Clean Spaces
    bot.process(_cb(f"act:cln:{doc_id}"))
    assert "Invoice number 2045" in st["sent"][-1]["text"]

    # Action: Export .txt & .docx (temp files deleted after upload)
    bot.process(_cb(f"act:txt:{doc_id}"))
    txt_doc = st["docs"][-1]
    assert txt_doc["filename"].endswith(".txt") and txt_doc["size"] > 0
    assert not txt_doc["path"].exists()

    bot.process(_cb(f"act:doc:{doc_id}"))
    docx_doc = st["docs"][-1]
    assert docx_doc["filename"].endswith(".docx") and docx_doc["size"] > 0
    assert not docx_doc["path"].exists()

    # Action: Re-scan (Enhance)
    seen_enhance = []
    orig_extract = ocr.extract_result

    def spy_extract(src, **kw):
        seen_enhance.append(kw.get("enhance"))
        return ocr.OCRResult(
            text="Enhanced Invoice 2045",
            language_mode="english",
            page_count=1,
            confidence=0.98,
            processing_ms=250,
            warnings=[],
            detected_languages=["english"],
        )

    monkeypatch.setattr(ocr, "extract_result", spy_extract)
    bot.process(_cb(f"act:enh:{doc_id}"))
    assert seen_enhance == [True]
    assert "Enhanced Invoice 2045" in st["sent"][-1]["text"]
    monkeypatch.setattr(ocr, "extract_result", orig_extract)

    # Chat endpoint not configured message still works
    bot.process(_msg(text="summarize"))
    assert "not configured" in st["sent"][-1]["text"]

    # /delete wipes user conversation & documents
    bot.process(_msg(text="/delete"))
    bot.process(_msg(text="hi"))
    assert "Send an image" in st["sent"][-1]["text"]


def test_long_output_auto_attaches_txt_and_pdf_flow(monkeypatch):
    st = _install_mock_tg(monkeypatch)
    pdf_bytes = _make_pdf_bytes(HERE / "img" / "en.png", pages=1)
    monkeypatch.setattr(bot, "download", lambda fid: pdf_bytes)
    monkeypatch.setattr(bot, "LONG_OUTPUT_THRESHOLD", 100)

    long_text = "\n".join(f"Line {i}: ព្រះរាជាណាចក្រកម្ពុជា" for i in range(15))
    monkeypatch.setattr(
        ocr,
        "extract_result",
        lambda src, **kw: ocr.OCRResult(
            text=long_text,
            language_mode="khmer",
            page_count=1,
            confidence=0.97,
            processing_ms=400,
            warnings=[],
            detected_languages=["khmer"],
        ),
    )

    bot.process(_msg(document={"file_id": "pdf1", "mime_type": "application/pdf", "file_name": "sample.pdf"}))
    assert len(st["docs"]) == 1
    doc = st["docs"][0]
    assert doc["filename"] == "sample.txt"
    assert doc["content"].decode("utf-8") == long_text
    assert not doc["path"].exists()
    assert "Long text attached" in doc["caption"]


def test_ocr_queue_semaphore_and_queue_position():
    queue = bot._OCRQueue(max_concurrent=1)
    gate = threading.Event()
    queued_positions = []

    def slow_job(val):
        gate.wait(timeout=2)
        return val * 2

    async def run_both():
        async def on_q(pos):
            queued_positions.append(pos)

        t1 = asyncio.create_task(queue.run(slow_job, 1, on_queued=on_q))
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(queue.run(slow_job, 2, on_queued=on_q))
        await asyncio.sleep(0.05)
        gate.set()
        return await asyncio.gather(t1, t2)

    results = asyncio.run(run_both())
    assert results == [2, 4]
    assert queued_positions == [1]


def test_kh_en_mix_accuracy_and_corrupt_files(monkeypatch):
    from jiwer import cer

    st = _install_mock_tg(monkeypatch)
    bot.update_pref("1", "language_mode", "auto")
    bot.update_pref("1", "scan_mode", "fast")
    bot.update_pref("1", "output_format", "text")

    truth = {
        "kh": "ព្រះរាជាណាចក្រកម្ពុជា\nជាតិ សាសនា ព្រះមហាក្សត្រ",
        "en": "Invoice number 2045\nTotal due: $125.50 on 12/03/2026",
        "mix": "ព្រះរាជាណាចក្រកម្ពុជា\nKingdom of Cambodia 2026",
    }
    for name, expected in truth.items():
        raw = (HERE / "img" / f"{name}.png").read_bytes()
        monkeypatch.setattr(bot, "download", lambda fid, data=raw: data)
        st["sent"].clear()
        bot.process(_msg(photo=[{"file_id": f"img_{name}"}]))
        extracted = st["sent"][-1]["text"]
        assert cer(expected, extracted) < 0.15, f"{name} CER too high: {extracted!r}"

    # Corrupt image & corrupt PDF handled gracefully without crashing
    monkeypatch.setattr(bot, "download", lambda fid: b"\x89PNG\r\n\x1a\ncorrupt")
    st["edited"].clear()
    bot.process(_msg(photo=[{"file_id": "bad_img"}]))
    assert any("Invalid image" in e["text"] for e in st["edited"])

    monkeypatch.setattr(bot, "download", lambda fid: b"%PDF-1.4\ncorrupt")
    st["edited"].clear()
    bot.process(_msg(document={"file_id": "bad_pdf", "mime_type": "application/pdf", "file_name": "bad.pdf"}))
    assert any("Could not read file" in e["text"] or "Invalid PDF" in e["text"] for e in st["edited"])

    # Over-4096-character message chunking stays under Telegram's hard limit
    long_text = "\n".join(f"Line {i:03d}: ព្រះរាជាណាចក្រកម្ពុជា Kingdom of Cambodia" for i in range(120))
    assert len(long_text) > 4096
    chunks = bot.split_message(long_text, limit=bot.SAFE_CHUNK_LIMIT)
    assert len(chunks) >= 2
    assert all(len(ch) <= bot.TELEGRAM_CHAR_LIMIT for ch in chunks)
    assert "\n".join(chunks) == long_text


def test_send_chunks_over_4096_chars(monkeypatch):
    captured = []
    monkeypatch.setattr(bot, "api", lambda method, **kw: captured.append(kw["text"]) or {"message_id": len(captured)})
    long_text = "\n".join(f"Line {i:03d}: ព្រះរាជាណាចក្រកម្ពុជា Kingdom of Cambodia" for i in range(120))
    assert len(long_text) > 4096
    last_id = bot.send(1, long_text)
    assert last_id == len(captured)
    assert len(captured) >= 2
    assert all(len(chunk) <= bot.TELEGRAM_CHAR_LIMIT for chunk in captured)
    assert "\n".join(captured) == long_text

