import io
import os
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ["DB_PATH"] = tempfile.mktemp(suffix=".db")
os.environ.pop("LLM_MODEL", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pymupdf
from fastapi.testclient import TestClient
from jiwer import cer
from PIL import Image

import main

c = TestClient(main.app)
IMG_DIR = Path(__file__).resolve().parent / "img"
TRUTH = {
    "kh": "ព្រះរាជាណាចក្រកម្ពុជា\nជាតិ សាសនា ព្រះមហាក្សត្រ",
    "en": "Invoice number 2045\nTotal due: $125.50 on 12/03/2026",
    "mix": "ព្រះរាជាណាចក្រកម្ពុជា\nKingdom of Cambodia 2026",
}


def send(path, cid, **extra):
    with open(path, "rb") as fh:
        return c.post(
            "/api/ocr/extract",
            files={"file": (Path(path).name, fh)},
            data={"conversation_id": cid, **extra},
        )


def _make_pdf_bytes(paths: list[Path]) -> bytes:
    doc = pymupdf.open()
    try:
        for p in paths:
            with Image.open(p) as im:
                w, h = im.size
            page = doc.new_page(width=w, height=h)
            page.insert_image(pymupdf.Rect(0, 0, w, h), filename=str(p))
        return doc.tobytes()
    finally:
        doc.close()


def test_health_endpoints():
    for url in ("/health", "/api/health"):
        r = c.get(url)
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert isinstance(body["ocr_ready"], bool)
        assert body["max_pdf_pages"] >= 1


def test_flow_and_accuracy():
    cid = c.post("/api/conversations").json()["id"]
    last_doc_id = None
    for name, text in TRUTH.items():
        res = send(IMG_DIR / f"{name}.png", cid, lang_mode="auto", enhance="false")
        assert res.status_code == 200
        r = res.json()
        err = cer(text, r["extracted_text"])
        print(name, "CER", round(err, 3), repr(r["extracted_text"]), r["processing_time"])
        assert err < 0.15
        assert r["text"] == r["extracted_text"]
        assert r["page_count"] == 1
        assert r["processing_ms"] >= 0
        assert r["is_pdf"] is False
        last_doc_id = r["document_id"]

    # Models are loaded now, so /health must report ocr_ready=True
    assert c.get("/health").json()["ocr_ready"] is True

    # Download endpoints (.txt, .docx, .md)
    txt_res = c.get(f"/api/ocr/{last_doc_id}/download?format=txt")
    assert txt_res.status_code == 200
    assert "Kingdom of Cambodia" in txt_res.text

    docx_res = c.get(f"/api/ocr/{last_doc_id}/download?format=docx")
    assert docx_res.status_code == 200
    assert zipfile.is_zipfile(io.BytesIO(docx_res.content))

    md_res = c.get(f"/api/ocr/{last_doc_id}/download?format=md")
    assert md_res.status_code == 200
    assert "# Praach-OCR Extracted Text" in md_res.text

    # Chat isolation & unconfigured LLM
    other = c.post("/api/conversations").json()["id"]
    body = {"conversation_id": other, "document_id": last_doc_id, "message": "hi"}
    assert c.post("/api/chat/message", json=body).status_code == 404
    assert c.post("/api/chat/message", json={**body, "conversation_id": cid}).status_code == 503


def test_lang_mode_enhance_and_pdf_upload():
    cid = c.post("/api/conversations").json()["id"]

    # Explicit lang_mode=khmer
    res_kh = send(IMG_DIR / "kh.png", cid, lang_mode="khmer", enhance="false")
    assert res_kh.status_code == 200
    assert res_kh.json()["language_mode"] == "khmer"
    assert cer(TRUTH["kh"], res_kh.json()["extracted_text"]) < 0.15

    # Invalid lang_mode rejected cleanly
    assert send(IMG_DIR / "en.png", cid, lang_mode="martian").status_code == 400

    # Enhance flag passed through cleanly
    res_enh = send(IMG_DIR / "en.png", cid, lang_mode="english", enhance="true")
    assert res_enh.status_code == 200
    assert res_enh.json()["enhance"] is True
    assert cer(TRUTH["en"], res_enh.json()["extracted_text"]) < 0.15

    # Multi-page PDF upload
    pdf_bytes = _make_pdf_bytes([IMG_DIR / "kh.png", IMG_DIR / "en.png"])
    res_pdf = c.post(
        "/api/ocr/extract",
        files={"file": ("multi.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        data={"conversation_id": cid, "lang_mode": "auto", "enhance": "false"},
    )
    assert res_pdf.status_code == 200
    pdf_json = res_pdf.json()
    assert pdf_json["is_pdf"] is True
    assert pdf_json["page_count"] == 2
    assert "ព្រះរាជាណាចក្រកម្ពុជា" in pdf_json["extracted_text"]
    assert "Invoice number 2045" in pdf_json["extracted_text"]

    # Stored PDF served back with application/pdf
    raw_res = c.get(f"/api/ocr/{pdf_json['document_id']}/image")
    assert raw_res.status_code == 200
    assert raw_res.headers["content-type"] == "application/pdf"


def test_invalid_and_corrupt_uploads():
    cid = c.post("/api/conversations").json()["id"]
    # Non-image source file
    assert send(__file__, cid).status_code == 415
    # Empty file
    assert c.post(
        "/api/ocr/extract",
        files={"file": ("empty.png", io.BytesIO(b""), "image/png")},
        data={"conversation_id": cid},
    ).status_code == 415
    # Corrupt PNG bytes
    assert c.post(
        "/api/ocr/extract",
        files={"file": ("bad.png", io.BytesIO(b"\x89PNG\r\n\x1a\ngarbage"), "image/png")},
        data={"conversation_id": cid},
    ).status_code == 415
    # Corrupt PDF bytes
    assert c.post(
        "/api/ocr/extract",
        files={"file": ("bad.pdf", io.BytesIO(b"%PDF-1.4\nnot-a-real-pdf"), "application/pdf")},
        data={"conversation_id": cid},
    ).status_code == 415


def test_long_text_api_response_integrity(monkeypatch):
    cid = c.post("/api/conversations").json()["id"]
    long_text = "\n".join(f"Line {i:03d}: ព្រះរាជាណាចក្រកម្ពុជា Kingdom of Cambodia" for i in range(120))
    assert len(long_text) > 4096

    monkeypatch.setattr(
        main.ocr,
        "extract",
        lambda *a, **kw: {
            "extracted_text": long_text,
            "text": long_text,
            "detected_languages": ["english", "khmer"],
            "language_mode": "mixed",
            "page_count": 3,
            "confidence": 0.96,
            "processing_time": 0.42,
            "processing_ms": 420,
            "warnings": [],
        },
    )
    res = send(IMG_DIR / "mix.png", cid)
    assert res.status_code == 200
    body = res.json()
    assert body["extracted_text"] == long_text
    assert body["page_count"] == 3
    assert body["processing_ms"] == 420


def test_telegram_webhook_security_and_dispatch(monkeypatch):
    import asyncio
    import types

    dispatched = []

    async def fake_process_async(update):
        dispatched.append(update)

    fake_bot = types.SimpleNamespace(process_async=fake_process_async)
    monkeypatch.setattr(main, "_get_bot_module", lambda: fake_bot)

    # /health stays 200 OK without triggering model loads
    assert c.get("/health").status_code == 200

    # With secret configured: missing or wrong token -> 403
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "s3cr3t-token")
    update = {"update_id": 1, "message": {"chat": {"id": 1, "type": "private"}, "from": {"id": 1}, "text": "/start"}}

    r_missing = c.post("/telegram/webhook", json=update)
    assert r_missing.status_code == 403
    assert dispatched == []

    r_wrong = c.post(
        "/telegram/webhook",
        json=update,
        headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
    )
    assert r_wrong.status_code == 403
    assert dispatched == []

    # Valid secret -> 200 OK {"ok": true} and update dispatched
    r_ok = c.post(
        "/telegram/webhook",
        json=update,
        headers={"X-Telegram-Bot-Api-Secret-Token": "s3cr3t-token"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json() == {"ok": True}
    assert dispatched == [update]

    # Callback query without secret env var set -> accepted
    monkeypatch.delenv("TELEGRAM_WEBHOOK_SECRET", raising=False)
    cb_update = {"update_id": 2, "callback_query": {"id": "cb1", "data": "cfg:open"}}
    r_cb = c.post("/telegram/webhook", json=cb_update)
    assert r_cb.status_code == 200
    assert r_cb.json() == {"ok": True}
    assert dispatched[-1] == cb_update

    # register_telegram_webhook sends expected URL, secret_token, and drop_pending_updates=False
    sent_requests = []

    class FakeResp:
        def json(self):
            return {"ok": True}

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            sent_requests.append((url, json))
            return FakeResp()

    monkeypatch.setattr(main.httpx, "AsyncClient", FakeClient)
    ok = asyncio.run(
        main.register_telegram_webhook("https://example.onrender.com/", "dummy-tok", secret_token="sec")
    )
    assert ok is True
    assert sent_requests == [
        (
            "https://api.telegram.org/botdummy-tok/setWebhook",
            {
                "url": "https://example.onrender.com/telegram/webhook",
                "drop_pending_updates": False,
                "allowed_updates": ["message", "callback_query"],
                "secret_token": "sec",
            },
        )
    ]
