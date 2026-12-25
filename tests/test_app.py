import os, sys, tempfile
os.environ["DB_PATH"] = tempfile.mktemp(); os.environ.pop("LLM_MODEL", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from fastapi.testclient import TestClient
from jiwer import cer
import main
c = TestClient(main.app)

def send(path, cid): return c.post("/api/ocr/extract", files={"file": ("a.png", open(path, "rb"))}, data={"conversation_id": cid})

def test_flow():
    cid = c.post("/api/conversations").json()["id"]
    truth = {"kh": "ព្រះរាជាណាចក្រកម្ពុជា\nជាតិ សាសនា ព្រះមហាក្សត្រ", "en": "Invoice number 2045\nTotal due: $125.50 on 12/03/2026",
             "mix": "ព្រះរាជាណាចក្រកម្ពុជា\nKingdom of Cambodia 2026"}
    for name, text in truth.items():
        r = send(os.path.join(os.path.dirname(__file__), "img", name + ".png"), cid).json()
        print(name, "CER", round(cer(text, r["extracted_text"]), 3), repr(r["extracted_text"]), r["processing_time"])
        assert cer(text, r["extracted_text"]) < 0.15
    other = c.post("/api/conversations").json()["id"]
    body = {"conversation_id": other, "document_id": r["document_id"], "message": "hi"}
    assert c.post("/api/chat/message", json=body).status_code == 404
    assert c.post("/api/chat/message", json={**body, "conversation_id": cid}).status_code == 503
    assert send(__file__, cid).status_code == 415
