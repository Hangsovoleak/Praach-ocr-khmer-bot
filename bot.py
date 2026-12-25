"""Praach-OCR Telegram bot (long polling). Reuses main.py for OCR, storage and chat."""
import io, os, time, httpx
from types import SimpleNamespace
os.environ.setdefault("DB_PATH", "telegram.db")  # kept apart from the web app's data
import main
from fastapi import HTTPException

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
ALLOWED = {x.strip() for x in os.getenv("ALLOWED_USERS", "").split(",") if x.strip()}
main.q("CREATE TABLE IF NOT EXISTS tg(chat INTEGER PRIMARY KEY, conv TEXT)")

def api(method, **data):
    r = httpx.post(f"https://api.telegram.org/bot{TOKEN}/{method}", json=data, timeout=70).json()
    if not r["ok"]: raise RuntimeError(r.get("description"))
    return r["result"]

def download(file_id):
    path = api("getFile", file_id=file_id)["file_path"]
    r = httpx.get(f"https://api.telegram.org/file/bot{TOKEN}/{path}", timeout=70)
    r.raise_for_status(); return r.content

def send(chat, text):
    while text:  # Telegram limit is 4096; 2000 characters is safe for any script
        api("sendMessage", chat_id=chat, text=text[:2000]); text = text[2000:]

def forget(chat):
    for row in main.q("SELECT conv FROM tg WHERE chat=?", chat):
        main.q("DELETE FROM conv WHERE id=?", row["conv"])
    main.q("DELETE FROM tg WHERE chat=?", chat)

def conversation(chat):
    rows = main.q("SELECT conv FROM tg JOIN conv ON conv.id=tg.conv WHERE chat=?", chat)
    if rows: return rows[0]["conv"]
    cid = main.new_conv()["id"]
    main.q("INSERT OR REPLACE INTO tg VALUES(?,?)", chat, cid)
    return cid

def handle(m):
    chat, user, text = m["chat"]["id"], str(m["from"]["id"]), m.get("text", "")
    if m["chat"]["type"] != "private": return
    if user not in ALLOWED and "*" not in ALLOWED:
        return send(chat, f"Private bot. Your Telegram ID is {user}. Ask the owner to add it.")
    if text.startswith(("/start", "/help")):
        return send(chat, "សួស្តី! ផ្ញើរូបភាពមក ខ្ញុំនឹងអានអក្សរ។\nSend an image (as a File for best quality), then ask about it.\n/delete removes your data.")
    if text.startswith(("/delete", "/new")):
        forget(chat); return send(chat, "បានលុប Deleted.")
    doc = m.get("document")
    file = m["photo"][-1] if "photo" in m else doc if doc and doc.get("mime_type", "").startswith("image/") else None
    if file:
        if file.get("file_size", 0) > main.MAX: return send(chat, "Image is over 10 MB.")
        send(chat, "កំពុងអាន Reading…")
        upload = SimpleNamespace(file=io.BytesIO(download(file["file_id"])), filename="telegram")
        result = main.upload(upload, conversation(chat))
        send(chat, result["extracted_text"] or "រកមិនឃើញអក្សរ No text found.")
        text = m.get("caption", "")
        if not text: return
    if not text: return send(chat, "Send an image or a text question.")
    cid = conversation(chat)
    docs = main.q("SELECT id FROM doc WHERE conv=? ORDER BY rowid DESC LIMIT 1", cid)
    if not docs: return send(chat, "សូមផ្ញើរូបភាពជាមុន Send an image first.")
    send(chat, main.chat(main.Msg(conversation_id=cid, document_id=docs[0]["id"], message=text[:4000]))["answer"])

def process(update):
    m = update.get("message")
    if not m: return
    try: handle(m)
    except HTTPException as e: send(m["chat"]["id"], e.detail)
    except Exception as e:  # print the type only: error text can contain the token
        print("error:", type(e).__name__); send(m["chat"]["id"], "Something went wrong. Please try again.")

def run():
    if not TOKEN: raise SystemExit("Set TELEGRAM_BOT_TOKEN")
    offset = 0; print("Praach-OCR bot is running")
    while True:
        try:
            for u in api("getUpdates", offset=offset, timeout=50):
                offset = u["update_id"] + 1; process(u)
        except Exception as e:
            print("connection error:", type(e).__name__); time.sleep(5)

if __name__ == "__main__": run()
