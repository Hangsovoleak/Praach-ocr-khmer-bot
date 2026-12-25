import os, sys, tempfile
os.environ["DB_PATH"] = tempfile.mktemp(); os.environ.pop("LLM_MODEL", None)
here = os.path.dirname(__file__); sys.path.insert(0, os.path.dirname(here))
import bot

def test_bot(monkeypatch):
    out = []
    monkeypatch.setattr(bot, "send", lambda chat, text: out.append(text))
    monkeypatch.setattr(bot, "download", lambda f: open(os.path.join(here, "img", "en.png"), "rb").read())
    monkeypatch.setattr(bot, "ALLOWED", {"1"})
    msg = lambda user=1, **k: bot.process({"message": {"chat": {"id": user, "type": "private"}, "from": {"id": user}, **k}})
    msg(user=2, text="hi"); assert "Private bot" in out[-1]
    msg(text="hi"); assert "Send an image first" in out[-1]
    msg(photo=[{"file_id": "x"}]); assert "Invoice" in out[-1]
    msg(text="summarize"); assert "not configured" in out[-1]
    msg(text="/delete"); msg(text="hi"); assert "Send an image first" in out[-1]
