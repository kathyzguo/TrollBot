import common  # noqa: F401  (keep first)
import argparse
import csv
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from common import (ME, THEM, BUBBLE_SEP, SESSION_GAP_SECONDS, TURN_MERGE_GAP_SECONDS)

IMG = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".heif", ".bmp", ".tiff"}
VID = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
AUD = {".mp3", ".m4a", ".wav", ".ogg", ".caf", ".aac", ".opus"}
APPLE_EPOCH = 978307200  # 2001-01-01 in unix seconds

def attachment_token(name="", mime=""):
    ext = Path(name or "").suffix.lower()
    mime = (mime or "").lower()
    if ext in IMG or mime.startswith("image/"):
        return "[image]"
    if ext in VID or mime.startswith("video/"):
        return "[video]"
    if ext in AUD or mime.startswith("audio/"):
        return "[audio]"
    return "[file]"

def clean(text):
    text = re.sub(r"https?://\S+", "[link]", text or "")
    return re.sub(r"\s+", " ", text).strip()

def parse_iso(s):
    s = re.sub(r"\.\d+", "", s.replace("Z", "+00:00"))
    return datetime.fromisoformat(s).timestamp()

def apple_to_unix(d):
    d = float(d)
    return (d / 1e9 if abs(d) > 1e12 else d) + APPLE_EPOCH

# ---------------------------------------------------------------- Discord
def load_discord(path, me_ids):
    me = {x.lower() for x in me_ids}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for m in data.get("messages", []):
        if m.get("type") not in ("Default", "Reply"):
            continue
        a = m.get("author", {})
        ident = {str(a.get(k, "")).lower() for k in ("id", "name", "nickname")}
        speaker = ME if ident & me else THEM
        parts = []
        text = clean(m.get("content"))
        if text:
            parts.append(text)
        parts += [attachment_token(att.get("fileName", "")) for att in m.get("attachments", [])]
        parts += ["[sticker]" for _ in m.get("stickers", [])]
        if parts:
            out.append(dict(t=parse_iso(m["timestamp"]), speaker=speaker, text=" ".join(parts)))
    return out

# ---------------------------------------------------------------- iMessage
def decode_attributed_body(blob):
    """Newer macOS stores message text in a binary blob when `text` is NULL."""
    if not blob:
        return None
    try:
        s = blob.split(b"NSString")[1][5:]
        if s[0] == 0x81:
            length = int.from_bytes(s[1:3], "little")
            s = s[3:]
        else:
            length = s[0]
            s = s[1:]
        return s[:length].decode("utf-8", "ignore")
    except Exception:
        return None

def load_imessage_db(db_path, handle):
    con = sqlite3.connect(f"file:{Path(db_path).expanduser()}?mode=ro", uri=True)
    q = """
    SELECT m.date, m.is_from_me, m.text, m.attributedBody,
           GROUP_CONCAT(COALESCE(a.mime_type,'') || '|' || COALESCE(a.transfer_name,''), ';;')
    FROM message m
    JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
    JOIN chat_handle_join chj ON chj.chat_id = cmj.chat_id
    JOIN handle h ON h.ROWID = chj.handle_id
    LEFT JOIN message_attachment_join j ON j.message_id = m.ROWID
    LEFT JOIN attachment a ON a.ROWID = j.attachment_id
    WHERE h.id LIKE ? AND COALESCE(m.associated_message_type, 0) = 0
    GROUP BY m.ROWID
    ORDER BY m.date
    """
    out = []
    for date, from_me, text, body, atts in con.execute(q, (f"%{handle}%",)):
        text = text or decode_attributed_body(body) or ""
        text = clean(text.replace("\ufffc", ""))
        parts = [text] if text else []
        if atts:
            for item in atts.split(";;"):
                mime, _, name = item.partition("|")
                if mime or name:
                    parts.append(attachment_token(name, mime))
        if parts:
            out.append(dict(t=apple_to_unix(date), speaker=ME if from_me else THEM, text=" ".join(parts)))
    return out

def load_imessage_csv(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = row["date"]
            try:
                t = apple_to_unix(d)
            except ValueError:
                t = parse_iso(d)
            parts = [clean(row.get("text"))] if clean(row.get("text")) else []
            if row.get("attachment"):
                parts.append(attachment_token(row["attachment"]))
            if parts:
                speaker = ME if str(row["is_from_me"]).strip() in ("1", "true", "True") else THEM
                out.append(dict(t=t, speaker=speaker, text=" ".join(parts)))
    return out

# ---------------------------------------------------------------- sessions
def build_sessions(msgs):
    msgs.sort(key=lambda m: m["t"])
    turns = []
    for m in msgs:
        last = turns[-1] if turns else None
        if last and last["speaker"] == m["speaker"] and m["t"] - last["t_last"] <= TURN_MERGE_GAP_SECONDS:
            last["text"] += BUBBLE_SEP + m["text"]
            last["t_last"] = m["t"]
        else:
            turns.append(dict(speaker=m["speaker"], text=m["text"], t=m["t"], t_last=m["t"]))
    sessions, cur = [], []
    for t in turns:
        if cur and t["t"] - cur[-1]["t_last"] > SESSION_GAP_SECONDS:
            sessions.append(cur)
            cur = []
        cur.append(t)
    if cur:
        sessions.append(cur)
    return sessions

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discord", nargs="*", default=[], help="DiscordChatExport JSON file(s)")
    ap.add_argument("--discord-me", nargs="+", default=[], help="your Discord username/nickname/user id")
    ap.add_argument("--imessage-db", help="path to chat.db")
    ap.add_argument("--handle", help="the other person's phone/email as stored in iMessage (substring ok)")
    ap.add_argument("--imessage-csv", help="CSV export instead of chat.db")
    ap.add_argument("--out", default="data/sessions.jsonl")
    args = ap.parse_args()

    msgs = []
    for p in args.discord:
        msgs += load_discord(p, args.discord_me)
    if args.imessage_db:
        msgs += load_imessage_db(args.imessage_db, args.handle)
    if args.imessage_csv:
        msgs += load_imessage_csv(args.imessage_csv)

    sessions = [s for s in build_sessions(msgs) if len(s) >= 2]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in sessions:
            f.write(json.dumps([dict(speaker=t["speaker"], text=t["text"]) for t in s], ensure_ascii=False) + "\n")

    n_turns = sum(len(s) for s in sessions)
    n_them = sum(t["speaker"] == THEM for s in sessions for t in s)
    print(f"{len(msgs)} messages -> {len(sessions)} sessions, {n_turns} turns ({n_them} from them)")
    print(f"wrote {args.out}")

if __name__ == "__main__":
    main()