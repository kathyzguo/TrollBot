import sqlite3, shutil, os, csv
from datetime import datetime, timezone

PERSON = "REMOVED"   # digits of their phone number (no +1/dashes), or their email
OUT = "."

SRC = os.path.expanduser("~/Desktop/chat.db")
ATT_DIR = os.path.join(OUT, "attachments")
os.makedirs(ATT_DIR, exist_ok=True)

# Work on a copy so we never touch (or lock) the live database
db_copy = os.path.join(OUT, "iMsgCOMP.db")
shutil.copy2(SRC, db_copy)
for ext in ("-wal", "-shm"):
    if os.path.exists(SRC + ext):
        shutil.copy2(SRC + ext, db_copy + ext)

con = sqlite3.connect(db_copy)

# 1. Find the person's handle(s). They can have several (phone + email, iMessage + SMS).
handles = [r[0] for r in con.execute(
    "SELECT ROWID FROM handle WHERE id LIKE ?", (f"%{PERSON}%",))]
print("handle ids:", handles)
assert handles, "No handle matched. Check PERSON."

# 2. Find 1:1 chats with them (exactly one participant, and it's them)
ph = ",".join("?" * len(handles))
chats = [r[0] for r in con.execute(f"""
    SELECT chat_id FROM chat_handle_join
    GROUP BY chat_id
    HAVING COUNT(*) = 1 AND MAX(handle_id) IN ({ph})
""", handles)]
print("chat ids:", chats)
assert chats, "No 1:1 chat found."

# Newer macOS often leaves message.text NULL and stores text in attributedBody
def decode_body(blob):
    if not blob:
        return None
    b = bytes(blob)
    i = b.find(b"NSString")
    if i == -1:
        return None
    b = b[i + len(b"NSString") + 5:]
    if not b:
        return None
    if b[0] == 0x81:
        n, start = int.from_bytes(b[1:3], "little"), 3
    else:
        n, start = b[0], 1
    return b[start:start + n].decode("utf-8", "ignore")

# 3. Messages
cp = ",".join("?" * len(chats))
msgs = con.execute(f"""
    SELECT m.ROWID, m.date, m.is_from_me, m.text, m.attributedBody,
           m.associated_message_type
    FROM message m
    JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
    WHERE cmj.chat_id IN ({cp})
      AND (m.balloon_bundle_id IS NULL
           OR m.balloon_bundle_id NOT LIKE '%gamepigeon%')
    ORDER BY m.date
""", chats).fetchall()

# 4. Attachments per message
att_q = """
    SELECT a.filename, a.transfer_name, a.mime_type
    FROM attachment a
    JOIN message_attachment_join maj ON maj.attachment_id = a.ROWID
    WHERE maj.message_id = ?
"""

copied = missing = failed = 0
with open(os.path.join(OUT, "messages.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["message_id", "sent", "is_from_me", "text", "reaction_type", "attachments"])
    for mid, date, from_me, text, body, assoc in msgs:
        ts = datetime.fromtimestamp(date / 1e9 + 978307200, tz=timezone.utc).astimezone()
        text = text or decode_body(body) or ""
        saved = []
        for path, name, mime in con.execute(att_q, (mid,)):
            if not path:
                continue
            src = os.path.expanduser(path)
            if src.endswith(".pluginPayloadAttachment"):
                continue
            if not os.path.exists(src):
                missing += 1
                continue
            fname = f"{mid}_{name or os.path.basename(src)}"
            try:
                shutil.copy2(src, os.path.join(ATT_DIR, fname))
            except OSError as e:
                print(f"skipped {src}: {e}")
                failed += 1
                continue
            saved.append(fname)
            copied += 1
        w.writerow([mid, ts.isoformat(), from_me, text.replace("\ufffc", ""), assoc, ";".join(saved)])

con.close()
print(f"{len(msgs)} messages, {copied} attachments copied, {missing} missing on disk")