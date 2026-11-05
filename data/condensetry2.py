import os, re, json, glob
import numpy as np
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer

# ---------- config ----------
BASE = os.path.expanduser("~/Documents/CS_Projects/TrollBot/data")
IMSG_CSV = os.path.join(BASE, "messages.csv")
DISCORD_GLOB = os.path.join(BASE, "discord.json")   # DiscordChatExport JSON file(s)
DISCORD_THEM = "REMOVED"    # their author "name" or "nickname" in the Discord export
# folders searched (by file name) for the downloaded attachment files -- adjust to your layout
ATT_DIRS = [os.path.join(BASE, "attachments"), os.path.join(BASE, "discord")]
OUT_DIR = os.path.join(BASE, "processed")
MAX_LEN, K, GAP, VAL_FRAC = 256, 6, 300, 0.1
ATT_OVERSAMPLE = 3   # copies of TRAIN examples whose reply has an attachment (1 = off); val is untouched
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- attachment types ----------
ATT_TOKENS = ["<image>", "<video>", "<audio>", "<file>", "<sticker>"]
EXT = {
    "<image>": {".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".heif", ".bmp", ".tiff"},
    "<video>": {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"},
    "<audio>": {".mp3", ".m4a", ".wav", ".ogg", ".caf", ".aac", ".opus"},
}

SWAP_ROLES = True   # True: model learns to reply as YOU; False: as the other person

def who_of(is_me):
    return ("them" if is_me else "me") if SWAP_ROLES else ("me" if is_me else "them")

def att_token(name):
    if name == "sticker":
        return "<sticker>"
    ext = Path(name or "").suffix.lower()
    for token, exts in EXT.items():
        if ext in exts:
            return token
    return "<file>"

FILE_INDEX = {}   # basename -> full path, for every downloaded attachment on disk
for d in ATT_DIRS:
    for p in glob.glob(os.path.join(d, "**", "*"), recursive=True):
        if os.path.isfile(p):
            FILE_INDEX.setdefault(os.path.basename(p), p)

LIBRARY = []      # real attachment files THEY sent: {"token": "<image>", "path": "..."}

def locate(raw, base_dir=None):
    raw = os.path.expanduser((raw or "").strip())
    if not raw:
        return None
    for cand in (raw, os.path.join(base_dir or "", raw)):
        if os.path.isfile(cand):
            return cand
    return FILE_INDEX.get(os.path.basename(raw))

def add_attachments(text, atts, who, base_dir=None):
    """atts: [(name_used_for_type, path_or_url)]. Appends one typed token per attachment
    AFTER the text (so a message can be text only, attachment only, or both)."""
    tokens = []
    for name, raw in atts:
        token = att_token(name)
        tokens.append(token)
        if who == "them":
            path = locate(raw, base_dir)
            if path:
                LIBRARY.append({"token": token, "path": os.path.abspath(path)})
    return " ".join(([text] if text else []) + tokens)

def parse_paths(s):
    """iMessage CSV 'attachments' cell -> list of paths. Adjust if your separator differs."""
    s = s.strip()
    if s.startswith("["):
        try:
            return [str(x) for x in json.loads(s)]
        except ValueError:
            pass
    return [p for p in re.split(r"\s*[;|]\s*|\n", s) if p]

# ---------- cleaning ----------
URL = re.compile(r"https?://\S+")
MENTION = re.compile(r"<@[!&]?\d+>")

def clean(t):
    t = URL.sub("<url>", (t or "").replace("\ufffc", ""))
    return MENTION.sub("<mention>", t).strip()

# ---------- loaders: each returns [(timestamp, "me"/"them", text)] ----------
def load_imessage():
    df = pd.read_csv(IMSG_CSV)
    df = df[df.reaction_type == 0]
    out = []
    for r in df.itertuples():
        who = who_of(bool(r.is_from_me))
        text = clean(r.text if isinstance(r.text, str) else "")
        raws = parse_paths(r.attachments) if isinstance(r.attachments, str) else []
        text = add_attachments(text, [(p, p) for p in raws], who)
        if text:
            out.append((pd.to_datetime(r.sent, utc=True), who, text))
    return out

def load_discord():
    out = []
    for path in glob.glob(DISCORD_GLOB):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        base_dir = os.path.dirname(path)
        for m in data["messages"]:
            if m.get("type") not in ("Default", "Reply"):
                continue
            a = m["author"]
            if a.get("isBot"):
                continue
            who = who_of(DISCORD_THEM not in (a.get("name"), a.get("nickname")))
            atts = [(x.get("fileName") or x.get("url"), x.get("url")) for x in m.get("attachments", [])]
            atts += [("sticker", None) for _ in m.get("stickers", [])]
            text = add_attachments(clean(m.get("content")), atts, who, base_dir)
            if text:
                out.append((pd.to_datetime(m["timestamp"], utc=True), who, text))
    return out

# ---------- tokenizer ----------
tok = AutoTokenizer.from_pretrained("distilgpt2")
LEN_TAGS = ["<len_short>", "<len_med>", "<len_long>"]
tok.add_special_tokens({
    "additional_special_tokens": ["<me>", "<them>", "<url>", "<mention>"] + ATT_TOKENS + LEN_TAGS,
    "pad_token": "<pad>", "eos_token": "<eos>",
})

def len_tag(n):  # tune to your data's token-length distribution
    return LEN_TAGS[0] if n <= 8 else LEN_TAGS[1] if n <= 25 else LEN_TAGS[2]

# ---------- turns -> windows -> padded arrays ----------
def build_examples(msgs):
    msgs.sort(key=lambda x: x[0])
    turns = []
    for t, who, text in msgs:   # merge bursts from the same sender
        if turns and turns[-1]["who"] == who and (t - turns[-1]["end"]).total_seconds() < GAP:
            turns[-1]["text"] += "\n" + text
            turns[-1]["end"] = t
        else:
            turns.append(dict(who=who, text=text, end=t))

    exs = []
    for i, t in enumerate(turns):
        if t["who"] != "them" or i == 0:
            continue
        ctx = "".join(f"<{u['who']}>{u['text']}\n" for u in turns[max(0, i - K):i])
        tgt_ids = tok(t["text"] + tok.eos_token, add_special_tokens=False).input_ids
        head = tok(f"<them>{len_tag(len(tgt_ids))}", add_special_tokens=False).input_ids
        ctx_ids = tok(ctx, add_special_tokens=False).input_ids

        room = MAX_LEN - len(head) - len(tgt_ids)
        if room <= 0:
            continue
        prompt = ctx_ids[-room:] + head          # truncate context from the left
        ids = prompt + tgt_ids
        labels = [-100] * len(prompt) + tgt_ids  # loss only on their reply (text AND attachment tokens)
        pad = MAX_LEN - len(ids)
        has_att = any(a in t["text"] for a in ATT_TOKENS)
        exs.append((
            ids + [tok.pad_token_id] * pad,
            [1] * len(ids) + [0] * pad,
            labels + [-100] * pad,
            has_att,
        ))
    cut = int(len(exs) * (1 - VAL_FRAC))         # chronological split, THEN oversample (no val leakage)
    train = [e for e in exs[:cut] for _ in range(ATT_OVERSAMPLE if e[3] else 1)]
    return train, exs[cut:]

sources = {"imessage": load_imessage(), "discord": load_discord()}
train, val = [], []
for name, msgs in sources.items():
    tr, va = build_examples(msgs)
    n_att = sum(e[3] for e in tr)
    print(f"{name}: {len(msgs)} messages -> {len(tr)} train ({n_att} with attachment replies, incl. oversampling), {len(va)} val")
    train += tr
    val += va

rng = np.random.default_rng(0)
rng.shuffle(train)

def save(name, exs):
    ids, mask, labels = (np.array(x, dtype=np.int32) for x in zip(*[e[:3] for e in exs]))
    np.savez_compressed(os.path.join(OUT_DIR, f"{name}.npz"),
                        input_ids=ids, attention_mask=mask, labels=labels)

save("train", train)
save("val", val)
tok.save_pretrained(os.path.join(OUT_DIR, "tokenizer"))

# real files they sent, grouped by type, for the chat script to "send"
library = {}
for item in LIBRARY:
    library.setdefault(item["token"], set()).add(item["path"])
library = {k: sorted(v) for k, v in library.items()}
with open(os.path.join(OUT_DIR, "attachments.json"), "w") as f:
    json.dump(library, f, indent=2)
print("attachment library (files found on disk):", {k: len(v) for k, v in library.items()})

with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
    json.dump(dict(max_len=MAX_LEN, context_turns=K, burst_gap_s=GAP,
                   vocab_size=len(tok), pad_id=tok.pad_token_id,
                   eos_id=tok.eos_token_id, len_tags=LEN_TAGS, att_tokens=ATT_TOKENS), f, indent=2)
print("saved to", OUT_DIR)