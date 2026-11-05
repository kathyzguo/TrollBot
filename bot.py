"""Chat with the fine-tuned model. Replies are sampled, validated, and any attachment token the
model chose to emit (<image>, <video>, ...) is resolved to a real file they sent before.

  python chat.py --model models/them_v2 --data ~/Documents/CS_Projects/TrollBot/data/processed --verbose

You type as "me". Type <image> (etc.) in a message to simulate sending an attachment.
Commands: /reset, /quit
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # must be set before importing tensorflow

import argparse
import json
import random
import re

import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForCausalLM

from validator import ReplyValidator, build_allowlist, plain, ATT

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/respond_v2")
ap.add_argument("--data", default="~/CS_ProjectsWSL/Personal_Projects/TrollBot/data/processed")
ap.add_argument("--base", default="distilgpt2", help="pretrained validator model")
ap.add_argument("--n", type=int, default=12, help="candidates per round (split across the 3 length tags)")
ap.add_argument("--retries", type=int, default=3)
ap.add_argument("--temperature", type=float, default=0.9)
ap.add_argument("--top-p", type=float, default=0.92)
ap.add_argument("--max-new-tokens", type=int, default=48)
ap.add_argument("--min-logprob", type=float, default=-7.0)
ap.add_argument("--min-word-ok", type=float, default=0.8)
ap.add_argument("--select", choices=["random", "best"], default="random")
ap.add_argument("--verbose", action="store_true")
args = ap.parse_args()
data = os.path.expanduser(args.data)

cfg = json.load(open(os.path.join(data, "config.json")))
library = json.load(open(os.path.join(data, "attachments.json")))
tok = AutoTokenizer.from_pretrained(args.model)
model = TFAutoModelForCausalLM.from_pretrained(args.model)
validator = ReplyValidator(build_allowlist(data, tok), args.base, args.min_logprob, args.min_word_ok)
STOP = {cfg["eos_id"], cfg["pad_id"], tok.convert_tokens_to_ids("<me>"), tok.convert_tokens_to_ids("<them>")}


def build_prompt(history, len_tag):
    """identical to prepare_dataset.py: recent turns, then '<them><len_tag>'"""
    ctx = "".join(f"<{w}>{t}\n" for w, t in history[-cfg["context_turns"]:])
    head = tok(f"<them>{len_tag}", add_special_tokens=False).input_ids
    ctx_ids = tok(ctx, add_special_tokens=False).input_ids
    room = cfg["max_len"] - len(head) - args.max_new_tokens
    return ctx_ids[-room:] + head


def sample(history):
    """The length tag is part of the prompt in training, so sample across all of them."""
    per_tag = max(1, args.n // len(cfg["len_tags"]))
    texts = []
    for tag in cfg["len_tags"]:
        prompt = build_prompt(history, tag)
        out = model.generate(
            tf.constant([prompt]),
            attention_mask=tf.ones((1, len(prompt)), tf.int32),
            do_sample=True, top_p=args.top_p, temperature=args.temperature,
            num_return_sequences=per_tag, max_new_tokens=args.max_new_tokens,
            pad_token_id=cfg["pad_id"], eos_token_id=cfg["eos_id"],
        )
        for seq in out.numpy():
            new = list(seq[len(prompt):])
            cut = next((i for i, t in enumerate(new) if t in STOP), len(new))
            text = re.sub(r"<len_\w+>|<me>|<them>", "", tok.decode(new[:cut])).strip()
            texts.append(text)
    return texts


def respond(history):
    best_invalid = None
    for _ in range(args.retries):
        valid = []
        for text in sample(history):
            res = validator.validate(history, text)
            if args.verbose:
                print(f"   [{'ok ' if res.ok else 'bad'}] {res.score:6.2f}  {text!r}  {', '.join(res.reasons)}")
            if res.ok:
                valid.append((res.score, text))
            elif text and (best_invalid is None or res.score > best_invalid[0]):
                best_invalid = (res.score, text)
        if valid:
            pick = max(valid) if args.select == "best" else random.choice(valid)
            return pick[1], True
    return (best_invalid[1] if best_invalid else "..."), False


def show(reply):
    for bubble in reply.split("\n"):            # bursts were joined with \n in training
        text = plain(bubble)
        if text:
            print(f"them> {text}")
        for token in re.findall(r"<(?:image|video|audio|file|sticker)>", bubble):
            pool = library.get(token, [])
            where = random.choice(pool) if pool else "(no matching file found on disk)"
            print(f"them> [sends {token.strip('<>')}] {where}")


history = []
print("Type as 'me'. /reset clears context, /quit exits.")
while True:
    msg = input("me> ").strip()
    if msg == "/quit":
        break
    if msg == "/reset":
        history = []
        continue
    if not msg:
        continue
    history.append(("me", msg))
    reply, valid = respond(history)
    history.append(("them", reply))
    show(reply)
    if not valid:
        print("      (no candidate passed validation; showing the best-scoring one)")