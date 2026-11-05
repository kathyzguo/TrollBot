"""Second layer: a pre-existing pretrained LM plus sanity checks on each generated reply.

For a reply that has text, it must pass:
  1. word validity: most words are real English (system wordlist) or words THEY actually use
  2. fluency: mean log-prob of the reply given the conversation under the pretrained,
     un-fine-tuned base model must beat `min_logprob`
  3. not a copy of your last message, not degenerate repetition, not too long
Attachment-only replies (e.g. "<image>") skip text checks and are valid.
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # must be set before importing tensorflow

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForCausalLM

ATT = re.compile(r"<(?:image|video|audio|file|sticker)>")
SPECIAL = re.compile(r"<(?:me|them|url|mention|image|video|audio|file|sticker|len_\w+|pad|eos)>")
WORD = re.compile(r"[a-z']+")
ATTACH_ONLY_SCORE = -4.0   # neutral score so attachment-only replies rank fairly under --select best

def plain(text):
    """strip special tokens -> the human-readable text"""
    return re.sub(r"\s+", " ", SPECIAL.sub(" ", text)).strip()

def build_allowlist(data_dir, tok, min_count=2, wordlist="/usr/share/dict/words"):
    """English wordlist (macOS/Linux have one) + words they use at least `min_count` times,
    so their slang passes but one-off typos / generator noise don't."""
    z = np.load(os.path.join(os.path.expanduser(data_dir), "train.npz"))
    counts, seen = Counter(), set()
    for row, lab in zip(z["input_ids"], z["labels"]):
        reply = tuple(row[lab != -100])
        if reply in seen:                      # train set contains oversampled duplicates
            continue
        seen.add(reply)
        counts.update(WORD.findall(plain(tok.decode(list(reply))).lower()))
    allow = {w for w, n in counts.items() if n >= min_count}
    if os.path.exists(wordlist):
        with open(wordlist, errors="ignore") as f:
            allow |= {w.strip().lower() for w in f}
    else:
        print(f"note: {wordlist} not found; allow-list is only words they use >= {min_count} times")
    return allow

@dataclass
class Validation:
    ok: bool
    score: float
    reasons: list = field(default_factory=list)

class ReplyValidator:
    def __init__(self, allow, base="distilgpt2", min_logprob=-7.0, min_word_ok=0.8, max_chars=400):
        self.allow, self.min_logprob = allow, min_logprob
        self.min_word_ok, self.max_chars = min_word_ok, max_chars
        self.tok = AutoTokenizer.from_pretrained(base)
        self.lm = TFAutoModelForCausalLM.from_pretrained(base, use_safetensors=False)  # pretrained, never fine-tuned

    def fluency(self, history, reply_text):
        prompt = "".join(f"{'Me' if w == 'me' else 'Them'}: {plain(t)}\n" for w, t in history[-6:]) + "Them:"
        p_ids = self.tok.encode(prompt)[-200:]
        r_ids = self.tok.encode(" " + reply_text)
        ids = tf.constant([p_ids + r_ids])
        logp = tf.nn.log_softmax(self.lm(ids).logits[0][:-1], axis=-1)
        token_lp = tf.gather(logp, ids[0, 1:], batch_dims=1)
        return float(tf.reduce_mean(token_lp[len(p_ids) - 1:]))

    def validate(self, history, reply):
        text = plain(reply)
        has_att = bool(ATT.search(reply))
        if not text:
            return Validation(has_att, ATTACH_ONLY_SCORE if has_att else float("-inf"),
                              [] if has_att else ["empty"])
        reasons = []
        if len(text) > self.max_chars:
            reasons.append("too long")
        words = WORD.findall(text.lower())
        if words:
            valid = sum(w in self.allow for w in words) / len(words)
            if valid < self.min_word_ok:
                reasons.append(f"non-words ({valid:.0%} valid)")
            if len(words) >= 6 and len(set(words)) / len(words) < 0.4:
                reasons.append("repetitive")
        if history and len(text) > 12 and text.lower() == plain(history[-1][1]).lower():
            reasons.append("copies last message")
        score = self.fluency(history, text)
        if score < self.min_logprob:
            reasons.append(f"low fluency ({score:.2f})")
        return Validation(not reasons, score, reasons)