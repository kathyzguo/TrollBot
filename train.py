"""Fine-tune distilgpt2 (TensorFlow) on the npz files written by prepare_dataset.py.

  python train.py --data ~/Documents/CS_Projects/TrollBot/data/processed --out models/them_v2
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # must be set before importing tensorflow

import argparse
import json
import math
import numpy as np
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="~/CS_ProjectsWSL/Personal_Projects/TrollBot/data/processed")
ap.add_argument("--base", default="distilgpt2")
ap.add_argument("--out", default="models/respond_v2")
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)   # a bit higher: the new special-token embeddings start random
args = ap.parse_args()
data = os.path.expanduser(args.data)

cfg = json.load(open(os.path.join(data, "config.json")))
tok = AutoTokenizer.from_pretrained(os.path.join(data, "tokenizer"))
model = TFAutoModelForCausalLM.from_pretrained(args.base, use_safetensors=False)
model.resize_token_embeddings(len(tok))             # room for <me>, <them>, <image>, <len_*> ...
model.config.pad_token_id = cfg["pad_id"]
model.config.eos_token_id = cfg["eos_id"]

def load(name):
    z = np.load(os.path.join(data, f"{name}.npz"))
    return z["input_ids"], z["attention_mask"], z["labels"]

def make_ds(arrays, shuffle):
    ds = tf.data.Dataset.from_tensor_slices(arrays)
    if shuffle:
        ds = ds.shuffle(len(arrays[0]))
    return ds.batch(args.batch).prefetch(tf.data.AUTOTUNE)

train_arrays, val_arrays = load("train"), load("val")
train_ds, val_ds = make_ds(train_arrays, True), make_ds(val_arrays, False)
print(f"{len(train_arrays[0])} train / {len(val_arrays[0])} val examples")

steps = math.ceil(len(train_arrays[0]) / args.batch) * args.epochs
lr = tf.keras.optimizers.schedules.PolynomialDecay(args.lr, steps, end_learning_rate=0.0)
opt = tf.keras.optimizers.Adam(learning_rate=lr)
xent = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")

def compute_loss(ids, mask, labels, training):
    logits = model(ids, attention_mask=mask, training=training).logits[:, :-1, :]
    tgt = labels[:, 1:]
    m = tf.cast(tgt != -100, tf.float32)                 # only their reply tokens (text + attachments)
    per_tok = xent(tf.maximum(tgt, 0), logits)
    return tf.reduce_sum(per_tok * m) / tf.maximum(tf.reduce_sum(m), 1.0)

@tf.function
def train_step(ids, mask, labels):
    with tf.GradientTape() as tape:
        loss = compute_loss(ids, mask, labels, True)
    grads = tape.gradient(loss, model.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, 1.0)
    opt.apply_gradients(zip(grads, model.trainable_variables))
    return loss

best = float("inf")
for epoch in range(1, args.epochs + 1):
    running, n = 0.0, 0
    for ids, mask, labels in train_ds:
        running += float(train_step(ids, mask, labels))
        n += 1
        if n % 50 == 0:
            print(f"  epoch {epoch} step {n} loss {running / n:.3f}")
    val_losses = [float(compute_loss(i, m, l, False)) for i, m, l in val_ds]
    val = sum(val_losses) / len(val_losses)
    print(f"epoch {epoch}: train {running / n:.3f} | val {val:.3f} (ppl {math.exp(val):.1f})")
    if val < best:                                       # small data overfits fast: keep the best epoch
        best = val
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print(f"  saved to {args.out}")