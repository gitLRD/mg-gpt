"""
data/prepare.py — Tokenise the corpus and create train/val splits.

Run this once before training:
    python data/prepare.py
    python data/prepare.py --out-dir data/v7_mgonly   # keep the old bins intact

Output (in --out-dir, default data/):
    train.bin  — token IDs as a memory-mapped numpy array
    val.bin    — same, validation split
    meta.json  — vocab size, split sizes and the held-out thread ids

The split is by *thread*, not by token position. Each forum thread appears in
two corpora (raw dialogue in corpus_pistonheads_qa, LLM case-study in
corpus_synth_qa) under the same filename stem, so both versions of a held-out
thread go to val together. Splitting by position put a synth-only tail in val
while its source threads sat in train as raw dialogue.
"""

import argparse
import glob
import hashlib
import json
import os
import random
import re

import numpy as np
import tiktoken

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Read from multiple corpus directories and concatenate. Mixing the
# forum-format Q&A (noisy, carries voice) with the synth Q&A (clean, factual)
# lets the model learn register from the former and specificity from the latter.
# Missing directories are silently skipped — if you only have one, that's fine.
CORPUS_DIRS = [
    "data/corpus_pistonheads_qa",  # reformatted as USER:/ASSISTANT: dialogue
    "data/corpus_synth_qa",        # LLM case-study synthesis (Phase 2)
]
# Extra sources that only ever go to train, never val: val stays byte-identical
# to the v7 runs, so numbers stay comparable. Skipped silently if absent.
EXTRA_TRAIN_DIRS = [
    "data/corpus_synth_qa_extra",   # second-pass Q&A from forum threads (synthesize_qa_extra.py)
    "data/corpus_wikipedia_mg",     # MG Wikipedia articles as prose (CC BY-SA 4.0, fetch_wikipedia_mg.py)
    "data/corpus_wikipedia_qa",     # grounded Q&A from those articles (synthesize_wiki_qa.py)
    "data/corpus_mech_qa",          # grounded Q&A from car-mechanics text (synthesize_mech_qa.py)
    "data/corpus_topic_qa",         # extra oil/brakes/electrical/body Q&A (synthesize_topic_qa.py)
]
VAL_FRACTION = 0.1            # ~10% of threads held out for validation
SHUFFLE_SEED = 1337

parser = argparse.ArgumentParser()
parser.add_argument("--out-dir", default="data", help="where to write train.bin/val.bin/meta.json")
parser.add_argument("--eot", action="store_true",
                    help="Train side only: put <|endoftext|> between documents and also write "
                         "train_mask.bin (1 = train on this token; USER turns are 0). val.bin is unchanged "
                         "so val loss stays comparable with v7.")
parser.add_argument("--skip-extra", nargs="*", default=[], help="extra train dirs to leave out (e.g. data/corpus_topic_qa to rebuild the v10 mix)")
args = parser.parse_args()
EXTRA_TRAIN_DIRS = [d for d in EXTRA_TRAIN_DIRS if d not in args.skip_extra]
OUTPUT_DIR = args.out_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Clean forum posts
# ---------------------------------------------------------------------------

def clean_forum_text(text):
    """Remove forum UI boilerplate and metadata."""
    text = re.sub(r"Reply Was this post helpful[^\n]*", "", text)
    text = re.sub(r"Edited \d+ time\(s\)[^\n]*", "", text)
    text = re.sub(r"Last edit at[^\n]*", "", text)
    text = re.sub(r"^\s*\+?\d+\s+(Yes|No|Thank)\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n\n\n+", "\n\n", text)
    return text.strip()


def is_val_thread(stem):
    """Deterministic hash split, so the held-out set is stable across reruns."""
    h = int(hashlib.md5(stem.encode()).hexdigest(), 16)
    return (h % 1000) < VAL_FRACTION * 1000

# ---------------------------------------------------------------------------
# Load corpus
# ---------------------------------------------------------------------------

print("Loading corpus...")
corpus_files = []
for d in CORPUS_DIRS:
    found = sorted(glob.glob(os.path.join(d, "*.txt")))
    if found:
        print(f"  {d}/: {len(found)} files")
        corpus_files.extend(found)

if not corpus_files:
    print(f"\n⚠️  No .txt files found in any of: {CORPUS_DIRS}")
    print("See data/corpus.md for how to build your MG knowledge base.")
    exit(1)

train_texts, val_texts = [], []
val_stems = set()
for path in corpus_files:
    stem = os.path.splitext(os.path.basename(path))[0]
    with open(path, "r", encoding="utf-8") as f:
        text = clean_forum_text(f.read().strip())
    if is_val_thread(stem):
        val_texts.append(text)
        val_stems.add(stem)
    else:
        train_texts.append(text)

# Shuffle document order so the PH/synth mix is spread through each split
# rather than sitting in two contiguous blocks.
rng = random.Random(SHUFFLE_SEED)
rng.shuffle(train_texts)
rng.shuffle(val_texts)

# Train-only extras go in after the original shuffles so val order is unchanged.
n_extra = 0
for d in EXTRA_TRAIN_DIRS:
    for path in sorted(glob.glob(os.path.join(d, "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if not text or is_val_thread(os.path.splitext(os.path.basename(path))[0]):
            continue
        train_texts.append(text)
        n_extra += 1
if n_extra:
    print(f"  + {n_extra} extra train-only docs from {EXTRA_TRAIN_DIRS}")
    random.Random(SHUFFLE_SEED + 1).shuffle(train_texts)

# Join with double newline so documents don't bleed into each other
train_text = "\n\n".join(train_texts)
val_text = "\n\n".join(val_texts)
print(f"\nTrain docs: {len(train_texts):,} | Val docs: {len(val_texts):,} "
      f"({len(val_stems):,} held-out threads)")

# ---------------------------------------------------------------------------
# Tokenise
# ---------------------------------------------------------------------------

print("\nTokenising with GPT-2 BPE...")
enc = tiktoken.get_encoding("gpt2")
if args.eot:
    EOT = enc.eot_token
    turn = re.compile(r"(?m)^(?=USER:|ASSISTANT:)")
    toks, mask = [], []
    for doc in train_texts:
        for seg in turn.split(doc):
            if not seg:
                continue
            t = enc.encode_ordinary(seg)
            if seg.startswith("USER:"):
                m = [0] * len(t)
            elif seg.startswith("ASSISTANT:"):
                lab = len(enc.encode_ordinary("ASSISTANT:"))
                m = [0] * lab + [1] * (len(t) - lab)   # answer text is trained, the label is given
            else:
                m = [1] * len(t)
            toks += t
            mask += m
        toks.append(EOT)
        mask.append(1)                                  # learn to end a document
    train_tokens = np.array(toks, dtype=np.uint16)
    np.array(mask, dtype=np.uint8).tofile(os.path.join(OUTPUT_DIR, "train_mask.bin"))
    print(f"EOT mode: {sum(mask) / len(mask):.1%} of train tokens are training targets")
else:
    train_tokens = np.array(enc.encode_ordinary(train_text), dtype=np.uint16)
val_tokens = np.array(enc.encode_ordinary(val_text), dtype=np.uint16)

print(f"Train tokens: {len(train_tokens):,}")
print(f"Val tokens:   {len(val_tokens):,}")
print(f"Compression ratio: {(len(train_text) + len(val_text)) / (len(train_tokens) + len(val_tokens)):.2f} chars/token")

train_path = os.path.join(OUTPUT_DIR, "train.bin")
val_path   = os.path.join(OUTPUT_DIR, "val.bin")

train_tokens.tofile(train_path)
val_tokens.tofile(val_path)

# Save metadata
meta = {
    "vocab_size": enc.n_vocab,
    "train_tokens": len(train_tokens),
    "val_tokens": len(val_tokens),
    "split": "by thread (md5 of filename stem)",
    "val_threads": sorted(val_stems),
    "corpus_files": [os.path.basename(f) for f in corpus_files],
    "extra_train_dirs": {d: len(glob.glob(os.path.join(d, "*.txt"))) for d in EXTRA_TRAIN_DIRS},
    "train_format": "eot+answer-mask" if args.eot else "plain (docs joined by blank line)",
}
with open(os.path.join(OUTPUT_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"\n✅ Done. Files written to {OUTPUT_DIR}/")
print(f"   vocab_size: {meta['vocab_size']}")

# Sanity check: decode first 100 tokens back
sample = enc.decode(train_tokens[:100].tolist())
print(f"\nFirst 100 tokens decoded:\n---\n{sample}\n---")
