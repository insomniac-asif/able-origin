"""Tokenize the pretraining corpus for able-origin.

Trains ABL's own byte-level BPE tokenizer (vocab 8192) from the raw text,
then encodes train/valid into uint16 memmap binaries for fast random access.
"""
import os
import sys

import numpy as np
from tokenizers import ByteLevelBPETokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TRAIN_TXT = os.path.join(DATA, "TinyStories-train.txt")
VALID_TXT = os.path.join(DATA, "TinyStories-valid.txt")
TOK_DIR = os.path.join(HERE, "tokenizer")
VOCAB = 8192


def train_tokenizer():
    os.makedirs(TOK_DIR, exist_ok=True)
    if os.path.exists(os.path.join(TOK_DIR, "vocab.json")):
        print("tokenizer already trained")
        return
    tok = ByteLevelBPETokenizer()
    tok.train([TRAIN_TXT], vocab_size=VOCAB, min_frequency=2,
              special_tokens=["<|end|>"])
    tok.save_model(TOK_DIR)
    print("tokenizer trained: vocab", VOCAB)


def encode_file(txt_path, bin_path):
    if os.path.exists(bin_path):
        print("exists:", bin_path)
        return
    tok = ByteLevelBPETokenizer(os.path.join(TOK_DIR, "vocab.json"),
                                os.path.join(TOK_DIR, "merges.txt"))
    end_id = tok.token_to_id("<|end|>")
    out = open(bin_path + ".part", "wb")
    total = 0
    buf = []
    # TinyStories separates stories with the literal token line <|endoftext|>
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == "<|endoftext|>":
                text = "".join(buf).strip()
                buf = []
                if not text:
                    continue
                ids = tok.encode(text).ids + [end_id]
                arr = np.asarray(ids, dtype=np.uint16)
                arr.tofile(out)
                total += arr.size
                if total % 20_000_000 < arr.size:
                    print(f"  {total/1e6:.0f}M tokens", flush=True)
            else:
                buf.append(line)
    if buf:
        text = "".join(buf).strip()
        if text:
            arr = np.asarray(tok.encode(text).ids + [end_id], dtype=np.uint16)
            arr.tofile(out)
            total += arr.size
    out.close()
    os.rename(bin_path + ".part", bin_path)
    print(f"encoded {txt_path} -> {bin_path}: {total/1e6:.1f}M tokens")


if __name__ == "__main__":
    for p in (TRAIN_TXT, VALID_TXT):
        if not os.path.exists(p):
            sys.exit(f"missing corpus file: {p} (wait for download)")
    train_tokenizer()
    encode_file(VALID_TXT, os.path.join(DATA, "val.bin"))
    encode_file(TRAIN_TXT, os.path.join(DATA, "train.bin"))
    print("DATA READY")
