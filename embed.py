"""Step 3 (GPU): frozen Bio_ClinicalBERT embeddings (pooler output, 768-d), computed once and cached.

usage: python embed.py criteria | python embed.py text
  criteria -> out/emb_criteria.pt                       {nctid: tensor[2, 768]} (mean over inclusion / exclusion sentences)
  text     -> out/emb_text_ade.pt, out/emb_text_moa.pt  {key: tensor[768]}
"""
import json
import os
import sys

import torch
from transformers import AutoModel, AutoTokenizer

from config import BERT_PATH, OUT_DIR
from utils.data import PHASES, load_all


def bert():
    tok = AutoTokenizer.from_pretrained(BERT_PATH)
    model = AutoModel.from_pretrained(BERT_PATH).cuda().eval()
    return tok, model


@torch.no_grad()
def encode(tok, model, sents, max_length, bs=256):
    order = sorted(range(len(sents)), key=lambda i: -len(sents[i]))
    out = torch.zeros(len(sents), 768, dtype=torch.float16)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([sents[i] for i in idx], truncation=True, max_length=max_length, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = model(**enc).pooler_output
        out[idx] = emb.float().cpu().half()
        if (b // bs) % 200 == 0:
            print(f"  {b}/{len(order)}", flush=True)
    return out


def split_criteria(text):
    """Lines from 'inclusion' to 'exclusion' are inclusion criteria, the rest exclusion criteria."""
    lines = [l.strip() for l in str(text).lower().split("\n") if l.strip()]
    inc_i = next((i for i, l in enumerate(lines) if "inclusion" in l), len(lines))
    exc_i = next((i for i, l in enumerate(lines) if "exclusion" in l), len(lines))
    if inc_i < exc_i < len(lines):
        return lines[inc_i:exc_i], lines[exc_i:]
    return lines, []


def criteria():
    trials = {}
    for ph in PHASES:
        for df in load_all(ph).values():
            for n, c in zip(df.nctid, df.criteria.fillna("")):
                trials.setdefault(n, split_criteria(c))
    vocab = {}
    for inc, exc in trials.values():
        for s in inc + exc:
            vocab.setdefault(s, len(vocab))
    print("trials", len(trials), "unique criteria sentences", len(vocab), flush=True)
    tok, model = bert()
    emb = encode(tok, model, list(vocab), max_length=64)
    out = {}
    for n, (inc, exc) in trials.items():
        v = torch.zeros(2, 768)
        if inc:
            v[0] = emb[[vocab[s] for s in inc]].float().mean(0)
        if exc:
            v[1] = emb[[vocab[s] for s in exc]].float().mean(0)
        out[n] = v.half()
    torch.save(out, os.path.join(OUT_DIR, "emb_criteria.pt"))
    print("saved emb_criteria.pt", len(out))


def text():
    tok, model = bert()
    for kind in ("ade", "moa"):
        path = os.path.join(OUT_DIR, f"text_{kind}.jsonl")
        if not os.path.exists(path):
            print("missing", path)
            continue
        rows = {}
        for l in open(path):
            r = json.loads(l)
            rows[r["key"]] = r["text"]
        keys = list(rows)
        emb = encode(tok, model, [rows[k] for k in keys], max_length=384, bs=64)
        tmp = os.path.join(OUT_DIR, f"emb_text_{kind}.pt.tmp")
        torch.save({k: emb[i] for i, k in enumerate(keys)}, tmp)
        os.replace(tmp, os.path.join(OUT_DIR, f"emb_text_{kind}.pt"))
        print("saved", kind, len(keys))


if __name__ == "__main__":
    {"criteria": criteria, "text": text}[sys.argv[1]]()
