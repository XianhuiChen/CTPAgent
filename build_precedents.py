"""Step 4 (CPU): precedent features for the trial encoder's precedent token.

For every trial: smoothed success rate and log count of earlier trials with the same drug, the same ICD-10
category, and the same sponsor, and the similarity-weighted success rate of the 20 earlier trials with the most
similar eligibility criteria. Only training and validation labels are used, and only trials completed before the
target trial's start date count; the target trial itself is excluded.

usage: python build_precedents.py
Inputs:  out/emb_criteria.pt (embed.py criteria)
Outputs: out/precedent_features.csv (nctid, h_drug_rate, h_drug_n, h_dx3_rate, h_dx3_n, h_sponsor_rate,
         h_sponsor_n, h_knn_rate, h_knn_sim)
"""
import os

import numpy as np
import pandas as pd
import torch

from config import OUT_DIR
from utils.data import PHASES, load_all

M = 5  # smoothing strength for rates


def load():
    rows = []
    for ph in PHASES:
        for s, df in load_all(ph).items():
            rows.append(df.assign(ph=ph, split=s))
    df = pd.concat(rows, ignore_index=True)
    df["start"] = pd.to_datetime(df.start_date, errors="coerce")
    df["end"] = pd.to_datetime(df.completion_date, errors="coerce")
    df["dx3"] = df.icd_list.apply(lambda cs: sorted({c[:3] for c in cs}))
    df["sponsor_n"] = df.sponsor.fillna("").str.lower().str.strip()
    return df


def history(df, crit):
    hist = df[df.split.isin(["train", "valid"])].drop_duplicates("nctid").reset_index(drop=True)
    g = hist.label.mean()
    hist_end = hist.end.values.astype("datetime64[ns]")
    keys = {"drug": hist.drug_list, "dx3": hist.dx3, "sponsor": hist.sponsor_n.apply(lambda s: [s] if s else [])}
    index = {}
    for name, col in keys.items():
        idx = {}
        for i, ks in enumerate(col):
            for k in ks:
                idx.setdefault(k, []).append(i)
        index[name] = {k: np.array(v) for k, v in idx.items()}
    y = hist.label.values.astype(float)
    hn = hist.nctid.values
    H = np.stack([crit[n].float().reshape(-1).numpy() for n in hn]).astype(np.float32)
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-6

    tgt = df.drop_duplicates("nctid").reset_index(drop=True)
    Q = np.stack([crit[n].float().reshape(-1).numpy() for n in tgt.nctid]).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6
    feats = np.full((len(tgt), 8), np.nan, np.float32)
    for b in range(0, len(tgt), 2000):
        S = Q[b:b + 2000] @ H.T
        for j in range(S.shape[0]):
            i = b + j
            r = tgt.iloc[i]
            st = np.datetime64(r.start) if pd.notna(r.start) else None
            ok = (hist_end < st) if st is not None else np.zeros(len(hist), bool)
            ok &= hn != r.nctid
            col = 0
            for name, ks in (("drug", r.drug_list), ("dx3", r.dx3), ("sponsor", [r.sponsor_n] if r.sponsor_n else [])):
                ids = np.unique(np.concatenate([index[name].get(k, np.array([], int)) for k in ks])) if ks else np.array([], int)
                ids = ids[ok[ids]] if len(ids) else ids
                n = len(ids)
                feats[i, col] = (y[ids].sum() + M * g) / (n + M)
                feats[i, col + 1] = np.log1p(n)
                col += 2
            s = np.where(ok, S[j], -np.inf)
            top = np.argpartition(-s, 20)[:20]
            top = top[np.isfinite(s[top])]
            if len(top):
                w = np.exp(s[top] * 10)
                feats[i, 6] = (w * y[top]).sum() / w.sum()
                feats[i, 7] = s[top].max()
    names = ["h_drug_rate", "h_drug_n", "h_dx3_rate", "h_dx3_n", "h_sponsor_rate", "h_sponsor_n", "h_knn_rate", "h_knn_sim"]
    return pd.DataFrame(feats, columns=names).assign(nctid=tgt.nctid.values)


def main():
    df = load()
    crit = torch.load(os.path.join(OUT_DIR, "emb_criteria.pt"))
    h = history(df, crit)
    h[["nctid"] + [c for c in h.columns if c.startswith("h_")]].to_csv(os.path.join(OUT_DIR, "precedent_features.csv"), index=False)
    print("saved precedent_features.csv", len(h))


if __name__ == "__main__":
    main()
