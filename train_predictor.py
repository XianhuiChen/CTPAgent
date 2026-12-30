"""Step 5 (GPU): train and evaluate CTPAgent, pooled over phases I-III; test is scored per phase.

Stage 1: each agent's factor predictor is trained on its own factor task
         (a: accrual, s: safety, f: efficacy; positives = successful trials, negatives = trials terminated for
         that reason, all other trials excluded).                                              -> Table 3
Stage 2: for every subset of the agents, the outcome predictor is trained end to end, starting from the
         stage-1 factor predictors.                                                            -> Tables 4-5
Model selection: lowest validation loss. The F1 threshold is chosen on validation, never on test.

EHR: if <data_dir>/phase_<P>_ehr_only.csv exist, the cohort agent also gets EHR cohort features
(--ehr_feature_set compact|all; none = target accrual only). Without the files it uses target accrual only.
Target accrual enters only through the cohort agent; the trial encoder and the ADE/MOA agents never see it.

usage:
  python train_predictor.py --tag main                                   # 3 agents, design + precedent tokens, all 8 subsets
  python train_predictor.py --tag main --ehr_feature_set all             # same, with every EHR feature (if EHR files exist)
  python train_predictor.py --tag smoke --epochs 1 --max_rows 120 --only_full
Outputs: out/runs/<tag>/{metrics.json, run_config.json, pred_factor_<task>.csv, pred_ctp_<agents>.csv,
         factor_<a|s|f>.pt, ctp_<agents>.pt}; metrics keys look like "ctp_a+s+f/phase_II".
"""
import argparse
import copy
import itertools
import json
import os
import time

import numpy as np
import torch

from config import DATA_DIR, OUT_DIR
from models.predictor import CTPPredictor, make_factor
from utils.data import AGENT_TASK, PHASES, PooledData
from utils.evaluation import best_threshold, metrics, subgroup_auc


def run_epoch(model, data, df, label, forward, opt=None, bs=32, seed=0):
    train = opt is not None
    model.train(train)
    idx = np.arange(len(df))
    if train:
        np.random.default_rng(seed).shuffle(idx)
    preds, losses = np.zeros(len(df)), []
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        sub = df.iloc[j]
        y = torch.tensor(sub[label].values, dtype=torch.float, device=data.device)
        with torch.set_grad_enabled(train):
            p = forward(model, data.batch(sub)).clamp(1e-6, 1 - 1e-6)
            loss = torch.nn.functional.binary_cross_entropy(p, y)
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        preds[j] = p.detach().cpu().numpy()
        losses.append(loss.item() * len(j))
    return sum(losses) / len(df), preds


def fit(model, data, label, forward, epochs, lr, name):
    d = {s: df[df[label].notna()].reset_index(drop=True) for s, df in data.d.items()}
    opt = torch.optim.Adam(model.parameters(), lr)
    best, best_state, t0 = float("inf"), None, time.time()
    for ep in range(epochs):
        tl, _ = run_epoch(model, data, d["train"], label, forward, opt, seed=ep)
        vl, _ = run_epoch(model, data, d["valid"], label, forward)
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict())
        print(f"[{name}] epoch {ep} train {tl:.4f} valid {vl:.4f} best {best:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    _, pv = run_epoch(model, data, d["valid"], label, forward)
    _, pt = run_epoch(model, data, d["test"], label, forward)
    thr = best_threshold(d["valid"][label].values, pv)
    te = d["test"].assign(y=d["test"][label].values, pred=pt)
    res = {}
    for ph in PHASES:
        x = te[te.ph == ph]
        if len(x) and x.y.nunique() == 2:
            r = metrics(x.y.values, x.pred.values, thr)
            r.update(subgroup_auc(x.y.values, x.pred.values, x.status.values == "completed"))
            res[ph] = r
    return res, te[["nctid", "ph", "label", "status", "normalized_reason", "y", "pred"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="a,s,f", help="any of a (cohort), s (ADE/safety), f (MOA/efficacy)")
    ap.add_argument("--extras", default="design,hist", help="extra trial-encoder tokens: design, hist (precedents)")
    ap.add_argument("--ehr_feature_set", default="compact", choices=["none", "compact", "all"],
                    help="EHR features for the cohort agent; used only if phase_<P>_ehr_only.csv exist")
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--max_rows", type=int, default=0, help="smoke test only")
    ap.add_argument("--only_full", action="store_true", help="stage 2 for the full agent set only")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extras = [x for x in a.extras.split(",") if x]
    agents = [x for x in a.agents.split(",") if x]
    data = PooledData(extras, device, a.max_rows, a.data_dir, a.out_dir, a.ehr_feature_set)
    run = os.path.join(a.out_dir, "runs", a.tag)
    os.makedirs(run, exist_ok=True)
    json.dump(dict(vars(a), ehr_columns=data.ehr_cols, extra_dims=data.extra_dims), open(os.path.join(run, "run_config.json"), "w"), indent=1)
    res_path = os.path.join(run, "metrics.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}

    states = {}
    for ag in agents:                                   # stage 1
        task = AGENT_TASK[ag]
        st = os.path.join(run, f"factor_{ag}.pt")
        if os.path.exists(st):                           # resume
            states[ag] = torch.load(st)
            continue
        m = make_factor(ag, data.codes, device, data.ehr_dim)
        r, pred = fit(m, data, f"{task}_label", lambda mod, b: mod(b)[1], a.epochs, a.lr, f"factor/{task}")
        for ph, v in r.items():
            res[f"factor_{task}/phase_{ph}"] = v
        pred.to_csv(os.path.join(run, f"pred_factor_{task}.csv"), index=False)
        states[ag] = copy.deepcopy(m.state_dict())
        torch.save(states[ag], st)
        json.dump(res, open(res_path, "w"), indent=1)

    subsets = [c for n in range(len(agents) + 1) for c in itertools.combinations(agents, n)]
    if a.only_full:
        subsets = [tuple(agents)]
    for sub in subsets:                                 # stage 2
        name = "+".join(sub) if sub else "none"
        if os.path.exists(os.path.join(run, f"pred_ctp_{name}.csv")):   # resume
            continue
        factors = {}
        for ag in sub:
            factors[ag] = make_factor(ag, data.codes, device, data.ehr_dim)
            factors[ag].load_state_dict(states[ag])
        m = CTPPredictor(data.codes, device, factors, data.extra_dims).to(device)
        r, pred = fit(m, data, "label", lambda mod, b: mod(b)[0], a.epochs, a.lr, f"ctp[{name}]")
        for ph, v in r.items():
            res[f"ctp_{name}/phase_{ph}"] = v
            print("RESULT", a.tag, ph, name, round(v["roc_auc"], 4), flush=True)
        pred.to_csv(os.path.join(run, f"pred_ctp_{name}.csv"), index=False)
        torch.save(m.state_dict(), os.path.join(run, f"ctp_{name}.pt"))
        json.dump(res, open(res_path, "w"), indent=1)
    print("ALL_DONE", a.tag, flush=True)


if __name__ == "__main__":
    main()
