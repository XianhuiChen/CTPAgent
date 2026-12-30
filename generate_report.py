"""Step 6: Reasoning Agent report for chosen test trials, from a trained run.

  python generate_report.py score  --tag main --nctids NCT02146833     # training environment, GPU or CPU
  python generate_report.py report --tag main                          # LLM environment, GPU

score : loads out/runs/<tag>/factor_*.pt and ctp_<agents>.pt, scores each trial (every phase table it is in), and
        writes out/runs/<tag>/report/scores.json with the trial information, the overall and factor scores, the
        validation thresholds, the ADE/MOA texts, and the trial's EHR cohort summary when EHR features were used.
report: fills the Reasoning Agent prompt (models/agents/ReasoningAgent.py) for every record in scores.json and writes
        out/runs/<tag>/report/report.md (the prompt's EHR cohort block appears only when EHR features exist).
"""
import argparse
import json
import os

from config import LLM_PATH, OUT_DIR


def score(tag, nctids, agents):
    import torch
    from models.predictor import CTPPredictor, make_factor
    from utils.data import AGENT_TASK, PooledData

    run = os.path.join(OUT_DIR, "runs", tag)
    cfg = json.load(open(os.path.join(run, "run_config.json")))
    met = json.load(open(os.path.join(run, "metrics.json")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extras = [x for x in cfg["extras"].split(",") if x]
    data = PooledData(extras, device, cfg.get("max_rows", 0), cfg["data_dir"], OUT_DIR, cfg["ehr_feature_set"])
    assert data.ehr_cols == cfg["ehr_columns"], "EHR columns differ from the training run"
    factors = {}
    for k in agents:
        m = make_factor(k, data.codes, device, data.ehr_dim)
        m.load_state_dict(torch.load(os.path.join(run, f"factor_{k}.pt"), map_location=device))
        factors[k] = m.to(device).eval()
    name = "+".join(agents)
    ctp = CTPPredictor(data.codes, device, {k: factors[k] for k in agents}, data.extra_dims).to(device)
    ctp.load_state_dict(torch.load(os.path.join(run, f"ctp_{name}.pt"), map_location=device))
    ctp.eval()
    text = {k: {json.loads(l)["key"]: json.loads(l)["text"] for l in open(os.path.join(OUT_DIR, f"text_{k}.jsonl"))} for k in ("ade", "moa")}

    te = data.d["test"]
    res = {}
    for n in nctids:
        rows = te[te.nctid == n]
        if rows.empty:
            print("not in the test set:", n)
            continue
        for _, r in rows.iterrows():
            row = rows[rows.ph == r.ph]
            with torch.no_grad():
                b = data.batch(row)
                out = dict(nctid=n, ph=r.ph, title=r.title, phase=r.phase, status=r.status, why_stop=r.why_stop, label=int(r.label),
                           diseases=r.disease_list, icd=r.icd_list, drugs=r.drug_list, smiles=r.smiles_list, start_date=r.start_date,
                           target_accrual=None if r.target_accrual != r.target_accrual else float(r.target_accrual),
                           ade=text["ade"].get(r.text_key, ""), moa=text["moa"].get(r.text_key, ""),
                           overall=float(ctp(b)[0].item()), overall_threshold=met.get(f"ctp_{name}/phase_{r.ph}", {}).get("threshold", 0.5),
                           ehr=data.ehr_summary(n))
                for k, m in factors.items():
                    t = AGENT_TASK[k]
                    p = float(m(b)[1].item())
                    thr = met.get(f"factor_{t}/phase_{r.ph}", {}).get("threshold")
                    if thr is None:   # factor task had one class in this phase (small runs only)
                        print(f"[warn] no validation threshold for factor {t}, phase {r.ph}; using 0.5", flush=True)
                        thr = 0.5
                    out.update({f"score_{t}": p, f"threshold_{t}": thr, f"binary_{t}": int(p >= thr)})
            res[f"{n}_{r.ph}"] = out
            print(json.dumps({k: v for k, v in out.items() if k not in ("ade", "moa")}, default=str), flush=True)
    os.makedirs(os.path.join(run, "report"), exist_ok=True)
    json.dump(res, open(os.path.join(run, "report", "scores.json"), "w"), indent=1, default=str)


def report(tag):
    from models.agents.LLMAgent import generate, load_llm
    from models.agents.ReasoningAgent import reasoning_prompt, trial_text

    path = os.path.join(OUT_DIR, "runs", tag, "report", "scores.json")
    res = json.load(open(path))
    tok, model = load_llm(LLM_PATH)
    keys = list(res)
    texts = generate(tok, model, [[{"role": "user", "content": reasoning_prompt(res[k])}] for k in keys], max_new_tokens=600)
    lines = []
    for k, gen in zip(keys, texts):
        r = res[k]
        r["report"] = gen
        lines += [f"## {r['nctid']} (phase {r['ph']} table)", "", "```", trial_text(r), "```", "",
                  f"- Overall success probability: {r['overall']:.3f} (threshold {r['overall_threshold']}; "
                  f"true label {r['label']}, {r['status']}: {r['why_stop']})",
                  f"- Recruitment {r['score_accrual']:.3f} -> {r['binary_accrual']}; safety {r['score_safety']:.3f} -> "
                  f"{r['binary_safety']}; efficacy {r['score_efficacy']:.3f} -> {r['binary_efficacy']}",
                  f"- EHR cohort: {json.dumps(r['ehr']) if r.get('ehr') else 'not available'}",
                  "", "### ADE agent", "", r["ade"], "", "### MOA agent", "", r["moa"], "", "### Reasoning agent report", "", gen, ""]
        print(gen, flush=True)
    json.dump(res, open(path, "w"), indent=1, default=str)
    open(os.path.join(os.path.dirname(path), "report.md"), "w").write("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["score", "report"])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--nctids", nargs="+", default=["NCT02146833"])
    ap.add_argument("--agents", default="a,s,f")
    a = ap.parse_args()
    score(a.tag, a.nctids, a.agents.split(",")) if a.mode == "score" else report(a.tag)
