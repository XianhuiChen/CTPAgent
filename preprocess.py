"""Step 1 (CPU): termination reasons (Table 1), split and label counts, and the ADE/MOA prompts to generate.

usage: python preprocess.py
Outputs: out/table1_termination_reasons.csv, out/split_label_counts.csv, out/text_prompts.jsonl
"""
import json
import os

import pandas as pd

from config import OUT_DIR
from utils.data import FACTOR_REASON, PHASES, TP_CATEGORY, keyword_category, load_all

ORDER = ["Accrual/Recruitment Issues", "Safety Concerns", "Lack of Efficacy", "Funding/Business Decision", "Other/Unspecified Reasons"]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t1, counts, prompts = [], [], {}
    for ph in PHASES:
        d = load_all(ph)
        df = pd.concat(d.values())
        term = df[df["status"] == "terminated"].copy()
        term["tp_cat"] = term["normalized_reason"].map(TP_CATEGORY).fillna("Other/Unspecified Reasons")
        term["kw_cat"] = term["why_stop"].apply(keyword_category)
        for c in ORDER:
            t1.append(dict(phase=ph, category=c, n_terminated=len(term),
                           tp_n=int((term.tp_cat == c).sum()), tp_pct=round(100 * (term.tp_cat == c).mean(), 1),
                           keyword_n=int((term.kw_cat == c).sum()), keyword_pct=round(100 * (term.kw_cat == c).mean(), 1)))
        for sp, x in d.items():
            row = dict(phase=ph, split=sp, n=len(x), success=int((x.label == 1).sum()), failure=int((x.label == 0).sum()),
                       completed_negative=int(((x.label == 0) & (x.status == "completed")).sum()),
                       terminated=int((x.status == "terminated").sum()))
            for task in FACTOR_REASON:
                row[f"{task}_neg"] = int((x[f"{task}_label"] == 0).sum())
            counts.append(row)
        for _, r in df.iterrows():
            if r.text_key not in prompts:
                prompts[r.text_key] = dict(key=r.text_key, drugs=r.drug_list, diseases=r.disease_list[:5],
                                           year=None if pd.isna(r.year) else int(r.year))
    pd.DataFrame(t1).to_csv(os.path.join(OUT_DIR, "table1_termination_reasons.csv"), index=False)
    pd.DataFrame(counts).to_csv(os.path.join(OUT_DIR, "split_label_counts.csv"), index=False)
    with open(os.path.join(OUT_DIR, "text_prompts.jsonl"), "w") as f:
        for p in prompts.values():
            f.write(json.dumps(p) + "\n")
    print(pd.DataFrame(t1).to_string(index=False))
    print(pd.DataFrame(counts).to_string(index=False))
    print("unique retrieval keys:", len(prompts), "| with no drug:", sum(1 for p in prompts.values() if not p["drugs"]))


if __name__ == "__main__":
    main()
