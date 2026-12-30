"""Optional (GPU): Cohort Retrieval Agent SQL for every trial, to be run inside the EHR environment.

usage: python generate_cohort_sql.py [--limit N]
Outputs: out/cohort_sql.jsonl ({"nctid", "sql", "raw"} per trial). Run the queries in the EHR, aggregate each cohort
into the columns of data/README.md, and save them as data/phase_<P>_ehr_only.csv; train_predictor.py then uses them.
"""
import argparse
import json
import os

import pandas as pd

from config import LLM_PATH, OUT_DIR
from models.agents import CohortRetrievalAgent as cohort
from models.agents.LLMAgent import generate, load_llm
from utils.data import PHASES, load_all

MAX_NEW = 600
BATCH = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    trials = pd.concat([df for ph in PHASES for df in load_all(ph).values()]).drop_duplicates("nctid")
    out_path = os.path.join(OUT_DIR, "cohort_sql.jsonl")
    done = {json.loads(l)["nctid"] for l in open(out_path)} if os.path.exists(out_path) else set()
    todo = trials[~trials.nctid.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"cohort SQL: {len(trials)} trials, {len(done)} done, {len(todo)} to run", flush=True)
    if todo.empty:
        return
    tok, model = load_llm(LLM_PATH)
    rows = [r for _, r in todo.iterrows()]
    with open(out_path, "a") as f:
        for b in range(0, len(rows), BATCH * 20):
            chunk = rows[b:b + BATCH * 20]
            for r, g in zip(chunk, generate(tok, model, [cohort.messages(r) for r in chunk], MAX_NEW, batch=BATCH)):
                f.write(json.dumps(dict(nctid=r.nctid, sql=cohort.parse_sql(g), raw=g)) + "\n")
            f.flush()
            print(f"{b + len(chunk)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
