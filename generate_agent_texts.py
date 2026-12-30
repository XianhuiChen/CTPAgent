"""Step 2 (GPU): ADE and MOA Retrieval Agent texts with the local LLM (no web search). Resumable.

usage: python generate_agent_texts.py ade|moa [--limit N]
Inputs:  out/text_prompts.jsonl (preprocess.py)
Outputs: out/text_<kind>.jsonl ({"key", "text"} per drug-disease-year key), out/text_<kind>_settings.json
"""
import argparse
import json
import os
import time

from config import LLM_PATH, OUT_DIR
from models.agents import ADEAgent, MOARetrievalAgent
from models.agents.LLMAgent import generate, load_llm

AGENT = {"ade": ADEAgent, "moa": MOARetrievalAgent}

MAX_NEW = 300
BATCH = 48


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["ade", "moa"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    prompts = [json.loads(l) for l in open(os.path.join(OUT_DIR, "text_prompts.jsonl"))]
    out_path = os.path.join(OUT_DIR, f"text_{a.kind}.jsonl")
    done = {json.loads(l)["key"] for l in open(out_path)} if os.path.exists(out_path) else set()
    todo = [p for p in prompts if p["key"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{a.kind}: {len(prompts)} prompts, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return

    tok, model = load_llm(LLM_PATH)
    agent = AGENT[a.kind]
    json.dump(dict(model=LLM_PATH, decoding="greedy", enable_thinking=False, max_new_tokens=MAX_NEW, dtype="bfloat16",
                   search="none", **agent.SETTINGS),
              open(os.path.join(OUT_DIR, f"text_{a.kind}_settings.json"), "w"), indent=1)
    todo.sort(key=lambda p: sum(len(m["content"]) for m in agent.messages(p)))   # same batches as one global length sort
    t0 = time.time()
    with open(out_path, "a") as f:
        for b in range(0, len(todo), BATCH * 20):      # write every 20 batches so the run can resume
            chunk = todo[b:b + BATCH * 20]
            msgs = [agent.messages(p) for p in chunk]
            for p, g in zip(chunk, generate(tok, model, msgs, MAX_NEW, batch=BATCH)):
                f.write(json.dumps(dict(key=p["key"], text=g)) + "\n")
            f.flush()
            n = b + len(chunk)
            print(f"{n}/{len(todo)}  {time.time() - t0:.0f}s  eta {(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min", flush=True)
    print("DONE", a.kind, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
