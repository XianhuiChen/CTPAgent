"""Local LLM used by every agent (Qwen3.5-9B by default; set CTP_LLM). Greedy decoding, thinking off.

No external API is called: trial information and EHR schema stay on the machine that runs the model.
"""
import torch


def load_llm(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}).eval()
    return tok, model


@torch.no_grad()
def generate(tok, model, messages, max_new_tokens, batch=1):
    """messages: list of chat message lists. Batches are formed by prompt length. Returns texts in input order."""
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False) for m in messages]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        for i, g in zip(idx, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = g.strip()
    return out


# Shared rules of the ADE and MOA Retrieval Agents
RULES = ("\n\nRules: {time_rule}Do not report the result of any clinical trial of this drug in this disease. "
         "Write one plain paragraph of at most 180 words, with no headings, no lists and no preamble.")


def scenario_prompt(task, p):
    """p: dict(drugs=[...], diseases=[...], year=int|None) from out/text_prompts.jsonl."""
    drugs = ", ".join(p["drugs"]) if p["drugs"] else "not specified"
    scenario = f"Drug: {drugs}\nDisease: {', '.join(p['diseases']) or 'not specified'}"
    time_rule = f"Use only knowledge that was available before {p['year']}. " if p.get("year") else ""
    return task.format(scenario=scenario) + RULES.format(time_rule=time_rule)
