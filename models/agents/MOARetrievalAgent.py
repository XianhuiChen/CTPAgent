"""MOA Retrieval Agent: mechanism of action, molecular targets, and expected efficacy for a drug-disease pair, before
the trial's start year. Its text is embedded (embed.py text) and used by the efficacy predictor (models/predictor.py)."""
from models.agents.LLMAgent import RULES, scenario_prompt

SYSTEM = "You are a drug efficacy analysis agent."
TASK = ("Analyze the following drug-disease pair:\n\n{scenario}\n\n"
        "1. Identify the mechanism of action (MOA) of the drug and its molecular targets.\n"
        "2. Summarize how this mechanism relates to the disease and what efficacy can be expected.\n"
        "If the drug is not well characterized, reason from structurally or mechanistically similar drugs.")


def messages(p):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": scenario_prompt(TASK, p)}]


SETTINGS = dict(system=SYSTEM, task=TASK, rules=RULES)
