"""ADE Retrieval Agent: reported adverse drug events and risk factors for a drug-disease pair, before the trial's
start year. Its text is embedded (embed.py text) and used by the safety predictor (models/predictor.py)."""
from models.agents.LLMAgent import RULES, scenario_prompt

SYSTEM = "You are a drug safety analysis agent."
TASK = ("Analyze the following drug-disease scenario:\n\n{scenario}\n\n"
        "1. Summarize reported adverse drug events (ADEs) and safety concerns.\n"
        "2. Identify risk factors or populations at higher risk.\n"
        "If the drug is not well characterized, reason from structurally or mechanistically similar drugs.")


def messages(p):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": scenario_prompt(TASK, p)}]


SETTINGS = dict(system=SYSTEM, task=TASK, rules=RULES)
