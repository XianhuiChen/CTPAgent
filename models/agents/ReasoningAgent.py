from typing import Dict, Any, Optional
from LLMAgent import LLMAgentBase
import re

class OutcomeExplanationAgent(LLMAgentBase):
    """Generate a final explanation report based on provided context."""

    def _build_prompt(self, context: Dict[str, Any]) -> str:

        score = context.get("outcome_score", "N/A")
        cohort = context.get("cohort", {})
        safety = context.get("safety", {})
        efficacy = context.get("efficacy", {})
        target_trial = context.get("trial", {})
        match = re.search(r"NCTID:\s*(\w+)", target_trial)
        nctid = match.group(1)
        return f"""
        You are an explanation generator agent. 
        Your task is to analyze and explain *why* the predicted outcome score is {score} based on the provided clinical trial modules. 
        Do NOT repeat the original trial text or inclusion/exclusion criteria. Instead, provide analytical reasoning behind the score.

        Clinical trial information: {target_trial}

        Predicted outcome score (0 = Failed, 1 = Success): {score}

        Modules and their binary predictions:
        - Cohort/Recruitment Process (0 = Terminated due to enrollment issues, 1 = Can recruit enough participants): {cohort}
        - Adverse Drug Events (0 = Terminated due to safety concerns, 1 = Safe drug): {safety}
        - Drug Efficacy (0 = Terminated due to low efficacy, 1 = Has efficacy): {efficacy}

        Generate a detailed explanation structured into **four sections**:
        1. **Overall Outcome Score Explanation** – Explain why the model predicted {score} as the overall outcome. Use one sentence to discuss how the three modules contribute to this result.
        2. **Cohort/Recruitment Analysis** – Simply analyze how recruitment feasibility ({cohort}) affects trial success in one sentence.
        3. **Adverse Drug Events Analysis** – Discuss how drug safety ({safety}) contributes to the outcome. Explain possible risks or reasons for a favorable/unfavorable safety profile in one sentence.
        4. **Drug Efficacy Analysis** – Explain how efficacy ({efficacy}) impacts the final prediction. Discuss whether the therapeutic effect is supported or lacking in one sentence.

        Make the explanation analytical and causal — focus on *why* the score has this value, not just what the score is.
        """, nctid


    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        prompt, nctid = self._build_prompt(context)
        report = self._ask_llm(prompt)
        return {"report": report, "nctid": nctid}

    def run_batch(
        self, 
        contexts: list[Dict[str, Any]], 
        max_workers: int = 10
    ) -> list[Dict[str, Any]]:

        prompts_and_ids = [self._build_prompt(ctx) for ctx in contexts]
        prompts = [p for p, _ in prompts_and_ids]
        nctids = [n for _, n in prompts_and_ids]

        llm_outputs = super().run_batch(prompts, max_concurrent=max_workers)

        return [
            {"report": out, "nctid": nctid}
            for out, nctid in zip(llm_outputs, nctids)
        ]