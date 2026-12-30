"""Reasoning Agent: a four-section report that explains the overall outcome score from the three factor predictions,
the ADE and MOA evidence, and (when EHR features were used) the cohort retrieved from the EHR."""


REASON = """You are an explanation generator agent. Your task is to analyze and explain *why* the predicted outcome score is {score} based on the provided clinical trial modules. Do NOT repeat the original trial text or inclusion/exclusion criteria. Instead, provide analytical reasoning behind the score.

Clinical trial information:
{trial}

Predicted outcome score (0 = Failed, 1 = Success): {score}
Factor predictions. Each factor network outputs the probability that the trial is NOT stopped for that reason, followed by its binary prediction at a threshold chosen on validation data:
- Trial accrual (probability of not being stopped for enrollment problems): {p_cohort} -> {cohort}
- Drug safety (probability of not being stopped for safety problems): {p_safety} -> {safety}
- Efficacy (probability of not being stopped for lack of efficacy): {p_efficacy} -> {efficacy}
A high drug safety probability does not mean the drug is free of adverse events. It means trials like this one are rarely stopped for safety reasons, which can be true for a drug with well-known toxicity that is managed by monitoring and patient selection. Target accrual is the anticipated number of participants planned at registration; "not reported" means it was missing.
{cohort_block}
Evidence retrieved by the ADE agent:
{ade}

Evidence retrieved by the MOA agent:
{moa}

Generate a detailed explanation structured into **four sections**:
1. **Overall Outcome Score Explanation** - Explain why the model predicted {score} as the overall outcome. Use one sentence to discuss how the three modules contribute to this result.
2. **Cohort/Recruitment Analysis** - Simply analyze how recruitment feasibility ({cohort}) affects trial success in one sentence.
3. **Adverse Drug Events Analysis** - Discuss how drug safety ({safety}) contributes to the outcome. Explain possible risks or reasons for a favorable/unfavorable safety profile in one sentence.
4. **Drug Efficacy Analysis** - Explain how efficacy ({efficacy}) impacts the final prediction. Discuss whether the therapeutic effect is supported or lacking in one sentence.
Make the explanation analytical and causal - focus on *why* the score has this value, not just what the score is. Explain each factor prediction as it is given; do not contradict or override it, and use the ADE and MOA evidence only to explain it."""

EHR_LABELS = {
    "ehr_total_patients": "patients in the EHR cohort",
    "ehr_pct_age_eligible": "% of the cohort within the trial's age limits",
    "ehr_age_avg": "mean age",
    "ehr_age_std": "age SD",
    "ehr_pct_female": "% female",
    "ehr_prevalence": "prevalence",
    "ehr_log_eligible_patients": "log(1 + age-eligible patients)",
    "ehr_log_accrual_to_eligible": "log(1 + target accrual) - log(1 + age-eligible patients)",
}


def trial_text(r):
    smiles = ", ".join(r["smiles"])
    ta = int(r["target_accrual"]) if r.get("target_accrual") else "not reported"
    return (f"NCT ID: {r['nctid']}\nTitle: {r['title']}\nPhase: {r['phase']}\n"
            f"Disease: {', '.join(r['diseases'])} (ICD-10: {', '.join(r['icd'])})\n"
            f"Drug: {', '.join(r['drugs'])} (SMILES: {smiles})\nStart date: {r['start_date']}\nTarget accrual: {ta}")


def reasoning_prompt(r):
    """r: one record of scores.json written by generate_report.py score."""
    ehr = r.get("ehr")
    block = ""
    if ehr:  # cohort summary from the Cohort Retrieval Agent's EHR query (only when EHR features were given)
        lines = [f"- {EHR_LABELS.get(k, k)}: {v:.3g}" for k, v in ehr.items() if v is not None]
        block = "\nCohort retrieved from the EHR by the Cohort Retrieval Agent:\n" + "\n".join(lines) + "\n"
    score = round(r["overall"], 3)
    return REASON.format(score=score, trial=trial_text(r), cohort=r["binary_accrual"], safety=r["binary_safety"],
                         efficacy=r["binary_efficacy"], p_cohort=f"{r['score_accrual']:.3f}",
                         p_safety=f"{r['score_safety']:.3f}", p_efficacy=f"{r['score_efficacy']:.3f}",
                         cohort_block=block, ade=r["ade"], moa=r["moa"])
