from typing import List, Dict, Optional, Any
from LLMAgent import LLMAgentBase
import asyncio

class ADERetrievalAgent(LLMAgentBase):
    """Drug safety agent with web search + LLM summarization."""
    def _build_prompt(self, context: Dict[str, Any], search_results: Optional[List[Dict[str, Any]]] = None) -> str:
        drug_list = context.get("drug", [])
        disease_list = context.get("disease", [])

        scenario_text = f"Drug: {', '.join(drug_list)}\nDisease: {', '.join(disease_list)}"
        return f"""
        You are a drug safety analysis agent. Analyze the following drug-disease or drug-patient scenario:

        {scenario_text}

        Use the search results below to:
        1. Summarize reported adverse drug events (ADEs) and safety concerns.
        2. Identify risk factors or populations at higher risk if mentioned.
        3. Cite supporting evidence from the search results when possible.
        """
    def _format_query(self, context: Dict[str, Any]) -> str:
        drug_list = context.get("drug", [])
        disease_list = context.get("disease", [])
        query_str = f"drug: {', '.join(drug_list)}, disease: {', '.join(disease_list)} adverse drug events safety site:pubmed.ncbi.nlm.nih.gov OR site:fda.gov"
        return query_str

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        query_str = self._format_query(context)
        raw_results = ""

        prompt = self._build_prompt(context)
        safety_summary = self._ask_llm(prompt,raw_results)

        return {
            "context": context,
            "safety_summary": safety_summary,
            "source_evidence": raw_results
        }

    def run_batch(self, contexts: List[Dict[str, Any]], max_workers: int = 20) -> List[Dict[str, Any]]:
        prompts = []
        evidence_list = []

        for ctx in contexts:
            query_str = self._format_query(ctx)
            raw_results = ""
            prompt = self._build_prompt(ctx, raw_results)
            prompts.append(prompt)
            evidence_list.append(raw_results)

        llm_outputs = super().run_batch(prompts, max_concurrent=max_workers)

        return [
            {
                "context": ctx,
                "safety_summary": out,
                "source_evidence": evidence
            }
            for ctx, out, evidence in zip(contexts, llm_outputs, evidence_list)
        ]