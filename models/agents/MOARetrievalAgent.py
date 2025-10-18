from typing import List, Dict, Optional, Any
from LLMAgent import LLMAgentBase
from langchain_community.tools import DuckDuckGoSearchResults

class MOARetrievalAgent(LLMAgentBase):
    """Drug efficacy agent with MOA extraction and search evidence."""

    def _build_prompt(self, context: Dict[str, Any], search_results: Optional[List[Dict[str, Any]]] = None) -> str:
        drug_list = context.get("drug", [])
        disease_list = context.get("disease", [])

        scenario_text = f"Drug: {', '.join(drug_list)}\nDisease: {', '.join(disease_list)}"

        evidence_text = ""
        # if search_results and isinstance(search_results, list):
        #     formatted = "\n".join(
        #         [f"- {item.get('title','(no title)')} ({item.get('link') or item.get('url','')})" for item in search_results]
        #     )
        #     evidence_text = f"\nRelevant evidence from web search:\n{formatted}\n"

        return f"""You are a drug efficacy analysis agent. Analyze the following drug-disease pair:

        {scenario_text}

        Use the search results below to:
        1. Summarize the key clinical efficacy outcomes.
        2. Identify the Mechanism of Action (MOA) of the drug.
        3. Cite supporting evidence from the search results when possible.
        """

    def _format_query(self, context: Dict[str, Any]) -> str:
    
        drug_list = context.get("drug", [])
        disease_list = context.get("disease", [])
        query_str = f"drug: {', '.join(drug_list)}, disease: {', '.join(disease_list)} clinical efficacy MOA site:pubmed.ncbi.nlm.nih.gov OR site:fda.gov"
        return query_str

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        query_str = self._format_query(context)
        raw_results = self.search_tool.invoke({"query": query_str})

        prompt = self._build_prompt(context, raw_results)
        efficacy_summary = self._ask_llm(prompt)

        return {
            "context": context,
            "efficacy_summary": efficacy_summary,
            "source_evidence": raw_results
        }

    def run_batch(self, contexts: List[Dict[str, Any]], max_workers: int = 20) -> List[Dict[str, Any]]:
        prompts = []
        evidence_list = []

        for ctx in contexts:
            query_str = self._format_query(ctx)
            # raw_results = self.search_tool.invoke({"query": query_str})
            prompt = self._build_prompt(ctx)
            prompts.append(prompt)
            # evidence_list.append(raw_results)

        llm_outputs = super().run_batch(prompts, max_concurrent=max_workers)

        return [
            {
                "context": ctx,
                "efficacy_summary": out,
            }
            for ctx, out in zip(contexts, llm_outputs)
        ]