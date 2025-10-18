import os
import time
import asyncio
from typing import List, Optional
import aiohttp
from tenacity import retry, stop_after_attempt, wait_exponential


class LLMAgentBase:
    """LLM agent using Azure OpenAI REST API directly (no LangChain)."""

    def __init__(
        self,
        endpoint: str = END_POINT,
        api_key: Optional[str] = None,
        deployment: str = "gpt-4o",
        api_version: str = "2024-12-01-preview",
        temperature: float = 0.7,
        max_tokens: int = 400,
    ):
        self.api_key = api_key or os.getenv("AZURE_OPENAI_KEY")
        if not self.api_key:
            raise ValueError("API key not provided. Set via parameter or environment variable.")
        self.endpoint = endpoint
        self.deployment = deployment
        self.api_version = api_version
        self.temperature = temperature
        self.max_tokens = max_tokens
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=4))
    def ask(self, prompt: str) -> str:
        import requests

        url = f"{self.endpoint}openai/deployments/{self.deployment}/chat/completions?api-version={self.api_version}"
        headers = {"Content-Type": "application/json", "api-key": self.api_key}
        data = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        start = time.time()
        resp = requests.post(url, headers=headers, json=data)
        elapsed = time.time() - start

        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            return content
        else:
            raise RuntimeError(f"Error {resp.status_code}: {resp.text}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=4))
    async def ask_async(self, prompt: str) -> str:
        url = f"{self.endpoint}openai/deployments/{self.deployment}/chat/completions?api-version={self.api_version}"
        headers = {"Content-Type": "application/json", "api-key": self.api_key}
        data = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        start = time.time()
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=data) as resp:
                elapsed = time.time() - start
                if resp.status == 200:
                    result = await resp.json()
                    content = result["choices"][0]["message"]["content"]
                    return content
                else:
                    text = await resp.text()
                    raise RuntimeError(f"Error {resp.status}: {text}")

    async def run_batch_async(
        self, prompts: List[str], max_concurrent: int = 5, show_progress: bool = True
    ) -> List[Optional[str]]:
        results: List[Optional[str]] = [None] * len(prompts)
        sem = asyncio.Semaphore(max_concurrent)

        async def worker(prompt: str, idx: int):
            async with sem:
                try:
                    results[idx] = await self.ask_async(prompt)
                except Exception as e:
                    print(f"[Error] Prompt {idx} failed: {e}")
                    results[idx] = ""

        tasks = [worker(p, i) for i, p in enumerate(prompts)]
        for i, coro in enumerate(asyncio.as_completed(tasks)):
            await coro
        return results

    def run_batch(
        self, prompts: List[str], max_concurrent: int = 5, show_progress: bool = True
    ) -> List[Optional[str]]:
        try:
            loop = asyncio.get_running_loop()
            return loop.run_until_complete(self.run_batch_async(prompts, max_concurrent, show_progress))
        except RuntimeError:
            return asyncio.run(self.run_batch_async(prompts, max_concurrent, show_progress))