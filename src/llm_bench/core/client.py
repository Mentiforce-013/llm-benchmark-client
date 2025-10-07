import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Protocol, List, Optional
from openai import AsyncOpenAI

# from llm_bench.analysis.metrics import percentiles
# from llm_bench.telemetry.server import poll_server_metrics
from llm_bench.core.records import RequestRecord

class BackendClient(Protocol):
    async def send(self, prompt: str, prompt_id: int, max_tokens: int) -> RequestRecord: ...

class VLLMClient:
    def __init__(self, api_url: str, api_key: str, model: str, semaphore: asyncio.Semaphore, run_id: str):
        self.client = AsyncOpenAI(base_url=api_url, api_key=api_key)
        self.model = model
        self.sem = semaphore
        self.run_id = run_id

    # Remove tokens_counter parameter - use server's count
    async def send(self, prompt: str, prompt_id: int, max_tokens: int) -> RequestRecord:
        arrival = time.perf_counter()
        rec = RequestRecord(
            run_id=self.run_id,
            request_id="",  # Will get from response
            prompt_id=prompt_id,
            prompt=prompt,
            arrival_ts=arrival,
            concurrency_at_arrival=self.sem._value if hasattr(self.sem, "_value") else None,
        )
        async with self.sem:
            try:
                # CRITICAL: Enable streaming to capture TTFT
                stream = await self.client.completions.create(
                    model=self.model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    stream=True,  # ← Changed to True for TTFT measurement
                )

                # Capture first chunk timestamp (TTFT)
                chunk_count = 0
                async for chunk in stream:
                    if chunk_count == 0:
                        first_token_ts = time.perf_counter()
                        rec.ttft_s = first_token_ts - arrival  # ← TTFT captured!

                    if chunk.choices[0].text:
                        output_text += chunk.choices[0].text
                    chunk_count += 1

                rec.completion_ts = time.perf_counter()
                rec.total_latency_s = rec.completion_ts - rec.arrival_ts

                # Calculate TPOT if we have completion tokens
                if rec.completion_tokens > 1 and first_token_ts:
                    generation_time = rec.completion_ts - first_token_ts
                    rec.tpot_ms = (generation_time / (rec.completion_tokens - 1)) * 1000

                # Parse final response (last chunk has usage info)
                rec.request_id = chunk.id if chunk else "unknown"
                rec.output = output_text
                rec.finish_reason = chunk.choices[0].finish_reason if chunk else None

                # Note: Usage info may not be in streaming chunks
                # May need separate /metrics scrape or count tokens client-side

            except Exception as e:
                rec.error_type = type(e).__name__
                rec.error = f"{type(e).__name__}: {e}"

        return rec

    async def aclose(self):
        """
        Closes the underlying asynchronous HTTP client used for sending requests.

        No input.

        No explicit return value.
        """
        try:
            await self.client.aclose()   # closes the underlying httpx.AsyncClient
        except Exception:
            pass
