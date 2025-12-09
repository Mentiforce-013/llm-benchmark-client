"""
HTTP client for sending requests to OpenAI-compatible LLM inference servers.

This module implements the client-side request sending logic, including:
- Timestamp recording (sent_ts, first_token_ts, completion_ts)
- Token count extraction from API responses
- Error handling and request record creation
"""
import asyncio
import time
import uuid
from typing import Protocol, Optional
from openai import AsyncOpenAI

from llm_bench.loadgen.records import RequestRecord

class BackendClient(Protocol):
    async def send(self, prompt: str, prompt_id: int, max_tokens: int) -> RequestRecord: ...

class VLLMClient:
    def __init__(self, api_url: str, api_key: str, model: str, semaphore: asyncio.Semaphore, run_id: str):
        self.client = AsyncOpenAI(base_url=api_url, api_key=api_key)
        self.model = model
        self.sem = semaphore
        self.run_id = run_id

    async def send(self, prompt: str, prompt_id: int, max_tokens: int) -> RequestRecord:
        """
        Send a request to the LLM server and record timing/metrics.
        
        Returns a RequestRecord with client-side timestamps and token counts.
        """
        # Record when we send the request (client-side)
        sent_ts = time.perf_counter()
        
        # Initialize record with known fields
        rec = RequestRecord(
            request_id=str(uuid.uuid4()),  # Generate client-side request ID
            model=self.model,
            run_id=self.run_id,
            prompt_id=prompt_id,
            prompt=prompt,
            prompt_tokens=len(prompt.split()),  # TODO: Use proper tokenizer when available
            sent_ts=sent_ts,
            concurrency_at_arrival=self.sem._value if hasattr(self.sem, "_value") else None,
        )
        
        async with self.sem:
            try:
                # Enable streaming to capture TTFT
                stream = await self.client.completions.create(
                    model=self.model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    stream=True,
                )

                output_chunks = []
                first_token_ts = None
                last_chunk = None

                # Process streaming chunks
                async for chunk in stream:
                    # Capture first chunk timestamp (TTFT)
                    if first_token_ts is None:
                        first_token_ts = time.perf_counter()
                        rec.first_token_ts = first_token_ts

                    # Accumulate text output
                    if chunk.choices and chunk.choices[0].text:
                        output_chunks.append(chunk.choices[0].text)
                    
                    # Keep track of last chunk for token counts
                    last_chunk = chunk
                
                # Record completion timestamp
                completion_ts = time.perf_counter()
                rec.completion_ts = completion_ts
                rec.output = "".join(output_chunks)
                
                # Extract token counts from the last chunk (OpenAI API includes usage in final chunk)
                if last_chunk and hasattr(last_chunk, 'usage'):
                    usage = last_chunk.usage
                    if usage:
                        rec.completion_tokens = getattr(usage, 'completion_tokens', None)
                        # If prompt_tokens wasn't set properly, try to get it from usage
                        if rec.prompt_tokens == len(prompt.split()) and hasattr(usage, 'prompt_tokens'):
                            rec.prompt_tokens = usage.prompt_tokens
                        if hasattr(usage, 'total_tokens'):
                            rec.total_tokens = usage.total_tokens
                
                # If we didn't get token counts from the API, estimate from output
                if rec.completion_tokens is None and rec.output:
                    rec.completion_tokens = len(rec.output.split())  # TODO: Use proper tokenizer

            except Exception as e:
                rec.error_type = type(e).__name__
                rec.error = f"{type(e).__name__}: {e}"
            
            # Compute derived fields (ttft_s, total_latency_s, tpot_s)
            rec.__post_init__()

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
