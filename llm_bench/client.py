import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Protocol, List, Optional
from openai import AsyncOpenAI

@dataclass
class RequestRecord:
    # identity
    run_id: str
    request_id: str
    prompt_id: int
    prompt: str
    # token counts
    prompt_tokens: int
    completion_tokens: int = 0
    total_tokens: Optional[int] = None
    # timestamps (perf counter, seconds)
    arrival_ts: float = 0.0
    enqueue_ts: Optional[float] = None
    scheduled_arrival_ts: float | None = None  # Poisson scheduled time
    admitted_ts: float | None = None           # when put into client queue
    interarrival_ts: float | None = None
    first_token_ts: Optional[float] = None
    last_token_ts: Optional[float] = None
    completion_ts: Optional[float] = None
    # derived
    ttft_s: Optional[float] = None
    tpot_ms: Optional[float] = None
    total_latency_s: Optional[float] = None
    queue_s: Optional[float] = None
    service_s: Optional[float] = None
    # results
    output: str = ""
    http_status: Optional[int] = None
    finish_reason: Optional[str] = None
    error_type: Optional[str] = None
    error: Optional[str] = None
    concurrency_at_arrival: Optional[int] = None

class BackendClient(Protocol):
    async def send(self, prompt: str, prompt_id: int, max_tokens: int, tokens_counter) -> RequestRecord: ...

class VLLMClient:
    def __init__(self, api_url: str, api_key: str, model: str, semaphore: asyncio.Semaphore, run_id: str):
        self.client = AsyncOpenAI(base_url=api_url, api_key=api_key)
        self.model = model
        self.sem = semaphore
        self.run_id = run_id

    async def send(self, prompt: str, prompt_id: int, max_tokens: int, tokens_counter) -> RequestRecord:
        """
        Sends a single prompt to the LLM and records performance metrics.
        It manages the request lifecycle from arrival to completion, including streaming response handling.

        prompt (str): The text prompt to send to the LLM.
        prompt_id (int): An identifier for the prompt.
        max_tokens (int): The maximum number of tokens to generate for the completion.
        tokens_counter (Callable[[str], int]): A function to count tokens in a given string.

        Return (RequestRecord): A dataclass instance containing all collected metrics and results for this request.
        """
        arrival = time.perf_counter()
        rec = RequestRecord(
            run_id=self.run_id,
            request_id=uuid.uuid4().hex,
            prompt_id=prompt_id,
            prompt=prompt,
            prompt_tokens=tokens_counter(prompt),
            arrival_ts=arrival,
            concurrency_at_arrival=self.sem._value if hasattr(self.sem, "_value") else None,
        )
        async with self.sem:
            rec.enqueue_ts = time.perf_counter()
            try:
                resp = await self.client.completions.create(
                    model=self.model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    stream=True,
                )
                async for chunk in resp:
                    if rec.first_token_ts is None:
                        rec.first_token_ts = time.perf_counter()
                        rec.ttft_s = rec.first_token_ts - rec.enqueue_ts
                    token_text = chunk.choices[0].text
                    if token_text:
                        rec.output += token_text
                        rec.completion_tokens += 1
                        rec.last_token_ts = time.perf_counter()
                    try:
                        rec.finish_reason = rec.finish_reason or chunk.choices[0].finish_reason
                    except Exception:
                        pass
                end_t = rec.last_token_ts or time.perf_counter()
                rec.completion_ts = end_t
                rec.total_tokens = rec.prompt_tokens + rec.completion_tokens
                rec.total_latency_s = end_t - rec.arrival_ts
                rec.service_s = end_t - rec.enqueue_ts
                rec.queue_s = rec.enqueue_ts - rec.arrival_ts
                if rec.completion_tokens > 1 and rec.first_token_ts:
                    rec.tpot_ms = ((end_t - rec.first_token_ts) / (rec.completion_tokens - 1)) * 1000.0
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
