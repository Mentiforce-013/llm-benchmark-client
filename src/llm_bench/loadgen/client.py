"""Measure local admission, dispatch and streamed completion on one clock."""

import asyncio
import time
import uuid
from typing import Protocol

from openai import AsyncOpenAI

from llm_bench.loadgen.records import RequestRecord


class BackendClient(Protocol):
    async def send(self, prompt: str, prompt_id: int, max_tokens: int) -> RequestRecord: ...


class VLLMClient:
    def __init__(self, api_url: str, api_key: str, model: str, semaphore: asyncio.Semaphore,
                 run_id: str, retry_attempts: int = 1, *, add_special_tokens: bool = True):
        self.client = AsyncOpenAI(base_url=api_url, api_key=api_key, max_retries=retry_attempts - 1)
        self.model = model
        self.sem = semaphore
        self.run_id = run_id
        self.in_flight = 0
        self.add_special_tokens = add_special_tokens

    async def tokenize(self, prompt: str) -> list[int]:
        result = await self.client.post("/tokenize", cast_to=dict[str, object], body={
            "model": self.model, "prompt": prompt, "add_special_tokens": self.add_special_tokens,
        })
        return result["tokens"]

    async def send(self, prompt: str, prompt_id: int, max_tokens: int,
                   *, arrival_ts: float | None = None) -> RequestRecord:
        """Measure dispatch to first visible text independently of admission delay."""
        rec = RequestRecord(
            arrival_ts=time.perf_counter() if arrival_ts is None else arrival_ts,
            request_id=str(uuid.uuid4()), model=self.model, run_id=self.run_id,
            prompt_id=prompt_id, prompt=prompt, prompt_tokens=None,
            concurrency_at_arrival=self.in_flight,
        )
        async with self.sem:
            self.in_flight += 1
            output = []
            try:
                rec.sent_ts = time.perf_counter()
                stream = await self.client.completions.create(
                    model=self.model, prompt=prompt, max_tokens=max_tokens, stream=True,
                    temperature=0,
                    extra_body={"stream_options": {"include_usage": True},
                                "add_special_tokens": self.add_special_tokens},
                )
                async with stream as chunks:
                    async for chunk in chunks:
                        if chunk.choices:
                            choice = chunk.choices[0]
                            if choice.text:
                                if rec.first_token_ts is None and choice.text.strip():
                                    rec.first_token_ts = time.perf_counter()
                                output.append(choice.text)
                            if choice.finish_reason:
                                rec.finish_reason = choice.finish_reason
                        usage = getattr(chunk, "usage", None)
                        if usage is not None:
                            # Never silently substitute word counts for token usage.
                            if usage.prompt_tokens is not None:
                                rec.prompt_tokens = usage.prompt_tokens
                                rec.prompt_tokens_source = "server_usage"
                            if usage.completion_tokens is not None:
                                rec.completion_tokens = usage.completion_tokens
                                rec.completion_tokens_source = "server_usage"
                if rec.first_token_ts is None:
                    rec.error_type = "EmptyCompletion"
                    rec.error = "The stream ended without visible text."
            except Exception as exc:
                rec.error_type = type(exc).__name__
                rec.error = f"{rec.error_type}: {exc}"
                rec.http_status = getattr(exc, "status_code", None)
            finally:
                rec.completion_ts = time.perf_counter()
                self.in_flight -= 1

        rec.output = "".join(output)
        rec.__post_init__()
        return rec

    async def aclose(self):
        await self.client.close()
