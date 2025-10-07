# llm_bench/core/records.py
from dataclasses import dataclass
from typing import Optional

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
    # batch
    batch_id: Optional[int] = None
    batch_size: Optional[int] = None
    flush_reason: Optional[str] = None