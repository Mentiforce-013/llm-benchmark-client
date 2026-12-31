"""
Canonical per-request record schema aligned with OpenAI-style usage and timing.

This is the authoritative schema for client-side request records. All request
persistence and analysis code should use this schema as the single source of truth.
"""
from dataclasses import dataclass, fields
from typing import Optional

@dataclass
class RequestRecord:
    """
    Canonical per-request record with OpenAI-style usage and timing semantics.
    
    Timestamps are recorded on the client side:
    - arrival_ts: when the client schedules the request
    - sent_ts: dispatch to the SDK after acquiring a concurrency slot
    - first_token_ts: when the first non-whitespace text arrives, else None
    - completion_ts: when the response fully completes
    
    Derived metrics:
    - ttft_s: first_token_ts - sent_ts (if both are set)
    - total_latency_s: completion_ts - sent_ts (if both are set)
    - tpot_s: time per output token (computed if first_token_ts and completion_tokens are available)
    """
    # Identity and context
    request_id: str | int
    model: str
    run_id: str  # Keep for run grouping
    prompt_id: int  # Keep for prompt tracking
    
    # Workload
    prompt: str
    
    # Token usage (OpenAI-style)
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    
    # Timestamps (client-side, seconds on the monotonic performance clock)
    sent_ts: float = 0.0
    first_token_ts: Optional[float] = None
    completion_ts: Optional[float] = None
    
    # Derived latency metrics (seconds)
    ttft_s: Optional[float] = None  # time-to-first-token
    total_latency_s: Optional[float] = None  # end-to-end latency
    tpot_s: Optional[float] = None
    
    # Results
    output: str = ""
    error: Optional[str] = None
    
    # Optional metadata (keep for compatibility but not part of canonical schema)
    http_status: Optional[int] = None
    finish_reason: Optional[str] = None
    error_type: Optional[str] = None
    concurrency_at_arrival: Optional[int] = None
    arrival_ts: Optional[float] = None
    client_wait_s: Optional[float] = None
    arrival_latency_s: Optional[float] = None
    prompt_tokens_source: str = "missing"
    completion_tokens_source: str = "missing"

    def __post_init__(self):
        """
        Compute derived fields from timestamps.
        """
        if self.arrival_ts is not None:
            self.client_wait_s = self.sent_ts - self.arrival_ts
            if self.completion_ts is not None:
                self.arrival_latency_s = self.completion_ts - self.arrival_ts
        # Compute ttft_s if we have both sent_ts and first_token_ts
        if self.first_token_ts is not None and self.sent_ts is not None:
            self.ttft_s = self.first_token_ts - self.sent_ts
        
        # Compute total_latency_s if we have both sent_ts and completion_ts
        if self.completion_ts is not None and self.sent_ts is not None:
            self.total_latency_s = self.completion_ts - self.sent_ts
        
        # Compute total_tokens if we have both prompt and completion tokens
        if self.total_tokens is None:
            if self.prompt_tokens is not None and self.completion_tokens is not None:
                self.total_tokens = self.prompt_tokens + self.completion_tokens
        
        # Compute tpot_s if we have first_token_ts, completion_ts, and completion_tokens
        if self.tpot_s is None and self.first_token_ts is not None and self.completion_ts is not None:
            if self.completion_tokens is not None and self.completion_tokens > 1:
                gen_time = self.completion_ts - self.first_token_ts
                self.tpot_s = gen_time / max(self.completion_tokens - 1, 1)

    @classmethod
    def csv_columns(cls) -> list[str]:
        """
        Returns the field names in the order they appear in the dataclass.
        This ensures CSV columns align with RequestRecord fields.
        """
        return [f.name for f in fields(cls)]
