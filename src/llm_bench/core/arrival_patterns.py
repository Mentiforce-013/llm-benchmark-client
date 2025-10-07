# core/arrival_patterns.py
"""
Request arrival pattern generators for load testing.

This module provides functions to generate request arrival patterns
for benchmarking LLM inference servers. Batching decisions are made
server-side; these functions only control WHEN requests arrive.
"""
import asyncio
import time
import numpy as np
from typing import AsyncIterator, List, Optional, Sequence


async def closed_loop_tasks(
    prompts: Sequence[str],
    iterations: int,
    client,
    max_tokens: int,
    tokens_counter,
):
    """
    Async generator yielding asyncio.Tasks in deterministic nested-loop order.

    This implements a closed-loop arrival pattern where requests are sent
    in a fixed sequence, cycling through prompts for a specified number of iterations.

    Args:
        prompts: Sequence of prompt strings to send
        iterations: Number of times to cycle through all prompts
        client: Client instance with send() method
        max_tokens: Maximum tokens to generate per request
        tokens_counter: Function to count tokens in a string

    Yields:
        asyncio.Task: Task for each request in sequence
    """
    pid = 0
    for _ in range(iterations):
        for p in prompts:
            task = asyncio.create_task(
                client.send(p, pid, max_tokens, tokens_counter)
            )
            yield task
            pid += 1


async def poisson_item_stream(
    prompts, rate, horizon_s=None, request_budget=None
):
    """
    Generate (prompt, pid) tuples according to Poisson arrival process.

    This implements an open-loop arrival pattern with exponentially distributed
    inter-arrival times, simulating realistic bursty traffic patterns.

    Args:
        prompts: List of prompts to cycle through
        rate: Average requests per second (lambda parameter)
        horizon_s: Optional time limit in seconds
        request_budget: Optional maximum number of requests

    Yields:
        tuple: (prompt_text, prompt_id) for each arrival
    """
    start = time.perf_counter()
    count = 0
    pid = 0
    n_prompts = len(prompts)

    while True:
        if horizon_s and (time.perf_counter() - start) >= horizon_s:
            break
        if request_budget and count >= request_budget:
            break

        inter_arrival = np.random.exponential(scale=1.0 / rate)
        await asyncio.sleep(inter_arrival)

        yield (prompts[pid % n_prompts], pid)
        pid += 1
        count += 1


async def poisson_request_stream(
    prompts: List[str],
    rate: float,
    client,
    max_tokens: int,
    tokens_counter,
    horizon_s: Optional[float] = None,
    request_budget: Optional[int] = None,
) -> AsyncIterator[asyncio.Task]:
    """
    Yield asyncio.Tasks that send requests according to Poisson arrival process.

    This combines Poisson arrival generation with task creation for convenience.
    Requests arrive with exponentially distributed inter-arrival times.

    Args:
        prompts: List of prompt strings
        rate: Average requests per second (lambda parameter)
        client: Client instance with send() method
        max_tokens: Maximum tokens to generate per request
        tokens_counter: Function to count tokens in a string
        horizon_s: Optional time limit in seconds
        request_budget: Optional maximum number of requests

    Yields:
        asyncio.Task: Task for each request according to Poisson process
    """
    start = time.perf_counter()
    count = 0
    pid = 0
    n_prompts = len(prompts)

    while True:
        if horizon_s and (time.perf_counter() - start) >= horizon_s:
            break
        if request_budget and count >= request_budget:
            break

        inter_arrival = np.random.exponential(scale=1.0 / rate)
        await asyncio.sleep(inter_arrival)

        p = prompts[pid % n_prompts]
        task = asyncio.create_task(
            client.send(p, pid, max_tokens, tokens_counter)
        )
        yield task

        pid += 1
        count += 1

