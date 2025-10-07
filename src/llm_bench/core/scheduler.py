# core/scheduler.py
import asyncio, time
import numpy as np
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Sequence

@dataclass
class BatchMeta:
    batch_id: int
    batch_size: int
    flush_reason: str  # "size" | "timeout"

async def closed_loop_tasks(
    prompts: Sequence[str],
    iterations: int,
    client,
    max_tokens: int,
    tokens_counter,
):
    """
    Async generator yielding asyncio.Tasks in deterministic nested-loop order.
    """
    pid = 0
    for _ in range(iterations):
        for p in prompts:
            task = asyncio.create_task(
                client.send(p, pid, max_tokens, tokens_counter)
            )
            yield task
            pid += 1

async def naive_batch_scheduler(
    source_iter,  # async iterator yielding (prompt, pid) OR task factories – phase-3+ will generalize
    batch_size: int,
    max_wait_ms: int,
):
    """
    Wrap an async iterator of items and flush batches by size or timeout.
    Yields (BatchMeta, batch_items).
    """
    assert batch_size > 1
    batch = []
    batch_id = 1
    timer_task = None

    async def start_timer():
        if max_wait_ms <= 0:
            return None
        return asyncio.create_task(asyncio.sleep(max_wait_ms / 1000.0))

    async for item in source_iter:
        # start timer on first item
        if not batch:
            timer_task = await start_timer()
        batch.append(item)

        # flush by size
        if len(batch) >= batch_size:
            if timer_task:
                timer_task.cancel()
            meta = BatchMeta(batch_id=batch_id, batch_size=len(batch), flush_reason="size")
            yield (meta, batch)
            batch = []
            batch_id += 1
            timer_task = None
            continue

        # check timeout non-blockingly
        if timer_task and timer_task.done():
            meta = BatchMeta(batch_id=batch_id, batch_size=len(batch), flush_reason="timeout")
            yield (meta, batch)
            batch = []
            batch_id += 1
            timer_task = None

    # flush any remainder
    if batch:
        if timer_task:
            timer_task.cancel()
        meta = BatchMeta(batch_id=batch_id, batch_size=len(batch), flush_reason="timeout" if max_wait_ms > 0 else "size")
        yield (meta, batch)

async def poisson_item_stream(
    prompts, rate, horizon_s=None, request_budget=None
):
    import time, numpy as np, asyncio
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
    Yield asyncio.Tasks that send requests according to a Poisson arrival process
    (exponential inter-arrival times with mean 1/rate). Stops by horizon or budget.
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
