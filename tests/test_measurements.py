"""Offline regressions for the public benchmark contract."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from llm_bench.analysis.metrics import per_bin_summary
from llm_bench.analysis.plots import build_throughput_latency_windows
from llm_bench.cli.parser import build_parser, prepare_run
from llm_bench.cli.runner import (
    RunTiming,
    _compute_summary_aggregates,
    _measurement_summary,
    _process_results_to_dataframes,
)
from llm_bench.loadgen.client import VLLMClient
from llm_bench.loadgen.records import RequestRecord
from llm_bench.loadgen.workload import load_prompts
from llm_bench.telemetry.poller import parse_prometheus_text


@pytest.mark.asyncio
@pytest.mark.parametrize("text,with_usage", [("reply", True), ("reply", False), ("  ", False)])
async def test_client_times_admission_and_first_visible_text(text, with_usage):
    semaphore = asyncio.Semaphore(0)
    client = VLLMClient("http://localhost/v1", "EMPTY", "test", semaphore, "run")
    now = 1.0

    async def chunks():
        nonlocal now
        for now, delta in [(4.0, ""), (5.0, "  "), (6.0, text)]:
            choice = SimpleNamespace(text=delta, finish_reason=None)
            yield SimpleNamespace(choices=[choice])
        now = 7.0
        if with_usage:
            usage = SimpleNamespace(prompt_tokens=9, completion_tokens=3)
            yield SimpleNamespace(choices=[], usage=usage)

    @asynccontextmanager
    async def stream():
        yield chunks()

    try:
        with patch("llm_bench.loadgen.client.time") as clock:
            clock.perf_counter.side_effect = lambda: now
            client.client.completions.create = AsyncMock(return_value=stream())
            task = asyncio.create_task(client.send("prompt", 0, 3))
            await asyncio.sleep(0)
            assert not task.done()
            now = 3.0
            semaphore.release()
            record = await task
    finally:
        await client.aclose()
    assert record.client_wait_s == 2
    assert record.total_latency_s == 4
    assert record.arrival_latency_s == 6
    if not text.strip():
        assert record.error_type == "EmptyCompletion"
        assert record.first_token_ts is None
        assert _process_results_to_dataframes([record])[0].empty
    else:
        assert record.error_type is None
        assert record.ttft_s == 3
    if with_usage:
        assert record.completion_tokens_source == "server_usage"
        assert record.total_tokens == 12
        assert record.tpot_s == 0.5
    else:
        assert record.completion_tokens is record.prompt_tokens is record.tpot_s is None
        assert record.completion_tokens_source == "missing"


def test_steady_window_excludes_warmup_cooldown_and_backlog():
    timing = RunTiming(start=0, cutoff=10, end=18)
    # [2, 9) includes only the two successes at 2 and 8.
    results = [
        RequestRecord(str(index), "model", "run", index, "prompt", 1,
                      completion_tokens=2, sent_ts=0, first_token_ts=0.5,
                      completion_ts=t, error_type="failed" if t == 4 else None)
        for index, t in enumerate([1, 2, 4, 8, 9, 11, 17])
    ]
    df, _ = _process_results_to_dataframes(results)
    summary = _measurement_summary(results, df, timing, SimpleNamespace(warmup_s=2, cooldown_s=1))
    assert summary["steady_duration_s"] == 7
    assert summary["steady_req_per_s"] == pytest.approx(2 / 7)
    assert summary["steady_lat_p95"] == pytest.approx(7.7)
    assert summary["drain_s"] == 8
    assert summary["outstanding_at_cutoff"] == 2
    pairs = build_throughput_latency_windows(
        df, window_s=5, start_ts=0, cutoff_ts=10, warmup_s=2, cooldown_s=1,
        min_points_per_bucket=1,
    )
    assert pairs["n"].sum() == 2
    assert pairs["req_per_s"].tolist() == pytest.approx([1 / 5, 1 / 2])


def test_missing_telemetry_and_usage_are_not_zero(tmp_path):
    ctx = prepare_run(build_parser().parse_args(["--outdir", str(tmp_path)]))
    results = [RequestRecord("1", "m", "r", 1, "prompt", None, completion_ts=3)]
    df, _ = _process_results_to_dataframes(results)
    summary = _compute_summary_aggregates(results, df, 4, pd.DataFrame({"t": [0]}), ctx)
    assert summary["server_csv_path"] is None
    assert summary["tok_per_s"] is None
    assert summary["token_sources"]["completion_tokens"]["missing"] == 1
    assert per_bin_summary(df).empty
    assert not (tmp_path / "server_metrics_timeseries.csv").exists()


def test_prometheus_keeps_labeled_series_and_gpu_availability_separate():
    metrics = parse_prometheus_text("""
# TYPE batching_scheduler_tensor_batch_size histogram
batching_scheduler_tensor_batch_size_bucket{le="2"} 4
batching_scheduler_tensor_batch_size_bucket{le="+Inf"} 5
batching_scheduler_tensor_batch_size_sum 10
batching_scheduler_tensor_batch_size_count 5
batching_scheduler_queue_length 0
batching_scheduler_gpu_memory_available 0
gpu_memory_allocated_mb 0
gpu_utilization_percent 0
vllm:kv_cache_usage_ratio{worker="0",model="tiny"} 0.1
vllm:kv_cache_usage_ratio{worker="1",model="tiny"} 0.2
""")
    assert metrics['batching_scheduler_tensor_batch_size_bucket{le="2"}'] == 4
    assert metrics['batching_scheduler_tensor_batch_size_bucket{le="+Inf"}'] == 5
    assert metrics["batching_scheduler_tensor_batch_size_sum"] == 10
    assert metrics["batching_scheduler_tensor_batch_size_count"] == 5
    assert metrics["batching_scheduler_queue_length"] == 0
    assert "gpu_memory_allocated_mb" not in metrics
    assert metrics["gpu_utilization_percent"] == 0
    assert metrics['vllm:kv_cache_usage_ratio{model="tiny",worker="0"}'] == 0.1
    assert metrics['vllm:kv_cache_usage_ratio{model="tiny",worker="1"}'] == 0.2


def test_file_filter_uses_requested_tokenizer(tmp_path):
    path = tmp_path / "prompts.txt"
    path.write_text("hello\nworld\n", encoding="utf-8")
    with patch("llm_bench.loadgen.workload.count_tokens", side_effect=[5, 9]) as counter:
        prompts = load_prompts(mode="file", workload_file=str(path), seed=1, num_prompts=5,
                               min_prompt_toks=4, max_prompt_toks=6, model="model")
    assert prompts == ["hello"]
    counter.assert_called_with("world", "model", None)
