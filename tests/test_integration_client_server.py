"""Integration tests: End-to-end client invariants against mocked HTTP server.

These tests exercise that:
- _run drives closed-loop arrival with SSE streaming while capturing TTFT/latency
  and writing artifacts with expected schema.
- MetricsPoller scrapes Prometheus text and propagates GPU/KV aggregates into
  summaries and CSVs.
- Error paths (HTTP 500, timeouts) record failures without crashing runs.
- Plot toggles obey --no-plots and generate non-empty files when enabled.
All HTTP/model/GPU surfaces are mocked; no real network or GPU usage.
"""
import asyncio
import json
import time
from pathlib import Path
from unittest.mock import patch, MagicMock
from io import BytesIO

import pytest
import httpx
import pandas as pd
from pytest_httpx import HTTPXMock

pytestmark = pytest.mark.httpx_mock(
    assert_all_responses_were_requested=False,
    assert_all_requests_were_expected=False,
)

from llm_bench.cli.parser import build_parser, prepare_run
from llm_bench.cli.runner import _run
from llm_bench.analysis.schema import artifact_paths


# Constants for deterministic testing
TTFT_DELAY_S = 0.05  # Fixed delay before first token for TTFT simulation


def make_sse_streaming_response_bytes(text_parts: list[str], prompt_tokens: int = 10, completion_tokens: int = 20) -> bytes:
    """
    Create mock OpenAI completions streaming response in SSE format as bytes.
    
    Args:
        text_parts: List of text strings to stream (one per chunk)
        prompt_tokens: Token count for prompt (used in final chunk)
        completion_tokens: Token count for completion (used in final chunk)
    
    Returns:
        Complete SSE-formatted bytes string
    """
    chunks_bytes = []
    for i, text in enumerate(text_parts):
        chunk = {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": int(time.time()),
            "model": "test-model",
            "choices": [{
                "text": text,
                "index": 0,
                "finish_reason": None if i < len(text_parts) - 1 else "stop"
            }]
        }
        # Final chunk includes usage
        if i == len(text_parts) - 1:
            chunk["usage"] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        chunks_bytes.append(f"data: {json.dumps(chunk)}\n\n".encode())
    chunks_bytes.append(b"data: [DONE]\n\n")
    return b"".join(chunks_bytes)


def make_prometheus_metrics(kv_cache_ratio: float = 0.75, gpu_util: float = 85.0, gpu_mem_mb: float = 12000.0) -> str:
    """
    Create mock Prometheus text format metrics.
    
    Args:
        kv_cache_ratio: KV cache usage ratio
        gpu_util: GPU utilization percent
        gpu_mem_mb: GPU memory allocated in MB
    
    Returns:
        Prometheus text format string
    """
    return f"""# HELP vllm_kv_cache_usage_ratio KV cache usage ratio
# TYPE vllm_kv_cache_usage_ratio gauge
vllm_kv_cache_usage_ratio {kv_cache_ratio}

# HELP gpu_utilization_percent GPU utilization in percent
# TYPE gpu_utilization_percent gauge
gpu_utilization_percent {gpu_util}

# HELP gpu_memory_allocated_mb GPU memory allocated in MB
# TYPE gpu_memory_allocated_mb gauge
gpu_memory_allocated_mb {gpu_mem_mb}
"""


@pytest.fixture
def tmp_run_ctx(tmp_path):
    """Create a temporary run context with minimal workload."""
    parser = build_parser()
    args = parser.parse_args([
        "--outdir", str(tmp_path / "test_run"),
        "--workload", "demo", "--prompt-format", "raw",
        "--num-prompts", "2",
        "--iterations", "1",
        "--arrival", "closed",
        "--max-tokens", "10",
        "--max-concurrent", "4",
        "--no-plots",
        "--api-url", "http://test-server/v1",
        "--metrics-url", "http://test-server/metrics",
        "--metrics-interval", "0.1",  # Fast polling for tests
    ])
    return prepare_run(args)


@pytest.mark.asyncio
async def test_end_to_end_closed_loop(httpx_mock: HTTPXMock, tmp_run_ctx, tmp_path):
    """
    End-to-end test: closed-loop arrival, mocked completions stream.
    
    Expects:
    - 2 successful requests (2 prompts × 1 iteration)
    - TTFT > 0
    - All artifacts written with expected schema
    """
    # Mock /v1/completions endpoint with streaming SSE response
    # Note: We inject delay via asyncio.sleep in the handler to simulate TTFT
    async def streaming_handler(request: httpx.Request):
        # Inject delay before first chunk for TTFT simulation
        await asyncio.sleep(TTFT_DELAY_S)
        
        # Parse request to get prompt for token counting
        body = json.loads(request.content)
        prompt = body.get("prompt", "")
        prompt_tokens = len(prompt.split()) if prompt else 10
        
        # Create SSE streaming response as bytes
        sse_bytes = make_sse_streaming_response_bytes(
            ["Hello", " world", "!"],
            prompt_tokens=prompt_tokens,
            completion_tokens=3
        )
        
        return httpx.Response(
            200,
            content=sse_bytes,
            headers={"Content-Type": "text/event-stream"}
        )
    
    httpx_mock.add_callback(streaming_handler, url="http://test-server/v1/completions", method="POST", is_reusable=True)
    
    # Mock /metrics endpoint
    metrics_text = make_prometheus_metrics(kv_cache_ratio=0.75, gpu_util=85.0, gpu_mem_mb=12000.0)
    
    def metrics_handler(request: httpx.Request):
        return httpx.Response(200, content=metrics_text, headers={"Content-Type": "text/plain"})
    
    httpx_mock.add_callback(metrics_handler, url="http://test-server/metrics", method="GET")
    
    # Patch MetricsPoller's urllib.request.urlopen
    from urllib.request import urlopen, Request as URLRequest
    
    def mock_urlopen(req, timeout=None):
        if isinstance(req, URLRequest):
            url = req.full_url
        else:
            url = req
        if "metrics" in url:
            return BytesIO(metrics_text.encode("utf-8"))
        raise ValueError(f"Unexpected URL: {url}")
    
    with patch("llm_bench.telemetry.poller.urlopen", side_effect=mock_urlopen):
        # Run the benchmark (pytest-httpx will intercept httpx calls from OpenAI SDK)
        await _run(tmp_run_ctx)
    
    # Validate artifacts exist
    paths = artifact_paths(Path(tmp_run_ctx.outdir))
    
    assert paths["requests_jsonl"].exists(), "requests.jsonl should exist"
    assert paths["requests_csv"].exists(), "requests.csv should exist"
    assert paths["summary_json"].exists(), "summary.json should exist"
    assert paths["per_bin_summary_csv"].exists(), "per_bin_summary.csv should exist"
    assert paths["thr_lat_timeseries"].exists(), "throughput_latency_timeseries.csv should exist"
    
    # Validate requests.jsonl
    with open(paths["requests_jsonl"]) as f:
        requests = [json.loads(line) for line in f]
    assert len(requests) == 2, f"Expected 2 requests, got {len(requests)}"
    
    # Validate successful requests have TTFT > 0
    for req in requests:
        if req.get("error") is None:
            assert req.get("ttft_s") is not None, "TTFT should be set for successful requests"
            assert req["ttft_s"] >= TTFT_DELAY_S, f"TTFT should be >= {TTFT_DELAY_S}"
            assert req.get("total_latency_s") is not None, "Total latency should be set"
            assert req.get("completion_tokens") is not None, "Completion tokens should be set"
    
    # Validate summary.json
    with open(paths["summary_json"]) as f:
        summary = json.load(f)
    
    assert summary["requests_ok"] == 2
    assert summary["throughput_req_per_s"] > 0, "Throughput should be > 0"
    assert summary["throughput_tok_per_s"] > 0, "Token throughput should be > 0"
    assert "client_request_metrics" in summary
    assert "total_latency_s" in summary["client_request_metrics"]
    assert "p50" in summary["client_request_metrics"]["total_latency_s"]
    assert "p95" in summary["client_request_metrics"]["total_latency_s"]
    
    # Validate server metrics in summary
    assert "kv_metrics_aggregates" in summary
    assert "server_metrics_csv" in summary


@pytest.mark.asyncio
async def test_metrics_scraping(httpx_mock: HTTPXMock, tmp_run_ctx, tmp_path):
    """
    Test metrics scraping: mocked /metrics with GPU/KV metrics.
    
    Verifies:
    - MetricsPoller collects metrics from /metrics endpoint
    - kv_agg, gpu_util_mean/max, gpu_peak_mb populated in summary
    - server_metrics_timeseries.csv written
    """
    # Mock /v1/completions (minimal, just to complete the run)
    async def streaming_handler(request: httpx.Request):
        await asyncio.sleep(0.01)  # Small delay for TTFT
        sse_bytes = make_sse_streaming_response_bytes(["test"], prompt_tokens=5, completion_tokens=1)
        return httpx.Response(200, content=sse_bytes, headers={"Content-Type": "text/event-stream"})
    
    httpx_mock.add_callback(streaming_handler, url="http://test-server/v1/completions", method="POST", is_reusable=True)
    
    # Mock /metrics with specific values
    metrics_text = make_prometheus_metrics(kv_cache_ratio=0.85, gpu_util=90.0, gpu_mem_mb=15000.0)
    
    def metrics_handler(request: httpx.Request):
        return httpx.Response(200, content=metrics_text, headers={"Content-Type": "text/plain"})
    
    httpx_mock.add_callback(metrics_handler, url="http://test-server/metrics", method="GET")
    
    # Patch MetricsPoller
    from urllib.request import urlopen, Request as URLRequest
    
    def mock_urlopen(req, timeout=None):
        if isinstance(req, URLRequest):
            url = req.full_url
        else:
            url = req
        if "metrics" in url:
            return BytesIO(metrics_text.encode("utf-8"))
        raise ValueError(f"Unexpected URL: {url}")
    
    with patch("llm_bench.telemetry.poller.urlopen", side_effect=mock_urlopen):
        await _run(tmp_run_ctx)
    
    # Validate server metrics CSV exists
    paths = artifact_paths(Path(tmp_run_ctx.outdir))
    assert paths["server_metrics"].exists(), "server_metrics_timeseries.csv should exist"
    
    # Validate server metrics CSV has expected columns
    server_df = pd.read_csv(paths["server_metrics"])
    assert "t" in server_df.columns, "Time column should exist"
    assert server_df["vllm_kv_cache_usage_ratio"].eq(0.85).all()
    assert server_df["gpu_utilization_percent"].eq(90.0).all()
    
    # Validate summary.json has server metrics
    with open(paths["summary_json"]) as f:
        summary = json.load(f)
    
    assert summary["gpu_peak_memory_mb"] == 15000.0
    assert summary["gpu_util_mean_pct"] == 90.0
    assert summary["telemetry_available"]
    assert summary["kv_metrics_present"] == ["vllm_kv_cache_usage_ratio"]
    assert "server_metrics_csv" in summary
    assert summary["server_metrics_csv"] is not None


@pytest.mark.asyncio
async def test_error_path_500(httpx_mock: HTTPXMock, tmp_run_ctx, tmp_path):
    """
    Test error handling: mock /v1/completions returns 500.
    
    Expects:
    - Error records in err_df
    - Summary counts reflect failures
    """
    # Mock /v1/completions to return 500
    httpx_mock.add_response(
        status_code=500,
        json={"error": "Internal server error"},
        url="http://test-server/v1/completions",
        method="POST"
    )
    
    # Mock /metrics (still needed for MetricsPoller)
    metrics_text = make_prometheus_metrics()
    
    from urllib.request import urlopen, Request as URLRequest
    
    def mock_urlopen(req, timeout=None):
        if isinstance(req, URLRequest):
            url = req.full_url
        else:
            url = req
        if "metrics" in url:
            return BytesIO(metrics_text.encode("utf-8"))
        raise ValueError(f"Unexpected URL: {url}")
    
    with patch("llm_bench.telemetry.poller.urlopen", side_effect=mock_urlopen):
        # pytest-httpx will cause OpenAI SDK to raise an error for 500 status
        await _run(tmp_run_ctx)
    
    # Validate error handling
    paths = artifact_paths(Path(tmp_run_ctx.outdir))
    
    # Check requests.jsonl has error records
    with open(paths["requests_jsonl"]) as f:
        requests = [json.loads(line) for line in f]
    
    error_requests = [r for r in requests if r.get("error") is not None]
    assert len(error_requests) > 0, "Should have error records"
    
    # Validate summary.json reflects failures
    with open(paths["summary_json"]) as f:
        summary = json.load(f)
    
    assert summary["requests_failed"] > 0, "Should have failed requests"
    assert summary["requests_total"] == summary["requests_ok"] + summary["requests_failed"]


@pytest.mark.asyncio
async def test_error_path_timeout(httpx_mock: HTTPXMock, tmp_run_ctx, tmp_path):
    """
    Test error handling: network timeout.
    
    Expects:
    - Timeout errors captured in request records
    """
    # Mock /v1/completions to timeout
    httpx_mock.add_exception(
        httpx.TimeoutException("Request timed out"),
        url="http://test-server/v1/completions",
        method="POST"
    )
    
    # Mock /metrics
    metrics_text = make_prometheus_metrics()
    
    from urllib.request import urlopen, Request as URLRequest
    
    def mock_urlopen(req, timeout=None):
        if isinstance(req, URLRequest):
            url = req.full_url
        else:
            url = req
        if "metrics" in url:
            return BytesIO(metrics_text.encode("utf-8"))
        raise ValueError(f"Unexpected URL: {url}")
    
    with patch("llm_bench.telemetry.poller.urlopen", side_effect=mock_urlopen):
        # pytest-httpx will cause timeout exception
        await _run(tmp_run_ctx)
    
    # Validate timeout errors captured
    paths = artifact_paths(Path(tmp_run_ctx.outdir))
    with open(paths["requests_jsonl"]) as f:
        requests = [json.loads(line) for line in f]
    
    timeout_errors = [r for r in requests if "timeout" in str(r.get("error", "")).lower() or "TimeoutException" in str(r.get("error_type", ""))]
    assert len(timeout_errors) > 0, "Should have timeout error records"


@pytest.mark.asyncio
async def test_plots_disabled(httpx_mock: HTTPXMock, tmp_run_ctx, tmp_path):
    """
    Test that --no-plots prevents plot generation.
    
    Expects:
    - Plots directory should not exist when --no-plots is set
    """
    # Mock endpoints
    async def streaming_handler(request: httpx.Request):
        await asyncio.sleep(0.01)  # Small delay for TTFT
        sse_bytes = make_sse_streaming_response_bytes(["test"], prompt_tokens=5, completion_tokens=1)
        return httpx.Response(200, content=sse_bytes, headers={"Content-Type": "text/event-stream"})
    
    httpx_mock.add_callback(streaming_handler, url="http://test-server/v1/completions", method="POST", is_reusable=True)
    
    metrics_text = make_prometheus_metrics()
    
    from urllib.request import urlopen, Request as URLRequest
    
    def mock_urlopen(req, timeout=None):
        if isinstance(req, URLRequest):
            url = req.full_url
        else:
            url = req
        if "metrics" in url:
            return BytesIO(metrics_text.encode("utf-8"))
        raise ValueError(f"Unexpected URL: {url}")
    
    with patch("llm_bench.telemetry.poller.urlopen", side_effect=mock_urlopen):
        await _run(tmp_run_ctx)
    
    # Validate plots directory does not exist (--no-plots was set)
    paths = artifact_paths(Path(tmp_run_ctx.outdir))
    assert not paths["plots_dir"].exists(), "Plots directory should not exist with --no-plots"


@pytest.mark.asyncio
async def test_plots_enabled(httpx_mock: HTTPXMock, tmp_path):
    """
    Test that plots are generated when --no-plots is False.
    
    Expects:
    - Plot files exist and are non-empty
    """
    # Create context without --no-plots
    parser = build_parser()
    args = parser.parse_args([
        "--outdir", str(tmp_path / "test_run_plots"),
        "--workload", "demo", "--prompt-format", "raw",
        "--num-prompts", "2",
        "--iterations", "1",
        "--arrival", "closed",
        "--max-tokens", "10",
        "--max-concurrent", "4",
        # Note: --no-plots is NOT set
        "--api-url", "http://test-server/v1",
        "--metrics-url", "http://test-server/metrics",
        "--metrics-interval", "0.1",
    ])
    ctx = prepare_run(args)
    stale = Path(ctx.outdir) / "plots" / "old_run.png"
    stale.parent.mkdir()
    stale.write_bytes(b"old")
    
    # Mock endpoints
    async def streaming_handler(request: httpx.Request):
        await asyncio.sleep(0.01)  # Small delay for TTFT
        sse_bytes = make_sse_streaming_response_bytes(["test"], prompt_tokens=5, completion_tokens=1)
        return httpx.Response(200, content=sse_bytes, headers={"Content-Type": "text/event-stream"})
    
    httpx_mock.add_callback(streaming_handler, url="http://test-server/v1/completions", method="POST", is_reusable=True)
    
    metrics_text = make_prometheus_metrics()
    
    from urllib.request import urlopen, Request as URLRequest
    
    def mock_urlopen(req, timeout=None):
        if isinstance(req, URLRequest):
            url = req.full_url
        else:
            url = req
        if "metrics" in url:
            return BytesIO(metrics_text.encode("utf-8"))
        raise ValueError(f"Unexpected URL: {url}")
    
    with patch("llm_bench.telemetry.poller.urlopen", side_effect=mock_urlopen):
        await _run(ctx)
    
    # Validate plot files exist and are non-empty
    paths = artifact_paths(Path(ctx.outdir))
    assert paths["plots_dir"].exists(), "Plots directory should exist"
    report = paths["summary_md"].read_text(encoding="utf-8")
    assert "tpot_vs_prompt_len.png" not in report  # one output token per response
    assert "old_run.png" not in report
    for file in paths["plots_dir"].glob("*.png"):
        if file != stale:
            assert f"](plots/{file.name})" in report
    
    # Check expected plot files (may not all exist depending on data)
    plot_files = [
        paths["plot_ttft_vs_prompt"],
        paths["plot_cdf_total"],
        paths["plot_thr_vs_lat"],
        paths["plot_server_metrics"],
    ]
    
    for plot_file in plot_files:
        if plot_file.exists():
            assert plot_file.stat().st_size > 0, f"Plot file {plot_file.name} should be non-empty"

