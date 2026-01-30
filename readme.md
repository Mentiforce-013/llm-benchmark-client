# LLM Benchmark Harness

This project provides a comprehensive benchmarking tool for Large Language Models (LLMs), primarily designed to assess the performance of vLLM-based inference servers under various load conditions. It simulates diverse request patterns, collects detailed performance metrics, and generates rich reports and visualizations.

## Client Semantics

This repository is a **client-side load generator and analysis harness**.

- It generates request arrivals (closed-loop or Poisson).
- It sends those requests to a remote LLM server via HTTP.
- It records client-side timestamps and derives client-side latencies (TTFT, TPOT, total latency).
- It scrapes server `/metrics` for GPU + KV-cache telemetry and server-side metrics (queue time, service time).
- It aggregates results into CSV/JSON/plots for offline analysis.

It does **not**:
- Implement server-side batching or scheduling.
- Derive server-side metrics (queue time, service time) from client-side observations.

Client-side metrics (from RequestRecord):
- `sent_ts`: when the client sends the request
- `first_token_ts`: when the first token arrives (for TTFT calculation)
- `completion_ts`: when the response completes (for total latency calculation)
- `ttft_s`: time-to-first-token (derived: first_token_ts - sent_ts)
- `total_latency_s`: end-to-end latency (derived: completion_ts - sent_ts)
- `tpot_s`: time per output token (derived from generation time and token count)

Server-side metrics (from Prometheus scraping):
- Queue time, service time, GPU metrics, KV-cache metrics

## Key Features

*   **Flexible Workloads**: Supports a variety of prompt sources including predefined demo prompts, short/long/mixed synthetic prompts, file-based prompts, and prompts sampled from open datasets like WikiText and LAMBADA.
*   **Load Generation**: Implements both closed-loop (fixed iterations per prompt) and open-loop (Poisson arrival process) request generation strategies to simulate different traffic patterns.
*   **Detailed Performance Metrics**: Automatically collects critical client-side metrics for each request, such as Time to First Token (TTFT), Time per Output Token (TPOT), and total end-to-end latency. Server-side metrics (queuing time, service time) are available via Prometheus scraping.
*   **System Telemetry**: Integrates with `pynvml` for real-time GPU monitoring (peak memory usage, utilization) and scrapes Prometheus-style endpoints for vLLM server-specific metrics (e.g., KV cache usage ratio).
*   **Comprehensive Reporting**: Generates raw request logs in JSONL and CSV formats, aggregated summary reports in JSON and Markdown, and per-prompt-length bin summaries.
*   **Advanced Visualization**: Produces a suite of plots including latency vs. prompt length, Cumulative Distribution Functions (CDFs) for TTFT and total latency, server metrics time-series, throughput vs. latency scatter plots, and capacity curves for sweep experiments.
*   **Sweep Capabilities**: Enables running multiple experiments across a range of request rates (λ requests/second) and repetitions, aggregating results to analyze system capacity and performance envelopes.

## Project Structure

*   `llm_bench/loadgen/records.py`: Defines the `RequestRecord` dataclass for storing per-request metrics with OpenAI-style usage and timing semantics.
*   `llm_bench/loadgen/client.py`: Contains `VLLMClient` responsible for sending requests to the LLM API and streaming responses, recording client-side timestamps.
*   `llm_bench/loadgen/workload.py`: Responsible for loading and generating prompts based on specified modes (e.g., "demo", "wikitext", "file").
*   `llm_bench/loadgen/arrival_patterns.py`: Implements arrival pattern generators (closed-loop, Poisson) for load testing.
*   `llm_bench/cli/parser.py`: Handles command-line argument parsing and the initialization of `RunContext` for each benchmark execution.
*   `llm_bench/cli/runner.py`: The main orchestration logic for a single benchmark run, managing workload generation, client interactions, metric collection, and report generation.
*   `llm_bench/cli/sweep.py`: Manages the execution of multiple benchmark runs as part of a sweep, aggregating results across different load parameters.
*   `llm_bench/analysis/metrics.py`: Contains utility functions for calculating statistical percentiles and summarizing performance metrics by prompt token length bins.
*   `llm_bench/analysis/plots.py`: Implements all plotting functions to visualize benchmark results and system telemetry.
*   `llm_bench/analysis/reports.py`: Provides functions for writing various types of reports, including JSON, JSONL, CSV, and Markdown summaries.
*   `llm_bench/analysis/schema.py`: Defines canonical request schema (`REQUESTS_COLUMNS`) and artifact naming conventions.
*   `llm_bench/telemetry/poller.py`: Contains `MetricsPoller` class for scraping server-side Prometheus metrics.

## Installation

### Option 1: Install as a Package (Recommended)

Install the package in editable mode so you can run it from anywhere:

```bash
cd llm-benchmark-client
source .venv/bin/activate  # or activate your venv
pip install -e .
```

After installation, you can run benchmarks using:

```bash
llm-bench --api-url http://localhost:8000/v1 --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --lambda-rps 5.0 --horizon-s 120 --max-concurrent 64 --workload demo --outdir my_benchmark_run
```

### Option 2: Run Without Installation

If you don't want to install the package, you can run it directly as a module:

```bash
cd llm-benchmark-client
source .venv/bin/activate  # or activate your venv
python -m llm_bench --api-url http://localhost:8000/v1 --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --lambda-rps 5.0 --horizon-s 120 --max-concurrent 64 --workload demo --outdir my_benchmark_run
```

**Note:** When running without installation, ensure you're in the `llm-benchmark-client` directory or have the `src/` directory in your Python path.

## How to Run

**Example: Running a demo workload with Poisson arrivals:**

```bash
# If installed:
llm-bench --api-url http://localhost:8000/v1 --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --lambda-rps 5.0 --horizon-s 120 --max-concurrent 64 --workload demo --outdir my_benchmark_run

# Or without installation:
python -m llm_bench --api-url http://localhost:8000/v1 --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --lambda-rps 5.0 --horizon-s 120 --max-concurrent 64 --workload demo --outdir my_benchmark_run
```

This command will:
*   Target an LLM API at `http://localhost:8000/v1`.
*   Use `TinyLlama/TinyLlama-1.1B-Chat-v1.0` as the model.
*   Generate requests at an average rate of 5 requests per second (Poisson arrival).
*   Run for 120 seconds.
*   Allow up to 64 concurrent requests.
*   Use prompts from the "demo" workload.
*   Save all outputs (CSV, JSON, plots, Markdown report) to the `my_benchmark_run` directory.

Refer to `llm-bench --help` or `python -m llm_bench --help` for a full list of available arguments and options.

## Artifact Outputs

Each run writes a self-contained output directory (default: `runs/<run_id>`). Key files:

- `requests.jsonl`: one JSON record per request (see `RequestRecord` fields).
- `requests.csv`: same records as CSV for analysis in pandas/Excel.
- `summary.json`: aggregate metrics (throughput, percentiles, request counts, KV/cache stats if available).
- `summary.md`: human-readable report with tables and plot links.
- `per_bin_summary.csv`: aggregates by prompt length bins.
- `throughput_latency_timeseries.csv`: windowed throughput/latency time series.
- `server_metrics_timeseries.csv`: scraped `/metrics` time series (if enabled).
- `plots/`: latency-vs-prompt, CDFs, throughput/latency, KV cache plots.

Sweep runs (when `--sweep` is used) write an aggregate directory (default: `sweep_runs/`):

- `sweep_raw.csv`: one row per (λ, repeat) run, including throughput, total latency p50/p95/p99, and TTFT/TPOT mean/p50/p95/p99.
- `sweep_summary.csv`: mean/std per λ across repeats for those metrics.
- `capacity_curve.png`: capacity curve plot derived from sweep summary.
- `lambda{λ}_rep{r}/`: per-run artifacts as listed above.

## Random Prompt Selection and Poisson Arrival

When using Poisson arrivals (`--arrival poisson`), inter-arrival times follow an exponential distribution (Poisson process). Prompt selection is randomized per arrival and is reproducible when `--seed` is set.

Key points:
- `--seed` seeds the RNG used for Poisson inter-arrival timing and per-request prompt selection.
- Prompt lists are shuffled deterministically during workload preparation, then sampled randomly for each Poisson arrival.
- Closed-loop arrivals (`--arrival closed`) iterate deterministically through prompts.
