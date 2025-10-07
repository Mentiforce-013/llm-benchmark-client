# LLM Benchmark Harness

This project provides a comprehensive benchmarking tool for Large Language Models (LLMs), primarily designed to assess the performance of vLLM-based inference servers under various load conditions. It simulates diverse request patterns, collects detailed performance metrics, and generates rich reports and visualizations.

## Key Features

*   **Flexible Workloads**: Supports a variety of prompt sources including predefined demo prompts, short/long/mixed synthetic prompts, file-based prompts, and prompts sampled from open datasets like WikiText and LAMBADA.
*   **Load Generation**: Implements both closed-loop (fixed iterations per prompt) and open-loop (Poisson arrival process) request generation strategies to simulate different traffic patterns.
*   **Detailed Performance Metrics**: Automatically collects critical metrics for each request, such as Time to First Token (TTFT), Time per Output Token (TPOT), total end-to-end latency, queuing time, and service time.
*   **System Telemetry**: Integrates with `pynvml` for real-time GPU monitoring (peak memory usage, utilization) and scrapes Prometheus-style endpoints for vLLM server-specific metrics (e.g., KV cache usage ratio).
*   **Comprehensive Reporting**: Generates raw request logs in JSONL and CSV formats, aggregated summary reports in JSON and Markdown, and per-prompt-length bin summaries.
*   **Advanced Visualization**: Produces a suite of plots including latency vs. prompt length, Cumulative Distribution Functions (CDFs) for TTFT and total latency, server metrics time-series, throughput vs. latency scatter plots, and capacity curves for sweep experiments.
*   **Sweep Capabilities**: Enables running multiple experiments across a range of request rates (λ requests/second) and repetitions, aggregating results to analyze system capacity and performance envelopes.

## Project Structure

*   `llm_bench/client.py`: Defines the `RequestRecord` dataclass for storing per-request metrics and the `VLLMClient` responsible for sending requests to the LLM API and streaming responses.
*   `llm_bench/cli.py`: Handles command-line argument parsing and the initialization of `RunContext` for each benchmark execution.
*   `llm_bench/metrics.py`: Contains utility functions for calculating statistical percentiles and summarizing performance metrics by prompt token length bins.
*   `llm_bench/plots.py`: Implements all plotting functions to visualize benchmark results and system telemetry.
*   `llm_bench/reports.py`: Provides functions for writing various types of reports, including JSON, JSONL, CSV, and Markdown summaries.
*   `llm_bench/runner.py`: The main orchestration logic for a single benchmark run, managing workload generation, client interactions, metric collection, and report generation.
*   `llm_bench/sweep.py`: Manages the execution of multiple benchmark runs as part of a sweep, aggregating results across different load parameters.
*   `llm_bench/telemetry.py`: Contains classes (`GPUPeakWatcher`, `MetricsPoller`) for monitoring GPU statistics and scraping server-side Prometheus metrics.
*   `llm_bench/workload.py`: Responsible for loading and generating prompts based on specified modes (e.g., "demo", "wikitext", "file").

## How to Run

To run a benchmark, you can use the `llm_bench` module directly. Ensure you have the required dependencies installed (typically via `pip install -r requirements.txt`).

**Example: Running a demo workload with Poisson arrivals:**

```bash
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

Refer to `python -m llm_bench --help` for a full list of available arguments and options.
