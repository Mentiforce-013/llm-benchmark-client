"""
Entry point for the client-side load generator.

This module wires together:
- workload loading
- arrival patterns
- client HTTP sending
- telemetry polling
- analysis and reporting

It does NOT implement server-side batching or scheduling.
"""

import asyncio, os
from pathlib import Path
import pandas as pd
import numpy as np, time
from llm_bench.cli.parser import build_parser, prepare_run
from llm_bench.loadgen.workload import load_prompts
from llm_bench.loadgen.client import VLLMClient
from llm_bench.telemetry.server import MetricsPoller
from llm_bench.analysis.metrics import percentiles, per_bin_summary
from llm_bench.analysis.plots import build_throughput_latency_windows, generate_benchmark_plots
from llm_bench.analysis.reports import write_json, write_jsonl, write_requests_csv, write_markdown_summary
from llm_bench.analysis.schema import artifact_paths
# Token counting is now handled client-side in RequestRecord creation
# from llm_bench.utils.tokens import count_tokens  # Not needed for client.send() anymore
from llm_bench.loadgen.arrival_patterns import poisson_item_stream, closed_loop_tasks
from llm_bench.loadgen.records import RequestRecord
from llm_bench.version import SCHEMA_VERSION

from .sweep import run_sweep

async def _setup_run_components(args, ctx):
    """
    Sets up prompts, client, semaphore, and token counter for a benchmark run.
    """
    prompts = load_prompts(
        mode=args.workload,
        workload_file=args.workload_file,
        seed=args.seed,
        num_prompts=args.num_prompts,
        min_prompt_toks=args.min_prompt_toks,
        max_prompt_toks=args.max_prompt_toks,
        dataset_split=getattr(args, "dataset_split", None),
        model=getattr(args, "model", None),
        backend=getattr(args, "backend", None),
    )
    sem = asyncio.Semaphore(args.max_concurrent)
    client = VLLMClient(args.api_url, args.api_key, args.model, sem, ctx.run_id)
    return prompts, sem, client

async def _start_telemetry_watchers(args):
    """
    Initializes and starts server metrics watcher.

    Note: GPU metrics are now obtained by scraping the server's /metrics endpoint,
    not via direct hardware access. This decouples the client from server hardware.
    """
    metrics_poller = MetricsPoller(args.metrics_url, args.metrics_interval)
    metrics_poller.start()
    return metrics_poller

async def _execute_load_test(args, prompts, client):
    """
    Client-side load test execution.

    Semantics:
    - Arrival timing is controlled by arrival patterns (closed_loop_tasks or
    poisson_item_stream).
    - Concurrency is limited ONLY by an asyncio.Semaphore inside VLLMClient.
    - The client does NOT implement batching or scheduling; the server (vLLM)
    is responsible for those concerns.
    """
    tasks = []
    wall_start = pd.Timestamp.utcnow().timestamp()

    if args.arrival == "closed":
        async for task in closed_loop_tasks(
            prompts=prompts,
            iterations=args.iterations,
            client=client,
            max_tokens=args.max_tokens,
        ):
            tasks.append(task)
    elif args.arrival == "poisson":

        item_iter = poisson_item_stream(
        prompts,
        rate=args.lambda_rps,
        horizon_s=args.horizon_s if args.horizon_s > 0 else None,
        request_budget=args.request_budget if args.request_budget > 0 else None,
        )

        # SIMPLIFIED: No batching simulation - server handles batching
        async for p, pid in item_iter:
            task = asyncio.create_task(client.send(p, pid, args.max_tokens))
            tasks.append(task)

    results = await asyncio.gather(*tasks)

    wall_end = pd.Timestamp.utcnow().timestamp()
    return results, wall_start, wall_end

async def _stop_telemetry_watchers(metrics_poller):
    """
    Stops server metrics watcher and retrieves server metrics data.

    GPU metrics are included in server_df (scraped from server's /metrics endpoint).
    """
    server_df = metrics_poller.stop_to_df()
    return server_df

def _persist_request_data(ctx, results):
    """
    Persists individual request records to JSONL and CSV files.
    """

    paths = artifact_paths(Path(ctx.outdir))  # central names
    write_jsonl(str(paths["requests_jsonl"]), [r.__dict__ for r in results])

    # Derive CSV columns from RequestRecord to ensure alignment
    csv_cols = RequestRecord.csv_columns()

    write_requests_csv(str(paths["requests_csv"]), [r.__dict__ for r in results], csv_cols)

def _process_results_to_dataframes(results):
    """
    Converts raw request results into DataFrames for successful and errored requests.
    """
    df = pd.DataFrame([r.__dict__ for r in results if not r.error_type])
    err_df = pd.DataFrame([r.__dict__ for r in results if r.error_type])
    return df, err_df

def _calculate_throughput_latency_windows(df, args, ctx):
    """
    Computes and saves paired throughput and latency statistics over time windows.
    """
    pairs = build_throughput_latency_windows(
        df,
        window_s=args.window_s,
        warmup_s=float(args.warmup_s),
        cooldown_s=float(args.cooldown_s),
        min_points_per_bucket=5
    )
    paths = artifact_paths(Path(ctx.outdir))
    pairs_csv_path = str(paths["thr_lat_timeseries"])
    if not pairs.empty:
        pairs.to_csv(pairs_csv_path, index=False)
    return pairs

def _compute_summary_aggregates(results, df, wall_seconds, server_df, ctx):
    """
    Computes overall aggregate metrics, including throughput, latency percentiles,
    and server/GPU metrics.

    Client metrics (from RequestRecord):
    - Request counts, error rates
    - Throughput (req/s, tokens/s)
    - Latency percentiles (ttft_s, total_latency_s, tpot_s)

    Server metrics (from Prometheus scraping):
    - GPU utilization and memory
    - KV-cache metrics
    - Other server-side observability metrics

    Note: queue_s and service_s are server-side metrics and should NOT be
    derived from RequestRecord. They are only available via server metrics scraping.
    """
    total_req = len(results)
    ok_req = len(df)
    total_completion_tokens = int(df["completion_tokens"].sum()) if ok_req and "completion_tokens" in df.columns else 0
    req_per_s = ok_req / wall_seconds if wall_seconds > 0 else float("nan")
    tok_per_s = total_completion_tokens / wall_seconds if wall_seconds > 0 else float("nan")

    # Client-side latency metrics (from RequestRecord)
    ttft = percentiles(df["ttft_s"] if "ttft_s" in df.columns else pd.Series([], dtype=float))
    tpot = percentiles(df["tpot_s"] if "tpot_s" in df.columns else pd.Series([], dtype=float))
    lat = percentiles(df["total_latency_s"] if "total_latency_s" in df.columns else pd.Series([], dtype=float))

    # Server metrics (from Prometheus scraping)
    kv_agg = {}
    server_csv_path = None
    gpu_util_mean = None
    gpu_util_max = None
    gpu_peak_mb = None

    if server_df is not None and not server_df.empty:
        server_csv_path = str(artifact_paths(Path(ctx.outdir))["server_metrics"])
        server_df.to_csv(server_csv_path, index=False)
        for k in server_df.columns:
            if k == "t": continue
            s = server_df[k].dropna()
            if len(s) == 0: continue
            kv_agg[k] = {"mean": float(s.mean()), "max": float(s.max())}

        # Extract GPU metrics from server_df (if available)
        if 'gpu_utilization_percent' in server_df.columns:
            util_series = server_df['gpu_utilization_percent'].dropna()
            if len(util_series) > 0:
                gpu_util_mean = float(util_series.mean())
                gpu_util_max = float(util_series.max())

        if 'gpu_memory_allocated_mb' in server_df.columns:
            mem_series = server_df['gpu_memory_allocated_mb'].dropna()
            if len(mem_series) > 0:
                gpu_peak_mb = float(mem_series.max())

    return {
        # Client request metrics (from RequestRecord)
        "total_req": total_req,
        "ok_req": ok_req,
        "total_completion_tokens": total_completion_tokens,
        "req_per_s": req_per_s,
        "tok_per_s": tok_per_s,
        "ttft": ttft,
        "tpot": tpot,
        "lat": lat,
        # Server metrics (from Prometheus scraping)
        "kv_agg": kv_agg,
        "server_csv_path": server_csv_path,
        "gpu_util_mean": gpu_util_mean,
        "gpu_util_max": gpu_util_max,
        "gpu_peak_mb": gpu_peak_mb
    }

def _generate_per_bin_summary(df, ctx):
    """
    Generates and saves a summary of metrics grouped by prompt token length bins.
    """
    per_bin = per_bin_summary(df)
    per_bin_path = os.path.join(ctx.outdir, "per_bin_summary.csv")
    if not per_bin.empty:
        per_bin.to_csv(per_bin_path, index=False)
    return per_bin, per_bin_path

def _write_final_reports(ctx, args, wall_seconds, err_df, per_bin, summary_aggregates):
    """
    Assembles and writes the final JSON and Markdown summary reports.
    """
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": ctx.run_id,
        "outdir": ctx.outdir,
        "api_url": args.api_url,
        "model": args.model,
        "iterations_per_prompt": args.iterations,
        "max_concurrent": args.max_concurrent,
        "max_tokens": args.max_tokens,
        "wall_seconds": wall_seconds,
        "requests_total": summary_aggregates["total_req"],
        "requests_ok": summary_aggregates["ok_req"],
        "requests_failed": len(err_df),
        "completion_tokens_total": summary_aggregates["total_completion_tokens"],
        "throughput_req_per_s": summary_aggregates["req_per_s"],
        "throughput_tok_per_s": summary_aggregates["tok_per_s"],
        "gpu_peak_memory_mb": summary_aggregates["gpu_peak_mb"],
        "gpu_util_mean_pct": summary_aggregates["gpu_util_mean"],
        "gpu_util_max_pct": summary_aggregates["gpu_util_max"],
        "client_request_metrics": {
            "ttft_s": summary_aggregates["ttft"],
            "tpot_s": summary_aggregates["tpot"],
            "total_latency_s": summary_aggregates["lat"],
        },
        "server_metrics": {
            # Server metrics are available via server_csv_path and kv_agg
            # queue_s and service_s are server-side and not part of RequestRecord
        },
        "kv_metrics_present": sorted(list(summary_aggregates["kv_agg"].keys())),
        "kv_metrics_aggregates": summary_aggregates["kv_agg"],
        "server_metrics_csv": summary_aggregates["server_csv_path"],
        "requests_jsonl": str(artifact_paths(Path(ctx.outdir))["requests_jsonl"]),
        "requests_csv": str(artifact_paths(Path(ctx.outdir))["requests_csv"]),
        "per_bin_csv": summary_aggregates["per_bin_path"] if not per_bin.empty else None,
    }

    write_json(str(artifact_paths(Path(ctx.outdir))["summary_json"]), summary)
    write_markdown_summary(
        str(artifact_paths(Path(ctx.outdir))["summary_md"]),
        summary,
        per_bin if not per_bin.empty else pd.DataFrame(),
        have_plots=not args.no_plots
    )
    return summary


async def _run(ctx):
    """
    Orchestrates a single LLM benchmark run.

    This top-level function manages the entire lifecycle of a benchmark:
    1. Sets up necessary components (prompts, client, token counter).
    2. Initializes and starts telemetry watchers (GPU, server metrics).
    3. Executes the main load test, sending requests to the LLM.
    4. Stops telemetry watchers and collects final data.
    5. Persists raw request data to files.
    6. Processes raw results into structured DataFrames.
    7. Calculates and saves throughput/latency metrics over time windows.
    8. Computes overall aggregate performance and system metrics.
    9. Generates and saves per-prompt-length bin summaries.
    10. Generates and saves various plots to visualize the results.
    11. Writes final JSON and Markdown summary reports.
    """
    args = ctx.args
    prompts, sem, client = await _setup_run_components(args, ctx)

    metrics_poller = await _start_telemetry_watchers(args)

    try:
        results, wall_start, wall_end = await _execute_load_test(args, prompts, client)
        server_df = await _stop_telemetry_watchers(metrics_poller)
    finally:
        await client.aclose()

    _persist_request_data(ctx, results)
    df, err_df = _process_results_to_dataframes(results)

    pairs = _calculate_throughput_latency_windows(df, args, ctx)

    # Compute aggregates and per-bin summaries
    wall_seconds = wall_end - wall_start
    summary_aggregates = _compute_summary_aggregates(results, df, wall_seconds, server_df, ctx)
    per_bin, per_bin_path = _generate_per_bin_summary(df, ctx)
    summary_aggregates["per_bin_path"] = per_bin_path # Store for final summary

    generate_benchmark_plots(df, per_bin, pairs, server_df, ctx, args)

    _write_final_reports(ctx, args, wall_seconds, err_df, per_bin, summary_aggregates)

def main():
    """
    Parses command-line arguments and initiates either a single benchmark run or a sweep of runs.
    This is the main entry point for the LLM benchmarking tool.

    No input.

    No explicit return value. It orchestrates the benchmark execution and artifact generation.
    """
    parser = build_parser()
    args = parser.parse_args()

    if args.sweep:
        # Run multiple experiments
        lambdas = args.sweep_lambdas or [args.lambda_rps]
        repeats = args.sweep_repeats
        run_sweep(
            args=args,
            lambdas=lambdas,
            repeats=repeats,
            outdir=args.outdir or "sweep_runs"
        )
    else:
        # Single run
        ctx = prepare_run(args)
        asyncio.run(_run(ctx))
        print(f"[OK] Artifacts in: {ctx.outdir}")
