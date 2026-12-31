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

import asyncio
from collections import Counter
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import math
import os
import platform
import time
from pathlib import Path
import pandas as pd
from llm_bench.cli.parser import build_parser, prepare_run
from llm_bench.loadgen.workload import load_prompts
from llm_bench.loadgen.preflight import render, probe
from llm_bench.loadgen.client import VLLMClient
from llm_bench.telemetry.poller import KV_KEYS_CANDIDATES, MetricsPoller
from llm_bench.analysis.metrics import percentiles, per_bin_summary
from llm_bench.analysis.plots import build_throughput_latency_windows, generate_benchmark_plots
from llm_bench.analysis.reports import write_json, write_jsonl, write_requests_csv, write_markdown_summary
from llm_bench.analysis.schema import (
    artifact_paths,
    coerce_per_bin_dtypes,
    coerce_thr_lat_dtypes,
    coerce_server_metrics_dtypes,
)
from llm_bench.loadgen.arrival_patterns import poisson_item_stream, closed_loop_tasks
from llm_bench.loadgen.records import RequestRecord
from llm_bench.version import PROJECT_VERSION, SCHEMA_VERSION

from .sweep import run_sweep

async def _setup_run_components(args, ctx):
    """
    Sets up prompts, client, semaphore, and token counter for a benchmark run.
    """
    if any(not math.isfinite(value) or value <= 0 for value in (
            args.max_concurrent, args.max_tokens, args.retry_attempts, args.iterations,
            args.window_s, args.metrics_interval)):
        raise ValueError("Concurrency, token count, attempts, iterations and intervals must be positive")
    if min(args.horizon_s, args.request_budget, args.warmup_s, args.cooldown_s) < 0:
        raise ValueError("Run lengths and request budget cannot be negative")
    if args.arrival == "poisson" and not (args.horizon_s or args.request_budget):
        raise ValueError("Poisson runs require a horizon or request budget")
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
    if not prompts:
        raise ValueError("No prompts matched this workload and length range")
    sem = asyncio.Semaphore(args.max_concurrent)
    prompts, ids, args.input_controls = render(args, prompts)
    client = VLLMClient(args.api_url, args.api_key, args.model, sem, ctx.run_id, args.retry_attempts,
                        add_special_tokens=args.input_controls["add_special_tokens"])
    return prompts, ids, client

async def _start_telemetry_watchers(args):
    """
    Initializes and starts server metrics watcher.

    Note: GPU metrics are now obtained by scraping the server's /metrics endpoint,
    not via direct hardware access. This decouples the client from server hardware.
    """
    metrics_poller = MetricsPoller(args.metrics_url, args.metrics_interval)
    metrics_poller.start()
    return metrics_poller

@dataclass(frozen=True)
class RunTiming:
    start: float
    cutoff: float
    end: float


async def _execute_load_test(args, prompts, client):
    """Stop arrivals at the configured boundary and drain outstanding work."""
    tasks = []
    start = time.perf_counter()
    if args.arrival == "closed":
        pending = set()
        async for task in closed_loop_tasks(prompts, args.iterations, client, args.max_tokens):
            tasks.append(task)
            pending.add(task)
            if len(pending) >= args.max_concurrent:
                _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
    else:
        async for prompt, pid in poisson_item_stream(
            prompts, rate=args.lambda_rps, horizon_s=args.horizon_s,
            request_budget=args.request_budget, seed=args.seed, start=start,
        ):
            tasks.append(asyncio.create_task(client.send(
                prompt, pid, args.max_tokens, arrival_ts=time.perf_counter()
            )))

    cutoff = time.perf_counter()
    if args.arrival == "poisson" and args.horizon_s:
        cutoff = min(cutoff, start + args.horizon_s)
    results = await asyncio.gather(*tasks)
    end = time.perf_counter()
    return results, RunTiming(start, end if args.arrival == "closed" else cutoff, end)


def _measurement_summary(results, df, timing, args):
    """Only completions inside the observation window contribute to steady rates."""
    low = timing.start + args.warmup_s
    high = timing.cutoff - args.cooldown_s
    steady = df[(df["completion_ts"] >= low) & (df["completion_ts"] < high)]
    return {
        "start_ts": timing.start,
        "arrival_cutoff_ts": timing.cutoff,
        "arrival_duration_s": timing.cutoff - timing.start,
        "drain_s": timing.end - timing.cutoff,
        "outstanding_at_cutoff": sum(r.completion_ts >= timing.cutoff for r in results),
        "steady_duration_s": max(0.0, high - low),
        "steady_requests_ok": len(steady),
        "steady_req_per_s": len(steady) / (high - low) if high > low else None,
        "steady_lat_p95": percentiles(steady["total_latency_s"])["p95"],
        "steady_ttft_p95": percentiles(steady["ttft_s"])["p95"],
    }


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
    df = pd.DataFrame([r.__dict__ for r in results if not r.error_type], columns=RequestRecord.csv_columns())
    err_df = pd.DataFrame([r.__dict__ for r in results if r.error_type])
    return df, err_df

def _calculate_throughput_latency_windows(df, args, ctx, timing):
    """
    Computes and saves paired throughput and latency statistics over time windows.
    """
    pairs = build_throughput_latency_windows(
        df,
        window_s=args.window_s,
        warmup_s=float(args.warmup_s),
        cooldown_s=float(args.cooldown_s),
        min_points_per_bucket=1,
        start_ts=timing.start,
        cutoff_ts=timing.cutoff,
    )
    pairs = coerce_thr_lat_dtypes(pairs)
    paths = artifact_paths(Path(ctx.outdir))
    pairs_csv_path = str(paths["thr_lat_timeseries"])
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
    if ok_req and df["completion_tokens"].isna().any():
        total_completion_tokens = None
    req_per_s = ok_req / wall_seconds if wall_seconds > 0 else None
    tok_per_s = total_completion_tokens / wall_seconds if wall_seconds > 0 and total_completion_tokens is not None else None

    # Client-side latency metrics (from RequestRecord)
    ttft = percentiles(df["ttft_s"] if "ttft_s" in df.columns else pd.Series([], dtype=float))
    tpot = percentiles(df["tpot_s"] if "tpot_s" in df.columns else pd.Series([], dtype=float))
    lat = percentiles(df["total_latency_s"] if "total_latency_s" in df.columns else pd.Series([], dtype=float))

    # Server metrics (from Prometheus scraping)
    server_agg = {}
    server_csv_path = None
    gpu_util_mean = None
    gpu_util_max = None
    gpu_peak_mb = None

    if server_df is not None and not server_df.empty:
        server_df = coerce_server_metrics_dtypes(server_df)
        for k in server_df.columns:
            if k == "t": continue
            s = server_df[k].dropna()
            if len(s) == 0: continue
            server_agg[k] = {"mean": float(s.mean()), "max": float(s.max()), "samples": len(s)}
        if server_agg:
            server_csv_path = str(artifact_paths(Path(ctx.outdir))["server_metrics"])
            server_df.to_csv(server_csv_path, index=False)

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
        "server_agg": server_agg,
        "client_wait": percentiles(df.get("client_wait_s", pd.Series(dtype=float))),
        "arrival_latency": percentiles(df.get("arrival_latency_s", pd.Series(dtype=float))),
        "token_sources": {
            name: dict(Counter(df.get(f"{name}_source", [])))
            for name in ("prompt_tokens", "completion_tokens")
        },
        "server_csv_path": server_csv_path,
        "gpu_util_mean": gpu_util_mean,
        "gpu_util_max": gpu_util_max,
        "gpu_peak_mb": gpu_peak_mb
    }

def _generate_per_bin_summary(df, ctx):
    """
    Generates and saves a summary of metrics grouped by prompt token length bins.
    """
    per_bin = coerce_per_bin_dtypes(per_bin_summary(df))
    per_bin_path = os.path.join(ctx.outdir, "per_bin_summary.csv")
    if not per_bin.empty:
        per_bin.to_csv(per_bin_path, index=False)
    return per_bin, per_bin_path

def _write_final_reports(ctx, args, wall_seconds, err_df, per_bin, summary_aggregates, prompts, measurement):
    """
    Assembles and writes the final JSON and Markdown summary reports.
    """
    metrics = summary_aggregates["server_agg"]
    cache = {name: data for name, data in metrics.items() if name.split("{")[0] in KV_KEYS_CANDIDATES}
    summary = {
        "schema_version": SCHEMA_VERSION,
        "versions": {
            "python": platform.python_version(),
            "llm_bench": PROJECT_VERSION,
            **{name: version(name) for name in ("openai", "numpy", "pandas", "transformers")},
        },
        "workload": args.workload,
        "seed": args.seed,
        "num_prompts": args.num_prompts,
        "actual_num_prompts": len(prompts),
        **args.input_controls,
        "preflight": bool(args.sweep or args.preflight or args.verify_token_ids),
        "verify_token_ids": args.verify_token_ids,
        "prompt_token_window": [args.min_prompt_toks, args.max_prompt_toks]
        if args.workload in {"file", "wikitext", "lambada"} else None,
        "dataset_split": args.dataset_split if args.workload in {"wikitext", "lambada"} else None,
        "prompt_pool_sha256": hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
        "arrival": args.arrival,
        "lambda_rps": args.lambda_rps if args.arrival == "poisson" else None,
        "horizon_s": args.horizon_s,
        "request_budget": args.request_budget,
        "retry_attempts": args.retry_attempts,
        "warmup_s": args.warmup_s,
        "cooldown_s": args.cooldown_s,
        "window_s": args.window_s,
        "metrics_interval_s": args.metrics_interval,
        "token_sources": summary_aggregates["token_sources"],
        "plots": summary_aggregates["plots"],
        **measurement,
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
            "client_wait_s": summary_aggregates["client_wait"],
            "arrival_latency_s": summary_aggregates["arrival_latency"],
        },
        "server_metrics": metrics,
        "telemetry_available": bool(metrics),
        "kv_metrics_present": sorted(cache),
        "kv_metrics_aggregates": cache,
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
        have_plots=bool(summary["plots"])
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
    prompts, ids, client = await _setup_run_components(args, ctx)
    try:
        if args.sweep or args.preflight or args.preflight_only or args.verify_token_ids:
            await probe(client, prompts, ids, args, ctx.outdir, getattr(args, "_probe_cache", {}))
            if args.preflight_only:
                return
        metrics_poller = await _start_telemetry_watchers(args)
        try:
            results, timing = await _execute_load_test(args, prompts, client)
        finally:
            server_df = await _stop_telemetry_watchers(metrics_poller)
    finally:
        await client.aclose()

    _persist_request_data(ctx, results)
    df, err_df = _process_results_to_dataframes(results)

    pairs = _calculate_throughput_latency_windows(df, args, ctx, timing)

    # Compute aggregates and per-bin summaries
    wall_seconds = timing.end - timing.start
    summary_aggregates = _compute_summary_aggregates(results, df, wall_seconds, server_df, ctx)
    per_bin, per_bin_path = _generate_per_bin_summary(df, ctx)
    summary_aggregates["per_bin_path"] = per_bin_path # Store for final summary

    summary_aggregates["plots"] = generate_benchmark_plots(df, per_bin, pairs, server_df, ctx, args)

    measurement = _measurement_summary(results, df, timing, args)
    return _write_final_reports(ctx, args, wall_seconds, err_df, per_bin, summary_aggregates,
                                prompts, measurement)

def main():
    """
    Parses command-line arguments and initiates either a single benchmark run or a sweep of runs.
    This is the main entry point for the LLM benchmarking tool.

    No input.

    No explicit return value. It orchestrates the benchmark execution and artifact generation.
    """
    parser = build_parser()
    args = parser.parse_args()
    try:
        _dispatch(parser, args)
    except ValueError as error:
        parser.error(str(error))


def _dispatch(parser, args):
    if args.sweep:
        if args.preflight_only:
            parser.error("--preflight-only checks one prompt pool. Remove --sweep.")
        if args.arrival != "poisson":
            parser.error("--sweep requires --arrival poisson")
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
