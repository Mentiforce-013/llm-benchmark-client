import asyncio, os
import pandas as pd
import numpy as np, time
from .cli import build_parser, prepare_run
from .workload import load_prompts
from .client import VLLMClient
from .telemetry import GPUPeakWatcher, MetricsPoller
from .metrics import percentiles, per_bin_summary
from .plots import plot_latency_vs_prompt, plot_cdfs, plot_server_metrics, build_throughput_latency_windows, plot_throughput_vs_latency_scatter, plot_throughput_latency_over_time
from .reports import write_json, write_jsonl, write_requests_csv, write_markdown_summary
from .sweep import run_sweep
import tiktoken

SCHEMA_VERSION = "1.0.0"

def _token_counter():
    """
    Creates and returns a token counting function using `tiktoken`.

    No input.

    Return (Callable[[str], int]): A function that takes a string and returns its token count based on "cl100k_base" encoding.
    """
    enc = tiktoken.get_encoding("cl100k_base")
    return lambda s: len(enc.encode(s))

async def poisson_request_stream(prompts, rate, client, max_tokens, count_tokens,
                                 horizon_s=None, request_budget=None):
    """
    Generates a stream of requests following a Poisson arrival process.
    It yields asyncio tasks for sending requests, respecting an average arrival rate and optional stop conditions.

    prompts (List[str]): A list of prompt strings to be used for requests.
    rate (float): The average request arrival rate (λ requests/second).
    client (VLLMClient): The client instance used to send requests.
    max_tokens (int): The maximum number of tokens for completion in each request.
    count_tokens (Callable[[str], int]): A function to count tokens in a prompt.
    horizon_s (Optional[int]): If provided and greater than 0, the stream stops after this many wall-clock seconds.
    request_budget (Optional[int]): If provided and greater than 0, the stream stops after sending this many requests.

    Yield (asyncio.Task): An asyncio task representing a single request to the LLM.
    """
    """
    Open-loop Poisson arrival generator.
    - prompts: list of prompt strings (sampled round-robin or random)
    - rate: average arrival rate λ (requests/sec)
    - horizon_s: stop after this many seconds (wall clock)
    - request_budget: stop after this many requests
    """
    start = time.perf_counter()
    count = 0
    pid = 0
    n_prompts = len(prompts)

    while True:
        # stop conditions
        if horizon_s and (time.perf_counter() - start) >= horizon_s:
            break
        if request_budget and count >= request_budget:
            break

        # exponential inter-arrival sleep
        inter_arrival = np.random.exponential(scale=1.0 / rate)
        await asyncio.sleep(inter_arrival)

        # choose prompt (round-robin here, could randomize instead)
        p = prompts[pid % n_prompts]

        # schedule a request
        task = asyncio.create_task(client.send(p, pid, max_tokens, count_tokens))
        yield task

        # increment counters
        pid += 1
        count += 1

async def _setup_run_components(args, ctx):
    """
    Sets up prompts, client, semaphore, and token counter for a benchmark run.
    """
    prompts = load_prompts(
        args.workload,
        args.workload_file,
        args.seed,
        num_prompts=args.num_prompts,
        min_prompt_toks=args.min_prompt_toks,
        max_prompt_toks=args.max_prompt_toks,
        dataset_split=args.dataset_split,
    )
    sem = asyncio.Semaphore(args.max_concurrent)
    client = VLLMClient(args.api_url, args.api_key, args.model, sem, ctx.run_id)
    count_tokens = _token_counter()
    return prompts, sem, client, count_tokens

async def _start_telemetry_watchers(args):
    """
    Initializes and starts GPU and server metrics watchers.
    """
    gpu_watcher = GPUPeakWatcher(args.gpu_index, args.poll_interval)
    gpu_watcher.start()
    metrics_poller = MetricsPoller(args.metrics_url, args.metrics_interval)
    metrics_poller.start()
    return gpu_watcher, metrics_poller

async def _execute_load_test(args, prompts, client, count_tokens):
    """
    Executes the load test based on the specified arrival mode (closed-loop or Poisson).
    """
    tasks = []
    wall_start = pd.Timestamp.utcnow().timestamp()

    if args.arrival == "closed":
        for pid, p in enumerate(prompts):
            for _ in range(args.iterations):
                tasks.append(client.send(p, pid, args.max_tokens, count_tokens))
    elif args.arrival == "poisson":
        async for task in poisson_request_stream(
            prompts,
            rate=args.lambda_rps,
            client=client,
            max_tokens=args.max_tokens,
            count_tokens=count_tokens,
            horizon_s=args.horizon_s if args.horizon_s > 0 else None,
            request_budget=args.request_budget if args.request_budget > 0 else None,
        ):
            tasks.append(task)
    
    results = await asyncio.gather(*tasks)
    wall_end = pd.Timestamp.utcnow().timestamp()
    return results, wall_start, wall_end

async def _stop_telemetry_watchers(gpu_watcher, metrics_poller):
    """
    Stops GPU and server metrics watchers and retrieves server metrics data.
    """
    gpu_watcher.stop()
    server_df = metrics_poller.stop_to_df()
    return server_df

def _persist_request_data(ctx, results):
    """
    Persists individual request records to JSONL and CSV files.
    """
    req_jsonl_path = os.path.join(ctx.outdir, "requests.jsonl")
    write_jsonl(req_jsonl_path, [r.__dict__ for r in results])

    csv_cols = [
        "run_id", "request_id", "prompt_id", "prompt",
        "prompt_tokens", "completion_tokens", "total_tokens",
        "arrival_ts", "enqueue_ts", "first_token_ts", "last_token_ts", "completion_ts",
        "queue_s", "ttft_s", "tpot_ms", "service_s", "total_latency_s",
        "http_status", "finish_reason", "error_type", "error", "concurrency_at_arrival", "output",
    ]
    req_csv_path = os.path.join(ctx.outdir, "requests.csv")
    write_requests_csv(req_csv_path, [r.__dict__ for r in results], csv_cols)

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
    pairs_csv_path = os.path.join(ctx.outdir, "throughput_latency_timeseries.csv")
    if not pairs.empty:
        pairs.to_csv(pairs_csv_path, index=False)
    return pairs

def _generate_benchmark_plots(df, per_bin, pairs, server_df, ctx, args):
    """
    Generates various plots from the benchmark results.
    """
    if not args.no_plots:
        if not df.empty and not df[df['ttft_s'].notna()].empty: # Ensure there's data for plots
            plot_latency_vs_prompt(df, per_bin, ctx.outdir)
            plot_cdfs(df, ctx.outdir)
        if server_df is not None and not server_df.empty:
            plot_server_metrics(server_df, ctx.outdir)
        if not pairs.empty:
            plot_throughput_vs_latency_scatter(pairs, ctx.outdir, x_metric="tok_per_s", y_metric="lat_p95")
            plot_throughput_latency_over_time(pairs, ctx.outdir)

def _compute_summary_aggregates(results, df, wall_seconds, server_df, gpu_watcher, ctx):
    """
    Computes overall aggregate metrics, including throughput, latency percentiles,
    and server/GPU metrics.
    """
    total_req = len(results)
    ok_req = len(df)
    total_completion_tokens = int(df["completion_tokens"].sum()) if ok_req else 0
    req_per_s = ok_req / wall_seconds if wall_seconds > 0 else float("nan")
    tok_per_s = total_completion_tokens / wall_seconds if wall_seconds > 0 else float("nan")

    ttft = percentiles(df["ttft_s"] if "ttft_s" in df else pd.Series([], dtype=float))
    tpot = percentiles(df["tpot_ms"] if "tpot_ms" in df else pd.Series([], dtype=float))
    lat  = percentiles(df["total_latency_s"] if "total_latency_s" in df else pd.Series([], dtype=float))
    queue = percentiles(df["queue_s"] if "queue_s" in df else pd.Series([], dtype=float))
    service = percentiles(df["service_s"] if "service_s" in df else pd.Series([], dtype=float))

    kv_agg = {}
    server_csv_path = None
    if server_df is not None and not server_df.empty:
        server_csv_path = os.path.join(ctx.outdir, "server_metrics_timeseries.csv")
        server_df.to_csv(server_csv_path, index=False)
        for k in server_df.columns:
            if k == "t": continue
            s = server_df[k].dropna()
            if len(s) == 0: continue
            kv_agg[k] = {"mean": float(s.mean()), "max": float(s.max())}

    gpu_util_mean, gpu_util_max = gpu_watcher.util_mean_max

    return {
        "total_req": total_req, "ok_req": ok_req, "total_completion_tokens": total_completion_tokens,
        "req_per_s": req_per_s, "tok_per_s": tok_per_s,
        "ttft": ttft, "tpot": tpot, "lat": lat, "queue": queue, "service": service,
        "kv_agg": kv_agg, "server_csv_path": server_csv_path,
        "gpu_util_mean": gpu_util_mean, "gpu_util_max": gpu_util_max,
        "gpu_peak_mb": gpu_watcher.peak_mb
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
        "latency": {
            "ttft_s": summary_aggregates["ttft"],
            "tpot_ms": summary_aggregates["tpot"],
            "total_s": summary_aggregates["lat"],
            "queue_s": summary_aggregates["queue"],
            "service_s": summary_aggregates["service"]
        },
        "kv_metrics_present": sorted(list(summary_aggregates["kv_agg"].keys())),
        "kv_metrics_aggregates": summary_aggregates["kv_agg"],
        "server_metrics_csv": summary_aggregates["server_csv_path"],
        "requests_jsonl": os.path.join(ctx.outdir, "requests.jsonl"), # Path determined earlier
        "requests_csv": os.path.join(ctx.outdir, "requests.csv"), # Path determined earlier
        "per_bin_csv": summary_aggregates["per_bin_path"] if not per_bin.empty else None,
    }

    write_json(os.path.join(ctx.outdir, "summary.json"), summary)
    write_markdown_summary(
        os.path.join(ctx.outdir, "summary.md"),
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
    prompts, sem, client, count_tokens = await _setup_run_components(args, ctx)

    gpu_watcher, metrics_poller = await _start_telemetry_watchers(args)

    try:
        results, wall_start, wall_end = await _execute_load_test(args, prompts, client, count_tokens)
        server_df = await _stop_telemetry_watchers(gpu_watcher, metrics_poller)
    finally:
        await client.aclose()

    _persist_request_data(ctx, results)
    df, err_df = _process_results_to_dataframes(results)

    pairs = _calculate_throughput_latency_windows(df, args, ctx)

    # Compute aggregates and per-bin summaries
    wall_seconds = wall_end - wall_start
    summary_aggregates = _compute_summary_aggregates(results, df, wall_seconds, server_df, gpu_watcher, ctx)
    per_bin, per_bin_path = _generate_per_bin_summary(df, ctx)
    summary_aggregates["per_bin_path"] = per_bin_path # Store for final summary

    _generate_benchmark_plots(df, per_bin, pairs, server_df, ctx, args)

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
