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

async def _run(ctx):
    """
    Executes a single benchmark run based on the provided context.
    It sets up the client and watchers, runs the load test (closed-loop or Poisson), collects results,
    computes metrics, generates plots, and writes all artifacts to the output directory.

    ctx (RunContext): An object containing run-specific arguments and metadata.

    No explicit return value. Results and artifacts are persisted to disk.
    """
    args = ctx.args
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

    try:

        # watchers
        gpu = GPUPeakWatcher(args.gpu_index, args.poll_interval)
        gpu.start()
        poller = MetricsPoller(args.metrics_url, args.metrics_interval)
        poller.start()

        wall_start = pd.Timestamp.utcnow().timestamp()

        tasks = []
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

        gpu.stop()
        server_df = poller.stop_to_df()

    finally:
        await client.aclose()

    # persist per-request
    req_jsonl = os.path.join(ctx.outdir, "requests.jsonl")
    write_jsonl(req_jsonl, [r.__dict__ for r in results])

    csv_cols = [
        "run_id","request_id","prompt_id","prompt",
        "prompt_tokens","completion_tokens","total_tokens",
        "arrival_ts","enqueue_ts","first_token_ts","last_token_ts","completion_ts",
        "queue_s","ttft_s","tpot_ms","service_s","total_latency_s",
        "http_status","finish_reason","error_type","error","concurrency_at_arrival","output",
    ]
    req_csv = os.path.join(ctx.outdir, "requests.csv")
    write_requests_csv(req_csv, [r.__dict__ for r in results], csv_cols)

    # DataFrames
    df = pd.DataFrame([r.__dict__ for r in results if not r.error_type])
    err_df = pd.DataFrame([r.__dict__ for r in results if r.error_type])

    # Compute paired throughput/latency windows and save
    pairs = build_throughput_latency_windows(
        df,
        window_s=args.window_s,
        warmup_s=float(args.warmup_s),
        cooldown_s=float(args.cooldown_s),
        min_points_per_bucket=5
    )
    pairs_csv = os.path.join(ctx.outdir, "throughput_latency_timeseries.csv")
    if not pairs.empty:
        pairs.to_csv(pairs_csv, index=False)

    # Plots
    if not args.no_plots and not pairs.empty:
        plot_throughput_vs_latency_scatter(pairs, ctx.outdir, x_metric="tok_per_s", y_metric="lat_p95")
        plot_throughput_latency_over_time(pairs, ctx.outdir)

    # throughput
    total_req = len(results)
    ok_req = len(df)
    total_completion_tokens = int(df["completion_tokens"].sum()) if ok_req else 0
    wall_seconds = wall_end - wall_start
    req_per_s = ok_req / wall_seconds if wall_seconds > 0 else float("nan")
    tok_per_s = total_completion_tokens / wall_seconds if wall_seconds > 0 else float("nan")

    # aggregates
    ttft = percentiles(df["ttft_s"] if "ttft_s" in df else pd.Series([], dtype=float))
    tpot = percentiles(df["tpot_ms"] if "tpot_ms" in df else pd.Series([], dtype=float))
    lat  = percentiles(df["total_latency_s"] if "total_latency_s" in df else pd.Series([], dtype=float))
    queue = percentiles(df["queue_s"] if "queue_s" in df else pd.Series([], dtype=float))
    service = percentiles(df["service_s"] if "service_s" in df else pd.Series([], dtype=float))

    # per-bin
    per_bin = per_bin_summary(df)
    per_bin_path = os.path.join(ctx.outdir, "per_bin_summary.csv")
    if not per_bin.empty:
        per_bin.to_csv(per_bin_path, index=False)

    # server metrics CSV
    server_csv = None
    kv_agg = {}
    if server_df is not None and not server_df.empty:
        server_csv = os.path.join(ctx.outdir, "server_metrics_timeseries.csv")
        server_df.to_csv(server_csv, index=False)
        for k in server_df.columns:
            if k == "t": continue
            s = server_df[k].dropna()
            if len(s) == 0: continue
            kv_agg[k] = {"mean": float(s.mean()), "max": float(s.max())}

    gpu_util_mean, gpu_util_max = gpu.util_mean_max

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
        "requests_total": total_req,
        "requests_ok": ok_req,
        "requests_failed": len(err_df),
        "completion_tokens_total": total_completion_tokens,
        "throughput_req_per_s": req_per_s,
        "throughput_tok_per_s": tok_per_s,
        "gpu_peak_memory_mb": gpu.peak_mb,
        "gpu_util_mean_pct": gpu_util_mean,
        "gpu_util_max_pct": gpu_util_max,
        "latency": {
            "ttft_s": ttft, "tpot_ms": tpot, "total_s": lat, "queue_s": queue, "service_s": service
        },
        "kv_metrics_present": sorted(list(kv_agg.keys())),
        "kv_metrics_aggregates": kv_agg,
        "server_metrics_csv": server_csv,
        "requests_jsonl": req_jsonl,
        "requests_csv": req_csv,
        "per_bin_csv": per_bin_path if not per_bin.empty else None,
    }

    write_json(os.path.join(ctx.outdir, "summary.json"), summary)

    # plots
    if not args.no_plots:
        if ok_req:
            plot_latency_vs_prompt(df, per_bin, ctx.outdir)
            plot_cdfs(df, ctx.outdir)
        if server_df is not None:
            plot_server_metrics(server_df, ctx.outdir)

    # markdown
    write_markdown_summary(
        os.path.join(ctx.outdir, "summary.md"),
        summary,
        per_bin if not per_bin.empty else pd.DataFrame(),
        have_plots=not args.no_plots
    )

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
