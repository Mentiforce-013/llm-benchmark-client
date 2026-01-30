"""
Sweep orchestrator for running multiple benchmark runs across different request rates.
"""

import asyncio, os, json, pandas as pd

# from llm_bench.cli.runner import _run
from llm_bench.cli.parser import prepare_run
from llm_bench.analysis.metrics import percentiles
from llm_bench.analysis.plots import plot_capacity_curve

def run_sweep(args, lambdas, repeats, outdir="sweep_runs"):
    """
    Orchestrates a series of benchmark runs (a loadgen "sweep") across different request rates (lambdas).
    It runs multiple repetitions for each lambda, collects summaries, aggregates results,
    and generates a capacity curve plot.

    args (argparse.Namespace): The parsed command-line arguments for the sweep.
    lambdas (List[float]): A list of lambda (requests/sec) values to test.
    repeats (int): The number of times to repeat the benchmark for each lambda value.
    outdir (str): The base output directory for all sweep runs and aggregate results.

    Return (Tuple[pd.DataFrame, pd.DataFrame]): A tuple containing the raw sweep results DataFrame and the aggregated sweep results DataFrame.
    """
    os.makedirs(outdir, exist_ok=True)

    async def run_all():
        """
        Asynchronously executes all individual benchmark runs within the sweep.
        It iterates through each lambda and repetition, sets up run context,
        calls the main runner function, and collects summary metrics.

        No input.

        Return (pd.DataFrame): A DataFrame containing raw metrics collected from each individual run within the sweep.
        """
        from .runner import _run # import here to avoid circular dependency

        rows = []

        for lam in lambdas:
            for r in range(repeats):
                run_dir = os.path.join(outdir, f"lambda{lam}_rep{r}")
                args.lambda_rps = lam
                args.outdir = run_dir
                print(f"[SWEEP] Running λ={lam} rep={r}")
                ctx = prepare_run(args)
                await _run(ctx) # blocking for each run
                
                # Load run summary.json
                summary_path = os.path.join(run_dir, "summary.json")
                with open(summary_path) as f:
                    summary = json.load(f)
                rows.append({
                    "lambda_rps": lam,
                    "repeat": r,
                    "throughput_req_per_s": summary["throughput_req_per_s"],
                    "throughput_tok_per_s": summary["throughput_tok_per_s"],
                    "lat_p50": summary["client_request_metrics"]["total_latency_s"]["p50"],
                    "lat_p95": summary["client_request_metrics"]["total_latency_s"]["p95"],
                    "lat_p99": summary["client_request_metrics"]["total_latency_s"]["p99"],
                    "ttft_mean": summary["client_request_metrics"]["ttft_s"]["mean"],
                    "ttft_p50": summary["client_request_metrics"]["ttft_s"]["p50"],
                    "ttft_p95": summary["client_request_metrics"]["ttft_s"]["p95"],
                    "ttft_p99": summary["client_request_metrics"]["ttft_s"]["p99"],
                    "tpot_mean": summary["client_request_metrics"]["tpot_s"]["mean"],
                    "tpot_p50": summary["client_request_metrics"]["tpot_s"]["p50"],
                    "tpot_p95": summary["client_request_metrics"]["tpot_s"]["p95"],
                    "tpot_p99": summary["client_request_metrics"]["tpot_s"]["p99"],
                })

        return pd.DataFrame(rows)
    
    df = asyncio.run(run_all())
    agg = df.groupby("lambda_rps", observed=True).agg({
        "throughput_req_per_s": ["mean", "std"],
        "throughput_tok_per_s": ["mean", "std"],
        "lat_p50": ["mean", "std"],
        "lat_p95": ["mean", "std"],
        "lat_p99": ["mean", "std"],
        "ttft_mean": ["mean", "std"],
        "ttft_p50": ["mean", "std"],
        "ttft_p95": ["mean", "std"],
        "ttft_p99": ["mean", "std"],
        "tpot_mean": ["mean", "std"],
        "tpot_p50": ["mean", "std"],
        "tpot_p95": ["mean", "std"],
        "tpot_p99": ["mean", "std"],
    }).reset_index()

    df.to_csv(os.path.join(outdir, "sweep_raw.csv"), index=False)
    agg.to_csv(os.path.join(outdir, "sweep_summary.csv"), index=False)

    plot_capacity_curve(agg, outdir)

    return df, agg
