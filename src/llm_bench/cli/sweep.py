"""Run independent replications and summarize each offered load."""
import asyncio
from copy import copy
import json
import math
from pathlib import Path

import pandas as pd

from llm_bench.analysis.plots import plot_capacity_curve
from llm_bench.cli.parser import prepare_run


def _sweep_row(summary, lam, repeat, seed):
    metrics = summary["client_request_metrics"]
    row = {
        "lambda_rps": lam,
        "repeat": repeat,
        "seed": seed,
        "throughput_req_per_s": summary["throughput_req_per_s"],
        "throughput_tok_per_s": summary["throughput_tok_per_s"],
    }
    for prefix, key in (("lat", "total_latency_s"), ("ttft", "ttft_s"), ("tpot", "tpot_s")):
        for stat in ("mean", "p50", "p95", "p99"):
            if prefix == "lat" and stat == "mean":
                continue
            row[f"{prefix}_{stat}"] = metrics[key][stat]
    for key in ("requests_total", "requests_ok", "requests_failed", "steady_req_per_s",
                "steady_lat_p95", "steady_ttft_p95", "drain_s", "outstanding_at_cutoff"):
        row[key] = summary.get(key)
    row["client_wait_p95"] = metrics.get("client_wait_s", {}).get("p95")
    row["arrival_latency_p95"] = metrics.get("arrival_latency_s", {}).get("p95")
    return row


def run_sweep(args, lambdas, repeats, outdir="sweep_runs"):
    """Use identical repeat seeds across modes, distinct seeds within a load point."""
    if repeats < 1 or not lambdas or any(not math.isfinite(rate) or rate <= 0 for rate in lambdas):
        raise ValueError("A sweep needs positive rates and at least one repeat")
    if len(set(lambdas)) != len(lambdas):
        raise ValueError("Duplicate sweep rates would overwrite per-run results")
    root = Path(outdir)
    root.mkdir(parents=True, exist_ok=True)

    async def run_all():
        from .runner import _run

        rows = []
        probe_cache = {}
        for lam in lambdas:
            for r in range(repeats):
                run_args = copy(args)
                run_args._probe_cache = probe_cache
                run_args.sweep = True
                run_args.lambda_rps = lam
                run_args.seed = getattr(args, "seed", 42) + r
                run_args.outdir = str(root / f"lambda{lam}_rep{r}")
                print(f"[SWEEP] rate={lam} rep={r} seed={run_args.seed}")
                await _run(prepare_run(run_args))
                summary = json.loads((Path(run_args.outdir) / "summary.json").read_text(encoding="utf-8"))
                rows.append(_sweep_row(summary, lam, r, run_args.seed))
        return pd.DataFrame(rows)

    df = asyncio.run(run_all())
    measures = df.drop(columns=["repeat", "seed"]).apply(pd.to_numeric, errors="raise")
    agg = measures.groupby("lambda_rps").agg(["mean", "std"]).reset_index()
    df.to_csv(root / "sweep_raw.csv", index=False)
    agg.to_csv(root / "sweep_summary.csv", index=False)
    if not getattr(args, "no_plots", False):
        plot_capacity_curve(agg, outdir)
    return df, agg
