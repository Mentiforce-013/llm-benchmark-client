import asyncio, os, json, pandas as pd
from .cli import prepare_run
from .plots import plot_capacity_curve

def run_sweep(args, lambdas, repeats, outdir="sweep_runs"):
    os.makedirs(outdir, exist_ok=True)




    async def run_all():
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
                    "lat_p50": summary["latency"]["total_s"]["p50"],
                    "lat_p95": summary["latency"]["total_s"]["p95"],
                    "lat_p99": summary["latency"]["total_s"]["p99"],
                })

        return pd.DataFrame(rows)
    
    df = asyncio.run(run_all())
    agg = df.groupby("lambda_rps").agg({
        "throughput_req_per_s": ["mean", "std"],
        "throughput_tok_per_s": ["mean", "std"],
        "lat_p50": ["mean", "std"],
        "lat_p95": ["mean", "std"],
        "lat_p99": ["mean", "std"],
    }).reset_index()

    df.to_csv(os.path.join(outdir, "sweep_raw.csv"), index=False)
    agg.to_csv(os.path.join(outdir, "sweep_summary.csv"), index=False)

    plot_capacity_curve(agg, outdir)

    return df, agg
