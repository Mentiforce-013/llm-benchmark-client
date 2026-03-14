import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from llm_bench.analysis.metrics import percentiles
from llm_bench.analysis.schema import artifact_paths


def generate_benchmark_plots(df, per_bin, pairs, server_df, ctx, args):
    """
    Generates various plots from the benchmark results.
    """
    if args.no_plots:
        return

    paths = artifact_paths(Path(ctx.outdir))
    plots_dir: Path = paths["plots_dir"]
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not df.empty and not df[df["ttft_s"].notna()].empty:  # Ensure there's data for plots
        plot_latency_vs_prompt(df, per_bin, plots_dir)
        plot_cdfs(df, plots_dir)
    if server_df is not None and not server_df.empty:
        plot_server_metrics(server_df, plots_dir)
    if not pairs.empty:
        plot_throughput_vs_latency_scatter(pairs, plots_dir, x_metric="tok_per_s", y_metric="lat_p95")
        plot_throughput_latency_over_time(pairs, plots_dir)

def _plot_scatter_with_mean_markers(
    df: pd.DataFrame,
    per_bin: pd.DataFrame,
    x_col: str,
    y_col: str,
    mean_x_col: str,
    mean_y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    filename: str,
    plots_dir: Path
):
    """
    Generates and saves a scatter plot with mean markers from per-bin data.
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(df[x_col], df[y_col], s=12)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    for _, row in per_bin.iterrows():
        if not math.isnan(row[mean_x_col]) and not math.isnan(row[mean_y_col]):
            plt.plot([row[mean_x_col]], [row[mean_y_col]], marker="x", markersize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / filename)
    plt.close()

def plot_latency_vs_prompt(df: pd.DataFrame, per_bin: pd.DataFrame, plots_dir: Path):
    """
    Generates and saves scatter plots showing TTFT, TPOT, and total latency against prompt length.
    It also includes bar plots for completion throughput by prompt length bin.

    df (pd.DataFrame): DataFrame containing per-request metrics.
    per_bin (pd.DataFrame): DataFrame with aggregated metrics per prompt length bin.
    outdir (str): The output directory path to save the plots.

    No explicit return value. Plots are saved to disk.
    """
    if df.empty: return

    _plot_scatter_with_mean_markers(
        df, per_bin,
        x_col="prompt_tokens", y_col="ttft_s",
        mean_x_col="prompt_tokens_mean", mean_y_col="ttft_s_mean",
        x_label="Prompt length (tokens)", y_label="TTFT (s)",
        title="TTFT vs Prompt Length",
        filename="ttft_vs_prompt_len.png", plots_dir=plots_dir
    )

    _plot_scatter_with_mean_markers(
        df, per_bin,
        x_col="prompt_tokens", y_col="tpot_s",
        mean_x_col="prompt_tokens_mean", mean_y_col="tpot_s_mean",
        x_label="Prompt length (tokens)", y_label="TPOT (s/token)",
        title="TPOT vs Prompt Length",
        filename="tpot_vs_prompt_len.png", plots_dir=plots_dir
    )

    _plot_scatter_with_mean_markers(
        df, per_bin,
        x_col="prompt_tokens", y_col="total_latency_s",
        mean_x_col="prompt_tokens_mean", mean_y_col="latency_s_mean",
        x_label="Prompt length (tokens)", y_label="Total latency (s)",
        title="Total Latency vs Prompt Length",
        filename="latency_vs_prompt_len.png", plots_dir=plots_dir
    )

    # Bar plot for completion throughput
    per_bin_copy = per_bin.copy() # Operate on a copy to avoid modifying original per_bin
    wall_seconds = float(df["completion_ts"].max() - df["sent_ts"].min()) if not df.empty else 1.0
    per_bin_copy["throughput_tokens_per_s"] = per_bin_copy["completion_tokens_sum"] / wall_seconds

    plt.figure(figsize=(10,6))
    plt.bar(per_bin_copy["prompt_len_bin"].astype(str), per_bin_copy["throughput_tokens_per_s"])
    plt.xlabel("Prompt length bin (tokens)"); plt.ylabel("Throughput (tokens/s, per-bin)")
    plt.title("Completion Throughput by Prompt Length Bin")
    plt.tight_layout(); plt.savefig(plots_dir / "throughput_by_prompt_len_bin.png"); plt.close()

def plot_cdfs(df: pd.DataFrame, plots_dir: Path):
    """
    Generates and saves Cumulative Distribution Function (CDF) plots for Time to First Token (TTFT) and Total Latency.

    df (pd.DataFrame): DataFrame containing per-request metrics.
    outdir (str): The output directory path to save the plots.

    No explicit return value. Plots are saved to disk.
    """
    if df.empty: return
    for col, title, fname in [
        ("ttft_s", "CDF: Time to First Token", "cdf_ttft.png"),
        ("total_latency_s", "CDF: Total Latency", "cdf_total_latency.png"),
    ]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty: continue
        xs = np.sort(s.values); ys = np.linspace(0, 1, len(xs), endpoint=True)
        plt.figure(figsize=(10,6))
        plt.plot(xs, ys)
        plt.xlabel(f"{col} (seconds)"); plt.ylabel("CDF"); plt.title(title)
        plt.tight_layout(); plt.savefig(plots_dir / fname); plt.close()

def plot_server_metrics(server_df: pd.DataFrame, plots_dir: Path):
    """
    Generates and saves a time-series plot for KV cache usage ratio from server metrics.

    server_df (pd.DataFrame): DataFrame containing time-series server metrics.
    outdir (str): The output directory path to save the plots.

    No explicit return value. Plots are saved to disk.
    """
    if server_df is None or server_df.empty: return
    ratio_key = None
    for cand in ["vllm_gpu_kv_cache_usage_ratio", "vllm_kv_cache_usage_ratio", "vllm_kvcache_usage_ratio", "vllm:gpu_kv_cache_usage_ratio", "vllm:kv_cache_usage_ratio"]:
        if cand in server_df.columns:
            ratio_key = cand; break
    if ratio_key:
        plt.figure(figsize=(10,6))
        plt.plot(server_df["t"], server_df[ratio_key])
        plt.xlabel("Time (s)"); plt.ylabel("KV cache usage ratio"); plt.title("KV Cache Usage Ratio Over Time")
        plt.tight_layout(); plt.savefig(plots_dir / "kv_usage_ratio_over_time.png"); plt.close()

def build_throughput_latency_windows(
    df: pd.DataFrame,
    window_s: float = 1.0,
    warmup_s: float = 0.0,
    cooldown_s: float = 0.0,
    min_points_per_bucket: int = 5
) -> pd.DataFrame:
    """
    Aggregates per-request data into fixed-size time windows to compute paired throughput and latency statistics.
    It considers warmup and cooldown periods to focus on stable-state performance.

    df (pd.DataFrame): DataFrame containing per-request metrics, including 'sent_ts', 'completion_ts', 'total_latency_s', and 'completion_tokens'.
    window_s (float): The size of the time window in seconds for aggregation.
    warmup_s (float): Duration in seconds from the start of the test to exclude from analysis.
    cooldown_s (float): Duration in seconds from the end of the test to exclude from analysis.
    min_points_per_bucket (int): Minimum number of data points required for a window to be included in the output.

    Return (pd.DataFrame): A DataFrame with one row per valid window, containing throughput (requests/s, tokens/s) and latency percentiles (p50, p95, p99). Returns an empty DataFrame if input is invalid or no valid windows are found.
    """
    """Return a DataFrame with one row per window and paired throughput/latency stats."""
    if df is None or df.empty: 
        return pd.DataFrame()

    # Only successful completed requests with needed fields
    cols_needed = {"sent_ts", "completion_ts", "total_latency_s", "completion_tokens"}
    if not cols_needed.issubset(df.columns):
        return pd.DataFrame()
    d = df.dropna(subset=["completion_ts", "total_latency_s"]).copy()
    # Some servers may omit token usage; treat missing completion_tokens as 0
    # so throughput windowing remains robust.
    d["completion_tokens"] = pd.to_numeric(d["completion_tokens"], errors="coerce").fillna(0.0)

    # Time range (perf_counter-based)
    t0 = float(d["sent_ts"].min()) + warmup_s
    t1 = float(d["completion_ts"].max()) - cooldown_s
    if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
        return pd.DataFrame()

    # Define fixed windows [t_i, t_i + window_s)
    edges = np.arange(t0, t1 + window_s, window_s)
    # Assign each row to the window of its completion time
    d["win_idx"] = np.searchsorted(edges, d["completion_ts"].values, side="right") - 1
    # Keep rows that fall into real windows
    d = d[(d["win_idx"] >= 0) & (d["win_idx"] < len(edges) - 1)]

    # Aggregate per window
    grp = d.groupby("win_idx")
    out = grp.agg(
        n=("total_latency_s", "count"),
        req_per_s=("total_latency_s", lambda x: len(x) / window_s),
        tok_per_s=("completion_tokens", lambda x: float(np.nansum(x)) / window_s),
        lat_p50=("total_latency_s", lambda x: float(np.nanquantile(x, 0.50))),
        lat_p95=("total_latency_s", lambda x: float(np.nanquantile(x, 0.95))),
        lat_p99=("total_latency_s", lambda x: float(np.nanquantile(x, 0.99))),
    ).reset_index()

    # Attach window boundaries
    out["t_start"] = out["win_idx"].apply(lambda i: float(edges[i]))
    out["t_end"]   = out["win_idx"].apply(lambda i: float(edges[i+1]))
    out = out[out["n"] >= min_points_per_bucket].reset_index(drop=True)
    return out

def plot_throughput_vs_latency_scatter(
    pairs_df: pd.DataFrame,
    plots_dir: Path,
    x_metric: str = "tok_per_s",   # or "req_per_s"
    y_metric: str = "lat_p95"      # "lat_p50" / "lat_p95" / "lat_p99"
):
    """
    Generates and saves a scatter plot of throughput versus latency.

    pairs_df (pd.DataFrame): DataFrame containing aggregated throughput and latency data per time window.
    outdir (str): The output directory path to save the plot.
    x_metric (str): The column name from `pairs_df` to use for the X-axis (e.g., "tok_per_s" or "req_per_s").
    y_metric (str): The column name from `pairs_df` to use for the Y-axis (e.g., "lat_p50", "lat_p95", "lat_p99").

    No explicit return value. The plot is saved to disk.
    """
    if pairs_df is None or pairs_df.empty: 
        return
    plt.figure(figsize=(9,6))
    plt.scatter(pairs_df[x_metric], pairs_df[y_metric], s=20, alpha=0.7)
    plt.xlabel("Throughput (tokens/s)" if x_metric == "tok_per_s" else "Throughput (req/s)")
    plt.ylabel(f"Latency (s) — {y_metric}")
    plt.title("Throughput vs Latency")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(plots_dir / "throughput_vs_latency_scatter.png")
    plt.close()

def plot_throughput_latency_over_time(
    pairs_df: pd.DataFrame,
    plots_dir: Path
):
    """
    Generates and saves a time-series plot showing throughput and latency over the duration of the benchmark run.
    This plot uses two Y-axes for clear visualization of both metrics.

    pairs_df (pd.DataFrame): DataFrame containing aggregated throughput and latency data per time window, with 't_start' and 't_end' for time.
    outdir (str): The output directory path to save the plot.

    No explicit return value. The plot is saved to disk.
    """
    """Optional: time series with two axes, to inspect dynamics."""
    if pairs_df is None or pairs_df.empty:
        return
    plt.figure(figsize=(10,6))
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    tmid = (pairs_df["t_start"] + pairs_df["t_end"]) / 2.0
    ax1.plot(tmid, pairs_df["tok_per_s"], label="tokens/s")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Throughput (tokens/s)")
    ax2.plot(tmid, pairs_df["lat_p95"], label="p95 latency (s)", color="red")
    ax2.set_ylabel("p95 latency (s)")
    ax1.grid(True, alpha=0.25)
    lines, labels = [], []
    for ax in (ax1, ax2):
        L = ax.get_lines()
        lines += L
        labels += [l.get_label() for l in L]
    ax1.legend(lines, labels, loc="upper right")
    plt.tight_layout()
    plt.savefig(plots_dir / "throughput_latency_over_time.png")
    plt.close()

def plot_capacity_curve(agg_df: pd.DataFrame, outdir: str):
    """
    Generates and saves a capacity curve plot, showing the relationship between throughput and p95 latency.
    It includes error bars for mean and standard deviation from sweep experiments.

    agg_df (pd.DataFrame): DataFrame containing aggregated sweep results, including mean and standard deviation for throughput and latency metrics.
    outdir (str): The output directory path to save the plot.

    No explicit return value. The plot is saved to disk.
    """
    if agg_df.empty: return

    lam = agg_df["lambda_rps"]
    p95 = agg_df[("lat_p95","mean")]
    p95_std = agg_df[("lat_p95","std")]
    thr = agg_df[("throughput_req_per_s","mean")]
    thr_std = agg_df[("throughput_req_per_s","std")]

    plt.figure(figsize=(8,6))
    plt.errorbar(thr, p95, xerr=thr_std, yerr=p95_std,
                 fmt="o-", capsize=4, label="p95 latency")
    plt.xlabel("Throughput (req/s)")
    plt.ylabel("p95 Latency (s)")
    plt.title("Throughput vs Latency (Capacity Curve)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(outdir) / "capacity_curve.png")
    plt.close()

