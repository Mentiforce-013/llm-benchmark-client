import math
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_latency_vs_prompt(df: pd.DataFrame, per_bin: pd.DataFrame, outdir: str):
    if df.empty: return
    plt.figure(figsize=(10,6))
    plt.scatter(df["prompt_tokens"], df["ttft_s"], s=12)
    plt.xlabel("Prompt length (tokens)"); plt.ylabel("TTFT (s)")
    plt.title("TTFT vs Prompt Length")
    for _, row in per_bin.iterrows():
        if not math.isnan(row["prompt_tokens_mean"]) and not math.isnan(row["ttft_s_mean"]):
            plt.plot([row["prompt_tokens_mean"]],[row["ttft_s_mean"]], marker="x", markersize=8)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "ttft_vs_prompt_len.png")); plt.close()

    plt.figure(figsize=(10,6))
    plt.scatter(df["prompt_tokens"], df["tpot_ms"], s=12)
    plt.xlabel("Prompt length (tokens)"); plt.ylabel("TPOT (ms/token)")
    plt.title("TPOT vs Prompt Length")
    for _, row in per_bin.iterrows():
        if not math.isnan(row["prompt_tokens_mean"]) and not math.isnan(row["tpot_ms_mean"]):
            plt.plot([row["prompt_tokens_mean"]],[row["tpot_ms_mean"]], marker="x", markersize=8)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "tpot_vs_prompt_len.png")); plt.close()

    plt.figure(figsize=(10,6))
    plt.scatter(df["prompt_tokens"], df["total_latency_s"], s=12)
    plt.xlabel("Prompt length (tokens)"); plt.ylabel("Total latency (s)")
    plt.title("Total Latency vs Prompt Length")
    for _, row in per_bin.iterrows():
        if not math.isnan(row["prompt_tokens_mean"]) and not math.isnan(row["latency_s_mean"]):
            plt.plot([row["prompt_tokens_mean"]],[row["latency_s_mean"]], marker="x", markersize=8)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "latency_vs_prompt_len.png")); plt.close()

    per_bin = per_bin.copy()
    wall_seconds = float(df["completion_ts"].max() - df["arrival_ts"].min()) if not df.empty else 1.0
    per_bin["throughput_tokens_per_s"] = per_bin["completion_tokens_sum"] / wall_seconds
    plt.figure(figsize=(10,6))
    plt.bar(per_bin["prompt_len_bin"].astype(str), per_bin["throughput_tokens_per_s"])
    plt.xlabel("Prompt length bin (tokens)"); plt.ylabel("Throughput (tokens/s, per-bin)")
    plt.title("Completion Throughput by Prompt Length Bin")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "throughput_by_prompt_len_bin.png")); plt.close()

def plot_cdfs(df: pd.DataFrame, outdir: str):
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
        plt.tight_layout(); plt.savefig(os.path.join(outdir, fname)); plt.close()

def plot_server_metrics(server_df: pd.DataFrame, outdir: str):
    if server_df is None or server_df.empty: return
    ratio_key = None
    for cand in ["vllm_gpu_kv_cache_usage_ratio", "vllm_kv_cache_usage_ratio", "vllm_kvcache_usage_ratio", "vllm:gpu_kv_cache_usage_ratio", "vllm:kv_cache_usage_ratio"]:
        if cand in server_df.columns:
            ratio_key = cand; break
    if ratio_key:
        plt.figure(figsize=(10,6))
        plt.plot(server_df["t"], server_df[ratio_key])
        plt.xlabel("Time (s)"); plt.ylabel("KV cache usage ratio"); plt.title("KV Cache Usage Ratio Over Time")
        plt.tight_layout(); plt.savefig(os.path.join(outdir, "kv_usage_ratio_over_time.png")); plt.close()
