from typing import Dict, List
import pandas as pd
import numpy as np

def percentiles(series: pd.Series) -> Dict[str, float | None]:
    """
    Calculates mean and key percentiles (P50, P95, P99) for a given pandas Series.
    It cleans the series by converting to numeric and dropping NaN values before computation.

    series (pd.Series): The input data series for which to compute percentiles.

    Return (Dict[str, float | None]): A dictionary containing the mean, p50, p95, and p99 values. Returns None if the series is empty.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"mean": None, "p50": None, "p95": None, "p99": None}
    q = s.quantile([0.50, 0.95, 0.99])
    return {
        "mean": float(s.mean()),
        "p50": float(q.loc[0.50]),
        "p95": float(q.loc[0.95]),
        "p99": float(q.loc[0.99]),
    }

def per_bin_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarizes benchmark metrics by prompt token length bins.
    It categorizes requests into predefined bins based on prompt token count and calculates aggregate statistics for each bin.

    df (pd.DataFrame): DataFrame containing per-request metrics, including 'prompt_tokens', 'ttft_s', 'tpot_s', 'total_latency_s', and 'completion_tokens'.

    Return (pd.DataFrame): A DataFrame showing aggregated metrics (count, mean prompt tokens, mean TTFT, mean TPOT, mean latency, sum completion tokens) for each prompt length bin. Returns an empty DataFrame if the input is empty.
    """
    if df.empty:
        return pd.DataFrame()
    bins = [0, 8, 16, 32, 64, 128, 256, 512, 999999]
    labels = ["(0,8]","(8,16]","(16,32]","(32,64]","(64,128]","(128,256]","(256,512]","512+"]
    df = df.copy()
    df["prompt_tokens"] = pd.to_numeric(df["prompt_tokens"], errors="coerce")
    df["prompt_len_bin"] = pd.cut(df["prompt_tokens"], bins=bins, labels=labels, include_lowest=True)
    per_bin = (
        df.groupby("prompt_len_bin", observed=True)
          .agg(
              n=("prompt_len_bin","count"),
              prompt_tokens_mean=("prompt_tokens","mean"),
              ttft_s_mean=("ttft_s","mean"),
              tpot_s_mean=("tpot_s","mean"),
              latency_s_mean=("total_latency_s","mean"),
              completion_tokens_sum=("completion_tokens", lambda x: x.sum(min_count=len(x))),
          )
          .reset_index()
    )
    return per_bin
