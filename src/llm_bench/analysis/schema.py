"""
Artifact naming and canonical request schema.

NOTE:
- ARTIFACTS.* and artifact_paths() are authoritative for filenames.
- REQUESTS_COLUMNS describes the persisted view of RequestRecord.
  The client persists requests according to llm_bench.loadgen.records.RequestRecord
  and cli.runner._persist_request_data.
"""


from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterable, List, Mapping, Sequence

import pandas as pd

from llm_bench.version import SCHEMA_VERSION

# -----------------------------
# Requests table (CSV/JSONL)
# -----------------------------

# Canonical columns aligned with RequestRecord schema.
# This reflects the persisted view of RequestRecord fields.
# Note: RequestRecord.csv_columns() is the authoritative source for CSV column order.
# This constant is kept for backward compatibility and documentation purposes.
REQUESTS_COLUMNS: Final[Sequence[str]] = (
    # Identity / context
    "request_id",
    "model",
    "run_id",
    "prompt_id",
    # Workload
    "prompt",
    # Token usage (OpenAI-style)
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    # Timestamps (client-side monotonic seconds)
    "sent_ts",
    "first_token_ts",
    "completion_ts",
    # Derived latency metrics (seconds)
    "ttft_s",
    "total_latency_s",
    "tpot_s",
    # Results
    "output",
    "error",
    # Optional metadata (not part of canonical schema but kept for compatibility)
    "http_status",
    "finish_reason",
    "error_type",
    "concurrency_at_arrival",
    "arrival_ts",
    "client_wait_s",
    "arrival_latency_s",
    "prompt_tokens_source",
    "completion_tokens_source",
)

# Optional columns that may be present in server metrics (not part of RequestRecord)
OPTIONAL_REQUESTS_COLUMNS: Final[Sequence[str]] = (
    # Server-side metrics (from Prometheus scraping, not RequestRecord)
    "queue_s",          # queuing time before service (server metric)
    "service_s",        # service compute time (server metric)
    # Other optional fields
    "concurrency",      # instantaneous in-flight at send-time
    "server_node",      # server identity (if known)
)

# -----------------------------
# Artifact names (centralized)
# -----------------------------

@dataclass(frozen=True)
class ArtifactNames:
    # Tabular/JSON
    requests_jsonl: str =       "requests.jsonl"
    requests_csv: str =         "requests.csv"
    per_bin_summary_csv: str =  "per_bin_summary.csv"
    thr_lat_timeseries_csv: str = "throughput_latency_timeseries.csv"
    server_metrics_csv: str =   "server_metrics_timeseries.csv"
    summary_json: str =         "summary.json"
    summary_md: str =           "summary.md"

    # Plots (filenames — keep stable so docs/scripts can link)
    plots_dir: str =            "plots"
    plot_ttft_vs_prompt: str =  "ttft_vs_prompt_len.png"
    plot_cdf_total: str =       "cdf_total_latency.png"
    plot_thr_vs_lat: str =      "throughput_vs_latency.png"
    plot_server_metrics: str =  "server_metrics.png"

ARTIFACTS: Final[ArtifactNames] = ArtifactNames()

def artifact_paths(outdir: Path) -> Mapping[str, Path]:
    """Convenience: get fully-qualified artifact Paths in one call."""
    p = outdir
    return {
        "requests_jsonl":       p / ARTIFACTS.requests_jsonl,
        "requests_csv":         p / ARTIFACTS.requests_csv,
        "per_bin_summary_csv":  p / ARTIFACTS.per_bin_summary_csv,
        "thr_lat_timeseries":   p / ARTIFACTS.thr_lat_timeseries_csv,
        "server_metrics":       p / ARTIFACTS.server_metrics_csv,
        "summary_json":         p / ARTIFACTS.summary_json,
        "summary_md":           p / ARTIFACTS.summary_md,
        "plots_dir":            p / ARTIFACTS.plots_dir,
        "plot_ttft_vs_prompt":  p / ARTIFACTS.plots_dir / ARTIFACTS.plot_ttft_vs_prompt,
        "plot_cdf_total":       p / ARTIFACTS.plots_dir / ARTIFACTS.plot_cdf_total,
        "plot_thr_vs_lat":      p / ARTIFACTS.plots_dir / ARTIFACTS.plot_thr_vs_lat,
        "plot_server_metrics":  p / ARTIFACTS.plots_dir / ARTIFACTS.plot_server_metrics,
    }

# -----------------------------
# Lightweight validators
# -----------------------------

def ensure_request_columns(cols: Iterable[str]) -> None:
    """Raise if required columns are missing (append-only compatibility)."""
    missing = [c for c in REQUESTS_COLUMNS if c not in cols]
    if missing:
        raise ValueError(f"Missing required request columns: {missing}")

def fill_missing_optional(df) -> None:
    """For convenience: add absent optional columns with NA defaults in-place."""
    for c in OPTIONAL_REQUESTS_COLUMNS:
        if c not in df.columns:
            df[c] = None

# Expose schema version here so callers can log it alongside artifacts
SCHEMA_VERSION_EXPORTED: Final[str] = SCHEMA_VERSION

# -----------------------------
# Data type enforcement helpers
# -----------------------------

_PER_BIN_NUMERIC_COLUMNS: Final[Sequence[str]] = (
    "n",
    "prompt_tokens_mean",
    "ttft_s_mean",
    "tpot_s_mean",
    "latency_s_mean",
    "completion_tokens_sum",
)

_THR_LAT_NUMERIC_COLUMNS: Final[Sequence[str]] = (
    "n",
    "req_per_s",
    "tok_per_s",
    "lat_p50",
    "lat_p95",
    "lat_p99",
    "t_start",
    "t_end",
)

def coerce_per_bin_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with numeric per-bin columns coerced (safe for plotting/CSV)."""
    out = df.copy()
    for col in _PER_BIN_NUMERIC_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out

def coerce_thr_lat_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with throughput/latency window columns coerced to numeric."""
    out = df.copy()
    for col in _THR_LAT_NUMERIC_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out

def coerce_server_metrics_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy with server metrics columns coerced to numeric where possible.
    Keeps the time column 't' as float and attempts numeric conversion for others.
    """
    out = df.copy()
    if "t" in out.columns:
        out["t"] = pd.to_numeric(out["t"], errors="coerce")
    for col in out.columns:
        if col == "t":
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out
