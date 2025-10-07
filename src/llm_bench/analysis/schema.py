"""
Canonical schemas and artifact naming for llm_bench.

Other modules must import from here instead of hard-coding:
  - column orders for CSVs
  - JSON/Markdown file names
  - plot image names / directories
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterable, List, Mapping, Sequence

from llm_bench.version import SCHEMA_VERSION

# -----------------------------
# Requests table (CSV/JSONL)
# -----------------------------

# Minimal, stable columns. Append only; never reorder.
# (Downstream code can safely add optional columns, but these should always exist.)
REQUESTS_COLUMNS: Final[Sequence[str]] = (
    # Identity / context
    "run_id",
    "request_id",
    "backend",          # e.g., "vllm", "hf"
    "model",
    # Workload context
    "prompt",           # raw prompt (or truncated)
    "prompt_toks",      # input token count
    "gen_tokens",       # output token count
    # Timing (seconds)
    "ttft_s",           # time-to-first-token
    "tpot_s",           # time-per-output-token (avg or p50 per req)
    "queue_s",          # queuing time before service
    "service_s",        # service compute time
    "total_s",          # total end-to-end latency
    # Arrival / batching (Phase 3+)
    "batch_id",         # nullable
    "batch_size",       # nullable
    "flush_reason",     # nullable: "size" | "timeout" | None
    # Status / errors
    "status",           # "ok" | "error"
    "error",            # nullable message
    # Timestamps (ISO8601)
    "start_ts",
    "end_ts",
)

# Optional columns commonly produced (present if available)
OPTIONAL_REQUESTS_COLUMNS: Final[Sequence[str]] = (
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
